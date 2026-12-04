# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Unit and integration tests for CL-MoE Dual-Router (RMoE) and Dynamic Momentum (MMoE)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from mcitlib.methods._clmoe.momentum import main as momentum_cli_main
from mcitlib.methods._clmoe.state import (
    CLMOE_STATE_FILENAME,
    CLMoEInferenceRouter,
    CLMoETracker,
    canonical_adapter_key,
    compute_momentum_weights,
    load_adapter_state_dict,
    load_clmoe_state,
    momentum_merge_state_dict,
)
from mcitlib.methods.clmoe import CLMoEMethod
from mcitlib.tuners._peft_registry import install_method_adapter
from mcitlib.tuners.variants.clmoe import MCITClMoELoraLinear


class _TinyBlock(nn.Module):
    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.v_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.self_attn.q_proj(x) + self.self_attn.v_proj(x)


class _TinyCausalModel(nn.Module):
    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(model_type="llama", to_dict=lambda: {"model_type": "llama"})
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_TinyBlock(hidden), _TinyBlock(hidden)])

    def forward(self, input_ids: torch.Tensor | None = None, **kwargs) -> torch.Tensor:
        h = input_ids
        for layer in self.model.layers:
            h = layer(h)
        return h

    def prepare_inputs_for_generation(self, *args, **kwargs):
        return {}


def _set_router_preference(model: nn.Module, preferred: list[float]) -> None:
    """Force every CL-MoE router to output deterministic logits regardless of input."""
    logits = torch.tensor(preferred, dtype=torch.float32)
    for module in model.modules():
        if isinstance(module, MCITClMoELoraLinear):
            with torch.no_grad():
                w = module.lora_router[module.active_adapter].weight
                w.zero_()
                # Drive logit e using channel 0 (positive inputs scale logits cleanly).
                w[:, 0] = logits.to(w.device, w.dtype)


def _set_expert_constants(model: nn.Module, per_expert_values: list[float]) -> None:
    for module in model.modules():
        if isinstance(module, MCITClMoELoraLinear):
            with torch.no_grad():
                for idx, val in enumerate(per_expert_values):
                    module.lora_A[module.active_adapter].loraA[idx].mlp.weight.fill_(val)
                    module.lora_B[module.active_adapter].loraB[idx].mlp.weight.fill_(val * 2.0)


def _save_adapter(model: nn.Module, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))


def test_clmoe_tracker_excludes_ties_and_computes_anchor() -> None:
    tracker = CLMoETracker(task_id=1, expert_num=4, top_k=2, gamma=0.7, beta=0.5)
    # Two clear tokens preferring (2, 0), one tied token where top-2 are equal.
    router = torch.tensor([
        [[0.30, 0.10, 0.50, 0.10], [0.35, 0.05, 0.55, 0.05], [0.40, 0.40, 0.10, 0.10]],
    ])
    tracker.record_router(router)

    anchor_in = torch.tensor([
        [[2.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]],
        [[4.0, 0.0, 0.0, 0.0], [4.0, 0.0, 0.0, 0.0]],
    ])
    tracker.record_anchor(anchor_in)

    summary = tracker.summarize()
    assert summary["expert_counts"] == [2, 0, 2, 0]
    assert summary["tied_count"] == 2
    assert summary["router_tokens"] == 3
    assert summary["top_experts"] == [2, 0]
    assert math.isclose(sum(summary["router_weights"]), 1.0, rel_tol=1e-6)
    expected_mean = router.reshape(-1, 4).mean(dim=0).tolist()
    assert summary["router_weights"] == pytest.approx(expected_mean, abs=1e-6)
    assert summary["anchor"] == pytest.approx([1.0, 0.0, 0.0, 0.0], abs=1e-6)


def test_compute_momentum_weights_matches_paper_eq10() -> None:
    # History E_pre = {0, 2}, Current E_t = {1, 2}.
    # Task-specific E_t \ E_pre = {1} -> lambda = 1 - gamma = 0.3.
    # Shared {2} and inactive/old {0, 3} -> lambda = gamma = 0.7.
    weights = compute_momentum_weights(4, current_experts=[1, 2], history_experts=[0, 2], gamma=0.7)
    assert weights == pytest.approx([0.7, 0.3, 0.7, 0.7])


def test_canonical_key_and_momentum_merge_preserve_router() -> None:
    k_live = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.loraA.2.mlp.weight"
    k_saved = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.loraA.2.weight"
    assert canonical_adapter_key(k_live) == canonical_adapter_key(k_saved)

    prev = {
        k_saved: torch.full((4, 8), 1.0),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.loraB.0.weight": torch.full((8, 4), 10.0),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_router.weight": torch.full((4, 8), 5.0),
    }
    curr = {
        k_saved: torch.full((4, 8), 3.0),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.loraB.0.weight": torch.full((8, 4), 20.0),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_router.weight": torch.full((4, 8), 9.0),
    }
    merged, updated = momentum_merge_state_dict(prev, curr, [0.7, 0.7, 0.3, 0.7])
    assert updated == 2
    # Expert 2 (lambda=0.3): 0.3 * 1.0 + 0.7 * 3.0 = 2.4
    assert torch.allclose(merged[k_saved], torch.full((4, 8), 2.4))
    # Expert 0 (lambda=0.7): 0.7 * 10.0 + 0.3 * 20.0 = 13.0
    assert torch.allclose(
        merged["base_model.model.model.layers.0.self_attn.q_proj.lora_B.loraB.0.weight"],
        torch.full((8, 4), 13.0),
    )
    # Router must not be momentum-blended.
    assert torch.equal(
        merged["base_model.model.model.layers.0.self_attn.q_proj.lora_router.weight"],
        curr["base_model.model.model.layers.0.self_attn.q_proj.lora_router.weight"],
    )


def test_clmoe_sequential_train_mmoe_and_rmoe_inference(tmp_path: Path) -> None:
    from peft import PeftModel

    install_method_adapter("clmoe")
    torch.manual_seed(0)

    # --- Task 1: anchor along +e0/+e1, strongly routes to experts (0, 1) ---
    t1_dir = tmp_path / "task1"
    cfg = {
        "r": 8,
        "lora_alpha": 16,
        "expert_num": 4,
        "lora_dropout": 0.0,
        "target_modules": ["q_proj", "v_proj"],
        "clmoe_top_k": 2,
        "clmoe_gamma": 0.7,
        "clmoe_beta": 0.5,
    }
    ctx1 = SimpleNamespace(task_id=1, output_dir=t1_dir)
    m1 = CLMoEMethod(cfg, ctx1)
    m1.before_task(ctx1)
    model1 = m1.build_trainable(_TinyCausalModel(16), None)
    clmoe_layers = [m for m in model1.modules() if isinstance(m, MCITClMoELoraLinear)]
    assert len(clmoe_layers) == 4
    assert sum(int(layer.is_anchor_layer) for layer in clmoe_layers) == 1

    _set_router_preference(model1, [5.0, 3.0, -2.0, -3.0])
    _set_expert_constants(model1, [1.0, 1.0, 1.0, 1.0])
    model1.train()
    x_t1 = torch.zeros(2, 4, 16)
    x_t1[:, :, 0] = 1.0
    x_t1[:, :, 1] = 2.0
    _ = model1(x_t1)

    state1 = m1.finish_task(model1)
    _save_adapter(model1, t1_dir)

    assert state1["current_experts"] == [0, 1]
    assert state1["history_experts"] == [0, 1]
    assert state1["momentum_updated_tensors"] == 0
    assert (t1_dir / CLMOE_STATE_FILENAME).is_file()
    assert (t1_dir / "index_1.txt").read_text(encoding="utf-8").splitlines() == ["0", "1"]
    assert (t1_dir / "value_counts_1.txt").is_file()

    # adapter_config.json must stay free of private runtime fields.
    adapter_cfg = json.loads((t1_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert not any(key.startswith("_mcit") for key in adapter_cfg)

    # --- Task 2: anchor along +e0/+e2, routes to experts (2, 1): 2 is task-specific, 1 is shared ---
    t2_dir = tmp_path / "task2"
    ctx2 = SimpleNamespace(task_id=2, output_dir=t2_dir)
    m2 = CLMoEMethod(cfg, ctx2)
    m2.before_task(ctx2)
    model2 = m2.build_trainable(_TinyCausalModel(16), None)
    m2.load_previous(model2, t1_dir)

    _set_router_preference(model2, [-2.0, 3.0, 6.0, -3.0])
    _set_expert_constants(model2, [5.0, 5.0, 5.0, 5.0])
    model2.train()
    x_t2 = torch.zeros(2, 4, 16)
    x_t2[:, :, 0] = 1.0
    x_t2[:, :, 2] = 4.0
    _ = model2(x_t2)

    state2 = m2.finish_task(model2)
    _save_adapter(model2, t2_dir)

    assert state2["current_experts"] == [2, 1]
    assert state2["previous_history_experts"] == [0, 1]
    assert state2["history_experts"] == [0, 1, 2]
    assert state2["momentum_weights"] == pytest.approx([0.7, 0.7, 0.3, 0.7])
    assert state2["momentum_updated_tensors"] == 4 * 4 * 2  # 4 layers * 4 experts * (A, B)

    # Verify MMoE weights inside saved Task 2 adapter_model.bin.
    saved2 = load_adapter_state_dict(t2_dir)
    sample_a0 = next(v for k, v in saved2.items() if "q_proj" in k and "loraA.0." in k)
    sample_a2 = next(v for k, v in saved2.items() if "q_proj" in k and "loraA.2." in k)
    # Expert 0 (inactive, lambda=0.7): 0.7 * 1.0 + 0.3 * 5.0 = 2.2
    assert torch.allclose(sample_a0, torch.full_like(sample_a0, 2.2), atol=1e-5)
    # Expert 2 (task-specific, lambda=0.3): 0.3 * 1.0 + 0.7 * 5.0 = 3.8
    assert torch.allclose(sample_a2, torch.full_like(sample_a2, 3.8), atol=1e-5)

    # --- Inference: RMoE auto-activates via PeftModel.from_pretrained ---
    base_eval = _TinyCausalModel(16)
    eval_model = PeftModel.from_pretrained(base_eval, str(t2_dir))
    eval_model.eval()

    eval_layers = [m for m in eval_model.modules() if isinstance(m, MCITClMoELoraLinear)]
    assert len(eval_layers) == 4
    routers = {id(layer.clmoe_router) for layer in eval_layers}
    assert len(routers) == 1
    shared_router = eval_layers[0].clmoe_router
    assert isinstance(shared_router, CLMoEInferenceRouter)
    assert sum(int(layer.is_anchor_layer) for layer in eval_layers) == 1

    # Capture blended router outputs via router_stats-style probe.
    recorded: list[torch.Tensor] = []
    eval_layers[0].router_stats = SimpleNamespace(record=lambda r: recorded.append(r.detach().clone()))

    # Prefill with Task-1-like prompt -> selects task "1".
    with torch.no_grad():
        eval_model(x_t1[:1])
    assert shared_router._last_selected_tasks == ["1"]
    g_inst_t1 = torch.softmax(eval_layers[0].lora_router["default"](x_t1[:1]), dim=-1)
    g_task_1 = torch.tensor(state2["task_router_weights"]["1"]).view(1, 1, 4)
    assert torch.allclose(recorded[-1], 0.5 * g_inst_t1 + 0.5 * g_task_1, atol=1e-5)

    # KV-cache decode step (seq_len == 1) with Task-2-shaped token must KEEP Task 1 selection!
    with torch.no_grad():
        eval_model(x_t2[:1, :1, :])
    assert shared_router._last_selected_tasks == ["1"]

    # Beam search expansion (batch=1 prefill -> batch=3 decode) must broadcast cleanly.
    with torch.no_grad():
        eval_model(x_t2[:1, :1, :].expand(3, 1, 16))
    assert shared_router._last_selected_tasks == ["1"]

    # New prompt prefill (seq_len == 4) with Task-2-like input -> switches to task "2".
    with torch.no_grad():
        eval_model(x_t2[:1])
    assert shared_router._last_selected_tasks == ["2"]
    g_inst_t2 = torch.softmax(eval_layers[0].lora_router["default"](x_t2[:1]), dim=-1)
    g_task_2 = torch.tensor(state2["task_router_weights"]["2"]).view(1, 1, 4)
    assert torch.allclose(recorded[-1], 0.5 * g_inst_t2 + 0.5 * g_task_2, atol=1e-5)

    # Video inference calls merge_and_unload(); CL-MoE layers & RMoE router must remain intact.
    unloaded = eval_model.merge_and_unload()
    unloaded_layers = [m for m in unloaded.modules() if isinstance(m, MCITClMoELoraLinear)]
    assert len(unloaded_layers) == 4
    assert unloaded_layers[0].clmoe_router is shared_router

    # Legacy checkpoint without clmoe_state.json loads cleanly with clmoe_router=None.
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    for fname in ("adapter_config.json", "adapter_model.bin"):
        (legacy_dir / fname).write_bytes((t2_dir / fname).read_bytes())
    legacy_model = PeftModel.from_pretrained(_TinyCausalModel(16), str(legacy_dir))
    legacy_layers = [m for m in legacy_model.modules() if isinstance(m, MCITClMoELoraLinear)]
    assert all(layer.clmoe_router is None for layer in legacy_layers)


def test_video_expert_hooks_runs_clmoe_mmoe_before_checkpoint(tmp_path: Path) -> None:
    from mcitlib.backbones.video.expert_hooks import ExpertHooks

    t1_dir = tmp_path / "video_t1"
    t2_dir = tmp_path / "video_t2"
    lora_cfg = SimpleNamespace(r=8, lora_alpha=16, lora_dropout=0.0, bias="none")

    # Task 1 via ExpertHooks (override LLM_TARGETS to match _TinyCausalModel's q_proj/v_proj).
    hooks1 = ExpertHooks("clmoe", {"expert_num": 4, "task_id": 1, "cur_task": 0}, output_dir=t1_dir)
    model1 = hooks1.build(_TinyCausalModel(16), lora_cfg)
    _set_router_preference(model1, [6.0, 4.0, -1.0, -2.0])
    _set_expert_constants(model1, [2.0, 2.0, 2.0, 2.0])
    model1.train()
    x1 = torch.ones(1, 3, 16)
    _ = model1(x1)
    hooks1.before_checkpoint(model1)
    _save_adapter(model1, t1_dir)
    hooks1.after_checkpoint(str(t1_dir))
    assert (t1_dir / CLMOE_STATE_FILENAME).is_file()

    # Task 2 via ExpertHooks with previous_checkpoint.
    hooks2 = ExpertHooks(
        "clmoe",
        {"expert_num": 4, "task_id": 2, "cur_task": 1},
        previous_checkpoint=t1_dir,
        output_dir=t2_dir,
    )
    model2 = hooks2.build(_TinyCausalModel(16), lora_cfg)
    _set_router_preference(model2, [-2.0, -1.0, 5.0, 7.0])
    _set_expert_constants(model2, [6.0, 6.0, 6.0, 6.0])
    model2.train()
    _ = model2(x1)
    hooks2.before_checkpoint(model2)
    _save_adapter(model2, t2_dir)
    hooks2.after_checkpoint(str(t2_dir))

    state2 = load_clmoe_state(t2_dir)
    assert state2 is not None
    assert state2["current_experts"] == [3, 2]
    assert state2["history_experts"] == [0, 1, 2, 3]
    assert state2["momentum_weights"] == pytest.approx([0.7, 0.7, 0.3, 0.3])

    saved2 = load_adapter_state_dict(t2_dir)
    a0 = next(v for k, v in saved2.items() if "q_proj" in k and "loraA.0." in k)
    a3 = next(v for k, v in saved2.items() if "q_proj" in k and "loraA.3." in k)
    # Expert 0 (lambda=0.7): 0.7 * 2.0 + 0.3 * 6.0 = 3.2
    assert torch.allclose(a0, torch.full_like(a0, 3.2), atol=1e-5)
    # Expert 3 (lambda=0.3): 0.3 * 2.0 + 0.7 * 6.0 = 4.8
    assert torch.allclose(a3, torch.full_like(a3, 4.8), atol=1e-5)

    # Non-CL-MoE ExpertHooks must remain a no-op on before/after_checkpoint.
    moe_hooks = ExpertHooks("moelora", {"expert_num": 4, "task_id": 1, "cur_task": 0})
    moe_model = moe_hooks.build(_TinyCausalModel(16), lora_cfg)
    moe_hooks.before_checkpoint(moe_model)
    moe_hooks.after_checkpoint(str(tmp_path / "moe_out"))
    assert not (tmp_path / "moe_out" / CLMOE_STATE_FILENAME).exists()


def test_clmoe_momentum_cli_merges_checkpoints(tmp_path: Path) -> None:
    prev_dir = tmp_path / "prev"
    curr_dir = tmp_path / "curr"
    out_dir = tmp_path / "merged"
    prev_dir.mkdir()
    curr_dir.mkdir()

    (prev_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "MOE_LORA_CLMoE", "expert_num": 4, "r": 8}),
        encoding="utf-8",
    )
    (curr_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "MOE_LORA_CLMoE", "expert_num": 4, "r": 8}),
        encoding="utf-8",
    )
    (prev_dir / "index_1.txt").write_text("0\n1\n", encoding="utf-8")
    counts_file = curr_dir / "value_counts_2.txt"
    counts_file.write_text("-1:5\n0:10\n2:90\n3:60\n", encoding="utf-8")

    k0 = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.loraA.0.weight"
    k2 = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.loraA.2.weight"
    torch.save({k0: torch.full((2, 4), 1.0), k2: torch.full((2, 4), 1.0)}, prev_dir / "adapter_model.bin")
    torch.save({k0: torch.full((2, 4), 11.0), k2: torch.full((2, 4), 11.0)}, curr_dir / "adapter_model.bin")

    rc = momentum_cli_main([
        "--prev-checkpoint", str(prev_dir),
        "--curr-checkpoint", str(curr_dir),
        "--output-dir", str(out_dir),
        "--task-id", "2",
        "--counts-file", str(counts_file),
        "--top-k", "2",
        "--gamma", "0.7",
    ])
    assert rc == 0
    merged = torch.load(out_dir / "adapter_model.bin", map_location="cpu")
    # Expert 0 was in history (lambda=0.7): 0.7 * 1 + 0.3 * 11 = 4.0
    assert torch.allclose(merged[k0], torch.full((2, 4), 4.0))
    # Expert 2 is task-specific (lambda=0.3): 0.3 * 1 + 0.7 * 11 = 8.0
    assert torch.allclose(merged[k2], torch.full((2, 4), 8.0))
    state = load_clmoe_state(out_dir)
    assert state is not None
    assert state["current_experts"] == [2, 3]
    assert state["history_experts"] == [0, 1, 2, 3]
