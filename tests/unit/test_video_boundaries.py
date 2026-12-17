# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""CPU checks for the two CL-VISTA native worker protocols."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from mcitlib.backbones.video import supervision, worker
from mcitlib.backbones.video.workflow import TASKS, build_cl_vista_plan


def test_recursive_reader_retries_original_including_derived_dataset(monkeypatch):
    reads = []
    monkeypatch.setattr(supervision.time, "sleep", lambda _: None)

    class Reader:
        list_data_dict = [{"video": "a"}, {"video": "b"}]

        def __getitem__(self, index):
            reads.append(index)
            if len(reads) != 3:
                return self.__getitem__(1)
            return self.list_data_dict[index]["video"]

    class Derived(Reader):
        def __getitem__(self, index):
            return super().__getitem__(index), self.list_data_dict[index]["video"]

    native = SimpleNamespace(LazySupervisedDataset=Reader)
    supervision.require_original_sample(native)
    supervision.require_original_sample(native)
    ds = Derived()
    assert ds[0] == ("a", "a")
    with pytest.raises(RuntimeError, match="unreadable"):
        ds[0]
    assert reads == [0] * 6
    reads.clear()
    assert ds[1] == ("b", "b")


def test_router_scope_restores_length_and_bound_method():
    class Model:
        config = SimpleNamespace(tokenizer_model_max_length=3072, max_position_embeddings=4096)

        def prepare_inputs_labels_for_multimodal(self, n):
            return (None,) * 4 + (SimpleNamespace(shape=(1, n, 5)), None)

    model = Model()
    with pytest.raises(ValueError, match="Expanded router"):
        with worker.router_context(model, 16):
            assert model.config.tokenizer_model_max_length is None
            model.prepare_inputs_labels_for_multimodal(4080)
            model.prepare_inputs_labels_for_multimodal(4081)
    assert model.config.tokenizer_model_max_length == 3072
    assert "prepare_inputs_labels_for_multimodal" not in vars(model)


def test_router_logits_reject_invalid_rows():
    torch = pytest.importorskip("torch")
    scores = torch.tensor([[-torch.inf, 0.]])
    assert worker.check_router_logits(None, scores) is scores
    for bad in (torch.nan, torch.inf, -torch.inf):
        with pytest.raises(FloatingPointError):
            worker.check_router_logits(None, torch.tensor([[0., 0.], [-torch.inf, bad]]))


def plan(method, **kwargs):
    node = {"models": {"videollava": {"model_view": "base", "towers": {"mm_video_tower": "vision"}}},
            "media": "media", "results": "out", "checkpoints": "ckpts", "auxiliary_clip": "clip",
            "tasks": {d: {"full": {"test_q_path": "q", "test_a_path": "a", "train_path": "t",
                                    "router_path": "r"}} for d in TASKS}}
    return build_cl_vista_plan(Path(__file__).resolve().parents[2] / "configs", node, "videollava",
                               method, "full", "new", judge_directory="judge", skip_score=True, **kwargs)


def value(cmd, option):
    return cmd.argv[cmd.argv.index(option) + 1]


def test_router_replay_is_read_only_for_previous_boundary():
    commands = plan("mrlora", only_eval=True, eval_source="old")
    assert len(commands) == 128
    for gen, route in zip(commands[::2], commands[1::2], strict=True):
        assert gen.kind == "generate" and route.kind == "route"
        assert "--router" in gen.argv and "/old/router-" in value(gen, "--checkpoint")
        assert "/new/router/" in value(gen, "--predictions")
        assert value(route, "--router-predictions") == value(gen, "--predictions")
        assert "/new/routed/" in value(route, "--output")
        assert all("/old/expert/" in path for path in json.loads(value(route, "--experts")).values())
        policy = json.loads(value(gen, "--method-options"))
        assert value(route, "--router-protocol") == policy["router_protocol"]
    for invalid in ("new", "..", "/abs", "old/sub"):
        with pytest.raises(ValueError):
            plan("mrlora", only_eval=True, eval_source=invalid)
    with pytest.raises(ValueError):
        plan("hide", eval_source="old")


def test_hide_and_smolora_eval_options():
    for method in ("hide", "smolora"):
        options = {"hide_fusion": "paired"} if method == "hide" else {}
        commands = plan(method, only_eval=True, eval_source="old", **options)
        assert len(commands) == 36
        for gen in commands:
            assert "/old/task" in value(gen, "--checkpoint")
            assert "/new/task" in value(gen, "--predictions")
            expected = options or {"ins_type": TASKS.index(gen.metadata["eval_domain"])}
            assert json.loads(value(gen, "--method-options")) == expected


@pytest.mark.parametrize("method", ["disco", "hide"])
def test_seen_prototypes_only(method):
    torch = pytest.importorskip("torch")
    from mcitlib.backbones.video.video_priors import VideoPrior, top_k

    prior = VideoPrior("videollava", method, 8, initialization=False)
    image, text = torch.ones(1, 1024), torch.ones(1, 768)
    for name in prior.means:
        prior.means[name][0].fill_(-1)
        prior.means[name][1:].fill_(1)
        prior.count[name][0] += 1
    model = SimpleNamespace(training=False)
    p = prior.order(model, image, text, 0)
    assert p.tolist() == [1.] and [i for i, _ in top_k(method, p)] == [0]
    with pytest.raises(ValueError, match="Unobserved"):
        prior.order(model, image, text, 1)
    for n in prior.count.values():
        n[1] += 1
    p = prior.order(model, image, text, 1)
    assert len(p) == 2 and p.argmax() == 1


def test_hide_paired_excludes_inter_expert_products():
    torch = pytest.importorskip("torch")
    from mcitlib.tuners.variants.hide import MCITHiDeLoraLinear

    layer = MCITHiDeLoraLinear("default", 2, 2, r=3, lora_alpha=3, expert_num=3, cur_task=1, layer=2, bias=False)
    layer.eval()
    with torch.no_grad():
        layer.weight.zero_()
        for i in range(2):
            layer.lora_A["default"].loraA[i].weight.copy_(torch.eye(2)[i:i + 1])
            layer.lora_B["default"].loraB[i].weight.copy_(torch.eye(2)[:, i:i + 1])
        x = torch.tensor([[1., 2.]])
        assert torch.equal(layer(x), torch.tensor([[3., 3.]]))
        layer.video_paired_fusion = True
        assert torch.equal(layer(x), x)


def test_sigma_zero_conflicts_and_atomic_merge():
    torch = pytest.importorskip("torch")
    from mcitlib.tuners.variants.sigma import SiGMALinear, inference_delta

    x = torch.tensor([1., 0.], dtype=torch.float16)
    assert torch.equal(inference_delta([x, x]), 2 * x)
    assert torch.equal(inference_delta([x, -x]), -x)
    layer = SiGMALinear("default", 2, 2, r=1, expert_num=2, cur_task=1, bias=False)
    base = layer.weight.detach().clone()
    layer._deltas = lambda: [torch.full_like(base, float("nan"))]
    with pytest.raises(FloatingPointError):
        layer.merge()
    assert not layer.merged and torch.equal(layer.weight, base)
    layer._deltas = lambda: [torch.zeros_like(base)] * 2
    layer.merge()
    assert layer.merged and torch.equal(layer.weight, base)


def test_modalprompt_two_groups_follow_cosine():
    torch = pytest.importorskip("torch")
    from transformers import get_scheduler

    from mcitlib.backbones.video.modalprompt import prompt_groups

    config = json.loads(Path(value(plan("modalprompt")[0], "--deepspeed")).read_text())
    assert config["zero_optimization"]["stage"] == 3
    assert config["zero_force_ds_cpu_optimizer"] is False
    assert "scheduler" not in config and "optimizer" not in config
    model = torch.nn.Module()
    model.embed = torch.nn.Embedding(8, 2)
    model.mm_projector = torch.nn.Linear(3, 2)
    model.prompt_transform = torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(2)])
    model.prompt_transform[0].requires_grad_(False)
    model.cur_task = 2
    model.get_model = lambda: model
    model.get_input_embeddings = lambda: model.embed
    args = SimpleNamespace(learning_rate=2e-4, mm_projector_lr=2e-5)
    groups = prompt_groups(model, args)
    optimizer = torch.optim.AdamW(groups)
    scheduler = get_scheduler("cosine", optimizer, num_warmup_steps=1, num_training_steps=5)
    for i in range(5):
        optimizer.step()
        scheduler.step()
        if i == 0:
            assert scheduler.get_last_lr() == pytest.approx([2e-4, 2e-5])
    assert scheduler.get_last_lr() == [0., 0.]
    model.prompt_transform[0].requires_grad_(True)
    with pytest.raises(RuntimeError):
        prompt_groups(model, args)


def test_octopus_cleanup_and_buffer_audit(monkeypatch):
    torch = pytest.importorskip("torch")
    from mcitlib.backbones.video.auxiliary_hooks import OctopusHooks
    from mcitlib.methods._octopus import runtime

    p = torch.nn.BatchNorm1d(2)
    trainer = SimpleNamespace(model=SimpleNamespace(get_model=lambda: SimpleNamespace(mm_projector=p)),
                              args=SimpleNamespace(freeze_mm_mlp_adapter=True, gradient_checkpointing=False))
    with pytest.raises(RuntimeError, match="trainable"):
        with OctopusHooks({"stage": "stage1"}).train_scope(trainer):
            pass
    p.requires_grad_(False)
    with pytest.raises(RuntimeError, match="buffers"):
        with OctopusHooks({"stage": "stage1"}).train_scope(trainer):
            p.running_mean.add_(1)

    def fail(*args):
        raise ValueError("setup failed")

    monkeypatch.setattr(runtime, "setup_stage_two", fail)
    monkeypatch.setenv("MCITLIB_OCTOPUS_GPWC", "before")
    hook = OctopusHooks(dict(stage="stage2", history=[], gpwc_path="after", lambda_1=1, lambda_2=1,
                             reference_accumulation=8))
    with pytest.raises(ValueError, match="setup failed"):
        with hook.train_scope(trainer):
            pass
    assert os.environ["MCITLIB_OCTOPUS_GPWC"] == "before"
    assert not p._forward_pre_hooks and p.training


def test_octopus_inherits_base_projector_after_native_reload(tmp_path):
    torch = pytest.importorskip("torch")
    from mcitlib.backbones.video.auxiliary_hooks import OctopusHooks

    hook = OctopusHooks({"stage": "stage1"})
    path = tmp_path / "non_lora_trainables.bin"
    model = torch.nn.Module()
    model.mm_projector = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
    before = {k: t.clone() for k, t in model.state_dict().items()}
    torch.save({}, path)
    hook.after_checkpoint(tmp_path)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=False)
    assert all(torch.equal(t, before[k]) for k, t in model.state_dict().items())
    torch.save({"model.mm_projector.1.running_mean": torch.ones(2)}, path)
    with pytest.raises(RuntimeError):
        hook.after_checkpoint(tmp_path)
