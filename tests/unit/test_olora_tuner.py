# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Unit tests for refactored O-LoRA: frozen history training accumulation and static merged inference."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from mcitlib.methods.olora import OLoRAMethod  # noqa: E402
from mcitlib.tuners.variants.olora import (  # noqa: E402
    MCITOrthogonalLoraLinear,
)


def _populate_slots(layer: MCITOrthogonalLoraLinear, seed: int = 7) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        layer.weight.copy_(torch.randn(layer.weight.shape, generator=g) * 0.1)
        a_list = layer.lora_A["default"].loraA
        b_list = layer.lora_B["default"].loraB
        for i in range(layer.expert_num):
            a_list[i].mlp.weight.copy_(torch.randn(a_list[i].mlp.weight.shape, generator=g) * 0.2)
            b_list[i].mlp.weight.copy_(torch.randn(b_list[i].mlp.weight.shape, generator=g) * 0.2)


def test_olora_training_accumulates_frozen_history_and_only_trains_cur_task() -> None:
    layer = MCITOrthogonalLoraLinear(
        "default", in_features=16, out_features=12, r=24, lora_alpha=48,
        lora_dropout=0.0, expert_num=6, task_embedding_dim=8, cur_task=2, train_signal=True,
    )
    _populate_slots(layer)
    layer.freeze_inactive()

    # Only slot cur_task=2 is trainable; history (0,1), future (3..5), and router are frozen.
    for i in range(6):
        expected_grad = (i == 2)
        assert layer.lora_A["default"].loraA[i].mlp.weight.requires_grad is expected_grad
        assert layer.lora_B["default"].loraB[i].mlp.weight.requires_grad is expected_grad
    assert all(not p.requires_grad for p in layer.lora_router.parameters())

    x = torch.randn(2, 4, 16, requires_grad=True)
    y = layer(x)

    # Analytical expected output: W0 x + scale * sum_{i=0..2} B_i A_i x (excluding future slots 3..5)
    scale = layer.scaling["default"]
    expected = torch.nn.functional.linear(x, layer.weight, layer.bias)
    for i in range(3):
        a_w = layer.lora_A["default"].loraA[i].mlp.weight
        b_w = layer.lora_B["default"].loraB[i].mlp.weight
        expected = expected + torch.nn.functional.linear(torch.nn.functional.linear(x, a_w), b_w) * scale
    assert torch.allclose(y, expected, atol=1e-5)

    # Backward: gradients flow back to x through frozen history AND only slot 2 updates.
    before_hist_a0 = layer.lora_A["default"].loraA[0].mlp.weight.detach().clone()
    before_hist_b1 = layer.lora_B["default"].loraB[1].mlp.weight.detach().clone()
    before_cur_b2 = layer.lora_B["default"].loraB[2].mlp.weight.detach().clone()

    loss = y.pow(2).sum()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for i in range(6):
        if i == 2:
            assert layer.lora_A["default"].loraA[i].mlp.weight.grad is not None
            assert layer.lora_B["default"].loraB[i].mlp.weight.grad is not None
        else:
            assert layer.lora_A["default"].loraA[i].mlp.weight.grad is None
            assert layer.lora_B["default"].loraB[i].mlp.weight.grad is None

    opt = torch.optim.SGD([p for p in layer.parameters() if p.requires_grad], lr=0.1)
    opt.step()
    assert torch.equal(layer.lora_A["default"].loraA[0].mlp.weight, before_hist_a0)
    assert torch.equal(layer.lora_B["default"].loraB[1].mlp.weight, before_hist_b1)
    assert not torch.equal(layer.lora_B["default"].loraB[2].mlp.weight, before_cur_b2)


def test_olora_static_merge_matches_unmerged_eval_and_bypasses_lora_at_decode() -> None:
    layer = MCITOrthogonalLoraLinear(
        "default", in_features=16, out_features=12, r=24, lora_alpha=48,
        lora_dropout=0.0, expert_num=6, task_embedding_dim=8, cur_task=3, train_signal=False,
    )
    _populate_slots(layer)
    base_weight = layer.weight.detach().clone()
    layer.eval()
    x = torch.randn(2, 5, 16)

    with torch.no_grad():
        y_unmerged = layer(x)
        # Train mode with dropout=0 must match eval mode (zero train-inference mismatch!)
        layer.train()
        y_train = layer(x)
        assert torch.allclose(y_train, y_unmerged, atol=1e-5)

        layer.eval()
        layer.merge()
        assert layer.merged is True
        y_merged = layer(x)
        assert torch.allclose(y_merged, y_unmerged, atol=1e-5)

        # Mutate loraA[0] while merged: fast path must NOT read lora_A/lora_B at all.
        saved_a0 = layer.lora_A["default"].loraA[0].mlp.weight.detach().clone()
        layer.lora_A["default"].loraA[0].mlp.weight.zero_()
        assert torch.equal(layer(x), y_merged)
        layer.lora_A["default"].loraA[0].mlp.weight.copy_(saved_a0)

        # Unmerge restores exact base weight.
        layer.unmerge()
        assert layer.merged is False
        assert torch.allclose(layer.weight, base_weight, atol=1e-5)


def test_olora_peft_model_train_eval_parity_and_merge_and_unload() -> None:
    config = transformers.LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=32,
    )
    base = transformers.LlamaForCausalLM(config)
    method = OLoRAMethod({
        "r": 12, "lora_alpha": 24, "expert_num": 6, "cur_task": 2,
        "lora_dropout": 0.0, "target_modules": ["q_proj", "v_proj"],
    })
    peft_model = method.build_trainable(base, None)
    olora_layers = [m for m in peft_model.modules() if isinstance(m, MCITOrthogonalLoraLinear)]
    assert len(olora_layers) == 2
    for idx, layer in enumerate(olora_layers):
        _populate_slots(layer, seed=10 + idx)
        assert layer.lora_A["default"].loraA[0].mlp.weight.requires_grad is False
        assert layer.lora_A["default"].loraA[1].mlp.weight.requires_grad is False
        assert layer.lora_A["default"].loraA[2].mlp.weight.requires_grad is True

    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        peft_model.train()
        train_logits = peft_model(input_ids=ids).logits
        peft_model.eval()
        eval_logits = peft_model(input_ids=ids).logits
        assert torch.allclose(train_logits, eval_logits, atol=1e-5)

        merged_model = peft_model.merge_and_unload()
        merged_layers = [m for m in merged_model.modules() if isinstance(m, MCITOrthogonalLoraLinear)]
        assert merged_layers and all(m.merged for m in merged_layers)
        merged_logits = merged_model(input_ids=ids).logits
        assert torch.allclose(merged_logits, eval_logits, atol=1e-5)
