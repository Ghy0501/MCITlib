# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Unit tests verifying SMoLoRA eval fast path is numerically identical to reference forward."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from mcitlib.tuners.mcit_separable_expert_lora import MCITSeparableExpertLoraLinear


def _reference_forward(layer: MCITSeparableExpertLoraLinear, x: torch.Tensor) -> torch.Tensor:
    adapter = layer.active_adapter
    previous_dtype = x.dtype
    result = F.linear(x, layer.weight.T if layer.fan_in_fan_out else layer.weight, bias=layer.bias)
    x = x.to(layer.lora_A[adapter].loraA[0].weight.dtype)
    current_ins_emb = torch.tensor(layer.ins_emb, device=x.device, dtype=x.dtype)
    x_emb = torch.mean(x, dim=1, keepdim=True)
    vu_router = layer.lora_vu_gate[adapter](x_emb)
    top1_vu = torch.zeros_like(vu_router)
    _, vu_idx = torch.max(vu_router, dim=-1, keepdim=True)
    top1_vu.scatter_(-1, vu_idx, 1.0)
    if_router = layer.lora_ins_gate[adapter](current_ins_emb[layer.ins_type])
    top1_if = torch.zeros_like(if_router)
    _, if_idx = torch.max(if_router, dim=-1, keepdim=True)
    top1_if.scatter_(-1, if_idx, 1.0)
    top1_if = top1_if.expand(top1_vu.size(0), -1)
    final_router = torch.cat((top1_vu, top1_if.unsqueeze(1)), dim=-1)
    vu_res = 0.0
    if_res = 0.0
    for i in range(layer.expert_num // 2):
        vu_res = vu_res + layer.lora_B[adapter].loraB[i](layer.lora_A[adapter].loraA[i](x)) * layer.scaling[adapter] * final_router[:, :, i].unsqueeze(-1)
    for i in range(layer.expert_num // 2, layer.expert_num):
        if_res = if_res + layer.lora_B[adapter].loraB[i](layer.lora_A[adapter].loraA[i](x)) * layer.scaling[adapter] * final_router[:, :, i].unsqueeze(-1)
    scores = torch.cat([layer.lora_fc_A[adapter](vu_res), layer.lora_fc_B[adapter](if_res)], dim=-1)
    attn = F.softmax(scores, dim=-1)
    result = result + attn[:, :, 0:1] * vu_res + attn[:, :, 1:2] * if_res
    return result.to(previous_dtype)


def _make_layer(dtype: torch.dtype = torch.float32) -> MCITSeparableExpertLoraLinear:
    torch.manual_seed(42)
    ins_emb = torch.randn(6, 384).tolist()
    layer = MCITSeparableExpertLoraLinear(
        "default",
        in_features=64,
        out_features=48,
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        expert_num=8,
        ins_type=0,
        ins_emb=ins_emb,
    )
    # Initialize B weights non-zero so expert differences are exercised.
    for i in range(8):
        torch.nn.init.normal_(layer.lora_B["default"].loraB[i].mlp.weight, std=0.05)
    return layer.to(dtype=dtype)


def test_video_fixed_gates_keep_choices_and_expert_gradients():
    from mcitlib.backbones.video.expert_hooks import freeze_hard_gates

    layer = _make_layer().train()
    x = torch.randn(2, 3, 64)
    layer(x).sum().backward()
    reference = layer.final_router.detach().clone()
    gates = [layer.lora_ins_gate["default"].weight, layer.lora_vu_gate["default"].weight]
    assert all(g.grad is None for g in gates)
    layer.zero_grad(set_to_none=True)
    layers = torch.nn.ModuleList([layer])
    for _ in range(223):
        banks = torch.nn.Module()
        banks.lora_ins_gate = torch.nn.Linear(1, 1, bias=False)
        banks.lora_vu_gate = torch.nn.Linear(1, 1, bias=False)
        layers.append(banks)
    freeze_hard_gates(layers)
    layer(x).sum().backward()
    assert torch.equal(layer.final_router, reference)
    assert all(not g.requires_grad for g in gates)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in layer.lora_B.parameters())
    assert sum("gate" in name for name in layers.state_dict()) == 448


def test_smolora_eval_fast_path_matches_reference_b1_and_batched() -> None:
    layer = _make_layer(torch.float32)
    sd_keys_before = list(layer.state_dict().keys())
    layer.eval()

    with torch.no_grad():
        for shape in ((1, 1, 64), (1, 12, 64), (4, 7, 64)):
            x = torch.randn(*shape)
            ref = _reference_forward(layer, x)
            fast = layer(x)
            assert torch.allclose(fast, ref, atol=1e-5, rtol=1e-5), f"mismatch for shape={shape}"

        # Dynamic ins_type switch must invalidate cache and match reference.
        for ins_type in (1, 3, 5, 0):
            layer.ins_type = ins_type
            x = torch.randn(1, 5, 64)
            assert torch.allclose(layer(x), _reference_forward(layer, x), atol=1e-5, rtol=1e-5)

    # In-place weight edit or train()->eval() must invalidate cache cleanly.
    layer.train()
    assert layer._eval_fast_cache is None
    with torch.no_grad():
        layer.lora_B["default"].loraB[0].mlp.weight.mul_(2.0)
    layer.eval()
    with torch.no_grad():
        x = torch.randn(1, 3, 64)
        assert torch.allclose(layer(x), _reference_forward(layer, x), atol=1e-5, rtol=1e-5)

    # No extra tensors added to state_dict.
    assert list(layer.state_dict().keys()) == sd_keys_before


def test_smolora_eval_fast_path_bfloat16_and_train_backward() -> None:
    layer = _make_layer(torch.bfloat16)
    layer.eval()
    with torch.no_grad():
        x = torch.randn(1, 4, 64, dtype=torch.bfloat16)
        assert torch.allclose(layer(x), _reference_forward(layer, x), atol=1e-2, rtol=1e-2)

    # Training mode keeps gradients flowing to active experts and fc_A/fc_B.
    layer_fp32 = _make_layer(torch.float32)
    layer_fp32.train()
    x = torch.randn(2, 5, 64)
    loss = layer_fp32(x).pow(2).mean()
    loss.backward()
    assert layer_fp32.lora_fc_A["default"].weight.grad is not None
    assert layer_fp32.lora_fc_B["default"].weight.grad is not None
    assert any(e.mlp.weight.grad is not None and e.mlp.weight.grad.abs().sum() > 0 for e in layer_fp32.lora_B["default"].loraB)
