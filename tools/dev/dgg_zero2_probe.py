# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Run with torchrun on 1, 2, or 4 GPUs to verify optimizer-step DGG matches full-batch GAS=1 reference."""
from __future__ import annotations

import os
from types import SimpleNamespace

import deepspeed
import numpy as np
import torch
import torch.distributed as dist

from mcitlib.methods._dgg.core import GradientGuidance
from mcitlib.methods._dgg.runtime import DGGCallback


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    deepspeed.init_distributed(dist_backend="nccl")
    world, rank = dist.get_world_size(), dist.get_rank()
    if world not in (1, 2, 4):
        raise ValueError("This numerical probe uses 1, 2, or 4 GPUs")

    # Multi-parameter model (7 params total) so ZeRO-2 splits parameters across ranks for world=2 and world=4.
    model = torch.nn.Sequential(
        torch.nn.Linear(3, 1, bias=False),
        torch.nn.Linear(2, 2, bias=False),
    ).cuda().bfloat16()
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[0.25, -0.5, 0.125]], device="cuda", dtype=torch.bfloat16))
        model[1].weight.copy_(torch.tensor([[0.375, -0.25], [0.5, -0.125]], device="cuda", dtype=torch.bfloat16))

    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    config = {
        "bf16": {"enabled": True},
        "train_micro_batch_size_per_gpu": 1,
        "gradient_accumulation_steps": 4 // world,
        "zero_allow_untested_optimizer": True,
        "zero_optimization": {"stage": 2, "overlap_comm": True, "contiguous_gradients": True},
    }
    engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config)

    anchor = {
        "0.weight": torch.full((1, 3), 0.125),
        "1.weight": torch.full((2, 2), -0.125),
    }
    probability = 0.5
    np.random.seed(1234 if rank == 0 else 9999 + rank)
    callback = DGGCallback(
        SimpleNamespace(model_wrapped=engine),
        GradientGuidance(anchor, probability),
        allow_data_parallel=True,
    )
    callback.on_train_begin(None, None, None)

    # 4 optimizer steps, each with 4 microbatches (exact full-batch size = 4 regardless of world=1/2/4).
    steps_data = [
        (
            [torch.tensor([1.0, -0.5, 0.25]), torch.tensor([-1.0, 0.75, -0.5]),
             torch.tensor([0.5, 0.25, 0.125]), torch.tensor([0.25, -0.25, 0.5])],
            [torch.tensor([0.5, -0.25]), torch.tensor([-0.25, 0.75]),
             torch.tensor([0.125, 0.5]), torch.tensor([-0.5, -0.25])],
        ),
        (
            [torch.tensor([-0.5, 1.0, -0.25]), torch.tensor([0.75, -0.5, 0.5]),
             torch.tensor([0.25, 0.25, 0.25]), torch.tensor([-0.25, 0.0, 0.5])],
            [torch.tensor([0.25, 0.5]), torch.tensor([-0.5, 0.25]),
             torch.tensor([0.75, -0.25]), torch.tensor([0.0, 0.25])],
        ),
        (
            [torch.tensor([0.25, -0.25, 0.5]), torch.tensor([0.5, 0.5, -0.25]),
             torch.tensor([-0.25, 0.25, 0.25]), torch.tensor([0.0, -0.5, 0.0])],
            [torch.tensor([-0.25, -0.25]), torch.tensor([0.5, 0.5]),
             torch.tensor([0.25, -0.5]), torch.tensor([0.25, 0.25])],
        ),
        (
            [torch.tensor([0.75, -0.25, 0.0]), torch.tensor([-0.5, 0.5, 0.25]),
             torch.tensor([0.25, 0.0, -0.5]), torch.tensor([0.5, 0.25, 0.75])],
            [torch.tensor([0.5, 0.25]), torch.tensor([-0.25, -0.5]),
             torch.tensor([0.25, 0.75]), torch.tensor([-0.5, 0.0])],
        ),
    ]

    # Exact serial full-batch (GAS=1, W=1) reference in float64.
    ref0 = torch.nn.Parameter(torch.tensor([[0.25, -0.5, 0.125]], dtype=torch.float64))
    ref1 = torch.nn.Parameter(torch.tensor([[0.375, -0.25], [0.5, -0.125]], dtype=torch.float64))
    ref_guidance = GradientGuidance(anchor, probability)
    ref_rng = np.random.RandomState(1234)
    for xs0, xs1 in steps_data:
        g0 = torch.stack(xs0).double().mean(dim=0, keepdim=True)
        g1_row = torch.stack(xs1).double().mean(dim=0, keepdim=True)
        g1 = torch.cat([g1_row, g1_row], dim=0)
        ref0.grad = g0.clone()
        ref1.grad = g1.clone()
        ref_guidance.apply([("0.weight", ref0), ("1.weight", ref1)], rng=ref_rng)
        with torch.no_grad():
            ref0.add_(ref0.grad, alpha=-0.5)
            ref1.add_(ref1.grad, alpha=-0.5)

    try:
        for xs0, xs1 in steps_data:
            for x0, x1 in zip(xs0[rank::world], xs1[rank::world]):
                b0 = x0.cuda().bfloat16().unsqueeze(0)
                b1 = x1.cuda().bfloat16().unsqueeze(0)
                loss = engine.module[0](b0).sum() + engine.module[1](b1).sum()
                engine.backward(loss)
                engine.step()
        evidence = callback.evidence()
        obs0 = model[0].weight.detach().cpu().double()
        obs1 = model[1].weight.detach().cpu().double()
        torch.testing.assert_close(obs0, ref0.detach(), rtol=0, atol=0.01)
        torch.testing.assert_close(obs1, ref1.detach(), rtol=0, atol=0.01)
        expected_successes = int(np.random.RandomState(1234).binomial(1, probability, len(steps_data)).sum())
        assert evidence["guidance_mode"] == "optimizer_step"
        assert evidence["optimizer_steps"] == len(steps_data)
        assert evidence["bernoulli_successes"] == expected_successes
        assert evidence["gradient_tensors_modified"] > 0
        if rank == 0:
            print("DGG ZeRO-2 optimizer-step numerical PASS", world, evidence, flush=True)
    finally:
        callback.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
