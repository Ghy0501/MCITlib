# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Compare optimizer-step ZeRO-2 DGG across world sizes (including split params) to full-batch reference."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
from mcitlib.methods._dgg.core import GradientGuidance  # noqa: E402
from mcitlib.methods._dgg.distributed import StepGuidance  # noqa: E402


def _partition_params(params, rank: int, world: int):
    """Emulate DeepSpeed ZeRO-2 contiguous flat partitioning (including straddling params & tail pad)."""
    total = sum(p.numel() for p in params)
    part_size = (total + world - 1) // world
    start = rank * part_size
    end = start + part_size
    in_part = []
    first_offset = 0
    cursor = 0
    for p in params:
        n = p.numel()
        if cursor < end and cursor + n > start:
            in_part.append(p)
            if start > cursor:
                first_offset = start - cursor
        cursor += n
    return in_part, first_offset, part_size


def _slice_grads(in_part, first_offset: int, part_size: int, full_grads: dict[int, torch.Tensor]):
    slices = []
    used = 0
    for idx, p in enumerate(in_part):
        g = full_grads[id(p)]
        off = first_offset if idx == 0 else 0
        take = min(p.numel() - off, part_size - used)
        if off > 0 or take < p.numel():
            slices.append(g.contiguous().view(-1).narrow(0, off, take).clone())
        else:
            slices.append(g.clone())
        used += take
    if used < part_size:
        slices.append(torch.zeros(part_size - used, dtype=torch.float64))
    return slices


def _worker(rank: int, world: int, rendezvous: str):
    from torch import distributed as dist

    if world > 1:
        dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)
    try:
        # Three parameters totaling 7 elements so world=2 and world=4 split parameters across ranks AND pad tail.
        module = torch.nn.Sequential(
            torch.nn.Linear(3, 1, bias=False, dtype=torch.float64),
            torch.nn.Linear(2, 2, bias=False, dtype=torch.float64),
        )
        with torch.no_grad():
            module[0].weight.copy_(torch.tensor([[1.0, -0.5, 0.25]], dtype=torch.float64))
            module[1].weight.copy_(torch.tensor([[0.4, -0.8], [0.2, 0.9]], dtype=torch.float64))

        named = list(module.named_parameters())
        params = [p for _, p in named]
        anchor = {name: torch.zeros_like(p) for name, p in named}

        ref_params = [(name, torch.nn.Parameter(p.detach().clone())) for name, p in named]
        reference = GradientGuidance(anchor, 0.4)
        ref_rng = np.random.RandomState(31)
        np.random.seed(31 if rank == 0 else 763 + rank)

        in_part, first_offset, part_size = _partition_params(params, rank, world)

        class MockZero2Optimizer:
            def __init__(self):
                self.cpu_offload = False
                self.bit16_groups = [params]
                self.params_in_partition = [in_part]
                self.first_offset = [first_offset]
                self.averaged_gradients: dict[int, list[torch.Tensor]] = {}
                self.applied_updates: list[list[torch.Tensor]] = []

            def step(self):
                # Reconstruct full guided grads across ranks and apply identical SGD update.
                full_guided = []
                for p in params:
                    buf = torch.zeros(p.numel(), dtype=torch.float64)
                    for idx, lp in enumerate(in_part):
                        if lp is p:
                            g_slice = self.averaged_gradients[0][idx]
                            off = first_offset if idx == 0 else 0
                            buf.narrow(0, off, g_slice.numel()).copy_(g_slice.view(-1))
                    if world > 1:
                        dist.all_reduce(buf, op=dist.ReduceOp.SUM)
                    full_guided.append(buf.view_as(p))
                with torch.no_grad():
                    for p, g in zip(params, full_guided):
                        p.add_(g, alpha=-0.03)
                self.applied_updates.append(full_guided)

        optimizer = MockZero2Optimizer()
        original_step = optimizer.step
        engine = SimpleNamespace(module=module, optimizer=optimizer, world_size=world)
        step_guidance = StepGuidance(engine, GradientGuidance(anchor, 0.4))

        # 4 optimizer steps; each step has 4 microbatches with distinct noisy gradients.
        step_microbatches = [
            (
                torch.tensor([[10.0, -4.0, 2.0], [-12.0, 10.0, -1.0], [0.0, 0.0, 0.0], [0.1, 0.3, 0.5]], dtype=torch.float64),
                torch.tensor([[[1.0, -2.0], [0.5, 0.2]], [[-0.3, 0.8], [0.1, -0.4]], [[0.0, 0.0], [0.0, 0.0]], [[0.2, 0.4], [-0.5, 0.1]]], dtype=torch.float64),
            ),
            (
                torch.tensor([[-3.0, 1.0, 0.4], [2.0, -5.0, 0.6], [1.0, 1.0, -1.0], [0.0, 0.2, 0.0]], dtype=torch.float64),
                torch.tensor([[[0.5, 0.5], [-0.5, 0.5]], [[0.1, -0.1], [0.2, -0.2]], [[-0.4, 0.3], [0.6, -0.1]], [[0.0, 0.1], [0.0, -0.1]]], dtype=torch.float64),
            ),
            (
                torch.tensor([[0.0, 0.0, 0.0]] * 4, dtype=torch.float64),
                torch.tensor([[[0.0, 0.0], [0.0, 0.0]]] * 4, dtype=torch.float64),
            ),
            (
                torch.tensor([[4.0, 2.0, -3.0], [-1.0, -2.0, 1.0], [0.5, 0.5, 0.5], [1.5, -0.5, 0.5]], dtype=torch.float64),
                torch.tensor([[[0.9, -0.3], [0.2, 0.7]], [[-0.2, 0.4], [0.1, -0.3]], [[0.3, 0.1], [-0.2, 0.2]], [[-0.1, 0.2], [0.3, -0.1]]], dtype=torch.float64),
            ),
        ]

        with step_guidance.install():
            for g0_micros, g1_micros in step_microbatches:
                # Reference: ONE full-batch average per optimizer step, ONE Bernoulli draw per step.
                full_g0 = g0_micros.mean(dim=0, keepdim=True)
                full_g1 = g1_micros.mean(dim=0)
                ref_params[0][1].grad = full_g0.clone()
                ref_params[1][1].grad = full_g1.clone()
                reference.apply(ref_params, rng=ref_rng)
                with torch.no_grad():
                    for _, rp in ref_params:
                        rp.add_(rp.grad, alpha=-0.03)

                # ZeRO-2 partitioned averaged_gradients (already reduced over microbatches & ranks).
                optimizer.averaged_gradients[0] = _slice_grads(
                    in_part, first_offset, part_size, {id(params[0]): full_g0, id(params[1]): full_g1}
                )
                optimizer.step()

                for (_, rp), p in zip(ref_params, params):
                    torch.testing.assert_close(p, rp, atol=1e-12, rtol=1e-12)

        assert optimizer.step == original_step and "step" not in vars(optimizer)
        evidence = step_guidance.evidence()
        expected_successes = int(np.random.RandomState(31).binomial(1, 0.4, len(step_microbatches)).sum())
        assert evidence["guidance_mode"] == "optimizer_step"
        assert evidence["optimizer_steps"] == len(step_microbatches)
        assert evidence["bernoulli_successes"] == expected_successes
        assert evidence["world_size"] == world
        assert len(evidence["by_rank"]) == world
        assert evidence["gradient_tensors_modified"] > 0
    finally:
        if world > 1:
            dist.destroy_process_group()


@pytest.mark.parametrize("world", [1, 2, 4])
def test_optimizer_step_zero2_guidance(tmp_path, world):
    if world > 1 and not torch.distributed.is_gloo_available():
        pytest.skip("Gloo is unavailable")
    if world == 1:
        _worker(0, 1, "")
    else:
        torch.multiprocessing.spawn(_worker, args=(world, (tmp_path / "rendezvous").as_uri()), nprocs=world)
