# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Optimizer-step DGG over DeepSpeed ZeRO-2 averaged full-batch gradients.

Official DGG runs with ``world_size=1, gradient_accumulation_steps=1``, drawing
one Bernoulli(p) per optimizer step and modifying the full-batch gradient once
before the optimizer update. Applying the hook per microbatch when
``world_size * gradient_accumulation_steps > 1`` fires ``W * GAS`` times per
step, fails to divide unclipped displacement by ``GAS``, and inflates clipped
guidance by single-microbatch gradient noise.

Hooking ``DeepSpeedZeroOptimizer.step`` before gradient norm/clipping and the
underlying optimizer update gives exact equivalence across any
``(world_size, per_device_batch_size, gradient_accumulation_steps)`` layout at a
fixed global batch size, including parameters split across ZeRO-2 partitions.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
import torch.distributed as dist


def _dist_active(world_size: int) -> bool:
    return world_size > 1 and dist.is_available() and dist.is_initialized()


class StepGuidance:
    """Apply DGG once per optimizer step on ZeRO-2 ``averaged_gradients``."""

    def __init__(self, engine: Any, guidance: Any):
        self.engine = engine
        self.guidance = guidance
        self.world = int(getattr(engine, "world_size", 1))
        if _dist_active(self.world):
            if dist.get_world_size() != self.world:
                raise RuntimeError("DGG requires a pure data-parallel process group")
            self.rank = dist.get_rank()
        else:
            if self.world > 1:
                raise RuntimeError("DGG with world_size > 1 requires an initialized torch.distributed process group")
            self.rank = 0

        self._ordered_params: list[tuple[str, torch.nn.Parameter]] = [
            (name, param)
            for name, param in engine.module.named_parameters()
            if param.requires_grad
        ]
        if not self._ordered_params:
            raise ValueError("DGG requires at least one trainable parameter")
        self._param_by_id: dict[int, tuple[int, str, torch.nn.Parameter]] = {}
        for idx, (name, param) in enumerate(self._ordered_params):
            if name not in guidance.history:
                raise ValueError(f"Missing DGG anchor for {name}")
            if guidance.history[name].shape != param.shape:
                raise ValueError(f"DGG anchor shape mismatch for {name}")
            self._param_by_id[id(param)] = (idx, name, param)
        self.device = self._ordered_params[0][1].device

        self.steps = 0
        self.applied = 0
        self.params_seen = 0
        self.params_modified = 0
        self.local_slices_seen = 0
        self.local_slices_modified = 0
        self._verified_coverage = False

    def _draw_active(self) -> bool:
        if _dist_active(self.world):
            if self.rank == 0:
                flag = torch.tensor(
                    [int(np.random.binomial(1, self.guidance.probability) >= 1)],
                    device=self.device,
                    dtype=torch.uint8,
                )
            else:
                flag = torch.empty(1, device=self.device, dtype=torch.uint8)
            dist.broadcast(flag, src=0)
            return bool(flag.item())
        return bool(np.random.binomial(1, self.guidance.probability) >= 1)

    def _collect_local_slices(self, optimizer: Any) -> list[tuple[int, str, torch.nn.Parameter, int, torch.Tensor]]:
        if getattr(optimizer, "cpu_offload", False):
            raise RuntimeError("Optimizer-step DGG does not support ZeRO CPU offload")
        averaged = getattr(optimizer, "averaged_gradients", None)
        params_in_partition = getattr(optimizer, "params_in_partition", None)
        first_offsets = getattr(optimizer, "first_offset", None)
        bit16_groups = getattr(optimizer, "bit16_groups", None)
        if averaged is None or params_in_partition is None or first_offsets is None or bit16_groups is None:
            raise RuntimeError(
                "Optimizer-step DGG requires DeepSpeed ZeRO-2 optimizer attributes "
                "(averaged_gradients, params_in_partition, first_offset, bit16_groups)"
            )

        entries: list[tuple[int, str, torch.nn.Parameter, int, torch.Tensor]] = []
        for group_idx in range(len(bit16_groups)):
            group_grads = averaged.get(group_idx) if isinstance(averaged, dict) else averaged[group_idx]
            group_params = params_in_partition[group_idx]
            if not group_params:
                continue
            if group_grads is None:
                raise RuntimeError(f"DGG saw no averaged gradients for ZeRO-2 group {group_idx}")
            if len(group_grads) not in (len(group_params), len(group_params) + 1):
                raise RuntimeError(
                    f"Unexpected ZeRO-2 averaged_gradients length for group {group_idx}: "
                    f"grads={len(group_grads)} params={len(group_params)}"
                )
            first_offset = int(first_offsets[group_idx])
            for local_idx, param in enumerate(group_params):
                if not param.requires_grad:
                    continue
                grad_slice = group_grads[local_idx]
                offset = first_offset if local_idx == 0 else 0
                numel = grad_slice.numel()
                if offset < 0 or offset + numel > param.numel():
                    raise RuntimeError(
                        f"Invalid ZeRO-2 partition slice for param of size {param.numel()}: "
                        f"offset={offset}, numel={numel}"
                    )
                meta = self._param_by_id.get(id(param))
                if meta is None:
                    raise KeyError("DGG encountered a ZeRO-2 parameter missing from model.named_parameters()")
                param_idx, name, _ = meta
                entries.append((param_idx, name, param, offset, grad_slice))
        return entries

    @torch.no_grad()
    def apply_before_step(self) -> bool:
        self.steps += 1
        active = self._draw_active()
        if not active:
            return False
        self.applied += 1

        optimizer = self.engine.optimizer
        entries = self._collect_local_slices(optimizer)
        n_params = len(self._ordered_params)

        grad_sq = torch.zeros(n_params, dtype=torch.float64, device=self.device)
        if not self._verified_coverage:
            elem_counts = torch.zeros(n_params, dtype=torch.long, device=self.device)
        else:
            elem_counts = None

        for param_idx, _, _, _, grad_slice in entries:
            g_f64 = grad_slice.detach().to(torch.float64)
            grad_sq[param_idx] += g_f64.pow(2).sum()
            if elem_counts is not None:
                elem_counts[param_idx] += grad_slice.numel()

        if _dist_active(self.world):
            dist.all_reduce(grad_sq, op=dist.ReduceOp.SUM)
            if elem_counts is not None:
                dist.all_reduce(elem_counts, op=dist.ReduceOp.SUM)

        if elem_counts is not None:
            expected_counts = torch.tensor(
                [p.numel() for _, p in self._ordered_params],
                dtype=torch.long,
                device=self.device,
            )
            if not torch.equal(elem_counts, expected_counts):
                mismatch = (elem_counts != expected_counts).nonzero(as_tuple=False).flatten()[:5].tolist()
                details = [
                    f"{self._ordered_params[i][0]}({elem_counts[i].item()}!={expected_counts[i].item()})"
                    for i in mismatch
                ]
                raise RuntimeError(f"DGG ZeRO-2 partition coverage mismatch: {', '.join(details)}")
            self._verified_coverage = True

        full_grad_norms = grad_sq.sqrt()
        nonzero_grad_count = int((full_grad_norms > 0).sum().item())
        if nonzero_grad_count == 0:
            # All gradients are zero across all ranks on this step; return symmetrically.
            return True

        modified_mask = torch.zeros(n_params, dtype=torch.int32, device=self.device)
        self.local_slices_seen += len(entries)
        self.params_seen += n_params

        for param_idx, name, param, offset, grad_slice in entries:
            grad_norm = float(full_grad_norms[param_idx].item())
            if grad_norm == 0.0:
                continue
            anchor = self.guidance.history[name]
            if anchor.device != param.device or anchor.dtype != param.dtype:
                anchor = anchor.to(device=param.device, dtype=param.dtype)
                self.guidance.history[name] = anchor
            # Compute displacement in at least float32 (preserving float64 in tests)
            # to avoid bf16 cancellation near anchor, matching exact full-tensor DGG.
            calc_dtype = torch.promote_types(param.dtype, torch.float32)
            delta_full = param.detach().to(calc_dtype) - anchor.to(calc_dtype)
            delta_norm = float(delta_full.to(torch.float64).norm().item())
            if delta_norm == 0.0:
                continue
            scale = min(1.0, grad_norm / delta_norm)
            numel = grad_slice.numel()
            delta_slice = delta_full.contiguous().view(-1).narrow(0, offset, numel).view_as(grad_slice)
            grad_slice.add_(delta_slice.to(dtype=grad_slice.dtype), alpha=scale)
            modified_mask[param_idx] = 1
            self.local_slices_modified += 1

        if _dist_active(self.world):
            dist.all_reduce(modified_mask, op=dist.ReduceOp.MAX)
        self.params_modified += int(modified_mask.sum().item())
        return True

    @contextmanager
    def install(self):
        optimizer = self.engine.optimizer
        if optimizer is None or not callable(getattr(optimizer, "step", None)):
            raise RuntimeError("Optimizer-step DGG requires an initialized DeepSpeed optimizer with step()")
        if getattr(optimizer, "_mcit_dgg_step_hook_active", False):
            raise RuntimeError("DGG optimizer-step hook already installed")
        had_instance_method = "step" in vars(optimizer)
        old_instance_method = vars(optimizer).get("step")
        original = optimizer.step

        def wrapped_step(*args, **kwargs):
            self.apply_before_step()
            return original(*args, **kwargs)

        optimizer._mcit_dgg_step_hook_active = True
        optimizer.step = wrapped_step
        try:
            yield
        finally:
            if had_instance_method:
                optimizer.step = old_instance_method
            else:
                del optimizer.step
            del optimizer._mcit_dgg_step_hook_active

    def evidence(self) -> dict[str, Any]:
        local = {
            "optimizer_steps": self.steps,
            "bernoulli_successes": self.applied,
            "local_slices_seen": self.local_slices_seen,
            "local_slices_modified": self.local_slices_modified,
        }
        if _dist_active(self.world):
            by_rank: list[dict[str, Any] | None] = [None] * self.world
            dist.all_gather_object(by_rank, local)
        else:
            by_rank = [local]
        return {
            "guidance_mode": "optimizer_step",
            "optimizer_steps": self.steps,
            "bernoulli_successes": self.applied,
            "gradient_tensors_seen": self.params_seen,
            "gradient_tensors_modified": self.params_modified,
            "world_size": self.world,
            "by_rank": by_rank,
        }


# Backward-compatible alias for existing imports.
DistributedGuidance = StepGuidance
