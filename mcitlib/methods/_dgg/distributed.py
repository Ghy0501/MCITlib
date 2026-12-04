# SPDX-License-Identifier: Apache-2.0
"""Apply DGG to each rank's logical microbatch before ZeRO partitions gradients."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from functools import partial

import numpy as np
import torch
import torch.distributed as dist


class DistributedGuidance:
    def __init__(self, engine, guidance):
        self.engine = engine
        self.guidance = guidance
        self.world = dist.get_world_size()
        if engine.world_size != self.world:
            raise RuntimeError("DGG requires a pure data-parallel process group")
        self.rank = dist.get_rank()
        self.device = next(engine.module.parameters()).device
        self.calls = self.applied = self.seen = 0
        self.changed = torch.zeros((), dtype=torch.long, device=self.device)
        self.active = False
        self.touched = set()

    def _begin_backward(self):
        # The Trainer checkpoints NumPy's per-rank RNG. Rank zero consumes one
        # draw per logical microbatch in round-major, rank-minor order.
        if self.rank == 0:
            draws = torch.as_tensor(np.random.binomial(1, self.guidance.probability, self.world),
                                    device=self.device, dtype=torch.uint8)
        else:
            draws = torch.empty(self.world, device=self.device, dtype=torch.uint8)
        dist.broadcast(draws, src=0)
        self.active = bool(draws[self.rank].item())
        self.calls += 1
        self.applied += int(self.active)
        self.touched.clear()

    @torch.no_grad()
    def _gradient(self, name, parameter, grad):
        if not self.active:
            return grad
        if name in self.touched:
            raise RuntimeError(f"DGG received multiple partial gradients for {name} in one backward")
        self.touched.add(name)
        anchor = self.guidance.history[name]
        if anchor.device != parameter.device or anchor.dtype != parameter.dtype:
            anchor = anchor.to(parameter)
            self.guidance.history[name] = anchor
        # At fixed global and per-device batch sizes, ZeRO divides the loss by
        # GAS, which is W times smaller than single-rank GAS. Correct in these
        # units; the subsequent DP average divides both terms by W.
        delta = (parameter.detach() - anchor) * self.world
        ratio_dtype = torch.promote_types(grad.dtype, torch.float32)
        delta_norm = delta.norm().to(ratio_dtype)
        grad_norm = grad.norm().to(ratio_dtype)
        denominator = torch.where(delta_norm == 0, torch.ones_like(delta_norm), delta_norm)
        scale = (grad_norm / denominator).clamp(max=1).to(delta.dtype)
        self.changed.add_((delta_norm > 0) & (grad_norm > 0))
        return grad + delta.mul_(scale)

    @contextmanager
    def install(self):
        optimizer = self.engine.optimizer
        original = optimizer.backward
        with ExitStack() as stack:
            for name, parameter in self.engine.module.named_parameters():
                if parameter.requires_grad:
                    if name not in self.guidance.history:
                        raise ValueError(f"Missing DGG anchor for {name}")
                    handle = parameter.register_hook(partial(self._gradient, name, parameter))
                    stack.callback(handle.remove)

            def backward(*args, **kwargs):
                self._begin_backward()
                try:
                    result = original(*args, **kwargs)
                    if self.active and not self.touched:
                        raise RuntimeError("DGG saw no local gradients before ZeRO reduction")
                    self.seen += len(self.touched)
                    return result
                finally:
                    self.active = False

            if "backward" in vars(optimizer):
                stack.callback(setattr, optimizer, "backward", original)
            else:
                stack.callback(delattr, optimizer, "backward")
            optimizer.backward = backward
            yield

    def evidence(self):
        local = {"backward_calls": self.calls, "bernoulli_successes": self.applied,
                 "gradient_tensors_seen": self.seen, "gradient_tensors_modified": self.changed.item()}
        by_rank = [None] * self.world
        dist.all_gather_object(by_rank, local)
        return {**{key: sum(rank[key] for rank in by_rank) for key in local},
                "world_size": self.world, "by_rank": by_rank}
