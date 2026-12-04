# SPDX-License-Identifier: Apache-2.0
"""Run with torchrun on allocated GPUs to check DGG against a serial update."""
import os
from types import SimpleNamespace

import deepspeed
import torch
import torch.distributed as dist

from mcitlib.methods._dgg.core import GradientGuidance
from mcitlib.methods._dgg.runtime import DGGCallback


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    deepspeed.init_distributed(dist_backend="nccl")
    world, rank = dist.get_world_size(), dist.get_rank()
    if world not in (1, 2):
        raise ValueError("This numerical probe uses one or two GPUs")
    model = torch.nn.Linear(4, 1, bias=False).cuda().bfloat16()
    model.weight.data.fill_(0.25)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    config = {"bf16": {"enabled": True}, "train_micro_batch_size_per_gpu": 1,
              "gradient_accumulation_steps": 4 // world, "zero_allow_untested_optimizer": True,
              "zero_optimization": {"stage": 2, "overlap_comm": True, "contiguous_gradients": True}}
    engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config)
    anchor = {"weight": torch.full((1, 4), 0.125)}
    callback = DGGCallback(SimpleNamespace(model_wrapped=engine),
                           GradientGuidance(anchor, 1.0), allow_data_parallel=True)
    callback.on_train_begin(None, None, None)
    values = (1.0, -1.0, 0.125, 0.0)
    parameter = torch.nn.Parameter(torch.full((1, 4), 0.25, dtype=torch.float64))
    summed = torch.zeros_like(parameter)
    reference = GradientGuidance(anchor, 1.0)
    for value in values:
        parameter.grad = torch.full_like(parameter, value / len(values))
        reference.apply([("weight", parameter)])
        summed.add_(parameter.grad)
    expected = parameter.detach() - 0.5 * summed
    try:
        for value in values[rank::world]:
            batch = torch.full_like(model.weight, value)
            engine.backward(engine(batch).sum())
            engine.step()
        evidence = callback.evidence()
        observed = model.weight.detach().cpu().double()
        torch.testing.assert_close(observed, expected, rtol=0, atol=0.002)
        assert evidence["gradient_tensors_modified"] > 0
        if rank == 0:
            print("DGG ZeRO-2 numerical PASS", world, observed.tolist(), evidence, flush=True)
    finally:
        callback.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
