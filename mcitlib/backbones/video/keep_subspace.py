# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Build KeepLoRA input subspaces from native video-model weights or gradients."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset

from .expert_hooks import LLM_TARGETS

_GPU_HEADROOM_BYTES = 12 * 1024**3
_DIRECT_GPU_MULTIPLIER = 1.6
_DIST_TIMEOUT = timedelta(hours=2)


def directions(value, mode, *, threshold, rank, previous=None):
    activation = value.float().T
    if previous is not None:
        previous = previous.to(activation)
        residual = activation - previous.T @ (previous @ activation)
    else:
        residual = activation
    if mode == "fixed":
        vectors, _, _ = torch.svd_lowrank(residual, q=rank)
        return vectors.T
    vectors, singular, _ = torch.linalg.svd(residual, full_matrices=False)
    energy = singular.square().cumsum(dim=0)
    total = activation.square().sum()
    if total <= 0:
        raise ValueError("KeepLoRA cannot update a principal subspace from a zero matrix")
    if mode == "weights":
        retained = max(1, int((energy < threshold * total).sum()))
    else:
        represented = total - energy[-1] if previous is not None else 0
        retained = min(len(energy), int((energy + represented < threshold * total).sum()) + 1)
        if previous is not None and represented >= threshold * total:
            retained = 0
    basis = vectors[:, :retained].T
    if previous is not None:
        basis = torch.cat((previous, basis))[:activation.shape[0]]
    return basis


def _shard_indices(indices: list[int], rank: int, world_size: int) -> list[int]:
    if world_size <= 1:
        return list(indices)
    return list(indices[rank::world_size])


def _resolve_num_workers(world_size: int, sample_count: int, device: torch.device,
                         explicit: int | None = None) -> int:
    if explicit is not None:
        return max(0, int(explicit))
    env_val = os.environ.get("MCITLIB_KEEP_SUBSPACE_NUM_WORKERS")
    if env_val is not None and env_val.strip() != "":
        return max(0, int(env_val))
    if device.type != "cuda" or sample_count <= 1:
        return 0
    cpus = os.cpu_count() or 8
    return min(2, max(1, cpus // max(world_size * 2, 1)))


def _resolve_accum_mode(targets: dict[str, torch.nn.Parameter], device: torch.device,
                        requested: str = "auto") -> str:
    mode = requested
    if mode == "auto":
        env_mode = os.environ.get("MCITLIB_KEEP_SUBSPACE_ACCUM", "").strip().lower()
        if env_mode:
            mode = env_mode
    if mode not in {"auto", "gpu_hook", "gpu", "cpu"}:
        raise ValueError(f"Unsupported KeepLoRA accumulation mode: {mode}")
    has_hook = bool(targets) and all(
        hasattr(parameter, "register_post_accumulate_grad_hook") for parameter in targets.values()
    )
    if mode == "gpu_hook":
        return "gpu_hook" if has_hook else "gpu"
    if mode in {"gpu", "cpu"}:
        return mode
    if device.type != "cuda":
        return "cpu"
    target_fp32_bytes = sum(parameter.numel() * 4 for parameter in targets.values())
    try:
        free_bytes, _ = torch.cuda.mem_get_info(device)
    except Exception:
        return "cpu"
    if has_hook and free_bytes >= target_fp32_bytes + _GPU_HEADROOM_BYTES:
        return "gpu_hook"
    if free_bytes >= int(target_fp32_bytes * _DIRECT_GPU_MULTIPLIER) + _GPU_HEADROOM_BYTES:
        return "gpu"
    return "cpu"


def _resolve_world_size(mode: str, max_gpus: int | None = None) -> int:
    if mode == "weights":
        return 1
    if max_gpus is None:
        env_max = os.environ.get("MCITLIB_KEEP_SUBSPACE_MAX_GPUS")
        if env_max is not None and env_max.strip() != "":
            max_gpus = int(env_max)
    if not torch.cuda.is_available():
        return 1
    count = int(torch.cuda.device_count())
    if max_gpus is not None:
        count = min(count, max(1, int(max_gpus)))
    return max(1, count)


def video_gradients(
    model,
    loader,
    targets,
    device,
    ratio,
    *,
    rank: int = 0,
    world_size: int = 1,
    return_sum: bool = False,
    num_workers: int | None = None,
    accum_mode: str = "auto",
    log_every: int = 100,
    phase: str = "",
    move_batch_fn=None,
):
    if move_batch_fn is None:
        from .octopus_gpwc import move_batch as move_batch_fn

    original = loader.dataset
    indices = torch.linspace(0, len(original) - 1, max(1, int(len(original) * ratio))).long().tolist()
    shard = _shard_indices(indices, rank, world_size)
    effective_mode = _resolve_accum_mode(targets, device, accum_mode)
    sum_device = device if effective_mode in {"gpu_hook", "gpu"} else torch.device("cpu")
    sums = {
        name: torch.zeros(parameter.shape, device=sum_device, dtype=torch.float32)
        for name, parameter in targets.items()
    }
    if not shard:
        return sums, indices

    workers = _resolve_num_workers(world_size, len(shard), device, num_workers)
    data = DataLoader(
        Subset(original, shard),
        batch_size=1,
        collate_fn=loader.collate_fn,
        num_workers=workers,
        pin_memory=False,
    )
    model.requires_grad_(False).train()
    for parameter in targets.values():
        parameter.requires_grad_(True)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    handles = []
    seen: set[str] = set()
    if effective_mode == "gpu_hook":
        def _make_hook(target_name: str):
            def _accumulate(param: torch.Tensor) -> None:
                if param.grad is not None:
                    sums[target_name].add_(param.grad)
                    seen.add(target_name)
                    param.grad = None
            return _accumulate

        for name, parameter in targets.items():
            handles.append(parameter.register_post_accumulate_grad_hook(_make_hook(name)))

    use_cpu_offload = (effective_mode == "cpu" and device.type == "cuda")
    started = time.monotonic()
    try:
        for count, batch in enumerate(data, 1):
            if effective_mode == "gpu_hook":
                seen.clear()
            grad_ctx = torch.autograd.graph.save_on_cpu(pin_memory=True) if use_cpu_offload else nullcontext()
            with grad_ctx:
                loss = model(**move_batch_fn(batch, device)).loss
                if not torch.isfinite(loss) or loss.item() <= 0:
                    raise RuntimeError("KeepLoRA received an invalid native video loss")
                loss.backward()
            if effective_mode == "gpu_hook":
                if len(seen) != len(targets):
                    missing = next(name for name in targets if name not in seen)
                    raise RuntimeError(f"No native video gradient for {missing}")
            elif effective_mode == "gpu":
                for name, parameter in targets.items():
                    if parameter.grad is None:
                        raise RuntimeError(f"No native video gradient for {name}")
                    sums[name].add_(parameter.grad)
            else:
                for name, parameter in targets.items():
                    if parameter.grad is None:
                        raise RuntimeError(f"No native video gradient for {name}")
                    sums[name].add_(parameter.grad.detach().to(device="cpu", dtype=torch.float32))
            model.zero_grad(set_to_none=True)
            if log_every > 0 and (count == 1 or count % log_every == 0 or count == len(shard)):
                elapsed = time.monotonic() - started
                s_per_item = elapsed / count
                print(json.dumps({
                    "event": "video_keeplora_grad_progress",
                    "phase": phase,
                    "rank": rank,
                    "world_size": world_size,
                    "done": count,
                    "total": len(shard),
                    "global_total": len(indices),
                    "accum_mode": effective_mode,
                    "num_workers": workers,
                    "elapsed_s": round(elapsed, 1),
                    "s_per_item": round(s_per_item, 3),
                    "eta_s": round(s_per_item * (len(shard) - count), 1),
                }), flush=True)
    finally:
        for handle in handles:
            handle.remove()

    if not return_sum:
        denom = float(len(shard))
        for tensor in sums.values():
            tensor.div_(denom)
    return sums, indices


def _all_reduce_means(
    sums: dict[str, torch.Tensor],
    device: torch.device,
    total_samples: int,
    rank: int,
    *,
    target_order: list[str] | None = None,
) -> dict[str, torch.Tensor] | None:
    reduced = {} if rank == 0 else None
    denom = float(total_samples)
    for name in sorted(sums.keys()):
        tensor = sums.pop(name)
        if tensor.device == device:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            if rank == 0:
                tensor.div_(denom)
                reduced[name] = tensor
            else:
                del tensor
        else:
            buf = tensor.to(device=device, dtype=torch.float32)
            del tensor
            dist.all_reduce(buf, op=dist.ReduceOp.SUM)
            if rank == 0:
                buf.div_(denom)
                reduced[name] = buf.to(device="cpu")
            del buf
    if rank != 0 or target_order is None:
        return reduced
    return {name: reduced[name] for name in target_order}


def _save_subspace(output: Path, result: dict, mode: str, indices: list[int], threshold: float) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(f".{output.name}.partial.{os.getpid()}.pt")
    try:
        with partial.open("xb") as handle:
            torch.save({
                "gradients": result,
                "source": mode,
                "rank_info": {k: len(v) for k, v in result.items()},
                "data_indices": indices,
                "energy_threshold": threshold,
            }, handle)
        if output.exists():
            raise FileExistsError(output)
        partial.rename(output)
    except Exception:
        partial.unlink(missing_ok=True)
        raise


def _stop_processes(procs: list[subprocess.Popen]) -> None:
    for proc in procs:
        if proc.poll() is None:
            proc.terminate()
    for proc in procs:
        if proc.poll() is None:
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
                proc.wait()


def _launch_distributed(world_size: int, output: Path, *, popen_factory=subprocess.Popen) -> None:
    local_tmp = "/tmp" if Path("/tmp").is_dir() and os.access("/tmp", os.W_OK) else None
    with tempfile.TemporaryDirectory(prefix="mcitlib_keep_subspace_", dir=local_tmp) as tmp_dir:
        rdzv_file = str(Path(tmp_dir) / "rdzv")
        procs: list[subprocess.Popen] = []
        completed = False
        try:
            for rank in range(world_size):
                cmd = [
                    sys.executable, "-m", "mcitlib.backbones.video.keep_subspace",
                    *sys.argv[1:],
                    "--worker-rank", str(rank),
                    "--worker-world-size", str(world_size),
                    "--rdzv-file", rdzv_file,
                ]
                child_env = os.environ.copy()
                for key in ("MASTER_ADDR", "MASTER_PORT", "RANK", "LOCAL_RANK", "WORLD_SIZE"):
                    child_env.pop(key, None)
                procs.append(popen_factory(cmd, env=child_env))
            while True:
                pending = False
                for rank, proc in enumerate(procs):
                    rc = proc.poll()
                    if rc is None:
                        pending = True
                    elif rc != 0:
                        _stop_processes(procs)
                        raise RuntimeError(
                            f"KeepLoRA subspace worker rank {rank}/{world_size} failed with exit code {rc}"
                        )
                if not pending:
                    break
                time.sleep(0.5)
            if not output.is_file():
                raise RuntimeError(f"KeepLoRA subspace distributed run did not write output: {output}")
            completed = True
        finally:
            if not completed:
                _stop_processes(procs)


def _run_worker(args, *, rank: int, world_size: int, rdzv_file: str | None) -> None:
    from .octopus_gpwc import build_runtime

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    torch.manual_seed(42)

    distributed = world_size > 1
    if distributed:
        if not rdzv_file:
            raise ValueError("Distributed KeepLoRA worker requires --rdzv-file")
        dist.init_process_group(
            backend="nccl",
            init_method=f"file://{rdzv_file}",
            rank=rank,
            world_size=world_size,
            timeout=_DIST_TIMEOUT,
        )

    try:
        model, loader = build_runtime(args.backbone, args, device, differentiable_tower=False)
        targets = {
            key: parameter for key, parameter in model.named_parameters()
            if key.endswith(".weight") and re.fullmatch(LLM_TARGETS, key.removesuffix(".weight"))
        }
        if len(targets) != 224:
            raise ValueError(f"Expected 224 native language weights, got {len(targets)}")
        target_order = list(targets.keys())
        previous = torch.load(args.previous, map_location="cpu")["gradients"] if (args.previous and rank == 0) else None
        if previous is not None and previous.keys() != targets.keys():
            raise ValueError("KeepLoRA previous subspace has different language targets")

        if args.mode == "weights":
            values, indices = targets, []
        else:
            local_values, indices = video_gradients(
                model,
                loader,
                targets,
                device,
                args.ratio,
                rank=rank,
                world_size=world_size,
                return_sum=distributed,
                phase=args.mode,
            )
            del model, loader, targets
            torch.cuda.empty_cache()
            if distributed:
                values = _all_reduce_means(
                    local_values, device, len(indices), rank, target_order=target_order
                )
                dist.barrier()
            else:
                values = local_values

        if distributed:
            dist.destroy_process_group()
            distributed = False

        if rank != 0:
            return

        # Match single-GPU SVD seed sequence layer by layer on rank 0.
        torch.manual_seed(42)
        result = {}
        for index, name in enumerate(target_order, 1):
            tensor = values.pop(name) if args.mode != "weights" else values[name]
            with torch.no_grad():
                result[name] = directions(
                    tensor.detach().to(device), args.mode, threshold=args.threshold, rank=args.rank,
                    previous=previous[name] if previous is not None else None,
                ).to(device="cpu", dtype=torch.bfloat16).contiguous()
            del tensor
            if index % 16 == 0:
                print(json.dumps({"event": "video_keeplora_svd_progress", "phase": args.mode,
                                  "completed": index, "total": len(target_order)}), flush=True)
        _save_subspace(args.output, result, args.mode, indices, args.threshold)
        print(json.dumps({
            "event": "video_keeplora_subspace",
            "mode": args.mode,
            "samples": len(indices),
            "layers": len(result),
            "world_size": world_size,
            "output": str(args.output),
        }), flush=True)
    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", required=True, choices=("videollava", "videollama2"))
    for field in ("base", "train", "media"):
        parser.add_argument(f"--{field}", required=True)
    parser.add_argument("--mode", required=True, choices=("weights", "fixed", "energy"))
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=.99)
    parser.add_argument("--ratio", type=float, default=.1)
    parser.add_argument("--worker-rank", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-world-size", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--rdzv-file", type=str, default=None, help=argparse.SUPPRESS)
    parser.set_defaults(logical_batch=1)
    args = parser.parse_args()
    if not (0 < args.threshold <= 1 and 0 < args.ratio <= 1 and args.rank > 0):
        parser.error("invalid SVD or extraction budget")
    if (args.mode != "weights") != bool(args.previous):
        parser.error("gradient SVD requires a previous principal subspace")
    if args.output.exists():
        raise FileExistsError(args.output)

    if args.worker_rank is not None:
        world_size = int(args.worker_world_size or 1)
        if not (0 <= args.worker_rank < world_size):
            parser.error("invalid worker rank or world size")
        _run_worker(args, rank=args.worker_rank, world_size=world_size, rdzv_file=args.rdzv_file)
        return

    world_size = _resolve_world_size(args.mode)
    if world_size > 1:
        _launch_distributed(world_size, args.output)
    else:
        _run_worker(args, rank=0, world_size=1, rdzv_file=None)


if __name__ == "__main__":
    main()
