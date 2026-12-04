# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Standalone CL-MoE momentum merge CLI (MCITlib equivalent of official statistic.py + params.py)."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from .state import (
    DEFAULT_BETA,
    DEFAULT_GAMMA,
    DEFAULT_TOP_K,
    build_next_state,
    load_adapter_state_dict,
    load_clmoe_state,
    momentum_merge_state_dict,
    save_clmoe_artifacts,
)


def _counts_from_file(path: Path, expert_num: int) -> tuple[list[int], int]:
    counts = [0] * expert_num
    tied = 0
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or ":" not in line:
            continue
        idx_str, num_str = line.split(":", 1)
        idx, num = int(idx_str), int(num_str)
        if idx == -1:
            tied += num
        elif 0 <= idx < expert_num:
            counts[idx] += num
    return counts, tied


def merge_checkpoints(
    prev_checkpoint: str | Path,
    curr_checkpoint: str | Path,
    output_dir: str | Path,
    *,
    task_id: int,
    top_k: int = DEFAULT_TOP_K,
    gamma: float = DEFAULT_GAMMA,
    beta: float = DEFAULT_BETA,
    counts_file: str | Path | None = None,
) -> dict:
    prev_dir = Path(prev_checkpoint)
    curr_dir = Path(curr_checkpoint)
    out_dir = Path(output_dir)

    adapter_cfg = json.loads((curr_dir / "adapter_config.json").read_text(encoding="utf-8"))
    expert_num = int(adapter_cfg["expert_num"])
    prev_state = load_clmoe_state(prev_dir)
    curr_state = load_clmoe_state(curr_dir)

    if counts_file is not None:
        counts, tied = _counts_from_file(Path(counts_file), expert_num)
        total = sum(counts)
        weights = [c / total for c in counts] if total > 0 else [1.0 / expert_num] * expert_num
        ranked = sorted(range(expert_num), key=lambda i: (-counts[i], -weights[i], i))
        summary = {
            "task_id": task_id,
            "expert_num": expert_num,
            "top_k": min(top_k, expert_num),
            "expert_counts": counts,
            "tied_count": tied,
            "router_tokens": total,
            "top_experts": ranked[:min(top_k, expert_num)],
            "router_weights": weights,
            "anchor": None,
        }
    elif curr_state is not None:
        task_key = str(curr_state.get("task_id", task_id))
        summary = {
            "task_id": task_id,
            "expert_num": expert_num,
            "top_k": min(top_k, expert_num),
            "expert_counts": curr_state.get("expert_counts", [0] * expert_num),
            "tied_count": curr_state.get("tied_count", 0),
            "router_tokens": curr_state.get("router_tokens", 0),
            "top_experts": curr_state.get("current_experts") or (curr_state.get("task_experts") or {}).get(task_key, list(range(min(top_k, expert_num)))),
            "router_weights": (curr_state.get("task_router_weights") or {}).get(task_key, [1.0 / expert_num] * expert_num),
            "anchor": (curr_state.get("task_anchors") or {}).get(task_key),
        }
    else:
        raise FileNotFoundError(f"No clmoe_state.json or --counts-file available for {curr_dir}")

    next_state, momentum_weights = build_next_state(
        prev_state,
        summary,
        task_id=task_id,
        expert_num=expert_num,
        top_k=min(top_k, expert_num),
        gamma=gamma,
        beta=beta,
    )
    prev_weights = load_adapter_state_dict(prev_dir)
    curr_weights = load_adapter_state_dict(curr_dir)
    merged_weights, updated = momentum_merge_state_dict(prev_weights, curr_weights, momentum_weights)

    if out_dir.resolve() != curr_dir.resolve():
        out_dir.mkdir(parents=True, exist_ok=True)
        for item in curr_dir.iterdir():
            if item.is_file() and item.name not in {"adapter_model.bin", "adapter_model.safetensors"}:
                shutil.copy2(item, out_dir / item.name)

    target_bin = out_dir / "adapter_model.bin"
    tmp_bin = out_dir / "adapter_model.bin.tmp"
    torch.save(merged_weights, tmp_bin)
    tmp_bin.replace(target_bin)
    save_clmoe_artifacts(out_dir, next_state, summary)
    return {"updated_tensors": updated, "momentum_weights": momentum_weights, "state": next_state}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CL-MoE Dynamic Momentum MoE (MMoE) checkpoint merge.")
    parser.add_argument("--prev-checkpoint", required=True)
    parser.add_argument("--curr-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument("--beta", type=float, default=DEFAULT_BETA)
    parser.add_argument("--counts-file", default=None)
    args = parser.parse_args(argv)
    result = merge_checkpoints(
        args.prev_checkpoint,
        args.curr_checkpoint,
        args.output_dir,
        task_id=args.task_id,
        top_k=args.top_k,
        gamma=args.gamma,
        beta=args.beta,
        counts_file=args.counts_file,
    )
    print(json.dumps({
        "updated_tensors": result["updated_tensors"],
        "momentum_weights": result["momentum_weights"],
        "current_experts": result["state"]["current_experts"],
        "history_experts": result["state"]["history_experts"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
