# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Two-phase routed MR-LoRA inference for general video benchmarks."""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ...methods._mrlora.prompts import parse_single_router_label
from ...registry import CL_VISTA
from .protocol import ROUTER_LABELS
from .worker import (
    _cleanup_paths,
    _shard_bounds,
    _stop_processes,
    _visible_gpu_ids,
    media_file,
    report,
)

_DOMAIN_TO_TASK_ID: dict[str, int] = {
    domain: idx for idx, domain in enumerate(CL_VISTA.tasks, 1)
}
CL_VISTA_LABEL_TO_TASK_ID: dict[str, int] = {
    label: _DOMAIN_TO_TASK_ID[domain] for label, domain in ROUTER_LABELS.items()
}


def select_video_general_expert(
    raw_text: str,
    available_task_ids: list[int] | tuple[int, ...],
) -> tuple[int, str | None, str | None]:
    """Map CL-VISTA router text (A-H) to an available 1-based expert task_id with deterministic fallback."""
    available = sorted({int(tid) for tid in available_task_ids})
    if not available:
        raise ValueError("available_task_ids must be non-empty")
    fallback_tid = available[-1]

    if not (raw_text or "").strip():
        return fallback_tid, None, "empty_output"

    matched_label = parse_single_router_label(raw_text, CL_VISTA_LABEL_TO_TASK_ID)
    if matched_label is None:
        return fallback_tid, None, "unparsed_router_output"

    selected_tid = CL_VISTA_LABEL_TO_TASK_ID[matched_label]
    if selected_tid not in available:
        return fallback_tid, matched_label, "unavailable_expert"
    return selected_tid, matched_label, None


def summarize_routing(
    rows: list[dict[str, Any]],
    available_task_ids: list[int],
) -> dict[str, Any]:
    """Build a compact audit summary from routed general video prediction rows."""
    expert_counts = Counter(str(r["routed_expert"]) for r in rows)
    label_counts = Counter(str(r.get("router_label") or "") for r in rows if r.get("router_label"))
    fallback_counts = Counter(str(r["router_fallback"]) for r in rows if r.get("router_fallback"))
    return {
        "total": len(rows),
        "available_task_ids": sorted(available_task_ids),
        "expert_counts": dict(sorted(expert_counts.items(), key=lambda kv: int(kv[0]))),
        "label_counts": dict(sorted(label_counts.items())),
        "fallback_total": sum(fallback_counts.values()),
        "fallback_reasons": dict(sorted(fallback_counts.items())),
    }


def _build_shard_command(args: argparse.Namespace, shard_output: Path, num_chunks: int, chunk_idx: int) -> list[str]:
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "mcitlib.backbones.video.general_routed",
        "--backbone",
        args.backbone,
        "--base",
        str(args.base),
        "--router",
        str(args.router),
        "--expert-paths",
        args.expert_paths,
        "--media",
        str(args.media),
        "--questions",
        str(args.questions),
        "--answers",
        str(args.answers),
        "--predictions",
        str(shard_output),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--router-max-new-tokens",
        str(args.router_max_new_tokens),
        "--num-chunks",
        str(num_chunks),
        "--chunk-idx",
        str(chunk_idx),
        "--log-every",
        str(args.log_every),
    ]
    if getattr(args, "worker_seed", None) is not None:
        cmd.extend(["--worker-seed", str(args.worker_seed)])
    return cmd


def _run_sharded_routed_generate(
    args: argparse.Namespace,
    questions: list[dict[str, Any]],
    question_keys: list[tuple[type, Any]],
    available_task_ids: list[int],
    gpu_ids: list[str],
    *,
    popen_factory: Any = subprocess.Popen,
) -> None:
    n_shards = min(len(gpu_ids), len(questions))
    output = Path(args.predictions)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".partial.jsonl")
    if partial.exists():
        raise FileExistsError(f"Partial predictions already exist: {partial}")
    shard_paths = [output.with_name(f"{output.stem}.chunk{idx}of{n_shards}.jsonl") for idx in range(n_shards)]
    shard_partials = [p.with_suffix(".partial.jsonl") for p in shard_paths]
    _cleanup_paths([*shard_paths, *shard_partials])

    started = time.monotonic()
    report({
        "event": "routed_generation_sharded_start",
        "backbone": args.backbone,
        "total": len(questions),
        "num_chunks": n_shards,
        "gpus": gpu_ids[:n_shards],
        "predictions": str(output),
    })

    procs = []
    completed = False
    merged_rows: list[dict[str, Any]] = []
    try:
        for idx in range(n_shards):
            cmd = _build_shard_command(args, shard_paths[idx], n_shards, idx)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu_ids[idx], "MCITLIB_NO_VENDORED_PATH": "1"}
            procs.append(popen_factory(cmd, env=env))
        for idx, proc in enumerate(procs):
            rc = proc.wait()
            if rc != 0:
                _stop_processes(procs)
                raise RuntimeError(f"Routed inference shard {idx}/{n_shards} failed with exit code {rc}")
        expected_ids = [k[1] for k in question_keys]
        merged_count = 0
        try:
            with partial.open("x", encoding="utf-8") as out_handle:
                for shard_path in shard_paths:
                    with shard_path.open("r", encoding="utf-8") as in_handle:
                        for line in in_handle:
                            row = json.loads(line)
                            if merged_count >= len(expected_ids) or row["question_id"] != expected_ids[merged_count]:
                                raise RuntimeError(f"Sharded routed prediction order/ID mismatch at row {merged_count}")
                            out_handle.write(line if line.endswith("\n") else line + "\n")
                            merged_rows.append(row)
                            merged_count += 1
            if merged_count != len(expected_ids):
                raise RuntimeError(f"Sharded routed prediction count mismatch: got {merged_count}, expected {len(expected_ids)}")
            partial.rename(output)
        except Exception:
            _cleanup_paths([partial])
            raise
        completed = True
    finally:
        if not completed:
            _stop_processes(procs)
        _cleanup_paths([*shard_paths, *shard_partials])

    summary = summarize_routing(merged_rows, available_task_ids)
    output.with_name("routing_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report({
        "event": "generation_complete",
        "routed_mrlora": True,
        "count": len(questions),
        "num_chunks": n_shards,
        "elapsed_s": round(time.monotonic() - started, 2),
        "predictions": str(output),
        "routing_summary": summary,
    })


def _validate_lora_dir(path: Path, label: str) -> None:
    if not (path / "non_lora_trainables.bin").is_file() or not (path / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing {label} LoRA or projector state in {path}")


def _release_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _load_native_video_model(backbone: str, checkpoint: str | Path, base: str | Path):
    if backbone == "videollava":
        from videollava.model.builder import load_pretrained_model

        tokenizer, model, processor, _ = load_pretrained_model(
            str(checkpoint), str(base), "videollava-lora", device_map={"": "cuda:0"}, merge_adapter=True,
        )
        model.eval()
        return model, processor, tokenizer
    from videollama2 import model_init
    from videollama2.utils import disable_torch_init

    disable_torch_init()
    model, processor, tokenizer = model_init(
        str(checkpoint), str(base), device_map={"": "cuda:0"}, merge_adapter=True,
    )
    model.eval()
    return model, processor, tokenizer


def _infer_router_one(
    backbone: str,
    model: Any,
    processor: Any,
    tokenizer: Any,
    video_path: str,
    question: str,
    router_max_new_tokens: int,
) -> str:
    if backbone == "videollava":
        if int(router_max_new_tokens) != 16:
            raise ValueError(
                f"videollava native router helper fixes max_new_tokens=16; "
                f"unsupported --router-max-new-tokens={router_max_new_tokens}"
            )
        from videollava.eval.run_inference_video_qa_router import get_model_output

        router_args = SimpleNamespace(device="cuda:0")
        return get_model_output(model, processor["video"], tokenizer, video_path, question, router_args)
    from videollama2 import mm_infer
    from videollama2.eval.inference_video_qa_router import ROUTER_PROMPT_PREFIX, ROUTER_PROMPT_SUFFIX

    clip = processor["video"](video_path)
    if clip.ndim != 4 or clip.shape[0] != model.config.num_frames:
        raise ValueError(f"Unexpected router inference frame tensor: {clip.shape}")
    prompt = ROUTER_PROMPT_PREFIX + question + ROUTER_PROMPT_SUFFIX
    return mm_infer(
        clip, prompt, model=model, tokenizer=tokenizer, modal="video",
        do_sample=False, max_new_tokens=router_max_new_tokens,
    )


def _infer_expert_one(
    backbone: str,
    model: Any,
    processor: Any,
    tokenizer: Any,
    video_path: str,
    question: str,
    max_new_tokens: int,
) -> str:
    if backbone == "videollava":
        from videollava.eval.run_inference_video_qa import get_model_output

        infer_args = SimpleNamespace(device="cuda:0", max_new_tokens=max_new_tokens)
        return get_model_output(model, processor["video"], tokenizer, video_path, question, infer_args)
    from videollama2 import mm_infer

    clip = processor["video"](video_path)
    if clip.ndim != 4 or clip.shape[0] != model.config.num_frames:
        raise ValueError(f"Unexpected expert inference frame tensor: {clip.shape}")
    return mm_infer(
        clip, question, model=model, tokenizer=tokenizer, modal="video",
        do_sample=False, max_new_tokens=max_new_tokens,
    )


def run_two_phase_shard(
    args: argparse.Namespace,
    shard_questions: list[dict[str, Any]],
    shard_keys: list[tuple[type, Any]],
    answer_map: dict[tuple[type, Any], Any],
    expert_paths: dict[int, Path],
    total_questions: int,
    *,
    loader: Any = _load_native_video_model,
    router_infer: Any = _infer_router_one,
    expert_infer: Any = _infer_expert_one,
) -> list[dict[str, Any]]:
    """Run Phase 1 (router once) and Phase 2 (each selected expert once) on one shard."""
    available_task_ids = sorted(expert_paths)
    extensions = (".mp4", ".avi", ".mov", ".mkv") if args.backbone == "videollava" else (".mp4", ".webm", ".avi", ".mov", ".mkv")
    chunk_label = f"{args.chunk_idx + 1}/{args.num_chunks}"
    video_paths = [str(media_file(args.media, sample["video_name"], extensions)) for sample in shard_questions]

    # Phase 1: load router once and route every sample in this shard.
    router_model, router_processor, router_tokenizer = loader(args.backbone, args.router, args.base)
    routing_decisions: list[tuple[int, str | None, str, str | None]] = []
    grouped: dict[int, list[int]] = defaultdict(list)
    route_started = time.monotonic()
    for local_idx, (sample, video_path) in enumerate(zip(shard_questions, video_paths, strict=True)):
        router_raw = router_infer(
            args.backbone,
            router_model,
            router_processor,
            router_tokenizer,
            video_path,
            sample["question"],
            args.router_max_new_tokens,
        )
        expert_id, label, fallback_reason = select_video_general_expert(router_raw, available_task_ids)
        routing_decisions.append((expert_id, label, router_raw, fallback_reason))
        grouped[expert_id].append(local_idx)
        done = local_idx + 1
        if done == 1 or done % args.log_every == 0 or done == len(shard_questions):
            elapsed = time.monotonic() - route_started
            report({
                "event": "mrlora_route_progress",
                "backbone": args.backbone,
                "chunk": chunk_label,
                "done": done,
                "total": len(shard_questions),
                "elapsed_s": round(elapsed, 1),
            })
    del router_model, router_processor, router_tokenizer
    _release_cuda()

    report({
        "event": "mrlora_routing_complete",
        "backbone": args.backbone,
        "chunk": chunk_label,
        "total": len(shard_questions),
        "expert_counts": {str(k): len(v) for k, v in sorted(grouped.items())},
        "fallbacks": sum(1 for _, _, _, fb in routing_decisions if fb),
    })

    # Phase 2: load each selected expert at most once and answer its assigned samples.
    ordered_rows: list[dict[str, Any] | None] = [None] * len(shard_questions)
    infer_started = time.monotonic()
    completed = 0
    for expert_id in sorted(grouped):
        model, processor, tokenizer = loader(args.backbone, expert_paths[expert_id], args.base)
        for local_idx in grouped[expert_id]:
            sample = shard_questions[local_idx]
            qid = shard_keys[local_idx]
            video_path = video_paths[local_idx]
            pred = expert_infer(
                args.backbone,
                model,
                processor,
                tokenizer,
                video_path,
                sample["question"],
                args.max_new_tokens,
            )
            _eid, label, router_raw, fallback_reason = routing_decisions[local_idx]
            row: dict[str, Any] = {
                "id": qid[1],
                "question_id": qid[1],
                "question": sample["question"],
                "answer": answer_map[qid],
                "pred": pred,
                "routed_expert": expert_id,
                "router_label": label,
                "router_raw": router_raw,
            }
            if fallback_reason:
                row["router_fallback"] = fallback_reason
            ordered_rows[local_idx] = row
            completed += 1
            if completed == 1 or completed % args.log_every == 0 or completed == len(shard_questions):
                elapsed = time.monotonic() - infer_started
                s_per_item = elapsed / completed
                report({
                    "event": "eval_progress",
                    "backbone": args.backbone,
                    "chunk": chunk_label,
                    "expert": expert_id,
                    "done": completed,
                    "total": len(shard_questions),
                    "global_total": total_questions,
                    "qid": qid[1],
                    "elapsed_s": round(elapsed, 1),
                    "s_per_item": round(s_per_item, 2),
                    "eta_s": round(s_per_item * (len(shard_questions) - completed), 1),
                })
        del model, processor, tokenizer
        _release_cuda()

    if any(row is None for row in ordered_rows):
        raise RuntimeError("Incomplete two-phase routed shard predictions")
    return [row for row in ordered_rows if row is not None]


def generate_routed(args: argparse.Namespace) -> None:
    if args.log_every < 1:
        raise ValueError(f"--log-every must be >= 1, got {args.log_every}")
    if args.max_new_tokens < 1 or args.router_max_new_tokens < 1:
        raise ValueError("--max-new-tokens and --router-max-new-tokens must be >= 1")
    if args.backbone == "videollava" and int(args.router_max_new_tokens) != 16:
        raise ValueError(
            f"videollava native router helper fixes max_new_tokens=16; "
            f"unsupported --router-max-new-tokens={args.router_max_new_tokens}"
        )

    raw_experts = json.loads(args.expert_paths)
    if not isinstance(raw_experts, dict) or not raw_experts:
        raise ValueError("--expert-paths must be a non-empty JSON object mapping task_id to checkpoint path")
    expert_paths = {int(k): Path(v) for k, v in raw_experts.items()}
    available_task_ids = sorted(expert_paths)

    _validate_lora_dir(Path(args.router), "router")
    for tid, path in sorted(expert_paths.items()):
        _validate_lora_dir(path, f"expert task{tid}")

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    answers = json.loads(Path(args.answers).read_text(encoding="utf-8"))
    answer_map = {(type(row["question_id"]), row["question_id"]): row["answer"] for row in answers}
    question_keys = [(type(row["question_id"]), row["question_id"]) for row in questions]
    if (
        len(question_keys) != len(questions)
        or len(set(question_keys)) != len(question_keys)
        or set(question_keys) != answer_map.keys()
        or len(answers) != len(answer_map)
    ):
        raise ValueError("Question/answer IDs do not pair uniquely")

    start, end = _shard_bounds(len(questions), args.num_chunks, args.chunk_idx)
    if args.num_chunks == 1:
        gpu_ids = _visible_gpu_ids()
        if len(gpu_ids) > 1 and len(questions) > 1:
            _run_sharded_routed_generate(args, questions, question_keys, available_task_ids, gpu_ids)
            return

    shard_questions = questions[start:end]
    shard_keys = question_keys[start:end]
    rows = run_two_phase_shard(args, shard_questions, shard_keys, answer_map, expert_paths, len(questions))

    output = Path(args.predictions)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".partial.jsonl")
    with partial.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    partial.rename(output)

    complete_event: dict[str, Any] = {
        "event": "generation_complete",
        "routed_mrlora": True,
        "count": len(rows),
        "predictions": str(output),
    }
    if args.num_chunks > 1:
        complete_event["chunk"] = f"{args.chunk_idx + 1}/{args.num_chunks}"
    else:
        summary = summarize_routing(rows, available_task_ids)
        output.with_name("routing_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        complete_event["routing_summary"] = summary
    report(complete_event)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", required=True, choices=("videollava", "videollama2"))
    parser.add_argument("--base", required=True)
    parser.add_argument("--router", required=True)
    parser.add_argument("--expert-paths", required=True)
    parser.add_argument("--media", required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--answers", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--router-max-new-tokens", type=int, default=16)
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--worker-seed", type=int)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.worker_seed is not None:
        from transformers import set_seed

        set_seed(args.worker_seed)
    generate_routed(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
