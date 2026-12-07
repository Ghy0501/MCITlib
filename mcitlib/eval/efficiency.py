# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Reviewer-grade wall-clock, GPU-hour, and throughput efficiency telemetry."""
from __future__ import annotations

import ast
import json
import math
import os
import re
import subprocess
from collections import defaultdict
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

_INCLUDE_RE = re.compile(r"^localhost:([0-9]+(?:,[0-9]+)*)$")
_EVAL_POST_SUBSTRINGS = (
    "mcitlib.eval.chunks",
    "mcitlib.eval.general",
    "router_results",
    "router_join",
    "score_client.py",
    "general_score",
)
_OCTOPUS_CPU_KINDS = {"octopus_first_copy", "octopus_budget", "octopus_cleanup"}
_AUX_GPU_KINDS = {
    "sefe_keys",
    "merge",
    "keeplora_weights",
    "keeplora_fixed",
    "keeplora_energy",
    "dgg_replay",
    "octopus_gpwc",
}


def _flag_value(argv: Sequence[str], flag: str) -> str | None:
    for index, token in enumerate(argv[:-1]):
        if token == flag:
            return argv[index + 1]
        if token.startswith(flag + "="):
            return token.split("=", 1)[1]
    return None


def _eval_runner_basename(command: dict[str, Any], argv: Sequence[str]) -> str:
    metadata = command.get("metadata") or {}
    target = str(metadata.get("eval_target") or "")
    if target:
        return target.rsplit(".", 1)[-1]
    for index, token in enumerate(argv[:-1]):
        if token == "mcitlib.backbones.llava.eval_runners.entry":
            return str(argv[index + 1]).rsplit(".", 1)[-1]
    return ""


def classify_step(command: dict[str, Any], executed_argv: Sequence[str] | None = None) -> tuple[str, str, bool]:
    """Classify one step into (phase, subphase, uses_gpu_by_nature)."""
    kind = str(command.get("kind") or "")
    sequence = str(command.get("sequence") or "train")
    metadata = command.get("metadata") or {}
    argv = [str(tok) for tok in (executed_argv if executed_argv is not None else command.get("argv") or [])]
    argv_text = " ".join(argv)

    if kind == "train":
        subphase = "train_method_stage" if sequence in {"router", "pclr_integration", "octopus_stage2"} else "train_core"
        return "train", subphase, True

    # Identify CPU merge/scoring/validation steps first so they never accrue GPU-hours
    # even when a runner populates CUDA_VISIBLE_DEVICES on every command.
    if metadata.get("merge_chunks") is True or "merge-expected-chunks" in argv_text:
        return "eval_post", "eval_merge", False
    if kind in {"score", "score_mcqa", "score_mixed"}:
        return "eval_post", "eval_score", False
    # Repaired plans tag prediction shards as well as scoring and selection commands.
    prediction_shard = kind == "eval" and "--question-file" in argv and "--answers-file" in argv
    if metadata.get("validation_fix") and not prediction_shard:
        validation_fix = str(metadata["validation_fix"])
        sub = "eval_merge" if "selection" in validation_fix or "join" in validation_fix else "eval_score"
        return "eval_post", sub, False
    if "mcitlib.eval.chunks" in argv_text:
        return "eval_post", "eval_merge", False
    if "mcitlib.eval.general" in argv_text:
        return "eval_post", "eval_merge" if " merge " in f" {argv_text} " else "eval_score", False
    if "router_join" in argv_text or (kind == "route" and "router_join" in argv_text):
        return "eval_post", "eval_merge", False
    if any(token in argv_text for token in _EVAL_POST_SUBSTRINGS):
        return "eval_post", "eval_score", False

    runner_name = _eval_runner_basename(command, argv)
    if kind == "eval" and runner_name.startswith("eval_"):
        return "eval_post", "eval_score", False

    if kind in {"generate", "route"}:
        is_router = kind == "route" or bool(metadata.get("router")) or sequence == "router"
        return "eval_infer", ("eval_infer_router" if is_router else "eval_infer_core"), True

    if kind == "eval":
        is_router = sequence == "router" or "router" in runner_name.lower() or bool(metadata.get("router"))
        return "eval_infer", ("eval_infer_router" if is_router else "eval_infer_core"), True

    if kind in _OCTOPUS_CPU_KINDS or "mcitlib.methods._octopus.workflow" in argv_text:
        return "train_aux", "octopus_cpu", False

    if kind in _AUX_GPU_KINDS or kind == "extra":
        if "key_elements.py" in argv_text or kind == "sefe_keys":
            return "train_aux", "sefe_keys", True
        if "_sefe/merge.py" in argv_text or "_keeplora/merge.py" in argv_text or kind == "merge":
            return "train_aux", "merge", True
        if "_keeplora.extract" in argv_text or kind in {"keeplora_weights", "keeplora_fixed", "keeplora_energy"}:
            return "train_aux", "keeplora_extract", True
        if "_dgg.replay" in argv_text or kind == "dgg_replay":
            return "train_aux", "dgg_replay", True
        if "_octopus.gpwc" in argv_text or kind == "octopus_gpwc":
            return "train_aux", "octopus_gpwc", True
        return "train_aux", kind or "extra", True

    has_cuda_mask = bool((command.get("env") or {}).get("CUDA_VISIBLE_DEVICES"))
    has_deepspeed = "deepspeed" in argv_text
    return "other", kind or "other", (has_cuda_mask or has_deepspeed)


def dgg_inference_gpu_count(command, log_path):
    target = (command.get("metadata") or {}).get("eval_target")
    if target != "mcitlib.methods._dgg.eval_runners.model_others" or not log_path:
        return None
    try:
        with Path(log_path).open("rb") as handle:
            match = re.search(rb"^\[DGG inference\] GPUs=(\d+(?:,\d+)+) questions=\d+\s*$",
                              handle.read(8192), re.MULTILINE)
    except OSError:
        return None
    return len(match[1].split(b",")) if match else None


def infer_step_gpu_count(
    command: dict[str, Any],
    executed_argv: Sequence[str] | None,
    uses_gpu_by_nature: bool,
) -> tuple[int, str]:
    """Resolve the active GPU count allocated to one step."""
    if not uses_gpu_by_nature:
        return 0, "cpu_step"

    for argv in (executed_argv, command.get("argv")):
        if not argv:
            continue
        tokens = [str(tok) for tok in argv]
        include_val = _flag_value(tokens, "--include")
        if include_val:
            match = _INCLUDE_RE.fullmatch(include_val.strip())
            if match:
                slots = {slot for slot in match.group(1).split(",") if slot}
                if slots:
                    return len(slots), "deepspeed_include"
        num_gpus_val = _flag_value(tokens, "--num_gpus")
        if num_gpus_val and num_gpus_val.isdigit() and int(num_gpus_val) > 0:
            return int(num_gpus_val), "deepspeed_num_gpus"

    cuda_mask = str((command.get("env") or {}).get("CUDA_VISIBLE_DEVICES") or "").strip()
    if cuda_mask:
        devices = [item.strip() for item in cuda_mask.split(",") if item.strip() and item.strip() != "-1"]
        if devices:
            return len(devices), "cuda_visible_devices"

    return 1, "single_gpu_default"


def parse_trainer_metrics_from_log(log_path: str | Path | None) -> dict[str, float] | None:
    """Parse final HuggingFace Trainer summary metrics from the tail of a training log."""
    if not log_path:
        return None
    path = Path(log_path)
    if not path.is_file():
        return None
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 65536))
            tail = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return None

    for line in reversed(tail.splitlines()):
        if "'train_runtime'" not in line and '"train_runtime"' not in line:
            continue
        start = line.find("{")
        end = line.rfind("}")
        if start < 0 or end <= start:
            continue
        try:
            payload = ast.literal_eval(line[start : end + 1])
        except (SyntaxError, ValueError):
            continue
        if not isinstance(payload, dict) or "train_runtime" not in payload:
            continue
        mapping = {
            "train_runtime": "trainer_runtime_seconds",
            "train_samples_per_second": "train_samples_per_second",
            "train_steps_per_second": "train_steps_per_second",
            "epoch": "train_epochs",
            "train_loss": "train_loss",
        }
        parsed: dict[str, float] = {}
        for src_key, dst_key in mapping.items():
            val = payload.get(src_key)
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                parsed[dst_key] = float(val)
        if "trainer_runtime_seconds" in parsed:
            return parsed
    return None


def extract_eval_output_path(command: dict[str, Any]) -> Path | None:
    """Extract the JSONL prediction output path for an eval inference step."""
    argv = [str(tok) for tok in (command.get("argv") or [])]
    for flag in ("--answers-file", "--predictions"):
        val = _flag_value(argv, flag)
        if val:
            return Path(val)
    return None


def count_jsonl_samples(path: str | Path | None) -> int | None:
    """Count non-empty JSONL lines in an existing output file."""
    if not path:
        return None
    target = Path(path)
    if not target.is_file():
        return None
    try:
        with target.open("r", encoding="utf-8", errors="replace") as handle:
            return sum(1 for line in handle if line.strip())
    except OSError:
        return None


@lru_cache(maxsize=1)
def detect_hardware() -> dict[str, Any]:
    """Detect local GPU model, driver version, and CPU count once per process."""
    hardware: dict[str, Any] = {
        "gpu_model": None,
        "gpu_count_detected": 0,
        "driver_version": None,
        "cpu_count": os.cpu_count(),
    }
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return hardware
    if proc.returncode != 0 or not proc.stdout.strip():
        return hardware
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    models = []
    driver = None
    for line in lines:
        parts = [part.strip() for part in line.split(",")]
        if parts and parts[0]:
            models.append(parts[0])
        if len(parts) > 1 and parts[1] and driver is None:
            driver = parts[1]
    hardware["gpu_count_detected"] = len(lines)
    if models:
        unique = list(dict.fromkeys(models))
        hardware["gpu_model"] = unique[0] if len(unique) == 1 else ", ".join(unique)
    hardware["driver_version"] = driver
    return hardware


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _normalized_record(marker: dict[str, Any]) -> dict[str, Any]:
    command = marker.get("command") or {}
    executed_argv = marker.get("executed_argv")
    phase, subphase, uses_gpu_default = classify_step(command, executed_argv)
    # Recompute gpu_count cleanly so legacy markers and overridden CPU rules never drift.
    stored_gpu_count = marker.get("gpu_count")
    if isinstance(stored_gpu_count, int) and stored_gpu_count >= 0 and (stored_gpu_count > 0) == uses_gpu_default:
        gpu_count = stored_gpu_count
        gpu_count_source = str(marker.get("gpu_count_source") or "recorded")
    else:
        gpu_count, gpu_count_source = infer_step_gpu_count(command, executed_argv, uses_gpu_default)
    # In-flight runners can have recorded the outer single-shard CUDA mask.
    if gpu_count == 1:
        shards = dgg_inference_gpu_count(command, marker.get("log"))
        if shards:
            gpu_count, gpu_count_source = shards, "dgg_inference_shards"

    start_dt = _parse_iso(marker.get("started_at"))
    end_dt = _parse_iso(marker.get("finished_at"))
    stored_dur = marker.get("duration_seconds")
    if isinstance(stored_dur, (int, float)) and math.isfinite(float(stored_dur)) and float(stored_dur) >= 0.0:
        duration_seconds = float(stored_dur)
        if end_dt is None and start_dt is not None:
            end_dt = start_dt + timedelta(seconds=duration_seconds)
        elif start_dt is not None and end_dt is None:
            end_dt = start_dt + timedelta(seconds=duration_seconds)
    elif start_dt is not None and end_dt is not None:
        duration_seconds = max(0.0, (end_dt - start_dt).total_seconds())
    else:
        duration_seconds = 0.0

    trainer_metrics = marker.get("trainer_metrics")
    if trainer_metrics is None and phase == "train":
        trainer_metrics = parse_trainer_metrics_from_log(marker.get("log"))

    num_samples = marker.get("num_samples")
    out_path = extract_eval_output_path(command) if phase == "eval_infer" else None
    if num_samples is None and out_path is not None:
        num_samples = count_jsonl_samples(out_path)
    if not isinstance(num_samples, int) or num_samples < 0:
        num_samples = None

    metadata = command.get("metadata") or {}
    return {
        "id": str(marker.get("id") or ""),
        "index": marker.get("index"),
        "task_id": command.get("task_id"),
        "sequence": str(command.get("sequence") or "train"),
        "phase": phase,
        "subphase": subphase,
        "uses_gpu": gpu_count > 0,
        "gpu_count": gpu_count,
        "gpu_count_source": gpu_count_source,
        "parallel_group": metadata.get("parallel_group"),
        "start_dt": start_dt,
        "end_dt": end_dt,
        "duration_seconds": duration_seconds,
        "gpu_seconds": duration_seconds * gpu_count,
        "trainer_metrics": trainer_metrics,
        "num_samples": num_samples,
        "eval_output_path": out_path,
        "hardware": marker.get("hardware"),
    }


def _merge_wall_intervals(members: list[dict[str, Any]]) -> tuple[float, bool]:
    """Compute concurrent union wall-clock time without inflating across resume gaps."""
    intervals: list[tuple[float, float]] = []
    for member in members:
        start_dt = member["start_dt"]
        end_dt = member["end_dt"]
        dur = member["duration_seconds"]
        if start_dt is not None:
            start_ts = start_dt.timestamp()
            end_ts = end_dt.timestamp() if end_dt is not None else start_ts + dur
            if end_ts < start_ts:
                end_ts = start_ts + dur
            intervals.append((start_ts, end_ts))
    if not intervals:
        return max(member["duration_seconds"] for member in members), False
    intervals.sort(key=lambda item: item[0])
    merged: list[list[float]] = [[intervals[0][0], intervals[0][1]]]
    for start_ts, end_ts in intervals[1:]:
        if start_ts <= merged[-1][1]:
            if end_ts > merged[-1][1]:
                merged[-1][1] = end_ts
        else:
            merged.append([start_ts, end_ts])
    if len(merged) == 1:
        return max(0.0, merged[0][1] - merged[0][0]), False
    # Disjoint resume waves: use the longest concurrent wave rather than summing serial/gap times.
    return max(0.0, max(end - start for start, end in merged)), True


def _build_units(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    singles: list[dict[str, Any]] = []
    for record in records:
        pg = record["parallel_group"]
        if pg:
            grouped[(record["phase"], record["task_id"], str(pg))].append(record)
        else:
            singles.append(record)

    units: list[dict[str, Any]] = []
    split_groups = 0
    for record in singles:
        units.append({
            "phase": record["phase"],
            "subphase": record["subphase"],
            "task_id": record["task_id"],
            "sequence": record["sequence"],
            "wall_seconds": record["duration_seconds"],
            "gpu_seconds": record["gpu_seconds"],
            "gpu_count": record["gpu_count"],
            "trainer_metrics": record["trainer_metrics"],
            "num_samples": record["num_samples"],
            "split": False,
        })

    for members in grouped.values():
        wall_seconds, split = _merge_wall_intervals(members)
        if split:
            split_groups += 1
        gpu_seconds = sum(member["gpu_seconds"] for member in members)
        if all(member["num_samples"] is not None for member in members):
            num_samples: int | None = sum(int(member["num_samples"]) for member in members)
        else:
            num_samples = None
            for member in members:
                out_path = member.get("eval_output_path")
                if out_path is not None:
                    merged_fallback = count_jsonl_samples(out_path.parent / "merge.jsonl")
                    if merged_fallback is not None:
                        num_samples = merged_fallback
                        break
        max_gpu = max(member["gpu_count"] for member in members)
        units.append({
            "phase": members[0]["phase"],
            "subphase": members[0]["subphase"],
            "task_id": members[0]["task_id"],
            "sequence": members[0]["sequence"],
            "wall_seconds": wall_seconds,
            "gpu_seconds": gpu_seconds,
            "gpu_count": sum(member["gpu_count"] for member in members) if not split else max_gpu,
            "trainer_metrics": None,
            "num_samples": num_samples,
            "split": split,
        })
    return units, split_groups


def _aggregate_units(units: list[dict[str, Any]]) -> dict[str, Any]:
    phase_wall: dict[str, float] = defaultdict(float)
    phase_gpu: dict[str, float] = defaultdict(float)
    subphase_wall: dict[str, float] = defaultdict(float)

    train_units_total = 0
    train_units_with_trainer = 0
    trainer_runtime_sum = 0.0
    trainer_wall_covered = 0.0
    train_samples_est = 0.0
    train_gpu_runtime_sum = 0.0

    eval_units_total = 0
    eval_units_with_samples = 0
    eval_samples_covered = 0
    eval_wall_covered = 0.0
    eval_gpu_covered = 0.0

    for unit in units:
        phase = unit["phase"]
        subphase = unit["subphase"]
        wall = float(unit["wall_seconds"])
        gpu_sec = float(unit["gpu_seconds"])
        phase_wall[phase] += wall
        phase_gpu[phase] += gpu_sec
        subphase_wall[subphase] += wall

        if phase == "train":
            train_units_total += 1
            tm = unit.get("trainer_metrics") or {}
            rt = tm.get("trainer_runtime_seconds")
            sps = tm.get("train_samples_per_second")
            if isinstance(rt, (int, float)) and rt > 0:
                train_units_with_trainer += 1
                trainer_runtime_sum += float(rt)
                trainer_wall_covered += wall
                if unit["gpu_count"] > 0:
                    train_gpu_runtime_sum += float(rt) * unit["gpu_count"]
                if isinstance(sps, (int, float)) and sps > 0:
                    train_samples_est += float(sps) * float(rt)
        elif phase == "eval_infer":
            eval_units_total += 1
            samples = unit.get("num_samples")
            if isinstance(samples, int) and samples > 0 and wall > 0:
                eval_units_with_samples += 1
                eval_samples_covered += samples
                eval_wall_covered += wall
                eval_gpu_covered += gpu_sec

    train_wall = phase_wall["train"]
    train_aux_wall = phase_wall["train_aux"]
    eval_infer_wall = phase_wall["eval_infer"]
    eval_post_wall = phase_wall["eval_post"]
    other_wall = phase_wall["other"]
    total_wall = train_wall + train_aux_wall + eval_infer_wall + eval_post_wall + other_wall

    train_gpu_h = phase_gpu["train"] / 3600.0
    train_aux_gpu_h = phase_gpu["train_aux"] / 3600.0
    eval_infer_gpu_h = phase_gpu["eval_infer"] / 3600.0
    total_gpu_h = sum(phase_gpu.values()) / 3600.0

    def _r(val: float | None, digits: int = 3) -> float | None:
        return round(val, digits) if val is not None else None

    train_sps = (train_samples_est / trainer_runtime_sum) if trainer_runtime_sum > 0 and train_samples_est > 0 else None
    train_sps_per_gpu = (
        (train_samples_est / train_gpu_runtime_sum)
        if train_gpu_runtime_sum > 0 and train_samples_est > 0
        else None
    )
    startup_overhead = (
        max(0.0, trainer_wall_covered - trainer_runtime_sum) if train_units_with_trainer > 0 else None
    )

    eval_sps = (eval_samples_covered / eval_wall_covered) if eval_wall_covered > 0 and eval_samples_covered > 0 else None
    eval_sps_per_gpu = (
        (eval_samples_covered / eval_gpu_covered) if eval_gpu_covered > 0 and eval_samples_covered > 0 else None
    )
    eval_ms = (1000.0 * eval_wall_covered / eval_samples_covered) if eval_samples_covered > 0 else None
    eval_gpu_ms = (1000.0 * eval_gpu_covered / eval_samples_covered) if eval_samples_covered > 0 and eval_gpu_covered > 0 else None

    summary = {
        "train_wall_seconds": round(train_wall, 3),
        "train_gpu_hours": round(train_gpu_h, 4),
        "train_core_wall_seconds": round(subphase_wall["train_core"], 3),
        "train_method_stage_wall_seconds": round(subphase_wall["train_method_stage"], 3),
        "trainer_runtime_seconds": _r(trainer_runtime_sum if train_units_with_trainer > 0 else None, 3),
        "train_startup_save_overhead_seconds": _r(startup_overhead, 3),
        "train_samples_per_second": _r(train_sps, 3),
        "train_samples_per_gpu_second": _r(train_sps_per_gpu, 3),
        "train_aux_wall_seconds": round(train_aux_wall, 3),
        "train_aux_gpu_hours": round(train_aux_gpu_h, 4),
        "adaptation_wall_seconds": round(train_wall + train_aux_wall, 3),
        "adaptation_gpu_hours": round(train_gpu_h + train_aux_gpu_h, 4),
        "eval_infer_wall_seconds": round(eval_infer_wall, 3),
        "eval_infer_gpu_hours": round(eval_infer_gpu_h, 4),
        "eval_infer_core_wall_seconds": round(subphase_wall["eval_infer_core"], 3),
        "eval_infer_router_wall_seconds": round(subphase_wall["eval_infer_router"], 3),
        "eval_samples": eval_samples_covered if eval_units_with_samples > 0 else None,
        "eval_samples_per_second": _r(eval_sps, 3),
        "eval_samples_per_gpu_second": _r(eval_sps_per_gpu, 3),
        "eval_ms_per_sample": _r(eval_ms, 3),
        "eval_gpu_ms_per_sample": _r(eval_gpu_ms, 3),
        "eval_post_wall_seconds": round(eval_post_wall, 3),
        "other_wall_seconds": round(other_wall, 3),
        "total_wall_seconds": round(total_wall, 3),
        "total_gpu_hours": round(total_gpu_h, 4),
        "eval_cells": eval_units_total,
    }
    coverage = {
        "train_units_total": train_units_total,
        "train_units_with_trainer_metrics": train_units_with_trainer,
        "eval_units_total": eval_units_total,
        "eval_units_with_samples": eval_units_with_samples,
    }
    return {"metrics": summary, "coverage": coverage}


def _resolve_hardware(records: list[dict[str, Any]], gpu_model_override: str | None) -> dict[str, Any] | None:
    if gpu_model_override:
        return {"gpu_model": gpu_model_override, "gpu_count_detected": None, "driver_version": None, "cpu_count": None}
    for record in records:
        hw = record.get("hardware")
        if isinstance(hw, dict) and (hw.get("gpu_model") or hw.get("driver_version")):
            return hw
    return None


def summarize_step_markers(
    markers: Sequence[dict[str, Any]],
    *,
    context: dict[str, Any] | None = None,
    expected_steps: int | None = None,
    expected_step_ids: Sequence[str] | None = None,
    gpu_model_override: str | None = None,
) -> dict[str, Any]:
    """Deduplicate step markers and compute wall-clock, GPU-hour, and throughput metrics."""
    expected_id_set = {str(item) for item in expected_step_ids} if expected_step_ids is not None else None
    failed_excluded = 0
    completed_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for marker in markers:
        step_id = str(marker.get("id") or f"idx-{marker.get('index')}-{len(completed_by_id)}")
        if expected_id_set is not None and step_id not in expected_id_set:
            continue
        if marker.get("status") != "completed":
            failed_excluded += 1
            continue
        completed_by_id[step_id].append(marker)

    deduped: list[dict[str, Any]] = []
    duplicate_excluded = 0
    for candidates in completed_by_id.values():
        candidates.sort(key=lambda item: (str(item.get("finished_at") or ""), str(item.get("started_at") or "")))
        deduped.append(candidates[-1])
        duplicate_excluded += max(0, len(candidates) - 1)
    deduped.sort(key=lambda item: (int(item.get("index") or 0), str(item.get("started_at") or "")))

    records = [_normalized_record(item) for item in deduped]
    units, split_groups = _build_units(records)
    agg = _aggregate_units(units)
    totals = agg["metrics"]
    coverage = agg["coverage"]

    by_task: dict[int | None, list[dict[str, Any]]] = defaultdict(list)
    for unit in units:
        by_task[unit["task_id"]].append(unit)

    def _task_sort_key(tid: int | None) -> tuple[int, int]:
        return (1, 0) if tid is None else (0, int(tid))

    per_task = []
    for tid in sorted(by_task, key=_task_sort_key):
        task_agg = _aggregate_units(by_task[tid])
        per_task.append({"task_id": tid, **task_agg["metrics"]})

    numeric_tasks = [tid for tid in by_task if tid is not None and tid > 0]
    if numeric_tasks:
        final_tid = max(numeric_tasks)
        final_eval_units = [u for u in by_task[final_tid] if u["phase"] in {"eval_infer", "eval_post"}]
        final_agg = _aggregate_units(final_eval_units)
        final_stage_eval = {
            "task_id": final_tid,
            "eval_infer_wall_seconds": final_agg["metrics"]["eval_infer_wall_seconds"],
            "eval_infer_gpu_hours": final_agg["metrics"]["eval_infer_gpu_hours"],
            "eval_post_wall_seconds": final_agg["metrics"]["eval_post_wall_seconds"],
            "eval_samples": final_agg["metrics"]["eval_samples"],
            "eval_samples_per_second": final_agg["metrics"]["eval_samples_per_second"],
            "eval_samples_per_gpu_second": final_agg["metrics"]["eval_samples_per_gpu_second"],
            "eval_ms_per_sample": final_agg["metrics"]["eval_ms_per_sample"],
            "eval_gpu_ms_per_sample": final_agg["metrics"]["eval_gpu_ms_per_sample"],
            "eval_cells": final_agg["metrics"]["eval_cells"],
        }
    else:
        final_stage_eval = None

    completed_count = len(deduped)
    if expected_id_set is not None:
        effective_expected: int | None = len(expected_id_set)
        complete: bool | None = set(completed_by_id.keys()) == expected_id_set
    else:
        effective_expected = expected_steps
        complete = (completed_count >= expected_steps) if expected_steps is not None else None
    return {
        "schema_version": 1,
        "context": dict(context or {}),
        "hardware": _resolve_hardware(records, gpu_model_override),
        "definitions": {
            "adaptation": "train + train_aux (includes extra routing, merging, key/gradient extraction, replay selection, and GPWC steps)",
            "eval_infer": "GPU model generation/routing wall-clock and GPU-hours (excludes CPU merge, JSONL scoring, and LLM judge clients)",
            "parallel_group": "Concurrent chunked inference merges overlapping intervals as union wall-clock; resumed waves take longest wave; GPU-hours always sum exact per-chunk device time",
            "gpu_hours": "sum(step_duration_seconds * allocated_gpus) / 3600; CPU-only merge/scoring/CPU-aux steps strictly count 0 GPUs",
        },
        "completeness": {
            "completed_steps": completed_count,
            "expected_steps": effective_expected,
            "complete": complete,
            "failed_attempts_excluded": failed_excluded,
            "duplicate_completed_excluded": duplicate_excluded,
            "split_parallel_groups": split_groups,
            **coverage,
        },
        "totals": totals,
        "final_stage_eval": final_stage_eval,
        "per_task": per_task,
    }


def _steps_dir(run_dir: Path) -> Path | None:
    if run_dir.name == "steps" and run_dir.is_dir():
        return run_dir
    if (run_dir / ".mcitlib" / "steps").is_dir():
        return run_dir / ".mcitlib" / "steps"
    if (run_dir / "steps").is_dir():
        return run_dir / "steps"
    return None


def load_markers_from_run_dirs(
    run_dirs: Sequence[str | Path],
    extra_steps_files: Sequence[str | Path] = (),
) -> list[dict[str, Any]]:
    """Load raw step marker dicts from run directories and persisted step snapshots."""
    markers: list[dict[str, Any]] = []
    seen_from_dirs: set[tuple[str, str, str, str]] = set()
    for raw_dir in run_dirs:
        sdir = _steps_dir(Path(raw_dir))
        if sdir is None:
            continue
        for marker_file in sorted(sdir.glob("*.json")):
            try:
                payload = json.loads(marker_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict):
                markers.append(payload)
                seen_from_dirs.add((
                    str(payload.get("id") or ""),
                    str(payload.get("status") or ""),
                    str(payload.get("started_at") or ""),
                    str(payload.get("log") or ""),
                ))
    for raw_file in extra_steps_files:
        path = Path(raw_file)
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, list):
            for item in payload:
                if not isinstance(item, dict):
                    continue
                sig = (
                    str(item.get("id") or ""),
                    str(item.get("status") or ""),
                    str(item.get("started_at") or ""),
                    str(item.get("log") or ""),
                )
                if sig not in seen_from_dirs:
                    markers.append(item)
                    seen_from_dirs.add(sig)
    return markers


def _active_plan_step_ids(run_dirs: Sequence[Path]) -> list[str] | None:
    if not run_dirs:
        return None
    collected: list[str] = []
    for raw_dir in run_dirs:
        plan_path = raw_dir / ".mcitlib" / "plan.json"
        if not plan_path.is_file():
            return None
        try:
            payload = json.loads(plan_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        step_ids = payload.get("step_ids") if isinstance(payload, dict) else None
        if not isinstance(step_ids, list):
            return None
        collected.extend(str(item) for item in step_ids)
    return collected


def efficiency_from_run_dirs(
    run_dirs: Sequence[str | Path],
    *,
    context: dict[str, Any] | None = None,
    expected_steps: int | None = None,
    expected_step_ids: Sequence[str] | None = None,
    gpu_model_override: str | None = None,
    extra_steps_files: Sequence[str | Path] = (),
) -> dict[str, Any]:
    """Compute efficiency summary across one or more run directories (e.g. train + router)."""
    dirs = [Path(item) for item in run_dirs]
    markers = load_markers_from_run_dirs(dirs, extra_steps_files=extra_steps_files)
    if not markers:
        raise FileNotFoundError(f"no step markers found under: {', '.join(str(d) for d in dirs)}")
    resolved_step_ids = (
        list(expected_step_ids)
        if expected_step_ids is not None
        else _active_plan_step_ids(dirs)
    )
    merged_ctx = dict(context or {})
    merged_ctx.setdefault("run_dirs", [str(d) for d in dirs])
    return summarize_step_markers(
        markers,
        context=merged_ctx,
        expected_steps=expected_steps,
        expected_step_ids=resolved_step_ids,
        gpu_model_override=gpu_model_override,
    )


def write_efficiency_summary(path: str | Path, payload: Any) -> None:
    """Atomically write JSON output to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, target)


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h{minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def _fmt_num(value: float | int | None, digits: int = 2) -> str:
    if value is None:
        return "-"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def format_efficiency_markdown(rows: Sequence[dict[str, Any]]) -> str:
    """Format one or more method summaries as a clean GitHub Markdown comparison table."""
    has_acc = any(isinstance(row.get("accuracy"), dict) for row in rows)
    headers = [
        "Method",
        "Steps",
        "Train Wall",
        "Aux Wall",
        "Adapt GPU-h",
        "Eval Infer Wall",
        "Eval Post",
        "Train s/s",
        "Eval s/s",
        "Eval ms/ex",
        "Total GPU-h",
    ]
    if has_acc:
        headers.extend(["MFT", "MFN", "MAA", "BWT"])
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        ctx = row.get("context") or {}
        comp = row.get("completeness") or {}
        tot = row.get("totals") or {}
        method = str(ctx.get("method") or row.get("method") or "-")
        done = comp.get("completed_steps")
        exp = comp.get("expected_steps")
        steps_str = f"{done}/{exp}" if exp is not None else str(done if done is not None else "-")
        cells = [
            method,
            steps_str,
            _fmt_duration(tot.get("train_wall_seconds")),
            _fmt_duration(tot.get("train_aux_wall_seconds")),
            _fmt_num(tot.get("adaptation_gpu_hours"), 2),
            _fmt_duration(tot.get("eval_infer_wall_seconds")),
            _fmt_duration(tot.get("eval_post_wall_seconds")),
            _fmt_num(tot.get("train_samples_per_second"), 2),
            _fmt_num(tot.get("eval_samples_per_second"), 2),
            _fmt_num(tot.get("eval_ms_per_sample"), 1),
            _fmt_num(tot.get("total_gpu_hours"), 2),
        ]
        if has_acc:
            acc = (row.get("accuracy") or {}).get("metrics") or {}
            cells.extend([
                _fmt_num(acc.get("mft"), 2),
                _fmt_num(acc.get("mfn"), 2),
                _fmt_num(acc.get("maa"), 2),
                _fmt_num(acc.get("bwt"), 2),
            ])
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
