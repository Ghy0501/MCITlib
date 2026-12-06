# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Unified plan builder for General Video Benchmarks (MVBench, NExT-QA, LongVideoBench, MMBench-Video, MMVU)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ...config.loader import read_yaml
from ...config.schema import Command
from .commands import NATIVE, bind_native_sources, video_command
from .workflow import METHOD_DIRECTORY, score_command
from .workflow import TASKS as CL_VISTA_TASKS


def _resolve_placeholder(value: str, data_root: Path) -> str:
    return value.replace("/your_data_path", str(data_root))


def _resolve_mrlora_routed(
    node: dict[str, Any],
    backbone: str,
    mode: str,
    run_id: str,
    after_task: int,
) -> tuple[Path, dict[str, str]]:
    if not 1 <= after_task <= len(CL_VISTA_TASKS):
        raise ValueError(f"--after-task must be 0 (base) or 1..{len(CL_VISTA_TASKS)}, got {after_task}")
    ckpt_root = Path(node["checkpoints"]) / mode / backbone / "mrlora" / run_id
    router_ckpt = ckpt_root / f"router-{after_task}-{backbone}-lora"
    expert_paths = {
        str(tid): str(ckpt_root / f"expert-{tid}-{backbone}-lora")
        for tid in range(1, after_task + 1)
    }
    return router_ckpt, expert_paths


def _resolve_checkpoint(
    node: dict[str, Any],
    backbone: str,
    method: str,
    mode: str,
    run_id: str,
    after_task: int,
) -> tuple[str | Path, bool]:
    """Return (checkpoint_path_or_base, merged_flag)."""
    base = node["models"][backbone]["model_view"]
    if after_task == 0:
        return base, True
    if not 1 <= after_task <= len(CL_VISTA_TASKS):
        raise ValueError(f"--after-task must be 0 (base) or 1..{len(CL_VISTA_TASKS)}, got {after_task}")
    ckpt_root = Path(node["checkpoints"]) / mode / backbone / method / run_id
    if method == "mrlora":
        return ckpt_root / f"expert-{after_task}-{backbone}-lora", False
    if method in {"sefe", "keeplora"}:
        return ckpt_root / f"Task{after_task}-{backbone}-merged", True
    if method == "octopus":
        return ckpt_root / f"Task{after_task}_{backbone}_lora", False
    return ckpt_root / f"task{after_task}-{backbone}-lora", False


def _benchmark_binding(config: Path, node: dict[str, Any], task: dict[str, Any]) -> dict[str, Any]:
    task_id = task["id"]
    general_node = node.get("general_video") or {}
    if task_id in general_node:
        return general_node[task_id]
    data_root = Path(node.get("general_media_root") or Path(node["media"]).parent)
    raw = json.loads((config / "data_configs/General_benchmark" / task["data_config"]).read_text(encoding="utf-8"))
    return {
        "test_q_path": _resolve_placeholder(raw["test_q_path"], data_root),
        "test_a_path": _resolve_placeholder(raw["test_a_path"], data_root),
        "media": _resolve_placeholder(raw["test_folder"], data_root),
    }


def build_general_video_plan(
    config_path: str | Path,
    node: dict[str, Any],
    backbone: str,
    method: str,
    mode: str,
    run_id: str,
    *,
    after_task: int = 8,
    benchmarks: list[str] | None = None,
    master_port: int = 29640,
    gpu_count: int = 2,
    judge_directory: str | Path,
    skip_score: bool = False,
) -> list[Command]:
    if method not in METHOD_DIRECTORY and method not in {"mrlora", "pclr", "dgg", "octopus"}:
        raise ValueError(f"{method} does not have a general video runtime")
    if mode not in {"sample", "full"}:
        raise ValueError("select sample or full mode explicitly")
    if not run_id or run_id in {".", ".."} or Path(run_id).name != run_id:
        raise ValueError("run ID must be one path component")
    if gpu_count < 1:
        raise ValueError("gpu_count must be at least 1")

    config = Path(config_path).resolve()
    source = config.parent
    bench_cfg = read_yaml(config / "benchmarks/general_video.yaml")
    selected = set(benchmarks) if benchmarks else None
    use_mrlora_router = method == "mrlora" and after_task > 0
    router_ckpt: Path | None = None
    expert_paths_json: str | None = None
    if use_mrlora_router:
        router_ckpt, expert_paths = _resolve_mrlora_routed(node, backbone, mode, run_id, after_task)
        expert_paths_json = json.dumps(expert_paths, sort_keys=True)
        checkpoint: str | Path = router_ckpt
        merged = False
    else:
        checkpoint, merged = _resolve_checkpoint(node, backbone, method, mode, run_id, after_task)
    base = node["models"][backbone]["model_view"]
    results_root = Path(node["results"]) / "general_video" / mode / backbone / method / run_id / f"after_task{after_task}"

    plan: list[Command] = []
    for task in bench_cfg["tasks"]:
        bid = task["id"]
        if selected is not None and bid not in selected:
            continue
        binding = _benchmark_binding(config, node, task)
        predictions = results_root / bid / "predictions.jsonl"
        if use_mrlora_router:
            assert router_ckpt is not None and expert_paths_json is not None
            generation = Command(
                [
                    "python", "-u", "-m", "mcitlib.backbones.video.general_routed",
                    "--backbone", backbone,
                    "--base", str(base),
                    "--router", str(router_ckpt),
                    "--expert-paths", expert_paths_json,
                    "--media", str(binding["media"]),
                    "--questions", str(binding["test_q_path"]),
                    "--answers", str(binding["test_a_path"]),
                    "--predictions", str(predictions),
                    "--max-new-tokens", str(task["max_new_tokens"]),
                ],
                cwd=str(source),
                kind="generate",
                task_id=task["task_id"],
                env={
                    "PYTHONPATH": str(source / "third_party" / NATIVE[backbone]),
                    "MCITLIB_NO_VENDORED_PATH": "1",
                    "PYTHONNOUSERSITE": "1",
                },
                metadata={
                    "native_video": True,
                    "general_video_benchmark": bid,
                    "eval_type": task["eval_type"],
                    "routed_mrlora": True,
                },
            )
        else:
            gen_method = "lora_ft" if after_task == 0 else method
            generation = video_command(
                source,
                backbone,
                "generate",
                {
                    "base": base,
                    "checkpoint": checkpoint,
                    "media": binding["media"],
                    "questions": binding["test_q_path"],
                    "answers": binding["test_a_path"],
                    "predictions": predictions,
                    "max-new-tokens": task["max_new_tokens"],
                },
                task=task["task_id"],
                method=gen_method,
            )
            if merged:
                generation.argv.append("--merged")
            generation.metadata["general_video_benchmark"] = bid
            generation.metadata["eval_type"] = task["eval_type"]
        plan.append(generation)

        eval_type = task["eval_type"]
        score_json = results_root / bid / "score.json"
        if eval_type == "mcqa":
            plan.append(Command(
                [
                    "python", "-m", "mcitlib.backbones.video.general_score",
                    "--eval-type", "mcqa",
                    "--questions", str(binding["test_q_path"]),
                    "--answers", str(binding["test_a_path"]),
                    "--predictions", str(predictions),
                    "--output", str(score_json),
                ],
                cwd=str(source),
                kind="score_mcqa",
                task_id=task["task_id"],
                metadata={"general_video_benchmark": bid, "eval_type": "mcqa"},
            ))
        elif eval_type == "open_ended":
            if not skip_score:
                cmd = score_command(source, predictions, judge_directory, task=task["task_id"])
                cmd.metadata.update(general_video_benchmark=bid, eval_type="open_ended")
                plan.append(cmd)
        elif eval_type == "mixed":
            argv = [
                "python", "-m", "mcitlib.backbones.video.general_score",
                "--eval-type", "mixed",
                "--questions", str(binding["test_q_path"]),
                "--answers", str(binding["test_a_path"]),
                "--predictions", str(predictions),
                "--output", str(score_json),
                "--judge-dir", str(judge_directory),
            ]
            if skip_score:
                argv.append("--skip-oe-judge")
            plan.append(Command(
                argv,
                cwd=str(source),
                kind="score_mixed",
                task_id=task["task_id"],
                metadata={"general_video_benchmark": bid, "eval_type": "mixed"},
            ))
        else:
            raise ValueError(f"Unsupported general_video eval_type: {eval_type!r}")

    return bind_native_sources(plan, node, backbone)
