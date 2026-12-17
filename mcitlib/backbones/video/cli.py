# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Dispatch CL-VISTA through the same command runner as the bounded worker."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from ...paths import repo_root
from ...registry import VIDEO_BACKBONES, compatibility, get_backbone, get_benchmark, get_method
from ...runner import (
    _atomic_write_json,
    _command_output_paths,
    _step_identity,
    execute_commands,
    plan_step_ids,
)
from .commands import bind_native_sources, video_command
from .general import build_general_video_plan
from .workflow import build_cl_vista_plan, load_binding


def _prepare_cl_vista_resume(
    commands: list,
    run_dir: Path,
    legacy_run_dir: Path,
    results_dir: Path,
    runtime_root: Path,
    *,
    resume: bool,
    run_id: str,
) -> None:
    """Safely migrate verifiable legacy CL-VISTA step markers or fail early before clobbering outputs."""
    plan_file = run_dir / ".mcitlib" / "plan.json"
    if plan_file.is_file():
        return
    legacy_steps_dir = legacy_run_dir / ".mcitlib" / "steps"
    has_legacy_markers = legacy_steps_dir.is_dir() and any(legacy_steps_dir.glob("*.json"))
    has_existing_scores = results_dir.is_dir() and any(results_dir.rglob("native-score"))

    if not has_legacy_markers:
        if has_existing_scores:
            raise ValueError(
                f"Existing CL-VISTA score artifacts found for --video-run-id {run_id!r} under {results_dir}, "
                "but no verifiable runner plan exists. Use a fresh --video-run-id or pass --run-dir to the "
                "original run directory."
            )
        return

    if not resume:
        raise ValueError(
            f"Legacy CL-VISTA runner records exist for --video-run-id {run_id!r} at {legacy_run_dir}. "
            "Pass --resume to migrate verifiable completed steps, or choose a fresh --video-run-id."
        )

    legacy_by_id: dict[str, dict] = {}
    for marker_file in sorted(legacy_steps_dir.glob("*.json")):
        try:
            payload = json.loads(marker_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict) and payload.get("status") == "completed" and payload.get("id"):
            legacy_by_id[str(payload["id"])] = payload

    chained_ids = plan_step_ids(commands)
    legacy_ids = [_step_identity(cmd) for cmd in commands]
    migrated: list[tuple[str, dict, list[Path]]] = []
    for cmd, legacy_id, chained_id in zip(commands, legacy_ids, chained_ids):
        record = legacy_by_id.get(legacy_id)
        if record is None:
            break
        if record.get("command") != cmd.as_dict():
            break
        outputs = _command_output_paths(cmd, runtime_root)
        if any(not path.exists() for path in outputs):
            break
        migrated.append((chained_id, record, outputs))

    if not migrated:
        raise ValueError(
            f"Legacy CL-VISTA markers at {legacy_run_dir} do not match the current plan for "
            f"--video-run-id {run_id!r} (mode/options or step commands differ). "
            "Use a fresh --video-run-id instead of resuming in place."
        )

    new_steps_dir = run_dir / ".mcitlib" / "steps"
    new_steps_dir.mkdir(parents=True, exist_ok=True)
    output_owners: dict[str, str] = {}
    for chained_id, record, outputs in migrated:
        updated = dict(record)
        updated["migrated_from_legacy_id"] = str(record["id"])
        updated["id"] = chained_id
        _atomic_write_json(new_steps_dir / f"{chained_id}-migrated.json", updated)
        for out_path in outputs:
            key = str(out_path.resolve()) if out_path.exists() else str(out_path)
            output_owners[key] = chained_id
    _atomic_write_json(plan_file, {"schema_version": 1, "step_ids": chained_ids})
    _atomic_write_json(run_dir / ".mcitlib" / "outputs.json", output_owners)


def selected_gpus(requested, default):
    lease = os.environ.get("MCITLIB_VIDEO_GPUS")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    selected = next((value for value in (requested, lease, visible) if value is not None), default)
    ids = selected.split(",")
    if not ids or len(set(ids)) != len(ids) or not all(re.fullmatch(r"0|[1-9][0-9]*", i) for i in ids):
        raise ValueError("CL-VISTA requires distinct numeric physical GPU IDs")
    for limit in (lease, visible):
        if limit is not None and not set(ids).issubset(limit.split(",")):
            raise ValueError("Selected GPUs are outside the allowed MCITLIB_VIDEO_GPUS or CUDA_VISIBLE_DEVICES")
    return selected


def run(args):
    backbone = get_backbone(args.backbone).id
    method = get_method(args.method).id
    if backbone not in VIDEO_BACKBONES:
        raise ValueError("CL-VISTA execution requires one of the registered video backbones")
    supported, reason = compatibility(method, backbone)
    if not supported:
        raise ValueError(f"{backbone}/{method}: {reason}")
    if args.video_node is None:
        raise ValueError("CL-VISTA requires --video-node with the node-local model and dataset binding")
    for option in ("paths", "execution_profile", "validation_fixes", "expected_eval_samples",
                   "expected_eval_hashes", "dgg_sample_profile", "dgg_sample_manifest", "dgg_resume_checkpoint",
                   "model_base", "skip_gpu", "skip_entrypoints"):
        val = getattr(args, option, None)
        if val is not None and val is not False:
            raise ValueError(f"--{option.replace('_', '-')} is not a CL-VISTA option")
        if option == "validation_fixes" and val is False:
            raise ValueError("--no-validation-fixes is not a CL-VISTA option")
    node_path = args.video_node.resolve(strict=True)
    node = load_binding(node_path)
    source = repo_root()
    runtime = Path(node["runtime_root"]).resolve(strict=not args.dry_run)
    port = args.master_port or 29640
    mode = args.video_mode
    dry = args.dry_run
    gpu_ids = selected_gpus(args.gpus, "0,1" if mode == "full" or method == "mrlora" else "0,1,2,3")
    gpu_set = gpu_ids.split(",")
    model = node["models"][backbone]
    if not dry:
        if Path(sys.prefix).resolve() != Path(model["conda_prefix"]).resolve():
            raise ValueError(f"Select the pinned conda environment {model['conda_prefix']}")
        bind_native_sources([], node, backbone, required=True)
    if getattr(args, "per_device_batch_size", None) is not None:
        if isinstance(args.per_device_batch_size, bool) or args.per_device_batch_size < 1:
            raise ValueError(f"--per-device-batch-size must be a positive integer, got {args.per_device_batch_size!r}")
    benchmark_id = get_benchmark(args.benchmark).id
    eval_source = getattr(args, "video_eval_source", None)
    hide_fusion = getattr(args, "video_hide_fusion", None)
    if eval_source is not None and (benchmark_id != "cl_vista" or args.command != "eval"):
        raise ValueError("--video-eval-source requires CL-VISTA evaluation")
    if hide_fusion is not None and (benchmark_id != "cl_vista" or method != "hide"):
        raise ValueError("--video-hide-fusion requires CL-VISTA HiDe")
    if benchmark_id == "general":
        benchmark_id = "general_video"
    after_task = None
    if args.command == "doctor":
        dataset = node["tasks"]["counting"][mode]
        rows = json.loads(Path(dataset["train_path"]).read_text())
        if not rows:
            raise ValueError("The counting train split has no example for the video doctor")
        video = Path(node["media"]) / rows[0]["video"]
        commands = [video_command(source, backbone, "doctor", {"base": model["model_view"], "video": video},
                                  train_port=port)]
        bind_native_sources(commands, node, backbone)
    else:
        if (args.sequence != "train" or getattr(args, "model_path", None) or getattr(args, "num_chunks", None)
                or getattr(args, "source_benchmark", "mllm_dcl") != "mllm_dcl"):
            raise ValueError("CL-VISTA binds its checkpoint pool and assessment cells through the node plan")
        config_root = args.config_root or source / "configs"
        if benchmark_id == "general_video":
            if args.command != "eval":
                raise ValueError("general_video is evaluation only (use `mcitlib eval`)")
            after_task = 8 if args.after_task is None else args.after_task
            commands = build_general_video_plan(
                config_root, node, backbone, method, mode, args.video_run_id,
                after_task=after_task, master_port=port, gpu_count=len(gpu_set),
                judge_directory=runtime / "control",
                skip_score=getattr(args, "skip_score", False),
            )
        else:
            task = args.task if args.command == "train" else args.after_task
            commands = build_cl_vista_plan(
                config_root, node, backbone, method, mode, args.video_run_id, task=task,
                only_eval=args.command == "eval", master_port=port, gpu_count=len(gpu_set),
                eval_source=eval_source, hide_fusion=hide_fusion,
                judge_directory=runtime / "control",
                per_device_batch_size=getattr(args, "per_device_batch_size", None),
                gradient_checkpointing=False if getattr(args, "no_gradient_checkpointing", False) else None,
                skip_score=getattr(args, "skip_score", False),
            )
    for command in commands:
        if command.argv[0] == "deepspeed":
            command.argv[1:1] = ["--include", "localhost:" + gpu_ids]
        else:
            command.env["CUDA_VISIBLE_DEVICES"] = gpu_ids
    if dry:
        print(json.dumps([item.as_dict() for item in commands], indent=2))
        return 0
    logs = runtime / "logs/runner"
    if getattr(args, "run_dir", None):
        run_dir = args.run_dir
    elif benchmark_id == "general_video":
        run_dir = logs / f"cli-{benchmark_id}-{mode}-{backbone}-{method}-{args.command}-t{after_task}-{args.video_run_id}"
    else:
        run_dir = logs / f"cli-{benchmark_id}-{mode}-{backbone}-{method}-{args.command}-{args.video_run_id}"
    results_root = Path(node["results"])
    if args.command == "doctor":
        eff_out = None
    elif benchmark_id == "general_video":
        eff_out = results_root / "general_video" / mode / backbone / method / args.video_run_id / f"after_task{after_task}" / "efficiency_summary.json"
    else:
        cl_results_dir = results_root / mode / backbone / method / args.video_run_id
        if not getattr(args, "run_dir", None):
            legacy_run_dir = logs / f"cli-{backbone}-{method}-{args.command}-{args.video_run_id}"
            _prepare_cl_vista_resume(
                commands,
                run_dir,
                legacy_run_dir,
                cl_results_dir,
                runtime,
                resume=getattr(args, "resume", False),
                run_id=args.video_run_id,
            )
        eff_out = cl_results_dir / "efficiency_summary.json"
    eff_ctx = {
        "backbone": backbone,
        "method": method,
        "benchmark": benchmark_id,
        "mode": mode,
        "run_id": args.video_run_id,
        "command": args.command,
    }
    result = execute_commands(
        commands,
        run_dir,
        runtime,
        logs_root=logs,
        resume=getattr(args, "resume", False),
        efficiency_output=eff_out,
        efficiency_context=eff_ctx,
        persist_step_records=True,
    )
    print(json.dumps(result, indent=2))
    return 0
