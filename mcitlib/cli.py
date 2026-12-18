# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""The ``mcitlib`` command-line interface (standard-library argparse)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from .registry import (
    BACKBONES,
    BENCHMARKS,
    CONTINUAL_BENCHMARKS,
    GENERAL_SUITES,
    METHODS,
    VIDEO_BACKBONES,
    get_backbone,
    get_benchmark,
    matrix,
)

_IMAGE_PLAN_HELP = "use repaired image plans (ModalPrompt, MR-LoRA, KeepLoRA, DISCO, HiDe) by default"


def _add_video_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("Video (cl_vista, general_video)")
    group.add_argument("--video-node", type=Path, help="node-local JSON binding for video models and datasets")
    group.add_argument("--video-mode", choices=("sample", "full"), default="full", help=argparse.SUPPRESS)
    group.add_argument("--video-run-id", default="local", help="run identifier for video checkpoints and results")
    group.add_argument("--video-eval-source", help="CL-VISTA eval only. Read checkpoints and MR-LoRA expert "
                       "answers from another run, writing fresh results under --video-run-id.")
    group.add_argument("--video-hide-fusion", choices=("legacy", "paired"),
                       help="Explicit CL-VISTA HiDe fusion variant for layers below the routed layer")
    group.add_argument("--skip-score", action="store_true", help="defer video judge scoring (general_video multiple-choice scoring still runs)")


def _add_common(parser: argparse.ArgumentParser) -> None:
    model_group = parser.add_argument_group("Model & Benchmark")
    model_group.add_argument("--backbone", default="llava", help="backbone id (e.g. llava, internvl, videollava, videollama2)")
    model_group.add_argument("--method", required=True, help="continual-learning method id (see `mcitlib list`)")
    model_group.add_argument("--benchmark", required=True, help="continual benchmark (ucit, mllm_dcl, mllm_acl, cl_vista) or evaluation suite (general, general_video)")
    model_group.add_argument("--sequence", choices=("train", "router"), default="train", help="sequence type (MR-LoRA uses router)")

    hw_group = parser.add_argument_group("Hardware & Execution")
    hw_group.add_argument("--gpus", help="comma-separated GPU IDs (e.g. 0, 0,1, 0,1,2,3); effective batch size is preserved automatically")
    hw_group.add_argument("--per-device-batch-size", type=int, help="override per-GPU training micro-batch size while keeping global batch size fixed")
    hw_group.add_argument("--no-gradient-checkpointing", action="store_true", help="disable gradient checkpointing during training except for SMoLoRA, which always enables it")
    hw_group.add_argument("--master-port", type=int, help="DeepSpeed rendezvous port (default: 9001, or MCITLIB_MASTER_PORT)")
    hw_group.add_argument("--dry-run", action="store_true", help="print planned commands as JSON without running")
    hw_group.add_argument("--resume", action="store_true", help="skip steps with completed markers")
    hw_group.add_argument("--validation-fixes", dest="validation_fixes", action="store_true", default=None, help=_IMAGE_PLAN_HELP)
    hw_group.add_argument("--no-validation-fixes", dest="validation_fixes", action="store_false", help=argparse.SUPPRESS)

    path_group = parser.add_argument_group("Paths & Outputs")
    path_group.add_argument("--paths", type=Path, help="image path configuration YAML (e.g. configs/paths.yaml)")
    path_group.add_argument("--config-root", type=Path, default=None, help="override config directory (default: <project>/configs)")
    path_group.add_argument("--run-dir", type=Path, help="directory for logs and resume markers under logs_root")

    _add_video_options(parser)

    parser.add_argument("--execution-profile", choices=("four_gpu_validation",), help=argparse.SUPPRESS)
    parser.add_argument("--expected-eval-samples", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--expected-eval-hashes", type=json.loads, help=argparse.SUPPRESS)


# Folder names the v3 evaluation scripts use below <results>/ (their result_path values).
RESULT_DIRS = {"ucit": "UCIT", "mllm_dcl": "DCL", "mllm_acl": "ACL"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mcitlib", description="MCITlib continual learning toolkit")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="print the method/backbone/benchmark compatibility matrix")
    train = sub.add_parser("train", help="build or run a continual-learning sequence")
    _add_common(train)
    train.add_argument("--task", type=int, help="run only task index (1-based)")
    train.add_argument("--dgg-sample-profile", action="store_true", help=argparse.SUPPRESS)
    train.add_argument("--dgg-sample-manifest", type=Path, help=argparse.SUPPRESS)
    train.add_argument("--dgg-resume-checkpoint", type=Path, help=argparse.SUPPRESS)
    train.add_argument("--octopus-stage1-root", type=Path,
                       help="reuse completed image Octopus Stage1 adapters from an original checkpoint root")

    evaluate = sub.add_parser("eval", help="build or run evaluation")
    _add_common(evaluate)
    evaluate.add_argument("--after-task", type=int, help="evaluate after this task (1-based), or use 0 for base-model general_video evaluation")
    evaluate.add_argument(
        "--source-benchmark",
        default="mllm_dcl",
        help="source continual benchmark whose checkpoint/config is evaluated on general benchmarks (ucit, mllm_dcl, mllm_acl)",
    )
    evaluate.add_argument("--model-path", help="checkpoint override for general benchmarks")
    evaluate.add_argument("--model-base", help="base model path for general evaluation")
    evaluate.add_argument("--num-chunks", type=int, help="number of parallel evaluation chunks")

    doctor = sub.add_parser("doctor", help="check environment, GPUs, imports, inputs and prerequisites before a run")
    doc_model = doctor.add_argument_group("Model & Benchmark")
    doc_model.add_argument("--backbone", default="llava", help="backbone id")
    doc_model.add_argument("--method", required=True, help="continual-learning method id")
    doc_model.add_argument("--benchmark", required=True, help="benchmark id")
    doc_model.add_argument("--sequence", choices=("train", "router"), default="train", help="sequence type")

    doc_hw = doctor.add_argument_group("Hardware & Checks")
    doc_hw.add_argument("--gpus", help="comma-separated GPU IDs to validate (effective batch scaled automatically)")
    doc_hw.add_argument("--per-device-batch-size", type=int, help="override per-GPU training micro-batch size while keeping global batch size fixed")
    doc_hw.add_argument("--no-gradient-checkpointing", action="store_true", help="disable gradient checkpointing during training except for SMoLoRA, which always enables it")
    doc_hw.add_argument("--master-port", type=int, help="DeepSpeed rendezvous port")
    doc_hw.add_argument("--skip-gpu", action="store_true", help="skip CUDA checks (for CPU-only verification)")
    doc_hw.add_argument("--skip-entrypoints", action="store_true", help="skip launching subprocess import checks")
    doc_hw.add_argument("--dry-run", action="store_true")
    doc_hw.add_argument("--validation-fixes", dest="validation_fixes", action="store_true", default=None, help=_IMAGE_PLAN_HELP)
    doc_hw.add_argument("--no-validation-fixes", dest="validation_fixes", action="store_false", help=argparse.SUPPRESS)

    doc_paths = doctor.add_argument_group("Paths & Output")
    doc_paths.add_argument("--paths", type=Path, help="image path configuration YAML")
    doc_paths.add_argument("--json", action="store_true", help="emit machine-readable JSON report")

    _add_video_options(doctor)
    doctor.add_argument("--execution-profile", choices=("four_gpu_validation",), help=argparse.SUPPRESS)
    doctor.add_argument("--dgg-sample-profile", action="store_true", help=argparse.SUPPRESS)
    doctor.add_argument("--dgg-sample-manifest", type=Path, help=argparse.SUPPRESS)
    doctor.add_argument("--expected-eval-samples", type=int, help=argparse.SUPPRESS)
    doctor.add_argument("--expected-eval-hashes", type=json.loads, help=argparse.SUPPRESS)
    smoke = sub.add_parser("smoke", help="preview or run a strictly bounded LoRA-FT smoke test")
    smoke.add_argument("--backbone", choices=("llava", "internvl"), default="llava")
    smoke.add_argument("--benchmark", choices=("ucit", "mllm_dcl", "mllm_acl"), default="ucit")
    smoke.add_argument("--paths", type=Path)
    smoke.add_argument("--run-dir", type=Path, required=True, help="new directory under logs_root; parent must exist")
    smoke.add_argument("--adapter-dir", type=Path, help="existing parent for new Task1_llava_lora weights (may be external)")
    smoke.add_argument("--samples", type=int, default=4, help="first training records, 1..8 (default 4)")
    smoke.add_argument("--max-steps", type=int, default=1, help="training steps, 1..3 (default 1)")
    smoke.add_argument("--gpus", help="comma-separated GPU IDs")
    smoke.add_argument("--master-port", type=int)
    smoke.add_argument("--execute", action="store_true", help="run full doctor, then execute only on success")
    metrics = sub.add_parser("metrics", help="compute continual-learning metrics")
    metrics.add_argument("--run-dir", type=Path, help="matrix JSON or CoIN results directory")
    metrics.add_argument("--backbone", default="llava")
    metrics.add_argument("--method", help="with --benchmark and --paths: use <results_root>/<backbone>/<method>/<benchmark>")
    metrics.add_argument("--paths", type=Path)
    metrics.add_argument("--benchmark", choices=tuple(item.id for item in BENCHMARKS))
    metrics.add_argument("--output", type=Path, help="also write the complete result as JSON")
    metrics.add_argument("--include-efficiency", action="store_true",
                         help="attach time, GPU-hour, and throughput telemetry when run logs are available")
    metrics.add_argument("--efficiency-run-dir", action="append", type=Path,
                         help="override log run directory (repeatable) for --include-efficiency")

    eff = sub.add_parser("efficiency", help="summarize wall-clock, GPU-hours, and throughput from run markers")
    eff.add_argument("--run-dir", action="append", type=Path,
                     help="run directory containing .mcitlib/steps, a steps dir, or efficiency JSON (repeatable)")
    eff.add_argument("--backbone", default="llava")
    eff.add_argument("--method", help="resolve log run directory for one method")
    eff.add_argument("--benchmark", choices=tuple(item.id for item in BENCHMARKS))
    eff.add_argument("--paths", type=Path)
    eff.add_argument("--all-methods", action="store_true",
                     help="summarize all methods with recorded steps for --benchmark and --backbone")
    eff.add_argument("--gpu-model", help="optional GPU model name to record in hardware provenance")
    eff.add_argument("--format", choices=("json", "markdown"), default="json",
                     help="stdout output format (default: json)")
    eff.add_argument("--output", type=Path, help="write JSON report to file")
    eff.add_argument("--markdown", type=Path, help="write Markdown table to file")
    report = sub.add_parser("report", help="export a read-only run summary snapshot")
    report.add_argument("--run-dir", type=Path, required=True, help="validation queue directory containing state.json")
    report.add_argument("--output-dir", type=Path, required=True, help="separate directory for report artifacts")
    from .config.cli import add_parser as add_config_parser

    add_config_parser(sub)
    return parser


def print_list() -> None:
    print("method\tbackbone\tbenchmark\tsupported\tenvironment\tnote")
    for row in matrix():
        print("\t".join(str(row[key]) for key in ("method", "backbone", "benchmark", "supported", "environment", "note")))
    print(f"\n{len(METHODS)} methods; {len(BACKBONES)} backbones; {len(CONTINUAL_BENCHMARKS)} continual benchmarks")
    print("General evaluation suites: " + ", ".join(suite.id for suite in GENERAL_SUITES))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "config":
        from .config.cli import run as run_config

        return run_config(args)
    if args.command == "report":
        from .validation.reporting import generate_report

        try:
            outputs = generate_report(args.run_dir, args.output_dir)
        except (ValueError, OSError) as error:
            print(f"mcitlib: {error}", file=sys.stderr)
            return 2
        print(json.dumps(outputs, ensure_ascii=False, indent=2))
        return 0
    if args.command == "list":
        print_list()
        return 0
    if args.command in {"doctor", "train", "eval"}:
        try:
            benchmark_id = get_benchmark(args.benchmark).id
            backbone_id = get_backbone(args.backbone).id
            if getattr(args, "octopus_stage1_root", None) is not None and (
                backbone_id not in {"llava", "internvl"} or benchmark_id not in {"ucit", "mllm_dcl", "mllm_acl"}
            ):
                raise ValueError("--octopus-stage1-root requires an image training benchmark")
            if benchmark_id in {"cl_vista", "general_video"} or (benchmark_id == "general" and backbone_id in VIDEO_BACKBONES):
                from .backbones.video.cli import run as run_video

                return run_video(args)
            if backbone_id in VIDEO_BACKBONES:
                raise ValueError("Video backbones require --benchmark cl_vista (CL-VISTA) or general_video / general")
            if getattr(args, "skip_score", False):
                raise ValueError("--skip-score is only supported with --benchmark cl_vista (CL-VISTA)")
        except (KeyError, ValueError, RuntimeError, OSError) as error:
            print(f"mcitlib: {error}", file=sys.stderr)
            return 2
    if args.command == "doctor":
        from .doctor import main_doctor
        from .paths import bootstrap_sys_path

        try:
            bootstrap_sys_path()
        except RuntimeError as error:
            print(f"mcitlib: {error}", file=sys.stderr)
            return 2
        return main_doctor(args)
    if args.command == "smoke":
        from .smoke import build_plan, execute_plan

        try:
            plan = build_plan(args.paths, args.run_dir, args.samples, args.max_steps,
                              args.gpus or os.environ.get("MCITLIB_GPUS"),
                              args.master_port or (int(os.environ["MCITLIB_MASTER_PORT"])
                                                   if os.environ.get("MCITLIB_MASTER_PORT") else None),
                              benchmark=args.benchmark, adapter_dir=args.adapter_dir, backbone=args.backbone)
            if args.execute:
                plan = execute_plan(plan, args.paths)
        except (KeyError, ValueError, FileNotFoundError, OSError, RuntimeError) as error:
            print(json.dumps({"status": "failed", "error": str(error)}, ensure_ascii=False, indent=2))
            return 2
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0 if plan["status"] in {"preview", "completed"} else 1
    if args.command == "metrics":
        from .eval.metrics import method_accuracy_dir, metrics_from_path

        try:
            tasks = get_benchmark(args.benchmark).tasks if args.benchmark else None
            resolver = None
            method_id = None
            if args.run_dir is None:
                if not (args.method and args.benchmark):
                    raise ValueError("pass --run-dir, or --method and --benchmark (with --paths)")
                from .paths import PathResolver
                from .paths import repo_root as checkout_root
                from .registry import get_method

                resolver = PathResolver.from_file(args.paths, repo_root=checkout_root())
                method_id = get_method(args.method).id
                result_dir = resolver.method_results_dir(method_id, args.backbone) / RESULT_DIRS[get_benchmark(args.benchmark).id]
                args.run_dir = method_accuracy_dir(result_dir, method_id)
            result = metrics_from_path(args.run_dir, tasks=tasks)
            if args.include_efficiency:
                from .eval.efficiency import efficiency_from_run_dirs
                from .paths import PathResolver
                from .paths import repo_root as checkout_root
                from .registry import get_method

                eff_dirs = list(args.efficiency_run_dir or [])
                if not eff_dirs:
                    if not (args.method and args.benchmark):
                        raise ValueError("--include-efficiency requires --efficiency-run-dir or --method/--benchmark")
                    resolver = resolver or PathResolver.from_file(args.paths, repo_root=checkout_root())
                    method_id = method_id or get_method(args.method).id
                    eff_dirs = [resolver.run_dir(args.benchmark, method_id, backbone=args.backbone)]
                result["efficiency"] = efficiency_from_run_dirs(
                    eff_dirs,
                    context={"backbone": args.backbone, "method": method_id, "benchmark": args.benchmark},
                )
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except (KeyError, ValueError, FileNotFoundError, json.JSONDecodeError) as error:
            print(f"mcitlib: {error}", file=sys.stderr)
            return 2
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if args.command == "efficiency":
        from .eval.efficiency import (
            efficiency_from_run_dirs,
            format_efficiency_markdown,
            write_efficiency_summary,
        )
        from .eval.metrics import method_accuracy_dir, metrics_from_path
        from .paths import PathResolver
        from .paths import repo_root as checkout_root
        from .registry import get_method

        try:
            def _load_one(dirs: list[Path], ctx: dict[str, Any], acc_dir: Path | None, tasks_seq: Any) -> dict[str, Any]:
                extra_steps = [d.with_suffix(".steps.json") for d in dirs if d.suffix == ".json"]
                dir_inputs = [d for d in dirs if d.suffix != ".json"]
                merged_ctx = {k: v for k, v in ctx.items() if v is not None}
                expected_steps = None
                if len(dirs) == 1 and dirs[0].is_file():
                    existing = json.loads(dirs[0].read_text(encoding="utf-8"))
                    if not dir_inputs and not extra_steps[0].is_file():
                        summary = existing
                        if args.gpu_model:
                            summary["hardware"] = {
                                "gpu_model": args.gpu_model,
                                "gpu_count_detected": None,
                                "driver_version": None,
                                "cpu_count": None,
                            }
                        if acc_dir is not None and acc_dir.is_dir():
                            try:
                                summary["accuracy"] = metrics_from_path(acc_dir, tasks=tasks_seq)
                            except (FileNotFoundError, ValueError, json.JSONDecodeError):
                                pass
                        return summary
                    stored_ctx = existing.get("context") or {}
                    merged_ctx = {**stored_ctx, **merged_ctx}
                    expected_steps = (existing.get("completeness") or {}).get("expected_steps")
                summary = efficiency_from_run_dirs(
                    dir_inputs or dirs,
                    context=merged_ctx,
                    expected_steps=expected_steps,
                    gpu_model_override=args.gpu_model,
                    extra_steps_files=extra_steps,
                )
                if acc_dir is not None and acc_dir.is_dir():
                    try:
                        summary["accuracy"] = metrics_from_path(acc_dir, tasks=tasks_seq)
                    except (FileNotFoundError, ValueError, json.JSONDecodeError):
                        pass
                return summary

            if args.all_methods:
                if not args.benchmark:
                    raise ValueError("--all-methods requires --benchmark")
                resolver = PathResolver.from_file(args.paths, repo_root=checkout_root())
                benchmark_id = get_benchmark(args.benchmark).id
                tasks_seq = get_benchmark(args.benchmark).tasks
                rows = []
                for spec in METHODS:
                    rdir = resolver.run_dir(benchmark_id, spec.id, backbone=args.backbone)
                    steps_dir = rdir / ".mcitlib" / "steps"
                    if not steps_dir.is_dir() or not any(steps_dir.glob("*.json")):
                        continue
                    acc_dir = (
                        method_accuracy_dir(resolver.method_results_dir(spec.id, args.backbone) / RESULT_DIRS[benchmark_id], spec.id)
                        if benchmark_id in RESULT_DIRS
                        else None
                    )
                    rows.append(_load_one(
                        [rdir],
                        {"backbone": args.backbone, "method": spec.id, "benchmark": benchmark_id},
                        acc_dir,
                        tasks_seq,
                    ))
                if not rows:
                    raise FileNotFoundError(f"no step markers found for benchmark={benchmark_id} backbone={args.backbone}")
                payload: Any = {
                    "schema_version": 1,
                    "benchmark": benchmark_id,
                    "backbone": args.backbone,
                    "methods": rows,
                }
                md_text = format_efficiency_markdown(rows)
            else:
                dirs = list(args.run_dir or [])
                resolver = None
                method_id = None
                benchmark_id = get_benchmark(args.benchmark).id if args.benchmark else None
                acc_dir = None
                tasks_seq = get_benchmark(args.benchmark).tasks if args.benchmark else None
                if not dirs:
                    if not (args.method and args.benchmark):
                        raise ValueError("pass --run-dir, --all-methods --benchmark, or --method and --benchmark")
                    resolver = PathResolver.from_file(args.paths, repo_root=checkout_root())
                    method_id = get_method(args.method).id
                    dirs = [resolver.run_dir(benchmark_id, method_id, backbone=args.backbone)]
                if args.method and benchmark_id in RESULT_DIRS:
                    resolver = resolver or PathResolver.from_file(args.paths, repo_root=checkout_root())
                    method_id = method_id or get_method(args.method).id
                    result_dir = resolver.method_results_dir(method_id, args.backbone) / RESULT_DIRS[benchmark_id]
                    acc_dir = method_accuracy_dir(result_dir, method_id)
                summary = _load_one(
                    dirs,
                    {"backbone": args.backbone, "method": method_id or args.method, "benchmark": benchmark_id},
                    acc_dir,
                    tasks_seq,
                )
                payload = summary
                md_text = format_efficiency_markdown([summary])

            if args.output:
                write_efficiency_summary(args.output, payload)
            if args.markdown:
                md_target = Path(args.markdown)
                md_target.parent.mkdir(parents=True, exist_ok=True)
                md_target.write_text(md_text, encoding="utf-8")
        except (KeyError, ValueError, FileNotFoundError, OSError, json.JSONDecodeError) as error:
            print(f"mcitlib: {error}", file=sys.stderr)
            return 2
        if args.format == "markdown":
            print(md_text, end="")
        else:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    from .paths import PathResolver, bootstrap_sys_path, managed_path
    from .paths import repo_root as checkout_root
    from .runner import build_sequence_commands, execute_commands

    try:
        repo_root = checkout_root()
        args.config_root = managed_path(args.config_root or "configs", repo_root, label="config_root")
        if args.config_root.parent != repo_root:
            raise ValueError("config_root must be a direct child of the project root")
        bootstrap_sys_path(repo_root)
        paths = PathResolver.from_file(args.paths, repo_root=repo_root) if (
            args.paths or not args.dry_run or args.run_dir
        ) else None
        run_dir = (paths.managed_run_dir(args.run_dir) if args.run_dir else
                   paths.run_dir(args.benchmark, args.method, backbone=args.backbone)) if paths else None
    except (RuntimeError, ValueError, FileNotFoundError, OSError) as error:
        print(f"mcitlib: {error}", file=sys.stderr)
        return 2
    try:
        commands = build_sequence_commands(
            args.config_root,
            args.backbone,
            args.method,
            args.benchmark,
            paths=paths,
            task_id=args.task if args.command == "train" else args.after_task,
            only_eval=args.command == "eval",
            sequence=args.sequence,
            model_path=getattr(args, "model_path", None),
            model_base=getattr(args, "model_base", None),
            num_chunks=getattr(args, "num_chunks", None),
            gpus=args.gpus or os.environ.get("MCITLIB_GPUS"),
            master_port=args.master_port or (int(os.environ["MCITLIB_MASTER_PORT"]) if os.environ.get("MCITLIB_MASTER_PORT") else None),
            execution_profile=args.execution_profile,
            validation_fixes=True if args.validation_fixes is None else args.validation_fixes,
            expected_eval_samples=args.expected_eval_samples,
            expected_eval_hashes=args.expected_eval_hashes,
            source_benchmark=getattr(args, "source_benchmark", "mllm_dcl"),
            per_device_batch_size=getattr(args, "per_device_batch_size", None),
            gradient_checkpointing=False if getattr(args, "no_gradient_checkpointing", False) else None,
        )
        sample = getattr(args, "dgg_sample_profile", False)
        sample_manifest = getattr(args, "dgg_sample_manifest", None)
        if sample_manifest is not None and not sample:
            raise ValueError("--dgg-sample-manifest requires --dgg-sample-profile")
        if sample:
            from .registry import get_method
            if get_method(args.method).id != "dgg":
                raise ValueError("--dgg-sample-profile requires DGG")
            from .methods._dgg.sample import apply_dgg_sample_profile
            apply_dgg_sample_profile(commands, args.benchmark, repo_root, sample_manifest)
        stage1_root = getattr(args, "octopus_stage1_root", None)
        if stage1_root is not None:
            from .methods._octopus.plan import reuse_stage_one

            if paths is None:
                raise ValueError("--octopus-stage1-root requires --paths with a new checkpoint root")
            commands = reuse_stage_one(commands, stage1_root, paths.paths.ckpt_root)
        checkpoint = getattr(args, "dgg_resume_checkpoint", None)
        if checkpoint is not None:
            from .registry import get_method
            training = [item for item in commands if item.kind == "train"]
            if get_method(args.method).id != "dgg" or args.task is None or len(training) != 1:
                raise ValueError("--dgg-resume-checkpoint requires one selected DGG task")
            checkpoint = checkpoint.expanduser().resolve()
            output = Path(training[0].argv[training[0].argv.index("--output_dir") + 1]).resolve()
            if not checkpoint.is_dir() or checkpoint.parent != output or not checkpoint.name.startswith("checkpoint-"):
                raise ValueError("DGG resume checkpoint must be a checkpoint directory under that task output")
            training[0].argv.extend(["--dgg_resume_from_checkpoint", str(checkpoint)])
    except (KeyError, ValueError, FileNotFoundError) as error:
        print(f"mcitlib: {error}", file=sys.stderr)
        return 2
    if args.dry_run:
        print(json.dumps([command.as_dict() for command in commands], ensure_ascii=False, indent=2))
        return 0
    try:
        from .registry import get_method as _get_method

        _method_id = _get_method(args.method).id
        _bench_id = get_benchmark(args.benchmark).id
        _res_base = paths.method_results_dir(_method_id, args.backbone)
        if _bench_id in RESULT_DIRS:
            _eff_name = "efficiency_router_summary.json" if args.sequence == "router" else "efficiency_summary.json"
            _eff_out = _res_base / RESULT_DIRS[_bench_id] / _eff_name
        else:
            _src_bench = getattr(args, "source_benchmark", "mllm_dcl")
            _eff_out = _res_base / f"general_{_src_bench}_efficiency_summary.json"
        _eff_ctx = {
            "backbone": args.backbone,
            "method": _method_id,
            "benchmark": _bench_id,
            "sequence": args.sequence,
            "command": args.command,
        }
        results = execute_commands(
            commands,
            run_dir,
            repo_root,
            resume=args.resume,
            logs_root=paths.logs_root,
            model_root=paths.paths.model_root,
            efficiency_output=_eff_out,
            efficiency_context=_eff_ctx,
        )
    except (RuntimeError, ValueError, OSError) as error:
        print(f"mcitlib: {error}", file=sys.stderr)
        return 1
    print(json.dumps({"run_dir": str(run_dir), "steps": results}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
