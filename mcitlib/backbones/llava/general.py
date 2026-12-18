# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Build LLaVA/InternVL general-purpose benchmark inference and scoring sequences."""
from __future__ import annotations

import json
from pathlib import Path

from ...config.loader import deep_merge, load_layered_config, read_yaml
from ...config.schema import Command
from ...gpus import parse_gpus
from ...registry import get_benchmark, get_method

EVAL_ENTRY = "mcitlib.backbones.llava.eval_runners.entry"
GENERAL_VQA = "mcitlib.backbones.llava.eval_runners.general_model_vqa"
GENERAL_MMBENCH = "mcitlib.backbones.llava.eval_runners.general_model_vqa_mmbench"
GENERAL_MRLORA = "mcitlib.methods._mrlora.eval_runners.general_routed"
GENERAL_SCORER = "mcitlib.eval.general"
MERGED_CHECKPOINT_METHODS = frozenset({"sefe", "keeplora"})


def _resolve_mrlora_paths(
    config_root: Path,
    backbone_id: str,
    source_id: str,
    source_v3_name: str,
    method_id: str,
    after_task: int,
    values: dict,
) -> tuple[str, dict[str, str]]:
    router_task = (
        values.get("router", {})
        .get("benchmarks", {})
        .get(source_id, {})
        .get("tasks", {})
        .get(f"task_{after_task}")
    )
    if not isinstance(router_task, dict):
        raise ValueError(f"no {source_v3_name} router config for {method_id} task {after_task}")
    router_values = deep_merge(values, router_task)
    router_path = router_values.get("train_config", {}).get("output_dir")
    if not router_path:
        raise ValueError(f"no {source_v3_name} router checkpoint for {method_id} task {after_task}")

    expert_paths: dict[str, str] = {}
    for tid in range(1, after_task + 1):
        task_values = values if tid == after_task else load_layered_config(
            config_root, backbone_id, source_id, method_id, task_id=tid
        )
        task_eval = task_values.get("eval_config", {})
        if not task_eval or "model_path" not in task_eval:
            raise ValueError(f"no {source_v3_name} eval config for {method_id} task {tid}")
        expert_paths[str(tid)] = str(task_eval["model_path"])
    return str(router_path), expert_paths


def build_general_commands(
    config_root: str | Path,
    method_id: str,
    after_task: int | None = None,
    model_path: str | None = None,
    model_base: str | None = None,
    num_chunks: int | None = None,
    backbone_id: str = "llava",
    source_benchmark: str = "mllm_dcl",
    gpu_ids: str | None = None,
) -> list[Command]:
    config_root = Path(config_root)
    repo_root = config_root.resolve().parent
    source = get_benchmark(source_benchmark)
    if source.id not in {"ucit", "mllm_dcl", "mllm_acl"}:
        raise ValueError("general evaluation source benchmark must be one of: ucit, mllm_dcl, mllm_acl")
    if after_task is None:
        after_task = len(source.tasks)
    elif isinstance(after_task, bool) or not isinstance(after_task, int) or not (1 <= after_task <= len(source.tasks)):
        raise ValueError(
            f"image general evaluation --after-task must be in 1..{len(source.tasks)} for {source.id} "
            f"(got {after_task!r}; --after-task 0 base-model mode is only supported for general_video)"
        )
    method = get_method(method_id)
    values = load_layered_config(config_root, backbone_id, source.id, method.id, task_id=after_task)
    eval_config = values.get("eval_config", {})
    if not eval_config or "model_path" not in eval_config:
        raise ValueError(f"no {source.v3_name} eval config for {method.id} task {after_task}")
    model_values = values["model_config"]
    model_config = model_values if isinstance(model_values, dict) else json.loads(
        (repo_root / model_values).read_text(encoding="utf-8")
    )
    if method.id in {"disco", "hide"}:
        tower = model_config["clip_tower" if backbone_id == "internvl" else "vision_tower"]
        eval_config = {**eval_config, "num_task": after_task, "text_tower": tower}
    selected_model = model_path or eval_config["model_path"]
    uses_merged_checkpoint = (
        model_base is None
        and (
            method.id in MERGED_CHECKPOINT_METHODS
            or str(selected_model).endswith("_merged")
            or str(selected_model) == str(model_config["model_name"])
        )
    )
    selected_base = None if uses_merged_checkpoint else (model_base or model_config["model_name"])
    use_mrlora_router = method.id == "mrlora" and model_path is None
    router_path: str | None = None
    expert_paths_json: str | None = None
    if use_mrlora_router:
        router_path, expert_paths = _resolve_mrlora_paths(
            config_root, backbone_id, source.id, source.v3_name, method.id, after_task, values
        )
        expert_paths_json = json.dumps(expert_paths, sort_keys=True)

    gpu_list = parse_gpus(gpu_ids)
    chunks = (
        num_chunks
        if num_chunks is not None
        else (len(gpu_list) if gpu_list else int(eval_config.get("gpu_num", 1)))
    )
    if chunks < 1:
        raise ValueError("num_chunks must be positive")
    can_parallel = chunks > 1 and (gpu_list is None or len(gpu_list) >= chunks)
    benchmark = read_yaml(config_root / "benchmarks/general.yaml")
    commands: list[Command] = []
    order = 0

    def add(argv: list[str], name: str, chunk: int | None = None) -> None:
        nonlocal order
        env = {"MCITLIB_METHOD": method.id}
        if method.id == "same":
            env["MCITLIB_SAME_CLIP_TOWER"] = (
                model_config["clip_tower"] if backbone_id == "internvl" else model_config["vision_tower"]
            )
        if method.model_override:
            env["MCITLIB_MODEL_OVERRIDE"] = method.model_override
        metadata: dict[str, object] = {"order": order, "general_benchmark": name}
        if chunk is not None:
            if method.id in {"disco", "hide"}:
                env["MCITLIB_IMAGE_PROTOTYPES"] = "mean-v1"
            env["CUDA_VISIBLE_DEVICES"] = gpu_list[chunk % len(gpu_list)] if gpu_list else str(chunk)
            if can_parallel:
                metadata["parallel_group"] = f"general:{source.id}:{after_task}:{name}"
                metadata["parallel_total"] = chunks
        commands.append(Command(
            argv=argv, env=env, kind="eval", task_id=after_task, sequence="general",
            metadata=metadata,
        ))
        order += 1

    for task in benchmark["tasks"]:
        name = task["id"]
        data = json.loads((config_root / "data_configs/General_benchmark" / task["data_config"]).read_text())
        result_dir = Path(data["result_path"]) / source.v3_name / task["output_name"] / eval_config["stage"]
        merged = result_dir / "merge.jsonl"
        target = GENERAL_MMBENCH if name == "mmbench" else GENERAL_VQA
        inputs = []
        for chunk in range(chunks):
            answers = result_dir / f"{chunks}_{chunk}.jsonl"
            inputs.append(str(answers))
            if use_mrlora_router:
                assert router_path is not None and expert_paths_json is not None
                argv = [
                    "python", "-m", EVAL_ENTRY, GENERAL_MRLORA,
                    "--mode", "mmbench" if name == "mmbench" else "vqa",
                    "--router-path", router_path,
                    "--expert-paths", expert_paths_json,
                    "--source-benchmark", source.id,
                ]
                if selected_base is not None:
                    argv.extend(("--model-base", str(selected_base)))
            else:
                argv = [
                    "python", "-m", EVAL_ENTRY, target,
                    "--model-path", str(selected_model),
                ]
                if selected_base is not None:
                    argv.extend(("--model-base", str(selected_base)))
            argv.extend([
                "--question-file", data["test_path"], "--answers-file", str(answers),
                "--num-chunks", str(chunks), "--chunk-idx", str(chunk),
                "--temperature", "0", "--conv-mode", "vicuna_v1",
            ])
            if name != "mmbench":
                argv.extend(("--image-folder", data["test_folder"]))
            else:
                argv.append("--single-pred-prompt")
            if not use_mrlora_router:
                for key, flag in (
                    ("num_task", "--num-task"), ("text_tower", "--text-tower"),
                    ("prefix_len", "--prefix-len"), ("cur_task", "--cur-task"), ("num_tasks", "--num-tasks"),
                ):
                    if eval_config.get(key) is not None:
                        argv.extend((flag, str(eval_config[key])))
            add(argv, name, chunk)
        add(["python", "-m", GENERAL_SCORER, "merge", "--inputs", *inputs, "--output", str(merged)], name)
        score = [
            "python", "-m", GENERAL_SCORER, "score", "--benchmark", name,
            "--result-file", str(merged), "--output", str(result_dir / "score.json"),
        ]
        if name == "pope":
            score.extend(("--question-file", data["test_path"], "--annotation-dir", data["anno_path"]))
        elif name == "mme":
            score.extend(("--question-file", data["test_path"], "--annotation-dir", data["test_folder"]))
        else:
            score.extend(("--annotation-file", data["anno_path"] if name == "seed" else data["test_path"]))
        add(score, name)
    return commands
