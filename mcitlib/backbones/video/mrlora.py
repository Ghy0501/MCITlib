# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Historical CVU expert/router training with domain-scoped question-ID selection."""
from __future__ import annotations

import json
from pathlib import Path

from ...config.schema import Command
from ...gpus import scale_batch
from .commands import NATIVE, lora_train_command, video_command
from .workflow import TASKS, score_command


def build_mrlora_plan(config, node, backbone, mode, run_id, master_port, gpu_count, judge_directory, *, eval_source=None):
    if gpu_count < 1:
        raise ValueError("gpu_count must be at least 1")
    assert mode in {"full", "sample"}
    source = config.parent
    reference = config / "train_configs/MR-LoRA" / NATIVE[backbone] / "CL-VISTA"
    suffix = Path(mode) / backbone / "mrlora" / run_id
    origin = suffix.with_name(eval_source) if eval_source else suffix
    checkpoints = Path(node["checkpoints"]) / origin
    expert_results = Path(node["results"]) / origin
    results = Path(node["results"]) / suffix
    base = node["models"][backbone]["model_view"]
    expert_dir = {domain: checkpoints / f"expert-{i}-{backbone}-lora" for i, domain in enumerate(TASKS, 1)}
    router_dir = {i: checkpoints / f"router-{i}-{backbone}-lora" for i in range(1, len(TASKS) + 1)}
    expert_eval = {}
    commands = []
    protocol = "expanded-greedy-v2" if backbone == "videollava" else None

    def generate(checkpoint, domain, output, task, route=False):
        data = node["tasks"][domain][mode]
        flags = {
            "base": base, "checkpoint": checkpoint, "media": node["media"],
            "questions": data["test_q_path"], "answers": data["test_a_path"], "predictions": output,
        }
        if route:
            flags["max-new-tokens"] = 16
        options = {"router_protocol": protocol} if route and protocol else None
        command = video_command(source, backbone, "generate", flags, task=task, method_options=options)
        if route:
            command.argv.append("--router")
        command.metadata.update(eval_domain=domain, router=route, expert_pool_scope="retrospective-eight")
        commands.append(command)

    for task, expert in enumerate(TASKS, 1):
        if eval_source:
            break
        data = node["tasks"][expert][mode]
        expert_budget = json.loads((reference / "train" / f"task{task}.json").read_text())
        router_budget = json.loads((reference / "train_router" / f"task{task}.json").read_text())
        if mode == "sample":
            if 64 % gpu_count != 0:
                raise ValueError(f"sample global batch 64 is not divisible by {gpu_count} GPUs")
            expert_budget.update(lr=2e-4, batch_size=1, grad_acc=64 // gpu_count, epoch=1)
        elif expert_budget.get("gpu_num", 2) != gpu_count:
            eb, ega = scale_batch(expert_budget.get("gpu_num", 2), expert_budget["batch_size"], expert_budget["grad_acc"], gpu_count)
            expert_budget.update(gpu_num=gpu_count, batch_size=eb, grad_acc=ega)
        if router_budget.get("gpu_num", 2) != gpu_count:
            rb, rga = scale_batch(router_budget.get("gpu_num", 2), router_budget["batch_size"], router_budget["grad_acc"], gpu_count)
            router_budget.update(gpu_num=gpu_count, batch_size=rb, grad_acc=rga)
        commands.append(lora_train_command(
            source, node, backbone, "mrlora", task, data["train_path"], expert_dir[expert], expert_budget, master_port,
        ))
        router = lora_train_command(
            source, node, backbone, "mrlora", task, data["router_path"],
            router_dir[task], router_budget, master_port, previous=router_dir.get(task - 1),
        )
        router.sequence = "router"
        commands.append(router)

    for task, expert in enumerate(TASKS, 1):
        for domain in TASKS:
            predicted = expert_results / "expert" / expert / domain / "predictions.jsonl"
            expert_eval[expert, domain] = predicted
            if eval_source:
                continue
            generate(expert_dir[expert], domain, predicted, task)
            commands.append(score_command(source, predicted, judge_directory, task=task))

    for task in range(1, len(TASKS) + 1):
        for domain in TASKS:
            predicted = results / "router" / f"task{task}" / domain / "predictions.jsonl"
            generate(router_dir[task], domain, predicted, task, route=True)
            routed = results / "routed" / f"task{task}" / domain / "predictions.jsonl"
            experts = {name: str(expert_eval[name, domain]) for name in TASKS}
            commands.append(Command([
                "python", "-m", "mcitlib.backbones.video.router_join",
                "--questions", node["tasks"][domain][mode]["test_q_path"],
                "--router-predictions", str(predicted), "--experts", json.dumps(experts),
                "--output", str(routed), "--fallback-expert", TASKS[task - 1],
                *(["--router-protocol", protocol] if protocol else []),
            ], cwd=str(source), kind="route", task_id=task, sequence="router"))
            commands.append(score_command(source, routed, judge_directory, task=task))
    return commands
