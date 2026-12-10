# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Regression tests for CL-VISTA MR-LoRA router training batch scaling, max_new_tokens, and join fallback."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcitlib.backbones.video.binding import template
from mcitlib.backbones.video.protocol import routed_predictions
from mcitlib.backbones.video.workflow import TASKS, build_cl_vista_plan
from mcitlib.registry import VIDEO_BACKBONES


@pytest.mark.parametrize("backbone", sorted(VIDEO_BACKBONES))
@pytest.mark.parametrize("gpu_count", (1, 2, 4, 8))
def test_video_mrlora_router_small_batch_and_max_tokens(repo_root: Path, tmp_path: Path, backbone: str, gpu_count: int) -> None:
    node = template(tmp_path)
    plan = build_cl_vista_plan(
        repo_root / "configs",
        node,
        backbone,
        "mrlora",
        "full",
        f"router-cfg-{gpu_count}",
        gpu_count=gpu_count,
        judge_directory=tmp_path,
        per_device_batch_size=4 if gpu_count <= 4 else 2,
        skip_score=True,
    )
    router_trains = [cmd for cmd in plan if cmd.kind == "train" and cmd.sequence == "router"]
    expert_trains = [cmd for cmd in plan if cmd.kind == "train" and cmd.sequence != "router"]
    router_gens = [cmd for cmd in plan if cmd.kind == "generate" and cmd.metadata.get("router")]
    expert_gens = [cmd for cmd in plan if cmd.kind == "generate" and not cmd.metadata.get("router")]
    route_joins = [cmd for cmd in plan if cmd.kind == "route"]

    assert len(router_trains) == 8
    assert len(expert_trains) == 8
    assert len(router_gens) == 64
    assert len(expert_gens) == 64
    assert len(route_joins) == 64

    for cmd in router_trains:
        bs = int(cmd.argv[cmd.argv.index("--per_device_train_batch_size") + 1])
        ga = int(cmd.argv[cmd.argv.index("--gradient_accumulation_steps") + 1])
        epochs = int(float(cmd.argv[cmd.argv.index("--num_train_epochs") + 1]))
        assert gpu_count * bs * ga == 16
        assert epochs == 30

    for cmd in expert_trains:
        bs = int(cmd.argv[cmd.argv.index("--per_device_train_batch_size") + 1])
        ga = int(cmd.argv[cmd.argv.index("--gradient_accumulation_steps") + 1])
        assert gpu_count * bs * ga == 64

    for cmd in router_gens:
        assert "--router" in cmd.argv
        assert cmd.argv[cmd.argv.index("--max-new-tokens") + 1] == "16"

    for cmd in expert_gens:
        assert "--router" not in cmd.argv
        assert "--max-new-tokens" not in cmd.argv

    for cmd in route_joins:
        assert "--fallback-expert" in cmd.argv
        fb = cmd.argv[cmd.argv.index("--fallback-expert") + 1]
        assert fb == TASKS[cmd.task_id - 1]


def test_video_mrlora_large_per_device_bs_clamps_router_safely(repo_root: Path, tmp_path: Path) -> None:
    node = template(tmp_path)
    plan = build_cl_vista_plan(
        repo_root / "configs",
        node,
        "videollama2",
        "mrlora",
        "full",
        "clamp-check",
        gpu_count=4,
        judge_directory=tmp_path,
        per_device_batch_size=8,
        skip_score=True,
    )
    router_train = next(cmd for cmd in plan if cmd.kind == "train" and cmd.sequence == "router")
    expert_train = next(cmd for cmd in plan if cmd.kind == "train" and cmd.sequence != "router")
    assert int(router_train.argv[router_train.argv.index("--per_device_train_batch_size") + 1]) == 4
    assert int(router_train.argv[router_train.argv.index("--gradient_accumulation_steps") + 1]) == 1
    assert int(expert_train.argv[expert_train.argv.index("--per_device_train_batch_size") + 1]) == 8
    assert int(expert_train.argv[expert_train.argv.index("--gradient_accumulation_steps") + 1]) == 2


def test_routed_predictions_parses_single_label_and_audits_fallback() -> None:
    questions = [
        {"question_id": "q1", "question": "How many cars?"},
        {"question_id": "q2", "question": "Where is the chair?"},
        {"question_id": "q3", "question": "Which expert?"},
        {"question_id": "q4", "question": "Ambiguous output?"},
    ]
    router_rows = [
        {"question_id": "q1", "pred": "F."},
        {"question_id": "q2", "pred": "(G) spatial"},
        {"question_id": "q3", "pred": ""},
        {"question_id": "q4", "pred": "A or B"},
    ]
    expert_rows = {
        "counting": [
            {"question_id": q["question_id"], "question": q["question"], "pred": f"cnt:{q['question_id']}"}
            for q in questions
        ],
        "space": [
            {"question_id": q["question_id"], "question": q["question"], "pred": f"spc:{q['question_id']}"}
            for q in questions
        ],
    }

    # Strict mode (default fallback_expert=None) reports invalid router outputs as missing
    strict_rows, strict_audit = routed_predictions(questions, router_rows, expert_rows)
    assert [r["expert"] for r in strict_rows] == ["counting", "space"]
    assert len(strict_audit["missing"]) == 2

    # Fallback mode resolves noisy outputs deterministically and records them transparently
    rows, audit = routed_predictions(questions, router_rows, expert_rows, fallback_expert="counting")
    assert len(rows) == 4
    assert [r["expert"] for r in rows] == ["counting", "space", "counting", "counting"]
    assert rows[2]["router_fallback"] is True
    assert rows[3]["router_fallback"] is True
    assert audit["missing"] == []
    assert audit["fallback_count"] == 2
    assert audit["label_counts"] == {"F": 1, "G": 1}

    # Structural errors (missing router question ID) still fail strictly even with fallback_expert
    partial_rows, partial_audit = routed_predictions(questions, router_rows[:-1], expert_rows, fallback_expert="counting")
    assert len(partial_rows) == 3
    assert len(partial_audit["missing"]) == 1
    assert partial_audit["missing"][0]["reason"] == "router_prediction_missing"
