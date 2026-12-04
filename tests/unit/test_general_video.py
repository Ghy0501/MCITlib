# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Unified general video benchmark planning, CLI routing, and deterministic MC/mixed scoring tests."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcitlib.backbones.video.binding import template
from mcitlib.backbones.video.general import build_general_video_plan
from mcitlib.backbones.video.general_score import extract_choice_letter, score_mcqa, score_mixed
from mcitlib.registry import METHODS, VIDEO_BACKBONES


def test_extract_choice_letter_variants() -> None:
    opts = ["Running fast", "Sitting still", "Jumping high"]
    assert extract_choice_letter("B", opts) == "B"
    assert extract_choice_letter("(c)", opts) == "C"
    assert extract_choice_letter("Answer: A.", opts) == "A"
    assert extract_choice_letter("The answer is (B) Sitting still.", opts) == "B"
    assert extract_choice_letter("Sitting still", opts) == "B"
    assert extract_choice_letter("D", opts) is None


def test_score_mcqa_and_mixed(tmp_path: Path) -> None:
    q_path = tmp_path / "q.json"
    a_path = tmp_path / "a.json"
    p_path = tmp_path / "preds.jsonl"
    out_path = tmp_path / "score.json"

    questions = [
        {"question_id": "q1", "eval_type": "mcqa", "subtask": "Action", "options": ["up", "down"], "question": "q1"},
        {"question_id": "q2", "eval_type": "mcqa", "subtask": "Action", "options": ["left", "right"], "question": "q2"},
        {"question_id": "q3", "eval_type": "open_ended", "subtask": "Art", "question": "q3"},
    ]
    answers = [
        {"question_id": "q1", "eval_type": "mcqa", "subtask": "Action", "options": ["up", "down"], "answer": "(A) up", "answer_letter": "A"},
        {"question_id": "q2", "eval_type": "mcqa", "subtask": "Action", "options": ["left", "right"], "answer": "(B) right", "answer_letter": "B"},
        {"question_id": "q3", "eval_type": "open_ended", "subtask": "Art", "answer": "dolly zoom"},
    ]
    preds = [
        {"id": "q1", "question_id": "q1", "question": "q1", "answer": "(A) up", "pred": "(A) up"},
        {"id": "q2", "question_id": "q2", "question": "q2", "answer": "(B) right", "pred": "A"},
        {"id": "q3", "question_id": "q3", "question": "q3", "answer": "dolly zoom", "pred": "It is a dolly zoom shot."},
    ]
    q_path.write_text(json.dumps(questions), encoding="utf-8")
    a_path.write_text(json.dumps(answers), encoding="utf-8")
    p_path.write_text("\n".join(json.dumps(r) for r in preds) + "\n", encoding="utf-8")

    # MCQA-only check on first two
    mc_out = tmp_path / "mc.json"
    q_mc = tmp_path / "q_mc.json"
    a_mc = tmp_path / "a_mc.json"
    q_mc.write_text(json.dumps(questions[:2]), encoding="utf-8")
    a_mc.write_text(json.dumps(answers[:2]), encoding="utf-8")
    mc_res = score_mcqa(q_mc, a_mc, p_path, mc_out)
    assert mc_res["samples"] == 2 and mc_res["correct"] == 1 and mc_res["accuracy"] == 50.0
    assert mc_res["per_subtask"]["Action"]["accuracy"] == 50.0

    # Mixed pending OE judge
    mixed_pending = score_mixed(q_path, a_path, p_path, out_path, skip_oe_judge=True)
    assert mixed_pending["oe_pending"] is True
    assert mixed_pending["mc"]["correct"] == 1
    oe_file = p_path.parent / "oe" / "predictions.jsonl"
    assert oe_file.is_file() and len(oe_file.read_text().splitlines()) == 1

    # Simulate completed native-score/results.txt for OE and re-aggregate
    res_dir = oe_file.parent / "native-score"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "results.txt").write_text(
        "Original Average Score (0-5): 4.0000\nNormalized Average Score (0-100): 80.0000\nNumber of samples: 1\n",
        encoding="utf-8",
    )
    mixed_done = score_mixed(q_path, a_path, p_path, out_path, skip_oe_judge=True)
    assert mixed_done["oe_pending"] is False
    assert mixed_done["oe"]["accuracy"] == 80.0
    # Overall = (1*100 + 80*1) / 3 = 60.0
    assert abs(mixed_done["overall_accuracy"] - 60.0) < 1e-6


@pytest.mark.parametrize("backbone", sorted(VIDEO_BACKBONES))
def test_build_general_video_plan_all_methods_and_base(repo_root: Path, backbone: str) -> None:
    node = template(Path("/tmp/mcitlib-gv-probe"))
    # Base zero-shot (after_task=0)
    base_cmds = build_general_video_plan(
        repo_root / "configs", node, backbone, "lora_ft", "full", "r1",
        after_task=0, judge_directory="/tmp/judge", skip_score=False,
    )
    gens = [c for c in base_cmds if c.kind == "generate"]
    assert len(gens) == 5
    assert [c.metadata["general_video_benchmark"] for c in gens] == [
        "mvbench", "nextqa", "longvideobench", "mmbench_video", "mmvu"
    ]
    assert all("--merged" in c.argv for c in gens)
    expected_limits = {"mvbench": 32, "nextqa": 32, "longvideobench": 32, "mmbench_video": 256, "mmvu": 128}

    def limits(plan):
        return {c.metadata["general_video_benchmark"]: int(c.argv[c.argv.index("--max-new-tokens") + 1])
                for c in plan if c.kind == "generate"}

    assert limits(gens) == expected_limits

    # All 17 methods with and without skip_score
    for spec in METHODS:
        full_cmds = build_general_video_plan(
            repo_root / "configs", node, backbone, spec.id, "full", "r1",
            after_task=8, judge_directory="/tmp/judge", skip_score=False,
        )
        assert limits(full_cmds) == expected_limits
        assert [c.kind for c in full_cmds] == [
            "generate", "score_mcqa",
            "generate", "score",
            "generate", "score_mcqa",
            "generate", "score",
            "generate", "score_mixed",
        ]
        skip_cmds = build_general_video_plan(
            repo_root / "configs", node, backbone, spec.id, "full", "r1",
            after_task=8, judge_directory="/tmp/judge", skip_score=True,
        )
        assert [c.kind for c in skip_cmds] == [
            "generate", "score_mcqa",
            "generate",
            "generate", "score_mcqa",
            "generate",
            "generate", "score_mixed",
        ]
        mmvu_score = skip_cmds[-1]
        assert "--skip-oe-judge" in mmvu_score.argv


def test_cli_eval_general_video_dry_run(tmp_path: Path, capsys) -> None:
    from mcitlib.backbones.video.binding import template
    from mcitlib.cli import main

    node_path = tmp_path / "node.json"
    node_path.write_text(json.dumps(template(tmp_path / "rt")), encoding="utf-8")
    assert main([
        "eval", "--backbone", "videollava", "--method", "lora_ft", "--benchmark", "general_video",
        "--video-node", str(node_path), "--video-run-id", "gv1", "--after-task", "8", "--dry-run",
    ]) == 0
    cmds = json.loads(capsys.readouterr().out)
    assert len(cmds) == 10
    # Also verify train rejects general_video
    assert main([
        "train", "--backbone", "videollava", "--method", "lora_ft", "--benchmark", "general_video",
        "--video-node", str(node_path), "--dry-run",
    ]) == 2
