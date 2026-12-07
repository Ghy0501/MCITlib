# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Unified general video benchmark planning, CLI routing, and deterministic MC/mixed scoring tests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from mcitlib.backbones.video.binding import template
from mcitlib.backbones.video.general import build_general_video_plan
from mcitlib.backbones.video.general_routed import (
    CL_VISTA_LABEL_TO_TASK_ID,
    _run_sharded_routed_generate,
    run_two_phase_shard,
    select_video_general_expert,
    summarize_routing,
)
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
    assert mixed_pending["overall_accuracy"] is None
    assert mixed_pending["mc"]["correct"] == 1
    oe_file = p_path.parent / "oe" / "predictions.jsonl"
    assert oe_file.is_file() and len(oe_file.read_text().splitlines()) == 1

    # Simulate completed native-score/results.txt WITHOUT source_meta.json -> must stay pending (unverified)
    res_dir = oe_file.parent / "native-score"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "results.txt").write_text(
        "Original Average Score (0-5): 4.0000\nNormalized Average Score (0-100): 80.0000\nNumber of samples: 1\n",
        encoding="utf-8",
    )
    mixed_unverified = score_mixed(q_path, a_path, p_path, out_path, skip_oe_judge=True)
    assert mixed_unverified["oe_pending"] is True
    assert mixed_unverified["overall_accuracy"] is None

    # With matching source_meta.json (as written by judge_service.py), aggregate verified OE score
    (res_dir / "source_meta.json").write_text(
        json.dumps({
            "schema_version": 1,
            "predictions_sha256": hashlib.sha256(oe_file.read_bytes()).hexdigest(),
            "expected_count": 1,
            "question_ids": ["q3"],
        }),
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


def test_select_video_general_expert_mapping_and_fallbacks() -> None:
    assert CL_VISTA_LABEL_TO_TASK_ID == {
        "F": 1, "G": 2, "D": 3, "A": 4, "C": 5, "E": 6, "H": 7, "B": 8,
    }
    all_tasks = list(range(1, 9))
    assert select_video_general_expert("F", all_tasks) == (1, "F", None)
    assert select_video_general_expert("  (b). ", all_tasks) == (8, "B", None)
    assert select_video_general_expert("A: movie expert", all_tasks) == (4, "A", None)
    # Unavailable expert (task 8) falls back to latest available (3)
    assert select_video_general_expert("B", [1, 2, 3]) == (3, "B", "unavailable_expert")
    # Empty, ambiguous, and unparsed outputs fall back to latest available
    assert select_video_general_expert("   ", [1, 2, 3]) == (3, None, "empty_output")
    assert select_video_general_expert("BAD", all_tasks) == (8, None, "unparsed_router_output")
    assert select_video_general_expert("B/A", all_tasks) == (8, None, "unparsed_router_output")
    assert select_video_general_expert("A or B", all_tasks) == (8, None, "unparsed_router_output")
    assert select_video_general_expert("I think it is sports", [1, 2, 3]) == (3, None, "unparsed_router_output")


@pytest.mark.parametrize("backbone", sorted(VIDEO_BACKBONES))
def test_mrlora_general_video_plan_uses_two_phase_router(repo_root: Path, backbone: str) -> None:
    node = template(Path("/tmp/mcitlib-gv-mrlora"))
    cmds = build_general_video_plan(
        repo_root / "configs", node, backbone, "mrlora", "full", "r1",
        after_task=3, judge_directory="/tmp/judge", skip_score=False,
    )
    gens = [c for c in cmds if c.kind == "generate"]
    assert len(gens) == 5
    for cmd in gens:
        assert cmd.metadata.get("routed_mrlora") is True
        assert cmd.env.get("MCITLIB_NO_VENDORED_PATH") == "1"
        assert cmd.argv[:4] == ["python", "-u", "-m", "mcitlib.backbones.video.general_routed"]
        router = cmd.argv[cmd.argv.index("--router") + 1]
        assert router.endswith(f"/full/{backbone}/mrlora/r1/router-3-{backbone}-lora")
        experts = json.loads(cmd.argv[cmd.argv.index("--expert-paths") + 1])
        assert sorted(experts) == ["1", "2", "3"]
        for tid in ("1", "2", "3"):
            assert experts[tid].endswith(f"/full/{backbone}/mrlora/r1/expert-{tid}-{backbone}-lora")

    # Zero-shot base (after_task=0) still uses base checkpoint directly, not router
    base_cmds = build_general_video_plan(
        repo_root / "configs", node, backbone, "mrlora", "full", "r1",
        after_task=0, judge_directory="/tmp/judge", skip_score=False,
    )
    base_gens = [c for c in base_cmds if c.kind == "generate"]
    assert all(not c.metadata.get("routed_mrlora") and "--merged" in c.argv for c in base_gens)


def test_run_two_phase_shard_loads_router_and_each_expert_once(tmp_path: Path) -> None:
    from types import SimpleNamespace

    media_dir = tmp_path / "media"
    media_dir.mkdir()
    for stem in ("v1", "v2", "v3", "v4"):
        (media_dir / f"{stem}.mp4").write_bytes(b"fake")

    questions = [
        {"question_id": "q1", "video_name": "v1", "question": "how many?"},
        {"question_id": "q2", "video_name": "v2", "question": "why?"},
        {"question_id": "q3", "video_name": "v3", "question": "count again?"},
        {"question_id": "q4", "video_name": "v4", "question": "mystery?"},
    ]
    shard_keys = [(str, q["question_id"]) for q in questions]
    answer_map = {k: f"ans-{k[1]}" for k in shard_keys}
    expert_paths = {1: tmp_path / "exp1", 2: tmp_path / "exp2", 3: tmp_path / "exp3"}
    args = SimpleNamespace(
        backbone="videollava",
        base=str(tmp_path / "base"),
        router=str(tmp_path / "router"),
        media=str(media_dir),
        max_new_tokens=32,
        router_max_new_tokens=16,
        num_chunks=1,
        chunk_idx=0,
        log_every=2,
    )

    loaded: list[str] = []

    def fake_loader(backbone, ckpt, base):
        loaded.append(Path(ckpt).name)
        return Path(ckpt).name, None, None

    route_outputs = {"how many?": "F", "why?": "B", "count again?": "F.", "mystery?": "???"}

    def fake_router_infer(backbone, model, proc, tok, vpath, q, max_tok):
        assert model == "router"
        return route_outputs[q]

    def fake_expert_infer(backbone, model, proc, tok, vpath, q, max_tok):
        assert max_tok == 32
        return f"{model}:{q}"

    rows = run_two_phase_shard(
        args, questions, shard_keys, answer_map, expert_paths, len(questions),
        loader=fake_loader, router_infer=fake_router_infer, expert_infer=fake_expert_infer,
    )
    # Router loaded once, then only selected experts 1 and 3 (expert 2 unused -> never loaded!)
    assert loaded == ["router", "exp1", "exp3"]
    assert [r["question_id"] for r in rows] == ["q1", "q2", "q3", "q4"]
    assert [r["routed_expert"] for r in rows] == [1, 3, 1, 3]
    assert rows[0]["pred"] == "exp1:how many?"
    assert rows[1]["router_fallback"] == "unavailable_expert"
    assert rows[3]["router_fallback"] == "unparsed_router_output"
    summary = summarize_routing(rows, [1, 2, 3])
    assert summary["expert_counts"] == {"1": 2, "3": 2}
    assert summary["fallback_total"] == 2
    assert summary["fallback_reasons"] == {"unavailable_expert": 1, "unparsed_router_output": 1}


def test_run_sharded_routed_generate_merges_in_order_and_writes_summary(tmp_path: Path) -> None:
    from types import SimpleNamespace

    questions = [{"question_id": f"q{i}", "video_name": f"v{i}", "question": f"Q{i}"} for i in range(4)]
    question_keys = [(str, q["question_id"]) for q in questions]
    out = tmp_path / "mvbench" / "predictions.jsonl"
    args = SimpleNamespace(
        backbone="videollama2",
        base=str(tmp_path / "base"),
        router=str(tmp_path / "router"),
        expert_paths=json.dumps({"1": str(tmp_path / "e1"), "2": str(tmp_path / "e2")}),
        media=str(tmp_path / "media"),
        questions=str(tmp_path / "q.json"),
        answers=str(tmp_path / "a.json"),
        predictions=str(out),
        max_new_tokens=32,
        router_max_new_tokens=16,
        log_every=50,
    )

    class FakeProc:
        def __init__(self, cmd, env):
            idx = int(cmd[cmd.index("--chunk-idx") + 1])
            shard_out = Path(cmd[cmd.index("--predictions") + 1])
            shard_out.parent.mkdir(parents=True, exist_ok=True)
            chunk = questions[idx * 2 : idx * 2 + 2]
            with shard_out.open("w", encoding="utf-8") as handle:
                for q in chunk:
                    row = {
                        "id": q["question_id"],
                        "question_id": q["question_id"],
                        "question": q["question"],
                        "answer": "A",
                        "pred": "A",
                        "routed_expert": idx + 1,
                        "router_label": "F" if idx == 0 else "G",
                        "router_raw": "F" if idx == 0 else "G",
                    }
                    handle.write(json.dumps(row) + "\n")

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0

    _run_sharded_routed_generate(args, questions, question_keys, [1, 2], ["0", "1"], popen_factory=FakeProc)
    merged = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["question_id"] for r in merged] == ["q0", "q1", "q2", "q3"]
    summary = json.loads(out.with_name("routing_summary.json").read_text(encoding="utf-8"))
    assert summary == {
        "total": 4,
        "available_task_ids": [1, 2],
        "expert_counts": {"1": 2, "2": 2},
        "label_counts": {"F": 2, "G": 2},
        "fallback_total": 0,
        "fallback_reasons": {},
    }
