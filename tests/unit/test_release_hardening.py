# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Regression tests for v4 release security, correctness, and engineering hardening."""
from __future__ import annotations

import inspect
import io
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mcitlib.backbones.video.binding import template as video_node_template
from mcitlib.backbones.video.cli import _prepare_cl_vista_resume
from mcitlib.backbones.video.general_routed import (
    _infer_router_one,
    generate_routed,
    select_video_general_expert,
)
from mcitlib.backbones.video.general_score import extract_choice_letter, score_mcqa_rows, score_mixed
from mcitlib.backbones.video.workflow import build_cl_vista_plan
from mcitlib.config.schema import Command, PathSet
from mcitlib.eval.efficiency import efficiency_from_run_dirs
from mcitlib.eval.metrics import metrics_from_path
from mcitlib.methods._mrlora.prompts import select_general_expert
from mcitlib.paths import PathResolver
from mcitlib.registry import METHODS
from mcitlib.runner import _step_identity, build_sequence_commands, execute_commands, plan_step_ids
from mcitlib.validation.internvl_retention import FreshMergedRetention


def test_coin_api_defaults_to_official_openai_and_redacts_keys(monkeypatch, caplog) -> None:
    from mcitlib.backbones.llava.eval_runners.coin import api
    from mcitlib.backbones.llava.eval_runners.coin.api import APIBASES, OpenAIWrapper

    assert APIBASES["OFFICIAL"] == "https://api.openai.com/v1/chat/completions"
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    secret = "sk-sentinel-valid-secret-99999"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    with caplog.at_level(logging.INFO):
        wrapper = OpenAIWrapper(model="gpt-4o-mini", verbose=True, retry=1, wait=0)
    assert wrapper.api_base == "https://api.openai.com/v1/chat/completions"
    assert secret not in caplog.text

    # /v1 base URL expands cleanly and logged URL strips userinfo and query parameters
    caplog.clear()
    monkeypatch.setenv("OPENAI_API_BASE", "https://user:urlsecret@example.test/v1?token=querysecret")
    with caplog.at_level(logging.INFO):
        wrapper_v1 = OpenAIWrapper(model="gpt-4o-mini", verbose=True, retry=1, wait=0)
    assert wrapper_v1.api_base.startswith("https://user:urlsecret@example.test/v1")
    assert "urlsecret" not in caplog.text and "querysecret" not in caplog.text
    assert "https://example.test/v1" in caplog.text

    # HTTP 401 body containing sentinel key must never leak in either inner or outer verbose logs
    caplog.clear()
    fake_resp = SimpleNamespace(
        status_code=401,
        headers={"x-request-id": "req-abc-123"},
        text=json.dumps({
            "error": {
                "type": "invalid_request_error",
                "code": "invalid_api_key",
                "message": f"Incorrect API key provided: {secret}",
            }
        }),
    )
    monkeypatch.setattr(api.requests, "post", lambda *a, **kw: fake_resp)
    with caplog.at_level(logging.INFO):
        out = wrapper.generate("hello")
    assert out == wrapper.fail_msg
    assert secret not in caplog.text
    assert "status=401" in caplog.text
    assert "req-abc-123" in caplog.text

    # Invalid key must never be echoed into assertion errors
    bad_secret = "not-a-valid-secret-88888"
    monkeypatch.setenv("OPENAI_API_KEY", bad_secret)
    with pytest.raises(AssertionError) as exc_info:
        OpenAIWrapper(model="gpt-4o-mini")
    assert bad_secret not in str(exc_info.value)


def test_eval_math_safe_parsing_and_post_check() -> None:
    from mcitlib.backbones.llava.eval_runners.coin import eval_math

    assert eval_math.post_check({
        "question_type": "free_form", "answer_type": "text", "answer": "hello", "res": "hello",
    }) is True
    assert eval_math.post_check({
        "question_type": "free_form", "answer_type": "list", "answer": "[1, 2]", "res": "[1, 2]",
    }) is True
    assert eval_math.post_check({
        "question_type": "free_form", "answer_type": "integer", "answer": 0, "prediction": "0",
    }, prefetch=True) == 0
    assert eval_math.MathVista_auxeval(None, {
        "question_type": "free_form", "answer_type": "integer", "answer": 0, "prediction": "0",
        "question": "q", "choices": None,
    }) == {"log": "Prefetch succeed", "res": 0}
    assert eval_math.post_check({
        "question_type": "free_form", "answer_type": "text", "answer": "None", "res": None,
    }) is False

    with pytest.raises(ValueError):
        eval_math._safe_parse_list("__import__('os').system('echo pwn')", strict=True)
    assert eval_math._safe_parse_list("['algebraic reasoning']", strict=False) == ["algebraic reasoning"]
    assert eval_math._safe_parse_list("plain skill label", strict=False) == ["plain skill label"]


def test_eval_math_dual_to_single_gpu_and_missing_questions_and_cache(tmp_path: Path, monkeypatch) -> None:
    pd = pytest.importorskip("pandas")
    pytest.importorskip("openpyxl")
    from mcitlib.backbones.llava.eval_runners.coin import eval_math

    tmpl = tmp_path / "llava_v1.5_7b_MathVista_MINI.xlsx"
    template_df = pd.DataFrame([
        {"index": 0, "question": "q0", "answer": "1", "question_type": "free_form", "answer_type": "integer",
         "task": "math", "skills": "['arithmetic']", "prediction": "STALE_TEMPLATE_0"},
        {"index": 1, "question": "q1", "answer": "hello", "question_type": "free_form", "answer_type": "text",
         "task": "math", "skills": "['logic']", "prediction": "STALE_TEMPLATE_1"},
    ])
    template_df.to_excel(tmpl, index=False)

    stage_dir = tmp_path / "Math" / "stage1"
    stage_dir.mkdir(parents=True)

    # P0-2: Missing chunk / incomplete predictions must fail instead of scoring stale template predictions
    c0 = stage_dir / "2_0.jsonl"
    c1 = stage_dir / "2_1.jsonl"
    c0.write_text(json.dumps({"question_id": "testmini_0", "text": "1"}) + "\n", encoding="utf-8")
    c1.write_text("", encoding="utf-8")
    result_xlsx = stage_dir / "result.xlsx"
    with pytest.raises(ValueError, match="Incomplete MathVista predictions"):
        eval_math.rebuild_mathvista_excel_from_chunks(result_xlsx, [c0, c1], template_xlsx=tmpl)

    # Sampled evaluation with explicit expected_question_ids scores ONLY the declared subset
    sampled_df = eval_math.assemble_mathvista_dataframe(
        template_df,
        [{"question_id": "testmini_1", "text": "hello"}],
        expected_question_ids=["testmini_1"],
    )
    assert len(sampled_df) == 1
    assert list(sampled_df["index"]) == [1]
    assert list(sampled_df["prediction"]) == ["hello"]

    # Complete 2-GPU chunks succeed
    c0.write_text(json.dumps({"question_id": "testmini_0", "text": "999"}) + "\n", encoding="utf-8")
    c1.write_text(json.dumps({"question_id": "testmini_1", "text": "old_wrong"}) + "\n", encoding="utf-8")
    assert eval_math.rebuild_mathvista_excel_from_chunks(result_xlsx, [c0, c1], template_xlsx=tmpl) is True

    # P0-1: Switching from 2-GPU to 1-GPU in the same directory must NOT overwrite new result.xlsx with stale 2_*.jsonl
    single_df = eval_math.assemble_mathvista_dataframe(
        template_df,
        [{"question_id": "testmini_0", "text": "1"}, {"question_id": "testmini_1", "text": "hello"}],
        expected_question_ids=["testmini_0", "testmini_1"],
    )
    single_df.to_excel(result_xlsx, index=False)

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOCAL_LLM", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    calls = 0

    class DummyJudge:
        def generate(self, prompt, temperature=0.0):
            nonlocal calls
            calls += 1
            return "wrong"

    monkeypatch.setattr(eval_math, "build_judge", lambda **kw: DummyJudge())
    score_single = eval_math.evaluate(str(result_xlsx), model="gpt-4o-mini", nproc=1)
    assert calls == 0  # both single-GPU answers match exactly (not overwritten by stale 2_*.jsonl!)
    overall = score_single.loc[score_single["Task&Skill"] == "Overall", "acc"].iloc[0]
    assert overall == pytest.approx(100.0)
    reloaded = pd.read_excel(result_xlsx)
    assert list(reloaded["prediction"].astype(str)) == ["1", "hello"]

    # P1-3: Changing ground-truth answer or LOCAL_LLM changes fingerprint; interrupted .pkl progress is preserved
    fp_base = eval_math._eval_input_fingerprint(reloaded, "gpt-4o-mini-2024-07-18", endpoint="https://api.openai.com/v1/chat/completions")
    changed_gt = reloaded.copy()
    changed_gt.at[1, "answer"] = "different_gt"
    fp_gt = eval_math._eval_input_fingerprint(changed_gt, "gpt-4o-mini-2024-07-18", endpoint="https://api.openai.com/v1/chat/completions")
    assert fp_gt != fp_base
    fp_local = eval_math._eval_input_fingerprint(reloaded, "Qwen2.5-72B", endpoint="http://127.0.0.1:8000/v1/chat/completions")
    assert fp_local != fp_base

    # Simulate interrupt after item 0 completes in judge, then resume without re-calling item 0
    needs_judge = template_df.copy()
    needs_judge["prediction"] = ["maybe_one", "maybe_two"]
    needs_judge.to_excel(result_xlsx, index=False)
    seen_prompts: list[str] = []
    fail_second = True

    class FlakyJudge:
        def generate(self, prompt, temperature=0.0):
            seen_prompts.append(prompt)
            if fail_second and "maybe_two" in prompt:
                raise RuntimeError("simulated interrupt")
            return "1" if "maybe_one" in prompt else "hello"

    monkeypatch.setattr(eval_math, "build_judge", lambda **kw: FlakyJudge())
    with pytest.raises(RuntimeError, match="simulated interrupt"):
        eval_math.evaluate(str(result_xlsx), model="gpt-4o-mini", nproc=1)
    assert len(seen_prompts) == 2  # item 0 finished and saved to .pkl; item 1 interrupted

    fail_second = False
    seen_prompts.clear()
    resumed_score = eval_math.evaluate(str(result_xlsx), model="gpt-4o-mini", nproc=1)
    assert len(seen_prompts) == 1 and "maybe_two" in seen_prompts[0]
    assert resumed_score.loc[resumed_score["Task&Skill"] == "Overall", "acc"].iloc[0] == pytest.approx(100.0)


def test_acl_math_plan_passes_explicit_merge_jsonl_for_single_and_multi_gpu(repo_root: Path, tmp_path: Path) -> None:
    paths = PathResolver(PathSet(tmp_path / "m", tmp_path / "d", tmp_path / "c", tmp_path, tmp_path / "r", tmp_path / "l"))
    for gpus, expected_chunk in (("0", "1_0.jsonl"), ("0,1", "2_1.jsonl")):
        cmds = build_sequence_commands(repo_root / "configs", "llava", "lora_ft", "mllm_acl", paths=paths, task_id=2, gpus=gpus)
        math_scorers = [c for c in cmds if any("eval_math" in tok for tok in c.argv)]
        assert len(math_scorers) == 1
        scorer = math_scorers[0]
        assert "--predictions-file" in scorer.argv
        pred_file = scorer.argv[scorer.argv.index("--predictions-file") + 1]
        assert pred_file.endswith("/merge.jsonl")
        assert "--question-file" in scorer.argv
        merges = [c for c in cmds if c.metadata.get("merge_chunks") and pred_file in c.argv]
        assert len(merges) == 1 and any(tok.endswith(expected_chunk) for tok in merges[0].argv)


def test_model_ocr_balanced_chunking_handles_small_and_empty_inputs() -> None:
    pytest.importorskip("torch")
    from mcitlib.backbones.llava.eval_runners.coin.model_ocr import get_chunk

    five = list(range(5))
    assert [len(get_chunk(five, 4, i)) for i in range(4)] == [2, 1, 1, 1]
    assert [len(get_chunk([0, 1], 4, i)) for i in range(4)] == [1, 1, 0, 0]
    assert [len(get_chunk([], 4, i)) for i in range(4)] == [0, 0, 0, 0]


@pytest.mark.parametrize("backbone", ["llava", "internvl"])
def test_mrlora_acl_expert_and_router_plans(repo_root: Path, tmp_path: Path, backbone: str) -> None:
    from mcitlib.methods._mrlora.router_results import acl as acl_router

    paths = PathResolver(PathSet(tmp_path / "m", tmp_path / "d", tmp_path / "c", tmp_path, tmp_path / "r", tmp_path / "l"))

    # P0-3: Full ordinary expert plan must NEVER invoke disabled router_results/acl.py
    expert_cmds = build_sequence_commands(repo_root / "configs", backbone, "mrlora", "mllm_acl", paths=paths)
    assert len([c for c in expert_cmds if c.kind == "train"]) == 4
    assert not any(
        "router_results/acl.py" in tok or "ACL_extract_router_result.py" in tok
        for cmd in expert_cmds for tok in cmd.argv
    )
    assert expert_cmds[-1].kind != "other"

    # Router sequence only trains real routers; standalone router eval fails upfront
    router_cmds = build_sequence_commands(repo_root / "configs", backbone, "mrlora", "mllm_acl", paths=paths, sequence="router")
    assert all(c.kind == "train" for c in router_cmds)
    assert len(router_cmds) == 4
    assert all("Router_task" in " ".join(c.argv) for c in router_cmds)

    with pytest.raises(ValueError, match="router evaluation is not supported"):
        build_sequence_commands(
            repo_root / "configs", backbone, "mrlora", "mllm_acl", paths=paths, sequence="router", only_eval=True,
        )
    with pytest.raises(NotImplementedError):
        acl_router.process_cl_results()


def test_resume_handles_a_b_a_switch_deleted_outputs_and_efficiency_isolation(tmp_path: Path) -> None:
    logs_root = tmp_path / "logs"
    run_dir = logs_root / "run1"
    pred_out = tmp_path / "pred.txt"
    score_out = tmp_path / "score.txt"

    def make_plan(tag: str) -> list[Command]:
        return [
            Command(
                [sys.executable, "-c",
                 f"from pathlib import Path; Path({str(pred_out)!r}).write_text({tag!r})",
                 "--output", str(pred_out)],
                cwd=str(tmp_path), kind="eval", task_id=1,
            ),
            Command(
                [sys.executable, "-c",
                 f"from pathlib import Path; Path({str(score_out)!r}).write_text('score:' + Path({str(pred_out)!r}).read_text())",
                 "--output", str(score_out)],
                cwd=str(tmp_path), kind="eval", task_id=1,
            ),
        ]

    # Run A -> completes both
    r_a1 = execute_commands(make_plan("A"), run_dir, tmp_path, resume=True, logs_root=logs_root)
    assert [s["status"] for s in r_a1] == ["completed", "completed"]
    assert score_out.read_text() == "score:A"

    # Resume identical A -> skips both
    r_a2 = execute_commands(make_plan("A"), run_dir, tmp_path, resume=True, logs_root=logs_root)
    assert [s["status"] for s in r_a2] == ["skipped", "skipped"]

    # Switch to B -> executes both and overwrites outputs with B
    r_b = execute_commands(make_plan("B"), run_dir, tmp_path, resume=True, logs_root=logs_root)
    assert [s["status"] for s in r_b] == ["completed", "completed"]
    assert score_out.read_text() == "score:B"

    # P1-6: Efficiency summary in shared run_dir must only count active plan B (2/2, NOT 4/2!)
    eff_b = efficiency_from_run_dirs([run_dir])
    assert eff_b["completeness"]["completed_steps"] == 2
    assert eff_b["completeness"]["expected_steps"] == 2
    assert eff_b["completeness"]["complete"] is True

    # P0-4: Switch BACK A -> B -> A must re-execute A (NOT keep B's outputs as A!)
    r_a3 = execute_commands(make_plan("A"), run_dir, tmp_path, resume=True, logs_root=logs_root)
    assert [s["status"] for s in r_a3] == ["completed", "completed"]
    assert pred_out.read_text() == "A"
    assert score_out.read_text() == "score:A"

    # Deleting produced artifact forces re-execution on resume
    pred_out.unlink()
    r_a4 = execute_commands(make_plan("A"), run_dir, tmp_path, resume=True, logs_root=logs_root)
    assert [s["status"] for s in r_a4] == ["completed", "completed"]
    assert pred_out.read_text() == "A"
    assert score_out.read_text() == "score:A"


def test_default_validation_fixes_task_bounds_and_lightweight_planning(repo_root: Path, tmp_path: Path) -> None:
    paths = PathResolver(PathSet(tmp_path / "m", tmp_path / "d", tmp_path / "c", tmp_path, tmp_path / "r", tmp_path / "l"))
    mp_cmds = build_sequence_commands(repo_root / "configs", "llava", "modalprompt", "ucit", paths=paths, task_id=2)
    mp_train = next(c for c in mp_cmds if c.kind == "train")
    assert mp_train.argv[mp_train.argv.index("--output_dir") + 1].endswith("Task2_llava")
    assert "--previous_task_model_path" in mp_train.argv

    with pytest.raises(ValueError, match="task index"):
        build_sequence_commands(repo_root / "configs", "llava", "lora_ft", "ucit", paths=paths, task_id=999)
    with pytest.raises(ValueError, match="task index"):
        build_sequence_commands(repo_root / "configs", "llava", "lora_ft", "ucit", paths=paths, task_id=0)

    # P1-5: Image general --after-task 0 must fail loudly instead of silently selecting final task
    for bb in ("llava", "internvl"):
        with pytest.raises(ValueError, match="--after-task"):
            build_sequence_commands(
                repo_root / "configs", bb, "lora_ft", "general",
                paths=paths, task_id=0, only_eval=True, source_benchmark="mllm_dcl",
            )
        default_gen = build_sequence_commands(
            repo_root / "configs", bb, "lora_ft", "general",
            paths=paths, task_id=None, only_eval=True, source_benchmark="mllm_dcl",
        )
        assert any("Task5_" in tok for cmd in default_gen for tok in cmd.argv)

    count = 0
    for bb in ("llava", "internvl"):
        for bench in ("ucit", "mllm_dcl", "mllm_acl"):
            for spec in METHODS:
                assert build_sequence_commands(repo_root / "configs", bb, spec.id, bench, paths=paths)
                count += 1
    assert count == 102


def test_keeplora_aux_commands_respect_explicit_gpus(repo_root: Path, tmp_path: Path) -> None:
    paths = PathResolver(PathSet(tmp_path / "m", tmp_path / "d", tmp_path / "c", tmp_path, tmp_path / "r", tmp_path / "l"))
    cmds = build_sequence_commands(
        repo_root / "configs", "llava", "keeplora", "mllm_dcl", paths=paths, task_id=1, gpus="4,5",
    )
    aux = [c for c in cmds if c.kind == "extra"]
    assert aux
    for cmd in aux:
        vis = cmd.env.get("CUDA_VISIBLE_DEVICES")
        assert vis is not None, f"Missing CUDA_VISIBLE_DEVICES on {cmd.argv}"
        assert set(vis.split(",")).issubset({"4", "5"}), f"Leaked GPU IDs {vis} on {cmd.argv}"


def test_metrics_from_path_validates_expected_benchmark_tasks(tmp_path: Path) -> None:
    bad = tmp_path / "bad_matrix.json"
    bad.write_text(json.dumps({"tasks": ["Other"], "matrix": [[99.0]]}), encoding="utf-8")
    with pytest.raises(ValueError, match="expected 4 tasks"):
        metrics_from_path(bad, tasks=["OCR", "Math", "VP", "APP"])

    wrong_names = tmp_path / "wrong_names.json"
    wrong_names.write_text(
        json.dumps({"tasks": ["A", "B", "C", "D"], "matrix": [[1], [1, 2], [1, 2, 3], [1, 2, 3, 4]]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="do not match expected benchmark tasks"):
        metrics_from_path(wrong_names, tasks=["OCR", "Math", "VP", "APP"])

    d = tmp_path / "resdir"
    d.mkdir()
    (d / "matrix.json").write_text(bad.read_text(), encoding="utf-8")
    with pytest.raises(ValueError, match="expected 4 tasks"):
        metrics_from_path(d, tasks=["OCR", "Math", "VP", "APP"])


def test_image_and_video_mrlora_routers_reject_multi_candidate_outputs() -> None:
    # Single-letter and single-label explanation succeed
    assert select_general_expert("ucit", "A", [1, 2, 3, 4, 5, 6]) == (1, "A", None)
    assert select_general_expert("ucit", "(C).", [1, 2, 3, 4, 5, 6]) == (3, "C", None)
    assert select_general_expert("ucit", "B) This is an academic chart.", [1, 2, 3, 4, 5, 6]) == (2, "B", None)
    assert select_video_general_expert("A: A man plays in a movie scene", list(range(1, 9))) == (4, "A", None)

    # Ambiguous words and multi-candidate outputs must fall back
    for bad in ("BAD", "B/A", "A or B", "A - B", "A) movie\nB) sports", "A) movie, B) sports"):
        assert select_general_expert("ucit", bad, [1, 2, 3, 4, 5, 6]) == (6, None, "unparsed_router_output")
        assert select_video_general_expert(bad, list(range(1, 9))) == (8, None, "unparsed_router_output")


def test_video_mcqa_article_a_and_oe_unverified_score_guard(tmp_path: Path) -> None:
    # P1-1: English article "A" in option text must NOT collide with choice letter A
    opts = ["A woman is waving", "A man is dancing", "A dog is sleeping"]
    assert extract_choice_letter("A woman is waving", opts) == "A"
    assert extract_choice_letter("A man is dancing", opts) == "B"
    assert extract_choice_letter("A dog is sleeping", opts) == "C"
    assert extract_choice_letter("The answer is A man is dancing.", opts) == "B"
    assert extract_choice_letter("A", opts) == "A"
    assert extract_choice_letter("B", opts) == "B"

    q = [{"question_id": "1", "options": opts, "subtask": "action"}]
    a = {"1": {"question_id": "1", "options": opts, "answer": "A man is dancing", "answer_letter": "B"}}
    assert score_mcqa_rows(q, a, {"1": {"question_id": "1", "pred": "A man is dancing"}})["correct"] == 1
    assert score_mcqa_rows(q, a, {"1": {"question_id": "1", "pred": "A"}})["correct"] == 0

    # P1-2: Existing results.txt without source_meta.json must NOT be reused for replaced or empty predictions
    q_path = tmp_path / "q.json"
    a_path = tmp_path / "a.json"
    p_path = tmp_path / "preds.jsonl"
    out_path = tmp_path / "score.json"
    q_path.write_text(json.dumps([{"question_id": "oe1", "eval_type": "open_ended", "question": "why?"}]), encoding="utf-8")
    a_path.write_text(json.dumps([{"question_id": "oe1", "eval_type": "open_ended", "answer": "yes"}]), encoding="utf-8")
    p_path.write_text("", encoding="utf-8")
    score_dir = tmp_path / "oe" / "native-score"
    score_dir.mkdir(parents=True)
    (score_dir / "results.txt").write_text(
        "Normalized Average Score (0-100): 80.0000\nNumber of samples: 1\n", encoding="utf-8",
    )
    res_empty = score_mixed(q_path, a_path, p_path, out_path, skip_oe_judge=True)
    assert res_empty["oe_pending"] is True and res_empty["overall_accuracy"] is None


def test_video_judge_service_writes_source_meta_and_guards_existing_dir(tmp_path: Path, monkeypatch) -> None:
    from mcitlib.backbones.video import judge_service

    pred_file = tmp_path / "cell" / "predictions.jsonl"
    pred_file.parent.mkdir(parents=True)
    pred_file.write_text(
        json.dumps({"id": "q1", "question_id": "q1", "question": "q", "answer": "a", "pred": "p"}) + "\n",
        encoding="utf-8",
    )

    score_calls = 0

    def fake_score_rows(rows, *judge, output_dir, output_json, result_path, batch_size):
        nonlocal score_calls
        score_calls += 1
        result_path.write_text("Normalized Average Score (0-100): 90.0000\nNumber of samples: 1\n", encoding="utf-8")
        return len(rows)

    monkeypatch.setattr(judge_service, "score_rows", fake_score_rows)

    def invoke() -> dict:
        req = (json.dumps({"predictions": str(pred_file)}) + "\n").encode("utf-8")
        handler = judge_service.Judge.__new__(judge_service.Judge)
        handler.connection = SimpleNamespace(settimeout=lambda _t: None)
        handler.rfile = io.BytesIO(req)
        handler.wfile = io.BytesIO()
        handler.server = SimpleNamespace(results_root=tmp_path.resolve(), judge=("m", "t"), batch_size=4)
        handler.handle()
        return json.loads(handler.wfile.getvalue().decode("utf-8"))

    # First call scores and writes source_meta.json with prediction digest and question IDs
    r1 = invoke()
    assert r1["status"] == "scored" and score_calls == 1
    meta_file = pred_file.parent / "native-score" / "source_meta.json"
    assert meta_file.is_file()
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    assert meta["expected_count"] == 1 and meta["question_ids"] == ["q1"]
    assert len(meta["predictions_sha256"]) == 64

    # Subsequent calls preserve strict no-clobber behavior on an existing native-score directory
    r2 = invoke()
    assert r2["status"] == "failed" and score_calls == 1


def test_video_smolora_passes_domain_ins_type_per_eval_cell(repo_root: Path) -> None:
    node = video_node_template(Path("/tmp/mcit-smolora-vid"))
    cmds = build_cl_vista_plan(
        repo_root / "configs", node, "videollava", "smolora", "full", "r1",
        task=2, gpu_count=4, judge_directory="/tmp/judge",
    )
    gens = [c for c in cmds if c.kind == "generate"]
    assert len(gens) == 2
    ins_by_domain = {
        c.metadata["eval_domain"]: json.loads(c.argv[c.argv.index("--method-options") + 1])["ins_type"]
        for c in gens
    }
    assert ins_by_domain == {"counting": 0, "space": 1}


def test_videollava_router_forwards_custom_max_new_tokens(monkeypatch) -> None:
    from mcitlib.backbones.video import general_routed

    captured = {}

    def fake_router(model, video_processor, tokenizer, video, question, *, device="cuda:0", max_new_tokens=16):
        captured.update(video=video, question=question, device=device, max_new_tokens=max_new_tokens)
        return "F"

    monkeypatch.setattr(general_routed, "videollava_router_output", fake_router)
    assert _infer_router_one("videollava", "m", {"video": "vp"}, "tok", "v.mp4", "q", 32) == "F"
    assert captured == {"video": "v.mp4", "question": "q", "device": "cuda:0", "max_new_tokens": 32}

    args = SimpleNamespace(backbone="videollava", log_every=10, max_new_tokens=64, router_max_new_tokens=0)
    with pytest.raises(ValueError, match="must be >= 1"):
        generate_routed(args)


def test_internvl_retention_shares_chained_runner_step_ids(tmp_path: Path) -> None:
    project = tmp_path / "project"
    root = project / "ckpts/run1/sefe/mllm_dcl"
    job = project / "logs/run1/jobs/sefe/mllm_dcl"
    job.mkdir(parents=True)
    models = root / "MCITlib/MLLM-DCL/InternVL/RegLoRA"
    commands = []
    for task in range(1, 6):
        adapter = models / f"Task{task}_internvl_lora"
        merged = Path(str(adapter) + "_merged")
        base = models / f"Task{task - 1}_internvl_lora_merged" if task > 1 else project / "base"
        commands.append(Command(["deepspeed", "mcitlib.backbones.llava.train_entry", "--base", str(base)],
                                kind="train", task_id=task))
        commands.append(Command(["python", "mcitlib/methods/_sefe/merge.py", "--model-path", str(adapter),
                                 "--model-base", str(base), "--save-model-path", str(merged)],
                                kind="extra", task_id=task))
        commands.append(Command(["python", "-m", "mcitlib.backbones.llava.eval_runners.entry",
                                 "--model-path", str(merged)], kind="eval", task_id=task))
    manager = FreshMergedRetention(commands, project=project, ckpt_root=root, job_dir=job, benchmark="mllm_dcl")
    assert manager.plan["ids"] == plan_step_ids(commands)
    assert manager.plan["ids"][1] != _step_identity(commands[1])  # chained ID differs from unchained ID


def test_cl_vista_legacy_resume_migrates_verified_and_refuses_mismatched(tmp_path: Path) -> None:
    runtime = tmp_path / "rt"
    out0 = runtime / "out0.jsonl"
    out0.parent.mkdir(parents=True)
    out0.write_text('{"id": 1}\n', encoding="utf-8")
    commands = [
        Command(["python", "-c", "print(0)", "--predictions", str(out0)], cwd=str(runtime), kind="generate", task_id=1),
        Command(["python", "-c", "print(1)"], cwd=str(runtime), kind="train", task_id=2),
    ]
    legacy_dir = runtime / "logs/runner/cli-videollava-lora_ft-train-r1"
    new_dir = runtime / "logs/runner/cli-cl_vista-full-videollava-lora_ft-train-r1"
    results_dir = runtime / "results/full/videollava/lora_ft/r1"

    # Case 1: Pre-existing native-score with no legacy markers fails fast before touching outputs
    (results_dir / "t1/native-score").mkdir(parents=True)
    with pytest.raises(ValueError, match="Existing CL-VISTA score artifacts"):
        _prepare_cl_vista_resume(commands, new_dir, legacy_dir, results_dir, runtime, resume=True, run_id="r1")

    # Case 2: Verifiable legacy marker migrates cleanly into chained step ID + plan.json
    legacy_id0 = _step_identity(commands[0])
    legacy_steps = legacy_dir / ".mcitlib/steps"
    legacy_steps.mkdir(parents=True)
    (legacy_steps / f"{legacy_id0}-old.json").write_text(
        json.dumps({"id": legacy_id0, "index": 0, "status": "completed", "command": commands[0].as_dict()}),
        encoding="utf-8",
    )
    _prepare_cl_vista_resume(commands, new_dir, legacy_dir, results_dir, runtime, resume=True, run_id="r1")
    chained = plan_step_ids(commands)
    assert (new_dir / ".mcitlib/plan.json").is_file()
    assert json.loads((new_dir / ".mcitlib/plan.json").read_text())["step_ids"] == chained
    migrated_marker = new_dir / ".mcitlib/steps" / f"{chained[0]}-migrated.json"
    assert migrated_marker.is_file()
    assert json.loads(migrated_marker.read_text())["migrated_from_legacy_id"] == legacy_id0

    # Case 3: Mismatched legacy markers refuse in-place resume
    bad_new = runtime / "logs/runner/cli-cl_vista-sample-videollava-lora_ft-train-r1"
    other_cmds = [Command(["python", "-c", "print('different')"], cwd=str(runtime), kind="train", task_id=1)]
    with pytest.raises(ValueError, match="do not match the current plan"):
        _prepare_cl_vista_resume(other_cmds, bad_new, legacy_dir, results_dir, runtime, resume=True, run_id="r1")


def test_math_doctor_validates_local_llm_endpoint_and_key(repo_root: Path, tmp_path: Path, monkeypatch) -> None:
    from mcitlib.doctor import FAIL, OK, run_doctor

    paths_yaml = tmp_path / "paths.yaml"
    paths_yaml.write_text(
        f"model_root: {tmp_path}/m\ndata_root: {tmp_path}/d\nckpt_root: {tmp_path}/c\n"
        f"results_root: {tmp_path}/r\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setenv("LOCAL_LLM", "Qwen2.5-72B-Instruct")

    # LOCAL_LLM alone without OPENAI_API_BASE or sk- key must FAIL
    rep_missing = run_doctor("lora_ft", "mllm_acl", paths_yaml, repo_root, skip_gpu=True, skip_entrypoints=True)
    judges = [c for c in rep_missing.checks if c.name.startswith("Math judge")]
    assert judges and judges[0].status == FAIL and "OPENAI_API_BASE" in judges[0].detail

    # LOCAL_LLM + OPENAI_API_BASE without sk- key must still FAIL
    monkeypatch.setenv("OPENAI_API_BASE", "http://127.0.0.1:8000/v1")
    rep_nokey = run_doctor("lora_ft", "mllm_acl", paths_yaml, repo_root, skip_gpu=True, skip_entrypoints=True)
    judges = [c for c in rep_nokey.checks if c.name.startswith("Math judge")]
    assert judges and judges[0].status == FAIL and "OPENAI_API_KEY" in judges[0].detail

    # LOCAL_LLM + OPENAI_API_BASE + sk- key reports OK
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-dummy")
    rep_ok = run_doctor("lora_ft", "mllm_acl", paths_yaml, repo_root, skip_gpu=True, skip_entrypoints=True)
    judges = [c for c in rep_ok.checks if c.name.startswith("Math judge")]
    assert judges and judges[0].status == OK


def test_mrlora_eval_caption_skips_spice() -> None:
    from mcitlib.methods._mrlora.eval_runners import eval_caption as mrlora_cap

    src = inspect.getsource(mrlora_cap.eval_single)
    assert "_evaluate_caption_metrics" in src
    assert "COCOEvalCap(" not in src


def test_general_vqa_and_mmbench_balanced_chunking_handles_small_and_empty_inputs() -> None:
    pytest.importorskip("torch")
    from mcitlib.backbones.llava.eval_runners import general_model_vqa, general_model_vqa_mmbench
    from mcitlib.backbones.llava.eval_runners.coin import (
        model_ai2d,
        model_fin,
        model_others,
        model_pvqa,
        model_sat,
        model_science_qa,
    )
    from mcitlib.methods._mrlora.eval_runners import general_routed, model_dcl_router, model_ucit_router

    for mod in (
        general_model_vqa,
        general_model_vqa_mmbench,
        model_others,
        model_science_qa,
        model_ai2d,
        model_pvqa,
        model_fin,
        model_sat,
        model_ucit_router,
        model_dcl_router,
        general_routed,
    ):
        assert [len(mod.get_chunk(list(range(9)), 4, i)) for i in range(4)] == [3, 2, 2, 2]
        assert mod.get_chunk(list(range(9)), 4, 3) == [7, 8]
        assert [len(mod.get_chunk(list(range(5)), 4, i)) for i in range(4)] == [2, 1, 1, 1]
        assert mod.get_chunk(list(range(5)), 4, 3) == [4]
        assert [len(mod.get_chunk([0, 1], 4, i)) for i in range(4)] == [1, 1, 0, 0]
        assert [len(mod.get_chunk([], 4, i)) for i in range(4)] == [0, 0, 0, 0]


def test_gitattributes_pins_reference_evidence_lf(repo_root: Path) -> None:
    attrs = (repo_root / ".gitattributes").read_text(encoding="utf-8")
    assert "preparations/other_backbones/reference_evidence/** text eol=lf" in attrs
