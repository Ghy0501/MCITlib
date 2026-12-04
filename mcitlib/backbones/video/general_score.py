# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Unified deterministic MCQA and mixed (MC + OE judge) scoring for general video benchmarks."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def extract_choice_letter(pred: str, options: list[str] | None = None) -> str | None:
    """Extract option letter (A-E) from model output, falling back to option text match."""
    if not pred:
        return None
    raw = str(pred).strip()
    valid = {chr(ord("A") + i) for i in range(len(options))} if options else set("ABCDE")

    # 1. Explicit leading / formatted letter, e.g. "(B)", "B.", "B:", "Answer: C"
    for pattern in (
        r"^\s*\(?([A-Ea-e])\)?(?:\s|[).,;:!?]|$)",
        r"(?:answer|option|choice)\s*(?:is|:)?\s*\(?([A-Ea-e])\)?(?:\b|[).,:;!?]|$)",
        r"\b([A-Ea-e])\s*\)",
    ):
        match = re.search(pattern, raw, re.I)
        if match:
            letter = match.group(1).upper()
            if letter in valid:
                return letter

    # 2. Fallback to exact/substring option text match
    if options:
        norm_pred = _norm(raw)
        for idx, opt in enumerate(options):
            letter = chr(ord("A") + idx)
            if _norm(opt) == norm_pred:
                return letter
        for idx, opt in enumerate(options):
            letter = chr(ord("A") + idx)
            norm_opt = _norm(opt)
            if norm_opt and norm_opt in norm_pred:
                return letter
    return None


def _read_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[str(row["question_id"])] = row
    return rows


def _gt_letter(q_row: dict[str, Any], a_row: dict[str, Any]) -> str:
    if a_row.get("answer_letter"):
        return str(a_row["answer_letter"]).strip().upper()
    options = a_row.get("options") or q_row.get("options") or []
    letter = extract_choice_letter(str(a_row["answer"]), options)
    if letter is None:
        raise ValueError(f"Cannot resolve ground-truth choice letter for {q_row['question_id']}: {a_row['answer']!r}")
    return letter


def score_mcqa_rows(
    questions: list[dict[str, Any]],
    answers_by_id: dict[str, dict[str, Any]],
    preds_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    total = correct = unparsed = missing = 0
    subtask_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for q in questions:
        qid = str(q["question_id"])
        a = answers_by_id[qid]
        subtask = str(q.get("subtask") or a.get("subtask") or "default")
        gt = _gt_letter(q, a)
        options = a.get("options") or q.get("options") or []
        pred_row = preds_by_id.get(qid)
        total += 1
        subtask_counts[subtask][1] += 1
        if pred_row is None:
            missing += 1
            continue
        chosen = extract_choice_letter(str(pred_row.get("pred", "")), options)
        if chosen is None:
            unparsed += 1
        elif chosen == gt:
            correct += 1
            subtask_counts[subtask][0] += 1

    per_subtask = {
        k: {"correct": v[0], "samples": v[1], "accuracy": (100.0 * v[0] / v[1]) if v[1] else 0.0}
        for k, v in sorted(subtask_counts.items())
    }
    return {
        "eval_type": "mcqa",
        "samples": total,
        "correct": correct,
        "unparsed": unparsed,
        "missing": missing,
        "accuracy": (100.0 * correct / total) if total else 0.0,
        "per_subtask": per_subtask,
    }


def score_mcqa(questions_path: Path, answers_path: Path, predictions_path: Path, output_path: Path) -> dict[str, Any]:
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    answers = {str(r["question_id"]): r for r in json.loads(answers_path.read_text(encoding="utf-8"))}
    preds = _read_jsonl(predictions_path)
    result = score_mcqa_rows(questions, answers, preds)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def _read_judge_results(result_txt: Path) -> tuple[float, int] | None:
    if not result_txt.is_file():
        return None
    text = result_txt.read_text(encoding="utf-8")
    acc_match = re.search(r"Normalized Average Score \(0-100\):\s*([0-9.]+)", text)
    cnt_match = re.search(r"Number of samples:\s*(\d+)", text)
    if acc_match and cnt_match:
        return float(acc_match.group(1)), int(cnt_match.group(1))
    return None


def score_mixed(
    questions_path: Path,
    answers_path: Path,
    predictions_path: Path,
    output_path: Path,
    *,
    judge_directory: Path | None = None,
    skip_oe_judge: bool = False,
) -> dict[str, Any]:
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    answers = {str(r["question_id"]): r for r in json.loads(answers_path.read_text(encoding="utf-8"))}
    preds = _read_jsonl(predictions_path)

    mc_questions = [q for q in questions if q.get("eval_type", "mcqa") == "mcqa"]
    oe_questions = [q for q in questions if q.get("eval_type") == "open_ended"]

    mc_res = score_mcqa_rows(mc_questions, answers, preds)
    oe_pred_path = predictions_path.parent / "oe" / "predictions.jsonl"
    if oe_questions:
        oe_pred_path.parent.mkdir(parents=True, exist_ok=True)
        with oe_pred_path.open("w", encoding="utf-8") as handle:
            for q in oe_questions:
                qid = str(q["question_id"])
                if qid in preds:
                    handle.write(json.dumps(preds[qid], ensure_ascii=False) + "\n")

    oe_score_txt = oe_pred_path.parent / "native-score" / "results.txt"
    if oe_questions and not skip_oe_judge and judge_directory is not None and not oe_score_txt.is_file():
        score_client = Path(__file__).resolve().with_name("score_client.py")
        subprocess.run([sys.executable, str(score_client), str(judge_directory), str(oe_pred_path)], check=True)

    oe_parsed = _read_judge_results(oe_score_txt)
    if oe_parsed is not None:
        oe_acc, oe_count = oe_parsed
        total_n = mc_res["samples"] + oe_count
        overall_acc = (mc_res["correct"] * 100.0 + oe_acc * oe_count) / total_n if total_n else 0.0
        oe_section: dict[str, Any] = {"samples": oe_count, "accuracy": oe_acc, "pending": False, "predictions": str(oe_pred_path)}
    else:
        overall_acc = mc_res["accuracy"]
        oe_section = {"samples": len(oe_questions), "accuracy": None, "pending": bool(oe_questions), "predictions": str(oe_pred_path)}

    result = {
        "eval_type": "mixed",
        "samples": mc_res["samples"] + len(oe_questions),
        "mc": mc_res,
        "oe": oe_section,
        "overall_accuracy": overall_acc,
        "oe_pending": bool(oe_section["pending"]),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-type", required=True, choices=("mcqa", "mixed"))
    parser.add_argument("--questions", required=True, type=Path)
    parser.add_argument("--answers", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--judge-dir", type=Path)
    parser.add_argument("--skip-oe-judge", action="store_true")
    args = parser.parse_args(argv)

    if args.eval_type == "mcqa":
        result = score_mcqa(args.questions, args.answers, args.predictions, args.output)
    else:
        result = score_mixed(
            args.questions, args.answers, args.predictions, args.output,
            judge_directory=args.judge_dir, skip_oe_judge=args.skip_oe_judge,
        )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
