# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""CPU regression for the CoIN SAT scorer."""

import json
import subprocess
import sys


def test_count_matches_whole_numbers_in_natural_language(tmp_path):
    cases = [
        ("Count", "2", "12", 0),
        ("Count", "2", "I see 21 chairs.", 0),
        ("Count", "2", "2.5", 0),
        ("Count", "2", "There are 2 chairs.", 1),
        ("Count", "2", "2.", 1),
        ("Relation", "left", "On the left.", 1),
    ]
    annotations = tmp_path / "sat.json"
    predictions = tmp_path / "predictions.jsonl"
    annotations.write_text(json.dumps([
        {"question_id": i, "image": "unused.png", "type": "2D", "task": task, "answer": answer}
        for i, (task, answer, _, _) in enumerate(cases)
    ]), encoding="utf-8")
    predictions.write_text("".join(
        json.dumps({"question_id": i, "prompt": "Question", "text": text}) + "\n"
        for i, (_, _, text, _) in enumerate(cases)
    ), encoding="utf-8")

    subprocess.run([
        sys.executable, "-m", "mcitlib.backbones.llava.eval_runners.coin.eval_sat",
        "--annotation-file", str(annotations), "--result-file", str(predictions),
        "--output-dir", str(tmp_path),
    ], check=True)

    rows = (tmp_path / "Result.json").read_text(encoding="utf-8").splitlines()
    assert [json.loads(row)["score"] for row in rows] == [score for *_, score in cases]
    summary = (tmp_path / "Result.text").read_text(encoding="utf-8").splitlines()
    assert "Accuracy: 50.00%" in summary
    assert "Count Accuracy: 40.00%" in summary
