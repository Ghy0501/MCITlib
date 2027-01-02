# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""CPU fixtures for the four general-benchmark scoring protocols."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcitlib.eval.general import main, merge_jsonl, score_mmbench, score_mme, score_pope, score_seed


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_pope_categories_and_binary_metrics(tmp_path: Path) -> None:
    questions = [
        {"question_id": 1, "category": "random"}, {"question_id": 2, "category": "random"},
        {"question_id": 3, "category": "random"}, {"question_id": 4, "category": "random"},
    ]
    answers = [{"question_id": i, "text": text} for i, text in enumerate(("Yes", "No.", "No", "Yes"), 1)]
    labels = [{"label": value} for value in ("yes", "yes", "no", "no")]
    write_jsonl(tmp_path / "questions.jsonl", questions)
    write_jsonl(tmp_path / "answers.jsonl", answers)
    annotations = tmp_path / "annotations"
    write_jsonl(annotations / "coco_pope_random.json", labels)
    result = score_pope(tmp_path / "questions.jsonl", tmp_path / "answers.jsonl", annotations)["categories"]["random"]
    assert result["accuracy"] == 50
    assert result["tp"] == 1 and result["tn"] == 1
    assert result["f1"] == pytest.approx(0.5)


def test_mme_accuracy_plus_and_group_totals(tmp_path: Path) -> None:
    questions = []
    answers = []
    for image in ("img1", "img2"):
        for number in (1, 2):
            qid = f"existence/{image}.jpg/{number}"
            questions.append({"question_id": qid, "text": "Question?", "label": "yes"})
            answers.append({"question_id": qid, "text": "no" if qid == "existence/img2.jpg/2" else "yes"})
    write_jsonl(tmp_path / "questions.jsonl", questions)
    write_jsonl(tmp_path / "answers.jsonl", answers)
    result = score_mme(tmp_path / "questions.jsonl", tmp_path / "answers.jsonl", tmp_path)
    assert result["tasks"]["existence"] == 125
    assert result["perception"] == 125
    assert result["cognition"] == 0
    assert not result["complete"]


def test_mme_same_image_id_distinguishes_two_questions_by_prompt(tmp_path: Path) -> None:
    questions = [
        {"question_id": "existence/img.jpg", "text": "Is there a cat?", "label": "yes"},
        {"question_id": "existence/img.jpg", "text": "Is there a dog?", "label": "no"},
    ]
    # Deliberately reverse prediction order to prove matching uses (question_id, prompt)
    predictions = [
        {"question_id": "existence/img.jpg", "prompt": "Is there a dog?", "text": "no"},
        {"question_id": "existence/img.jpg", "prompt": "Is there a cat?", "text": "yes"},
    ]
    write_jsonl(tmp_path / "questions.jsonl", questions)
    write_jsonl(tmp_path / "predictions.jsonl", predictions)
    result = score_mme(tmp_path / "questions.jsonl", tmp_path / "predictions.jsonl", tmp_path)
    assert result["tasks"]["existence"] == pytest.approx(200.0)
    assert result["perception"] == pytest.approx(200.0)


def test_mme_fallback_does_not_steal_prompted_prediction_from_second_question(tmp_path: Path) -> None:
    questions = [
        {"question_id": "existence/img.jpg", "text": "Is there a cat?", "label": "yes"},
        {"question_id": "existence/img.jpg", "text": "Is there a dog?", "label": "no"},
    ]
    write_jsonl(tmp_path / "questions.jsonl", questions)
    write_jsonl(
        tmp_path / "pred_no.jsonl",
        [{"question_id": "existence/img.jpg", "prompt": "Is there a dog?", "text": "no"}],
    )
    res_no = score_mme(tmp_path / "questions.jsonl", tmp_path / "pred_no.jsonl", tmp_path)
    assert res_no["tasks"]["existence"] == pytest.approx(50.0)

    write_jsonl(
        tmp_path / "pred_yes.jsonl",
        [{"question_id": "existence/img.jpg", "prompt": "Is there a dog?", "text": "yes"}],
    )
    res_yes = score_mme(tmp_path / "questions.jsonl", tmp_path / "pred_yes.jsonl", tmp_path)
    assert res_yes["tasks"]["existence"] == pytest.approx(0.0)


def test_mmbench_offline_extraction_and_merge(tmp_path: Path) -> None:
    annotations = tmp_path / "mmbench.tsv"
    annotations.write_text("index\tanswer\tA\tB\tquestion\n1\tA\tcat\tdog\tq1\n2\tB\tcat\tdog\tq2\n", encoding="utf-8")
    write_jsonl(tmp_path / "a.jsonl", [{"question_id": 1, "text": "A. cat"}])
    write_jsonl(tmp_path / "b.jsonl", [{"question_id": 2, "text": "unknown"}])
    merged = tmp_path / "merged.jsonl"
    assert merge_jsonl([tmp_path / "a.jsonl", tmp_path / "b.jsonl"], merged) == 2
    result = score_mmbench(annotations, merged)
    assert result["accuracy"] == 50
    assert result["unparsed"] == 1
    output = tmp_path / "score.json"
    main(["score", "--benchmark", "mmbench", "--annotation-file", str(annotations),
          "--result-file", str(merged), "--output", str(output)])
    assert json.loads(output.read_text())["accuracy"] == 50


@pytest.mark.parametrize(("texts", "correct", "unparsed"), [
    (("C", "B", "A"), 1, 0),
    (("C", "Answer is dog", "dog"), 1, 0),
    (("C", "C", "A"), 0, 0),
    (("C", "unknown", "A"), 0, 1),
])
def test_mmbench_circular_scoring_is_order_independent(tmp_path: Path, texts, correct, unparsed) -> None:
    annotations = tmp_path / "mmbench.tsv"
    annotations.write_text("index\tanswer\tA\tB\tC\n1\tC\tcat\tbird\tdog\n", encoding="utf-8")
    predictions = tmp_path / "answers.jsonl"
    rounds = [
        {"question_id": 1, "round_id": 0, "text": texts[0],
         "options": ["cat", "bird", "dog"], "option_char": ["A", "B", "C"]},
        {"question_id": 1, "round_id": 1, "text": texts[1],
         "options": ["bird", "dog", "cat"], "option_char": ["B", "C", "A"]},
        {"question_id": 1, "round_id": 2, "text": texts[2],
         "options": ["dog", "cat", "bird"], "option_char": ["C", "A", "B"]},
    ]
    for rows in (rounds, rounds[::-1]):
        write_jsonl(predictions, rows)
        result = score_mmbench(annotations, predictions)
        assert result["samples"] == 1
        assert result["accuracy"] == 100 * correct
        assert result["unparsed"] == unparsed


def test_mmbench_round_zero_and_incomplete_rotation(tmp_path: Path) -> None:
    annotations = tmp_path / "mmbench.tsv"
    annotations.write_text("index\tanswer\tA\tB\n1\tB\tcat\tdog\n", encoding="utf-8")
    predictions = tmp_path / "answers.jsonl"
    write_jsonl(predictions, [{"question_id": 1, "round_id": 0, "text": "B",
                               "options": ["cat", "dog"], "option_char": ["A", "B"]}])
    assert score_mmbench(annotations, predictions)["correct"] == 1
    write_jsonl(predictions, [{"question_id": 1, "round_id": 1, "text": "A",
                               "options": ["dog", "cat"], "option_char": ["B", "A"]}])
    result = score_mmbench(annotations, predictions)
    assert result["missing"] == 1
    assert result["correct"] == 0


def test_mmbench_does_not_treat_leading_article_a_as_option_a(tmp_path: Path) -> None:
    annotations = tmp_path / "mmbench_article.tsv"
    annotations.write_text("index\tanswer\tA\tB\n1\tB\tA dog\tA cat\n", encoding="utf-8")
    write_jsonl(tmp_path / "pred_cat.jsonl", [{"question_id": 1, "text": "A cat"}])
    assert score_mmbench(annotations, tmp_path / "pred_cat.jsonl")["accuracy"] == pytest.approx(100.0)
    write_jsonl(tmp_path / "pred_dog.jsonl", [{"question_id": 1, "text": "A dog"}])
    assert score_mmbench(annotations, tmp_path / "pred_dog.jsonl")["accuracy"] == pytest.approx(0.0)
    write_jsonl(tmp_path / "pred_letter.jsonl", [{"question_id": 1, "text": "B"}])
    assert score_mmbench(annotations, tmp_path / "pred_letter.jsonl")["accuracy"] == pytest.approx(100.0)


def test_seed_all_image_video_and_question_type_accuracy(tmp_path: Path) -> None:
    annotations = {
        "question_type": {"scene": 1},
        "questions": [
            {"question_id": 1, "question_type_id": 1, "data_type": "image", "answer": "A"},
            {"question_id": 2, "question_type_id": 1, "data_type": "image", "answer": "B"},
            {"question_id": 3, "question_type_id": 1, "data_type": "video", "answer": "A"},
        ],
    }
    (tmp_path / "seed.json").write_text(json.dumps(annotations), encoding="utf-8")
    write_jsonl(tmp_path / "answers.jsonl", [
        {"question_id": 1, "text": "A"}, {"question_id": 2, "text": "A"}, {"question_id": 3, "text": "A"},
    ])
    result = score_seed(tmp_path / "seed.json", tmp_path / "answers.jsonl")
    assert result["all"] == pytest.approx(200 / 3)
    assert result["img"] == 50
    assert result["vid"] == 100
    assert result["question_types"]["scene"] == pytest.approx(200 / 3)
