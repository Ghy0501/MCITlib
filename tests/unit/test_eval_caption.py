# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Unit tests for COCO caption annotation loading without category_id."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.conftest import require_module

require_module("pycocotools.coco")


def _write_caption_pair(tmp_path: Path, *, include_categories: bool) -> tuple[Path, Path]:
    dataset = {
        "info": {},
        "licenses": [],
        "images": [{"id": 1, "file_name": "img1.jpg"}],
        "annotations": [{"id": 1, "image_id": 1, "caption": "a white cat on a sofa"}],
    }
    if include_categories:
        dataset["categories"] = [{"id": 1, "name": "captioning"}]
    anno_path = tmp_path / "val_coco.json"
    anno_path.write_text(json.dumps(dataset), encoding="utf-8")

    pred_path = tmp_path / "pred_coco.json"
    pred_path.write_text(json.dumps([{"image_id": 1, "caption": "a cat on a couch"}]), encoding="utf-8")
    return anno_path, pred_path


@pytest.mark.parametrize("include_categories", [True, False], ids=["with_categories_no_cat_id", "standard_caption"])
@pytest.mark.parametrize("module_name", [
    "mcitlib.backbones.llava.eval_runners.coin.eval_caption",
    "mcitlib.methods._mrlora.eval_runners.eval_caption",
])
def test_load_caption_coco_handles_missing_category_id(tmp_path: Path, module_name: str, include_categories: bool) -> None:
    if "_mrlora" in module_name:
        pytest.importorskip("openai")
    import importlib

    mod = importlib.import_module(module_name)
    anno_path, pred_path = _write_caption_pair(tmp_path, include_categories=include_categories)
    coco = mod._load_caption_coco(str(anno_path))
    assert "categories" not in coco.dataset
    assert 1 in coco.imgs and 1 in coco.imgToAnns
    coco_res = coco.loadRes(str(pred_path))
    assert len(coco_res.dataset["annotations"]) == 1
