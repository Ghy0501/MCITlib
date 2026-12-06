# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Verify consolidated CoIN eval runner delegates preserve CLI flags and hooks."""
from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from mcitlib.backbones.llava.eval_runners.coin import _hooks


def test_hooks_presets_and_helpers() -> None:
    assert _hooks.resolve_model_name(
        "/tmp/x", hooks=None, default_use_coin=True,
        coin_fn=lambda p: "coin:" + p, mm_fn=lambda p: "mm:" + p,
    ) == "coin:/tmp/x"
    assert _hooks.resolve_model_name(
        "/tmp/x", hooks=None, default_use_coin=False,
        coin_fn=lambda p: "coin:" + p, mm_fn=lambda p: "mm:" + p,
    ) == "mm:/tmp/x"
    assert _hooks.resolve_model_name(
        "/tmp/x", hooks=_hooks.COIN_OCR_HOOKS, default_use_coin=False,
        coin_fn=lambda p: "coin:" + p, mm_fn=lambda p: "mm:" + p,
    ) == "coin:/tmp/x"
    mp = _hooks.modalprompt_hooks(text_tower_default="CLIP", others=True)
    assert mp.use_coin_model_name is False
    assert mp.default_temperature == 0


@pytest.mark.parametrize(
    "hooks",
    [None, _hooks.T437_OTHERS_HOOKS, _hooks.modalprompt_hooks(others=True), _hooks.DISCO_HIDE_HOOKS, _hooks.PCLR_HOOKS],
)
def test_ucit_answer_generation_has_one_limit_across_method_hooks(hooks, tmp_path, monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from PIL import Image

    from mcitlib.backbones.llava.overrides import import_llava
    import_llava()
    from mcitlib.backbones.llava.eval_runners.coin import model_others

    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps([{"question_id": 1, "image": "a.png", "text": "What is shown?"}]))
    # Use a non-square grayscale image to verify RGB conversion and unified process_images() padding.
    Image.new("L", (6, 2)).save(tmp_path / "a.png")
    args = model_others.build_parser(hooks).parse_args([
        "--question-file", str(questions), "--image-folder", str(tmp_path),
        "--answers-file", str(tmp_path / "answers.jsonl"),
    ])
    tokenizer, model, processor = Mock(), Mock(), Mock()
    model.config.mm_use_im_start_end = False
    model.config.image_aspect_ratio = "pad"
    ids = torch.tensor([1, 2])
    pixels = torch.zeros(1, 3, 2, 2)
    observed_images = []

    def fake_process_images(images, image_processor, model_cfg):
        observed_images.extend(images)
        assert image_processor is processor
        assert model_cfg is model.config
        return pixels

    processor.preprocess.side_effect = AssertionError("UCIT evaluation must use process_images(), not raw preprocess()")
    model.generate.return_value = torch.tensor([[1, 2, 3]])
    tokenizer.batch_decode.return_value = ["a cat"]
    monkeypatch.setattr(model_others, "disable_torch_init", lambda: None)
    monkeypatch.setattr(model_others, "tokenizer_image_token", lambda *a, **kw: ids)
    monkeypatch.setattr(model_others, "KeywordsStoppingCriteria", Mock())
    monkeypatch.setattr(model_others, "process_images", fake_process_images)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    model_others.eval_model(args, hooks, loader=lambda *a, **kw: (tokenizer, model, processor, 2048))
    assert model.generate.call_args.kwargs["max_new_tokens"] == 128
    assert len(observed_images) == 1 and observed_images[0].mode == "RGB"
    if hooks is _hooks.T437_OTHERS_HOOKS:
        assert model.generate.call_args.kwargs["image_sizes"] == [(6, 2)]
    else:
        assert "image_sizes" not in model.generate.call_args.kwargs


def test_every_eval_runner_delegate_imports_cleanly(repo_root: Path) -> None:
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("llava") is None:
        pytest.skip("requires torch and llava runtime environment")
    for path in sorted((repo_root / "mcitlib/methods").glob("_*/eval_runners/*.py")):
        if path.name == "__init__.py":
            continue
        mod_name = ".".join(path.relative_to(repo_root).with_suffix("").parts)
        mod = importlib.import_module(mod_name)
        text = path.read_text()
        if "HOOKS =" in text:
            parser = mod.build_parser()
            assert hasattr(mod, "eval_model")
            args, unknown = parser.parse_known_args(["--model-path", "ckpt"])
            assert unknown == []
            assert args.model_path == "ckpt"
            if path.parent.parent.name == "_smolora":
                assert args.ins_type == 0
            elif path.parent.parent.name in {"_disco", "_hide"}:
                assert args.num_task == 0
            elif path.parent.parent.name == "_modalprompt":
                assert args.prefix_len == 10 and args.cur_task == 1 and args.num_tasks == 10
                if path.stem in {"model_ai2d", "model_fin", "model_pvqa", "model_others"}:
                    assert args.text_tower == "CLIP"
                else:
                    assert args.text_tower is None


def test_fin_question_prompt_matches_answer_type() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from mcitlib.backbones.llava.overrides import import_llava

    import_llava()
    from mcitlib.backbones.llava.eval_runners.coin import model_fin

    assert model_fin.format_fin_question("Q?", "Yes").endswith(" Only answer with yes or no directly.")
    assert model_fin.format_fin_question("Q?", "No").endswith(" Only answer with yes or no directly.")
    assert model_fin.format_fin_question("True or False: X", "True").endswith(" Only answer with True or False directly.")
    assert model_fin.format_fin_question("True or False: X", "False").endswith(" Only answer with True or False directly.")
    assert model_fin.format_fin_question("True or False: X", "", "true_false").endswith(" Only answer with True or False directly.")
    assert model_fin.format_fin_question("Pick one A. 1 B. 2", "A", "choice").endswith(
        " Answer with the given letter directly, e.g., A, B, C, D."
    )


def test_model_ocr_defaults_to_2048_and_t437_acl_delegates_direct_decode() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from mcitlib.backbones.llava.overrides import import_llava

    import_llava()
    from mcitlib.backbones.llava.eval_runners.coin import model_ocr
    from mcitlib.methods._keeplora.eval_runners import model_math as kl_math
    from mcitlib.methods._keeplora.eval_runners import model_ocr as kl_ocr
    from mcitlib.methods._keeplora.eval_runners import model_sat as kl_sat
    from mcitlib.methods._sefe.eval_runners import model_math as sefe_math
    from mcitlib.methods._sefe.eval_runners import model_ocr as sefe_ocr
    from mcitlib.methods._sefe.eval_runners import model_sat as sefe_sat

    assert model_ocr.build_parser().parse_args([]).max_new_tokens == 2048
    assert model_ocr.build_parser().parse_args(["--max_new_tokens", "256"]).max_new_tokens == 256
    for mod in (kl_ocr, kl_math, kl_sat, sefe_ocr, sefe_math, sefe_sat):
        assert mod.HOOKS.direct_decode is True
