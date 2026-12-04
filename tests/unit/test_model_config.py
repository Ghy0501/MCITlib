# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""NB-6 reference config injection and adapter forwarding."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import transformers

from mcitlib.backbones.llava.adapter import LlavaAdapter
from mcitlib.backbones.llava.model_config import (
    inject_text_tower_config,
    inject_vision_tower_config,
    normalize_generation_config,
    resolve_local_vision_tower,
)


def test_text_tower_injection_matches_reference(repo_root: Path) -> None:
    reference = json.loads((repo_root / "examples/llava-v1.5-7b/config.json").read_text())
    config = SimpleNamespace(mm_vision_tower="/models/clip")
    result = inject_text_tower_config(config, None)
    assert result.mm_text_tower == "/models/clip"
    assert result.mm_text_select_layer == reference["mm_text_select_layer"] == -1
    assert vars(result)["mm_vision_tower"] == "/models/clip"


def test_generation_config_matches_reference_without_sampling_defaults(repo_root: Path) -> None:
    reference = json.loads((repo_root / "examples/llava-v1.5-7b/generation_config.json").read_text())
    model = SimpleNamespace(generation_config=transformers.GenerationConfig(
        bos_token_id=1, eos_token_id=2, pad_token_id=0, max_length=4096,
        temperature=0.7, top_p=0.9,
    ))
    values = normalize_generation_config(model).generation_config.to_dict()
    assert "temperature" not in values and "top_p" not in values
    for key, expected in reference.items():
        if key != "transformers_version":
            assert values[key] == expected


def test_adapter_forwards_resolved_text_tower_to_private_builder(monkeypatch) -> None:
    from mcitlib.backbones.llava.overrides import import_llava

    import_llava()
    import llava
    import llava.model
    import llava.model.builder as builder_module
    import llava.model.language_model.llava_llama as llama_module

    monkeypatch.setattr(llava, "LlavaLlamaForCausalLM", llava.LlavaLlamaForCausalLM)
    monkeypatch.setattr(llava.model, "LlavaLlamaForCausalLM", llava.model.LlavaLlamaForCausalLM)
    monkeypatch.setattr(llama_module, "LlavaLlamaForCausalLM", llama_module.LlavaLlamaForCausalLM)
    monkeypatch.setattr(builder_module, "load_pretrained_model", builder_module.load_pretrained_model)
    expected = (Mock(), Mock(), Mock(), 2048)
    with patch("mcitlib.methods._hide.llava_overrides.builder.load_pretrained_model", return_value=expected) as load:
        result = LlavaAdapter().load_base({
            "model_name": "llava", "vision_tower": "/models/clip", "device": "cpu",
        }, "hide")
    assert result == expected
    assert load.call_args.kwargs["text_tower"] == "/models/clip"


def test_resolve_local_vision_tower_and_inject_vision_tower_config(tmp_path: Path, monkeypatch) -> None:
    model_root = tmp_path / "models"
    clip_dir = model_root / "clip-vit-large-patch14-336"
    clip_dir.mkdir(parents=True)
    (clip_dir / "config.json").write_text("{}", encoding="utf-8")
    intern_dir = model_root / "InternViT-6B-224px"
    intern_dir.mkdir(parents=True)
    (intern_dir / "config.json").write_text("{}", encoding="utf-8")

    monkeypatch.delenv("MCITLIB_MODEL_ROOT", raising=False)
    assert resolve_local_vision_tower("openai/clip-vit-large-patch14-336") == "openai/clip-vit-large-patch14-336"

    monkeypatch.setenv("MCITLIB_MODEL_ROOT", str(model_root))
    assert resolve_local_vision_tower("openai/clip-vit-large-patch14-336") == str(clip_dir)
    assert resolve_local_vision_tower("OpenGVLab/InternViT-6B-224px") == str(intern_dir)
    assert resolve_local_vision_tower("openai/unlisted-tower") == "openai/unlisted-tower"

    cfg = SimpleNamespace(mm_vision_tower="openai/clip-vit-large-patch14-336")
    assert inject_vision_tower_config(cfg).mm_vision_tower == str(clip_dir)
    explicit = tmp_path / "explicit-clip"
    explicit.mkdir()
    assert inject_vision_tower_config(cfg, str(explicit)).mm_vision_tower == str(explicit)


def test_install_vision_tower_resolver_and_internvl_factory_coexist(tmp_path: Path, monkeypatch) -> None:
    from mcitlib.backbones.internvl.overrides import install_vision_factory
    from mcitlib.backbones.llava.overrides import import_llava, install_vision_tower_resolver

    import_llava()
    import llava.model.llava_arch as architecture
    import llava.model.multimodal_encoder.builder as builder

    model_root = tmp_path / "models"
    clip_dir = model_root / "clip-vit-large-patch14-336"
    clip_dir.mkdir(parents=True)
    (clip_dir / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("MCITLIB_MODEL_ROOT", str(model_root))

    captured = []
    monkeypatch.setattr(
        builder,
        "build_vision_tower",
        lambda cfg, **kw: captured.append((cfg.mm_vision_tower, kw)) or "clip-tower",
    )
    monkeypatch.setattr(architecture, "build_vision_tower", builder.build_vision_tower)
    install_vision_tower_resolver()
    install_vision_factory()
    install_vision_tower_resolver()

    cfg = SimpleNamespace(mm_vision_tower="openai/clip-vit-large-patch14-336")
    assert builder.build_vision_tower(cfg, delay_load=True) == "clip-tower"
    assert cfg.mm_vision_tower == str(clip_dir)
    assert captured == [(str(clip_dir), {"delay_load": True})]


def test_execute_commands_propagates_model_root_without_mutating_command(tmp_path: Path) -> None:
    import sys

    from mcitlib.config.schema import Command
    from mcitlib.runner import execute_commands

    out = tmp_path / "env.txt"
    cmd = Command(
        argv=[sys.executable, "-c", f"import os, pathlib; pathlib.Path({str(out)!r}).write_text(os.environ['MCITLIB_MODEL_ROOT'])"],
        task_id=1,
    )
    model_root = tmp_path / "models"
    model_root.mkdir()
    results = execute_commands([cmd], tmp_path / "logs/run", repo_root=tmp_path, model_root=model_root)
    assert results[0]["status"] == "completed"
    assert out.read_text(encoding="utf-8") == str(model_root.resolve())
    assert "MCITLIB_MODEL_ROOT" not in cmd.env
