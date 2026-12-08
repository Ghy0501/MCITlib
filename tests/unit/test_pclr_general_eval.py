# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Regression tests for PCLR checkpoint base-model resolution in general image evaluation."""
from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest


def test_general_vqa_resolve_model_base_preserves_pclr_checkpoint(
    repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_path = repo_root / "mcitlib/backbones/llava/eval_runners/general_model_vqa.py"
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(src_path))
    wanted = {"_uses_t437_direct_decode", "_resolve_model_base"}
    ns: dict[str, object] = {"os": os, "Path": Path}
    future_import = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            mod = ast.fix_missing_locations(ast.Module(body=[future_import, node], type_ignores=[]))
            exec(compile(mod, str(src_path), "exec"), ns)
    resolve_model_base = ns["_resolve_model_base"]
    assert callable(resolve_model_base)

    monkeypatch.delenv("MCITLIB_METHOD", raising=False)
    monkeypatch.delenv("MCITLIB_MODEL_OVERRIDE", raising=False)
    base_dir = tmp_path / "base_model"
    base_dir.mkdir()
    (base_dir / "config.json").write_text("{}", encoding="utf-8")

    pclr_dir = tmp_path / "pclr_ckpt"
    pclr_dir.mkdir()
    (pclr_dir / "config.json").write_text("{}", encoding="utf-8")
    (pclr_dir / "pclr.pt").write_bytes(b"pclr")

    merged_dir = tmp_path / "sefe_merged"
    merged_dir.mkdir()
    (merged_dir / "config.json").write_text("{}", encoding="utf-8")

    # PCLR checkpoint with pclr.pt + config.json must preserve --model-base even without env var
    assert resolve_model_base(str(pclr_dir), str(base_dir)) == str(base_dir)
    # Full merged checkpoint / base model directory must still drop --model-base
    assert resolve_model_base(str(merged_dir), str(base_dir)) is None
    assert resolve_model_base(str(base_dir), str(base_dir)) is None
    # Explicit MCITLIB_METHOD=pclr always preserves --model-base
    monkeypatch.setenv("MCITLIB_METHOD", "pclr")
    assert resolve_model_base(str(merged_dir), str(base_dir)) == str(base_dir)
