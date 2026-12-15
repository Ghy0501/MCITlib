# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Verify unified base_r=32 LoRA settings across all methods, benchmarks, and backbones."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcitlib.backbones.video.binding import template as video_node_template
from mcitlib.backbones.video.workflow import build_cl_vista_plan
from mcitlib.registry import BENCHMARKS, METHODS, VIDEO_BACKBONES, VIDEO_METHODS
from mcitlib.runner import build_sequence_commands

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"

EXPECTED_IMAGE_SPECS = {
    # Single LoRA / per-task independent LoRA -> r=32, alpha=64
    "lora_ft": {b: (32, 64, None) for b in ("ucit", "mllm_dcl", "mllm_acl")},
    "replay": {b: (32, 64, None) for b in ("ucit", "mllm_dcl", "mllm_acl")},
    "mrlora": {b: (32, 64, None) for b in ("ucit", "mllm_dcl", "mllm_acl")},
    "sefe": {b: (32, 64, None) for b in ("ucit", "mllm_dcl", "mllm_acl")},
    "keeplora": {"ucit": (32, 8, None), "mllm_dcl": (32, 64, None), "mllm_acl": (32, 64, None)},
    "dgg": {b: (32, 64, None) for b in ("ucit", "mllm_dcl", "mllm_acl")},
    "octopus": {b: (32, 64, None) for b in ("ucit", "mllm_dcl", "mllm_acl")},
    # Per-task single-expert MoE (total rank = 32 * E)
    "olora": {"ucit": (192, 384, 6), "mllm_dcl": (160, 320, 5), "mllm_acl": (128, 256, 4)},
    "disco": {"ucit": (192, 384, 6), "mllm_dcl": (160, 320, 5), "mllm_acl": (128, 256, 4)},
    "hide": {"ucit": (192, 384, 6), "mllm_dcl": (160, 320, 5), "mllm_acl": (128, 256, 4)},
    # SiGMA uses per-expert r (not divided by expert_num) -> 32 per expert
    "sigma": {"ucit": (32, 64, 6), "mllm_dcl": (32, 64, 5), "mllm_acl": (32, 64, 4)},
    # All-experts-trained MoE -> ceil(32 / E) * E
    "moelora": {"ucit": (36, 72, 6), "mllm_dcl": (35, 70, 5), "mllm_acl": (32, 64, 4)},
    "clmoe": {"ucit": (36, 72, 6), "mllm_dcl": (35, 70, 5), "mllm_acl": (32, 64, 4)},
    "same": {"ucit": (36, 72, 6), "mllm_dcl": (35, 70, 5), "mllm_acl": (32, 64, 4)},
    # SMoLoRA requires even expert_num
    "smolora": {"ucit": (36, 72, 6), "mllm_dcl": (32, 64, 8), "mllm_acl": (32, 64, 4)},
    # PCLR rank pool -> new=32, top=32, alpha=64, share=16
    "pclr": {b: (32, 64, None) for b in ("ucit", "mllm_dcl", "mllm_acl")},
    # ModalPrompt -> no LoRA
    "modalprompt": {b: None for b in ("ucit", "mllm_dcl", "mllm_acl")},
}

EXPECTED_VIDEO_SPECS = {
    "lora_ft": (32, 64, None),
    "replay": (32, 64, None),
    "mrlora": (32, 64, None),
    "sefe": (32, 64, None),
    "keeplora": {"videollava": (32, 64, None), "videollama2": (32, 8, None)},
    "dgg": (32, 64, None),
    "octopus": (32, 64, None),
    "olora": (256, 512, 8),
    "disco": (256, 512, 8),
    "hide": (256, 512, 8),
    "sigma": (32, 64, 8),
    "moelora": (32, 64, 8),
    "clmoe": (32, 64, 8),
    "same": (32, 64, 8),
    "smolora": (32, 64, 8),
    "pclr": (32, 64, None),
    "modalprompt": None,
}


def _flag(argv: list[str], name: str) -> str | None:
    if name not in argv:
        return None
    return argv[argv.index(name) + 1]


@pytest.mark.parametrize("backbone", ("llava", "internvl"))
@pytest.mark.parametrize("method", sorted(m.id for m in METHODS))
@pytest.mark.parametrize("benchmark", [b.id for b in BENCHMARKS])
def test_image_unified_lora_ranks(backbone: str, method: str, benchmark: str) -> None:
    expected = EXPECTED_IMAGE_SPECS[method][benchmark]
    sequences = ("train", "router") if method == "mrlora" else ("train",)
    for seq in sequences:
        commands = build_sequence_commands(CONFIGS, backbone, method, benchmark, sequence=seq)
        trains = [c for c in commands if c.kind == "train"]
        assert trains
        for train in trains:
            if expected is None:
                assert _flag(train.argv, "--lora_enable") == "False"
                assert _flag(train.argv, "--lora_r") is None
            else:
                exp_r, exp_alpha, exp_num = expected
                assert int(_flag(train.argv, "--lora_r")) == exp_r
                assert int(_flag(train.argv, "--lora_alpha")) == exp_alpha
                if exp_num is None:
                    assert _flag(train.argv, "--expert_num") is None
                else:
                    assert int(_flag(train.argv, "--expert_num")) == exp_num
                if method == "pclr":
                    assert _flag(train.argv, "--lora_enable") == "False"
                    opts = json.loads(train.env["MCITLIB_PCLR_OPTIONS"])
                    assert (opts["new_rank"], opts["top_rank"], opts["alpha"], opts["share_rank"]) == (32, 32, 64, 16)
                else:
                    assert _flag(train.argv, "--lora_enable") == "True"


@pytest.mark.parametrize("backbone", sorted(VIDEO_BACKBONES))
@pytest.mark.parametrize("method", sorted(VIDEO_METHODS))
@pytest.mark.parametrize("mode", ("sample", "full"))
def test_video_unified_lora_ranks(tmp_path: Path, backbone: str, method: str, mode: str) -> None:
    node = video_node_template(tmp_path)
    commands = build_cl_vista_plan(
        CONFIGS, node, backbone, method, mode, f"rank-check-{mode}",
        gpu_count=2 if method == "mrlora" else 4, judge_directory=tmp_path,
    )
    trains = [c for c in commands if c.kind == "train"]
    assert trains
    expected = EXPECTED_VIDEO_SPECS[method]
    if isinstance(expected, dict):
        expected = expected[backbone]
    for train in trains:
        if expected is None:
            assert _flag(train.argv, "--lora_enable") == "False"
            assert _flag(train.argv, "--lora_r") is None
            assert _flag(train.argv, "--lora_alpha") is None
        else:
            exp_r, exp_alpha, exp_num = expected
            assert int(_flag(train.argv, "--lora_r")) == exp_r
            assert int(_flag(train.argv, "--lora_alpha")) == exp_alpha
            opts_raw = _flag(train.argv, "--method-options")
            opts = json.loads(opts_raw) if opts_raw else {}
            if exp_num is not None:
                assert int(opts["expert_num"]) == exp_num
            if method == "pclr":
                assert _flag(train.argv, "--lora_enable") == "False"
                pool = opts["pool"]
                assert (pool["new_rank"], pool["top_rank"], pool["alpha"], pool["share_rank"]) == (32, 32, 64, 16)
            else:
                assert _flag(train.argv, "--lora_enable") == "True"


def test_reglora_internvl_acl_and_keeplora_pre_and_modalprompt_jsons() -> None:
    reglora_acl = sorted((CONFIGS / "train_configs/RegLoRA/InternVL/MLLM-ACL/train").glob("*.json"))
    assert len(reglora_acl) == 4
    for path in reglora_acl:
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["rank"] == 32
        assert "expert_num" not in data and "cur_task" not in data

    keeplora_jsons = list((CONFIGS / "train_configs/KeepLoRA").rglob("*.json"))
    assert keeplora_jsons
    checked = 0
    for path in keeplora_jsons:
        data = json.loads(path.read_text(encoding="utf-8"))
        if "rank" in data:
            assert data["rank"] == 32, path
            checked += 1
    assert checked > 0

    for path in (CONFIGS / "train_configs/ModalPrompt").rglob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        assert "rank" not in data, path
