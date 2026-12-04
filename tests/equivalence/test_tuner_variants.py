# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""T1: O-LoRA and HiDe module/forward/gradient equivalence."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests.conftest import reference_env


def run(repo_root: Path, v3_root: Path, implementation: str, method: str, output: Path, case: str = "default") -> None:
    if implementation == "v3":
        method_dir = {"moelora": "MoELoRA", "clmoe": "CL-MoE", "smolora": "SMoLoRA", "disco": "DISCO", "olora": "OLoRA", "hide": "HiDe"}[method]
        pythonpath = os.pathsep.join((str(v3_root / "LLaVA" / method_dir), str(v3_root / "LLaVA/LoRA-FT")))
    else:
        pythonpath = os.pathsep.join((str(repo_root), str(repo_root / "third_party/LLaVA"), str(repo_root / "third_party/peft")))
    env = reference_env(implementation, pythonpath)
    result = subprocess.run(
        [sys.executable, str(repo_root / "tests/equivalence/_tuner_harness.py"),
         "--implementation", implementation, "--method", method, "--case", case, "--out", str(output)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        raise AssertionError(f"{implementation}/{method}: {result.stdout}\n{result.stderr}")


@pytest.mark.parametrize("method", ["moelora", "clmoe", "smolora", "disco", "olora", "hide"])
def test_tuner_state_forward_and_gradients_match(repo_root: Path, v3_root: Path, tmp_path: Path, method: str) -> None:
    v3_path, v4_path = tmp_path / "v3.pt", tmp_path / "v4.pt"
    run(repo_root, v3_root, "v3", method, v3_path)
    run(repo_root, v3_root, "v4", method, v4_path)
    v3 = torch.load(v3_path, map_location="cpu")
    v4 = torch.load(v4_path, map_location="cpu")
    assert v3["state_dict"].keys() == v4["state_dict"].keys()
    for name in v3["state_dict"]:
        assert torch.equal(v3["state_dict"][name], v4["state_dict"][name]), name
    assert torch.equal(v3["train_output"], v4["train_output"])
    assert torch.equal(v3["eval_output"], v4["eval_output"])
    if method == "olora":
        # v4 deliberately freezes every non-current slot and the unused router.
        active = {name for name in v4["requires_grad"] if name.endswith((
            ".lora_A.default.loraA.1.weight", ".lora_B.default.loraB.1.weight",
        ))}
        assert len(active) == 64  # the two adapters of each of the 32 toy layers
        assert {name for name, trainable in v4["requires_grad"].items() if trainable} == active
    else:
        assert v3["requires_grad"] == v4["requires_grad"]
    assert v3["gradients"].keys() == v4["gradients"].keys()
    for name in v3["gradients"]:
        assert torch.equal(v3["gradients"][name], v4["gradients"][name]), name


@pytest.mark.parametrize("method,case", [("hide", "early"), ("disco", "nondefault")])
def test_nondefault_expert_paths_match(repo_root: Path, v3_root: Path, tmp_path: Path, method: str, case: str) -> None:
    v3_path, v4_path = tmp_path / "v3.pt", tmp_path / "v4.pt"
    run(repo_root, v3_root, "v3", method, v3_path, case)
    run(repo_root, v3_root, "v4", method, v4_path, case)
    v3 = torch.load(v3_path, map_location="cpu")
    v4 = torch.load(v4_path, map_location="cpu")
    assert v3["state_dict"].keys() == v4["state_dict"].keys()
    for name in v3["state_dict"]:
        assert torch.equal(v3["state_dict"][name], v4["state_dict"][name]), name
    assert torch.equal(v3["train_output"], v4["train_output"])
    assert torch.equal(v3["eval_output"], v4["eval_output"])
    assert v3["gradients"].keys() == v4["gradients"].keys()
    for name in v3["gradients"]:
        assert torch.equal(v3["gradients"][name], v4["gradients"][name]), name
