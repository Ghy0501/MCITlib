# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
import json
from pathlib import Path

import pytest

from mcitlib.backbones.llava.train_entry import apply_task_batch_override


@pytest.fixture
def task_profile(tmp_path, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setattr("socket.gethostname", lambda: "worker-a")
    state = tmp_path / "method" / ".mcitlib"
    output = tmp_path / "checkpoints" / "task3"
    argv = ["--logging_dir", str(state / "logs" / "attempt-training"), "--output_dir", str(output),
            "--per_device_train_batch_size", "8", "--gradient_accumulation_steps", "2",
            "--gradient_checkpointing", "True"]
    settings = {"output_dir": str(output), "world_size": 4, "per_device_train_batch_size": 4,
                "gradient_accumulation_steps": 4, "gradient_checkpointing": False}
    profile = state / "batch-overrides" / "worker-a" / "task3.json"
    profile.parent.mkdir(parents=True)
    profile.write_text(json.dumps(settings))
    return argv, profile, settings


def test_batch_override_is_specific_to_host_task_and_run(task_profile, monkeypatch):
    argv, _, _ = task_profile
    updated = list(argv)
    apply_task_batch_override(updated)
    assert updated == argv[:4] + ["--per_device_train_batch_size", "4", "--gradient_accumulation_steps", "4",
                                  "--gradient_checkpointing", "False"]
    other_task = list(argv)
    other_task[3] = str(Path(argv[3]).with_name("task4"))
    other_run = list(argv)
    other_run[1] = argv[1].replace("/method/", "/another-method/")
    for args in (other_task, other_run):
        original = list(args)
        apply_task_batch_override(args)
        assert args == original
    monkeypatch.setattr("socket.gethostname", lambda: "worker-b")
    original = list(argv)
    apply_task_batch_override(argv)
    assert argv == original


def test_smolora_keeps_checkpointing_with_old_task_profile(task_profile, monkeypatch):
    argv, _, _ = task_profile
    monkeypatch.setenv("MCITLIB_METHOD", "smolora")
    apply_task_batch_override(argv)
    assert argv[-6:] == ["--per_device_train_batch_size", "4", "--gradient_accumulation_steps", "4",
                         "--gradient_checkpointing", "True"]


@pytest.mark.parametrize("field,value", [("world_size", 2), ("output_dir", "other"),
                                        ("per_device_train_batch_size", 8), ("gradient_checkpointing", "False")])
def test_invalid_batch_override_preserves_original_args(task_profile, field, value):
    argv, profile, settings = task_profile
    profile.write_text(json.dumps({**settings, field: value}))
    original = list(argv)
    with pytest.raises(ValueError):
        apply_task_batch_override(argv)
    assert argv == original
