# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 MCITlib authors
"""Public plans for the image benchmark repairs."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcitlib.doctor import Report, check_image_routing
from mcitlib.methods._octopus.plan import reuse_stage_one
from mcitlib.paths import PathResolver
from mcitlib.runner import build_sequence_commands


def value(command, name):
    assert command.argv.count(name) == 1
    return command.argv[command.argv.index(name) + 1]


@pytest.mark.parametrize("backbone", ["llava", "internvl"])
@pytest.mark.parametrize("method", ["disco", "hide"])
@pytest.mark.parametrize("benchmark,n", [("ucit", 6), ("mllm_dcl", 5), ("mllm_acl", 4)])
def test_route_seen_tasks_including_acl_and_general(repo_root, tmp_path, backbone, method, benchmark, n):
    root = repo_root / "configs"
    cmds = build_sequence_commands(root, backbone, method, benchmark)
    chunks = [c for c in cmds if "--model-path" in c.argv]
    assert len(chunks) == n * (n + 1)
    general = build_sequence_commands(root, backbone, method, "general", only_eval=True,
                                      source_benchmark=benchmark, task_id=2)
    chunks += [c for c in general if "--model-path" in c.argv]
    for c in chunks:
        assert value(c, "--text-tower").endswith("clip-vit-large-patch14-336")
        assert int(value(c, "--num-task")) == c.task_id
        assert c.env["MCITLIB_IMAGE_PROTOTYPES"] == "mean-v1"
        c.argv[c.argv.index("--text-tower") + 1] = str(tmp_path)
    report = Report()
    check_image_routing(report, chunks)
    assert not report.failed
    chunks[0].argv.remove("--num-task")
    check_image_routing(report, chunks)
    assert report.failed


@pytest.mark.parametrize("backbone", ["llava", "internvl"])
@pytest.mark.parametrize("benchmark", ["ucit", "mllm_dcl", "mllm_acl"])
def test_octopus_constant_reference(repo_root, backbone, benchmark):
    for workers in (1, 2, 4, 8):
        cmds = build_sequence_commands(repo_root / "configs", backbone, "octopus", benchmark,
                                       gpus=",".join(map(str, range(workers))), task_id=2)
        first, second = [c for c in cmds if c.kind == "train"]
        key = "MCITLIB_OCTOPUS_REFERENCE_ACCUMULATION"
        assert key not in first.env and second.env[key] == "4"
        assert (int(value(second, "--per_device_train_batch_size")) * workers *
                int(value(second, "--gradient_accumulation_steps"))) == 64


def test_reuse_stage_one_validates_and_rewires_all_tasks(repo_root, tmp_path):
    cfg = tmp_path / "paths.yaml"
    old, new = tmp_path / "old", tmp_path / "new"
    cfg.write_text(f"ckpt_root: {new}\n")
    paths = PathResolver.from_file(cfg, repo_root)
    commands = build_sequence_commands(repo_root / "configs", "internvl", "octopus", "ucit", paths=paths)
    with pytest.raises(ValueError, match="disjoint"):
        reuse_stage_one(commands, new, new)
    for cmd in commands:
        if cmd.metadata.get("octopus_stage") != "stage1":
            continue
        folder = old / Path(value(cmd, "--output_dir")).relative_to(new)
        folder.mkdir(parents=True)
        for filename in ("config.json", "adapter_model.bin", "non_lora_trainables.bin"):
            (folder / filename).write_bytes(b"original")
        (folder / "adapter_config.json").write_text(json.dumps({"r": 32, "lora_alpha": 64, "peft_type": "LORA"}))
        (folder / "trainer_state.json").write_text(json.dumps({"global_step": 10, "max_steps": 10}))
    state = folder / "trainer_state.json"
    state.write_text('{"global_step": 9, "max_steps": 10}')
    with pytest.raises(ValueError, match="incomplete"):
        reuse_stage_one(commands, old, new)
    state.write_text('{"global_step": 10, "max_steps": 10}')
    repaired = reuse_stage_one(commands, old, new)
    training = [c for c in repaired if c.kind == "train"]
    assert [c.task_id for c in training] == list(range(2, 7))
    assert sum(c.metadata.get("octopus_stage") == "gpwc" for c in repaired) == 5
    copy = next(c for c in repaired if c.metadata.get("octopus_stage") == "copy")
    assert Path(value(copy, "--input")).is_relative_to(old)
    for c in training:
        assert Path(value(c, "--previous_task_model_path")).is_relative_to(old)
        assert Path(value(c, "--output_dir")).is_relative_to(new)
        assert all(Path(p).is_relative_to(new) for p in json.loads(c.env["MCITLIB_OCTOPUS_HISTORY"]))
        assert "stage1_sha256" in c.metadata
