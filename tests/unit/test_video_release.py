# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Public CL-VISTA plans and resource boundaries, without GPU dependencies."""
import json
import sys
from pathlib import Path

import pytest

from mcitlib.backbones.video.binding import template
from mcitlib.backbones.video.cli import selected_gpus
from mcitlib.backbones.video.workflow import TASKS, build_cl_vista_plan
from mcitlib.cli import main
from mcitlib.registry import METHODS, VIDEO_BACKBONES, VIDEO_METHODS


def test_video_registry_covers_all_methods():
    assert VIDEO_METHODS == {spec.id for spec in METHODS}


@pytest.mark.parametrize("backbone", sorted(VIDEO_BACKBONES))
@pytest.mark.parametrize("method", sorted(VIDEO_METHODS))
@pytest.mark.parametrize("mode", ("sample", "full"))
def test_public_plans(repo_root, tmp_path, backbone, method, mode):
    node = template(tmp_path)
    commands = build_cl_vista_plan(repo_root / "configs", node, backbone, method, mode, f"public-{mode}",
                                   gpu_count=2 if method == "mrlora" else 4, judge_directory=tmp_path)
    scores = [x for x in commands if x.kind == "score"]
    assert len(scores) == (128 if method == "mrlora" else 36)
    assert {x.task_id for x in scores} == set(range(1, len(TASKS) + 1))
    for command in commands:
        for index, arg in enumerate(command.argv):
            if arg.endswith(".py") or (arg.startswith(str(repo_root)) and arg.endswith(".json")):
                assert Path(arg).is_file(), arg
            if arg == "--method-options" and index + 1 < len(command.argv):
                options = json.loads(command.argv[index + 1])
                if "ins_emb" in options:
                    assert Path(options["ins_emb"]).is_file(), options["ins_emb"]


def test_video_gpu_scaling_across_all_methods(repo_root, tmp_path):
    node = template(tmp_path)
    for backbone in sorted(VIDEO_BACKBONES):
        for method in ("lora_ft", "mrlora", "pclr", "same", "sigma", "dgg", "octopus"):
            for mode in ("sample", "full"):
                for gpus in (1, 2, 4, 8):
                    cmds = build_cl_vista_plan(repo_root / "configs", node, backbone, method, mode,
                                               f"scale-{mode}-{gpus}", gpu_count=gpus, judge_directory=tmp_path)
                    assert any(c.kind == "train" for c in cmds)
    for bad_method in ("dgg", "octopus"):
        with pytest.raises(ValueError, match="divisible|preserve effective batch size"):
            build_cl_vista_plan(repo_root / "configs", node, "videollava", bad_method, "full", "bad3",
                                gpu_count=3, judge_directory=tmp_path)
    for gpus in (16, 32):
        cmds = build_cl_vista_plan(repo_root / "configs", node, "videollama2", "octopus", "full", f"oct-{gpus}",
                                   gpu_count=gpus, judge_directory=tmp_path)
        train = next(c for c in cmds if c.kind == "train")
        bs = int(train.argv[train.argv.index("--per_device_train_batch_size") + 1])
        ga = int(train.argv[train.argv.index("--gradient_accumulation_steps") + 1])
        assert gpus * bs * ga == 64


def test_release_gpu_assignment_and_environment(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("MCITLIB_VIDEO_GPUS", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,4,5")
    node = tmp_path / "node.json"
    node.write_text(json.dumps(template(tmp_path)))
    assert main(["train", "--backbone", "Video-LLaVA", "--benchmark", "CL-VISTA", "--method", "lora_ft",
                 "--video-node", str(node), "--gpus", "4,5", "--task", "1", "--dry-run"]) == 0
    train, generate, score = json.loads(capsys.readouterr().out)
    assert train["argv"][:3] == ["deepspeed", "--include", "localhost:4,5"]
    assert train["argv"].count("--include") == 1
    assert Path(train["env"]["PYTHONPATH"]) == tmp_path.resolve() / "sources/Video-LLaVA"
    assert generate["env"]["PYTHONPATH"] == train["env"]["PYTHONPATH"]
    assert "CUDA_VISIBLE_DEVICES" not in train["env"]
    assert generate["env"]["CUDA_VISIBLE_DEVICES"] == score["env"]["CUDA_VISIBLE_DEVICES"] == "4,5"
    monkeypatch.setenv("MCITLIB_VIDEO_GPUS", "4,5")
    with pytest.raises(ValueError, match="outside"):
        selected_gpus("3", "0")
    for invalid in ("4,4", "-1", "0, 1", "", "all"):
        with pytest.raises(ValueError):
            selected_gpus(invalid, "0")


def test_wrong_benchmark_fails_before_launch(capsys):
    assert main(["doctor", "--backbone", "videollama2", "--method", "lora_ft", "--benchmark", "ucit"]) == 2
    assert "CL-VISTA" in capsys.readouterr().err


@pytest.mark.parametrize("backbone", sorted(VIDEO_BACKBONES))
@pytest.mark.parametrize("method", ("lora_ft", "mrlora", "octopus", "keeplora", "sefe"))
def test_skip_score_drops_only_judge_steps(repo_root, tmp_path, backbone, method):
    node = template(tmp_path)
    full = build_cl_vista_plan(
        repo_root / "configs", node, backbone, method, "full", "defer-check",
        gpu_count=4, judge_directory=tmp_path,
    )
    deferred = build_cl_vista_plan(
        repo_root / "configs", node, backbone, method, "full", "defer-check",
        gpu_count=4, judge_directory=tmp_path, skip_score=True,
    )
    assert any(cmd.kind == "score" for cmd in full)
    assert all(cmd.kind != "score" for cmd in deferred)
    assert [cmd.as_dict() for cmd in full if cmd.kind != "score"] == [cmd.as_dict() for cmd in deferred]


def test_skip_score_cli_dry_run_and_ucit_rejection(tmp_path, capsys):
    node = tmp_path / "node.json"
    node.write_text(json.dumps(template(tmp_path)))
    assert main(["train", "--backbone", "videollava", "--benchmark", "cl_vista", "--method", "lora_ft",
                 "--video-node", str(node), "--gpus", "0,1,2,3", "--task", "1", "--skip-score", "--dry-run"]) == 0
    cmds = json.loads(capsys.readouterr().out)
    assert [c["kind"] for c in cmds] == ["train", "generate"]

    assert main(["train", "--backbone", "llava", "--benchmark", "ucit", "--method", "lora_ft", "--skip-score"]) == 2
    assert "--skip-score" in capsys.readouterr().err


@pytest.mark.parametrize("benchmark", ["cl_vista", "general_video"])
def test_video_doctor_keeps_efficiency_local(tmp_path, monkeypatch, benchmark):
    node = template(tmp_path)
    node["models"]["videollava"]["conda_prefix"] = sys.prefix
    native = tmp_path / "sources/Video-LLaVA/videollava/__init__.py"
    native.parent.mkdir(parents=True)
    native.touch()
    train = Path(node["tasks"]["counting"]["full"]["train_path"])
    train.parent.mkdir(parents=True)
    train.write_text(json.dumps([{"video": "example.mp4"}]))
    binding = tmp_path / "node.json"
    binding.write_text(json.dumps(node))

    def execute(commands, run_dir, runtime, **kwargs):
        assert [command.kind for command in commands] == ["doctor"]
        assert kwargs["efficiency_context"]["benchmark"] == benchmark
        assert kwargs["efficiency_output"] is None
        return []

    monkeypatch.setattr("mcitlib.backbones.video.cli.execute_commands", execute)
    assert main(["doctor", "--backbone", "videollava", "--method", "lora_ft", "--benchmark", benchmark,
                 "--video-mode", "full", "--video-node", str(binding), "--gpus", "0"]) == 0
