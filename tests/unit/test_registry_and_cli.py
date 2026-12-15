# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Registry, layering, paths and CLI smoke tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from mcitlib.cli import main
from mcitlib.config.loader import deep_merge
from mcitlib.paths import PathResolver
from mcitlib.registry import BENCHMARKS, METHODS, VIDEO_BACKBONES, VIDEO_METHODS, get_method, matrix


def test_registry_aliases_and_matrix() -> None:
    assert get_method("RegLoRA").id == "sefe"
    assert get_method("O-LoRA").id == "olora"
    rows = list(matrix())
    assert len(rows) == len(METHODS) * (2 * len(BENCHMARKS) + len(VIDEO_BACKBONES))
    llava_rows = [row for row in rows if row["backbone"] == "llava"]
    assert len(llava_rows) == 51
    assert all(row["supported"] for row in llava_rows)
    internvl = [row for row in rows if row["backbone"] == "internvl" and row["supported"]]
    assert {(row["method"], row["benchmark"]) for row in internvl} == {
        (method.id, benchmark) for method in METHODS
        for benchmark in ("ucit", "mllm_dcl", "mllm_acl")
    }
    videos = [row for row in rows if row["backbone"] in VIDEO_BACKBONES]
    assert len(videos) == 34 and {row["benchmark"] for row in videos} == {"cl_vista"}
    assert {row["method"] for row in videos if row["supported"]} == VIDEO_METHODS


def test_deep_merge_does_not_mutate_base() -> None:
    base = {"a": {"b": 1, "c": 2}, "x": 1}
    result = deep_merge(base, {"a": {"b": 3}, "y": 4})
    assert result == {"a": {"b": 3, "c": 2}, "x": 1, "y": 4}
    assert base == {"a": {"b": 1, "c": 2}, "x": 1}


def test_path_resolution_and_environment_override(tmp_path: Path, monkeypatch) -> None:
    config = tmp_path / "paths.yaml"
    config.write_text("model_root: models\ndata_root: data\nckpt_root: ckpts\n", encoding="utf-8")
    monkeypatch.setenv("MCITLIB_MODEL_ROOT", str(tmp_path / "override-models"))
    resolver = PathResolver.from_file(config, repo_root=tmp_path)
    assert resolver.resolve("/your_model_path/llava", "model") == tmp_path / "override-models/llava"
    assert resolver.resolve("UCIT/train.json", "data") == tmp_path / "data/UCIT/train.json"
    assert resolver.run_dir("ucit", "hide", 3) == tmp_path / "logs/ucit/llava/hide/task3"


def test_cli_list(capsys) -> None:
    assert main(["list"]) == 0
    output = capsys.readouterr().out
    assert "method\tbackbone\tbenchmark" in output
    assert "hide\tllava\tucit\tTrue" in output


def test_config_expand_uses_selected_backbone(capsys) -> None:
    assert main(['config', 'expand', '--backbone', 'internvl', '--method', 'lora_ft',
                 '--benchmark', 'ucit', '--task', '2']) == 0
    config = json.loads(capsys.readouterr().out)
    assert config['backbone'] == 'internvl'
    assert config['model_config']['vision_tower'].endswith('/InternViT-6B-224px')
    assert config['train_config']['previous_model'].endswith('/Task1_internvl_lora')
    train = config['train_command']
    assert train['args']['vision_tower'] == config['model_config']['vision_tower']
    assert train['args']['model_name_or_path'] == config['model_config']['model_name']
    assert float(train['args']['mm_projector_lr']) == 2e-5
    assert main(['config', 'expand', '--backbone', 'videollava', '--method', 'lora_ft',
                 '--benchmark', 'ucit', '--task', '1']) == 2


def test_config_validate_covers_all_internvl_tasks_and_router(capsys) -> None:
    assert main(['config', 'validate', '--backbone', 'internvl', '--json']) == 0
    result = json.loads(capsys.readouterr().out)
    assert (result['methods'], result['benchmarks'], result['tasks']) == (17, 3, 270)
    assert result['recorded_commands'] > 2700


def test_cli_train_and_eval_dry_run(capsys) -> None:
    assert main(["train", "--backbone", "llava", "--method", "lora_ft", "--benchmark", "ucit", "--task", "1", "--dry-run"]) == 0
    train = json.loads(capsys.readouterr().out)
    assert any(command["kind"] == "train" for command in train)
    assert any(command["kind"] == "eval" for command in train)
    assert all(command["kind"] != "install" for command in train)

    assert main(["eval", "--backbone", "llava", "--method", "lora_ft", "--benchmark", "ucit", "--after-task", "1", "--dry-run"]) == 0
    evaluate = json.loads(capsys.readouterr().out)
    assert evaluate
    assert all(command["kind"] == "eval" for command in evaluate)


def test_cli_train_executes_and_resumes(tmp_path: Path, capsys, monkeypatch) -> None:
    from unittest.mock import patch

    from mcitlib.config.schema import Command

    monkeypatch.setattr("mcitlib.paths.repo_root", lambda: tmp_path)
    output = tmp_path / "executed.txt"
    command = Command(argv=[sys.executable, "-c", f"from pathlib import Path; Path({str(output)!r}).write_text('ok')"])
    paths = tmp_path / "paths.yaml"
    paths.write_text("model_root: models\ndata_root: data\nckpt_root: ckpts\n", encoding="utf-8")
    argv = [
        "train", "--method", "lora_ft", "--benchmark", "ucit",
        "--config-root", str(tmp_path / "configs"), "--paths", str(paths),
        "--run-dir", str(tmp_path / "logs/run"),
    ]
    with patch("mcitlib.runner.build_sequence_commands", return_value=[command]):
        assert main(argv) == 0
        first = json.loads(capsys.readouterr().out)
        assert first["steps"][0]["status"] == "completed"
        assert main(argv + ["--resume"]) == 0
        second = json.loads(capsys.readouterr().out)
        assert second["steps"][0]["status"] == "skipped"
    assert output.read_text() == "ok"


def test_full_mode_default_and_hidden_sample_options() -> None:
    from mcitlib.cli import build_parser

    parser = build_parser()
    parsed = parser.parse_args(["train", "--backbone", "videollava", "--method", "lora_ft", "--benchmark", "cl_vista"])
    assert parsed.video_mode == "full"
    assert all(not spec.separate_train_and_infer for spec in METHODS)
    help_text = parser._subparsers._group_actions[0].choices["train"].format_help()
    assert "--video-mode" not in help_text
    assert "--dgg-sample-profile" not in help_text


def test_unified_learning_rate_and_epochs_across_all_methods(repo_root: Path) -> None:
    import importlib.util

    from mcitlib.backbones.video.binding import template
    from mcitlib.backbones.video.workflow import build_cl_vista_plan

    config_root = repo_root / "configs"
    node = template(Path("/tmp/mcitlib-lr-probe"))

    def opt(cmd, flag):
        return cmd.argv[cmd.argv.index(flag) + 1]

    for bb in sorted(VIDEO_BACKBONES):
        for spec in METHODS:
            cmds = build_cl_vista_plan(config_root, node, bb, spec.id, "full", "check", gpu_count=2, judge_directory="/tmp/j")
            for cmd in cmds:
                if cmd.kind != "train":
                    continue
                expected_lr = 5e-5 if cmd.sequence == "pclr_integration" else 2e-4
                assert abs(float(opt(cmd, "--learning_rate")) - expected_lr) < 1e-12
                if spec.id == "octopus":
                    assert opt(cmd, "--freeze_mm_mlp_adapter") == "True"
                    assert "--mm_projector_lr" not in cmd.argv
                else:
                    assert abs(float(opt(cmd, "--mm_projector_lr")) - 2e-5) < 1e-12
                bs = int(opt(cmd, "--per_device_train_batch_size"))
                acc = int(opt(cmd, "--gradient_accumulation_steps"))
                expected_batch = 16 if cmd.sequence == "router" else 64
                assert 2 * bs * acc == expected_batch
                expected_ep = 30.0 if cmd.sequence == "router" else 1.0
                assert float(opt(cmd, "--num_train_epochs")) == expected_ep

    node = template(Path("/tmp/mcitlib-lr-probe"))
    cmds_vid_16 = build_cl_vista_plan(
        config_root, node, "videollava", "lora_ft", "full", "check",
        gpu_count=4, judge_directory="/tmp/j", per_device_batch_size=16,
    )
    for cmd in cmds_vid_16:
        if cmd.kind == "train":
            assert opt(cmd, "--per_device_train_batch_size") == "16"
            assert opt(cmd, "--gradient_accumulation_steps") == "1"

    if importlib.util.find_spec("transformers") is None:
        return

    from mcitlib.runner import build_sequence_commands

    expected_epochs = {
        "ucit": ["1", "1", "1", "1", "1", "1"],
        "mllm_dcl": ["1", "3", "1", "2", "1"],
        "mllm_acl": ["3", "1", "1", "3"],
    }
    for bb in ("llava", "internvl"):
        for bm in BENCHMARKS:
            for spec in METHODS:
                cmds = build_sequence_commands(config_root, bb, spec.id, bm.id)
                trains = [c for c in cmds if c.kind == "train"]
                main_epochs = []
                for cmd in trains:
                    expected_lr = 5e-5 if cmd.sequence == "pclr_integration" else 2e-4
                    assert abs(float(opt(cmd, "--learning_rate")) - expected_lr) < 1e-12
                    assert abs(float(opt(cmd, "--mm_projector_lr")) - 2e-5) < 1e-12
                    world = len(opt(cmd, "--include").split(":", 1)[1].split(","))
                    bs = int(opt(cmd, "--per_device_train_batch_size"))
                    acc = int(opt(cmd, "--gradient_accumulation_steps"))
                    assert world * bs * acc == 64
                    if cmd.sequence != "pclr_integration" and cmd.metadata.get("octopus_stage") != "stage2":
                        main_epochs.append(opt(cmd, "--num_train_epochs"))
                if spec.id != "modalprompt":
                    assert main_epochs == expected_epochs[bm.id]
                else:
                    expected_mp = {
                        "ucit": ["1"] * 6,
                        "mllm_dcl": ["1"] * 5,
                        "mllm_acl": ["3", "1", "1", "1"] if bb == "llava" else ["1"] * 4,
                    }
                    assert main_epochs == expected_mp[bm.id]
                if spec.id == "mrlora":
                    rcmds = build_sequence_commands(config_root, bb, spec.id, bm.id, sequence="router")
                    for cmd in rcmds:
                        if cmd.kind == "train":
                            assert abs(float(opt(cmd, "--learning_rate")) - 2e-4) < 1e-12
                            assert abs(float(opt(cmd, "--mm_projector_lr")) - 2e-5) < 1e-12
                            world = len(opt(cmd, "--include").split(":", 1)[1].split(","))
                            bs = int(opt(cmd, "--per_device_train_batch_size"))
                            acc = int(opt(cmd, "--gradient_accumulation_steps"))
                            assert world * bs * acc == 64


def test_cli_dry_run_no_gradient_checkpointing_flag(repo_root: Path, capsys) -> None:
    import json

    from mcitlib.cli import main

    def run_dry(*extra: str):
        rc = main([
            "train", "--method", "lora_ft", "--benchmark", "mllm_dcl",
            "--gpus", "0,1,2,3", "--per-device-batch-size", "8", *extra, "--dry-run",
        ])
        assert rc == 0
        return json.loads(capsys.readouterr().out)

    default_steps = run_dry()
    fast_steps = run_dry("--no-gradient-checkpointing")
    default_train = next(s for s in default_steps if s["kind"] == "train")
    fast_train = next(s for s in fast_steps if s["kind"] == "train")
    for name, val in (("default", "True"), ("fast", "False")):
        argv = default_train["argv"] if name == "default" else fast_train["argv"]
        assert argv[argv.index("--per_device_train_batch_size") + 1] == "8"
        assert argv[argv.index("--gradient_accumulation_steps") + 1] == "2"
        assert argv[argv.index("--gradient_checkpointing") + 1] == val


def test_smolora_checkpointing_in_image_and_video_plans(repo_root, tmp_path):
    from mcitlib.backbones.video.binding import template
    from mcitlib.backbones.video.workflow import build_cl_vista_plan
    from mcitlib.runner import build_sequence_commands

    configs = repo_root / "configs"
    plans = [
        build_sequence_commands(configs, backbone, "smolora", benchmark, gradient_checkpointing=False)
        for backbone in ("llava", "internvl") for benchmark in ("ucit", "mllm_dcl", "mllm_acl")
    ]
    for backbone in VIDEO_BACKBONES:
        plans.append(build_cl_vista_plan(configs, template(tmp_path), backbone, "smolora", "full", "check",
                                        judge_directory=tmp_path, gradient_checkpointing=False))
    for plan in plans:
        training = [command.argv for command in plan if command.kind == "train"]
        assert training and all(argv[argv.index("--gradient_checkpointing") + 1] == "True" for argv in training)
