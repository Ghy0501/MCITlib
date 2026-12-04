# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""General-benchmark command generation and private-model parameter forwarding."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from mcitlib.paths import PathResolver
from mcitlib.runner import build_sequence_commands


def test_general_eval_builds_four_ordered_inference_merge_score_groups(repo_root: Path) -> None:
    commands = build_sequence_commands(repo_root / "configs", "llava", "lora_ft", "general", only_eval=True)
    assert len(commands) == 16
    assert [name for name in dict.fromkeys(c.metadata["general_benchmark"] for c in commands)] == [
        "pope", "mme", "mmbench", "seed",
    ]
    for name in ("pope", "mme", "mmbench", "seed"):
        group = [c for c in commands if c.metadata["general_benchmark"] == name]
        assert len(group) == 4
        assert group[-2].argv[3] == "merge"
        assert group[-1].argv[3:5] == ["score", "--benchmark"]
        assert group[-1].argv[5] == name
        output = group[-1].argv[group[-1].argv.index("--output") + 1]
        assert output.endswith("score.json")
    for command in commands:
        for index, value in enumerate(command.argv):
            if value == "-m":
                assert importlib.util.find_spec(command.argv[index + 1]) is not None
        if "eval_runners.entry" in command.argv:
            target = command.argv[command.argv.index("eval_runners.entry") + 1]
            assert importlib.util.find_spec(target) is not None


def test_general_eval_forwards_modalprompt_and_hide_parameters(repo_root: Path) -> None:
    modal = build_sequence_commands(repo_root / "configs", "llava", "modalprompt", "general", only_eval=True)
    inference = modal[0].argv
    for flag, value in (("--prefix-len", "20"), ("--cur-task", "5"), ("--num-tasks", "5")):
        assert inference[inference.index(flag) + 1] == value
    assert "--text-tower" in inference
    assert modal[0].env["MCITLIB_MODEL_OVERRIDE"] == "modalprompt"

    hide = build_sequence_commands(repo_root / "configs", "llava", "hide", "general", only_eval=True)
    assert hide[0].argv[hide[0].argv.index("--num-task") + 1] == "5"
    assert hide[0].env["MCITLIB_MODEL_OVERRIDE"] == "hide"


def test_general_model_override_chunks_and_path_resolution(repo_root: Path, tmp_path: Path) -> None:
    path_config = tmp_path / "paths.yaml"
    path_config.write_text("model_root: models\ndata_root: data\nckpt_root: ckpts\n", encoding="utf-8")
    paths = PathResolver.from_file(path_config, repo_root=repo_root)
    commands = build_sequence_commands(
        repo_root / "configs", "llava", "lora_ft", "general", only_eval=True,
        model_path="${ckpt_root}/custom", model_base="${model_root}/base", num_chunks=1, paths=paths,
    )
    assert len(commands) == 12
    inference = commands[0].argv
    assert inference[inference.index("--model-path") + 1] == str(repo_root / "ckpts/custom")
    assert inference[inference.index("--model-base") + 1] == str(repo_root / "models/base")
    assert "${" not in json.dumps([command.as_dict() for command in commands])
    with pytest.raises(ValueError, match="only by the eval command"):
        build_sequence_commands(repo_root / "configs", "llava", "lora_ft", "general")


def test_general_eval_cli_dry_run(repo_root: Path, capsys) -> None:
    from mcitlib.cli import main

    assert main(["eval", "--method", "lora_ft", "--benchmark", "general", "--after-task", "5", "--dry-run"]) == 0
    commands = json.loads(capsys.readouterr().out)
    assert len(commands) == 16
    assert all(command["sequence"] == "general" for command in commands)


def test_general_eval_supports_internvl_backbone(repo_root: Path, tmp_path: Path, capsys) -> None:
    from mcitlib.cli import main

    path_config = tmp_path / "paths.yaml"
    path_config.write_text("model_root: models\ndata_root: data\nckpt_root: ckpts\n", encoding="utf-8")
    paths = PathResolver.from_file(path_config, repo_root=repo_root)
    for method_id in ("lora_ft", "hide", "modalprompt", "sefe", "keeplora",
                      "pclr", "same", "sigma", "dgg", "octopus"):
        commands = build_sequence_commands(
            repo_root / "configs", "internvl", method_id, "general",
            only_eval=True, task_id=5, paths=paths,
        )
        assert len(commands) == 16
        assert commands[0].env["MCITLIB_BACKBONE"] == "internvl"
        assert commands[0].env["MCITLIB_INTERNVL_VISION_TOWER"] == str(repo_root / "models/InternViT-6B-224px")
        assert commands[0].env["MCITLIB_INTERNVL_CLIP_TOWER"] == str(repo_root / "models/clip-vit-large-patch14-336")
        infer = commands[0].argv
        if method_id in {"sefe", "keeplora"}:
            assert "--model-base" not in infer
            assert infer[infer.index("--model-path") + 1].endswith("_merged")
        else:
            assert infer[infer.index("--model-base") + 1] == str(repo_root / "models/InternVL-Chat-ViT-6B-Vicuna-7B")
        assert "/InternVL/" in infer[infer.index("--model-path") + 1]
        assert f"/results/internvl/{method_id}/" in infer[infer.index("--answers-file") + 1]
    assert main(["eval", "--backbone", "internvl", "--method", "lora_ft", "--benchmark", "general",
                 "--after-task", "5", "--dry-run"]) == 0
    cli_commands = json.loads(capsys.readouterr().out)
    assert len(cli_commands) == 16 and cli_commands[0]["env"]["MCITLIB_BACKBONE"] == "internvl"


@pytest.mark.parametrize("backbone_id", ["llava", "internvl"])
def test_general_eval_supports_all_new_methods(repo_root: Path, tmp_path: Path, backbone_id: str) -> None:
    path_config = tmp_path / "paths.yaml"
    path_config.write_text("model_root: models\ndata_root: data\nckpt_root: ckpts\n", encoding="utf-8")
    paths = PathResolver.from_file(path_config, repo_root=repo_root)
    for method_id in ("pclr", "same", "sigma", "dgg", "octopus"):
        commands = build_sequence_commands(
            repo_root / "configs", backbone_id, method_id, "general",
            only_eval=True, task_id=5, paths=paths,
        )
        assert len(commands) == 16
        assert "${" not in json.dumps([command.as_dict() for command in commands])
        infer = [c for c in commands if "--model-path" in c.argv]
        assert len(infer) == 8
        if method_id == "same":
            expected_suffix = "/clip-vit-large-patch14-336"
            assert all(c.env["MCITLIB_SAME_CLIP_TOWER"].endswith(expected_suffix) for c in infer)
        if method_id == "octopus":
            assert all(c.env["MCITLIB_MODEL_OVERRIDE"] == "octopus" for c in infer)


@pytest.mark.parametrize("backbone_id", ["llava", "internvl"])
@pytest.mark.parametrize("source_benchmark", ["ucit", "mllm_dcl", "mllm_acl"])
def test_general_eval_supports_all_17_methods_and_source_benchmarks(
    repo_root: Path, tmp_path: Path, backbone_id: str, source_benchmark: str, capsys
) -> None:
    from mcitlib.cli import main
    from mcitlib.registry import METHODS

    path_config = tmp_path / "paths.yaml"
    path_config.write_text("model_root: models\ndata_root: data\nckpt_root: ckpts\n", encoding="utf-8")
    paths = PathResolver.from_file(path_config, repo_root=repo_root)
    expected_base = str(
        repo_root / ("models/InternVL-Chat-ViT-6B-Vicuna-7B" if backbone_id == "internvl" else "models/llava-v1.5-7b")
    )
    for spec in METHODS:
        commands = build_sequence_commands(
            repo_root / "configs", backbone_id, spec.id, "general",
            only_eval=True, paths=paths, source_benchmark=source_benchmark,
        )
        assert len(commands) == 16
        assert "${" not in json.dumps([command.as_dict() for command in commands])
        infer = [c for c in commands if "--answers-file" in c.argv]
        assert len(infer) == 8
        if spec.id in {"sefe", "keeplora"}:
            assert all("--model-base" not in c.argv for c in infer)
            assert all(c.argv[c.argv.index("--model-path") + 1].endswith("_merged") for c in infer)
        elif spec.id == "mrlora":
            bb_tag = "internvl" if backbone_id == "internvl" else "llava"
            expected_tasks = {"ucit": 6, "mllm_dcl": 5, "mllm_acl": 4}[source_benchmark]
            for c in infer:
                assert c.argv[3] == "mcitlib.methods._mrlora.eval_runners.general_routed"
                assert c.argv[c.argv.index("--model-base") + 1] == expected_base
                assert c.argv[c.argv.index("--source-benchmark") + 1] == source_benchmark
                expected_mode = "mmbench" if c.metadata["general_benchmark"] == "mmbench" else "vqa"
                assert c.argv[c.argv.index("--mode") + 1] == expected_mode
                router_path = c.argv[c.argv.index("--router-path") + 1]
                assert router_path.endswith(f"/Router_task{expected_tasks}_{bb_tag}_lora")
                experts = json.loads(c.argv[c.argv.index("--expert-paths") + 1])
                assert sorted(experts) == [str(i) for i in range(1, expected_tasks + 1)]
                for tid in range(1, expected_tasks + 1):
                    assert experts[str(tid)].endswith(f"/Task{tid}_{bb_tag}_lora")
        else:
            assert all(c.argv[c.argv.index("--model-base") + 1] == expected_base for c in infer)
        if spec.id == "same":
            assert all(c.env["MCITLIB_SAME_CLIP_TOWER"].endswith("/clip-vit-large-patch14-336") for c in infer)
        if spec.model_override:
            assert all(c.env["MCITLIB_MODEL_OVERRIDE"] == spec.model_override for c in infer)
    assert main([
        "eval", "--backbone", backbone_id, "--method", "lora_ft", "--benchmark", "general",
        "--source-benchmark", source_benchmark, "--dry-run",
    ]) == 0
    cli_commands = json.loads(capsys.readouterr().out)
    assert len(cli_commands) == 16
    assert main([
        "eval", "--backbone", backbone_id, "--method", "lora_ft", "--benchmark", "general",
        "--source-benchmark", "general", "--dry-run",
    ]) == 2


@pytest.mark.parametrize("backbone", ["llava", "internvl"])
def test_general_outputs_separate_same_stage_by_source(repo_root: Path, backbone: str) -> None:
    for source, directory in [("ucit", "UCIT"), ("mllm_dcl", "MLLM-DCL"), ("mllm_acl", "MLLM-ACL")]:
        commands = build_sequence_commands(repo_root / "configs", backbone, "lora_ft", "general",
                                           only_eval=True, task_id=3, source_benchmark=source, num_chunks=2)
        for offset in range(0, len(commands), 4):
            left, right, merge, score = commands[offset:offset + 4]
            stage = Path(score.argv[score.argv.index("--output") + 1]).parent
            assert stage.parent.parent.name == directory
            assert stage.parent.parent.parent.name == "General_Benchmarks"
            shards = [str(stage / f"2_{i}.jsonl") for i in range(2)]
            assert [cmd.argv[cmd.argv.index("--answers-file") + 1] for cmd in (left, right)] == shards
            assert merge.argv[merge.argv.index("--inputs") + 1:merge.argv.index("--output")] == shards
            assert merge.argv[-1] == score.argv[score.argv.index("--result-file") + 1] == str(stage / "merge.jsonl")


def test_general_eval_gpu_mapping_and_parallel_chunks(repo_root: Path) -> None:
    two_gpu = build_sequence_commands(
        repo_root / "configs", "llava", "lora_ft", "general",
        only_eval=True, gpus="2,3", source_benchmark="ucit",
    )
    assert len(two_gpu) == 16
    pope = [c for c in two_gpu if c.metadata["general_benchmark"] == "pope"]
    assert [c.env["CUDA_VISIBLE_DEVICES"] for c in pope[:2]] == ["2", "3"]
    assert pope[0].metadata["parallel_group"] == pope[1].metadata["parallel_group"]
    assert pope[0].metadata["parallel_total"] == 2

    four_gpu = build_sequence_commands(
        repo_root / "configs", "llava", "lora_ft", "general",
        only_eval=True, gpus="0,1,2,3", source_benchmark="mllm_dcl",
    )
    assert len(four_gpu) == 24
    pope4 = [c for c in four_gpu if c.metadata["general_benchmark"] == "pope"]
    assert [c.env["CUDA_VISIBLE_DEVICES"] for c in pope4[:4]] == ["0", "1", "2", "3"]
    assert all(c.metadata["parallel_total"] == 4 for c in pope4[:4])
    assert pope4[0].argv[pope4[0].argv.index("--num-chunks") + 1] == "4"

    serial_multi_chunk = build_sequence_commands(
        repo_root / "configs", "llava", "lora_ft", "general",
        only_eval=True, gpus="2", num_chunks=2, source_benchmark="ucit",
    )
    pope_serial = [c for c in serial_multi_chunk if c.metadata["general_benchmark"] == "pope"]
    assert [c.env["CUDA_VISIBLE_DEVICES"] for c in pope_serial[:2]] == ["2", "2"]
    assert all("parallel_group" not in c.metadata for c in pope_serial[:2])


def test_general_eval_mrlora_explicit_model_path_falls_back_to_single_checkpoint(
    repo_root: Path, tmp_path: Path
) -> None:
    path_config = tmp_path / "paths.yaml"
    path_config.write_text("model_root: models\ndata_root: data\nckpt_root: ckpts\n", encoding="utf-8")
    paths = PathResolver.from_file(path_config, repo_root=repo_root)
    commands = build_sequence_commands(
        repo_root / "configs", "llava", "mrlora", "general",
        only_eval=True, model_path="${ckpt_root}/custom_expert", paths=paths, source_benchmark="ucit",
    )
    infer = [c for c in commands if "--answers-file" in c.argv]
    assert len(infer) == 8
    assert all(c.argv[3] != "mcitlib.methods._mrlora.eval_runners.general_routed" for c in infer)
    assert all(c.argv[c.argv.index("--model-path") + 1] == str(repo_root / "ckpts/custom_expert") for c in infer)


def test_general_mrlora_select_expert_mappings_and_fallbacks() -> None:
    from mcitlib.methods._mrlora.prompts import select_general_expert

    assert select_general_expert("ucit", "A", [1, 2, 3, 4, 5, 6]) == (1, "A", None)
    assert select_general_expert("ucit", "f.", [1, 2, 3, 4, 5, 6]) == (6, "F", None)
    assert select_general_expert("mllm_dcl", "A", [1, 2, 3, 4, 5]) == (5, "A", None)
    assert select_general_expert("mllm_dcl", "B", [1, 2, 3, 4, 5]) == (4, "B", None)
    assert select_general_expert("mllm_dcl", "C", [1, 2, 3, 4, 5]) == (2, "C", None)
    assert select_general_expert("mllm_dcl", "D", [1, 2, 3, 4, 5]) == (3, "D", None)
    assert select_general_expert("mllm_dcl", "E", [1, 2, 3, 4, 5]) == (1, "E", None)
    assert select_general_expert("mllm_dcl", "F", [1, 2, 3, 4, 5]) == (1, "F", None)
    assert select_general_expert("mllm_acl", "B) counting", [1, 2, 3, 4]) == (3, "B", None)
    assert select_general_expert("mllm_acl", "C", [1, 2, 3, 4]) == (2, "C", None)
    assert select_general_expert("mllm_dcl", "A", [1, 2, 3]) == (3, "A", "unavailable_expert")
    assert select_general_expert("ucit", "Apple pie", [1, 2, 3, 4, 5, 6]) == (6, None, "unparsed_router_output")
    assert select_general_expert("ucit", "   ", [1, 2, 3, 4, 5, 6]) == (6, None, "empty_output")
