# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""U1/U2: GPU ids and ports are configurable; evaluation chunks run in parallel, one GPU each."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

from mcitlib.config.schema import Command
from mcitlib.gpus import apply_gpu_assignment, parse_gpus
from mcitlib.registry import BENCHMARKS, METHODS
from mcitlib.runner import build_sequence_commands, execute_commands


def _train(commands):
    return [c for c in commands if c.kind == "train"]


def test_training_gpus_port_and_arbitrary_counts_preserve_effective_batch(repo_root: Path) -> None:
    def opt(cmd, flag):
        return cmd.argv[cmd.argv.index(flag) + 1]

    default = build_sequence_commands(repo_root / "configs", "llava", "lora_ft", "ucit", task_id=1)
    d_train = _train(default)[0]
    eff = 2 * int(opt(d_train, "--per_device_train_batch_size")) * int(opt(d_train, "--gradient_accumulation_steps"))

    for gpu_spec in ("0", "4,6", "4,5,6,7", "0,1,2,3,4,5,6,7"):
        world = len(gpu_spec.split(","))
        commands = build_sequence_commands(
            repo_root / "configs", "llava", "lora_ft", "ucit", task_id=1, gpus=gpu_spec, master_port=29501
        )
        for command in _train(commands):
            assert opt(command, "--include") == f"localhost:{gpu_spec}"
            assert opt(command, "--master_port") == "29501"
            actual = world * int(opt(command, "--per_device_train_batch_size")) * int(opt(command, "--gradient_accumulation_steps"))
            assert actual == eff
        chunks = [c for c in commands if "--chunk-idx" in c.argv]
        by_idx = {int(opt(c, "--chunk-idx")): c for c in chunks}
        assert set(by_idx) == set(range(world))
        assert [int(opt(c, "--num-chunks")) for c in chunks] == [world] * world
        assert [by_idx[i].env["CUDA_VISIBLE_DEVICES"] for i in range(world)] == gpu_spec.split(",")
        merge = next(c for c in commands if c.metadata.get("merge_chunks"))
        expected_inputs = [opt(by_idx[i], "--answers-file") for i in range(world)]
        assert merge.argv[merge.argv.index("--inputs") + 1:] == expected_inputs

    # Non-divisible GPU count for effective batch raises a clear error
    with pytest.raises(ValueError, match="cannot preserve effective batch size"):
        build_sequence_commands(repo_root / "configs", "llava", "lora_ft", "ucit", task_id=1, gpus="0,1,2")
    with pytest.raises(ValueError, match="distinct"):
        parse_gpus("1,1")


def test_defaults_match_v3(repo_root: Path) -> None:
    for command in _train(build_sequence_commands(repo_root / "configs", "llava", "lora_ft", "ucit")):
        assert command.argv[command.argv.index("--include") + 1] == "localhost:0,1"
        assert command.argv[command.argv.index("--master_port") + 1] == "9001"


def test_every_evaluation_chunk_is_pinned_to_its_own_gpu(repo_root: Path) -> None:
    for method in METHODS:
        for benchmark in BENCHMARKS:
            if benchmark.id == "general" or (method.supported_benchmarks is not None and benchmark.id not in method.supported_benchmarks):
                continue
            seen: dict[str, set[str]] = {}
            options = {"task_id": 2, "only_eval": True} if method.id == "dgg" else {}
            for command in build_sequence_commands(repo_root / "configs", "llava", method.id, benchmark.id, gpus="2,3", **options):
                if "--chunk-idx" in command.argv:
                    index = int(command.argv[command.argv.index("--chunk-idx") + 1])
                    assert command.env["CUDA_VISIBLE_DEVICES"] == ["2", "3"][index], (method.id, benchmark.id)
                    seen.setdefault(command.metadata["parallel_group"], set()).add(command.env["CUDA_VISIBLE_DEVICES"])
            assert all(devices == {"2", "3"} for devices in seen.values())


def test_default_pinning_reproduces_v3_gpulist(repo_root: Path) -> None:
    chunk_commands = [c for c in build_sequence_commands(repo_root / "configs", "llava", "hide", "ucit") if "--chunk-idx" in c.argv]
    assert chunk_commands
    for command in chunk_commands:
        assert command.env["CUDA_VISIBLE_DEVICES"] == command.argv[command.argv.index("--chunk-idx") + 1]


def test_per_device_batch_size_preserves_global_batch_and_rejects_non_divisor(repo_root: Path) -> None:
    from mcitlib.gpus import apply_per_device_batch_size

    cmds_16 = build_sequence_commands(
        repo_root / "configs", "llava", "lora_ft", "mllm_dcl",
        gpus="0,1,2,3", per_device_batch_size=16,
    )
    trains_16 = [c for c in cmds_16 if c.kind == "train"]
    assert trains_16
    for c in trains_16:
        assert c.argv[c.argv.index("--per_device_train_batch_size") + 1] == "16"
        assert c.argv[c.argv.index("--gradient_accumulation_steps") + 1] == "1"

    cmds_8 = build_sequence_commands(
        repo_root / "configs", "llava", "lora_ft", "mllm_dcl",
        gpus="0,1,2,3", per_device_batch_size=8,
    )
    for c in [item for item in cmds_8 if item.kind == "train"]:
        assert c.argv[c.argv.index("--per_device_train_batch_size") + 1] == "8"
        assert c.argv[c.argv.index("--gradient_accumulation_steps") + 1] == "2"

    with pytest.raises(ValueError, match="does not divide effective batch size 64"):
        build_sequence_commands(
            repo_root / "configs", "llava", "lora_ft", "mllm_dcl",
            gpus="0,1,2,3", per_device_batch_size=32,
        )
    with pytest.raises(ValueError, match="positive integer"):
        apply_per_device_batch_size(trains_16, 0)


def test_too_few_gpus_for_the_chunks_is_an_error() -> None:
    command = Command(argv=["python", "x", "--chunk-idx", "1", "--num-chunks", "2"], kind="eval", task_id=1)
    with pytest.raises(ValueError, match="one GPU each"):
        apply_gpu_assignment([command], "0", None)


def _sleeper(path: Path, seconds: float, name: str, group: str | None, code: int = 0) -> Command:
    script = (
        "import sys,time; from pathlib import Path; p=Path(sys.argv[1]);"
        f"p.joinpath('{name}.start').write_text(str(time.time())); time.sleep({seconds});"
        f"p.joinpath('{name}.end').write_text(str(time.time())); sys.exit({code})"
    )
    metadata = {"parallel_group": group} if group else {}
    return Command(argv=[sys.executable, "-c", script, str(path)], kind="eval", task_id=1, metadata=metadata)


def test_chunks_of_a_group_run_concurrently_and_the_next_step_waits(tmp_path: Path) -> None:
    out = tmp_path / "t"
    out.mkdir()
    commands = [
        _sleeper(out, 1.0, "c0", "g"), _sleeper(out, 1.0, "c1", "g"),
        _sleeper(out, 0.0, "after", None),
    ]
    started = time.time()
    results = execute_commands(commands, tmp_path / "logs/run", repo_root=tmp_path)
    elapsed = time.time() - started
    assert [item["status"] for item in results] == ["completed"] * 3
    assert elapsed < 1.9, f"chunks ran one after the other ({elapsed:.1f}s)"
    start = {name: float((out / f"{name}.start").read_text()) for name in ("c0", "c1", "after")}
    end = {name: float((out / f"{name}.end").read_text()) for name in ("c0", "c1")}
    assert abs(start["c0"] - start["c1"]) < 0.7, "chunks must start together"
    assert start["after"] >= max(end.values()) - 0.05, "the next step must wait for every chunk"


def test_one_failed_chunk_lets_the_others_finish_records_all_and_stops(tmp_path: Path) -> None:
    out = tmp_path / "t"
    out.mkdir()
    commands = [
        _sleeper(out, 0.3, "ok", "g"), _sleeper(out, 0.0, "bad", "g", code=3), _sleeper(out, 0.0, "never", None),
    ]
    with pytest.raises(RuntimeError, match="exit 3"):
        execute_commands(commands, tmp_path / "logs/run", repo_root=tmp_path)
    assert (out / "ok.end").exists(), "the healthy chunk must not be killed half-way"
    assert not (out / "never.start").exists()
    states = sorted(
        __import__("json").loads(path.read_text())["status"] for path in (tmp_path / "logs/run/.mcitlib/steps").glob("*.json")
    )
    assert states == ["completed", "failed"]
    results = execute_commands(
        [commands[0], _sleeper(out, 0.0, "bad", "g"), commands[2]], tmp_path / "logs/run", repo_root=tmp_path, resume=True,
    )
    assert [item["status"] for item in results][0] == "skipped"


def test_apply_gradient_checkpointing_overrides_train_commands_only() -> None:
    from mcitlib.config.schema import Command
    from mcitlib.gpus import apply_gradient_checkpointing

    cmds = [
        Command(
            argv=["deepspeed", "--include", "localhost:0,1", "--module", "mcitlib.backbones.llava.train_entry", "--gradient_checkpointing", "True"],
            cwd="/workspace",
            kind="train",
            task_id=1,
        ),
        Command(
            argv=["python", "-m", "mcitlib.eval.scorer", "--gradient_checkpointing", "True"],
            cwd="/workspace",
            kind="eval",
            task_id=1,
        ),
    ]
    updated = apply_gradient_checkpointing(cmds, False)
    assert updated[0].argv[-1] == "False"
    assert updated[1].argv[-1] == "True"
    assert cmds[0].argv[-1] == "True"
