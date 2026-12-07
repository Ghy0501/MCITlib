# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Flexible GPU count scaling, device pinning, and port assignment."""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from .config.schema import Command

DEFAULT_PORT = "9001"
FOUR_GPU_VALIDATION = "four_gpu_validation"


def parse_gpus(spec: str | None) -> list[str] | None:
    if not spec:
        return None
    ids = [item.strip() for item in spec.split(",") if item.strip()]
    if not ids or any(not item.isdigit() for item in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"--gpus must be distinct comma-separated GPU ids, got {spec!r}")
    return ids


def _flag_value(argv: list[str], flag: str) -> str:
    if argv.count(flag) != 1 or argv.index(flag) + 1 >= len(argv):
        raise ValueError(f"expected exactly one {flag}: {argv}")
    return argv[argv.index(flag) + 1]


def _set_flag(argv: list[str], flag: str, value: str) -> None:
    _flag_value(argv, flag)
    argv[argv.index(flag) + 1] = value


def scale_batch(old_world: int, batch: int, accumulation: int, new_world: int) -> tuple[int, int]:
    """Preserve ``old_world * batch * accumulation`` across ``new_world`` workers."""
    if min(old_world, batch, accumulation, new_world) < 1:
        raise ValueError("training world size, batch size and gradient accumulation must be positive")
    if new_world == old_world:
        return batch, accumulation
    effective = old_world * batch * accumulation
    if effective % new_world != 0:
        raise ValueError(
            f"cannot preserve effective batch size {effective} with {new_world} GPUs "
            f"(config uses {old_world} GPUs x batch {batch} x grad_accum {accumulation}); "
            f"choose a GPU count dividing {effective}"
        )
    if effective % (new_world * batch) == 0:
        return batch, effective // (new_world * batch)
    if effective % (new_world * accumulation) == 0 and effective // (new_world * accumulation) <= batch:
        return effective // (new_world * accumulation), accumulation
    per_gpu = effective // new_world
    for candidate in range(min(batch, per_gpu), 0, -1):
        if per_gpu % candidate == 0:
            return candidate, per_gpu // candidate
    raise ValueError(f"cannot preserve effective batch size {effective} with {new_world} GPUs")


def _rescale_training(command: Command, gpu_ids: list[str], *, set_visible_env: bool = False) -> int:
    argv = command.argv
    include = _flag_value(argv, "--include")
    try:
        host, original = include.split(":", 1)
        old_world = len(original.split(","))
        batch = int(_flag_value(argv, "--per_device_train_batch_size"))
        accumulation = int(_flag_value(argv, "--gradient_accumulation_steps"))
    except (TypeError, ValueError) as error:
        raise ValueError(f"cannot determine training world size and effective batch: {include}") from error
    new_world = len(gpu_ids)
    effective = old_world * batch * accumulation
    new_batch, new_accumulation = scale_batch(old_world, batch, accumulation, new_world)
    _set_flag(argv, "--include", f"{host}:{','.join(gpu_ids)}")
    _set_flag(argv, "--per_device_train_batch_size", str(new_batch))
    _set_flag(argv, "--gradient_accumulation_steps", str(new_accumulation))
    if set_visible_env:
        command.env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
    command.metadata["effective_batch"] = effective
    return effective


def _chunk_signature(command: Command) -> tuple:
    argv = list(command.argv)
    for flag in ("--chunk-idx", "--num-chunks", "--answers-file"):
        if flag in argv:
            argv[argv.index(flag) + 1] = "<chunk>"
    env = tuple(sorted((key, value) for key, value in command.env.items() if key != "CUDA_VISIBLE_DEVICES"))
    return command.kind, command.task_id, command.sequence, tuple(argv), env


def _chunk_file(path: str, old_total: int, old_index: int, new_total: int, new_index: int) -> str:
    old = Path(path)
    if old.name != f"{old_total}_{old_index}.jsonl":
        raise ValueError(f"cannot resize non-standard chunk output: {path}")
    return str(old.with_name(f"{new_total}_{new_index}.jsonl"))


def _resize_chunk_group(
    group: list[Command], chunks: int, *, profile_id: str | None = None,
) -> list[Command]:
    command = group[0]
    old_total = int(_flag_value(command.argv, "--num-chunks"))
    if (
        old_total < 1
        or len(group) != old_total
        or any(_chunk_signature(item) != _chunk_signature(command) for item in group)
        or {int(_flag_value(item.argv, "--chunk-idx")) for item in group} != set(range(old_total))
    ):
        raise ValueError(f"cannot safely resize incomplete or inconsistent chunk group for task {command.task_id}")
    if "--answers-file" not in command.argv:
        raise ValueError(f"unknown chunked command without --answers-file: {command.argv}")
    indexed = {int(_flag_value(item.argv, "--chunk-idx")): item for item in group}
    first_order = command.metadata.get("order", -1)
    last_order = group[-1].metadata.get("order", first_order + 1)
    if last_order <= first_order:
        raise ValueError("chunk records must have increasing order")
    resized: list[Command] = []
    for index in range(chunks):
        source_index = index % old_total
        new = deepcopy(indexed[source_index])
        old_answer = _flag_value(new.argv, "--answers-file")
        _set_flag(new.argv, "--num-chunks", str(chunks))
        _set_flag(new.argv, "--chunk-idx", str(index))
        _set_flag(new.argv, "--answers-file", _chunk_file(old_answer, old_total, source_index, chunks, index))
        new.metadata["order"] = first_order + (last_order - first_order) * index / chunks
        if profile_id is not None:
            new.metadata["execution_profile"] = profile_id
        resized.append(new)
    return resized


def _command_world_size(command: Command, default_world: int = 1) -> int:
    argv = command.argv
    if "--include" in argv and argv.index("--include") + 1 < len(argv):
        include = argv[argv.index("--include") + 1]
        if ":" in include:
            return len(include.split(":", 1)[1].split(","))
    visible = command.env.get("CUDA_VISIBLE_DEVICES")
    if visible:
        return len([item for item in visible.split(",") if item.strip()])
    return default_world


def apply_per_device_batch_size(
    commands: list[Command],
    per_device_batch_size: int,
    *,
    default_world: int = 1,
) -> list[Command]:
    """Override per-GPU training micro-batch size while keeping global batch size fixed."""
    if isinstance(per_device_batch_size, bool) or not isinstance(per_device_batch_size, int) or per_device_batch_size < 1:
        raise ValueError(f"--per-device-batch-size must be a positive integer, got {per_device_batch_size!r}")
    updated: list[Command] = []
    for original in commands:
        command = deepcopy(original)
        argv = command.argv
        if (
            command.kind == "train"
            and "--per_device_train_batch_size" in argv
            and "--gradient_accumulation_steps" in argv
        ):
            world = _command_world_size(command, default_world=default_world)
            old_batch = int(_flag_value(argv, "--per_device_train_batch_size"))
            old_acc = int(_flag_value(argv, "--gradient_accumulation_steps"))
            effective = world * old_batch * old_acc
            step_batch = world * per_device_batch_size
            if effective % step_batch != 0:
                raise ValueError(
                    f"per-device batch size {per_device_batch_size} across {world} GPU(s) "
                    f"(step batch {step_batch}) does not divide effective batch size {effective}"
                )
            _set_flag(argv, "--per_device_train_batch_size", str(per_device_batch_size))
            _set_flag(argv, "--gradient_accumulation_steps", str(effective // step_batch))
            command.metadata["effective_batch"] = effective
        updated.append(command)
    return updated


def effective_gradient_checkpointing(method: str | None, requested: bool | None) -> bool | None:
    """SMoLoRA keeps expert activations checkpointed on every benchmark."""
    return True if method == "smolora" else requested


def apply_gradient_checkpointing(commands: list[Command], enabled: bool | None, *, method: str | None = None) -> list[Command]:
    """Apply the method policy and optional override to training commands."""
    enabled = effective_gradient_checkpointing(method, enabled)
    if enabled is None:
        return commands
    value = "True" if enabled else "False"
    updated: list[Command] = []
    for original in commands:
        command = deepcopy(original)
        if command.kind == "train" and "--gradient_checkpointing" in command.argv:
            _set_flag(command.argv, "--gradient_checkpointing", value)
        updated.append(command)
    return updated


def scale_commands_for_gpus(commands: list[Command], gpu_ids: list[str]) -> list[Command]:
    """Adapt training world size and evaluation chunk counts to ``gpu_ids``."""
    if not gpu_ids:
        return commands
    target_world = len(gpu_ids)
    result: list[Command] = []
    ordered = sorted(commands, key=lambda c: (c.task_id or 0, c.metadata.get("order", -1)))
    position = 0
    while position < len(ordered):
        command = ordered[position]
        argv = command.argv
        if command.kind == "train" and "--include" in argv:
            _rescale_training(command, gpu_ids, set_visible_env=False)
        if command.kind == "extra" and "mcitlib.methods._keeplora.extract_gradients" in argv:
            command.metadata["gradient_preparation_shards"] = 2
            result.append(command)
            position += 1
            continue
        if "--num-chunks" in argv and "--chunk-idx" in argv and "--answers-file" in argv:
            old_total = int(_flag_value(argv, "--num-chunks"))
            group = ordered[position:position + old_total]
            if old_total != target_world:
                result.extend(_resize_chunk_group(group, target_world))
                position += old_total
                continue
        result.append(command)
        position += 1
    return result


_SINGLE_GPU_AUX_MARKERS = (
    "mcitlib.methods._keeplora.extract_weights",
    "mcitlib.methods._keeplora.extract_gradients",
    "mcitlib.methods._sefe.key_elements",
    "mcitlib.methods._sefe.merge_lora",
    "mcitlib.methods._octopus.gpwc",
)


def apply_gpu_assignment(commands: list[Command], gpus: str | None, master_port: int | None) -> None:
    """Mutate ``commands``: swap GPU ids/port, pin every evaluation chunk and GPU aux step."""
    ids = parse_gpus(gpus)
    for command in commands:
        argv = command.argv
        if command.kind == "train" and "--include" in argv:
            index = argv.index("--include") + 1
            host, listed = argv[index].split(":", 1)
            needed = len(listed.split(","))
            if ids is not None:
                if len(ids) != needed:
                    raise ValueError(
                        f"this configuration trains on {needed} GPUs; "
                        f"--gpus lists {len(ids)}: {','.join(ids)}"
                    )
                argv[index] = f"{host}:{','.join(ids)}"
            if master_port is not None and "--master_port" in argv:
                argv[argv.index("--master_port") + 1] = str(master_port)
        elif ids is not None and not ("--chunk-idx" in argv and "--num-chunks" in argv):
            if command.kind == "extra" or any(marker in argv for marker in _SINGLE_GPU_AUX_MARKERS):
                recorded = command.env.get("CUDA_VISIBLE_DEVICES")
                recorded_count = (
                    len([item for item in recorded.split(",") if item.strip()])
                    if recorded
                    else 1
                )
                if recorded_count > 1:
                    command.env["CUDA_VISIBLE_DEVICES"] = ",".join(ids[: min(recorded_count, len(ids))])
                else:
                    command.env["CUDA_VISIBLE_DEVICES"] = ids[0]
            elif "CUDA_VISIBLE_DEVICES" in command.env:
                command.env["CUDA_VISIBLE_DEVICES"] = ",".join(ids)
    _pin_evaluation_chunks(commands, ids)


def _pin_evaluation_chunks(commands: list[Command], ids: list[str] | None) -> None:
    chunk_count: dict[tuple, int] = defaultdict(int)
    for command in commands:
        if "--chunk-idx" in command.argv and "--num-chunks" in command.argv:
            chunk_count[(command.task_id, command.sequence)] = max(
                chunk_count[(command.task_id, command.sequence)],
                int(command.argv[command.argv.index("--num-chunks") + 1]),
            )
    for command in commands:
        argv = command.argv
        if "--chunk-idx" not in argv or "--num-chunks" not in argv:
            continue
        index = int(argv[argv.index("--chunk-idx") + 1])
        total = int(argv[argv.index("--num-chunks") + 1])
        single_gpu_serial = (
            ids is not None
            and len(ids) == 1
            and (
                command.env.get("MCITLIB_METHOD") == "dgg"
                or "mcitlib.methods._keeplora.extract_gradients" in argv
            )
        )
        if ids is not None and len(ids) < total and not single_gpu_serial:
            raise ValueError(f"evaluation uses {total} chunks (one GPU each) but --gpus lists {len(ids)}")
        recorded = command.env.get("CUDA_VISIBLE_DEVICES")
        if ids is not None:
            command.env["CUDA_VISIBLE_DEVICES"] = ids[0] if single_gpu_serial else ids[index]
        elif recorded is None:
            command.env["CUDA_VISIBLE_DEVICES"] = str(index)
        if not single_gpu_serial:
            command.metadata["parallel_group"] = (
                f"{command.sequence}:{command.task_id}:{command.argv[command.argv.index('--answers-file') + 1].rsplit('/', 1)[0]}"
                if "--answers-file" in argv else f"{command.sequence}:{command.task_id}"
            )
            command.metadata["parallel_total"] = total


def execution_profile(config_root, name: str | None, gpus: str | None) -> dict | None:
    """Load an explicit execution profile; unprofiled runs scale directly from --gpus."""
    if name is None:
        return None
    if name != FOUR_GPU_VALIDATION:
        raise ValueError(f"unknown execution profile: {name}")
    from .config.loader import read_yaml

    profile = read_yaml(Path(config_root) / "execution" / f"{name}.yaml")
    expected_ids = ["0", "1", "2", "3"]
    if (
        profile.get("id") != name
        or profile.get("gpu_ids") != expected_ids
        or profile.get("train_world_size") != 4
        or profile.get("evaluation_chunks") != 4
        or profile.get("batch_policy") != "preserve_effective_batch"
    ):
        raise ValueError(f"invalid execution profile {name}: expected four GPUs 0,1,2,3 and preserved effective batch")
    selected = parse_gpus(gpus)
    if selected is not None and selected != expected_ids:
        raise ValueError(f"execution profile {name} requires --gpus 0,1,2,3")
    return profile


def apply_execution_profile(commands: list[Command], profile: dict) -> list[Command]:
    """Expand ordered 2-way records to 4-way plans before GPU pinning and merging."""
    chunks = profile["evaluation_chunks"]
    result: list[Command] = []
    commands = sorted(commands, key=lambda c: (c.task_id or 0, c.metadata.get("order", -1)))
    position = 0
    while position < len(commands):
        command = commands[position]
        argv = command.argv
        if command.kind == "train":
            _rescale_training(command, profile["gpu_ids"], set_visible_env=True)
            command.metadata["execution_profile"] = profile["id"]
        if command.kind == "extra" and "mcitlib.methods._keeplora.extract_gradients" in argv:
            command.metadata["execution_profile"] = profile["id"]
            command.metadata["gradient_preparation_shards"] = 2
            result.append(command)
            position += 1
            continue
        if "--num-chunks" in argv and "--chunk-idx" in argv:
            old_total = int(_flag_value(argv, "--num-chunks"))
            if old_total != 2:
                raise ValueError(f"cannot safely expand incomplete or inconsistent chunk group for task {command.task_id}")
            group = commands[position:position + old_total]
            result.extend(_resize_chunk_group(group, chunks, profile_id=profile["id"]))
            position += old_total
            continue
        result.append(command)
        position += 1
    return result


def require_discovered_chunks(
    commands: list[Command], expected_chunks: int = 4, *, profile_name: str | None = None,
) -> None:
    """Require dependency-only chunk discovery to match the active GPU chunk count."""
    for command in commands:
        if command.metadata.get("merge_chunks") and "--discover" in command.argv:
            command.argv[2:4] = ["mcitlib.gpus", "merge-expected-chunks"]
            if expected_chunks != 4:
                command.argv.extend(["--expected-chunks", str(expected_chunks)])
            if profile_name is not None:
                command.metadata["execution_profile"] = profile_name


def require_four_discovered_chunks(commands: list[Command]) -> None:
    """A dependency-only merge must not accept stale two-way outputs."""
    require_discovered_chunks(commands, expected_chunks=4, profile_name=FOUR_GPU_VALIDATION)


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Helpers for multi-GPU chunk merging")
    sub = parser.add_subparsers(dest="operation", required=True)
    discover = sub.add_parser("merge-expected-chunks", help="merge a complete chunk set matching --expected-chunks")
    discover.add_argument("--discover", required=True)
    discover.add_argument("--output", required=True)
    discover.add_argument("--expected-chunks", type=int, default=4)
    args = parser.parse_args(argv)
    try:
        if args.operation == "merge-expected-chunks":
            from .eval.chunks import discover_chunks, merge_chunks

            inputs = discover_chunks(args.discover)
            if len(inputs) != args.expected_chunks:
                raise ValueError(
                    f"expected {args.expected_chunks} chunks in {args.discover}, found {len(inputs)}"
                )
            merge_chunks(args.output, inputs)
    except (OSError, ValueError, KeyError, ImportError) as error:
        print(f"mcitlib.gpus: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
