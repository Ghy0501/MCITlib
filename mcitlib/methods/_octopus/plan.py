# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 MCITlib authors
"""Build Octopus stages from a resolved MCITlib task command."""
from __future__ import annotations

import copy
import json
from pathlib import Path, PurePosixPath

from ...config.schema import Command

# Image benchmark reference: 64 examples / (4 workers * microbatch 4).
# Keep this independent of the launch topology and the video profile.
IMAGE_REFERENCE_ACCUMULATION = 4


def _value(argv, flag):
    if argv.count(flag) != 1:
        raise ValueError(f'Octopus needs exactly one {flag}')
    return argv[argv.index(flag) + 1]


def _set(argv, flag, value):
    if flag in argv:
        if argv.count(flag) != 1:
            raise ValueError(f'duplicate {flag}')
        argv[argv.index(flag) + 1] = str(value)
    else:
        argv.extend([flag, str(value)])


def task_paths(stage2_output, task, aux_root=None):
    token = '/Stage2/'
    if stage2_output.count(token) != 1:
        raise ValueError('Octopus checkpoint must be under Stage2')
    stage1 = stage2_output.replace(token, '/Stage1/')
    parent = PurePosixPath(stage2_output).parent
    name = PurePosixPath(stage2_output).name
    prefix = f'Task{task}_'
    if not name.startswith(prefix):
        raise ValueError(f'Octopus checkpoint name must start with {prefix}: {name}')
    suffix = name[len(prefix):]
    history = [str(parent / f'Task{i}_{suffix}') for i in range(1, task)]
    if aux_root is not None:
        if not isinstance(aux_root, str) or not aux_root.strip() or '..' in PurePosixPath(aux_root).parts:
            raise ValueError('Octopus auxiliary root must be a nonempty path without parent traversal')
        auxiliary = PurePosixPath(aux_root)
    else:
        auxiliary = parent
    return stage1, history, str(auxiliary / f'task{task}_stage2_data.json'), str(auxiliary / f'task{task}_gpwc.pt')


def reuse_stage_one(commands: list[Command], original: Path, destination: Path) -> list[Command]:
    """Use validated first-stage boundaries as read-only inputs to a new image Stage2 chain."""
    from .state import digest

    original, destination = original.expanduser().resolve(), destination.resolve()
    if original.is_relative_to(destination) or destination.is_relative_to(original):
        raise ValueError("use disjoint original and new Octopus checkpoint roots")
    sources = {}
    for command in commands:
        if command.metadata.get("octopus_stage") != "stage1":
            continue
        planned = Path(_value(command.argv, "--output_dir"))
        source = original / planned.relative_to(destination)
        for filename in ("adapter_config.json", "adapter_model.bin", "non_lora_trainables.bin",
                         "config.json", "trainer_state.json"):
            if not (source / filename).is_file() or not (source / filename).stat().st_size:
                raise FileNotFoundError(source / filename)
        state = json.loads((source / "trainer_state.json").read_text())
        config = json.loads((source / "adapter_config.json").read_text())
        if not state.get("global_step") or state["global_step"] != state.get("max_steps"):
            raise ValueError(f"incomplete Octopus Stage1 training: {source}")
        if (config.get("peft_type") != "LORA" or config.get("r") != int(_value(command.argv, "--lora_r"))
                or config.get("lora_alpha") != int(_value(command.argv, "--lora_alpha"))):
            raise ValueError(f"incompatible Octopus Stage1 adapter: {source}")
        sources[command.task_id] = (str(planned), str(source), {
            name: digest(source / name) for name in ("adapter_model.bin", "non_lora_trainables.bin")
        })
    if not sources:
        raise ValueError("--octopus-stage1-root requires image Octopus training")
    retained = []
    for command in commands:
        stage = command.metadata.get("octopus_stage")
        if stage == "stage1":
            continue
        if stage in {"copy", "stage2"}:
            planned, source, hashes = sources[command.task_id]
            flag = "--input" if stage == "copy" else "--previous_task_model_path"
            if _value(command.argv, flag) != planned:
                raise ValueError("Octopus Stage1 input mismatch")
            _set(command.argv, flag, source)
            command.metadata["octopus_inputs"] = [
                source if path == planned else path for path in command.metadata["octopus_inputs"]
            ]
            command.metadata["stage1_sha256"] = hashes
        if stage in {"copy", "stage2", "sample", "gpwc"}:
            flag = "--output_dir" if stage in {"copy", "stage2"} else "--output"
            if Path(_value(command.argv, flag)).resolve().is_relative_to(original):
                raise ValueError("Octopus outputs must be outside the original checkpoint root")
        retained.append(command)
    return retained


def train_stages(train: Command, config: dict, task: int) -> list[Command]:
    """Build stage 1, preparation/GPWC, stage 2 and temporary cleanup."""
    output = _value(train.argv, '--output_dir')
    stage1, history, sample, gpwc = task_paths(output, task, config.get('octopus_aux_root'))
    source = _value(train.argv, '--data_path')
    folder = _value(train.argv, '--image_folder')
    model = _value(train.argv, '--model_name_or_path')
    vision = _value(train.argv, '--vision_tower')
    order = train.metadata['order']
    _set(train.argv, '--output_dir', stage1)
    train.env['MCITLIB_OCTOPUS_STAGE'] = '1'
    train.metadata['octopus_stage'] = 'stage1'
    commands = [train]
    if task == 1:
        commands.append(Command(argv=['python', '-m', 'mcitlib.methods._octopus.workflow', 'copy-first',
                                      '--input', stage1, '--output_dir', output], kind='extra', task_id=task,
                                metadata={'order': order + .1, 'octopus_inputs': [stage1], 'octopus_stage': 'copy'}))
        return commands
    samples = int(config['octopus_stage2_samples'])
    if samples < 1 or not history:
        raise ValueError('Octopus stage 2 requires history and a positive sample count')
    commands.append(Command(argv=['python', '-m', 'mcitlib.methods._octopus.workflow', 'sample',
                                  '--data_path', source, '--count', str(samples), '--output', sample],
                            kind='extra', task_id=task, metadata={'order': order + .1, 'octopus_stage': 'sample'}))
    argv = ['python', '-m', 'mcitlib.methods._octopus.gpwc', '--model-base', model, '--vision-tower', vision,
            '--data_path', source, '--image_folder', folder, '--samples', '256', '--logical-batch', '16',
            '--microbatch', '1', '--output', gpwc]
    for path in history:
        argv.extend(['--history', path])
    commands.append(Command(argv=argv, kind='extra', task_id=task,
                            metadata={'order': order + .2, 'octopus_stage': 'gpwc', 'octopus_inputs': history}))
    second = copy.deepcopy(train)
    second.argv = list(train.argv)
    _set(second.argv, '--output_dir', output)
    _set(second.argv, '--previous_task_model_path', stage1)
    _set(second.argv, '--data_path', sample)
    # Stage 2 has its own method budget even when the main-stage benchmark
    # uses task-specific full-data epoch compensation.
    _set(second.argv, '--num_train_epochs', config['octopus_stage2_epochs'])
    _set(second.argv, '--learning_rate', config['octopus_stage2_lr'])
    second.env.update(MCITLIB_OCTOPUS_STAGE='2', MCITLIB_OCTOPUS_HISTORY=json.dumps(history),
                      MCITLIB_OCTOPUS_REFERENCE_ACCUMULATION=str(IMAGE_REFERENCE_ACCUMULATION),
                      MCITLIB_OCTOPUS_GPWC=gpwc, MCITLIB_OCTOPUS_LAMBDA1=str(config['octopus_lambda_1']),
                      MCITLIB_OCTOPUS_LAMBDA2=str(config['octopus_lambda_2']))
    second.metadata.update(order=order + .3, octopus_stage='stage2', octopus_inputs=[stage1, sample, gpwc, *history])
    commands.append(second)
    commands.append(Command(argv=['python', '-m', 'mcitlib.methods._octopus.workflow', 'cleanup', '--input', gpwc,
                                  '--checkpoint', output, '--receipt', gpwc + '.receipt.json'],
                            kind='extra', task_id=task,
                            metadata={'order': 1000000, 'octopus_inputs': [gpwc, output], 'octopus_stage': 'cleanup'}))
    return commands
