# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 MCITlib authors
"""Full-data and sample-budget command coverage for SAME and SiGMA across backbones."""
from __future__ import annotations

import pytest

from mcitlib.config.cli import expand_task
from mcitlib.paths import PathResolver
from mcitlib.registry import benchmark_supported, compatibility
from mcitlib.runner import build_sequence_commands
from mcitlib.validation.batch import worker_commands


def option(argv, flag):
    assert argv.count(flag) == 1
    return argv[argv.index(flag) + 1]


@pytest.mark.parametrize('method', ['same', 'sigma'])
@pytest.mark.parametrize('backbone', ['llava', 'internvl'])
@pytest.mark.parametrize('benchmark,total', [('ucit', 6), ('mllm_dcl', 5), ('mllm_acl', 4)])
def test_full_commands_and_sample_budget(repo_root, method, backbone, benchmark, total):
    root = repo_root / 'configs'
    expected_suffix = '_internvl_lora' if backbone == 'internvl' else '_llava_lora'
    for task in range(1, total + 1):
        spec = expand_task(root, method, benchmark, task, backbone=backbone)
        argv = spec['train_command']['argv']
        assert int(option(argv, '--cur_task')) == task - 1
        assert int(option(argv, '--expert_num')) == total
        expected_lr = '0.0002'
        assert float(option(argv, '--learning_rate')) == float(expected_lr)
        if method == 'same':
            assert option(argv, '--freeze_mm_mlp_adapter') == 'True'
            if backbone == 'internvl':
                assert option(argv, '--text_tower').endswith('/clip-vit-large-patch14-336')
                assert option(argv, '--vision_tower').endswith('/InternViT-6B-224px')
            else:
                assert option(argv, '--text_tower') == option(argv, '--vision_tower')
        else:
            assert '--freeze_mm_mlp_adapter' not in argv
        assert option(argv, '--output_dir').endswith(f'Task{task}{expected_suffix}')
        if task > 1:
            assert f'Task{task - 1}{expected_suffix}' in option(argv, '--previous_task_model_path')
    resolver = PathResolver.from_file(repo_root / 'configs/paths.example.yaml', repo_root=repo_root)
    if backbone == 'llava':
        commands = worker_commands(repo_root, resolver, method, benchmark, '4,5', 29671)
        trains = [command for command in commands if command.kind == 'train']
        assert len(trains) == total
        for train in trains:
            assert option(train.argv, '--learning_rate') == '0.0002'
            assert option(train.argv, '--num_train_epochs') == '1'
            assert int(option(train.argv, '--per_device_train_batch_size')) * 2 * int(
                option(train.argv, '--gradient_accumulation_steps')) == 64
            assert train.metadata['training_profile']['id'] == 'llava_sample_unified'
    else:
        commands = build_sequence_commands(root, backbone, method, benchmark, paths=resolver, gpus='0,1', master_port=29671)
    if method == 'same':
        evals = [command for command in commands if command.kind == 'eval' and '--model-path' in command.argv]
        assert evals
        for command in evals:
            tower = command.env['MCITLIB_SAME_CLIP_TOWER']
            if backbone == 'internvl':
                assert tower.endswith('/clip-vit-large-patch14-336')
            else:
                assert tower
    assert all(benchmark_supported(method, b) for b in ('ucit', 'mllm_dcl', 'mllm_acl', 'general'))
    assert all(compatibility(method, b)[0] for b in ('llava', 'internvl', 'videollava', 'videollama2'))
