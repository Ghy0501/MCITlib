# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 MCITlib authors
"""Octopus command, prerequisite and budget coverage across LLaVA and InternVL."""
from __future__ import annotations

import json

import pytest

from mcitlib.dataflow import find_gaps
from mcitlib.paths import PathResolver
from mcitlib.registry import benchmark_supported, compatibility
from mcitlib.runner import build_sequence_commands
from mcitlib.validation.batch import worker_commands


def value(command, flag):
    assert command.argv.count(flag) == 1
    return command.argv[command.argv.index(flag) + 1]


@pytest.mark.parametrize('benchmark,tasks', [('ucit', 6), ('mllm_dcl', 5), ('mllm_acl', 4)])
def test_octopus_sequence_and_sample_budget(repo_root, benchmark, tasks):
    paths = PathResolver.from_file(repo_root / 'configs/paths.example.yaml', repo_root=repo_root)
    commands = build_sequence_commands(repo_root / 'configs', 'llava', 'octopus', benchmark,
                                       paths=paths, gpus='4,5', master_port=29678)
    stage1 = [c for c in commands if c.metadata.get('octopus_stage') == 'stage1']
    stage2 = [c for c in commands if c.metadata.get('octopus_stage') == 'stage2']
    gpwc = [c for c in commands if c.metadata.get('octopus_stage') == 'gpwc']
    assert len(stage1) == tasks and len(stage2) == len(gpwc) == tasks - 1
    assert value(stage1[0], '--freeze_mm_mlp_adapter') == 'True'
    assert value(stage1[1], '--previous_task_model_path') == value(stage1[0], '--output_dir')
    assert value(stage2[0], '--previous_task_model_path') == value(stage1[1], '--output_dir')
    assert value(stage1[0], '--learning_rate') == value(stage2[0], '--learning_rate') == '0.0002'
    expected_epochs = (
        ['1'] * 6 if benchmark == 'ucit' else ['1', '3', '1', '2', '1'] if benchmark == 'mllm_dcl' else ['3', '1', '1', '3']
    )
    assert [value(c, '--num_train_epochs') for c in stage1] == expected_epochs
    assert all(value(c, '--num_train_epochs') == '1' and value(c, '--learning_rate') == '0.0002' for c in stage2)
    assert all(value(c, '--samples') == '256' and value(c, '--logical-batch') == '16' for c in gpwc)
    assert gpwc[0].env['CUDA_VISIBLE_DEVICES'] == '4'
    assert gpwc[1].argv.count('--history') == 2
    samples = [c for c in commands if c.metadata.get('octopus_stage') == 'sample']
    expected_counts = (
        ['9600', '9600', '9600', '16000', '3200'] if benchmark == 'ucit' else ['9600'] * (tasks - 1)
    )
    assert [value(c, '--count') for c in samples] == expected_counts
    assert not find_gaps(commands, (str(paths.paths.model_root), str(paths.paths.data_root)),
                         internal_roots=(str(paths.paths.ckpt_root), str(paths.results_root)))
    sampled = worker_commands(repo_root, paths, 'octopus', benchmark, '4,5', 29678)
    aliased = worker_commands(repo_root, paths, 'Octopus', benchmark, '4,5', 29678)
    assert [c.argv for c in sampled] == [c.argv for c in aliased]
    for c in sampled:
        if c.metadata.get('octopus_stage') == 'stage1':
            assert value(c, '--learning_rate') == '0.0002'
            assert value(c, '--num_train_epochs') == '1'
            assert int(value(c, '--per_device_train_batch_size')) * 2 * int(value(c, '--gradient_accumulation_steps')) == 64
        if c.metadata.get('octopus_stage') == 'stage2':
            assert value(c, '--learning_rate') == '0.0002'
            assert value(c, '--num_train_epochs') == '1'
        if c.metadata.get('octopus_stage') == 'gpwc':
            assert value(c, '--samples') == '256' and value(c, '--logical-batch') == '16'
            assert c.env['CUDA_VISIBLE_DEVICES'] == '4'
        if c.metadata.get('octopus_stage') == 'sample':
            assert value(c, '--count') == value(next(item for item in samples if item.task_id == c.task_id), '--count')
    assert compatibility('octopus', 'internvl')[0]
    assert benchmark_supported('octopus', 'mllm_acl')
    assert [value(c, '--count') for c in sampled if c.metadata.get('octopus_stage') == 'sample'] == expected_counts


@pytest.mark.parametrize('benchmark,tasks', [('ucit', 6), ('mllm_dcl', 5), ('mllm_acl', 4)])
def test_octopus_internvl_paths_and_sample_budget(repo_root, benchmark, tasks):
    paths = PathResolver.from_file(repo_root / 'configs/paths.example.yaml', repo_root=repo_root)
    commands = build_sequence_commands(repo_root / 'configs', 'internvl', 'octopus', benchmark,
                                       paths=paths, gpus='0,1', master_port=29679)
    stage1 = [c for c in commands if c.metadata.get('octopus_stage') == 'stage1']
    stage2 = [c for c in commands if c.metadata.get('octopus_stage') == 'stage2']
    gpwc = [c for c in commands if c.metadata.get('octopus_stage') == 'gpwc']
    assert len(stage1) == tasks and len(stage2) == len(gpwc) == tasks - 1
    assert all(value(c, '--vision_tower').endswith('/InternViT-6B-224px') for c in stage1)
    assert all(value(c, '--vision-tower').endswith('/InternViT-6B-224px') for c in gpwc)
    assert all(value(c, '--output_dir').endswith(f'Task{c.task_id}_internvl_lora') for c in stage1 + stage2)
    history = json.loads(stage2[-1].env['MCITLIB_OCTOPUS_HISTORY'])
    assert history == [str(paths.paths.ckpt_root / 'MCITlib' / ('UCIT' if benchmark == 'ucit' else 'MLLM-DCL' if benchmark == 'mllm_dcl' else 'MLLM-ACL') / 'InternVL/Octopus/Stage2' / f'Task{i}_internvl_lora') for i in range(1, tasks)]
    assert not find_gaps(commands, (str(paths.paths.model_root), str(paths.paths.data_root)),
                         internal_roots=(str(paths.paths.ckpt_root), str(paths.results_root)))
    if benchmark in {'ucit', 'mllm_dcl'}:
        sampled = build_sequence_commands(repo_root / 'configs', 'internvl', 'octopus', benchmark,
                                          paths=paths, validation_fixes=True,
                                          execution_profile='four_gpu_validation', gpus='0,1,2,3', master_port=29680)
        sampled_s2 = [c for c in sampled if c.metadata.get('octopus_stage') == 'stage2']
        assert sampled_s2 and all(c.metadata['auxiliary_training_profile']['role'] == 'auxiliary_preserved' for c in sampled_s2)
        assert all(value(c, '--learning_rate') == '0.0002' and value(c, '--num_train_epochs') == '1' for c in sampled_s2)


def test_octopus_resolves_each_embedded_history_path(repo_root, monkeypatch):
    paths = PathResolver.from_file(repo_root / 'configs/paths.example.yaml', repo_root=repo_root)
    original = paths.resolve_templates
    def resolve(value, benchmark=None):
        resolved = original(value, benchmark)
        # Simulate a downstream resolver rewriting a whole checkpoint path.
        return '/translated/' + resolved.lstrip('/') if resolved.startswith(str(paths.paths.ckpt_root)) else resolved
    monkeypatch.setattr(paths, 'resolve_templates', resolve)
    commands = build_sequence_commands(repo_root / 'configs', 'llava', 'octopus', 'ucit',
                                       paths=paths, task_id=2, gpus='4,5')
    stage2 = next(c for c in commands if c.metadata.get('octopus_stage') == 'stage2')
    history = json.loads(stage2.env['MCITLIB_OCTOPUS_HISTORY'])
    assert len(history) == 1 and history[0].startswith('/translated/')
    assert history[0] in stage2.metadata['octopus_inputs']
