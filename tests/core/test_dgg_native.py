# SPDX-License-Identifier: Apache-2.0
"""Plan, replay, and state tests for the isolated DGG candidate."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from mcitlib.config.schema import Command
from mcitlib.dataflow import find_gaps
from mcitlib.paths import PathResolver
from mcitlib.registry import compatibility, matrix
from mcitlib.runner import build_sequence_commands
from mcitlib.validation.unified_training import apply_training_profile, load_training_profile

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from mcitlib.methods._dgg.replay import prepare  # noqa: E402


def value(argv, flag):
    return argv[argv.index(flag) + 1]


def resolver(tmp_path, repo_root):
    path = tmp_path / 'paths.yaml'
    path.write_text(yaml.safe_dump({name: str(tmp_path / name) for name in
                                   ('model_root', 'data_root', 'ckpt_root', 'results_root')}))
    return PathResolver.from_file(path, repo_root=repo_root)


@pytest.mark.parametrize('backbone', ['llava', 'internvl'])
@pytest.mark.parametrize('benchmark', ['ucit', 'mllm_dcl', 'mllm_acl'])
def test_dgg_plan_uses_replay_aligned_data_and_never_loads_previous_as_initial_weights(repo_root, tmp_path, backbone, benchmark):
    paths = resolver(tmp_path, repo_root)
    commands = build_sequence_commands(repo_root / 'configs', backbone, 'dgg', benchmark, paths=paths, gpus='0,1')
    trains = [c for c in commands if c.kind == 'train']
    assert len(trains) == (6 if benchmark == 'ucit' else 5 if benchmark == 'mllm_dcl' else 4)
    expected_epochs = ['1'] * 6 if benchmark == 'ucit' else ['1', '3', '1', '2', '1'] if benchmark == 'mllm_dcl' else ['3', '1', '1', '3']
    assert [value(train.argv, '--num_train_epochs') for train in trains] == expected_epochs
    assert not any('mcitlib.methods._dgg.replay' in c.argv for c in commands)
    for index, train in enumerate(trains, 1):
        assert value(train.argv, '--include') == 'localhost:0,1'
        assert 'CUDA_VISIBLE_DEVICES' not in train.env
        assert value(train.argv, '--lora_r') == '32' and value(train.argv, '--lora_alpha') == '64'
        assert value(train.argv, '--save_strategy') == 'epoch'
        assert '--previous_task_model_path' not in train.argv
        assert '--dgg_replay_manifest' not in train.argv
        if index == 1:
            assert value(train.argv, '--dgg_history_model_path') == 'none'
        else:
            assert value(train.argv, '--data_path').endswith('/replay.json')
            if benchmark in {'mllm_dcl', 'mllm_acl'}:
                assert value(train.argv, '--image_folder').endswith('/MLLM-CL')
            assert value(train.argv, '--dgg_history_model_path') == value(trains[index - 2].argv, '--output_dir')
    gaps = find_gaps(commands, (str(tmp_path / 'model_root'), str(tmp_path / 'data_root')),
                     internal_roots=(str(tmp_path / 'ckpt_root'), str(tmp_path / 'results_root')))
    assert not gaps
    if backbone == 'internvl':
        assert all(value(train.argv, '--mm_vision_select_layer') == '-4' for train in trains)
        assert all(value(train.argv, '--output_dir').endswith(f'Task{i}_internvl_lora') for i, train in enumerate(trains, 1))
    ev = build_sequence_commands(repo_root / 'configs', backbone, 'dgg', benchmark, paths=paths,
                                 task_id=2, only_eval=True, gpus='4')
    chunks = [c for c in ev if '--chunk-idx' in c.argv]
    assert chunks and all(c.env['CUDA_VISIBLE_DEVICES'] == '4' and 'parallel_group' not in c.metadata for c in chunks)


def test_dgg_explicit_scope():
    assert compatibility('dgg', 'llava')[0]
    assert compatibility('dgg', 'internvl')[0]
    assert all(row['supported'] for row in matrix() if row['method'] == 'dgg' and row['benchmark'] == 'mllm_acl')


def test_dgg_replay_execution_and_sample_profile(repo_root, tmp_path):
    image_root = tmp_path / 'images'
    image_root.mkdir()
    (image_root / 'one.jpg').write_bytes(b'1')
    (image_root / 'two.jpg').write_bytes(b'2')
    current = [{'image': 'one.jpg', 'conversations': [{'from': 'human', 'value': 'question'},
                                                        {'from': 'gpt', 'value': 'answer'}]}]
    previous = [{'image': 'two.jpg', 'conversations': [{'from': 'human', 'value': 'old question'},
                                                         {'from': 'gpt', 'value': 'old answer'}]}]
    current_file, previous_file, merged_file = (tmp_path / name for name in ('current.json', 'previous.json', 'merged.json'))
    current_file.write_text(json.dumps(current))
    previous_file.write_text(json.dumps(previous))
    report = prepare([str(current_file), str(previous_file)], [str(image_root), str(image_root)], str(merged_file), 2000, 1993)
    assert report['replay_by_task'] == [1]
    merged = json.loads(merged_file.read_text())
    assert merged[1]['conversations'] == previous[0]['conversations']
    assert merged[1]['image'] == str(image_root / 'two.jpg')
    profile = load_training_profile(repo_root / 'configs/training_profiles/dgg_sample_unified.yaml', repo_root=repo_root)
    from dataclasses import replace
    profile = replace(profile, primary_train_samples_per_task=1)  # tiny fixture; same batch policy
    ds = repo_root / 'configs/deepspeed/zero2.json'
    command = Command(argv=['deepspeed', '--include', 'localhost:4', '--module', 'mcitlib.backbones.llava.train_entry',
                            '--deepspeed', str(ds), '--data_path', str(merged_file), '--image_folder', str(image_root),
                            '--warmup_ratio', '0.03', '--lr_scheduler_type', 'cosine', '--model_max_length', '2048',
                            '--mm_projector_lr', '0.00002', '--learning_rate', '0.0002', '--num_train_epochs', '1',
                            '--per_device_train_batch_size', '48', '--gradient_accumulation_steps', '1'],
                      env={'MCITLIB_METHOD': 'dgg', 'MCITLIB_TRAIN_ENTRY': 'standard'}, kind='train', task_id=2)
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    revised, audit = apply_training_profile([command], profile=profile, world_size=1, expected_method='dgg',
                    expected_task_ids=(2,), data_specs_by_index={0: {'primary_path': str(current_file),
                    'primary_sha256': sha(current_file), 'primary_image_root': str(image_root),
                    'replay_sha256': sha(merged_file), 'replay_previous_samples': 1}})
    assert value(revised[0].argv, '--per_device_train_batch_size') == '8'
    assert value(revised[0].argv, '--gradient_accumulation_steps') == '8'
    assert audit[0]['training_data']['precomposed_replay_samples'] == 1


def test_dgg_anchor_load_and_resume_guard(tmp_path):
    from mcitlib.methods._dgg.runtime import guard_reference, load_guidance

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = torch.nn.Module()
            self.block.lora_A = torch.nn.ModuleDict({'default': torch.nn.Linear(2, 1, bias=False)})
            self.block.lora_B = torch.nn.ModuleDict({'default': torch.nn.Linear(1, 2, bias=False)})

    model = Model()
    directory, output = tmp_path / 'history', tmp_path / 'output'
    directory.mkdir()
    state = {name.replace('.default.', '.'): p.detach().clone() + 1 for name, p in model.named_parameters()}
    torch.save(state, directory / 'adapter_model.bin')
    torch.save({}, directory / 'non_lora_trainables.bin')
    data = tmp_path / 'data.json'
    data.write_text('[]')
    guidance = load_guidance(model, str(directory), .1)
    assert set(guidance.history) == set(dict(model.named_parameters()))
    guard_reference(str(output), str(data), str(directory), .1, None)
    guard_reference(str(output), str(data), str(directory), .1, 'checkpoint-1')
    data.write_text('[1]')
    with pytest.raises(ValueError, match='unchanged'):
        guard_reference(str(output), str(data), str(directory), .1, 'checkpoint-1')


def test_dgg_doctor_checks_original_qa_and_stage_dependencies(repo_root, tmp_path, monkeypatch):
    import sys
    import types

    from mcitlib.doctor import FAIL, OK, Report, check_dgg_plan

    class FakeEngine:
        def backward(self, loss):
            self.optimizer.backward(loss)
            self.allreduce_gradients()

    fake_ds = types.ModuleType('deepspeed')
    fake_ds.__version__ = '0.9.5'
    fake_runtime = types.ModuleType('deepspeed.runtime')
    fake_engine = types.ModuleType('deepspeed.runtime.engine')
    fake_engine.DeepSpeedEngine = FakeEngine
    monkeypatch.setitem(sys.modules, 'deepspeed', fake_ds)
    monkeypatch.setitem(sys.modules, 'deepspeed.runtime', fake_runtime)
    monkeypatch.setitem(sys.modules, 'deepspeed.runtime.engine', fake_engine)
    paths = resolver(tmp_path, repo_root)
    data = tmp_path / 'data_root' / 'UCIT'
    for name, filename in [('ImageNet-R', 'train.json'), ('ArxivQA', 'replay.json')]:
        directory = data / name
        directory.mkdir(parents=True)
        (directory / filename).write_text(json.dumps([{'conversations': [{'from': 'human', 'value': 'question'},
                                                                            {'from': 'gpt', 'value': 'answer'}]}]))
    commands = build_sequence_commands(repo_root / 'configs', 'llava', 'dgg', 'ucit', paths=paths, gpus='0,1')
    commands = [c for c in commands if c.task_id in (1, 2)]
    report = Report()
    check_dgg_plan(report, commands)
    replay_check = next(c for c in report.checks if c.name == 'DGG replay and history')
    assert replay_check.status == OK
    boundary = next(c for c in report.checks if c.name == 'DGG DeepSpeed callback boundary')
    assert boundary.status == OK
    (data / 'ArxivQA' / 'replay.json').write_text(json.dumps([{'router_label': 'A'}]))
    report = Report()
    check_dgg_plan(report, commands)
    assert next(c for c in report.checks if c.name == 'DGG replay and history').status == FAIL


def test_dgg_real_peft_adapter_reference_and_backward(tmp_path):
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    from mcitlib.methods._dgg.runtime import load_guidance

    cfg = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=2)
    model = get_peft_model(LlamaForCausalLM(cfg), LoraConfig(r=2, lora_alpha=4,
                              target_modules=['q_proj', 'v_proj'], lora_dropout=0.0, task_type='CAUSAL_LM'))
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if 'lora_B' in name:
                parameter.fill_(.05)
    model.save_pretrained(tmp_path)
    torch.save({}, tmp_path / 'non_lora_trainables.bin')
    guidance = load_guidance(model, str(tmp_path), 1.0)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.add_(.01)
    tokens = torch.tensor([[1, 2, 3, 4]])
    model(input_ids=tokens, labels=tokens).loss.backward()
    before = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    assert before and guidance.apply(model.named_parameters())
    assert any(not torch.equal(p.grad, before[name]) for name, p in model.named_parameters() if name in before)


def test_dgg_sample_manifest_is_verified_and_replay_is_rechecked(repo_root, tmp_path):
    from mcitlib.methods._dgg.runtime import guard_reference
    from mcitlib.methods._dgg.sample import apply_dgg_sample_profile
    from mcitlib.registry import get_benchmark

    paths = resolver(tmp_path, repo_root)
    current_dir = tmp_path / 'data_root' / 'UCIT' / 'ArxivQA'
    old_dir = tmp_path / 'data_root' / 'UCIT' / 'ImageNet-R'
    current_dir.mkdir(parents=True)
    old_dir.mkdir(parents=True)
    row = {'conversations': [{'from': 'human', 'value': 'question'}, {'from': 'gpt', 'value': 'answer'}]}
    replay_file, old_file = current_dir / 'replay.json', old_dir / 'train.json'
    replay_file.write_text(json.dumps([row] * 3000))
    old_file.write_text(json.dumps([row] * 3000))
    digest = hashlib.sha256(replay_file.read_bytes()).hexdigest()
    manifest = {'tasks': [{'benchmark': 'ucit', 'name': name, 'splits': {'train': {
        'sample_count': 3000, 'output_sha256': digest}}} for name in get_benchmark('ucit').tasks]}
    manifest_path = tmp_path / 'sample.json'
    manifest_path.write_text(json.dumps(manifest))
    commands = build_sequence_commands(repo_root / 'configs', 'llava', 'dgg', 'ucit', paths=paths, task_id=2, gpus='4')
    apply_dgg_sample_profile(commands, 'ucit', repo_root, manifest_path)
    train = next(c for c in commands if c.kind == 'train')
    assert value(train.argv, '--learning_rate') == '0.0002'
    assert value(train.argv, '--num_train_epochs') == '1'
    assert value(train.argv, '--per_device_train_batch_size') == '8'
    assert value(train.argv, '--gradient_accumulation_steps') == '8'
    assert value(train.argv, '--dgg_expected_data_sha256') == digest
    guard_reference(str(tmp_path / 'run'), str(replay_file), None, .1, None, expected_data_sha256=digest)
    replay_file.write_text('[]')
    with pytest.raises(ValueError, match='sample manifest'):
        guard_reference(str(tmp_path / 'run'), str(replay_file), None, .1, None, expected_data_sha256=digest)


def test_dgg_dcl_sample_profile_overrides_full_data_compensation(repo_root, tmp_path):
    from mcitlib.methods._dgg.sample import apply_dgg_sample_profile
    from mcitlib.registry import get_benchmark

    commands = build_sequence_commands(repo_root / 'configs', 'llava', 'dgg', 'mllm_dcl',
                                       paths=resolver(tmp_path, repo_root), gpus='4')
    raw = json.dumps([{}] * 3000).encode()
    digest = hashlib.sha256(raw).hexdigest()
    for command in commands:
        if command.kind != 'train':
            continue
        file = Path(value(command.argv, '--data_path'))
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(raw)
    manifest = {'tasks': [{'benchmark': 'mllm_dcl', 'name': name, 'splits': {'train': {
        'sample_count': 3000, 'output_sha256': digest}}} for name in get_benchmark('mllm_dcl').tasks]}
    manifest_path = tmp_path / 'dcl-sample.json'
    manifest_path.write_text(json.dumps(manifest))
    apply_dgg_sample_profile(commands, 'mllm_dcl', repo_root, manifest_path)
    trains = [command for command in commands if command.kind == 'train']
    assert [value(train.argv, '--num_train_epochs') for train in trains] == ['1'] * 5


@pytest.mark.parametrize('benchmark', ['ucit', 'mllm_dcl'])
def test_dgg_single_gpu_queue_verifies_samples_and_interleaves_eval(repo_root, tmp_path, benchmark):
    import shutil

    from mcitlib.registry import get_benchmark
    from mcitlib.validation.batch import worker_commands

    project = tmp_path / 'project'
    project.mkdir()
    shutil.copytree(repo_root / 'configs', project / 'configs')
    paths = resolver(tmp_path, project)
    ordinary = build_sequence_commands(project / 'configs', 'llava', 'dgg', benchmark,
                                       paths=paths, gpus='4')
    raw = json.dumps([{}] * 3000).encode()
    digest = hashlib.sha256(raw).hexdigest()
    for command in ordinary:
        if command.kind != 'train':
            continue
        file = Path(value(command.argv, '--data_path'))
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(raw)
    manifest = {'tasks': [{'benchmark': benchmark, 'name': name, 'splits': {'train': {
        'sample_count': 3000, 'output_sha256': digest}}} for name in get_benchmark(benchmark).tasks]}
    (project / 'configs/validation_3k_1k/manifest.json').write_text(json.dumps(manifest))
    commands = worker_commands(project, paths, 'dgg', benchmark, '4', 29681)
    trains = [c for c in commands if c.kind == 'train']
    assert len(trains) == len(get_benchmark(benchmark).tasks)
    for index, train in enumerate(trains, 1):
        assert value(train.argv, '--include') == 'localhost:4'
        assert value(train.argv, '--num_train_epochs') == '1'
        assert value(train.argv, '--per_device_train_batch_size') == value(train.argv, '--gradient_accumulation_steps') == '8'
        assert train.metadata['training_profile']['id'] == 'dgg_sample_unified'
        after = commands[commands.index(train) + 1:]
        assert any(c.kind == 'eval' and c.task_id == index for c in after)
    evaluations = [c for c in commands if c.kind == 'eval' and '--chunk-idx' in c.argv]
    assert evaluations and all(c.env['CUDA_VISIBLE_DEVICES'] == '4' and 'parallel_group' not in c.metadata
                               for c in evaluations)
    with pytest.raises(ValueError, match='exactly one GPU'):
        worker_commands(project, paths, 'dgg', benchmark, '4,5', 29681)


def test_dgg_ucit_eval_matches_released_generation_options(repo_root, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from mcitlib.backbones.llava.overrides import import_llava
    import_llava()
    from mcitlib.methods._dgg.eval_runners import model_others
    from mcitlib.runner import build_sequence_commands

    evaluation = build_sequence_commands(repo_root / 'configs', 'llava', 'dgg', 'ucit', task_id=1, only_eval=True)
    inference = next(c for c in evaluation if '--chunk-idx' in c.argv)
    assert 'mcitlib.methods._dgg.eval_runners.model_others' in inference.argv
    calls = {}

    class Tokenizer:
        def batch_decode(self, tokens, skip_special_tokens):
            calls['decoded'] = tokens.tolist()
            return ['answer']

    class Model:
        config = SimpleNamespace(mm_use_im_start_end=False)
        def generate(self, ids, **kwargs):
            calls.update(kwargs)
            return torch.cat((ids, torch.tensor([[8, 9]])), dim=1)

    monkeypatch.setattr(model_others, 'disable_torch_init', lambda: None)
    monkeypatch.setattr(model_others, 'load_pretrained_model', lambda *args: (Tokenizer(), Model(), None, 2048))
    monkeypatch.setattr(model_others, 'Questions', lambda *args: object())
    monkeypatch.setattr(model_others, 'DataLoader', lambda *args, **kwargs: [(torch.tensor([[1, 2]]), torch.ones(1, 3))])
    monkeypatch.setattr(model_others, 'tqdm', lambda iterator, **kwargs: iterator)
    original_to = torch.Tensor.to
    def cpu_to(tensor, *args, **kwargs):
        if kwargs.get('device') == 'cuda':
            kwargs['device'] = 'cpu'
        return original_to(tensor, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, 'to', cpu_to)
    questions, output = tmp_path / 'questions.json', tmp_path / 'answers.jsonl'
    questions.write_text(json.dumps([{'question_id': 1, 'image': 'a.jpg', 'text': 'q'}]))
    args = SimpleNamespace(model_path='task_llava_lora', model_base='base', question_file=str(questions),
        image_folder=str(tmp_path), answers_file=str(output), conv_mode='vicuna_v1', num_chunks=1, chunk_idx=0,
        temperature=0, top_p=None, num_beams=1, max_new_tokens=128)
    model_others.eval_model(args)
    assert calls['max_new_tokens'] == 128 and calls['do_sample'] is False
    assert calls['images'].dtype == torch.float16
    assert calls['decoded'] == [[8, 9]]
    assert json.loads(output.read_text())['text'] == 'answer'
    torch.testing.assert_close(model_others.continuation(torch.tensor([[8, 9]]), torch.tensor([[1, 2, 3]])), torch.tensor([[8, 9]]))


def test_dgg_trainer_callback_adds_guidance_before_reduction_and_restores():
    from types import SimpleNamespace

    from mcitlib.methods._dgg.core import GradientGuidance
    from mcitlib.methods._dgg.runtime import DGGCallback

    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    events = []

    class Optimizer:
        cpu_offload = False
        bit16_groups = [[model.weight]]
        params_in_partition = [[model.weight]]
        first_offset = [0]
        averaged_gradients = {}

        def step(self):
            events.append(('step', self.averaged_gradients[0][0].item()))

    class Engine:
        world_size = 1
        module = model
        optimizer = Optimizer()
        def zero_optimization_stage(self): return 2
        def bfloat16_enabled(self): return True
        def run_step(self, grad_val):
            self.optimizer.averaged_gradients[0] = [torch.tensor([[grad_val]])]
            self.optimizer.step()

    engine = Engine()
    callback = DGGCallback(SimpleNamespace(model_wrapped=engine), GradientGuidance({'weight': torch.zeros(1, 1)}, 1.0))
    callback.on_train_begin(None, None, None)
    engine.run_step(2.0)
    assert events == [('step', 3.0)]
    assert callback.evidence() == {
        'guidance_mode': 'optimizer_step',
        'optimizer_steps': 1,
        'bernoulli_successes': 1,
        'gradient_tensors_seen': 1,
        'gradient_tensors_modified': 1,
        'world_size': 1,
        'by_rank': [{
            'optimizer_steps': 1,
            'bernoulli_successes': 1,
            'local_slices_seen': 1,
            'local_slices_modified': 1,
        }],
    }
    callback.close()
    engine.run_step(2.0)
    assert events[-1] == ('step', 2.0)


def test_dgg_sample_profile_accepts_mixed_replay_on_task2(repo_root, tmp_path):
    """Boundary #8: 3k sample profile must not reject T2 mixed replay.json against raw 3k train SHA-256."""
    from mcitlib.methods._dgg.sample import apply_dgg_sample_profile
    from mcitlib.registry import get_benchmark

    paths = resolver(tmp_path, repo_root)
    row = {'conversations': [{'from': 'human', 'value': 'q'}, {'from': 'gpt', 'value': 'a'}]}
    raw_train = json.dumps([row] * 3000).encode()
    train_sha = hashlib.sha256(raw_train).hexdigest()
    mixed_replay = json.dumps([row] * 3100).encode()
    replay_sha = hashlib.sha256(mixed_replay).hexdigest()

    t2_replay = tmp_path / 'data_root/UCIT/ArxivQA/replay.json'
    t2_replay.parent.mkdir(parents=True)
    t2_replay.write_bytes(mixed_replay)
    manifest = {'tasks': [{'benchmark': 'ucit', 'name': name, 'splits': {'train': {
        'sample_count': 3000, 'output_sha256': train_sha}}} for name in get_benchmark('ucit').tasks]}
    manifest_path = tmp_path / 'sample.json'
    manifest_path.write_text(json.dumps(manifest))

    commands = build_sequence_commands(repo_root / 'configs', 'llava', 'dgg', 'ucit', paths=paths, task_id=2, gpus='0')
    apply_dgg_sample_profile(commands, 'ucit', repo_root, manifest_path)
    train = next(c for c in commands if c.kind == 'train')
    assert value(train.argv, '--dgg_expected_data_sha256') == replay_sha


def test_dgg_video_train_scope_skips_collective_evidence_on_exception(tmp_path, monkeypatch):
    """Boundary #9: video DGGHooks.train_scope must close callback without collective evidence() on exception."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    from mcitlib.backbones.video.auxiliary_hooks import DGGHooks

    called = {'close': 0, 'evidence': 0}

    class FakeCallback:
        def __init__(self, trainer, guidance, *, allow_data_parallel=False):
            assert allow_data_parallel is True

        def close(self):
            called['close'] += 1

        def evidence(self):
            called['evidence'] += 1
            return {'ok': True}

    import mcitlib.backbones.video.dgg_snapshot as snap_mod
    import mcitlib.methods._dgg.runtime as rt_mod
    import mcitlib.methods._dgg.scheduler_checkpoint as sched_mod

    monkeypatch.setattr(rt_mod, 'guard_reference', lambda *a, **kw: None)
    monkeypatch.setattr(rt_mod, 'load_guidance', lambda *a, **kw: object())
    monkeypatch.setattr(rt_mod, 'DGGCallback', FakeCallback)
    monkeypatch.setattr(sched_mod, 'DGGSchedulerCheckpoint', lambda *a, **kw: object())
    monkeypatch.setattr(snap_mod, 'recovery_scope', lambda *a, **kw: nullcontext())

    trainer = SimpleNamespace(
        model=object(),
        add_callback=lambda cb: None,
        args=SimpleNamespace(
            output_dir=str(tmp_path), world_size=2, per_device_train_batch_size=1,
            gradient_accumulation_steps=32, process_index=0,
            main_process_first=lambda **kw: nullcontext(),
        ),
    )
    hooks = DGGHooks({'data_path': str(tmp_path / 'd.json'), 'reference_adapter': str(tmp_path / 'prev'), 'guidance_probability': 0.1})

    with pytest.raises(RuntimeError, match='boom'):
        with hooks.train_scope(trainer):
            raise RuntimeError('boom')
    assert called['close'] == 1
    assert called['evidence'] == 0
    assert not (tmp_path / 'dgg_guidance.json').exists()

    with hooks.train_scope(trainer):
        pass
    assert called['close'] == 2
    assert called['evidence'] == 1
    assert (tmp_path / 'dgg_guidance.json').is_file()
