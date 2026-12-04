# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 MCITlib authors
"""End-to-end InternVL command, MLLM-ACL/general eval hook, and tiny-CPU tests for PCLR, SAME, SiGMA, DGG, and Octopus."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from mcitlib.backbones.internvl.overrides import install_vision_factory
from mcitlib.backbones.llava.overrides import import_llava
from mcitlib.dataflow import find_gaps
from mcitlib.paths import PathResolver
from mcitlib.runner import build_sequence_commands
from tests.conftest import requires_method_abi
from tests.integration.test_internvl_vision import tiny_tower


def _value(command, flag):
    return command.argv[command.argv.index(flag) + 1]


def _make_tiny_internvl_base(vision_path):
    import_llava()
    install_vision_factory()
    from llava.model.language_model.llava_llama import LlavaConfig, LlavaLlamaForCausalLM

    cfg = LlavaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64,
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    cfg.mm_vision_tower = str(vision_path)
    cfg.mm_vision_select_layer = -2
    cfg.mm_vision_select_feature = 'patch'
    cfg.mm_hidden_size = 16
    cfg.mm_projector_type = 'linear'
    cfg.mm_use_im_start_end = False
    cfg.tune_mm_mlp_adapter = False
    model = LlavaLlamaForCausalLM(cfg)
    model.get_model().vision_tower.load_model(device_map='cpu')
    return model


@pytest.mark.parametrize('method', ['pclr', 'same', 'sigma', 'dgg', 'octopus'])
@pytest.mark.parametrize('benchmark', ['ucit', 'mllm_dcl', 'mllm_acl'])
def test_internvl_new_methods_build_clean_commands(repo_root, tmp_path, method, benchmark):
    paths_cfg = tmp_path / 'paths.yaml'
    paths_cfg.write_text('\n'.join(f'{k}: {tmp_path / k}' for k in ('model_root', 'data_root', 'ckpt_root', 'results_root')))
    paths = PathResolver.from_file(paths_cfg, repo_root=repo_root)
    commands = build_sequence_commands(repo_root / 'configs', 'internvl', method, benchmark, paths=paths, gpus='0,1')
    trains = [c for c in commands if c.kind == 'train']
    assert trains
    for train in trains:
        assert _value(train, '--vision_tower').endswith('/InternViT-6B-224px')
        assert _value(train, '--mm_vision_select_layer') == '-4'
        assert float(_value(train, '--mm_projector_lr')) == 2e-5
        assert train.env['MCITLIB_BACKBONE'] == 'internvl'
        assert 'method_config' in train.metadata['internvl_source_sha256']
        assert _value(train, '--output_dir').endswith('_internvl_lora') or _value(train, '--output_dir').endswith('/learning')
    if benchmark == 'mllm_acl':
        eval_cmds = build_sequence_commands(repo_root / 'configs', 'internvl', method, 'mllm_acl', paths=paths,
                                            task_id=4, only_eval=True, gpus='0,1')
        answers = [_value(c, '--answers-file') for c in eval_cmds if '--answers-file' in c.argv]
        assert answers and all(f'/internvl/{method}/ACL/each_dataset/' in a for a in answers)
    assert not find_gaps(
        commands, (str(tmp_path / 'model_root'), str(tmp_path / 'data_root')),
        internal_roots=(str(tmp_path / 'ckpt_root'), str(tmp_path / 'results_root')),
    )


def test_internvl_four_gpu_sample_preserves_pclr_integration(repo_root, tmp_path):
    paths_cfg = tmp_path / 'paths.yaml'
    paths_cfg.write_text('\n'.join(f'{k}: {tmp_path / k}' for k in ('model_root', 'data_root', 'ckpt_root', 'results_root')))
    paths = PathResolver.from_file(paths_cfg, repo_root=repo_root)
    commands = build_sequence_commands(
        repo_root / 'configs', 'internvl', 'pclr', 'mllm_dcl',
        paths=paths, task_id=4, validation_fixes=True,
        execution_profile='four_gpu_validation', gpus='0,1,2,3', master_port=29682,
    )
    learn = next(c for c in commands if c.kind == 'train' and c.sequence == 'train')
    integrate = next(c for c in commands if c.kind == 'train' and c.sequence == 'pclr_integration')
    assert learn.metadata['training_profile']['role'] == 'main_train'
    assert _value(learn, '--learning_rate') == '0.0002'
    assert integrate.metadata['auxiliary_training_profile']['role'] == 'auxiliary_preserved'
    assert float(_value(integrate, '--learning_rate')) == 5e-5


@requires_method_abi('pclr')
def test_tiny_internvl_pclr_end_to_end_and_acl_general_instruction_hooks(tmp_path, monkeypatch):
    from mcitlib.backbones.llava.eval_runners.coin import model_math, model_ocr, model_sat
    from mcitlib.backbones.llava.eval_runners.coin._hooks import PCLR_HOOKS
    from mcitlib.methods._pclr.core import PoolConfig, RankPool
    from mcitlib.methods._pclr.llava import RoutedLlava, prepare_base_precision, queries, target_groups

    vision_path = tmp_path / 'InternViT-6B-224px'
    tiny_tower(vision_path)
    monkeypatch.setenv('MCITLIB_BACKBONE', 'internvl')
    monkeypatch.setenv('MCITLIB_INTERNVL_VISION_TOWER', str(vision_path))
    base = _make_tiny_internvl_base(vision_path)
    prepare_base_precision(base, torch.device('cpu'), torch.float32)
    initial = copy.deepcopy(base.state_dict())

    inst = torch.tensor([[1, 4, 5]])
    images = torch.randn(1, 3, 336, 336)
    t_q, v_q = queries(base, inst, torch.ones_like(inst, dtype=torch.bool), images)
    assert t_q.shape == (1, 16) and v_q.shape == (1, 16)
    assert base.get_vision_tower().select_feature == 'patch'

    pool = RankPool(base, target_groups(base), PoolConfig(16, 16, new_rank=4, top_rank=3, alpha=6, share_rank=2, skip_interval=2))
    pool.init_new_keys(t_q[0], v_q[0])
    routed = RoutedLlava(pool, 'learn')
    ids = torch.tensor([[1, -200, 4, 5]])
    labels = torch.tensor([[-100, -100, 4, 5]])
    out = routed(input_ids=ids, labels=labels, images=images, instruction_ids=inst,
                 instruction_mask=torch.ones_like(inst, dtype=torch.bool), has_image=[True])
    out['loss'].backward()
    assert any(layer.new_b.grad is not None for _, layer in pool.layers())
    pool.append_task_query()
    ckpt = tmp_path / 'pclr.pt'
    pool.save_boundary(ckpt, 'learned')

    base2 = _make_tiny_internvl_base(vision_path)
    prepare_base_precision(base2, torch.device('cpu'), torch.float32)
    base2.load_state_dict(initial)
    pool2, phase = RankPool.load_boundary(base2, ckpt)
    assert phase == 'learned'
    restored = RoutedLlava(pool2, 'eval').eval()
    gen = restored.generate(ids, images=images, instruction_ids=inst, max_new_tokens=2, do_sample=False, num_beams=1)
    assert gen.shape[0] == 1 and gen.shape[1] >= ids.shape[1]

    # Verify MLLM-ACL PCLR delegates exist and wire pass_instruction_ids.
    for mod in (model_ocr, model_math, model_sat):
        assert PCLR_HOOKS.pass_instruction_ids
        assert callable(getattr(mod, 'eval_model'))


def test_tiny_internvl_octopus_sigma_and_same(tmp_path, monkeypatch):
    from mcitlib.methods._octopus.gpwc import _open_vision_gradients, supervised_token_counts
    from mcitlib.methods._octopus.state import load_manifest, write_manifest
    from mcitlib.methods._same.prior import PriorRuntime, PriorState
    from mcitlib.methods.sigma import SiGMAMethod
    from mcitlib.tuners._peft_registry import install_method_adapter
    from mcitlib.tuners.variants.same import SAMELinear
    from mcitlib.tuners.variants.sigma import SiGMALinear

    # 1. Octopus manifest + GPWC InternViT support
    t1 = tmp_path / 'Task1_internvl_lora'
    t2 = tmp_path / 'Task2_internvl_lora'
    t1.mkdir()
    t2.mkdir()
    torch.save({'a': torch.tensor([1.0])}, t1 / 'adapter_model.bin')
    torch.save({'a': torch.tensor([2.0])}, t2 / 'adapter_model.bin')
    write_manifest(t1, [])
    write_manifest(t2, [str(t1)])
    assert load_manifest(t2) == [t1.resolve()]

    vision_path = tmp_path / 'InternViT-6B-224px'
    tiny_tower(vision_path)
    monkeypatch.setenv('MCITLIB_BACKBONE', 'internvl')
    monkeypatch.setenv('MCITLIB_INTERNVL_VISION_TOWER', str(vision_path))
    model = _make_tiny_internvl_base(vision_path)
    _open_vision_gradients(model)
    counts = supervised_token_counts(model, {
        'input_ids': torch.tensor([[1, -200, 3, 4]]),
        'labels': torch.tensor([[-100, -100, 3, 4]]),
        'images': torch.randn(1, 3, 336, 336),
    })
    assert counts == [2]

    # 2. SiGMA on tiny InternVL decoder
    install_method_adapter('sigma')
    sigma = SiGMAMethod({'r': 4, 'lora_alpha': 8, 'target_modules': ['gate_proj'], 'expert_num': 4, 'cur_task': 0})
    sigma_model = sigma.build_trainable(_make_tiny_internvl_base(vision_path), None)
    assert any(isinstance(m, SiGMALinear) and m.expert_num == 4 for m in sigma_model.modules())
    tokens = torch.tensor([[1, 2, 3, 4]])
    sigma_model(input_ids=tokens, labels=tokens).loss.backward()

    # 3. SAME with separate CLIP prior alongside InternViT main vision tower
    same_base = _make_tiny_internvl_base(vision_path)
    install_method_adapter('same')
    from peft import get_peft_model

    from mcitlib.tuners._peft_registry import tuner_model_context
    from mcitlib.tuners.variants.same import SAMEConfig, SAMEModel
    cfg = SAMEConfig(r=8, lora_alpha=16, target_modules=['gate_proj'], bias='none', task_type='CAUSAL_LM', expert_num=4, cur_task=0)
    with tuner_model_context('MOE_LORA_SAME', SAMEModel, SAMEConfig):
        same_model = get_peft_model(same_base, cfg)
    assert any(isinstance(m, SAMELinear) for m in same_model.modules())
    state = PriorState(expert_num=4, feature_dim=4)
    class FakeCLIP(nn.Module):
        def __init__(self, image=False):
            super().__init__()
            self.w = nn.Parameter(torch.ones(1))
            self.image = image
        def forward(self, **kwargs):
            if self.image:
                return SimpleNamespace(image_embeds=torch.ones(kwargs['pixel_values'].shape[0], 4))
            return SimpleNamespace(pooler_output=torch.ones(kwargs['input_ids'].shape[0], 4))
    class FakeTok:
        pad_token_id = 0
        def batch_decode(self, arr, skip_special_tokens=True):
            return ['USER: hello ASSISTANT:' for _ in range(len(arr))]
        def __call__(self, texts, **kwargs):
            return SimpleNamespace(input_ids=torch.ones(len(texts), 3, dtype=torch.long), to=lambda device: {'input_ids': torch.ones(len(texts), 3, dtype=torch.long)})
    rt = PriorRuntime(state, FakeTok(), FakeTok(), FakeCLIP(False), FakeCLIP(True), task_id=0)
    rt.prepare(same_model, torch.tensor([[1, 2, 3]]), torch.randn(1, 3, 336, 336), training=True, grad_enabled=True)
    assert any(m.router is not None for m in same_model.modules() if isinstance(m, SAMELinear))
