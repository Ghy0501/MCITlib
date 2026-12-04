# SPDX-License-Identifier: Apache-2.0
"""Exercise the native video merge entry point with a small, reloadable checkpoint."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from mcitlib.backbones.video.merge import main


@pytest.mark.parametrize("backbone", ["videollava", "videollama2"])
@pytest.mark.parametrize("do_sample", [False, True])
def test_video_merge_saves_valid_generation_config(backbone, do_sample, tmp_path, monkeypatch):
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=16, hidden_size=8, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2,
    )).eval()
    model.generation_config.do_sample = do_sample
    model.generation_config.temperature = 0.9
    model.generation_config.top_p = 0.6
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "non_lora_trainables.bin").touch()
    destination = tmp_path / "merged"
    tokenizer = Mock()
    load = Mock(return_value=(tokenizer, model, None, 0))
    builder = "videollava.model.builder" if backbone == "videollava" else "videollama2.model"
    monkeypatch.setitem(sys.modules, builder, SimpleNamespace(load_pretrained_model=load))
    monkeypatch.setattr(sys, "argv", ["merge.py", "--backbone", backbone, "--base", "base",
                                      "--adapter", str(adapter), "--output", str(destination)])

    tokenizer.save_pretrained.side_effect = OSError("tokenizer write failed")
    with pytest.raises(OSError, match="tokenizer write failed"):
        main()
    assert not destination.exists()
    tokenizer.save_pretrained.side_effect = lambda path: (path / "tokenizer.json").write_text("{}")
    main()
    load.assert_called_with(str(adapter), "base", backbone + "-lora", device_map={"": "cuda:0"})
    assert (destination / "tokenizer.json").is_file()
    reloaded = LlamaForCausalLM.from_pretrained(destination, local_files_only=True)
    config = reloaded.generation_config
    assert config.do_sample == do_sample
    assert (config.temperature, config.top_p) == ((0.9, 0.6) if do_sample else (1.0, 1.0))
    for name, value in model.state_dict().items():
        assert torch.equal(reloaded.state_dict()[name], value), name
