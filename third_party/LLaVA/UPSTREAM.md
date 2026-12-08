# LLaVA upstream

- Source: https://github.com/haotian-liu/LLaVA
- Commit: `31cceb832f2f403b2cbf822d0f8fe689d72fe219` (2023-11-27)
- Vendored content: `llava/` package and the upstream `LICENSE`, excluding two unused xformers files (`llava/train/llama_xformers_attn_monkey_patch.py`, copied upstream from AGPLv3-licensed `oobabooga/text-generation-webui`, and its unused entry script `llava/train/train_xformers.py`).
- Main license: Apache-2.0, read from the upstream `LICENSE` at this commit (`Copyright 2023 Haotian Liu`; `llava/train/train.py` and `train_mem.py` also retain FastChat / Stanford Alpaca Apache-2.0 notices).
- Embedded BSD-3-Clause files preserved verbatim from upstream:
  - `llava/eval/m4c_evaluator.py`: copied from `https://github.com/facebookresearch/mmf/blob/c46b3b3391275b4181567db80943473a89ab98ab/pythia/tasks/processors.py#L897` (`Copyright (c) Facebook, Inc. and its affiliates.`, BSD-3-Clause). Full license text is provided at `licenses/FACEBOOK-MMF-PYTHIA-BSD-3-CLAUSE.txt`.
  - `llava/model/language_model/mpt/flash_attn_triton.py`: copied from `https://github.com/HazyResearch/flash-attention/blob/eff9fe6b8076df59d64d7a3f464696738a3c7c24/flash_attn/flash_attn_triton.py` (`Copyright (c) 2022, the respective contributors, as shown by the AUTHORS file.`, BSD-3-Clause). Full license text is provided at `licenses/DAO-AILAB-FLASH-ATTENTION-BSD-3-CLAUSE.txt`.
- Local method-specific code: none. MCITlib methods and adapters live outside this directory.
- Patches: none currently. Any future generic hook must be stored under `patches/` and applied by `tools/check_third_party.py`.

Reproduce the exact vendored subset (cloned outside this source tree):

```bash
git clone https://github.com/haotian-liu/LLaVA /tmp/mcitlib-upstream-LLaVA
git -C /tmp/mcitlib-upstream-LLaVA archive \
  31cceb832f2f403b2cbf822d0f8fe689d72fe219 llava LICENSE \
  ':(exclude)llava/train/llama_xformers_attn_monkey_patch.py' \
  ':(exclude)llava/train/train_xformers.py' | \
  tar -x -C third_party/LLaVA
```
