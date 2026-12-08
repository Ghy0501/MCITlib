# peft upstream

- Source: https://github.com/huggingface/peft
- Tag/commit: `v0.4.0`
- Vendored content: `src/peft`, moved to `peft/` at this directory's root, plus the upstream `LICENSE`.
- License: Apache-2.0 for PEFT as a whole, read from the upstream `LICENSE` at `v0.4.0` (`Copyright 2023-present the HuggingFace Inc. team`).
- Embedded MIT-licensed portions: `peft/tuners/lora.py` and `peft/tuners/ia3.py` incorporate code adapted from https://github.com/microsoft/LoRA/blob/main/loralib/layers.py under the MIT License (`Copyright (c) Microsoft Corporation. All rights reserved.`). Both files retain Microsoft's copyright and MIT notices verbatim so `MANIFEST.json` remains a pristine byte-for-byte allowlist of upstream `v0.4.0`; the full MIT license text is provided at `licenses/MICROSOFT-LORA-MIT.txt` and documented in root `THIRD_PARTY_NOTICES.md`.
- Local method-specific code: none. MCITlib-owned tuners live in `mcitlib/tuners/`.
- DoRA: not included in v4 (NB-1); no DoRA patch is applied.
- Patches: none currently. Any future generic hook must be stored under `patches/` and applied by `tools/check_third_party.py`.

Reproduce the original files:

```bash
git clone https://github.com/huggingface/peft /tmp/mcitlib-upstream-peft
git -C /tmp/mcitlib-upstream-peft archive v0.4.0 src/peft LICENSE | \
  tar -x -C third_party/peft
mv third_party/peft/src/peft third_party/peft/peft
rmdir third_party/peft/src
```
