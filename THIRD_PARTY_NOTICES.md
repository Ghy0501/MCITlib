# Third-Party Notices and Upstream Provenance

`MCITlib` is released under the **Apache License 2.0** (see [`LICENSE`](LICENSE)). All `MCITlib`-authored source files carry machine-readable `SPDX-License-Identifier` headers (verified in CI via `python tools/add_spdx.py --check`), while modified upstream files retain their original copyright and license headers first.

This inventory documents the exact distribution status, copyright attribution, upstream license, and in-repo / wheel paths of every third-party component referenced by `MCITlib v4.0.0`.

---

## 1. Bundled / Vendored Third-Party Code (Licenses Retained In-Repo and in Wheel)

| Component | Upstream Source & Copyright | Upstream License | In-Repo & Package Location / Retained License |
| --- | --- | --- | --- |
| **LLaVA** | [haotian-liu/LLaVA](https://github.com/haotian-liu/LLaVA) (`31cceb8` & `dcda07fb`, Copyright 2023 Haotian Liu; training scripts also carry FastChat / Stanford Alpaca Copyright 2023 Rohan Taori et al., Apache-2.0; `third_party/LLaVA/llava/eval/m4c_evaluator.py` retains `Copyright (c) Facebook, Inc. and its affiliates.`) | Apache-2.0 | Source repo: `third_party/LLaVA/` ([`LICENSE`](third_party/LLaVA/LICENSE), [`UPSTREAM.md`](third_party/LLaVA/UPSTREAM.md), verified by `MANIFEST.json`).<br>Package & wheel: `mcitlib/backbones/llava/snapshots/dcda07fb/` ([`LICENSE`](mcitlib/backbones/llava/snapshots/dcda07fb/LICENSE), [`NOTICE`](mcitlib/backbones/llava/snapshots/dcda07fb/NOTICE)), `mcitlib/backbones/llava/{standard_train.py,moe_train.py,trainer.py}`, and `mcitlib/methods/_{disco,hide,modalprompt,sefe}/llava_overrides/`. |
| **Hugging Face Transformers (`v4.37.2`)** | [huggingface/transformers](https://github.com/huggingface/transformers/blob/v4.37.2/src/transformers/models/llama/modeling_llama.py) (`v4.37.2`, Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.) | Apache-2.0 | Package & wheel: `mcitlib/backbones/llava/snapshots/dcda07fb/language_model/modeling_llama.py` ([`NOTICE`](mcitlib/backbones/llava/snapshots/dcda07fb/NOTICE), [`LICENSE`](mcitlib/backbones/llava/snapshots/dcda07fb/LICENSE)) and `mcitlib/methods/_sefe/llava_overrides/language_model/modeling_llama.py` (Apache-2.0 base with SEFE MIT modifications and MCITlib Apache-2.0 integration edits; [`NOTICE`](mcitlib/methods/_sefe/NOTICE)). `mcitlib/methods/_keeplora/llava_overrides/language_model/modeling_llama.py` is a thin re-export wrapper importing from `dcda07fb`. |
| **PEFT (main codebase)** | [huggingface/peft](https://github.com/huggingface/peft) (`v0.4.0`, Copyright 2023-present the HuggingFace Inc. team) | Apache-2.0 (main license) | Source repo: `third_party/peft/` ([`LICENSE`](third_party/peft/LICENSE), [`UPSTREAM.md`](third_party/peft/UPSTREAM.md), byte-for-byte verified by `MANIFEST.json`). Main Apache-2.0 license applies to PEFT except for the Microsoft LoRA MIT portions noted immediately below. |
| **Microsoft LoRA (embedded inside vendored PEFT)** | [microsoft/LoRA](https://github.com/microsoft/LoRA/blob/main/loralib/layers.py) (Copyright (c) Microsoft Corporation. All rights reserved.) | **MIT** | Source repo: `third_party/peft/peft/tuners/lora.py` and `third_party/peft/peft/tuners/ia3.py` (original Microsoft copyright and MIT notices retained verbatim inside both files to preserve `third_party/peft/MANIFEST.json` verification). Full MIT License text bundled at [`licenses/MICROSOFT-LORA-MIT.txt`](licenses/MICROSOFT-LORA-MIT.txt) and in wheel `.dist-info/licenses/`. |
| **InternVL / InternViT** | [OpenGVLab/InternVL](https://github.com/OpenGVLab/InternVL) (Copyright (c) 2023 OpenGVLab) | MIT | Package & wheel: `mcitlib/backbones/internvl/intern_vit/` ([`LICENSE`](mcitlib/backbones/internvl/intern_vit/LICENSE)). |
| **SEFE** | Jinpeng Chen (Copyright (c) 2025 Jinpeng Chen) | MIT (with Apache-2.0 LLaVA and Transformers `v4.37.2` derivatives in `llava_overrides/`) | Package & wheel: `mcitlib/methods/sefe.py`, `mcitlib/methods/_sefe/` ([`LICENSE`](mcitlib/methods/_sefe/LICENSE), [`NOTICE`](mcitlib/methods/_sefe/NOTICE), [`eval_runners/LICENSE`](mcitlib/methods/_sefe/eval_runners/LICENSE)). |
| **SAME (adapted from PRISM)** | [LAMDA-CL/Prism](https://github.com/LAMDA-CL/Prism) (`fce5be6`, Copyright (c) 2026 LAMDA-CL) | MIT | Package & wheel: `mcitlib/methods/_same/` ([`LICENSE`](mcitlib/methods/_same/LICENSE)), `mcitlib/tuners/variants/same.py`, and [`docs/SAME-UPSTREAM-LICENSE.txt`](docs/SAME-UPSTREAM-LICENSE.txt) (see [`docs/same_sigma_provenance.md`](docs/same_sigma_provenance.md)). |
| **CoIN / MoELoRA & LLaVA-derived evaluation runners** | [zackschen/CoIN](https://github.com/zackschen/CoIN) (plus FastChat / Stanford Alpaca / LLaVA derivatives) | Apache-2.0 | Package & wheel: `mcitlib/backbones/llava/eval_runners/coin/` ([`LICENSE`](mcitlib/backbones/llava/eval_runners/coin/LICENSE)), `mcitlib/methods/_{clmoe,disco,hide,moelora,mrlora,smolora}/eval_runners/LICENSE`, and `mcitlib/methods/_mrlora/router_results/LICENSE`. |

---

## 2. Upstream Source Acquisition Recipes (Materialized During Setup)

The two video backbones below are **not redistributed** as source trees in this repository or in the Python wheel; instead, `third_party/` ships pinned acquisition recipes, SHA-256 source manifests, and minimal runtime patches that materialize the upstream files (including each project's original `LICENSE`) when preparing the video runtime environment.

| Component | Upstream Source | Upstream License | Recipe & Documentation |
| --- | --- | --- | --- |
| **Video-LLaVA** | [PKU-YuanGroup/Video-LLaVA](https://github.com/PKU-YuanGroup/Video-LLaVA) (`b6534e7`) | Apache-2.0 | [`third_party/Video-LLaVA/UPSTREAM.md`](third_party/Video-LLaVA/UPSTREAM.md), [`docs/video-dependencies.md`](docs/video-dependencies.md) |
| **VideoLLaMA2** | [DAMO-NLP-SG/VideoLLaMA2](https://github.com/DAMO-NLP-SG/VideoLLaMA2) (`1c89aeb`) | Apache-2.0 | [`third_party/VideoLLaMA2/UPSTREAM.md`](third_party/VideoLLaMA2/UPSTREAM.md), [`docs/video-dependencies.md`](docs/video-dependencies.md) |

---

## 3. MCITlib-Authored Implementations (No Upstream Source Redistributed)

The continual learning methods below are implemented in `MCITlib`-authored source files under **Apache-2.0** without redistributing upstream source repositories. Upstream reference licenses are noted for provenance:

| Method | Upstream Reference | Upstream License | MCITlib Implementation & Notes |
| --- | --- | --- | --- |
| **O-LoRA** | [cmnfriend/O-LoRA](https://github.com/cmnfriend/O-LoRA) (Copyright (c) 2023 Xiao Wang) | **MIT** | `mcitlib/methods/olora.py`, `mcitlib/tuners/variants/olora.py` (Apache-2.0 MCITlib implementation; no upstream O-LoRA source distributed) |
| **DGG** | [lisongze/DGG](https://github.com/lisongze/DGG) (`f0c7d20`) | Apache-2.0 | `mcitlib/methods/dgg.py`, `mcitlib/methods/_dgg/` (see [`docs/dgg.md`](docs/dgg.md)) |
| **Octopus** | [Fxmangd/Octopus](https://github.com/Fxmangd/Octopus) (`ea6c2a3`) | Apache-2.0 (declared in README/setup; no root LICENSE file) | `mcitlib/methods/octopus.py`, `mcitlib/methods/_octopus/` (see [`docs/octopus.md`](docs/octopus.md)) |
| **PCLR** | [SII-HITclearlove777/PCLR](https://github.com/SII-HITclearlove777/PCLR) (`d77497e`) | README states Apache-2.0; no root `LICENSE` file | Independent implementation in `mcitlib/methods/pclr.py` from the ICLR 2026 paper; no upstream source distributed (see [`docs/pclr.md`](docs/pclr.md)) |
| **SiGMA** | [pgh2874/SiGMA-Multimodal-Continaul-Instruction-Tuning](https://github.com/pgh2874/SiGMA-Multimodal-Continaul-Instruction-Tuning) (`e288d43`) | Unspecified (no top-level `LICENSE` file) | Independent implementation in `mcitlib/methods/sigma.py` from the paper; no upstream source distributed (see [`docs/same_sigma_provenance.md`](docs/same_sigma_provenance.md)) |

Native `MCITlib` baselines and methods (`LoRA-FT`, `Experience Replay`, `KeepLoRA`, `CL-MoE`, `HiDe`, `DISCO`, `SMoLoRA`, `MR-LoRA`, `ModalPrompt`) are implemented within `MCITlib` under Apache-2.0 (with any LLaVA-derived evaluation/override files retaining their original upstream Apache-2.0 notices). Pretrained model weights and benchmark datasets remain subject to their respective upstream terms.

---

## 4. Python Wheel Distribution Scope

The built Python wheel (`mcitlib`) packages the `mcitlib/` Python modules together with all applicable license texts and notices:

- **Wheel metadata (`mcitlib-*.dist-info/licenses/`):** `LICENSE`, `THIRD_PARTY_NOTICES.md`, `licenses/MICROSOFT-LORA-MIT.txt`, `docs/SAME-UPSTREAM-LICENSE.txt`, and the bundled third-party `LICENSE` / `NOTICE` files for InternViT, SEFE, SAME, LLaVA/Transformers (`dcda07fb`), and CoIN/eval runners.
- **In-package license and notice files (`mcitlib/`):** `mcitlib/backbones/internvl/intern_vit/LICENSE`, `mcitlib/backbones/llava/snapshots/dcda07fb/{LICENSE,NOTICE}`, `mcitlib/backbones/llava/eval_runners/coin/LICENSE`, `mcitlib/methods/_same/LICENSE`, `mcitlib/methods/_sefe/{LICENSE,NOTICE}`, `mcitlib/methods/_sefe/eval_runners/LICENSE`, `mcitlib/methods/_{clmoe,disco,hide,moelora,mrlora,smolora}/eval_runners/LICENSE`, and `mcitlib/methods/_mrlora/router_results/LICENSE`.
- **Source-repository-only directories:** Vendored `third_party/LLaVA/` and `third_party/peft/` snapshots (and the `third_party/Video-LLaVA/` and `third_party/VideoLLaMA2/` acquisition recipes) are distributed in the Git source repository rather than inside the `mcitlib` Python wheel.
