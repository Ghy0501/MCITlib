# Third-Party Notices and Upstream Provenance

`MCITlib` is released under the **Apache License 2.0** (see [`LICENSE`](LICENSE)). All `MCITlib`-authored source files carry machine-readable `SPDX-License-Identifier: Apache-2.0` headers (verified in CI via `python tools/add_spdx.py --check`), while modified upstream files retain their original copyright and license headers first.

This inventory documents the exact distribution status and upstream license of every third-party component referenced by `MCITlib v4.0.0`.

---

## 1. Bundled / Vendored Third-Party Code (Licenses Retained In-Repo)

| Component | Upstream Source | Upstream License | In-Repo Location & Retained License |
| --- | --- | --- | --- |
| **LLaVA** | [haotian-liu/LLaVA](https://github.com/haotian-liu/LLaVA) (`31cceb8`) | Apache-2.0 | `third_party/LLaVA/` ([`LICENSE`](third_party/LLaVA/LICENSE), [`UPSTREAM.md`](third_party/LLaVA/UPSTREAM.md)) |
| **PEFT** | [huggingface/peft](https://github.com/huggingface/peft) (`v0.4.0`) | Apache-2.0 | `third_party/peft/` ([`LICENSE`](third_party/peft/LICENSE), [`UPSTREAM.md`](third_party/peft/UPSTREAM.md)) |
| **InternVL / InternViT** | [OpenGVLab/InternVL](https://github.com/OpenGVLab/InternVL) (Copyright (c) 2023 OpenGVLab) | MIT | `mcitlib/backbones/internvl/intern_vit/` ([`LICENSE`](mcitlib/backbones/internvl/intern_vit/LICENSE)) |
| **SEFE** | Jinpeng Chen (Copyright (c) 2025 Jinpeng Chen) | MIT | `mcitlib/methods/_sefe/` ([`LICENSE`](mcitlib/methods/_sefe/LICENSE), [`eval_runners/LICENSE`](mcitlib/methods/_sefe/eval_runners/LICENSE)) |
| **CoIN / MoELoRA & LLaVA-derived runners** | [zackschen/CoIN](https://github.com/zackschen/CoIN) (plus FastChat / Stanford Alpaca / LLaVA derivatives) | Apache-2.0 | `mcitlib/backbones/llava/eval_runners/coin/` ([`LICENSE`](mcitlib/backbones/llava/eval_runners/coin/LICENSE)) and method `eval_runners/LICENSE` files |
| **SAME (adapted from PRISM)** | [LAMDA-CL/Prism](https://github.com/LAMDA-CL/Prism) (`fce5be6`) | MIT | [`docs/SAME-UPSTREAM-LICENSE.txt`](docs/SAME-UPSTREAM-LICENSE.txt) (see [`docs/same_sigma_provenance.md`](docs/same_sigma_provenance.md)) |

---

## 2. Upstream Source Acquisition Recipes (Materialized During Setup)

The two video backbones below are **not redistributed** as source trees in this repository; instead, `third_party/` ships pinned acquisition recipes, SHA-256 source manifests, and minimal runtime patches that materialize the upstream files (including each project's original `LICENSE`) when preparing the video runtime environment.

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
