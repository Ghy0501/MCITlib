# Changelog

All notable changes to `MCITlib` are documented in this file. The entry for `v4.0.0` lists the
improvements and extensions made since the prototype described in the preprint
[arXiv:2508.07307](https://arxiv.org/abs/2508.07307), which was presented on the non-archival track of
the ICCV 2025 Multimodal Continual Learning (MCL) Workshop.

## v4.0.0

Released on branch [`main`](https://github.com/Ghy0501/MCITlib/tree/main), tagged
[`v4.0.0`](https://github.com/Ghy0501/MCITlib/releases/tag/v4.0.0).

`v4.0.0` is a full modular redesign. Earlier releases shipped one copy of an upstream MLLM codebase per
method; `v4.0.0` decouples continual learning algorithms from backbones behind two interfaces
(`ContinualMethod` and `BackboneAdapter`), an installable Python package, and a single command-line
interface.

### Scope

| | v1 (preprint prototype) | v3 | v4.0.0 |
| --- | --- | --- | --- |
| Continual learning methods | 8 | 12 | **17** |
| MLLM backbones | 2 image | 4 (2 image, 2 video) | 4 (2 image, 2 video) |
| Sequential MCIT benchmarks | 3 | 4 | 4 |
| General-capability suites | — | — | **2** (4 image, 5 video benchmarks) |
| Entry point | per-method shell scripts | per-method shell scripts | **packaged CLI** (`mcitlib`) |
| Pinned runtime profiles | 1 | 1 | **6** |
| Root open-source license | none | none | **Apache-2.0** |

### Added

- **Nine CLI commands** (`list`, `config`, `doctor`, `smoke`, `train`, `eval`, `metrics`, `efficiency`,
  `report`) replacing per-method shell scripts with hard-coded paths. See
  [CLI reference](docs/cli-reference.md).
- **Five new continual learning methods** beyond `v3`: SAME, SiGMA, PCLR, DGG, and Octopus.
- **Two general-capability evaluation suites**: `general` (POPE, MME, MMBench, SEED-Bench) and
  `general_video` (MVBench, NExT-QA, LongVideoBench, MMBench-Video, MMVU), scored under one protocol
  alongside the sequential benchmarks.
- **Six pinned runtime profiles** under `envs/` (default image pipeline, SEFE/KeepLoRA, ModalPrompt,
  Video-LLaVA, VideoLLaMA2, and a local evaluation judge) so that methods requiring incompatible
  `transformers`, `peft`, and `deepspeed` versions coexist in one repository.
- **Layered YAML configuration** with a single `paths.yaml` binding for every model, dataset,
  checkpoint, and log location, plus `mcitlib config validate` and `mcitlib config expand` for offline
  verification without GPUs or data. See [Configuration](docs/configuration.md).
- **Hardware-independent scheduling**: given any GPU list via `--gpus`, the runner adapts per-device
  batch size, gradient accumulation, and evaluation sharding to keep the effective global batch size
  invariant, and fails early when that is impossible.
- **Resumable execution** via `--resume` step markers and `--dry-run` plan previews on `train` and
  `eval`.
- **Efficiency telemetry** (`mcitlib efficiency`): wall-clock, GPU-hours, and throughput derived from
  run markers, with CPU-only steps excluded from GPU-hour accounting.
- **Test suite and continuous integration**: a `pytest` suite plus GitHub Actions jobs for linting,
  offline planning across all 17 methods, integration tests under two `transformers` versions, SPDX
  header checks, and vendored third-party manifest checks. See [CI and testing](docs/ci.md).
- **Online documentation portal** at <https://ghy0501.github.io/MCITlib/>, including a results
  leaderboard generated from recorded runs.
- **Contribution guide** ([`CONTRIBUTING.md`](CONTRIBUTING.md)) and a method/backbone porting guide
  ([`docs/backbone-baseline-porting.md`](docs/backbone-baseline-porting.md)).

### Licensing and attribution

- **Root [`LICENSE`](LICENSE) added (Apache-2.0)**; earlier releases carried no root license file.
- `SPDX-License-Identifier` headers added to all `MCITlib`-authored source files, with presence
  enforced in CI by `tools/add_spdx.py --check`.
- [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) added, documenting the distribution status,
  copyright, upstream license, and in-repo/wheel path of every third-party component.
- Vendored upstream trees (`third_party/LLaVA`, `third_party/peft`) pinned and verified byte-for-byte
  against SHA-256 manifests by `tools/check_third_party.py` in CI.
- Unused AGPLv3 xformers files removed from the vendored LLaVA tree so that no AGPLv3 code is
  redistributed.
- Video-LLaVA and VideoLLaMA2 converted from redistributed source trees to pinned, setup-time
  acquisition recipes that materialize upstream files together with their original licenses.
- Python wheel declares `License-Expression: Apache-2.0 AND MIT AND BSD-3-Clause` and bundles every
  applicable license text, verified by `tests/core/test_packaging_cpu.py`.

### Changed

- Continual PEFT modules shared across methods (the mixture-of-experts LoRA tuner and its variants) are
  implemented once in `mcitlib/tuners/` and registered through a single hook instead of being copied
  into each method directory.
- Evaluation metrics (MFT, MFN, MAA, BWT) are computed from a single lower-triangular accuracy matrix
  by `mcitlib metrics` rather than by per-method scripts.

## v3

Added Video-LLaVA and VideoLLaMA2 backbones, the CL-VISTA video benchmark, and four methods
(Replay, SMoLoRA, MR-LoRA, KeepLoRA) on top of the preprint prototype. Still organized as one upstream
codebase copy per method, with no root license file, packaged CLI, test suite, or CI.

## v1

Initial public release accompanying [arXiv:2508.07307](https://arxiv.org/abs/2508.07307): 8 continual
learning methods (LoRA-FT, MoELoRA, O-LoRA, CL-MoE, SEFE, HiDe, DISCO, ModalPrompt) on the LLaVA-1.5-7B
and InternVL-Chat-7B backbones, across the UCIT, MLLM-DCL, and MLLM-ACL benchmarks.
