# Documentation Index

## User Guides

| Topic | Guide |
| --- | --- |
| Overview, installation, and quick start | [README](README.md) |
| Step-by-step setup, weights, and first run | [Public quick start](docs/public-start.md) |
| Dataset sources and directory layout | [Benchmark inputs](docs/benchmark-inputs.md) |
| Tiny single-example verification (images) | [First image score](docs/first-score-images.md) |
| Tiny single-example verification (video) | [First video score](docs/first-score-video.md) |
| CL-VISTA video training, generation, and scoring | [Video runtime](docs/video-runtime.md) |
| Video worker installation details | [Video dependencies](docs/video-dependencies.md) |
| InternVL backbone geometry and prerequisites | [InternVL guide](docs/internvl.md) |
| Configuration hierarchy, paths, and GPU scaling | [Configuration](docs/configuration.md) |
| Runtime checks and common issues | [Troubleshooting](docs/troubleshooting.md) |

## Method Notes & Evaluation Protocols

| Topic | Guide |
| --- | --- |
| OLoRA, DISCO, and HiDe implementation notes | [Implementation contract](docs/llava_implementation.md) |
| Training entry behavior and repairs | [Training behavior](docs/training_entry_repairs.md) |
| PCLR rank pools and consolidation | [PCLR](docs/pclr.md) |
| SAME routing and SiGMA task adapters | [SAME and SiGMA](docs/same_sigma_provenance.md) |
| Octopus history and GPWC orthogonalization | [Octopus](docs/octopus.md) |
| DGG gradient guidance and replay | [DGG](docs/dgg.md) |
| MR-LoRA routed evaluation protocol | [MR-LoRA evaluation](docs/mrlora_ucit_evaluation.md) |

## Maintainer & Internal References

| Topic | Guide |
| --- | --- |
| Adding or porting a method / backbone | [Method porting guide](docs/backbone-baseline-porting.md) |
| CPU and model CI checks | [CI](docs/ci.md) |
| Explicit four-GPU validation profile | [Four-GPU validation profile](docs/four_gpu_validation.md) |
| InternVL batch queue reference | [InternVL sample validation](docs/internvl_sample_validation.md) |
| Batch queue reports and summaries | [Reports](docs/reports.md), [Summaries](docs/summary.md) |
| Batch queue handoff tool | [Handoff](docs/validation-handoff.md) |
| Offline video preparation | [Offline preparation](preparations/other_backbones/README.md) |

> **Note**: Keep local configs, checkpoints, logs, and results outside Git (`configs/paths.yaml`, `logs/`, `results/`, `reports/` are gitignored).
