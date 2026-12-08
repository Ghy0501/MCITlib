# Documentation Index

## User Guides

| Topic | Guide |
| --- | --- |
| Overview, installation, and quick start | [README](README.md) |
| Every CLI command, option, and identifier | [CLI reference](docs/cli-reference.md) |
| Step-by-step setup, weights, and first run | [Public quick start](docs/public-start.md) |
| Dataset sources and directory layout | [Benchmark inputs](docs/benchmark-inputs.md) |
| Tiny single-example verification (images) | [First image score](docs/first-score-images.md) |
| Tiny single-example verification (video) | [First video score](docs/first-score-video.md) |
| CL-VISTA training and scoring, general video evaluation | [Video runtime](docs/video-runtime.md) |
| Video worker installation details | [Video dependencies](docs/video-dependencies.md) |
| InternVL backbone geometry and prerequisites | [InternVL guide](docs/internvl.md) |
| Configuration hierarchy, paths, and GPU scaling | [Configuration](docs/configuration.md) |
| Image run timing, GPU-hours, and throughput | [Run efficiency](README.md#run-efficiency) |
| Runtime checks and common issues | [Troubleshooting](docs/troubleshooting.md) |

## Method Notes & Evaluation Protocols

| Topic | Guide |
| --- | --- |
| OLoRA, DISCO, and HiDe implementation notes | [Implementation contract](docs/llava_implementation.md) |
| Image training entry behavior | [Training behavior](docs/training_entry_repairs.md) |
| PCLR rank pools and consolidation | [PCLR](docs/pclr.md) |
| SAME routing and SiGMA task adapters | [SAME and SiGMA](docs/same_sigma_provenance.md) |
| Octopus history and GPWC orthogonalization | [Octopus](docs/octopus.md) |
| DGG gradient guidance and replay | [DGG](docs/dgg.md) |
| MR-LoRA routed evaluation protocol | [MR-LoRA evaluation](docs/configuration.md#mr-lora-routed-image-evaluation) |

## Development and reporting

| Topic | Guide |
| --- | --- |
| Reporting issues and opening pull requests | [Contributing](CONTRIBUTING.md) |
| Adding or porting a method / backbone | [Method porting guide](docs/backbone-baseline-porting.md) |
| CPU and model CI checks | [CI](docs/ci.md) |
| Validation report and training-profile export | [Run reports](docs/reports.md) |
