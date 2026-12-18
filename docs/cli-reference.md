# CLI Reference

`mcitlib` is the single entry point to the library. Every command is also available as
`python -m mcitlib.cli <command>`. Run `mcitlib <command> --help` for the authoritative, installed
version of any table below.

```text
mcitlib {list,config,doctor,smoke,train,eval,metrics,efficiency,report}
```

| Command | Purpose | Needs GPUs |
| --- | --- | --- |
| [`list`](#mcitlib-list) | print the method / backbone / benchmark compatibility matrix | no |
| [`config`](#mcitlib-config) | validate or inspect expanded method configuration | no |
| [`doctor`](#mcitlib-doctor) | check environment, GPUs, imports, inputs, and prerequisites | optional |
| [`smoke`](#mcitlib-smoke) | preview or run a strictly bounded LoRA-FT smoke test | with `--execute` |
| [`train`](#mcitlib-train) | build or run a continual learning sequence | with no `--dry-run` |
| [`eval`](#mcitlib-eval) | build or run evaluation | with no `--dry-run` |
| [`metrics`](#mcitlib-metrics) | compute continual learning metrics | no |
| [`efficiency`](#mcitlib-efficiency) | summarize wall-clock, GPU-hours, and throughput | no |
| [`report`](#mcitlib-report) | export a read-only run summary snapshot | no |

`list`, `config`, `metrics`, `efficiency`, and `report`, and `train`/`eval` under `--dry-run`, run on
CPU without model weights or datasets. Only the core package (PyYAML) is required.

## Identifiers

Arguments shared across commands take registry identifiers. `mcitlib list` prints every valid
combination.

| Argument | Accepted values |
| --- | --- |
| `--backbone` | `llava`, `internvl`, `videollava`, `videollama2` |
| `--method` | `lora_ft`, `replay`, `moelora`, `mrlora`, `olora`, `clmoe`, `disco`, `hide`, `smolora`, `modalprompt`, `sefe`, `keeplora`, `pclr`, `same`, `sigma`, `dgg`, `octopus` |
| `--benchmark` | sequential: `ucit`, `mllm_dcl`, `mllm_acl`, `cl_vista`; evaluation suites: `general`, `general_video` |

Image backbones (`llava`, `internvl`) pair with `ucit`, `mllm_dcl`, `mllm_acl`, and `general`; video
backbones (`videollava`, `videollama2`) pair with `cl_vista` and `general_video`.

## Shared options

`train`, `eval`, and `doctor` accept the following groups.

### Model and benchmark

| Option | Description |
| --- | --- |
| `--backbone BACKBONE` | backbone id |
| `--method METHOD` | continual learning method id (see `mcitlib list`) |
| `--benchmark BENCHMARK` | continual benchmark or evaluation suite |
| `--sequence {train,router}` | sequence type (MR-LoRA uses `router`) |

### Hardware and execution

| Option | Description |
| --- | --- |
| `--gpus GPUS` | comma-separated GPU IDs (e.g. `0`, `0,1`, `0,1,2,3`); effective batch size is preserved automatically |
| `--per-device-batch-size N` | override per-GPU training micro-batch size while keeping global batch size fixed |
| `--no-gradient-checkpointing` | disable gradient checkpointing during training, except for SMoLoRA, which always enables it |
| `--master-port PORT` | DeepSpeed rendezvous port (default `9001`, or `MCITLIB_MASTER_PORT`) |
| `--dry-run` | print planned commands as JSON without running |
| `--resume` | skip steps with completed markers (`train`, `eval`) |
| `--validation-fixes` | use repaired image plans for ModalPrompt, MR-LoRA, KeepLoRA, DISCO and HiDe by default |
| `--octopus-stage1-root` | image Octopus training only. Reuse completed Stage1 checkpoints from the supplied original root with a new output tree. See [checkpoint recovery](image-recovery.md). |

### Paths and outputs

| Option | Description |
| --- | --- |
| `--paths PATHS` | image path configuration YAML (e.g. `configs/paths.yaml`) |
| `--config-root DIR` | override config directory (default `<project>/configs`) |
| `--run-dir DIR` | directory for logs and resume markers under `logs_root` |

### Video (`cl_vista`, `general_video`)

| Option | Description |
| --- | --- |
| `--video-node JSON` | node-local JSON binding for video models and datasets |
| `--video-run-id ID` | run identifier for video checkpoints and results |
| `--skip-score` | defer video judge scoring (`general_video` multiple-choice scoring still runs) |

## `mcitlib list`

Prints the full compatibility matrix as a tab-separated table with columns `method`, `backbone`,
`benchmark`, `supported`, `environment`, and `note`. Takes no arguments.

```bash
mcitlib list
```

## `mcitlib config`

Offline configuration inspection. Two subcommands:

| Subcommand | Description |
| --- | --- |
| `validate` | validate every task, router, and command reference |
| `expand --task TASK [--sequence {train,router}]` | show one expanded task as JSON |

```bash
mcitlib config validate --backbone llava --method lora_ft --benchmark mllm_dcl
mcitlib config expand   --backbone llava --method lora_ft --benchmark mllm_dcl --task 1
```

## `mcitlib doctor`

Checks the runtime profile, imports, tokenizers, GPU visibility, input paths, and stage data flow
before a run.

| Option | Description |
| --- | --- |
| `--skip-gpu` | skip CUDA checks (for CPU-only verification) |
| `--skip-entrypoints` | skip launching subprocess import checks |
| `--json` | emit a machine-readable JSON report |

Plus the shared *model and benchmark*, *hardware*, and *video* groups above.

```bash
mcitlib doctor --backbone llava --method lora_ft --benchmark mllm_dcl --gpus 0,1
mcitlib doctor --backbone llava --method lora_ft --benchmark mllm_dcl --skip-gpu --json
```

## `mcitlib smoke`

A strictly bounded LoRA-FT run that exercises the end-to-end training path on a handful of records.
Previews by default; add `--execute` to run `doctor` first and execute only on success.

| Option | Description |
| --- | --- |
| `--backbone {llava,internvl}` | backbone to smoke-test |
| `--benchmark {ucit,mllm_dcl,mllm_acl}` | benchmark to smoke-test |
| `--run-dir DIR` | **required**; new directory under `logs_root`, parent must exist |
| `--adapter-dir DIR` | existing parent for new `Task1_llava_lora` weights (may be external) |
| `--samples N` | first training records, 1..8 (default 4) |
| `--max-steps N` | training steps, 1..3 (default 1) |
| `--gpus GPUS`, `--master-port PORT`, `--paths PATHS` | as in the shared groups |
| `--execute` | run full `doctor`, then execute only on success |

```bash
mcitlib smoke --backbone llava --benchmark mllm_dcl --run-dir logs/smoke1 --gpus 0 --execute
```

## `mcitlib train`

Builds or runs a continual learning sequence over the benchmark's task order.

| Option | Description |
| --- | --- |
| `--task TASK` | run only task index (1-based) |

Plus all shared groups. Use `--dry-run` to print the plan as JSON, and `--resume` to continue an
interrupted sequence without repeating completed stages.

```bash
mcitlib train --backbone llava --method lora_ft --benchmark mllm_dcl --gpus 0,1 --resume
mcitlib train --backbone llava --method sefe    --benchmark ucit     --gpus 0,1 --dry-run
```

## `mcitlib eval`

Runs evaluation for a continual benchmark or a general-capability suite.

| Option | Description |
| --- | --- |
| `--after-task N` | evaluate after this task (1-based), or `0` for base-model `general_video` evaluation |
| `--source-benchmark B` | source continual benchmark whose checkpoint/config is evaluated on general benchmarks (`ucit`, `mllm_dcl`, `mllm_acl`) |
| `--model-path PATH` | checkpoint override for general benchmarks |
| `--model-base PATH` | base model path for general evaluation |
| `--num-chunks N` | number of parallel evaluation chunks |

Plus all shared groups.

```bash
mcitlib eval --backbone llava --method lora_ft --benchmark mllm_dcl --gpus 0,1
mcitlib eval --backbone llava --method lora_ft --benchmark general --source-benchmark mllm_dcl --gpus 0,1
```

## `mcitlib metrics`

Computes Mean Finetune Accuracy (MFT), Mean Final Accuracy (MFN), Mean Average Accuracy (MAA), and
Backward Transfer (BWT) from a lower-triangular accuracy matrix.

| Option | Description |
| --- | --- |
| `--run-dir DIR` | matrix JSON or CoIN results directory |
| `--backbone`, `--method`, `--benchmark`, `--paths` | resolve `<results_root>/<backbone>/<method>/<benchmark>` instead |
| `--output FILE` | also write the complete result as JSON |
| `--include-efficiency` | attach time, GPU-hour, and throughput telemetry when run logs are available |
| `--efficiency-run-dir DIR` | override log run directory (repeatable) for `--include-efficiency` |

```bash
mcitlib metrics --backbone llava --method lora_ft --benchmark mllm_dcl --paths configs/paths.yaml
```

## `mcitlib efficiency`

Summarizes wall-clock, GPU-hours, and throughput from run markers. GPU-hours are
`sum(step_duration_seconds * allocated_gpus) / 3600`; CPU-only merge, scoring, and auxiliary steps
count zero GPUs.

| Option | Description |
| --- | --- |
| `--run-dir DIR` | run directory containing `.mcitlib/steps`, a steps directory, or an efficiency JSON (repeatable) |
| `--backbone`, `--method`, `--benchmark`, `--paths` | resolve the log run directory for one method |
| `--all-methods` | summarize all methods with recorded steps for `--benchmark` and `--backbone` |
| `--gpu-model NAME` | optional GPU model name to record in hardware provenance |
| `--format {json,markdown}` | stdout output format (default `json`) |
| `--output FILE` / `--markdown FILE` | write the JSON report / Markdown table to a file |

```bash
mcitlib efficiency --backbone llava --benchmark mllm_dcl --paths configs/paths.yaml \
  --all-methods --format markdown
```

## `mcitlib report`

Exports a read-only run summary snapshot into a separate directory.

| Option | Description |
| --- | --- |
| `--run-dir DIR` | **required**; validation queue directory containing `state.json` |
| `--output-dir DIR` | **required**; separate directory for report artifacts |

```bash
mcitlib report --run-dir logs/dcl_lora_ft --output-dir reports/dcl_lora_ft
```

## Environment variables

| Variable | Effect |
| --- | --- |
| `MCITLIB_MASTER_PORT` | default DeepSpeed rendezvous port when `--master-port` is omitted |
| `MCITLIB_REQUIRE_FULL_ENV` | fail instead of skipping when a runtime profile is incomplete (used in CI) |
| `MCITLIB_REQUIRE_DEEPSPEED` | fail instead of skipping when DeepSpeed is unavailable (used in CI) |

## Extension interfaces

Methods implement `ContinualMethod` and backbones implement `BackboneAdapter`; both are registered in
`mcitlib/registry.py` and become visible to every command above, including `mcitlib list`. See the
[porting guide](backbone-baseline-porting.md) for the full procedure and the
[contribution guide](../CONTRIBUTING.md) for the review checklist.
