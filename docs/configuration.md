# Configuration

Method configurations use shared task data, ordered command templates, and method/benchmark/task differences. The loader expands these files into the structure used by the runner. Expanded YAML is also accepted. Paths and command order follow the selected configuration. No model, GPU, or private data is needed to inspect or validate the configuration:

```bash
mcitlib config validate --json
mcitlib config expand --method lora_ft --benchmark ucit --task 1
mcitlib config expand --method mrlora --benchmark mllm_dcl --task 3 --sequence router
# Equivalent standalone entry point:
python -m mcitlib.config.cli validate --json
```

Use `--config-root` to inspect another config directory. A relative path is resolved from the project root; an absolute path can point to an external directory. Validation checks every registered method, benchmark and task, the router tasks, template and reference expansion, task coverage, and recorded command fields. It does not execute commands, check the model environment or data, or compare the compatibility JSON files with the YAML. `expand` shows the selected merged task and recorded argv before runner transformations such as script aliases, GPU assignment, path resolution and merge steps. For general image evaluation, `mcitlib eval --benchmark general --source-benchmark ucit --after-task 3` selects the task-3 UCIT checkpoint for the chosen method. Valid source benchmarks are `ucit`, `mllm_dcl` (default) and `mllm_acl`. Omitting `--after-task` selects the source benchmark's final checkpoint. Inspect the corresponding source task with `config expand`.

## Files and precedence

- `configs/common/tasks.yaml` holds the shared model, source path patterns and benchmark task data. `datasets.task_N` references point to these shared benchmark entries. A method can override fields of its current task separately.
- `configs/common/commands.yaml` holds named ordered argv templates and shared consecutive option fragments. `{use: fragment_name}` inserts a fragment in place. The names describe options; they do not determine the method or execution order.
- `configs/methods/<method>.yaml` uses a declarative `eval_matrix` (per-benchmark defaults plus compact task overrides such as `start_order`, `flip_chunks`, or `model_set`) for triangular evaluation cells, keeping exact expanded commands alongside method metadata, `task_defaults` for each benchmark, individual task differences, and ordered command records. An individual command's `set` mapping changes only named option values in its template. `--flag#2` selects a second occurrence of the same option, if needed. Unknown templates, fragments, references and option overrides fail during loading.
- `configs/common/provenance.yaml` and method `source_metadata` hold configuration annotations and aliases. Runtime path roots and mappings belong in the machine paths file.
- `configs/backbones`, `configs/benchmarks`, `configs/paths*.yaml` and the existing compatibility JSON files keep their roles. Local path roots and mappings are configured through `PathResolver` and the paths file, not through configuration annotations.

The loader still applies defaults, backbone, benchmark, method, task, and explicit API overrides in that order. Within each compact method the common task, benchmark `task_defaults`, and task-specific differences are merged before command references are expanded. Read a method with `mcitlib.config.loader.read_yaml`, or use `load_layered_config`; direct `yaml.safe_load` exposes the compact source, not the expanded method. `read_yaml` is cached in each process; restart it or call `read_yaml.cache_clear()` after editing files.

## Changing parameters

For example, `configs/methods/lora_ft.yaml` has a shared `overrides.llava.ucit.task_defaults.train_config` with `rank`, `lr`, `batch_size`, `epoch`, and `grad_acc`. Editing one changes the corresponding `--lora_r`, `--learning_rate`, `--per_device_train_batch_size`, `--num_train_epochs`, or `--gradient_accumulation_steps` when its template references that field. Put a value under an individual `task_N.train_config` to override it for that task. A command may explicitly override a template option with `set`; inspect `config expand` after editing to see its final recorded argv. Option values which are not linked to a task field are maintained in the shared fragment/template or the command's `set`, not inferred from similarly named values. For example, `--lora_alpha` is an independent value; changing `rank` does not implicitly change it.

References have the form `@{task.train_config.lr}`, `@{task.eval_config.model_path}`, or `@{datasets.task_1.data_config.test_path}`. They interpolate the selected merged task or common benchmark dataset as strings while retaining exact argv positions. The syntax is separate from `${model_root}`, `${data_root}`, `${ckpt_root}` and the other path placeholders, which are resolved later by the existing path resolver. Training output and evaluation model paths are independent even where their initial values match.

The public `load_layered_config(..., cli_overrides=...)` API applies those overrides **after** recorded command references have been expanded. Consequently, an API-only override of `train_config` or `eval_config` does not rewrite a previously expanded argv; edit the compact source or explicitly override the command too. This API is separate from the runtime GPU, model-path and path-resolver options.

Some extra stages, including KeepLoRA gradient/weight extraction, read files such as `configs/data_configs/...`, `configs/model_configs/...` and `configs/train_configs/...` directly through their `--data-config`, `--model-config` or `--train-config` arguments. Editing YAML does not update those compatibility JSON files. If an experiment changes a value consumed by such a stage, inspect and update its referenced JSON as well, and validate the resulting complete plan. The command templates record the JSON arguments and their ordering.

For image benchmarks, `--validation-fixes` (`validation_fixes=True` in the runner API) is enabled by default across `doctor`, `train` and `eval`, activating ModalPrompt continuation and the distinct UCIT task-2 output on LLaVA, KeepLoRA's stage-2 Med evaluation on MLLM-DCL, and the MR-LoRA protocol below. Pass `--no-validation-fixes` only when explicitly reproducing historical v3 plans.

## MR-LoRA routed image evaluation

On UCIT and MLLM-DCL, run the full expert sequence before the router sequence. For example, with the required expert and router inputs mapped in your paths file:

```bash
mcitlib train --method mrlora --benchmark ucit --sequence train \
  --paths configs/paths.yaml --validation-fixes
mcitlib train --method mrlora --benchmark ucit --sequence router \
  --paths configs/paths.yaml --validation-fixes
mcitlib metrics --method mrlora --benchmark ucit --paths configs/paths.yaml
```

Every expert generates answers for every domain (6 × 6 on UCIT, 5 × 5 on MLLM-DCL). At each stage the router selects an expert for each question in the seen domains. The join uses the evaluated domain and question ID, and the domain scorer evaluates the selected answer. Routing records include the selected expert and any random fallback. The full expert pool includes later-stage experts even at earlier stages, so report these scores as **retrospective**.

Method-based metrics read `UCIT_router` or `DCL_router`. Expert results stay in `UCIT` or `DCL`. MLLM-ACL has expert and router training configurations, but the library does not produce an in-domain routed score matrix for those four tasks. With trained MLLM-ACL expert and router checkpoints, both LLaVA and InternVL support routed evaluation on the four general image datasets via `mcitlib eval --method mrlora --benchmark general --source-benchmark mllm_acl`. Use `--backbone` to select the matching checkpoint family.

## MLLM-ACL score matrices

For MLLM-ACL, `mcitlib metrics` requires a complete lower triangle in task order `OCR, Math, VP, APP`. The directory reader recognizes CoIN `Result.text` files, while the native Math evaluator writes a score CSV and APP produces a submission TSV for external scoring. After collecting the evaluated scores, put the ten values on the same scale in four rows of lengths 1, 2, 3 and 4 and pass that JSON array to `mcitlib metrics --benchmark mllm_acl --run-dir matrix.json`. A missing score leaves the matrix incomplete.

## Plan verification

Inspect the expanded command after every parameter change. Command inspection fields (`args`, `launcher`, `entry`, `positional`) are derived from the ordered argv and are not independent configuration sources.

## Flexible GPU scaling (`--gpus`)

For image training and evaluation, pass distinct physical GPU IDs via `--gpus` or `MCITLIB_GPUS` (for example `--gpus 0` or `--gpus 4,5,6,7`). The planner resizes chunked evaluation and the associated merge inputs to the selected GPU count. During training, it adjusts gradient accumulation and, when needed, the per-device batch size to preserve the effective batch:

```text
effective batch size = number of GPUs × per-device training batch size × gradient accumulation steps
```

Use `--per-device-batch-size N` to request a specific microbatch. The product of GPU count and `N` must divide the configured effective batch size. To disable gradient checkpointing during training, pass `--no-gradient-checkpointing`. SMoLoRA always enables it. Use the same options for the image `doctor` check and `train --dry-run` to inspect the final commands. For video node and GPU selection, see the [video runtime guide](video-runtime.md).
