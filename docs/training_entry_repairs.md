# LLaVA and InternVL training behavior

The [implementation contract](llava_implementation.md) defines OLoRA checkpointing and DISCO/HiDe inference. The shared entry also enforces the following behavior:

| Scope | Contract |
| --- | --- |
| Task identity | Parse registered task labels and preserve each method's algorithm task index. |
| Expert construction | Propagate expert count, task embedding dimensions, and recorded method settings. |
| PEFT registration | Install method tuner and state-dict support before constructing or loading a model in every process. |
| Sampling | Preserve modality-length sampling and the non-CLI `is_SAT=False` default. |
| SEFE vision initialization | Supply `mm_patch_merge_type=flat` and retain the method parameters. |
| ZeRO-3 loading | Use the [partition-aware loader](../mcitlib/backbones/llava/zero3_loading.py) for partitioned parameters. |
| DISCO/HiDe state | Save frozen statistics and boundary updates; loaded checkpoint values take precedence. |

A checkpoint without required prototype or anchor state cannot be repaired by assigning fresh defaults. Validate training, saving, loading, and task continuation in separate processes.

ModalPrompt uses `envs/llava-modalprompt-ds126.txt`. Its Trainer maintains image/text cosine loss and restores inactive FP32 prompt rows at the start of each step. Inspect the effective ZeRO optimizer and scheduler rather than inferring parameter-group learning rates from unused Trainer settings.

Image benchmarks enable `--validation-fixes` by default for the complete ModalPrompt continuation, KeepLoRA MLLM-DCL stage-2 Med evaluation, and MR-LoRA UCIT/DCL evaluation plans (use the same setting across `doctor`, `train`, and `eval`). KeepLoRA gradient extraction holds dense weights and gradients on each preparation GPU. The image doctor recommends at least 70 GiB per GPU and warns below that capacity. For InternVL it also reports a lower-bound estimate from the local model and vision configs.

Sample runs check execution completeness. Full DCL task epochs compensate for different dataset sizes. ModalPrompt main training and MR-LoRA router training have separate budgets; record them explicitly.
