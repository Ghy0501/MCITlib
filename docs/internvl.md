# InternVL implementation

The `internvl` backbone supports the LLaVA-formatted `InternVL-Chat-ViT-6B-Vicuna-7B` checkpoint across all 17 methods on UCIT, MLLM-DCL, MLLM-ACL, and general image benchmarks (`POPE`, `MME`, `MMBench`, `SEED-Bench`). Select it explicitly in the unified CLI. The compatibility matrix describes implemented entry points; GPU and sample completion are recorded separately in experiment reports.

## Model and environment

Place these directories under the configured `model_root`:

```text
InternVL-Chat-ViT-6B-Vicuna-7B/
  mm_projector.bin
InternViT-6B-224px/
clip-vit-large-patch14-336/
```

Doctor checks `mm_projector.bin` whenever the plan loads the pretrained projector. The decoder has 32 layers and hidden size 4096. The InternViT tower has 48 layers and hidden size 3200. It uses 336-pixel inputs, interpolates the pretrained positional grid, and selects hidden-state layer `-4`; patch features pass through the 3200-to-4096 projector. DISCO, HiDe, SAME, and ModalPrompt use a separate CLIP tower (`clip-vit-large-patch14-336`) for 768-dimensional guidance and prototype routing. Model paths are configured in memory without rewriting the supplied weight configuration.

Install the image requirements for your method as described in the [README](../README.md). Each image profile includes the [InternViT dependency](../envs/internvl-extra.txt) (`timm==0.6.13`) through `envs/image-common.txt`. The backbone-aware doctor verifies the additional dependency pin, local model geometry, generated inputs and dependencies, and actual training/evaluation imports. Vendored LLaVA and PEFT remain the shared runtime; the InternViT factory is installed by the project package.

## Methods

| Method | Training and state contract |
| --- | --- |
| LoRA-FT | Continue the preceding task's adapter and additional trainable state. |
| Replay | Train on current-task QA plus the configured memory of original previous-task QA. |
| MoELoRA | Preserve configured experts, task state, and adapter save/reload behavior. |
| MR-LoRA | Train independent task experts and a separate router; construct expert predictions before joining router-selected outputs. |
| OLoRA | Preserve frozen trained experts, orthogonal loss, and verified non-reentrant checkpointing. |
| CL-MoE | Resolve the benchmark's task names to their task indices and preserve method-specific routing state. |
| DISCO | Use separate CLIP guidance, checkpointed feature/prototype state, and request-scoped inference caches. |
| HiDe | Preserve hierarchical routing, separate A/B expert sums and their cross terms, and request-scoped inference caches. |
| SMoLoRA | Load the benchmark's instruction embeddings, preserve task gating and adapter state, and use InternViT patch features. |
| ModalPrompt | Train prompts with the separate CLIP text/vision guidance; restore the preceding task's prompt and trainable projection state. |
| SEFE | Train ordinary LoRA on the seven decoder projections, accumulate the top 2% element indices selected from each `B @ A` update, apply the `2.5e3` regularization weight, and merge each task for continuation. |
| KeepLoRA | Produce the configured gradient/SVD initialization before training and preserve its merge and subspace dependencies. |
| PCLR | Use per-layer LoRA rank pools with InternViT CLS + text query routing and progressive consolidation stages. |
| SAME | Train routed FFN experts with separate CLIP image/text prototype priors (`MCITLIB_SAME_CLIP_TOWER` pointing to `clip-vit-large-patch14-336`). |
| SiGMA | Train task-indexed experts with sign-aware delta interference masking and inference merging on InternVL. |
| DGG | From task 2, reuse Replay's `replay_path` and apply displacement guidance once per optimizer step across the ZeRO-2 data-parallel ranks. |
| Octopus | Run chronological Stage 1, full-model InternViT GPWC collection, and orthogonal Stage 2 training with `Task*_internvl_lora` history manifests. |

MR-LoRA uses a fixed expert pool for retrospective evaluation. By default (`--validation-fixes`), the runner joins router choices to expert predictions for UCIT and MLLM-DCL and scores the resulting `UCIT_router` and `DCL_router` matrices. MLLM-ACL has expert and router training plans, but this automatic join covers only UCIT and MLLM-DCL. Expert predictions and routing diagnostics are separate outputs. Replay uses the original QA answers.

The [shared method contract](llava_implementation.md) also applies to InternVL. Inference caches must clear at the end of each request, stay out of checkpoint state, and invalidate when adapter state, mode, parameters, device or dtype change. Input-dependent routing remains dynamic.

## Configuration and execution

```bash
mcitlib config expand --backbone internvl --method lora_ft --benchmark ucit --task 1
mcitlib doctor --backbone internvl --method lora_ft --benchmark ucit \
  --paths configs/paths.yaml --validation-fixes
mcitlib train --backbone internvl --method lora_ft --benchmark ucit \
  --paths configs/paths.yaml --validation-fixes --dry-run
mcitlib eval --backbone internvl --method lora_ft --benchmark general --after-task 5 \
  --paths configs/paths.yaml --dry-run
```

All 17 InternVL full-data configurations unify the main training learning rate to `2e-4` and explicitly set `--mm_projector_lr 2e-5` (when the projector is trainable), while retaining each method's rank, expert settings, and paper-aligned task epoch schedule (`1x6` on UCIT, `1/3/1/2/1` on MLLM-DCL, `3/1/1/3` on MLLM-ACL; PCLR retains `5e-5` for post-compression integration).

## Hardware and runtime notes

KeepLoRA gradient extraction keeps the dense model, accumulated gradients and current gradients on each preparation device. The doctor computes a lower memory bound from the actual configuration and target modules. It warns when the reported per-GPU memory is below the recommended 70 GiB.

SEFE key indices and merged models require additional disk reserves. Ensure sufficient storage before running multi-task sequences.

CPU integration checks cover real tiny InternViT/decoder forwards, finite gradients, adapter and prompt lifecycle, private merge/gradient builders, model dispatch, routing matrices and method state. A doctor using `--skip-gpu` establishes CPU prerequisites only.
