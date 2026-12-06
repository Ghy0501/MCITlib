# Dynamic Gradient Guidance (DGG)

DGG approximates the missing gradient of earlier tasks with the displacement
from the preceding task's parameters. At each backward pass it draws once from
a Bernoulli distribution. On a successful draw it adds each parameter's
anchor displacement to its gradient, limiting the displacement norm to the
current gradient norm. The current task begins with a fresh LoRA; the preceding
checkpoint supplies the guidance anchor.

The implementation follows [DGG's paper](https://arxiv.org/abs/2511.15164)
and [official source](https://github.com/lisongze/DGG), commit
`f0c7d20552c00e33b05f15ff638894c0c34440bb` (Apache-2.0). Its pinned
Transformers and DeepSpeed submodules are respectively
`b73b600919dde4a48533f5b375c14c13fb91ce12` and
`11d998afb3922b571b72413f12d7d247eb1ecf24`.

DGG supports LLaVA, InternVL, Video-LLaVA, and VideoLLaMA2 backbones across UCIT, MLLM-DCL, MLLM-ACL, CL-VISTA, and general benchmarks (`POPE`, `MME`, `MMBench`, `SEED-Bench`). For task `t >= 2`,
DGG uses the exact same Replay historical data (`replay_path` and `router_folder` for image benchmarks; `replay_path` for CL-VISTA) as the `replay` baseline rather than sampling 2,000 rows per prior task.
Training hashes the input dataset and loads the previous task's adapter and non-LoRA parameters as an anchor.

The unified MCITlib configuration uses rank 32, alpha 64, bfloat16,
learning rate 2e-4, effective batch size 64, and V4 full-data epoch schedules (`1` per task for UCIT; `1, 3, 1, 2, 1` for MLLM-DCL; `3, 1, 1, 3` for MLLM-ACL; `1` per task for CL-VISTA). Its Bernoulli
probabilities by task are 0.1, 0.1, 0.1, 0.05, 0.05, and 0.1 on UCIT, and 0.1 on MLLM-DCL, MLLM-ACL, and CL-VISTA. Full-data image and video training use bf16 ZeRO-2 and natively support multi-GPU data parallelism (`--gpus 0,1` or `--gpus 0,1,2,3`, defaulting to 2 GPUs on image benchmarks with global batch size 64).
Guidance runs once per optimizer step right before `DeepSpeedZeroOptimizer.step()` on ZeRO-2's full-batch `averaged_gradients` (after all gradient-accumulation microbatches and data-parallel reductions finish).
Rank zero draws one Bernoulli decision per optimizer step and broadcasts it to all ranks; on active steps, global per-parameter L2 gradient norms are gathered across ZeRO-2 partitions so split parameters use exact full-tensor norms and clipping.
This preserves exact mathematical equivalence to official DGG's `world_size=1, gradient_accumulation_steps=1` step rule across any GPU count and microbatch/accumulation split at fixed global batch size.
Resume a checkpoint with the same world size, per-device batch, and accumulation (`dgg_reference.json` layout version 2, mode `optimizer_step`). Evidence (`dgg_guidance.json`) records optimizer steps, Bernoulli successes, and per-rank slice counters.
The separate 3k/1k sample preset still uses one GPU.

Train and evaluate full-data tasks in order. For example, with `PATHS` set to your paths
file and `GPU` set to the selected physical GPU ID:

```bash
mcitlib doctor --method dgg --benchmark ucit --paths "$PATHS" --gpus "$GPU"
mcitlib train --method dgg --benchmark ucit --task 1 --paths "$PATHS" --gpus "$GPU"
mcitlib eval --method dgg --benchmark ucit --after-task 1 --paths "$PATHS" --gpus "$GPU"
mcitlib train --method dgg --benchmark ucit --task 2 --paths "$PATHS" --gpus "$GPU"
mcitlib eval --method dgg --benchmark ucit --after-task 2 --paths "$PATHS" --gpus "$GPU"
```

Use `mllm_dcl` as the benchmark for the corresponding domain sequence. On one
GPU, the evaluation chunks run serially. The UCIT generator follows the DGG
release's RGB and image-processing path and uses a 128-token maximum; it
handles the prompt-prefix convention of the active LLaVA generation API.

A task output contains the adapter and non-LoRA weights, `dgg_reference.json`,
and `dgg_guidance.json`. The reference manifest binds input bytes, guidance
probability, and the preceding checkpoint. The guidance file records backward
calls, Bernoulli successes, and gradient tensors seen and changed. Task 1 has
no prior-task guidance. Trainer checkpoints are retained for continuation:
pass `--dgg-resume-checkpoint` with a checkpoint directory under that task's
output to resume with the same data and reference. The native checkpoint
includes the optimizer, master weights, and RNG state. Each new DGG checkpoint
also contains `dgg_scheduler_v1.json`, which records the Trainer's separate
scheduler and its actual optimizer-group identity. Resume checks this sidecar
and fails clearly if it is missing or incompatible; older checkpoints without
it cannot be resumed as complete training state.
