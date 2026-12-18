# Image routing and Octopus checkpoint reuse

These procedures apply to LLaVA and InternVL on UCIT, MLLM-DCL and MLLM-ACL.
Keep the original experiment intact. Use a separate paths file with the same model
and data inputs, a **new** `ckpt_root`, `results_root`, and `logs_root` and a fresh
Octopus auxiliary directory if configured. Keep logs inside the checkout. Check
environment overrides before launching. Point `OLD_ROOT` to the original checkpoint
root containing the `MCITlib/` directory. Run from the repository root in the
corresponding image environment.

## DISCO and HiDe

The corrected protocol records FP32 guide means and INT64 observation counts
in the existing non-LoRA slots. Each rank accumulates paired frozen CLIP features
outside the optimizer. The training entry sums features and counts across ranks
once at the task boundary. Previous means are copied intact. The count measures
examples actually processed, including repeats from extra epochs or sampler padding.
A mixed precision model cast cannot change these accumulators.

DISCO uses text cosine similarity with temperature 0.05. HiDe averages image and
text similarities and uses temperature 0.1 for its last-layer gate. Earlier HiDe
layers retain separate A and B sums. The task prefix is determined by the
checkpoint, independently of the evaluation dataset. In-domain and general
generation use only learned experts. The default planner requires a matching
adapter task and valid statistics, including on ACL. A missing, floating-point
or inconsistent count requires reconstruction before evaluation or continuation.
The historical in-domain command templates remain available through
`--no-validation-fixes` for comparisons on legacy checkpoints.

Both training paths select the current expert directly. To reuse their learned
adapters, scan the original **training** annotations with frozen CLIP once per task.
The recovery utility shares a scan only when both training plans specify the same
guide inputs. It uses the image training tokenizer, template, collator, padding
and pixel normalization, including the InternVL processor. It loads no decoder
weights and takes no optimizer steps. Each new checkpoint contains only the
history through that task. The adapter is copied byte-for-byte and the projector
is retained. The tool records counts and hashes in `image_prototypes.json` and
refuses an existing destination.

```bash
python -m mcitlib.backbones.llava.rebuild_prototypes \
  --paths "$NEW_PATHS" --source-ckpt-root "$OLD_ROOT" \
  --backbone internvl --benchmark ucit --method both --dry-run
```

Remove `--dry-run` to perform recovery. Use `--method disco` or `--method hide`
for a single method. CUDA uses BF16 guide extraction. CPU uses FP32. The scan
weights every training row once, so this is an explicitly reconstructed
dataset mean. Online sample order, dropped batches, repeated rows, hardware and
precision can produce small differences. Verify the original inputs before
comparing results. Never estimate a missing count by rescaling a corrupted vector.

Re-evaluate all learned boundaries and the final general suite. For example,
after reconstructing both methods on InternVL UCIT, run the following commands
on an available image worker.

```bash
for method in disco hide; do
  for task in 1 2 3 4 5 6; do
    mcitlib eval --paths "$NEW_PATHS" --backbone internvl --benchmark ucit \
      --method "$method" --after-task "$task" --gpus "$GPUS"
  done
  mcitlib eval --paths "$NEW_PATHS" --backbone internvl --benchmark general \
    --source-benchmark ucit --method "$method" --after-task 6 --gpus "$GPUS"
done
```

Use five boundaries for MLLM-DCL and four for MLLM-ACL. Retain the old scores
separately. Record the reconstruction pass as additional evaluation preparation
cost. Missing or incompatible expert weights require a separate investigation.

## Octopus

Image Stage2 uses a fixed reference accumulation of 4, corresponding to a
global batch of 64, four ranks and four examples per rank. This benchmark
choice preserves the reference loss and keeps the regularizer's relative
weight invariant under equivalent batch decompositions. It leaves the released
GPWC computation, historical branches, task budgets and coefficients unchanged.
The Stage2 manifest records the reference and actual accumulation. Compare
these against the historical launch logs before deciding which chains to reuse.

If a historical Stage2 task used a different multiplier, regenerate that task
and all later Stage2 tasks, including GPWC and evaluation. All completed Stage1
adapters remain reusable because they depend only on earlier Stage1 adapters.
The following command reads the original Stage1 directories, checks their
training completion and configuration, and fingerprints the adapter and
additional weights. It copies T1 into the new Stage2 chain, then generates
GPWC and runs only Stage2 training from T2 onward.

```bash
mcitlib train --method octopus --benchmark ucit --backbone internvl \
  --paths "$NEW_PATHS" --octopus-stage1-root "$OLD_ROOT" --gpus "$GPUS" --dry-run
```

Inspect the resolved paths and remove `--dry-run` to execute. Keep the original
Stage1 tree for continuation. Use the new Stage2 tree for the final general
evaluation. If reusing a prefix with `--task`, first verify its manifests and
reference multiplier in the new tree. Account for the original Stage1 cost
separately when reporting total training cost.
