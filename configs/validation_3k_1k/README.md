# Fixed UCIT and MLLM-DCL validation samples

The [sampling recipe](recipe.json) selects 3,000 training and 1,000 held-out test examples per task across six UCIT and five MLLM-DCL tasks. It samples each split without replacement and keeps the original image paths. The recipe records the seed and stratification rules.

On Linux, configure the original datasets in `configs/paths.yaml` and run the sampler from the project root with PyYAML and Pillow installed.

```bash
python tools/dev/sample_validation_data.py
python tools/dev/sample_validation_data.py --verify
```

Generation writes the sample annotations and caption references under `data/validation_3k_1k/`, the source indices and hashes in `configs/validation_3k_1k/manifest.json`, and the local path mappings in `configs/paths.validation.yaml`. Verification reconstructs the sample against the original data and checks those outputs. Existing sample directories are protected against overwrite.

Use the generated paths file to inspect a sample run.

```bash
mcitlib train --method lora_ft --benchmark ucit --task 1 \
  --paths configs/paths.validation.yaml --dry-run
```

Methods that use replay or router examples also need their corresponding auxiliary annotations. See [benchmark inputs](../../docs/benchmark-inputs.md).
