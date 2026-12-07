# Reporting a validation run

Given a completed or in-progress validation queue directory containing `state.json`, `mcitlib report` reads its recorded jobs, commands and scores. Set `RUN_DIR` to the queue directory and `REPORT_DIR` to a separate output directory outside its logs, results and checkpoints.

```bash
mcitlib report --run-dir "$RUN_DIR" --output-dir "$REPORT_DIR"
```

| File | Contents |
| --- | --- |
| `report.md` | Job status, per-task scores and missing cells |
| `report.json` | Job records, metrics, warnings and provenance |
| `report.csv` | One row per job |
| `cells.csv` | One row per required lower-triangular cell |
| `manifest.json` | Sources and fingerprints observed when the report was generated |

Aggregates require a completed job with a consistent, complete matrix. Missing values appear as `N/A` in tables and `null` in JSON. Observed zero scores retain their value. MR-LoRA UCIT and MLLM-DCL require a declared routed score source. See the [routed evaluation protocol](configuration.md#mr-lora-routed-image-evaluation).

For a method-specific summary, the command below also exports recorded training parameters to `training_profiles.csv`. Each invocation replaces files with the same names in its output directory.

```bash
python -m mcitlib.validation.summary --run-dir "$RUN_DIR" \
  --method mrlora --benchmark mllm_dcl --output-dir "${REPORT_DIR}-mrlora-dcl"
```
