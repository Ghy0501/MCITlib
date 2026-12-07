# MCITlib Website & Documentation Portal

VitePress project website, interactive dual-axis leaderboard, and online documentation portal for **MCITlib**, targeting `https://ghy0501.github.io/MCITlib/`.

## Local Preview & Build

```bash
cd site
npm ci
npm run sync:docs       # mirrors ../docs and ../DOCUMENTATION.md into docs/guide/
npm run docs:dev        # http://localhost:5173/MCITlib/
npm run build:all       # sync docs + validate results + build static output to docs/.vitepress/dist/
npm run docs:preview    # previews production build on http://localhost:4173/MCITlib/
```

## Sync Repository Documentation

`docs/guide/` is generated from the repository's root `DOCUMENTATION.md` and `docs/*.md` during CI (`.github/workflows/deploy-pages.yml`). To refresh it locally:

```bash
python3 scripts/sync_docs.py --source .. --branch main
```

## Sync Experiment Results

All leaderboard tables, expandable lower-triangular matrices, and dual-axis trade-off plots read directly from `docs/.vitepress/data/results.json`:

```bash
# Ingest MCITlib validation report.json (or report.csv + cells.csv)
python3 scripts/sync_results.py --report path/to/report.json --backbone llava
python3 scripts/sync_results.py --csv path/to/report.csv --cells path/to/cells.csv --backbone llava

# Ingest general capability suites (image: POPE/MME/MMBench/SEED-Bench; video: MVBench/NExT-QA/LVB/MMBench-Video/MMVU)
python3 scripts/sync_results.py --general path/to/general.json --backbone llava
python3 scripts/sync_results.py --general-video path/to/general_video.json --backbone videollava

# Validate schema and build
npm run validate:results && npm run docs:build
```

## Deployment

The included `.github/workflows/deploy-pages.yml` builds and deploys `docs/.vitepress/dist/` directly to GitHub Pages under `SITE_BASE=/MCITlib/` (the default in `docs/.vitepress/config.mts`).
