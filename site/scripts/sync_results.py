#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Initialize, validate, and sync MCITlib evaluation artifacts into docs/.vitepress/data/results.json."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import pathlib
from typing import Any

SITE_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = SITE_ROOT / "docs" / ".vitepress" / "data"
CATALOG_PATH = DATA_DIR / "catalog.json"
DEFAULT_RESULTS_PATH = DATA_DIR / "results.json"

VALID_STATUSES = {"pending", "running", "completed", "failed", "blocked"}
MCIT_METRIC_KEYS = ("mft", "mfn", "maa", "bwt")
EFFICIENCY_NUMERIC_KEYS = ("steps", "total_gpu_hours", "train_samples_per_sec", "eval_samples_per_sec")
EFFICIENCY_STRING_KEYS = ("train_wall", "aux_wall", "eval_infer")
GENERAL_METRIC_KEYS = ("pope", "mme", "mmbench", "seed_bench", "avg")
GENERAL_OPTIONAL_METRIC_KEYS = ("mme_perception", "mme_cognition")
GENERAL_MME_MAX = 2800.0
GENERAL_SOURCE_BENCHMARKS = ("ucit", "mllm_dcl", "mllm_acl")
GENERAL_VIDEO_METRIC_KEYS = ("mvbench", "nextqa", "longvideobench", "mmbench_video", "mmvu", "avg")


def general_image_norm_avg(
    pope: float | None,
    mme: float | None,
    mmbench: float | None,
    seed_bench: float | None,
) -> float | None:
    if any(v is None for v in (pope, mme, mmbench, seed_bench)):
        return None
    mme_pct = float(mme) / (GENERAL_MME_MAX / 100.0)
    return round((float(pope) + mme_pct + float(mmbench) + float(seed_bench)) / 4.0, 4)

BENCHMARK_ALIASES = {
    "ucit": "ucit",
    "mllm_dcl": "mllm_dcl",
    "mllm-dcl": "mllm_dcl",
    "dcl": "mllm_dcl",
    "mllm_acl": "mllm_acl",
    "mllm-acl": "mllm_acl",
    "acl": "mllm_acl",
    "cl_vista": "cl_vista",
    "cl-vista": "cl_vista",
    "vista": "cl_vista",
    "general": "general",
    "general_video": "general_video",
    "general-video": "general_video",
}

METHOD_ALIASES = {
    "lora_ft": "lora_ft",
    "lora-ft": "lora_ft",
    "replay": "replay",
    "olora": "olora",
    "o-lora": "olora",
    "sefe": "sefe",
    "reglora": "sefe",
    "keeplora": "keeplora",
    "dgg": "dgg",
    "octopus": "octopus",
    "moelora": "moelora",
    "clmoe": "clmoe",
    "cl-moe": "clmoe",
    "hide": "hide",
    "disco": "disco",
    "smolora": "smolora",
    "mrlora": "mrlora",
    "mr-lora": "mrlora",
    "same": "same",
    "modalprompt": "modalprompt",
    "pclr": "pclr",
    "sigma": "sigma",
}


def load_json(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: pathlib.Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def empty_mcit_entry() -> dict[str, Any]:
    return {
        "status": "pending",
        "metrics": {k: None for k in MCIT_METRIC_KEYS},
        "efficiency": None,
        "matrix": None,
        "provenance": None,
    }


def empty_general_entry() -> dict[str, Any]:
    return {
        "status": "pending",
        "metrics": {k: None for k in GENERAL_METRIC_KEYS},
        "provenance": None,
    }


def empty_general_video_entry() -> dict[str, Any]:
    return {
        "status": "pending",
        "metrics": {k: None for k in GENERAL_VIDEO_METRIC_KEYS},
        "provenance": None,
    }


def expected_metric_keys(bench_id: str) -> tuple[str, ...]:
    if bench_id == "general":
        return GENERAL_METRIC_KEYS
    if bench_id == "general_video":
        return GENERAL_VIDEO_METRIC_KEYS
    return MCIT_METRIC_KEYS


def build_skeleton(catalog: dict[str, Any], existing: dict[str, Any] | None = None) -> dict[str, Any]:
    existing_entries = (existing or {}).get("entries", {})
    entries: dict[str, Any] = {}
    for backbone in catalog["backbones"]:
        b_id = backbone["id"]
        entries[b_id] = {}
        for bench_id in backbone["benchmarks"]:
            entries[b_id][bench_id] = {}
            for method in catalog["methods"]:
                m_id = method["id"]
                prev = existing_entries.get(b_id, {}).get(bench_id, {}).get(m_id)
                if isinstance(prev, dict):
                    entries[b_id][bench_id][m_id] = prev
                elif bench_id == "general":
                    entries[b_id][bench_id][m_id] = empty_general_entry()
                elif bench_id == "general_video":
                    entries[b_id][bench_id][m_id] = empty_general_video_entry()
                else:
                    entries[b_id][bench_id][m_id] = empty_mcit_entry()

    out: dict[str, Any] = {
        "schema_version": "1.0",
        "mcitlib_version": catalog["paper"]["version"],
        "updated_at": (existing or {}).get("updated_at"),
        "notes": (existing or {}).get(
            "notes",
            "Unified v4.0.0 full-data benchmark evaluations are running. Verified results will be synced directly from MCITlib report.json and cells.csv artifacts.",
        ),
        "entries": entries,
    }
    if isinstance((existing or {}).get("general_baselines"), dict):
        out["general_baselines"] = existing["general_baselines"]
    return out


def parse_float(val: Any) -> float | None:
    if val is None or val == "" or str(val).strip().upper() in {"N/A", "NA", "NULL", "NONE"}:
        return None
    return round(float(val), 4)


def normalize_backbone(name: str | None) -> str | None:
    if not name:
        return None
    low = name.strip().lower()
    if low in {"llava", "llava-1.5-7b", "llava_1.5"}:
        return "llava"
    if low in {"internvl", "internvl-chat-7b"}:
        return "internvl"
    if low in {"videollava", "video-llava", "video-llava-7b"}:
        return "videollava"
    if low in {"videollama2", "videollama2-7b"}:
        return "videollama2"
    return low


def normalize_benchmark(name: str | None) -> str | None:
    if not name:
        return None
    return BENCHMARK_ALIASES.get(name.strip().lower(), name.strip().lower())


def normalize_method(name: str | None) -> str | None:
    if not name:
        return None
    return METHOD_ALIASES.get(name.strip().lower(), name.strip().lower())


def normalize_status(status: str | None) -> str:
    if not status:
        return "completed"
    low = status.strip().lower()
    if low in {"done", "success", "succeeded", "complete", "completed", "observed", "pass", "passed"}:
        return "completed"
    if low in VALID_STATUSES:
        return low
    return "pending"


def validate_results(catalog: dict[str, Any], results: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if results.get("schema_version") != "1.0":
        errors.append(f"Unexpected schema_version: {results.get('schema_version')!r}")
    entries = results.get("entries")
    if not isinstance(entries, dict):
        return ["Top-level 'entries' must be an object"]

    bench_tasks = {b["id"]: len(b["tasks"]) for b in catalog["benchmarks"]}
    valid_methods = {m["id"] for m in catalog["methods"]}

    for backbone in catalog["backbones"]:
        b_id = backbone["id"]
        if b_id not in entries:
            errors.append(f"Missing backbone key: {b_id}")
            continue
        for bench_id in backbone["benchmarks"]:
            if bench_id not in entries[b_id]:
                errors.append(f"Missing benchmark {bench_id} under backbone {b_id}")
                continue
            is_general_suite = bench_id in {"general", "general_video"}
            expected_keys = expected_metric_keys(bench_id)
            for m_id in valid_methods:
                cell = entries[b_id][bench_id].get(m_id)
                if not isinstance(cell, dict):
                    errors.append(f"Missing entry ({b_id}, {bench_id}, {m_id})")
                    continue
                if cell.get("status") not in VALID_STATUSES:
                    errors.append(f"Invalid status at ({b_id}, {bench_id}, {m_id}): {cell.get('status')!r}")
                metrics = cell.get("metrics")
                if not isinstance(metrics, dict):
                    errors.append(f"Metrics must be object at ({b_id}, {bench_id}, {m_id})")
                else:
                    for key in expected_keys:
                        val = metrics.get(key)
                        if val is not None and not isinstance(val, (int, float)):
                            errors.append(f"Non-numeric metric {key} at ({b_id}, {bench_id}, {m_id}): {val!r}")
                    if bench_id == "general":
                        for key in GENERAL_OPTIONAL_METRIC_KEYS:
                            val = metrics.get(key)
                            if val is not None and not isinstance(val, (int, float)):
                                errors.append(f"Non-numeric metric {key} at ({b_id}, {bench_id}, {m_id}): {val!r}")
                by_source = cell.get("by_source")
                if bench_id == "general" and by_source is not None:
                    if not isinstance(by_source, dict):
                        errors.append(f"by_source must be object at ({b_id}, {bench_id}, {m_id})")
                    else:
                        for src_id, src_cell in by_source.items():
                            if src_id not in GENERAL_SOURCE_BENCHMARKS:
                                errors.append(f"Unexpected general source benchmark {src_id!r} at ({b_id}, {m_id})")
                                continue
                            if not isinstance(src_cell, dict):
                                errors.append(f"Invalid by_source entry at ({b_id}, {src_id}, {m_id})")
                                continue
                            if src_cell.get("status") not in VALID_STATUSES:
                                errors.append(
                                    f"Invalid status at ({b_id}, general/{src_id}, {m_id}): {src_cell.get('status')!r}"
                                )
                            src_metrics = src_cell.get("metrics")
                            if not isinstance(src_metrics, dict):
                                errors.append(f"Metrics must be object at ({b_id}, general/{src_id}, {m_id})")
                            else:
                                for key in (*GENERAL_METRIC_KEYS, *GENERAL_OPTIONAL_METRIC_KEYS):
                                    val = src_metrics.get(key)
                                    if val is not None and not isinstance(val, (int, float)):
                                        errors.append(
                                            f"Non-numeric metric {key} at ({b_id}, general/{src_id}, {m_id}): {val!r}"
                                        )
                matrix = cell.get("matrix")
                if not is_general_suite and matrix is not None:
                    n = bench_tasks[bench_id]
                    if not isinstance(matrix, list) or len(matrix) != n:
                        errors.append(f"Matrix row count at ({b_id}, {bench_id}, {m_id}) must equal {n}")
                    else:
                        for r_idx, row in enumerate(matrix):
                            if not isinstance(row, list) or len(row) != n:
                                errors.append(f"Matrix row {r_idx} at ({b_id}, {bench_id}, {m_id}) must have length {n}")
                                break
                            for c_idx, val in enumerate(row):
                                if val is not None and not isinstance(val, (int, float)):
                                    errors.append(
                                        f"Non-numeric matrix cell [{r_idx}][{c_idx}] at ({b_id}, {bench_id}, {m_id})"
                                    )
                efficiency = cell.get("efficiency")
                if not is_general_suite and efficiency is not None:
                    if not isinstance(efficiency, dict):
                        errors.append(f"Efficiency must be object at ({b_id}, {bench_id}, {m_id})")
                    else:
                        for key in EFFICIENCY_NUMERIC_KEYS:
                            val = efficiency.get(key)
                            if val is not None and not isinstance(val, (int, float)):
                                errors.append(f"Non-numeric efficiency.{key} at ({b_id}, {bench_id}, {m_id}): {val!r}")
                        for key in EFFICIENCY_STRING_KEYS:
                            val = efficiency.get(key)
                            if val is not None and not isinstance(val, str):
                                errors.append(f"Non-string efficiency.{key} at ({b_id}, {bench_id}, {m_id}): {val!r}")

    general_baselines = results.get("general_baselines")
    if general_baselines is not None:
        if not isinstance(general_baselines, dict):
            errors.append("Top-level 'general_baselines' must be an object")
        else:
            for b_id, b_baselines in general_baselines.items():
                if b_id not in entries:
                    errors.append(f"Unknown backbone {b_id!r} in general_baselines")
                    continue
                if not isinstance(b_baselines, dict):
                    errors.append(f"general_baselines[{b_id!r}] must be an object")
                    continue
                for ref_key, ref_obj in b_baselines.items():
                    if not isinstance(ref_obj, dict) or not isinstance(ref_obj.get("metrics"), dict):
                        errors.append(f"general_baselines[{b_id!r}][{ref_key!r}] must contain a metrics object")
                        continue
                    for key in (*GENERAL_METRIC_KEYS, *GENERAL_OPTIONAL_METRIC_KEYS):
                        val = ref_obj["metrics"].get(key)
                        if val is not None and not isinstance(val, (int, float)):
                            errors.append(
                                f"Non-numeric baseline metric {key} at general_baselines[{b_id!r}][{ref_key!r}]: {val!r}"
                            )
    return errors


def ingest_report_json(
    results: dict[str, Any],
    catalog: dict[str, Any],
    report_path: pathlib.Path,
    default_backbone: str | None,
) -> int:
    payload = load_json(report_path)
    bench_tasks = {b["id"]: b["tasks"] for b in catalog["benchmarks"]}

    records: list[dict[str, Any]] = []
    if isinstance(payload.get("jobs"), list):
        records.extend(payload["jobs"])
    elif isinstance(payload.get("jobs"), dict):
        for job_key, job_val in payload["jobs"].items():
            if isinstance(job_val, dict):
                item = dict(job_val)
                item.setdefault("job_id", job_key)
                records.append(item)
    elif "method" in payload and "benchmark" in payload:
        records.append(payload)

    top_prov = {
        "source": payload.get("source") or str(report_path.name),
        "snapshot_at": payload.get("snapshot_at") or payload.get("collected_at"),
        "git_head": payload.get("git_head"),
    }
    if payload.get("hardware"):
        top_prov["hardware"] = payload["hardware"]
    if isinstance(payload.get("notes"), str) and payload["notes"].strip():
        results["notes"] = payload["notes"].strip()
    if payload.get("snapshot_at") or payload.get("collected_at"):
        results["updated_at"] = payload.get("snapshot_at") or payload.get("collected_at")

    updated = 0
    for rec in records:
        backbone = normalize_backbone(rec.get("backbone") or payload.get("backbone") or default_backbone)
        benchmark = normalize_benchmark(rec.get("benchmark"))
        method = normalize_method(rec.get("method"))
        if not (backbone and benchmark and method):
            continue
        bucket = results["entries"].get(backbone, {}).get(benchmark)
        if not isinstance(bucket, dict) or method not in bucket:
            continue

        raw_metrics = rec.get("metrics") or rec.get("continual_metrics") or {}
        metrics = {k: parse_float(raw_metrics.get(k) if k in raw_metrics else raw_metrics.get(k.upper())) for k in MCIT_METRIC_KEYS}

        raw_eff = rec.get("efficiency")
        norm_eff = None
        if isinstance(raw_eff, dict):
            norm_eff = {
                "steps": int(raw_eff["steps"]) if raw_eff.get("steps") is not None else None,
                "train_wall": raw_eff.get("train_wall"),
                "aux_wall": raw_eff.get("aux_wall"),
                "eval_infer": raw_eff.get("eval_infer"),
                "total_gpu_hours": parse_float(raw_eff.get("total_gpu_hours")),
                "train_samples_per_sec": parse_float(raw_eff.get("train_samples_per_sec")),
                "eval_samples_per_sec": parse_float(raw_eff.get("eval_samples_per_sec")),
            }
        elif isinstance(bucket[method].get("efficiency"), dict):
            norm_eff = bucket[method]["efficiency"]

        raw_matrix = rec.get("matrix") or rec.get("lower_triangular")
        norm_matrix = None
        tasks = bench_tasks.get(benchmark, [])
        if isinstance(raw_matrix, list) and len(raw_matrix) == len(tasks):
            norm_matrix = []
            for row in raw_matrix:
                if isinstance(row, list):
                    padded = [parse_float(row[c]) if c < len(row) else None for c in range(len(tasks))]
                    norm_matrix.append(padded)
        elif isinstance(raw_matrix, dict) and tasks:
            norm_matrix = []
            for r_idx, stage in enumerate(tasks):
                row_obj = raw_matrix.get(stage) or raw_matrix.get(str(r_idx))
                if isinstance(row_obj, dict):
                    norm_matrix.append([parse_float(row_obj.get(t)) for t in tasks])
                elif isinstance(row_obj, list):
                    norm_matrix.append([parse_float(row_obj[c]) if c < len(row_obj) else None for c in range(len(tasks))])
                else:
                    norm_matrix.append([None for _ in tasks])

        status = normalize_status(rec.get("status"))
        if status == "completed" and any(v is None for v in metrics.values()):
            status = "running" if any(v is not None for v in metrics.values()) else "pending"

        prov = dict(top_prov)
        if isinstance(rec.get("provenance"), dict):
            prov.update({k: v for k, v in rec["provenance"].items() if v is not None})
        if rec.get("git_head"):
            prov["git_head"] = rec["git_head"]
        bucket[method] = {
            "status": status,
            "metrics": metrics,
            "efficiency": norm_eff,
            "matrix": norm_matrix,
            "provenance": prov,
        }
        updated += 1
    return updated


def ingest_csv(
    results: dict[str, Any],
    catalog: dict[str, Any],
    report_csv: pathlib.Path,
    cells_csv: pathlib.Path | None,
    default_backbone: str | None,
) -> int:
    updated = 0
    with report_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            backbone = normalize_backbone(row.get("backbone") or default_backbone)
            benchmark = normalize_benchmark(row.get("benchmark"))
            method = normalize_method(row.get("method"))
            if not (backbone and benchmark and method):
                continue
            bucket = results["entries"].get(backbone, {}).get(benchmark)
            if not isinstance(bucket, dict) or method not in bucket:
                continue
            metrics = {k: parse_float(row.get(k) if k in row else row.get(k.upper())) for k in MCIT_METRIC_KEYS}
            bucket[method]["status"] = normalize_status(row.get("status"))
            bucket[method]["metrics"] = metrics
            bucket[method]["provenance"] = {"source": report_csv.name}
            updated += 1

    if cells_csv and cells_csv.is_file():
        bench_tasks = {b["id"]: [t.lower() for t in b["tasks"]] for b in catalog["benchmarks"]}
        with cells_csv.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                backbone = normalize_backbone(row.get("backbone") or default_backbone)
                benchmark = normalize_benchmark(row.get("benchmark"))
                method = normalize_method(row.get("method"))
                if not (backbone and benchmark and method):
                    continue
                bucket = results["entries"].get(backbone, {}).get(benchmark)
                if not isinstance(bucket, dict) or method not in bucket:
                    continue
                tasks = bench_tasks.get(benchmark, [])
                if not tasks:
                    continue
                stage = (row.get("training_stage") or row.get("stage") or "").strip().lower()
                ev_task = (row.get("evaluation_task") or row.get("task") or "").strip().lower()
                if stage in tasks and ev_task in tasks:
                    r_idx = tasks.index(stage)
                    c_idx = tasks.index(ev_task)
                    if bucket[method].get("matrix") is None:
                        bucket[method]["matrix"] = [[None for _ in tasks] for _ in tasks]
                    bucket[method]["matrix"][r_idx][c_idx] = parse_float(row.get("score"))
    return updated


def _extract_general_items(payload: Any) -> list[dict[str, Any]]:
    items = payload if isinstance(payload, list) else payload.get("methods") or [payload]
    if isinstance(items, dict):
        flat = []
        for m_key, m_val in items.items():
            row = dict(m_val)
            row.setdefault("method", m_key)
            flat.append(row)
        return flat
    return items


def _parse_general_metrics(raw: dict[str, Any], detail: dict[str, Any] | None = None) -> dict[str, float | None]:
    pope = parse_float(raw.get("pope") if "pope" in raw else raw.get("POPE"))
    mme = parse_float(raw.get("mme") if "mme" in raw else raw.get("MME"))
    mmbench = parse_float(raw.get("mmbench") if "mmbench" in raw else raw.get("MMBench"))
    seed_bench = parse_float(
        raw.get("seed_bench")
        if "seed_bench" in raw
        else (raw.get("SEED-Bench") if "SEED-Bench" in raw else raw.get("SEED"))
    )
    det = detail or {}
    mme_p = parse_float(
        raw.get("mme_perception")
        if "mme_perception" in raw
        else (det.get("MME_perception") if "MME_perception" in det else det.get("mme_perception"))
    )
    mme_c = parse_float(
        raw.get("mme_cognition")
        if "mme_cognition" in raw
        else (det.get("MME_cognition") if "MME_cognition" in det else det.get("mme_cognition"))
    )
    avg = parse_float(raw.get("avg") if "avg" in raw else raw.get("AVG"))
    if avg is None:
        avg = general_image_norm_avg(pope, mme, mmbench, seed_bench)
    metrics: dict[str, float | None] = {
        "pope": pope,
        "mme": mme,
        "mmbench": mmbench,
        "seed_bench": seed_bench,
        "avg": avg,
    }
    if mme_p is not None:
        metrics["mme_perception"] = mme_p
    if mme_c is not None:
        metrics["mme_cognition"] = mme_c
    return metrics


def ingest_general_json(
    results: dict[str, Any],
    general_path: pathlib.Path,
    default_backbone: str | None,
    source_benchmark: str | None = None,
) -> int:
    payload = load_json(general_path)

    # Support multi-track export bundle: {"tracks": [...], "snapshot_at": ..., "source": ...}
    if isinstance(payload, dict) and isinstance(payload.get("tracks"), list):
        if payload.get("snapshot_at"):
            results["updated_at"] = payload["snapshot_at"]
        src_label = str(payload.get("source") or general_path.name)
        baselines = results.setdefault("general_baselines", {})
        updated = 0
        for track in payload["tracks"]:
            backbone = normalize_backbone(track.get("backbone") or default_backbone)
            src_bench = normalize_benchmark(track.get("source_id") or track.get("source") or source_benchmark)
            if not (backbone and src_bench in GENERAL_SOURCE_BENCHMARKS):
                continue
            bucket = results["entries"].get(backbone, {}).get("general")
            if not isinstance(bucket, dict):
                continue
            bb_base = baselines.setdefault(backbone, {})
            zs = track.get("zero_shot")
            if isinstance(zs, dict) and isinstance(zs.get("scores"), dict):
                bb_base["zero_shot"] = {
                    "label": "Zero-Shot (Base)",
                    "metrics": _parse_general_metrics(zs["scores"], zs.get("detail")),
                    "provenance": {"source": src_label, "stage": "Task 0 (Pretrained Base)"},
                }
            jt = track.get("joint")
            if isinstance(jt, dict) and isinstance(jt.get("scores"), dict):
                bb_base[f"{src_bench}_joint"] = {
                    "label": "Joint Training",
                    "source_benchmark": src_bench,
                    "metrics": _parse_general_metrics(jt["scores"], jt.get("detail")),
                    "provenance": {"source": src_label, "source_benchmark": src_bench},
                }
            for rec in track.get("methods") or []:
                method = normalize_method(rec.get("method"))
                if not method or method not in bucket:
                    continue
                metrics = _parse_general_metrics(rec.get("scores") or rec.get("metrics") or {}, rec.get("detail"))
                st = normalize_status(rec.get("status"))
                if st == "completed" and any(metrics[k] is None for k in GENERAL_METRIC_KEYS):
                    st = "pending"
                entry_payload = {
                    "status": st,
                    "metrics": metrics,
                    "provenance": {
                        "source": src_label,
                        "source_benchmark": src_bench,
                        "after_task": track.get("task"),
                    },
                }
                existing_cell = bucket[method] if isinstance(bucket[method], dict) else empty_general_entry()
                by_source = dict(existing_cell.get("by_source") or {})
                by_source[src_bench] = entry_payload
                # Keep top-level metrics aligned to UCIT (or first available completed source)
                primary = by_source.get("ucit") or by_source.get("mllm_dcl") or entry_payload
                bucket[method] = {
                    "status": primary["status"],
                    "metrics": primary["metrics"],
                    "provenance": primary["provenance"],
                    "by_source": by_source,
                }
                updated += 1
        return updated

    items = _extract_general_items(payload)
    norm_source = normalize_benchmark(source_benchmark)

    updated = 0
    for rec in items:
        backbone = normalize_backbone(
            rec.get("backbone")
            or (payload.get("backbone") if isinstance(payload, dict) else None)
            or default_backbone
        )
        method = normalize_method(rec.get("method"))
        rec_source = normalize_benchmark(rec.get("source_benchmark") or norm_source)
        if not (backbone and method):
            continue
        bucket = results["entries"].get(backbone, {}).get("general")
        if not isinstance(bucket, dict) or method not in bucket:
            continue
        raw = rec.get("metrics", rec)
        metrics = _parse_general_metrics(raw, rec.get("detail"))
        entry_payload = {
            "status": normalize_status(rec.get("status")),
            "metrics": metrics,
            "provenance": {"source": general_path.name, **({"source_benchmark": rec_source} if rec_source else {})},
        }
        if rec_source in GENERAL_SOURCE_BENCHMARKS:
            existing_cell = bucket[method] if isinstance(bucket[method], dict) else empty_general_entry()
            by_source = dict(existing_cell.get("by_source") or {})
            by_source[rec_source] = entry_payload
            primary = by_source.get("ucit") or by_source.get("mllm_dcl") or entry_payload
            bucket[method] = {
                "status": primary["status"],
                "metrics": primary["metrics"],
                "provenance": primary["provenance"],
                "by_source": by_source,
            }
        else:
            bucket[method] = entry_payload
        updated += 1
    return updated


def ingest_general_video_json(
    results: dict[str, Any],
    general_video_path: pathlib.Path,
    default_backbone: str | None,
) -> int:
    payload = load_json(general_video_path)
    items = _extract_general_items(payload)

    updated = 0
    for rec in items:
        backbone = normalize_backbone(rec.get("backbone") or (payload.get("backbone") if isinstance(payload, dict) else None) or default_backbone)
        method = normalize_method(rec.get("method"))
        if not (backbone and method):
            continue
        bucket = results["entries"].get(backbone, {}).get("general_video")
        if not isinstance(bucket, dict) or method not in bucket:
            continue
        raw = rec.get("metrics", rec)
        mvbench = parse_float(raw.get("mvbench") if "mvbench" in raw else raw.get("MVBench"))
        nextqa = parse_float(raw.get("nextqa") if "nextqa" in raw else raw.get("NExT-QA"))
        longvideobench = parse_float(raw.get("longvideobench") if "longvideobench" in raw else raw.get("LongVideoBench"))
        mmbench_video = parse_float(raw.get("mmbench_video") if "mmbench_video" in raw else raw.get("MMBench-Video"))
        mmvu = parse_float(raw.get("mmvu") if "mmvu" in raw else raw.get("MMVU"))
        avg = parse_float(raw.get("avg") if "avg" in raw else raw.get("AVG"))
        if avg is None and all(v is not None for v in (mvbench, nextqa, longvideobench, mmbench_video, mmvu)):
            avg = round((mvbench + nextqa + longvideobench + mmbench_video + mmvu) / 5.0, 4)

        bucket[method] = {
            "status": normalize_status(rec.get("status")),
            "metrics": {
                "mvbench": mvbench,
                "nextqa": nextqa,
                "longvideobench": longvideobench,
                "mmbench_video": mmbench_video,
                "mmvu": mmvu,
                "avg": avg,
            },
            "provenance": {"source": general_video_path.name},
        }
        updated += 1
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialize, validate, and sync MCITlib results.json")
    parser.add_argument("--init", action="store_true", help="Initialize missing skeleton entries in results.json")
    parser.add_argument("--validate-only", action="store_true", help="Validate results.json schema and exit")
    parser.add_argument("--report", type=pathlib.Path, help="Path to MCITlib validation report.json")
    parser.add_argument("--csv", type=pathlib.Path, help="Path to MCITlib report.csv")
    parser.add_argument("--cells", type=pathlib.Path, help="Optional path to MCITlib cells.csv")
    parser.add_argument("--general", type=pathlib.Path, help="Path to general image benchmark JSON")
    parser.add_argument("--source-benchmark", help="Source continual benchmark for --general (ucit, mllm_dcl, mllm_acl)")
    parser.add_argument("--general-video", type=pathlib.Path, help="Path to general video benchmark JSON")
    parser.add_argument("--backbone", help="Backbone ID (llava, internvl, videollava, videollama2)")
    parser.add_argument("--input", type=pathlib.Path, default=DEFAULT_RESULTS_PATH, help="Existing results.json path")
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_RESULTS_PATH, help="Output results.json path")
    args = parser.parse_args()

    catalog = load_json(CATALOG_PATH)
    existing = load_json(args.input) if args.input.is_file() else None

    if args.validate_only:
        if existing is None:
            raise SystemExit(f"Results file not found: {args.input}")
        errors = validate_results(catalog, existing)
        if errors:
            for err in errors:
                print(f"ERROR: {err}")
            raise SystemExit(1)
        print(f"OK: {args.input} passed schema validation")
        return

    results = build_skeleton(catalog, existing=existing)
    changes = 0
    if args.report:
        changes += ingest_report_json(results, catalog, args.report, args.backbone)
    if args.csv:
        changes += ingest_csv(results, catalog, args.csv, args.cells, args.backbone)
    if args.general:
        changes += ingest_general_json(results, args.general, args.backbone, source_benchmark=args.source_benchmark)
    if args.general_video:
        changes += ingest_general_video_json(results, args.general_video, args.backbone)

    if changes > 0 and not results.get("updated_at"):
        results["updated_at"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    errors = validate_results(catalog, results)
    if errors:
        for err in errors:
            print(f"ERROR: {err}")
        raise SystemExit(1)

    if args.init or changes > 0 or not args.output.is_file():
        save_json(args.output, results)
        print(f"Wrote {args.output} (ingested {changes} updated entries)")
    else:
        print(f"No changes requested; {args.output} is valid.")


if __name__ == "__main__":
    main()
