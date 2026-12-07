#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Sync MCITlib v4 repository documentation into the VitePress docs/guide directory."""
from __future__ import annotations

import argparse
import pathlib
import re

SITE_ROOT = pathlib.Path(__file__).resolve().parent.parent
GUIDE_DIR = SITE_ROOT / "docs" / "guide"
REPO_URL = "https://github.com/Ghy0501/MCITlib"

LINK_PATTERN = re.compile(r"(!?\[[^\]]*\])\(([^)\s]+)\)")
FENCE_PATTERN = re.compile(r"(```.*?```|~~~.*?~~~|`[^`\n]+`)", re.DOTALL)


def default_source_root() -> pathlib.Path:
    if (SITE_ROOT.parent / "docs").is_dir() and (SITE_ROOT.parent / "DOCUMENTATION.md").is_file():
        return SITE_ROOT.parent
    sibling = SITE_ROOT.parent / "MCITlib-v4-release"
    if (sibling / "docs").is_dir():
        return sibling
    return SITE_ROOT.parent


def rewrite_target(target: str, branch: str, from_index: bool = False) -> str:
    if target.startswith(("http://", "https://", "#", "mailto:")):
        return target

    if "#" in target:
        path_part, anchor = target.split("#", 1)
        suffix = f"#{anchor}"
    else:
        path_part, suffix = target, ""

    if from_index:
        if path_part == "README.md":
            return f"{REPO_URL}/blob/{branch}/README.md{suffix}" if suffix else "/"
        if path_part.startswith("docs/"):
            return f"./{path_part[5:]}{suffix}"
        return f"{REPO_URL}/blob/{branch}/{path_part}{suffix}"

    if path_part == "../README.md":
        return f"{REPO_URL}/blob/{branch}/README.md{suffix}" if suffix else "/"
    if path_part == "SAME-UPSTREAM-LICENSE.txt":
        return f"{REPO_URL}/blob/{branch}/docs/SAME-UPSTREAM-LICENSE.txt{suffix}"
    if path_part.startswith("../"):
        rel = path_part[3:]
        return f"{REPO_URL}/blob/{branch}/{rel}{suffix}"
    if path_part.endswith(".md"):
        return f"./{path_part}{suffix}"
    return target


def transform_markdown(text: str, branch: str, from_index: bool = False) -> str:
    parts = FENCE_PATTERN.split(text)
    for idx in range(0, len(parts), 2):
        parts[idx] = LINK_PATTERN.sub(
            lambda m: f"{m.group(1)}({rewrite_target(m.group(2), branch, from_index=from_index)})",
            parts[idx],
        )
    return "".join(parts)


def sync_docs(source_root: pathlib.Path, branch: str) -> list[str]:
    docs_src = source_root / "docs"
    doc_index_src = source_root / "DOCUMENTATION.md"
    if not docs_src.is_dir():
        raise FileNotFoundError(f"Source docs directory not found: {docs_src}")

    GUIDE_DIR.mkdir(parents=True, exist_ok=True)
    for old_md in GUIDE_DIR.glob("*.md"):
        old_md.unlink()

    copied: list[str] = []
    for src_file in sorted(docs_src.glob("*.md")):
        transformed = transform_markdown(src_file.read_text(encoding="utf-8"), branch, from_index=False)
        (GUIDE_DIR / src_file.name).write_text(transformed, encoding="utf-8")
        copied.append(src_file.name)

    if doc_index_src.is_file():
        index_md = transform_markdown(doc_index_src.read_text(encoding="utf-8"), branch, from_index=True)
    else:
        lines = ["# Documentation Index\n"] + [f"- [{name}](./{name})\n" for name in copied]
        index_md = "".join(lines)
    (GUIDE_DIR / "index.md").write_text(index_md, encoding="utf-8")
    return copied


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync MCITlib Markdown docs into VitePress docs/guide/")
    parser.add_argument(
        "--source",
        type=pathlib.Path,
        default=default_source_root(),
        help="Path to MCITlib checkout",
    )
    parser.add_argument("--branch", default="main", help="GitHub branch used for non-Markdown blob links")
    args = parser.parse_args()

    copied = sync_docs(args.source.resolve(), args.branch)
    print(f"Synced {len(copied)} documentation guides + index.md into {GUIDE_DIR}")


if __name__ == "__main__":
    main()
