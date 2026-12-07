# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Add or check the MCITlib SPDX header on owned source files."""
from __future__ import annotations

import argparse
from pathlib import Path

PY_HEADER = (
    "# SPDX-License-Identifier: Apache-2.0\n"
    "# Copyright (c) 2025-2026 MCITlib authors\n"
)
TS_HEADER = (
    "// SPDX-License-Identifier: Apache-2.0\n"
    "// Copyright (c) 2025-2026 MCITlib authors\n"
)
VUE_HEADER = (
    "<!-- SPDX-License-Identifier: Apache-2.0 -->\n"
    "<!-- Copyright (c) 2025-2026 MCITlib authors -->\n"
)
CSS_HEADER = (
    "/* SPDX-License-Identifier: Apache-2.0 */\n"
    "/* Copyright (c) 2025-2026 MCITlib authors */\n"
)
SKIP_PARTS = frozenset({"__pycache__", "node_modules", "dist", "cache"})


def _header_for(path: Path) -> str:
    if path.suffix in {".ts", ".mts"}:
        return TS_HEADER
    if path.suffix == ".vue":
        return VUE_HEADER
    if path.suffix == ".css":
        return CSS_HEADER
    return PY_HEADER


def owned_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for directory in ("mcitlib", "tools", "tests", "preparations", "site/scripts"):
        base = root / directory
        if base.exists():
            for ext in ("*.py", "*.sh"):
                files.extend(p for p in base.rglob(ext) if not (SKIP_PARTS & set(p.parts)))
    site_vp = root / "site" / "docs" / ".vitepress"
    if site_vp.exists():
        for ext in ("*.ts", "*.mts", "*.vue", "*.css"):
            files.extend(p for p in site_vp.rglob(ext) if not (SKIP_PARTS & set(p.parts)))
    return sorted(files)


def has_header(text: str) -> bool:
    return "SPDX-License-Identifier:" in "\n".join(text.splitlines()[:40])


def add_header(text: str, header: str = PY_HEADER) -> str:
    if has_header(text):
        return text
    lines = text.splitlines(keepends=True)
    index = 0
    if lines and lines[0].startswith("#!"):
        index = 1
    if index < len(lines) and "coding" in lines[index] and lines[index].startswith("#"):
        index += 1
    # Third-party files keep their original license first; append MCITlib's
    # notice after the upstream license block rather than before it.
    for line_index, line in enumerate(lines[:40]):
        if "limitations under the License." in line:
            index = line_index + 1
            break
    return "".join(lines[:index]) + header + "".join(lines[index:])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="MCITlib project root")
    parser.add_argument("--check", action="store_true", help="only report files missing the header")
    args = parser.parse_args()
    missing = [p for p in owned_files(args.root.resolve()) if not has_header(p.read_text(encoding="utf-8"))]
    if args.check:
        for path in missing:
            print(path)
        print(f"SPDX missing: {len(missing)}")
        return int(bool(missing))
    for path in missing:
        path.write_text(add_header(path.read_text(encoding="utf-8"), _header_for(path)), encoding="utf-8")
        print(f"updated {path}")
    print(f"SPDX updated: {len(missing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
