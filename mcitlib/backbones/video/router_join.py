# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Select the routed answer by question ID in a single CL-VISTA cell."""
import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from .protocol import ROUTER_LABELS, routed_predictions


def read_predictions(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


@contextmanager
def atomic_output(path):
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            yield handle
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--router-predictions", type=Path, required=True)
    parser.add_argument("--experts", type=json.loads, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fallback-expert", default=None)
    parser.add_argument("--router-protocol")
    args = parser.parse_args()
    if set(args.experts) - set(ROUTER_LABELS.values()):
        parser.error("expert names must correspond to the historical CL-VISTA label pool")
    questions = json.loads(args.questions.read_text())
    router = read_predictions(args.router_predictions)
    if args.router_protocol and any(row.get("router_protocol") != args.router_protocol for row in router):
        raise ValueError("Unexpected router generation protocol")
    experts = {expert: read_predictions(path) for expert, path in args.experts.items()}
    routed, audit = routed_predictions(questions, router, experts, fallback_expert=args.fallback_expert)
    if audit["missing"]:
        raise ValueError(f"Selected experts produced {audit['selected']} of {audit['expected']} requested answers")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(args.output.with_name("route-coverage.json")) as handle:
        json.dump(audit, handle, indent=2, ensure_ascii=False)
    with atomic_output(args.output) as handle:
        for row in routed:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
