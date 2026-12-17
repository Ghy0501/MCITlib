# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Keep a native video example and its auxiliary inputs on one dataset index."""
from __future__ import annotations

import json
import time
from functools import wraps
from threading import local


class _Substitution(Exception):
    """The native reader tried to recurse into a randomly chosen row."""


def require_original_sample(native, *, attempts=3):
    """Install once per worker, before any native or derived datasets are built.

    Both pinned readers catch decoding errors internally and recursively call
    self.__getitem__. Intercept that call before the replacement is decoded.
    This also works when PCLR overrides __getitem__ and calls super().
    """
    if attempts < 1:
        raise ValueError("Expected at least one video read attempt")
    cls = native.LazySupervisedDataset
    read = cls.__getitem__
    if getattr(read, "_mcit_original_sample", False):
        return
    active = local()

    @wraps(read)
    def checked(dataset, index):
        if getattr(active, "dataset", None) is dataset:
            raise _Substitution(f"Native reader requested fallback index {index}")
        previous = getattr(active, "dataset", None)
        active.dataset = dataset
        try:
            for attempt in range(1, attempts + 1):
                try:
                    return read(dataset, index)
                except _Substitution as exc:
                    row = dataset.list_data_dict[index]
                    print(json.dumps({"event": "video_read_failed", "index": int(index),
                                      "id": row.get("id"), "video": row.get("video"),
                                      "attempt": attempt, "attempts": attempts}, default=str), flush=True)
                    if attempt == attempts:
                        raise RuntimeError(
                            f"Video sample {index} ({row.get('video')}) unreadable after {attempts} attempts"
                        ) from exc
                    time.sleep(0.2 * attempt)
        finally:
            active.dataset = previous

    checked._mcit_original_sample = True
    cls.__getitem__ = checked
