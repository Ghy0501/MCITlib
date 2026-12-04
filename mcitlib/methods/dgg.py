# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Dynamic Gradient Guidance with task-specific replay preparation."""
from __future__ import annotations

from dataclasses import replace

from ..config.schema import DataSource, TaskSpec
from .base import ContinualMethod


class DGGMethod(ContinualMethod):
    id = "dgg"
    aliases = ("DGG",)
    separate_train_and_infer = False

    def select_train_data(self, task: TaskSpec) -> DataSource:
        if task.data is None:
            raise ValueError("DGG task has no data source")
        if task.task_id == 1:
            return task.data
        data_cfg = self.cfg.get("data_config", {})
        replay_path = data_cfg.get("replay_path")
        if not replay_path:
            raise ValueError("DGG task requires a replay_path matching Replay")
        image_folder = data_cfg.get("router_folder") or task.data.train_folder
        return replace(task.data, train_path=replay_path, train_folder=image_folder)
