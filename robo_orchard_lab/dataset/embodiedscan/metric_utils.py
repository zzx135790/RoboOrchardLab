# Project RoboOrchard
#
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

"""Dependency-light metric aggregation helpers."""

from __future__ import annotations

__all__ = ["merge_part_metrics"]


PART_DISPLAY_NAMES = {
    "overall": "Overall",
    "scannet": "ScanNet",
    "3rscan": "3RScan",
    "matterport3d": "MP3D",
    "arkit": "ARKitScenes",
}


def merge_part_metrics(parts: list[tuple[str, dict]]) -> dict:
    """Merge per-part metric dictionaries without overwriting prior parts."""

    merged = {}
    for part, metrics in parts:
        prefix = PART_DISPLAY_NAMES.get(part, str(part))
        merged.update(
            {f"{prefix}/{key}": value for key, value in metrics.items()}
        )
    return merged
