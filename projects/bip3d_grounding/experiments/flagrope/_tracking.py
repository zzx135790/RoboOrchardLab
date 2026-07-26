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

"""Required W&B lifecycle for managed ScanNet6 training runs."""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Mapping

from accelerate import Accelerator

WANDB_GROUP = "bip3d-scannet6-flagrope-pilot-v2"
MECHANISM_WANDB_GROUP = "bip3d-scannet6-flagrope-mechanism-v1"
CAMERA_CAUSAL_WANDB_GROUP = "bip3d-scannet6-camera-geometry-causal-v1"
CAMERA_QUALIFICATION_WANDB_GROUP = "bip3d-scannet6-camera-mechanism-v2"
CAMERA_SCALEUP_WANDB_GROUP = "bip3d-scannet60-camera-geometry-v1"
TOKEN_GEOMETRY_WANDB_GROUP = "bip3d-scannet6-token-geometry-causal-v1"
FACTORIAL_WANDB_GROUP = "bip3d-scannet6-camera-proposal-factorial-v1"
CAMERA_PROPOSAL_SCALEUP_WANDB_GROUP = (
    "bip3d-scannet60-camera-proposal-scaleup-v1"
)
WANDB_PROJECT = "tokenmap-flag-rope"

__all__ = [
    "WANDB_GROUP",
    "MECHANISM_WANDB_GROUP",
    "CAMERA_CAUSAL_WANDB_GROUP",
    "CAMERA_QUALIFICATION_WANDB_GROUP",
    "CAMERA_SCALEUP_WANDB_GROUP",
    "TOKEN_GEOMETRY_WANDB_GROUP",
    "FACTORIAL_WANDB_GROUP",
    "CAMERA_PROPOSAL_SCALEUP_WANDB_GROUP",
    "WANDB_PROJECT",
    "initialize_wandb",
    "wandb_identity",
]


def wandb_identity(
    environment: Mapping[str, str],
    arm: str,
    seed: int,
    *,
    group: str = WANDB_GROUP,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Derive one stable W&B identity from a managed workspace run."""

    artifact_text = environment.get("WORKSPACE_ARTIFACT_DIR")
    wandb_text = environment.get("WANDB_DIR")
    if not artifact_text or not wandb_text:
        raise RuntimeError("WORKSPACE_ARTIFACT_DIR and WANDB_DIR are required")
    artifact_dir = Path(artifact_text)
    wandb_dir = Path(wandb_text)
    if not artifact_dir.is_absolute() or not wandb_dir.is_absolute():
        raise RuntimeError("workspace run paths must be absolute")
    if not wandb_dir.is_relative_to(artifact_dir):
        raise RuntimeError("WANDB_DIR must be inside WORKSPACE_ARTIFACT_DIR")
    managed_run_id = artifact_dir.name
    return {
        "project": WANDB_PROJECT,
        "group": group,
        "name": f"{arm}-seed{seed}",
        "id": f"bip3d-{managed_run_id}",
        "resume": "never",
        "mode": "online",
        "tags": tags
        or [
            "bip3d",
            "scannet6",
            "stage1",
            "fp32",
            arm,
            f"seed-{seed}",
        ],
    }


def initialize_wandb(
    accelerator: Accelerator,
    *,
    environment: Mapping[str, str],
    arm: str,
    seed: int,
    config: Mapping[str, Any],
    group: str = WANDB_GROUP,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Initialize required online W&B and publish a local identity receipt."""

    identity = wandb_identity(environment, arm, seed, group=group, tags=tags)
    init_kwargs = {
        key: identity[key]
        for key in ("group", "name", "id", "resume", "mode", "tags")
    }
    try:
        accelerator.init_trackers(
            identity["project"],
            config=dict(config),
            init_kwargs={"wandb": init_kwargs},
        )
        run = accelerator.get_tracker("wandb", unwrap=True)
    except Exception as error:
        raise RuntimeError(
            f"required W&B run failed to initialize: {error}"
        ) from error
    if not getattr(run, "id", None) or not getattr(run, "url", None):
        raise RuntimeError(
            "required W&B initialization returned no run receipt"
        )

    receipt = {
        **identity,
        "id": run.id,
        "url": run.url,
        "entity": getattr(run, "entity", None),
        "project": getattr(run, "project", identity["project"]),
    }
    receipt_path = (
        Path(environment["WORKSPACE_ARTIFACT_DIR"]) / "wandb_run.json"
    )
    receipt_path.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return receipt
