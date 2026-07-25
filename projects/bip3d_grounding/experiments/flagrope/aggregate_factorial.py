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

"""Aggregate the complete seed-0 camera/proposal factorial screen."""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from projects.bip3d_grounding.experiments.flagrope._tracking import (
    FACTORIAL_WANDB_GROUP,
)
from projects.bip3d_grounding.experiments.flagrope.configs.factorial import (
    FACTORIAL_ARMS,
)
from projects.bip3d_grounding.experiments.flagrope.provenance import (
    file_sha256,
    load_toml,
)

__all__ = ["aggregate_factorial_runs", "main"]

_SHARED_FIELDS = (
    "source_commit",
    "shared_protocol_sha256",
    "panel_id",
    "panel_manifest_sha256",
    "panel_fingerprint_sha256",
    "detector_checkpoint_sha256",
    "bert_checkpoint_sha256",
    "anchor_file_sha256",
    "rng_protocol_version",
)
_METRICS = ("ap25", "ap50")


def _load_run(run_dir: Path) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    manifest = load_toml(run_dir / "run.toml")
    status = load_toml(run_dir / "status.toml")
    result = json.loads(
        (run_dir / "metrics" / "result.json").read_text(encoding="utf-8")
    )
    if status.get("status") != "completed" or status.get("exit_code") != 0:
        raise ValueError(f"factorial run is not completed: {run_dir.name}")
    if manifest.get("run_id") != run_dir.name:
        raise ValueError("managed run ID does not match its directory")
    if manifest.get("git", {}).get("dirty") or result.get("source_dirty"):
        raise ValueError(f"factorial run has dirty source: {run_dir.name}")
    if result.get("managed_run_id") != run_dir.name:
        raise ValueError("result run ID does not match managed lineage")
    if result.get("source_commit") != manifest.get("git", {}).get("commit"):
        raise ValueError("result source commit does not match managed lineage")
    if result.get("experiment_suite") != "factorial":
        raise ValueError("result is not from the factorial suite")
    if result.get("mode") != "formal" or result.get("seed") != 0:
        raise ValueError("factorial screen requires a formal seed-0 result")
    wandb = result.get("wandb")
    if (
        not isinstance(wandb, Mapping)
        or wandb.get("group") != FACTORIAL_WANDB_GROUP
        or wandb.get("mode") != "online"
        or wandb.get("id") != f"bip3d-{run_dir.name}"
        or not wandb.get("url")
    ):
        raise ValueError("factorial result has no required online W&B receipt")
    receipt_path = run_dir / "wandb_run.json"
    if not receipt_path.is_file():
        raise ValueError("factorial run is missing its local W&B receipt")
    local_wandb = json.loads(receipt_path.read_text(encoding="utf-8"))
    if any(
        local_wandb.get(field) != wandb.get(field)
        for field in ("group", "id", "url", "mode")
    ):
        raise ValueError("factorial W&B receipts disagree")
    checkpoint = result.get("final_checkpoint")
    checkpoint_relative_paths = (
        checkpoint.get("paths") if isinstance(checkpoint, Mapping) else None
    )
    if (
        not isinstance(checkpoint_relative_paths, list)
        or not checkpoint_relative_paths
        or not all(isinstance(path, str) for path in checkpoint_relative_paths)
    ):
        raise ValueError(
            "factorial result is missing final checkpoint evidence"
        )
    checkpoint_paths = []
    for relative_path in checkpoint_relative_paths:
        relative_path = Path(relative_path)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError("final checkpoint path leaves its managed run")
        checkpoint_path = (run_dir / relative_path).resolve()
        if not checkpoint_path.is_relative_to(run_dir):
            raise ValueError("final checkpoint path leaves its managed run")
        checkpoint_paths.append(checkpoint_path)
    observed = {file_sha256(path) for path in checkpoint_paths}
    if observed != {checkpoint.get("sha256")}:
        raise ValueError("final checkpoint digest does not match its files")
    return {"run_dir": run_dir, "manifest": manifest, "result": result}


def _headline(run: Mapping[str, Any]) -> dict[str, float]:
    values = run["result"]["conditions"]["clean"]["headline"]
    return {metric: float(values[metric]) for metric in _METRICS}


def _subtract(
    left: Mapping[str, float], right: Mapping[str, float]
) -> dict[str, float]:
    return {metric: float(left[metric] - right[metric]) for metric in _METRICS}


def _difference_in_differences(
    treatment_on: Mapping[str, float],
    treatment_off: Mapping[str, float],
    control_on: Mapping[str, float],
    control_off: Mapping[str, float],
) -> dict[str, float]:
    return {
        metric: float(
            (treatment_on[metric] - treatment_off[metric])
            - (control_on[metric] - control_off[metric])
        )
        for metric in _METRICS
    }


def aggregate_factorial_runs(run_dirs: Sequence[Path]) -> dict[str, Any]:
    """Validate all twelve cells and compute the preregistered contrasts."""

    runs = [_load_run(Path(path)) for path in run_dirs]
    by_arm = {run["result"]["arm"]: run for run in runs}
    if len(runs) != len(FACTORIAL_ARMS) or set(by_arm) != FACTORIAL_ARMS:
        missing = sorted(FACTORIAL_ARMS - set(by_arm))
        extra = sorted(set(by_arm) - FACTORIAL_ARMS)
        raise ValueError(
            "factorial lineage must contain every arm once; "
            f"missing={missing}, extra={extra}"
        )
    shared = {}
    for field in _SHARED_FIELDS:
        values = {run["result"].get(field) for run in runs}
        if len(values) != 1:
            raise ValueError(f"factorial runs disagree on {field}")
        shared[field] = values.pop()

    cells = {}
    headlines = {}
    for arm, run in sorted(by_arm.items()):
        camera_mode, proposal_mode = arm.split("__", maxsplit=1)
        headline = _headline(run)
        headlines[(camera_mode, proposal_mode)] = headline
        cells[arm] = {
            "camera_mode": camera_mode,
            "proposal_mode": proposal_mode,
            "managed_run_id": run["result"]["managed_run_id"],
            "wandb_id": run["result"]["wandb"]["id"],
            "wandb_url": run["result"]["wandb"]["url"],
            "final_checkpoint_sha256": run["result"]["final_checkpoint"][
                "sha256"
            ],
            "clean": headline,
        }

    def cell(camera: str, proposal: str) -> dict[str, float]:
        return headlines[(camera, proposal)]

    camera_capacity = {
        proposal: _subtract(
            cell("camera_plain", proposal), cell("camera_off", proposal)
        )
        for proposal in (
            "proposal_off",
            "proposal_ray",
            "proposal_point",
            "proposal_dual",
        )
    }
    camera_geometry = {
        proposal: _subtract(
            cell("camera_ray", proposal), cell("camera_plain", proposal)
        )
        for proposal in camera_capacity
    }
    proposal_ray = {
        camera: {
            "point_off": _subtract(
                cell(camera, "proposal_ray"), cell(camera, "proposal_off")
            ),
            "point_on": _subtract(
                cell(camera, "proposal_dual"), cell(camera, "proposal_point")
            ),
        }
        for camera in ("camera_off", "camera_plain", "camera_ray")
    }
    proposal_point = {
        camera: {
            "ray_off": _subtract(
                cell(camera, "proposal_point"), cell(camera, "proposal_off")
            ),
            "ray_on": _subtract(
                cell(camera, "proposal_dual"), cell(camera, "proposal_ray")
            ),
        }
        for camera in proposal_ray
    }
    ray_point_interaction = {
        camera: _difference_in_differences(
            cell(camera, "proposal_dual"),
            cell(camera, "proposal_point"),
            cell(camera, "proposal_ray"),
            cell(camera, "proposal_off"),
        )
        for camera in proposal_ray
    }
    current = cell("camera_ray", "proposal_off")
    combined = cell("camera_ray", "proposal_dual")
    best_ap25 = max(cells, key=lambda arm: cells[arm]["clean"]["ap25"])
    best_ap50 = max(cells, key=lambda arm: cells[arm]["clean"]["ap50"])
    return {
        "schema_version": 1,
        "suite": "bip3d-scannet6-camera-proposal-factorial-v1",
        "scope": "seed0_mechanism_screen_no_significance_claim",
        "shared_lineage": shared,
        "cells": cells,
        "contrasts": {
            "camera_capacity_plain_minus_off": camera_capacity,
            "camera_geometry_ray_minus_plain": camera_geometry,
            "proposal_ray": proposal_ray,
            "proposal_point": proposal_point,
            "proposal_ray_x_point": ray_point_interaction,
            "combined_minus_current": _subtract(combined, current),
        },
        "descriptive_verdict": {
            "best_clean_ap25_arm": best_ap25,
            "best_clean_ap50_arm": best_ap50,
            "current_arm": "camera_ray__proposal_off",
            "combined_arm": "camera_ray__proposal_dual",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    output = args.output
    if output is None:
        metrics_dir = os.environ.get("WORKSPACE_METRICS_DIR")
        if not metrics_dir:
            raise RuntimeError("--output or WORKSPACE_METRICS_DIR is required")
        output = Path(metrics_dir) / "factorial_aggregate.json"
    payload = aggregate_factorial_runs(args.run)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload["descriptive_verdict"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
