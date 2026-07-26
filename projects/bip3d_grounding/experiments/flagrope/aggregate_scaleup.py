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
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Aggregate the four-arm seed-0 ScanNet60 camera/proposal scale-up."""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from projects.bip3d_grounding.experiments.flagrope._tracking import (
    CAMERA_PROPOSAL_SCALEUP_WANDB_GROUP,
)
from projects.bip3d_grounding.experiments.flagrope.configs.factorial import (
    SCALEUP_CORE_ARMS,
)
from projects.bip3d_grounding.experiments.flagrope.provenance import (
    file_sha256,
    load_toml,
)

__all__ = ["aggregate_scaleup_runs", "main"]

_CONDITIONS = ("clean", "rotation_3deg", "translation_5cm", "combined")
_METRICS = ("ap25", "ap50", "ar25", "ar50")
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
_EXPECTED_INTERVENTIONS = {
    "camera_off__proposal_off": set(),
    "camera_plain__proposal_off": set(),
    "camera_ray__proposal_off": {
        "camera0_ray0_point0",
        "camera1_ray0_point0",
    },
    "camera_ray__proposal_ray": {
        "camera0_ray0_point0",
        "camera0_ray1_point0",
        "camera1_ray0_point0",
        "camera1_ray1_point0",
    },
}
_EXPECTED_ASSIGNMENTS = {
    "camera_off__proposal_off": set(),
    "camera_plain__proposal_off": set(),
    "camera_ray__proposal_off": set(),
    "camera_ray__proposal_ray": {
        "identity",
        "ray_assignment_shuffle",
    },
}


def _checkpoint_evidence(run_dir: Path, result: Mapping[str, Any]) -> str:
    checkpoint = result.get("final_checkpoint")
    paths = (
        checkpoint.get("paths") if isinstance(checkpoint, Mapping) else None
    )
    if (
        not isinstance(paths, list)
        or not paths
        or not all(isinstance(path, str) for path in paths)
    ):
        raise ValueError("scale-up result has no final checkpoint evidence")
    observed = set()
    for relative_text in paths:
        relative = Path(relative_text)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("final checkpoint path leaves its managed run")
        path = (run_dir / relative).resolve()
        if not path.is_relative_to(run_dir):
            raise ValueError("final checkpoint path leaves its managed run")
        observed.add(file_sha256(path))
    expected = checkpoint.get("sha256")
    if observed != {expected}:
        raise ValueError("final checkpoint digest does not match its files")
    return str(expected)


def _load_run(run_path: Path) -> dict[str, Any]:
    run_dir = run_path.resolve()
    manifest = load_toml(run_dir / "run.toml")
    status = load_toml(run_dir / "status.toml")
    result = json.loads(
        (run_dir / "metrics" / "result.json").read_text(encoding="utf-8")
    )
    if status.get("status") != "completed" or status.get("exit_code") != 0:
        raise ValueError(f"scale-up run is not completed: {run_dir.name}")
    if manifest.get("run_id") != run_dir.name:
        raise ValueError("managed run ID does not match its directory")
    if manifest.get("git", {}).get("dirty") or result.get("source_dirty"):
        raise ValueError(f"scale-up run has dirty source: {run_dir.name}")
    if result.get("managed_run_id") != run_dir.name:
        raise ValueError("result run ID does not match managed lineage")
    if result.get("source_commit") != manifest.get("git", {}).get("commit"):
        raise ValueError("result source commit does not match managed lineage")
    if result.get("experiment_suite") != "camera_proposal_scaleup":
        raise ValueError("result is not from the camera/proposal scale-up")
    if result.get("mode") != "formal" or result.get("seed") != 0:
        raise ValueError("camera/proposal scale-up requires formal seed 0")
    if result.get("panel_id") != "scannet60-v1":
        raise ValueError("camera/proposal scale-up requires scannet60-v1")

    wandb = result.get("wandb")
    if (
        not isinstance(wandb, Mapping)
        or wandb.get("group") != CAMERA_PROPOSAL_SCALEUP_WANDB_GROUP
        or wandb.get("mode") != "online"
        or wandb.get("id") != f"bip3d-{run_dir.name}"
        or not wandb.get("url")
    ):
        raise ValueError("scale-up result has no required online W&B receipt")
    receipt_path = run_dir / "wandb_run.json"
    if not receipt_path.is_file():
        raise ValueError("scale-up run is missing its local W&B receipt")
    local_wandb = json.loads(receipt_path.read_text(encoding="utf-8"))
    if any(
        local_wandb.get(field) != wandb.get(field)
        for field in ("group", "id", "url", "mode")
    ):
        raise ValueError("scale-up W&B receipts disagree")

    arm = result.get("arm")
    history = result.get("evaluation_history")
    if not isinstance(history, list) or not history:
        raise ValueError("scale-up result has no evaluation history")
    final = history[-1]
    if final.get("step") != 2400:
        raise ValueError("scale-up result has no step-2400 evaluation")
    interventions = final.get("factorial_interventions", {})
    assignments = final.get("factorial_alignment_controls", {})
    if set(interventions) != _EXPECTED_INTERVENTIONS.get(arm):
        raise ValueError("scale-up strength interventions are incomplete")
    if set(assignments) != _EXPECTED_ASSIGNMENTS.get(arm):
        raise ValueError("scale-up assignment controls are incomplete")

    conditions = result.get("conditions")
    if not isinstance(conditions, Mapping) or set(conditions) != set(
        _CONDITIONS
    ):
        raise ValueError(
            "scale-up result has incomplete evaluation conditions"
        )
    headlines = {}
    for condition in _CONDITIONS:
        headline = conditions[condition].get("headline")
        if not isinstance(headline, Mapping) or any(
            metric not in headline for metric in _METRICS
        ):
            raise ValueError(f"scale-up {condition} metrics are incomplete")
        headlines[condition] = {
            metric: float(headline[metric]) for metric in _METRICS
        }
    return {
        "run_dir": run_dir,
        "manifest": manifest,
        "result": result,
        "conditions": headlines,
        "checkpoint_sha256": _checkpoint_evidence(run_dir, result),
    }


def _subtract(
    left: Mapping[str, Mapping[str, float]],
    right: Mapping[str, Mapping[str, float]],
) -> dict[str, dict[str, float]]:
    return {
        condition: {
            metric: float(left[condition][metric] - right[condition][metric])
            for metric in _METRICS
        }
        for condition in _CONDITIONS
    }


def aggregate_scaleup_runs(run_dirs: Sequence[Path]) -> dict[str, Any]:
    """Validate four arms and compute preregistered contrasts."""

    runs = [_load_run(Path(path)) for path in run_dirs]
    by_arm = {run["result"]["arm"]: run for run in runs}
    if len(runs) != len(SCALEUP_CORE_ARMS) or set(by_arm) != SCALEUP_CORE_ARMS:
        missing = sorted(SCALEUP_CORE_ARMS - set(by_arm))
        extra = sorted(set(by_arm) - SCALEUP_CORE_ARMS)
        raise ValueError(
            "scale-up lineage must contain every core arm once; "
            f"missing={missing}, extra={extra}"
        )

    shared = {}
    for field in _SHARED_FIELDS:
        values = {run["result"].get(field) for run in runs}
        if len(values) != 1:
            raise ValueError(f"scale-up runs disagree on {field}")
        shared[field] = values.pop()

    cells = {
        arm: {
            "managed_run_id": run["result"]["managed_run_id"],
            "wandb_id": run["result"]["wandb"]["id"],
            "wandb_url": run["result"]["wandb"]["url"],
            "final_checkpoint_sha256": run["checkpoint_sha256"],
            "conditions": run["conditions"],
            "clean": run["conditions"]["clean"],
        }
        for arm, run in sorted(by_arm.items())
    }

    def values(arm: str) -> Mapping[str, Mapping[str, float]]:
        return cells[arm]["conditions"]

    contrasts = {
        "camera_capacity_plain_minus_original": _subtract(
            values("camera_plain__proposal_off"),
            values("camera_off__proposal_off"),
        ),
        "camera_geometry_ray_minus_plain": _subtract(
            values("camera_ray__proposal_off"),
            values("camera_plain__proposal_off"),
        ),
        "proposal_ray_on_camera_ray": _subtract(
            values("camera_ray__proposal_ray"),
            values("camera_ray__proposal_off"),
        ),
        "combined_minus_original": _subtract(
            values("camera_ray__proposal_ray"),
            values("camera_off__proposal_off"),
        ),
    }
    camera = contrasts["camera_geometry_ray_minus_plain"]["clean"]
    proposal = contrasts["proposal_ray_on_camera_ray"]["clean"]
    combined = contrasts["combined_minus_original"]["clean"]
    gates = {
        "camera_geometry_positive_both": (
            camera["ap25"] > 0.0 and camera["ap50"] > 0.0
        ),
        "proposal_ray_ap25_gain": proposal["ap25"] >= 0.01,
        "proposal_ray_ap50_noninferior": proposal["ap50"] >= -0.01,
        "combined_nonnegative_both": (
            combined["ap25"] >= 0.0 and combined["ap50"] >= 0.0
        ),
        "combined_material_gain": max(combined["ap25"], combined["ap50"])
        >= 0.01,
    }
    return {
        "schema_version": 1,
        "suite": "bip3d-scannet60-camera-proposal-scaleup-v1",
        "scope": "seed0_larger_panel_descriptive_no_significance_claim",
        "shared_lineage": shared,
        "cells": cells,
        "contrasts": contrasts,
        "promotion_gates": gates,
        "passed": all(gates.values()),
        "candidate": "camera_ray__proposal_ray",
        "baseline": "camera_off__proposal_off",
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
        output = Path(metrics_dir) / "scaleup_aggregate.json"
    payload = aggregate_scaleup_runs(args.run)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "candidate": payload["candidate"],
                "passed": payload["passed"],
                "promotion_gates": payload["promotion_gates"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
