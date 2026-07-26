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

"""Contracts for the four-arm ScanNet60 camera/proposal scale-up."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path

import pytest

from projects.bip3d_grounding.experiments.flagrope import (
    aggregate_scaleup,
    run_pilot,
)
from projects.bip3d_grounding.experiments.flagrope._tracking import (
    CAMERA_PROPOSAL_SCALEUP_WANDB_GROUP,
)
from projects.bip3d_grounding.experiments.flagrope.configs.factorial import (
    SCALEUP_CORE_ARMS,
)


def test_scaleup_core_arms_are_the_preregistered_four():
    assert SCALEUP_CORE_ARMS == {
        "camera_off__proposal_off",
        "camera_plain__proposal_off",
        "camera_ray__proposal_off",
        "camera_ray__proposal_ray",
    }


@pytest.mark.parametrize(
    "arm", ["camera_off__proposal_point", "camera_ray__proposal_dual"]
)
def test_scaleup_rejects_noncore_arms_before_preflight(arm, monkeypatch):
    monkeypatch.setattr(
        run_pilot,
        "preflight",
        lambda *args, **kwargs: pytest.fail("preflight must not run"),
    )

    with pytest.raises(ValueError, match="four core arms"):
        run_pilot.build_launch_spec(
            arm,
            seed=0,
            smoke=False,
            environment={},
            suite="camera_proposal_scaleup",
        )


def test_scaleup_rejects_nonzero_seed_before_preflight(monkeypatch):
    monkeypatch.setattr(
        run_pilot,
        "preflight",
        lambda *args, **kwargs: pytest.fail("preflight must not run"),
    )

    with pytest.raises(ValueError, match="requires seed 0"):
        run_pilot.build_launch_spec(
            "camera_ray__proposal_ray",
            seed=1,
            smoke=False,
            environment={},
            suite="camera_proposal_scaleup",
        )


def test_scaleup_rejects_wrong_panel_before_preflight(tmp_path, monkeypatch):
    monkeypatch.setattr(
        run_pilot,
        "_load_manifest",
        lambda path: {"panel_id": "scannet6-v1"},
    )
    monkeypatch.setattr(
        run_pilot,
        "preflight",
        lambda *args, **kwargs: pytest.fail("preflight must not run"),
    )

    with pytest.raises(ValueError, match="requires scannet60-v1"):
        run_pilot.build_launch_spec(
            "camera_ray__proposal_ray",
            seed=0,
            smoke=False,
            environment={},
            suite="camera_proposal_scaleup",
            manifest_path=tmp_path / "wrong-panel.json",
        )


def test_scaleup_controls_cover_camera_and_proposal_ray():
    camera = run_pilot._scaleup_intervention_conditions(
        "camera_ray__proposal_off"
    )
    combined = run_pilot._scaleup_intervention_conditions(
        "camera_ray__proposal_ray"
    )
    assignments = run_pilot._scaleup_alignment_conditions(
        "camera_ray__proposal_ray"
    )

    assert [run_pilot._factorial_condition_key(row) for row in camera] == [
        "camera0_ray0_point0",
        "camera1_ray0_point0",
    ]
    assert [run_pilot._factorial_condition_key(row) for row in combined] == [
        "camera0_ray0_point0",
        "camera0_ray1_point0",
        "camera1_ray0_point0",
        "camera1_ray1_point0",
    ]
    assert [row["key"] for row in assignments] == [
        "identity",
        "ray_assignment_shuffle",
    ]


def _write_scaleup_run(tmp_path: Path, arm: str, index: int) -> Path:
    run_dir = tmp_path / f"run-{index:02d}"
    (run_dir / "metrics").mkdir(parents=True)
    checkpoint = run_dir / "checkpoints" / "final" / "model.safetensors"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(f"checkpoint-{arm}".encode())
    checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    effects = {
        "camera_off__proposal_off": (0.0, 0.0),
        "camera_plain__proposal_off": (0.005, 0.005),
        "camera_ray__proposal_off": (0.02, 0.02),
        "camera_ray__proposal_ray": (0.04, 0.025),
    }
    ap25_effect, ap50_effect = effects[arm]
    conditions = {}
    for offset, condition in enumerate(
        ("clean", "rotation_3deg", "translation_5cm", "combined")
    ):
        conditions[condition] = {
            "headline": {
                "ap25": 0.5 + ap25_effect - 0.01 * offset,
                "ap50": 0.3 + ap50_effect - 0.01 * offset,
                "ar25": 0.7 + ap25_effect - 0.01 * offset,
                "ar50": 0.4 + ap50_effect - 0.01 * offset,
            }
        }
    intervention_keys = aggregate_scaleup._EXPECTED_INTERVENTIONS[arm]
    assignment_keys = aggregate_scaleup._EXPECTED_ASSIGNMENTS[arm]
    wandb = {
        "group": CAMERA_PROPOSAL_SCALEUP_WANDB_GROUP,
        "id": f"bip3d-{run_dir.name}",
        "url": f"https://wandb.example/{run_dir.name}",
        "mode": "online",
    }
    result = {
        "managed_run_id": run_dir.name,
        "source_commit": "source",
        "source_dirty": False,
        "arm": arm,
        "seed": 0,
        "mode": "formal",
        "experiment_suite": "camera_proposal_scaleup",
        "panel_id": "scannet60-v1",
        "shared_protocol_sha256": "protocol",
        "panel_manifest_sha256": "manifest",
        "panel_fingerprint_sha256": "panel",
        "detector_checkpoint_sha256": "detector",
        "bert_checkpoint_sha256": "bert",
        "anchor_file_sha256": "anchor",
        "rng_protocol_version": "scaleup-v1",
        "wandb": wandb,
        "conditions": conditions,
        "evaluation_history": [
            {
                "step": 2400,
                "factorial_interventions": {
                    key: {} for key in intervention_keys
                },
                "factorial_alignment_controls": {
                    key: {} for key in assignment_keys
                },
            }
        ],
        "final_checkpoint": {
            "sha256": checkpoint_sha256,
            "paths": ["checkpoints/final/model.safetensors"],
        },
    }
    (run_dir / "run.toml").write_text(
        f'run_id = "{run_dir.name}"\n'
        '[git]\ncommit = "source"\ndirty = false\n',
        encoding="utf-8",
    )
    (run_dir / "status.toml").write_text(
        f'status = "completed"\nrun_id = "{run_dir.name}"\nexit_code = 0\n',
        encoding="utf-8",
    )
    (run_dir / "wandb_run.json").write_text(
        json.dumps(wandb), encoding="utf-8"
    )
    (run_dir / "metrics" / "result.json").write_text(
        json.dumps(result), encoding="utf-8"
    )
    return run_dir


def test_scaleup_aggregate_computes_preregistered_contrasts(tmp_path):
    runs = [
        _write_scaleup_run(tmp_path, arm, index)
        for index, arm in enumerate(sorted(SCALEUP_CORE_ARMS))
    ]

    aggregate = aggregate_scaleup.aggregate_scaleup_runs(runs)

    assert set(aggregate["cells"]) == SCALEUP_CORE_ARMS
    assert aggregate["contrasts"]["camera_geometry_ray_minus_plain"]["clean"][
        "ap25"
    ] == pytest.approx(0.015)
    assert aggregate["contrasts"]["proposal_ray_on_camera_ray"]["clean"][
        "ap25"
    ] == pytest.approx(0.02)
    assert aggregate["contrasts"]["combined_minus_original"]["clean"][
        "ap50"
    ] == pytest.approx(0.025)
    assert aggregate["passed"] is True


def test_scaleup_aggregate_rejects_incomplete_core_panel(tmp_path):
    runs = [
        _write_scaleup_run(tmp_path, arm, index)
        for index, arm in enumerate(sorted(SCALEUP_CORE_ARMS)[:-1])
    ]

    with pytest.raises(ValueError, match="every core arm once"):
        aggregate_scaleup.aggregate_scaleup_runs(runs)


def test_scaleup_aggregate_rejects_missing_assignment_control(tmp_path):
    runs = [
        _write_scaleup_run(tmp_path, arm, index)
        for index, arm in enumerate(sorted(SCALEUP_CORE_ARMS))
    ]
    combined = next(
        run
        for run in runs
        if "camera_ray__proposal_ray"
        in (run / "metrics" / "result.json").read_text(encoding="utf-8")
    )
    path = combined / "metrics" / "result.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    result["evaluation_history"][-1]["factorial_alignment_controls"].pop(
        "ray_assignment_shuffle"
    )
    path.write_text(json.dumps(result), encoding="utf-8")

    with pytest.raises(ValueError, match="assignment controls"):
        aggregate_scaleup.aggregate_scaleup_runs(runs)
