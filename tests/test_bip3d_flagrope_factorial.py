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

"""Contracts for the ScanNet6 camera/proposal factorial screen."""

from __future__ import annotations
import hashlib
import json

import pytest
import torch

from projects.bip3d_grounding.experiments.flagrope import (
    aggregate_factorial,
    run_pilot,
)
from projects.bip3d_grounding.experiments.flagrope.configs.factorial import (
    FACTORIAL_ARMS,
    resolve_factorial_config,
)
from projects.bip3d_grounding.plugins.flagrope.proposal import (
    ProposalFlagRoPEAttention,
)


@pytest.mark.parametrize("arm", sorted(FACTORIAL_ARMS))
def test_factorial_arm_has_fixed_head_slots_and_declared_strengths(arm: str):
    config = resolve_factorial_config(arm)
    camera_mode, proposal_mode = arm.split("__")
    camera = config["decoder_overrides"]["deformable_model"]["flagrope"]
    proposal = config["decoder_overrides"]["graph_model"]

    assert config["experiment_arm"] == arm
    assert (camera["num_content_heads"], camera["num_ray_heads"]) == (4, 4)
    assert camera["num_point_heads"] == 0
    assert (proposal["num_content_heads"], proposal["num_ray_heads"]) == (4, 2)
    assert proposal["num_point_heads"] == 2
    assert camera["geometry_strength"] == (camera_mode == "camera_ray")
    assert camera["gate_trainable"] == (camera_mode != "camera_off")
    assert proposal["ray_strength"] == (
        proposal_mode in {"proposal_ray", "proposal_dual"}
    )
    assert proposal["point_strength"] == (
        proposal_mode in {"proposal_point", "proposal_dual"}
    )


def test_factorial_matrix_contains_current_and_combined_arms():
    assert len(FACTORIAL_ARMS) == 12
    assert "camera_ray__proposal_off" in FACTORIAL_ARMS
    assert "camera_ray__proposal_dual" in FACTORIAL_ARMS
    assert set(run_pilot.CONFIG_MODULES).isdisjoint(FACTORIAL_ARMS)
    assert run_pilot.FACTORIAL_ARMS == FACTORIAL_ARMS


def test_factorial_suite_rejects_nonzero_seed_before_preflight(monkeypatch):
    def unexpected_preflight(*args, **kwargs):
        raise AssertionError("preflight must not run for an invalid seed")

    monkeypatch.setattr(run_pilot, "preflight", unexpected_preflight)

    with pytest.raises(ValueError, match="factorial screen requires seed 0"):
        run_pilot.build_launch_spec(
            "camera_ray__proposal_dual",
            seed=1,
            smoke=False,
            environment={},
            suite="factorial",
        )


@pytest.mark.parametrize(
    ("arm", "count", "reference"),
    [
        ("camera_ray__proposal_off", 2, "camera1_ray0_point0"),
        ("camera_off__proposal_dual", 4, "camera0_ray1_point1"),
        ("camera_ray__proposal_dual", 8, "camera1_ray1_point1"),
        ("camera_plain__proposal_point", 0, None),
    ],
)
def test_factorial_interventions_are_bounded_to_key_checkpoints(
    arm: str, count: int, reference: str | None
):
    conditions = run_pilot._factorial_intervention_conditions(arm)

    assert len(conditions) == count
    if reference is not None:
        assert run_pilot._factorial_condition_key(conditions[-1]) == reference


def test_factorial_alignment_controls_target_combined_checkpoint_only():
    controls = run_pilot._factorial_alignment_conditions(
        "camera_ray__proposal_dual"
    )

    assert [condition["key"] for condition in controls] == [
        "identity",
        "ray_assignment_shuffle",
        "point_assignment_shuffle",
        "ray_point_assignment_shuffle",
    ]
    assert (
        run_pilot._factorial_alignment_conditions("camera_off__proposal_dual")
        == ()
    )


def test_proposal_diagnostic_summary_records_phase_and_anchor_variation():
    layer = ProposalFlagRoPEAttention(
        embed_dims=16,
        num_heads=4,
        num_content_heads=2,
        num_ray_heads=1,
        num_point_heads=1,
    )
    layer.last_diagnostics = {
        "rays": torch.randn(1, 2, 4, 6),
        "points": torch.randn(1, 2, 4, 3),
        "anchors": torch.randn(1, 4, 3),
        "attention_entropy": 1.0,
        "ray_assignment": torch.tensor([1, 0, 3, 2]),
        "point_assignment": None,
    }

    row = run_pilot._proposal_diagnostics(layer)[0]

    assert row["ray_phase_token_std_mean"] > 0.0
    assert row["point_phase_token_std_mean"] > 0.0
    assert row["point_token_std_mean"] > 0.0
    assert row["anchor_token_std_mean"] > 0.0
    assert row["ray_assignment_fixed_fraction"] == 0.0


def test_proposal_attention_comparison_uses_proposal_axis_name():
    reference = [{"layer": torch.tensor([[[[0.5, 0.5]]]])}]
    changed = [{"layer": torch.tensor([[[[0.1, 0.9]]]])}]

    comparison = run_pilot._attention_comparison(
        reference, changed, top1_axis_name="proposal"
    )

    assert comparison["median_symmetric_kl"] > 0.0
    assert comparison["median_top1_proposal_flip_fraction"] == 1.0
    assert "median_top1_camera_flip_fraction" not in comparison


def test_final_checkpoint_evidence_accepts_identical_save_copies(tmp_path):
    checkpoint_dir = tmp_path / "checkpoints"
    first = checkpoint_dir / "step" / "model.safetensors"
    second = checkpoint_dir / "step" / "model" / "model.safetensors"
    first.parent.mkdir(parents=True)
    second.parent.mkdir(parents=True)
    first.write_bytes(b"same model")
    second.write_bytes(b"same model")

    evidence = run_pilot._final_checkpoint_evidence(
        checkpoint_dir, artifact_dir=tmp_path
    )

    assert len(evidence["sha256"]) == 64
    assert set(evidence["paths"]) == {
        "checkpoints/step/model.safetensors",
        "checkpoints/step/model/model.safetensors",
    }


def test_final_checkpoint_evidence_rejects_conflicting_models(tmp_path):
    checkpoint_dir = tmp_path / "checkpoints"
    first = checkpoint_dir / "one" / "model.safetensors"
    second = checkpoint_dir / "two" / "model.safetensors"
    first.parent.mkdir(parents=True)
    second.parent.mkdir(parents=True)
    first.write_bytes(b"one")
    second.write_bytes(b"two")

    with pytest.raises(RuntimeError, match="conflicting final checkpoints"):
        run_pilot._final_checkpoint_evidence(
            checkpoint_dir, artifact_dir=tmp_path
        )


def _write_factorial_run(tmp_path, arm: str, index: int):
    run_dir = tmp_path / f"run-{index:02d}"
    (run_dir / "metrics").mkdir(parents=True)
    checkpoint = run_dir / "checkpoints" / "final" / "model.safetensors"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(f"checkpoint-{arm}".encode())
    checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    camera_mode, proposal_mode = arm.split("__")
    camera_effect = {
        "camera_off": 0.0,
        "camera_plain": 0.01,
        "camera_ray": 0.02,
    }[camera_mode]
    proposal_effect = {
        "proposal_off": 0.0,
        "proposal_ray": 0.03,
        "proposal_point": 0.04,
        "proposal_dual": 0.08,
    }[proposal_mode]
    common = {
        "source_commit": "source",
        "shared_protocol_sha256": "protocol",
        "panel_id": "scannet6-v1",
        "panel_manifest_sha256": "manifest",
        "panel_fingerprint_sha256": "panel",
        "detector_checkpoint_sha256": "detector",
        "bert_checkpoint_sha256": "bert",
        "anchor_file_sha256": "anchor",
        "rng_protocol_version": "factorial-v1",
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
    result = {
        **common,
        "managed_run_id": run_dir.name,
        "source_dirty": False,
        "experiment_suite": "factorial",
        "mode": "formal",
        "seed": 0,
        "arm": arm,
        "wandb": {
            "group": "bip3d-scannet6-camera-proposal-factorial-v1",
            "id": f"bip3d-{run_dir.name}",
            "url": f"https://wandb.example/{run_dir.name}",
            "mode": "online",
        },
        "final_checkpoint": {
            "sha256": checkpoint_sha256,
            "paths": ["checkpoints/final/model.safetensors"],
        },
        "conditions": {
            "clean": {
                "headline": {
                    "ap25": 0.5 + camera_effect + proposal_effect,
                    "ap50": 0.3 + camera_effect + proposal_effect / 2,
                }
            }
        },
    }
    (run_dir / "wandb_run.json").write_text(
        json.dumps(result["wandb"]), encoding="utf-8"
    )
    (run_dir / "metrics" / "result.json").write_text(
        json.dumps(result), encoding="utf-8"
    )
    return run_dir


def test_factorial_aggregate_computes_current_combined_and_main_effects(
    tmp_path,
):
    run_dirs = [
        _write_factorial_run(tmp_path, arm, index)
        for index, arm in enumerate(sorted(FACTORIAL_ARMS))
    ]

    aggregate = aggregate_factorial.aggregate_factorial_runs(run_dirs)

    assert len(aggregate["cells"]) == 12
    assert aggregate["contrasts"]["combined_minus_current"][
        "ap25"
    ] == pytest.approx(0.08)
    assert aggregate["contrasts"]["camera_geometry_ray_minus_plain"][
        "proposal_off"
    ]["ap50"] == pytest.approx(0.01)
    assert aggregate["contrasts"]["proposal_ray"]["camera_ray"]["point_off"][
        "ap25"
    ] == pytest.approx(0.03)
    assert aggregate["contrasts"]["proposal_point"]["camera_ray"]["ray_on"][
        "ap25"
    ] == pytest.approx(0.05)


def test_factorial_aggregate_rejects_incomplete_matrix(tmp_path):
    run_dirs = [
        _write_factorial_run(tmp_path, arm, index)
        for index, arm in enumerate(sorted(FACTORIAL_ARMS)[:-1])
    ]

    with pytest.raises(ValueError, match="contain every arm once"):
        aggregate_factorial.aggregate_factorial_runs(run_dirs)


def test_factorial_aggregate_rejects_missing_required_wandb(tmp_path):
    run_dirs = [
        _write_factorial_run(tmp_path, arm, index)
        for index, arm in enumerate(sorted(FACTORIAL_ARMS))
    ]
    result_path = run_dirs[0] / "metrics" / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result.pop("wandb")
    result_path.write_text(json.dumps(result), encoding="utf-8")

    with pytest.raises(ValueError, match="required online W&B receipt"):
        aggregate_factorial.aggregate_factorial_runs(run_dirs)


def test_factorial_aggregate_rejects_checkpoint_outside_managed_run(tmp_path):
    run_dirs = [
        _write_factorial_run(tmp_path, arm, index)
        for index, arm in enumerate(sorted(FACTORIAL_ARMS))
    ]
    result_path = run_dirs[0] / "metrics" / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result["final_checkpoint"]["paths"] = ["../outside.safetensors"]
    result_path.write_text(json.dumps(result), encoding="utf-8")

    with pytest.raises(ValueError, match="path leaves its managed run"):
        aggregate_factorial.aggregate_factorial_runs(run_dirs)
