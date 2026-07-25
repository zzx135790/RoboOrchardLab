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

"""Dependency-light tests for the BIP3D FlagRoPE experiment adapters."""

from __future__ import annotations
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).parents[1]


def _load(relative: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


proposal = _load(
    "projects/bip3d_grounding/plugins/flagrope/proposal.py",
    "flagrope_proposal_standalone",
)
camera = _load(
    "projects/bip3d_grounding/plugins/flagrope/camera.py",
    "flagrope_camera_standalone",
)
decomposition = _load(
    "projects/bip3d_grounding/plugins/flagrope/_decomposition.py",
    "flagrope_decomposition_standalone",
)
metric_utils = _load(
    "robo_orchard_lab/dataset/embodiedscan/metric_utils.py",
    "flagrope_metric_utils_standalone",
)
pose_noise = _load(
    "robo_orchard_lab/dataset/embodiedscan/pose_noise.py",
    "flagrope_pose_noise_standalone",
)

from projects.bip3d_grounding.plugins.flagrope.geometry import (  # noqa: E402
    QueryFrameGeometryAdapter,
)
from robo_orchard_lab.models.bip3d.grounding_decoder.context import (  # noqa: E402
    BBox3DAttentionContext,
)


def _inputs(batch=2, cameras=3):
    extrinsic = torch.eye(4).repeat(batch, cameras, 1, 1)
    extrinsic[:, :, 0, 3] = torch.arange(cameras).float()
    return {
        "extrinsic": extrinsic,
        "pose_noise_sigma": torch.zeros(batch, cameras, 6),
    }


def _context(
    anchors,
    *,
    inputs=None,
    num_free_queries=None,
    decoder_layer_index=0,
    initial_camera_ids=None,
    point_ownership="camera_attached",
):
    inputs = _inputs(batch=anchors.shape[0]) if inputs is None else inputs
    free_queries = (
        anchors.shape[1] if num_free_queries is None else num_free_queries
    )
    num_cameras = inputs["extrinsic"].shape[1]
    if initial_camera_ids is None and free_queries % num_cameras == 0:
        initial_camera_ids = torch.arange(num_cameras).repeat(
            free_queries // num_cameras
        )
    return BBox3DAttentionContext(
        anchors=anchors,
        inputs=inputs,
        num_free_queries=num_free_queries,
        decoder_layer_index=decoder_layer_index,
        initial_camera_ids=initial_camera_ids,
        point_ownership=point_ownership,
    )


def test_attention_context_legacy_constructor_uses_safe_defaults():
    context = BBox3DAttentionContext(
        torch.zeros(1, 2, 9), {"extrinsic": torch.eye(4)[None, None]}, None
    )

    assert context.decoder_layer_index == 0
    assert context.initial_camera_ids is None
    assert context.point_ownership == "camera_attached"


def test_disabled_proposal_attention_is_exact_upstream_mha():
    torch.manual_seed(4)
    layer = proposal.ProposalFlagRoPEAttention(enabled=False)
    query = torch.randn(2, 7, 256)
    query_pos = torch.randn_like(query)
    mask = torch.zeros(7, 7, dtype=torch.bool)
    mask[2, 5] = True
    expected = (
        layer.attn(
            (query + query_pos).transpose(0, 1),
            (query + query_pos).transpose(0, 1),
            query.transpose(0, 1),
            attn_mask=mask,
            need_weights=False,
        )[0].transpose(0, 1)
        + query
    )
    actual = layer(
        query=query,
        query_pos=query_pos,
        attn_mask=mask,
        decoder_context=_context(torch.randn(2, 7, 9)),
    )
    torch.testing.assert_close(actual, expected)


def test_proposal_camera_routing_matches_instance_bank_flattening():
    extrinsic = torch.eye(4).repeat(1, 3, 1, 1)
    extrinsic[:, :, 0, 3] = torch.tensor([0.0, 1.0, 2.0])
    anchors = torch.zeros(1, 6, 9)
    anchors[:, :, 2] = 3
    layer = proposal.ProposalFlagRoPEAttention()
    ids = torch.arange(anchors.shape[1]) % extrinsic.shape[1]
    geometry = layer.geometry_adapter(anchors[..., :3], extrinsic, ids)
    assert ids.tolist() == [0, 1, 2, 0, 1, 2]
    assert geometry.points.shape == (1, 3, 6, 3)
    assert not torch.equal(geometry.rays[:, 0, 0], geometry.rays[:, 0, 1])


class _RecordingGeometryAdapter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter = QueryFrameGeometryAdapter(scene_scale=10.0)
        self.camera_ids = None

    def forward(self, points, world_to_camera_mat, camera_ids):
        self.camera_ids = camera_ids.clone()
        return self.adapter(points, world_to_camera_mat, camera_ids)


def test_proposal_attention_consumes_explicit_initial_camera_ids():
    adapter = _RecordingGeometryAdapter()
    layer = proposal.ProposalFlagRoPEAttention(geometry_adapter=adapter)
    query = torch.randn(1, 4, 256)
    anchors = torch.randn(1, 4, 9)
    camera_ids = torch.tensor([1, 0, 1, 0])

    layer(
        query,
        decoder_context=_context(
            anchors,
            inputs=_inputs(batch=1, cameras=2),
            initial_camera_ids=camera_ids,
        ),
    )

    assert torch.equal(adapter.camera_ids, camera_ids)


def test_inactive_proposal_layer_is_exact_upstream_mha():
    torch.manual_seed(17)
    scoped = proposal.ProposalFlagRoPEAttention(active_decoder_layers=(0,))
    baseline = proposal.ProposalFlagRoPEAttention(enabled=False)
    baseline.load_state_dict(scoped.state_dict())
    query = torch.randn(1, 4, 256)
    query_pos = torch.randn_like(query)
    context = _context(
        torch.randn(1, 4, 9),
        inputs=_inputs(batch=1, cameras=2),
        decoder_layer_index=1,
        point_ownership="world_fixed",
    )

    actual = scoped(query=query, query_pos=query_pos, decoder_context=context)
    expected = baseline(
        query=query, query_pos=query_pos, decoder_context=context
    )

    torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)


def test_zero_strength_proposal_attention_is_exact_upstream_mha():
    torch.manual_seed(18)
    scoped = proposal.ProposalFlagRoPEAttention(
        ray_strength=0.0, point_strength=0.0
    )
    baseline = proposal.ProposalFlagRoPEAttention(enabled=False)
    baseline.load_state_dict(scoped.state_dict())
    query = torch.randn(1, 4, 256)
    query_pos = torch.randn_like(query)
    context = _context(
        torch.randn(1, 4, 9), inputs=_inputs(batch=1, cameras=2)
    )

    actual = scoped(query=query, query_pos=query_pos, decoder_context=context)
    expected = baseline(
        query=query, query_pos=query_pos, decoder_context=context
    )

    torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)
    assert "_ray_strength" not in scoped.state_dict()
    assert "_point_strength" not in scoped.state_dict()


def test_zero_strength_proposal_attention_clears_stale_diagnostics():
    layer = proposal.ProposalFlagRoPEAttention()
    layer.diagnostic_enabled = True
    layer.last_diagnostics = {"attention_probabilities": torch.ones(1)}
    layer.set_geometry_strengths(ray_strength=0.0, point_strength=0.0)

    layer(query=torch.randn(1, 4, 256))

    assert layer.last_diagnostics is None


def test_proposal_geometry_strengths_control_independent_head_slots():
    layer = proposal.ProposalFlagRoPEAttention(
        embed_dims=16,
        num_heads=4,
        num_content_heads=2,
        num_ray_heads=1,
        num_point_heads=1,
    )
    value = torch.arange(64, dtype=torch.float32).reshape(1, 4, 4, 4)
    rays = torch.tensor([[[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]] * 4])
    points = torch.tensor([[[1.0, 2.0, 3.0]] * 4])

    ray_only = layer._apply_geometry(
        value,
        rays,
        points,
        ray_phase_scale=1.0,
        point_phase_scale=0.0,
    )
    point_only = layer._apply_geometry(
        value,
        rays,
        points,
        ray_phase_scale=0.0,
        point_phase_scale=1.0,
    )

    torch.testing.assert_close(ray_only[:, :2], value[:, :2])
    torch.testing.assert_close(ray_only[:, 3], value[:, 3])
    assert not torch.equal(ray_only[:, 2], value[:, 2])
    torch.testing.assert_close(point_only[:, :3], value[:, :3])
    assert not torch.equal(point_only[:, 3], value[:, 3])


def test_temporary_proposal_strengths_restore_after_failure():
    layer = proposal.ProposalFlagRoPEAttention(
        ray_strength=1.0, point_strength=0.5
    )

    with pytest.raises(RuntimeError, match="stop"):
        with proposal.temporary_proposal_geometry_strengths(
            layer, ray_strength=0.25, point_strength=0.75
        ):
            assert layer.ray_strength == pytest.approx(0.25)
            assert layer.point_strength == pytest.approx(0.75)
            raise RuntimeError("stop")

    assert layer.ray_strength == pytest.approx(1.0)
    assert layer.point_strength == pytest.approx(0.5)
    with pytest.raises(ValueError, match="ray_strength"):
        layer.set_geometry_strengths(ray_strength=-0.1)


def test_proposal_diagnostics_capture_attention_and_phase_geometry():
    torch.manual_seed(19)
    layer = proposal.ProposalFlagRoPEAttention()
    layer.eval()
    layer.diagnostic_enabled = True
    context = _context(
        torch.randn(1, 4, 9), inputs=_inputs(batch=1, cameras=2)
    )

    layer(query=torch.randn(1, 4, 256), decoder_context=context)

    diagnostics = layer.last_diagnostics
    assert diagnostics is not None
    probabilities = diagnostics["attention_probabilities"]
    torch.testing.assert_close(
        probabilities.sum(dim=-1), torch.ones_like(probabilities[..., 0])
    )
    assert diagnostics["attention_entropy"] > 0.0
    assert diagnostics["ray_assignment"] is None
    assert diagnostics["point_assignment"] is None


def test_proposal_geometry_assignment_shuffles_are_independent_and_restored():
    torch.manual_seed(20)
    layer = proposal.ProposalFlagRoPEAttention(point_strength=0.0)
    layer.eval()
    layer.diagnostic_enabled = True
    query = torch.randn(1, 4, 256)
    context = _context(
        torch.randn(1, 4, 9), inputs=_inputs(batch=1, cameras=2)
    )
    identity = layer(query=query, decoder_context=context)

    with proposal.temporary_proposal_geometry_assignments(
        layer, point_seed=11
    ):
        point_shuffled = layer(query=query, decoder_context=context)

    torch.testing.assert_close(point_shuffled, identity, atol=0.0, rtol=0.0)

    with proposal.temporary_proposal_geometry_assignments(layer, ray_seed=7):
        ray_shuffled = layer(query=query, decoder_context=context)
        ray_assignment = layer.last_diagnostics["ray_assignment"]
        point_assignment = layer.last_diagnostics["point_assignment"]
        assert ray_assignment is not None
        assert point_assignment is None
        assert not torch.equal(ray_assignment, torch.arange(4))

    assert not torch.equal(ray_shuffled, identity)

    assert layer.ray_assignment_seed is None
    assert layer.point_assignment_seed is None
    with pytest.raises(RuntimeError, match="stop"):
        with proposal.temporary_proposal_geometry_assignments(
            layer, point_seed=11
        ):
            assert layer.ray_assignment_seed is None
            assert layer.point_assignment_seed == 11
            raise RuntimeError("stop")
    assert layer.ray_assignment_seed is None
    assert layer.point_assignment_seed is None


def test_analytic_pose_cf_rejects_world_fixed_proposals():
    layer = proposal.ProposalFlagRoPEAttention(
        uncertainty_adapter={"type": "analytic_pose_cf"}
    )
    context = _context(
        torch.randn(1, 4, 9),
        inputs=_inputs(batch=1, cameras=2),
        decoder_layer_index=1,
        point_ownership="world_fixed",
    )

    with pytest.raises(ValueError, match="requires camera_attached"):
        layer(torch.randn(1, 4, 256), decoder_context=context)


def test_dn_queries_use_baseline_branch_and_receive_gradients():
    torch.manual_seed(8)
    flagged = proposal.ProposalFlagRoPEAttention()
    baseline = proposal.ProposalFlagRoPEAttention(enabled=False)
    baseline.load_state_dict(flagged.state_dict())
    query = torch.randn(1, 6, 256, requires_grad=True)
    pos = torch.randn_like(query)
    anchors = torch.randn(1, 6, 9)
    output = flagged(
        query=query,
        query_pos=pos,
        decoder_context=_context(
            anchors, inputs=_inputs(batch=1, cameras=2), num_free_queries=4
        ),
    )
    expected_dn = baseline(
        query=query,
        query_pos=pos,
        decoder_context=_context(anchors),
    )[:, 4:]
    torch.testing.assert_close(output[:, 4:], expected_dn)
    output.square().mean().backward()
    assert query.grad is not None and torch.isfinite(query.grad).all()


def test_camera_fusion_cpu_forward_and_masked_gradients():
    torch.manual_seed(12)
    summaries = torch.randn(2, 4, 3, 256, requires_grad=True)
    anchors = torch.randn(2, 4, 9)
    extrinsic = torch.eye(4).repeat(2, 3, 1, 1)
    extrinsic[:, :, 0, 3] = torch.tensor([0.0, 1.0, 2.0])
    camera_valid = torch.tensor(
        [[[True, False, True]] * 4, [[True, True, False]] * 4]
    )
    fusion = camera.CameraFlagRoPEFusion(gate_init=0.1)
    output = fusion(summaries, anchors, extrinsic, camera_valid)
    assert output.shape == summaries.shape
    assert torch.isfinite(output).all()
    output.square().mean().backward()
    assert summaries.grad is not None and torch.isfinite(summaries.grad).all()


def test_camera_fusion_fully_invalid_proposal_is_unchanged():
    torch.manual_seed(13)
    summaries = torch.randn(1, 2, 3, 32)
    anchors = torch.randn(1, 2, 9)
    extrinsic = torch.eye(4).repeat(1, 3, 1, 1)
    fusion = camera.CameraFlagRoPEFusion(
        embed_dims=32,
        num_heads=4,
        num_content_heads=2,
        num_ray_heads=1,
        num_point_heads=1,
        gate_init=0.5,
    )
    camera_valid = torch.tensor([[[False, False, False], [True, True, True]]])

    output = fusion(summaries, anchors, extrinsic, camera_valid)

    torch.testing.assert_close(output[:, 0], summaries[:, 0])
    assert torch.isfinite(output).all()


def test_camera_fusion_gate_activates_before_qkv_gradients():
    torch.manual_seed(7)
    fusion = camera.CameraFlagRoPEFusion(
        embed_dims=16,
        num_heads=4,
        num_content_heads=4,
        num_ray_heads=0,
        num_point_heads=0,
        gate_init=0.0,
    )
    summaries = torch.randn(1, 2, 3, 16)
    anchors = torch.randn(1, 2, 9)
    extrinsic = torch.eye(4).repeat(1, 3, 1, 1)

    output = fusion(summaries, anchors, extrinsic)
    assert torch.equal(output, summaries)
    output.square().sum().backward()
    assert fusion.gate.grad is not None
    assert fusion.gate.grad.abs() > 0
    assert fusion.qkv.weight.grad is not None
    assert torch.count_nonzero(fusion.qkv.weight.grad) == 0

    optimizer = torch.optim.SGD(fusion.parameters(), lr=0.1)
    optimizer.step()
    fusion.zero_grad(set_to_none=True)
    fusion(summaries, anchors, extrinsic).square().sum().backward()
    assert fusion.qkv.weight.grad is not None
    assert fusion.qkv.weight.grad.abs().sum() > 0


def test_camera_geometry_strength_zero_is_content_attention_and_restores():
    torch.manual_seed(23)
    ray = camera.CameraFlagRoPEFusion(
        embed_dims=16,
        num_heads=4,
        num_content_heads=2,
        num_ray_heads=2,
        num_point_heads=0,
        gate_init=0.5,
    )
    plain = camera.CameraFlagRoPEFusion(
        embed_dims=16,
        num_heads=4,
        num_content_heads=4,
        num_ray_heads=0,
        num_point_heads=0,
        gate_init=0.5,
    )
    plain.load_state_dict(ray.state_dict())
    summaries = torch.randn(1, 2, 3, 16)
    anchors = torch.randn(1, 2, 9)
    extrinsic = torch.eye(4).repeat(1, 3, 1, 1)
    with camera.temporary_camera_geometry_strength(ray, 0.0):
        torch.testing.assert_close(
            ray(summaries, anchors, extrinsic),
            plain(summaries, anchors, extrinsic),
        )
        assert ray.geometry_strength == 0.0
    assert ray.geometry_strength == 1.0
    assert "_geometry_strength" not in ray.state_dict()


def test_camera_fixed_zero_gate_keeps_structure_but_disables_update():
    fusion = camera.CameraFlagRoPEFusion(
        embed_dims=16,
        num_heads=4,
        num_content_heads=4,
        num_ray_heads=0,
        num_point_heads=0,
        gate_trainable=False,
    )
    summaries = torch.randn(1, 2, 3, 16)
    output = fusion(
        summaries,
        torch.randn(1, 2, 9),
        torch.eye(4).repeat(1, 3, 1, 1),
    )
    assert not fusion.gate.requires_grad
    assert torch.equal(output, summaries)
    with pytest.raises(ValueError, match="geometry_strength"):
        fusion.set_geometry_strength(1.1)


def test_camera_softmax_decomposition_is_exact_and_differentiable():
    torch.manual_seed(2)
    logits = torch.randn(2, 4, 3, 2, 5, 8, requires_grad=True)
    within, prior, recomposed = (
        decomposition.decompose_camera_attention_logits(logits)
    )
    expected = logits.flatten(2, 4).softmax(dim=2).reshape_as(logits)
    torch.testing.assert_close(recomposed, expected, rtol=1e-5, atol=1e-6)
    assert torch.allclose(within.sum(dim=(3, 4)), torch.ones_like(prior))
    assert torch.allclose(prior.sum(dim=2), torch.ones_like(prior.sum(dim=2)))
    recomposed.square().mean().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_camera_softmax_decomposition_handles_a_fully_masked_camera():
    logits = torch.randn(1, 2, 3, 2, 4, 2)
    logits[:, :, 1] = float("-inf")
    _, prior, recomposed = decomposition.decompose_camera_attention_logits(
        logits
    )
    expected = logits.flatten(2, 4).softmax(dim=2).reshape_as(logits)
    torch.testing.assert_close(recomposed, expected)
    assert torch.equal(prior[:, :, 1], torch.zeros_like(prior[:, :, 1]))


def test_zero_pose_noise_is_bit_identical_and_nonzero_noise_is_aligned():
    clean = np.eye(4, dtype=np.float32)[None].repeat(3, axis=0)
    clean[:, 0, 3] = np.arange(3)
    source = {"scan_id": "scan-a", "extrinsic": clean.copy()}
    result = pose_noise.InjectPoseNoise()(source)
    np.testing.assert_array_equal(result["extrinsic"], clean)
    np.testing.assert_array_equal(result["extrinsic_clean"], clean)
    assert np.all(result["pose_noise_sigma"] == 0)

    noisy = pose_noise.InjectPoseNoise(
        rotation_sigma_rad=0.1,
        translation_sigma_m=0.2,
        seed=9,
    )({"scan_id": "scan-a", "extrinsic": clean.copy()})
    assert not np.array_equal(noisy["extrinsic"], clean)
    np.testing.assert_array_equal(noisy["extrinsic_clean"], clean)
    np.testing.assert_allclose(
        noisy["extrinsic"] @ np.linalg.inv(noisy["extrinsic"]),
        np.eye(4)[None].repeat(3, axis=0),
        atol=1e-5,
    )


def test_rotation_only_pose_noise_preserves_camera_centers():
    camera_to_world = np.eye(4, dtype=np.float64)[None].repeat(3, axis=0)
    camera_to_world[:, :3, 3] = np.array(
        [[3.0, -2.0, 1.0], [-4.0, 5.0, 2.0], [1.5, 2.5, -3.0]]
    )
    clean = np.linalg.inv(camera_to_world).astype(np.float32)

    noisy = pose_noise.InjectPoseNoise(
        rotation_sigma_rad=0.1,
        translation_sigma_m=0.0,
        seed=11,
    )({"scan_id": "rotation-only", "extrinsic": clean.copy()})

    noisy_centers = np.linalg.inv(noisy["extrinsic"].astype(np.float64))[
        :, :3, 3
    ]
    np.testing.assert_allclose(
        noisy_centers, camera_to_world[:, :3, 3], rtol=0, atol=1e-6
    )


def test_metric_parts_are_prefixed_and_merged():
    merged = metric_utils.merge_part_metrics(
        [("overall", {"mAP": 0.2}), ("scannet", {"mAP": 0.3})]
    )
    assert merged == {"Overall/mAP": 0.2, "ScanNet/mAP": 0.3}


def test_smoke_config_selects_two_scene_annotations(monkeypatch):
    config_dir = ROOT / "projects" / "bip3d_grounding"
    monkeypatch.syspath_prepend(str(config_dir))
    smoke = _load(
        "projects/bip3d_grounding/config_bip3d_flagrope_det_smoke.py",
        "config_bip3d_flagrope_det_smoke_test",
    )
    assert smoke.config["train_ann_file"].endswith("train_smoke.pkl")
    assert smoke.config["val_ann_file"].endswith("val_smoke.pkl")
    assert smoke.config["num_workers"] == 0
