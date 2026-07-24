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

"""Mathematical regression tests for BIP3D query-frame FlagRoPE."""

from __future__ import annotations

import torch

from projects.bip3d_grounding.plugins.flagrope.geometry import (
    QueryFrameGeometryAdapter,
)
from projects.bip3d_grounding.plugins.flagrope.proposal import (
    ProposalFlagRoPEAttention,
)
from projects.bip3d_grounding.plugins.flagrope.uncertainty import (
    AnalyticPoseCharacteristicFunction,
)
from robo_orchard_lab.models.bip3d.grounding_decoder.context import (
    BBox3DAttentionContext,
)


def _camera_to_world() -> torch.Tensor:
    angle = torch.tensor(0.35, dtype=torch.float64)
    rotation = torch.tensor(
        [
            [torch.cos(angle), -torch.sin(angle), 0.0],
            [torch.sin(angle), torch.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
    )
    cameras = torch.eye(4, dtype=torch.float64).repeat(1, 2, 1, 1)
    cameras[0, 0, :3, 3] = torch.tensor([0.2, -0.3, 0.1])
    cameras[0, 1, :3, :3] = rotation
    cameras[0, 1, :3, 3] = torch.tensor([1.1, 0.4, -0.2])
    return cameras


def _world_transform() -> torch.Tensor:
    angle = torch.tensor(-0.51, dtype=torch.float64)
    transform = torch.eye(4, dtype=torch.float64)
    transform[:3, :3] = torch.tensor(
        [
            [torch.cos(angle), 0.0, torch.sin(angle)],
            [0.0, 1.0, 0.0],
            [-torch.sin(angle), 0.0, torch.cos(angle)],
        ],
        dtype=torch.float64,
    )
    transform[:3, 3] = torch.tensor([7.0, -3.0, 2.5])
    return transform


def _transform_points(
    transform: torch.Tensor, points: torch.Tensor
) -> torch.Tensor:
    homogeneous = torch.cat((points, torch.ones_like(points[..., :1])), dim=-1)
    return torch.einsum("ij,bnj->bni", transform, homogeneous)[..., :3]


def _right_pose_delta(
    *,
    axis: int | None = None,
    translation_axis: int | None = None,
    value: float,
) -> torch.Tensor:
    delta = torch.eye(4, dtype=torch.float64)
    if axis is not None:
        skew = torch.zeros(3, 3, dtype=torch.float64)
        i, j = (axis + 1) % 3, (axis + 2) % 3
        skew[i, j] = -1.0
        skew[j, i] = 1.0
        delta[:3, :3] = torch.matrix_exp(value * skew)
    if translation_axis is not None:
        delta[translation_axis, 3] = value
    return delta


def test_query_frame_geometry_is_global_se3_gauge_invariant():
    adapter = QueryFrameGeometryAdapter(scene_scale=10.0)
    camera_to_world = _camera_to_world()
    world_to_camera = torch.linalg.inv(camera_to_world)
    points = torch.tensor(
        [
            [
                [0.5, 0.1, 2.0],
                [1.4, -0.2, 1.6],
                [0.1, 0.7, 2.4],
                [1.8, 0.6, 1.2],
            ]
        ],
        dtype=torch.float64,
    )
    source_ids = torch.tensor([0, 1, 0, 1])

    geometry = adapter(points, world_to_camera, source_ids)
    gauge = _world_transform()
    transformed = adapter(
        _transform_points(gauge, points),
        torch.linalg.inv(gauge[None, None] @ camera_to_world),
        source_ids,
    )

    torch.testing.assert_close(
        transformed.rays, geometry.rays, atol=1e-10, rtol=1e-10
    )
    torch.testing.assert_close(
        transformed.points, geometry.points, atol=1e-10, rtol=1e-10
    )


def test_same_camera_geometry_is_expressed_in_source_camera_frame():
    adapter = QueryFrameGeometryAdapter(scene_scale=4.0)
    camera_to_world = _camera_to_world()
    points = torch.tensor(
        [[[0.5, 0.1, 2.0], [1.4, -0.2, 1.6]]], dtype=torch.float64
    )
    source_ids = torch.tensor([0, 1])
    geometry = adapter(points, torch.linalg.inv(camera_to_world), source_ids)

    for token, camera in enumerate(source_ids.tolist()):
        local_point = geometry.source_local_points[0, token]
        local_direction = torch.nn.functional.normalize(local_point, dim=-1)
        expected_point = local_point / 4.0
        expected_moment = torch.linalg.cross(expected_point, local_direction)
        torch.testing.assert_close(
            geometry.points[0, camera, token], expected_point
        )
        torch.testing.assert_close(
            geometry.rays[0, camera, token],
            torch.cat((local_direction, expected_moment)),
        )


def test_analytic_pose_jacobians_match_right_perturbation_finite_difference():
    adapter = QueryFrameGeometryAdapter(scene_scale=3.0)
    cf = AnalyticPoseCharacteristicFunction()
    camera_to_world = _camera_to_world()
    world_to_camera = torch.linalg.inv(camera_to_world)
    point = torch.tensor([[[1.4, -0.2, 1.6]]], dtype=torch.float64)
    source_ids = torch.tensor([1])
    geometry = adapter(point, world_to_camera, source_ids)
    source_ray_j, source_point_j, query_ray_j, query_point_j = (
        cf.pose_jacobians(geometry)
    )
    eps = 1e-6
    source_local = geometry.source_local_points[0, 0]

    def evaluate(source_delta: torch.Tensor, query_delta: torch.Tensor):
        perturbed_c2w = camera_to_world.clone()
        perturbed_c2w[0, 1] = camera_to_world[0, 1] @ source_delta
        perturbed_c2w[0, 0] = camera_to_world[0, 0] @ query_delta
        homogeneous = torch.cat((source_local, source_local.new_ones(1)))
        perturbed_point = (perturbed_c2w[0, 1] @ homogeneous)[:3].reshape(
            1, 1, 3
        )
        return adapter(
            perturbed_point, torch.linalg.inv(perturbed_c2w), source_ids
        )

    identity = torch.eye(4, dtype=torch.float64)
    for parameter in range(6):
        kwargs = (
            {"axis": parameter, "value": eps}
            if parameter < 3
            else {"translation_axis": parameter - 3, "value": eps}
        )
        kwargs_minus = dict(kwargs, value=-eps)
        source_plus = evaluate(_right_pose_delta(**kwargs), identity)
        source_minus = evaluate(_right_pose_delta(**kwargs_minus), identity)
        numeric_ray = (
            source_plus.rays[0, 0, 0] - source_minus.rays[0, 0, 0]
        ) / (2 * eps)
        numeric_point = (
            source_plus.points[0, 0, 0] - source_minus.points[0, 0, 0]
        ) / (2 * eps)
        torch.testing.assert_close(
            numeric_ray,
            source_ray_j[0, 0, 0, :, parameter],
            atol=2e-6,
            rtol=2e-5,
        )
        torch.testing.assert_close(
            numeric_point,
            source_point_j[0, 0, 0, :, parameter],
            atol=2e-6,
            rtol=2e-5,
        )

        query_plus = evaluate(identity, _right_pose_delta(**kwargs))
        query_minus = evaluate(identity, _right_pose_delta(**kwargs_minus))
        numeric_ray = (
            query_plus.rays[0, 0, 0] - query_minus.rays[0, 0, 0]
        ) / (2 * eps)
        numeric_point = (
            query_plus.points[0, 0, 0] - query_minus.points[0, 0, 0]
        ) / (2 * eps)
        torch.testing.assert_close(
            numeric_ray,
            query_ray_j[0, 0, 0, :, parameter],
            atol=2e-6,
            rtol=2e-5,
        )
        torch.testing.assert_close(
            numeric_point,
            query_point_j[0, 0, 0, :, parameter],
            atol=2e-6,
            rtol=2e-5,
        )


def test_pose_cf_cancels_same_camera_and_decays_cross_camera():
    adapter = QueryFrameGeometryAdapter(scene_scale=10.0)
    cf = AnalyticPoseCharacteristicFunction()
    geometry = adapter(
        torch.tensor(
            [[[0.5, 0.1, 2.0], [1.4, -0.2, 1.6]]], dtype=torch.float64
        ),
        torch.linalg.inv(_camera_to_world()),
        torch.tensor([0, 1]),
    )
    ray_axes = torch.eye(6, dtype=torch.float64)
    point_axes = torch.eye(3, dtype=torch.float64)
    sigma = torch.full((1, 2, 6), 0.05, dtype=torch.float64)
    ray_scale, point_scale = cf.key_scales(
        geometry, sigma, ray_axes, point_axes
    )

    assert torch.equal(ray_scale[0, 0, 0], torch.ones(6, dtype=torch.float64))
    assert torch.equal(
        point_scale[0, 1, 1], torch.ones(3, dtype=torch.float64)
    )
    assert torch.all(ray_scale[0, 0, 1] < 1.0)
    assert torch.all(point_scale[0, 0, 1] < 1.0)

    zero_ray, zero_point = cf.key_scales(
        geometry, torch.zeros_like(sigma), ray_axes, point_axes
    )
    torch.testing.assert_close(zero_ray, torch.ones_like(zero_ray))
    torch.testing.assert_close(zero_point, torch.ones_like(zero_point))
    larger_ray, larger_point = cf.key_scales(
        geometry, sigma * 2.0, ray_axes, point_axes
    )
    assert torch.all(larger_ray <= ray_scale)
    assert torch.all(larger_point <= point_scale)


def test_stage2_geometry_uses_proposal_points_not_camera_centres():
    adapter = QueryFrameGeometryAdapter(scene_scale=5.0)
    camera_to_world = _camera_to_world()
    proposals = torch.tensor(
        [[[0.5, 0.1, 2.0], [1.5, 0.6, 2.4]]], dtype=torch.float64
    )
    expanded = proposals[:, :, None].expand(-1, -1, 2, -1).flatten(0, 1)
    cameras = (
        torch.linalg.inv(camera_to_world)[:, None]
        .expand(-1, 2, -1, -1, -1)
        .flatten(0, 1)
    )
    geometry = adapter(expanded, cameras, torch.arange(2))

    assert not torch.allclose(geometry.points[0], geometry.points[1])
    camera_centres = camera_to_world[:, :, :3, 3] / 5.0
    assert not torch.allclose(geometry.points[0, 0], camera_centres[0])


def test_proposal_attention_is_global_se3_gauge_invariant():
    torch.manual_seed(4)
    layer = (
        ProposalFlagRoPEAttention(
            embed_dims=32,
            num_heads=4,
            num_content_heads=2,
            num_ray_heads=1,
            num_point_heads=1,
        )
        .double()
        .eval()
    )
    query = torch.randn(1, 4, 32, dtype=torch.float64)
    points = torch.tensor(
        [
            [
                [0.5, 0.1, 2.0],
                [1.4, -0.2, 1.6],
                [0.1, 0.7, 2.4],
                [1.8, 0.6, 1.2],
            ]
        ],
        dtype=torch.float64,
    )
    anchors = torch.cat(
        (points, torch.zeros(1, 4, 6, dtype=torch.float64)), dim=-1
    )
    camera_to_world = _camera_to_world()
    context = BBox3DAttentionContext(
        anchors=anchors,
        inputs={"extrinsic": torch.linalg.inv(camera_to_world)},
        num_free_queries=None,
        initial_camera_ids=torch.tensor([0, 1, 0, 1]),
    )
    expected = layer(query, decoder_context=context)

    gauge = _world_transform()
    transformed_points = _transform_points(gauge, points)
    transformed_context = BBox3DAttentionContext(
        anchors=torch.cat(
            (transformed_points, torch.zeros(1, 4, 6, dtype=torch.float64)),
            dim=-1,
        ),
        inputs={
            "extrinsic": torch.linalg.inv(gauge[None, None] @ camera_to_world)
        },
        num_free_queries=None,
        initial_camera_ids=torch.tensor([0, 1, 0, 1]),
    )
    actual = layer(query, decoder_context=transformed_context)
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)


def test_zero_sigma_cf_matches_deterministic_attention():
    torch.manual_seed(7)
    common = dict(
        embed_dims=32,
        num_heads=4,
        num_content_heads=2,
        num_ray_heads=1,
        num_point_heads=1,
    )
    deterministic = ProposalFlagRoPEAttention(**common).double().eval()
    probabilistic = (
        ProposalFlagRoPEAttention(
            **common,
            uncertainty_adapter={"type": "analytic_pose_cf"},
        )
        .double()
        .eval()
    )
    probabilistic.load_state_dict(deterministic.state_dict(), strict=True)
    query = torch.randn(1, 4, 32, dtype=torch.float64)
    points = torch.tensor(
        [
            [
                [0.5, 0.1, 2.0],
                [1.4, -0.2, 1.6],
                [0.1, 0.7, 2.4],
                [1.8, 0.6, 1.2],
            ]
        ],
        dtype=torch.float64,
    )
    anchors = torch.cat(
        (points, torch.zeros(1, 4, 6, dtype=torch.float64)), dim=-1
    )
    inputs = {
        "extrinsic": torch.linalg.inv(_camera_to_world()),
        "pose_noise_sigma": torch.zeros(1, 2, 6, dtype=torch.float64),
    }
    context = BBox3DAttentionContext(
        anchors,
        inputs,
        None,
        initial_camera_ids=torch.tensor([0, 1, 0, 1]),
    )

    torch.testing.assert_close(
        probabilistic(query, decoder_context=context),
        deterministic(query, decoder_context=context),
        atol=1e-10,
        rtol=1e-10,
    )
