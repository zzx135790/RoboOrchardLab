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

"""Pluggable pose-uncertainty adapters for BIP3D FlagRoPE."""

from __future__ import annotations
from typing import Any, Mapping

import torch
from torch import Tensor, nn

from projects.bip3d_grounding.plugins.flagrope.geometry import (
    QueryFrameFlagGeometry,
)

__all__ = [
    "AnalyticPoseCharacteristicFunction",
    "NoPoseUncertainty",
    "build_uncertainty_adapter",
]


def _skew(value: Tensor) -> Tensor:
    zeros = torch.zeros_like(value[..., 0])
    x, y, z = value.unbind(-1)
    return torch.stack(
        (zeros, -z, y, z, zeros, -x, -y, x, zeros), dim=-1
    ).unflatten(-1, (3, 3))


class NoPoseUncertainty(nn.Module):
    """Deterministic adapter that leaves rotary coefficients unchanged."""

    def key_scales(self, *args, **kwargs) -> tuple[None, None]:
        return None, None


class AnalyticPoseCharacteristicFunction(nn.Module):
    """Bilateral Gaussian CF for camera-local right pose perturbations."""

    def pose_jacobians(
        self, geometry: QueryFrameFlagGeometry
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        points = geometry.points
        directions = geometry.rays[..., :3]
        source_points = geometry.source_local_points[:, None]
        source_directions = geometry.source_local_directions[:, None]
        rotations = geometry.relative_rotations
        scale = geometry.scene_scale[:, None, None, None, None]

        source_point_rotation = (
            -torch.matmul(rotations, _skew(source_points)) / scale
        )
        source_point_translation = rotations / scale
        source_direction_rotation = -torch.matmul(
            rotations, _skew(source_directions)
        )
        source_direction_translation = torch.zeros_like(
            source_direction_rotation
        )

        query_points_metres = (
            points * geometry.scene_scale[:, None, None, None]
        )
        query_point_rotation = _skew(query_points_metres) / scale
        identity = torch.eye(3, device=points.device, dtype=points.dtype).view(
            1, 1, 1, 3, 3
        )
        query_point_translation = (
            -identity.expand_as(query_point_rotation) / scale
        )
        query_direction_rotation = _skew(directions)
        query_direction_translation = torch.zeros_like(
            query_direction_rotation
        )

        source_point_j = torch.cat(
            (source_point_rotation, source_point_translation), dim=-1
        )
        query_point_j = torch.cat(
            (query_point_rotation, query_point_translation), dim=-1
        )
        source_direction_j = torch.cat(
            (source_direction_rotation, source_direction_translation), dim=-1
        )
        query_direction_j = torch.cat(
            (query_direction_rotation, query_direction_translation), dim=-1
        )

        def ray_jacobian(point_j: Tensor, direction_j: Tensor) -> Tensor:
            moment_j = -torch.matmul(
                _skew(directions), point_j
            ) + torch.matmul(_skew(points), direction_j)
            return torch.cat((direction_j, moment_j), dim=-2)

        return (
            ray_jacobian(source_point_j, source_direction_j),
            source_point_j,
            ray_jacobian(query_point_j, query_direction_j),
            query_point_j,
        )

    def key_scales(
        self,
        geometry: QueryFrameFlagGeometry,
        pose_sigma: Tensor | None,
        ray_axes: Tensor,
        point_axes: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if pose_sigma is None:
            raise ValueError("analytic pose CF requires pose_sigma")
        if pose_sigma.ndim != 3 or pose_sigma.shape[-1] != 6:
            raise ValueError("pose_sigma must have shape [B,C,6]")
        batch_size, num_queries, num_tokens = geometry.rays.shape[:3]
        if pose_sigma.shape[:2] != (batch_size, num_queries):
            raise ValueError(
                "pose_sigma camera dimensions do not match geometry"
            )

        source_ray_j, source_point_j, query_ray_j, query_point_j = (
            self.pose_jacobians(geometry)
        )
        work_dtype = (
            torch.float64
            if geometry.rays.dtype == torch.float64
            else torch.float32
        )
        ray_axes = ray_axes.to(device=geometry.rays.device, dtype=work_dtype)
        point_axes = point_axes.to(
            device=geometry.rays.device, dtype=work_dtype
        )

        def phase_sensitivity(jacobian: Tensor, axes: Tensor) -> Tensor:
            return torch.einsum(
                "bqnig,ki->bqnkg", jacobian.to(work_dtype), axes
            )

        source_ray_v = phase_sensitivity(source_ray_j, ray_axes)
        query_ray_v = phase_sensitivity(query_ray_j, ray_axes)
        source_point_v = phase_sensitivity(source_point_j, point_axes)
        query_point_v = phase_sensitivity(query_point_j, point_axes)

        source_sigma = pose_sigma[:, geometry.source_camera_ids].to(work_dtype)
        source_sigma = source_sigma[:, None].expand(-1, num_queries, -1, -1)
        query_sigma = pose_sigma.to(work_dtype)[:, :, None].expand(
            -1, -1, num_tokens, -1
        )
        query_ids = torch.arange(num_queries, device=geometry.rays.device)
        same_camera = (
            query_ids[:, None] == geometry.source_camera_ids[None, :]
        )[None, :, :, None, None]

        def decay(source_v: Tensor, query_v: Tensor) -> Tensor:
            source_term = source_v * source_sigma.unsqueeze(-2)
            query_term = query_v * query_sigma.unsqueeze(-2)
            variance = (
                source_term.square()
                + query_term.square()
                + 2.0 * same_camera * source_term * query_term
            ).sum(-1)
            result = torch.exp(-0.5 * variance.clamp_min(0.0)).to(
                geometry.rays.dtype
            )
            return result.masked_fill(same_camera[..., 0], 1.0)

        return (
            decay(source_ray_v, query_ray_v),
            decay(source_point_v, query_point_v),
        )


def build_uncertainty_adapter(
    config: nn.Module | Mapping[str, Any] | None,
) -> nn.Module:
    """Build an uncertainty adapter while allowing direct module injection."""

    if isinstance(config, nn.Module):
        return config
    values = {} if config is None else dict(config)
    adapter_type = values.pop("type", "none")
    adapters = {
        "none": NoPoseUncertainty,
        "analytic_pose_cf": AnalyticPoseCharacteristicFunction,
    }
    if adapter_type not in adapters:
        raise ValueError(
            f"unknown FlagRoPE uncertainty adapter: {adapter_type!r}"
        )
    return adapters[adapter_type](**values)
