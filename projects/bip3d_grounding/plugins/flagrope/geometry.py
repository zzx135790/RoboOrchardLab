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

"""Query-frame geometry adapters for BIP3D FlagRoPE."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = [
    "QueryFrameFlagGeometry",
    "QueryFrameGeometryAdapter",
    "build_geometry_adapter",
]


@dataclass(frozen=True)
class QueryFrameFlagGeometry:
    """Geometry for every source token in every query-camera frame."""

    rays: Tensor  # [B, Q, N, 6]
    points: Tensor  # [B, Q, N, 3], normalized by scene_scale
    source_camera_ids: Tensor  # [N]
    source_local_points: Tensor  # [B, N, 3], unnormalized metres
    source_local_directions: Tensor  # [B, N, 3]
    relative_rotations: Tensor  # [B, Q, N, 3, 3], source -> query
    scene_scale: Tensor  # [B]


class QueryFrameGeometryAdapter(nn.Module):
    """Express camera-origin proposal geometry in each query camera frame."""

    def __init__(self, scene_scale: float = 10.0) -> None:
        super().__init__()
        if not scene_scale > 0:
            raise ValueError("scene_scale must be positive")
        self.scene_scale = float(scene_scale)

    def forward(
        self,
        points_world: Tensor,
        world_to_camera_mat: Tensor,
        source_camera_ids: Tensor,
    ) -> QueryFrameFlagGeometry:
        if points_world.ndim != 3 or points_world.shape[-1] != 3:
            raise ValueError("points_world must have shape [B,N,3]")
        if world_to_camera_mat.ndim != 4 or world_to_camera_mat.shape[-2:] != (
            4,
            4,
        ):
            raise ValueError("world_to_camera_mat must have shape [B,C,4,4]")
        if points_world.shape[0] != world_to_camera_mat.shape[0]:
            raise ValueError("points and cameras must share a batch dimension")
        if (
            source_camera_ids.ndim != 1
            or source_camera_ids.numel() != points_world.shape[1]
        ):
            raise ValueError("source_camera_ids must have shape [N]")

        batch_size, num_tokens = points_world.shape[:2]
        num_cameras = world_to_camera_mat.shape[1]
        source_camera_ids = source_camera_ids.to(
            device=points_world.device, dtype=torch.long
        )
        if source_camera_ids.numel() and (
            source_camera_ids.min() < 0
            or source_camera_ids.max() >= num_cameras
        ):
            raise ValueError("source camera index is outside the camera batch")

        input_dtype = points_world.dtype
        work_dtype = (
            torch.float64
            if input_dtype in (torch.float16, torch.bfloat16, torch.float32)
            else input_dtype
        )
        w2c = world_to_camera_mat.to(dtype=work_dtype)
        points = points_world.to(dtype=work_dtype)
        camera_to_world = torch.linalg.inv(w2c)

        source_c2w = camera_to_world[:, source_camera_ids]
        source_rotations = source_c2w[..., :3, :3]
        source_centres = source_c2w[..., :3, 3]
        source_local_points = torch.einsum(
            "bnji,bnj->bni",
            source_rotations,
            points - source_centres,
        )
        source_local_directions = F.normalize(
            source_local_points, dim=-1, eps=1e-8
        )

        query_rotations = w2c[..., :3, :3]
        relative_rotations = torch.einsum(
            "bqij,bnjk->bqnik", query_rotations, source_rotations
        )
        query_points = (
            torch.einsum("bqij,bnj->bqni", query_rotations, points)
            + w2c[:, :, None, :3, 3]
        )
        query_directions = torch.einsum(
            "bqnij,bnj->bqni",
            relative_rotations,
            source_local_directions,
        )
        query_directions = F.normalize(query_directions, dim=-1, eps=1e-8)

        scene_scale = points.new_full((batch_size,), self.scene_scale)
        normalized_points = query_points / scene_scale[:, None, None, None]
        moments = torch.linalg.cross(
            normalized_points, query_directions, dim=-1
        )
        rays = torch.cat((query_directions, moments), dim=-1)

        return QueryFrameFlagGeometry(
            rays=rays.to(input_dtype),
            points=normalized_points.to(input_dtype),
            source_camera_ids=source_camera_ids,
            source_local_points=source_local_points.to(input_dtype),
            source_local_directions=source_local_directions.to(input_dtype),
            relative_rotations=relative_rotations.to(input_dtype),
            scene_scale=scene_scale.to(input_dtype),
        )


def build_geometry_adapter(
    config: nn.Module | Mapping[str, Any] | None,
    *,
    default_scene_scale: float = 10.0,
) -> nn.Module:
    """Build a geometry adapter while allowing direct module injection."""

    if isinstance(config, nn.Module):
        return config
    values = {} if config is None else dict(config)
    adapter_type = values.pop("type", "query_frame")
    if adapter_type != "query_frame":
        raise ValueError(
            f"unknown FlagRoPE geometry adapter: {adapter_type!r}"
        )
    values.setdefault("scene_scale", default_scene_scale)
    return QueryFrameGeometryAdapter(**values)
