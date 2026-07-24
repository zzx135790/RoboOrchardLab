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

"""Camera-level FlagRoPE fusion reserved for the Stage 2 experiment."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from projects.bip3d_grounding.plugins.flagrope.core import FlagRoPECore
from projects.bip3d_grounding.plugins.flagrope.geometry import (
    build_geometry_adapter,
)
from projects.bip3d_grounding.plugins.flagrope.uncertainty import (
    build_uncertainty_adapter,
)

__all__ = ["CameraFlagRoPEFusion"]


class CameraFlagRoPEFusion(FlagRoPECore):
    """Apply gated FlagRoPE attention over per-camera query summaries."""

    def __init__(
        self,
        embed_dims: int = 256,
        num_heads: int = 8,
        num_content_heads: int = 4,
        num_ray_heads: int = 2,
        num_point_heads: int = 2,
        scene_scale: float = 10.0,
        min_wavelength: float = 0.1,
        max_wavelength: float = 20.0,
        gate_init: float = 0.0,
        geometry_adapter: dict | nn.Module | None = None,
        uncertainty_adapter: dict | nn.Module | None = None,
    ) -> None:
        super().__init__(
            embed_dims=embed_dims,
            num_heads=num_heads,
            num_content_heads=num_content_heads,
            num_ray_heads=num_ray_heads,
            num_point_heads=num_point_heads,
            min_wavelength=min_wavelength,
            max_wavelength=max_wavelength,
        )
        self.qkv = nn.Linear(embed_dims, embed_dims * 3)
        self.output_proj = nn.Linear(embed_dims, embed_dims)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        self.diagnostic_enabled = False
        self.last_diagnostics = None
        self.geometry_adapter = build_geometry_adapter(
            geometry_adapter, default_scene_scale=scene_scale
        )
        self.uncertainty_adapter = build_uncertainty_adapter(
            uncertainty_adapter
        )

    def forward(
        self,
        summaries: Tensor,
        anchors: Tensor,
        world_to_camera_mat: Tensor,
        camera_valid: Tensor | None = None,
        pose_sigma: Tensor | None = None,
    ) -> Tensor:
        """Fuse ``[B, N, C, D]`` summaries using camera/anchor geometry."""

        batch_size, num_queries, num_cameras, _ = summaries.shape
        qkv = self.qkv(summaries).unflatten(-1, (3, self.embed_dims))
        query, key, value = qkv.unbind(-2)
        query = self._split_heads(
            query.reshape(batch_size * num_queries, num_cameras, -1)
        )
        key = self._split_heads(
            key.reshape(batch_size * num_queries, num_cameras, -1)
        )
        value = self._split_heads(
            value.reshape(batch_size * num_queries, num_cameras, -1)
        )

        flat_batch = batch_size * num_queries
        expanded_points = (
            anchors[:, :, None, :3]
            .expand(-1, -1, num_cameras, -1)
            .flatten(0, 1)
        )
        expanded_cameras = (
            world_to_camera_mat[:, None]
            .expand(-1, num_queries, -1, -1, -1)
            .flatten(0, 1)
        )
        source_ids = torch.arange(num_cameras, device=summaries.device)
        geometry = self.geometry_adapter(
            expanded_points, expanded_cameras, source_ids
        )
        if self.diagnostic_enabled:
            self.last_diagnostics = {
                "rays": geometry.rays.detach(),
                "points": geometry.points.detach(),
                "scene_scale": geometry.scene_scale.detach(),
            }
        diagonal = torch.arange(num_cameras, device=summaries.device)
        query_rays = geometry.rays[:, diagonal, diagonal].unsqueeze(2)
        query_points = geometry.points[:, diagonal, diagonal].unsqueeze(2)
        query = query.permute(0, 2, 1, 3).unsqueeze(3)
        query = self._apply_geometry(query, query_rays, query_points)

        expanded_sigma = None
        if pose_sigma is not None:
            expanded_sigma = (
                pose_sigma[:, None]
                .expand(-1, num_queries, -1, -1)
                .flatten(0, 1)
            )
        ray_scale, point_scale = self.uncertainty_adapter.key_scales(
            geometry,
            expanded_sigma,
            self.ray_axes,
            self.point_axes,
        )
        key = key[:, None].expand(-1, num_cameras, -1, -1, -1)
        value = value[:, None].expand_as(key)
        key = self._apply_geometry(
            key,
            geometry.rays,
            geometry.points,
            ray_scale=ray_scale,
            point_scale=point_scale,
        )
        mask = None
        fully_invalid = None
        if camera_valid is not None:
            invalid = ~camera_valid.flatten(0, 1)
            fully_invalid = invalid.all(-1)
            safe_invalid = invalid.clone()
            safe_invalid[fully_invalid, 0] = False
            mask = torch.zeros_like(
                safe_invalid, dtype=query.dtype
            ).masked_fill(safe_invalid, float("-inf"))
            mask = (
                mask[:, None, None, None, :]
                .expand(flat_batch, num_cameras, 1, 1, num_cameras)
                .flatten(0, 1)
            )
        update = torch.nn.functional.scaled_dot_product_attention(
            query.flatten(0, 1),
            key.flatten(0, 1),
            value.flatten(0, 1),
            attn_mask=mask,
        )
        update = update.unflatten(0, (flat_batch, num_cameras)).squeeze(3)
        update = update.flatten(-2)
        update = self.output_proj(update)
        if fully_invalid is not None:
            update[fully_invalid] = 0
        update = update.unflatten(0, (batch_size, num_queries))
        return summaries + self.gate.tanh() * update
