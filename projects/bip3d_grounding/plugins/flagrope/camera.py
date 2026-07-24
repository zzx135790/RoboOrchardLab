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
import torch.nn.functional as F
from torch import Tensor, nn

from projects.bip3d_grounding.plugins.flagrope.core import FlagRoPECore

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
        self.scene_scale = scene_scale

    def forward(
        self,
        summaries: Tensor,
        anchors: Tensor,
        world_to_camera_mat: Tensor,
        camera_valid: Tensor | None = None,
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

        camera_to_world_mat = torch.linalg.inv(
            world_to_camera_mat.to(torch.float64)
        )
        camera_centers = camera_to_world_mat[:, :, :3, 3].to(summaries)
        directions = F.normalize(
            anchors[:, :, None, :3] - camera_centers[:, None],
            dim=-1,
            eps=1e-8,
        )
        moments = torch.linalg.cross(
            camera_centers[:, None] / self.scene_scale,
            directions,
            dim=-1,
        )
        rays = torch.cat((directions, moments), dim=-1).flatten(0, 1)
        points = (
            camera_centers[:, None]
            .expand(-1, num_queries, -1, -1)
            .flatten(0, 1)
            / self.scene_scale
        )
        query = self._apply_geometry(query, rays, points)
        key = self._apply_geometry(key, rays, points)
        mask = None
        if camera_valid is not None:
            invalid = ~camera_valid.flatten(0, 1)
            mask = torch.zeros_like(invalid, dtype=query.dtype).masked_fill(
                invalid, float("-inf")
            )[:, None, None, :]
        update = F.scaled_dot_product_attention(
            query, key, value, attn_mask=mask
        )
        update = update.transpose(1, 2).flatten(-2)
        update = self.output_proj(update).unflatten(
            0, (batch_size, num_queries)
        )
        return summaries + self.gate.tanh() * update
