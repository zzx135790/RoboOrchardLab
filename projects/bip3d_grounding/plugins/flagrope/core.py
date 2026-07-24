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

"""Shared tensor operations for BIP3D FlagRoPE plugins."""

from __future__ import annotations
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = ["FlagRoPECore", "proposal_flag_geometry"]


def _frequency_axes(
    num_blocks: int,
    geometry_dims: int,
    min_wavelength: float,
    max_wavelength: float,
) -> Tensor:
    wavelengths = torch.exp(
        torch.linspace(
            math.log(min_wavelength),
            math.log(max_wavelength),
            num_blocks,
        )
    )
    axes = torch.zeros(num_blocks, geometry_dims)
    axes[
        torch.arange(num_blocks), torch.arange(num_blocks) % geometry_dims
    ] = 2 * math.pi / wavelengths
    return axes


def _rotate_pairs(value: Tensor, phase: Tensor) -> Tensor:
    if value.shape[-1] != phase.shape[-1] * 2:
        raise ValueError("one phase value is required for each channel pair")
    pairs = value.unflatten(-1, (-1, 2))
    real = pairs[..., 0] * phase.cos() - pairs[..., 1] * phase.sin()
    imag = pairs[..., 0] * phase.sin() + pairs[..., 1] * phase.cos()
    return torch.stack((real, imag), dim=-1).flatten(-2)


def proposal_flag_geometry(
    anchors: Tensor,
    world_to_camera_mat: Tensor,
    *,
    scene_scale: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return Plucker rays, points, and camera IDs for proposal anchors.

    ``InstanceBank.bbox_transform`` flattens ``[anchor, camera]`` with camera
    as the fast-moving dimension, so proposal ``i`` belongs to camera
    ``i % num_cameras``.

    Args:
        anchors: Proposal boxes with shape ``[B, N, D]`` and XYZ first.
        world_to_camera_mat: External BIP3D ``extrinsic`` matrices with shape
            ``[B, C, 4, 4]``.
        scene_scale: Metres used to normalize points and Plucker moments.

    Returns:
        Plucker rays, normalized points, and source camera indices.
    """

    if anchors.ndim != 3 or world_to_camera_mat.ndim != 4:
        raise ValueError(
            "anchors and world_to_camera_mat must be [B,N,*] and [B,C,4,4]"
        )
    batch_size, num_queries = anchors.shape[:2]
    num_cameras = world_to_camera_mat.shape[1]
    camera_ids = torch.arange(num_queries, device=anchors.device) % num_cameras
    camera_to_world_mat = torch.linalg.inv(
        world_to_camera_mat.to(dtype=torch.float64)
    ).to(dtype=anchors.dtype)
    camera_centers = camera_to_world_mat[:, :, :3, 3]
    selected_centers = camera_centers.gather(
        1, camera_ids.view(1, -1, 1).expand(batch_size, -1, 3)
    )
    points = anchors[..., :3]
    directions = F.normalize(points - selected_centers, dim=-1, eps=1e-8)
    moments = torch.linalg.cross(
        selected_centers / scene_scale, directions, dim=-1
    )
    return (
        torch.cat((directions, moments), dim=-1),
        points / scene_scale,
        camera_ids,
    )


class FlagRoPECore(nn.Module):
    """Head partition and rotary geometry shared by FlagRoPE plugins."""

    def __init__(
        self,
        *,
        embed_dims: int,
        num_heads: int,
        num_content_heads: int,
        num_ray_heads: int,
        num_point_heads: int,
        min_wavelength: float,
        max_wavelength: float,
    ) -> None:
        super().__init__()
        if embed_dims % num_heads:
            raise ValueError("embed_dims must be divisible by num_heads")
        if num_content_heads + num_ray_heads + num_point_heads != num_heads:
            raise ValueError("FlagRoPE head allocation must cover every head")
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.head_dim = embed_dims // num_heads
        if self.head_dim % 2:
            raise ValueError("FlagRoPE head_dim must be even")
        self.num_content_heads = num_content_heads
        self.num_ray_heads = num_ray_heads
        self.num_point_heads = num_point_heads

        blocks = self.head_dim // 2
        direction_blocks = blocks // 2
        moment_blocks = blocks - direction_blocks
        ray_axes = torch.cat(
            (
                F.pad(
                    _frequency_axes(
                        direction_blocks,
                        3,
                        min_wavelength,
                        max_wavelength,
                    ),
                    (0, 3),
                ),
                F.pad(
                    _frequency_axes(
                        moment_blocks,
                        3,
                        min_wavelength,
                        max_wavelength,
                    ),
                    (3, 0),
                ),
            ),
            dim=0,
        )
        point_axes = _frequency_axes(blocks, 3, min_wavelength, max_wavelength)
        # These tensors are deterministic functions of config and should not
        # introduce missing keys when loading an upstream BIP3D checkpoint.
        self.register_buffer("ray_axes", ray_axes, persistent=False)
        self.register_buffer("point_axes", point_axes, persistent=False)

    def _split_heads(self, value: Tensor) -> Tensor:
        return value.unflatten(-1, (self.num_heads, self.head_dim)).transpose(
            1, 2
        )

    def _apply_geometry(
        self,
        value: Tensor,
        rays: Tensor,
        points: Tensor,
        *,
        pose_sigma: Tensor | None = None,
    ) -> Tensor:
        output = value.clone()
        ray_start = self.num_content_heads
        point_start = ray_start + self.num_ray_heads
        if self.num_ray_heads:
            phase = torch.einsum(
                "bnd,kd->bnk", rays, self.ray_axes.to(rays)
            ).unsqueeze(1)
            output[:, ray_start:point_start] = _rotate_pairs(
                output[:, ray_start:point_start], phase
            )
        if self.num_point_heads:
            phase = torch.einsum(
                "bnd,kd->bnk", points, self.point_axes.to(points)
            ).unsqueeze(1)
            output[:, point_start:] = _rotate_pairs(
                output[:, point_start:], phase
            )
        if pose_sigma is not None:
            output = self._apply_pose_cf(output, pose_sigma)
        return output

    def _apply_pose_cf(self, value: Tensor, pose_sigma: Tensor) -> Tensor:
        output = value.clone()
        ray_start = self.num_content_heads
        point_start = ray_start + self.num_ray_heads
        rotation_sigma = pose_sigma[..., :3].square().sum(-1).sqrt()
        translation_sigma = pose_sigma[..., 3:6].square().sum(-1).sqrt()
        if self.num_ray_heads:
            axis_norm = self.ray_axes.norm(dim=-1).to(value)
            split = self.ray_axes.shape[0] // 2
            sigma = torch.cat(
                (
                    rotation_sigma[..., None].expand(-1, -1, split),
                    translation_sigma[..., None].expand(
                        -1, -1, self.ray_axes.shape[0] - split
                    ),
                ),
                dim=-1,
            )
            decay = torch.exp(-0.5 * (sigma * axis_norm).square())
            output[:, ray_start:point_start] *= decay.repeat_interleave(
                2, dim=-1
            ).unsqueeze(1)
        if self.num_point_heads:
            axis_norm = self.point_axes.norm(dim=-1).to(value)
            decay = torch.exp(
                -0.5 * (translation_sigma[..., None] * axis_norm).square()
            )
            output[:, point_start:] *= decay.repeat_interleave(
                2, dim=-1
            ).unsqueeze(1)
        return output

    @staticmethod
    def _attention_mask(
        attn_mask: Tensor | None,
        key_padding_mask: Tensor | None,
        *,
        batch_size: int,
        num_heads: int,
        num_queries: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tensor | None:
        mask = None
        if attn_mask is not None:
            attn_mask = attn_mask[..., :num_queries, :num_queries]
            if attn_mask.dtype == torch.bool:
                mask = torch.zeros_like(attn_mask, dtype=dtype).masked_fill(
                    attn_mask, float("-inf")
                )
            else:
                mask = attn_mask.to(device=device, dtype=dtype)
            if mask.ndim == 2:
                mask = mask.view(1, 1, num_queries, num_queries)
        if key_padding_mask is not None:
            padding = key_padding_mask[:, :num_queries]
            padding = torch.zeros_like(padding, dtype=dtype).masked_fill(
                padding, float("-inf")
            )
            padding = padding.view(batch_size, 1, 1, num_queries)
            mask = padding if mask is None else mask + padding
        if mask is not None:
            mask = mask.expand(batch_size, num_heads, num_queries, num_queries)
        return mask
