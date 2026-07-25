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

__all__ = ["FlagRoPECore", "build_flagrope_axes"]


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


def build_flagrope_axes(
    head_dim: int,
    min_wavelength: float,
    max_wavelength: float,
) -> tuple[Tensor, Tensor]:
    """Build the ray and point frequency axes for one attention head."""

    if head_dim <= 0 or head_dim % 2:
        raise ValueError("FlagRoPE head_dim must be a positive even integer")
    if min_wavelength <= 0 or max_wavelength < min_wavelength:
        raise ValueError("wavelengths must satisfy 0 < min <= max")
    blocks = head_dim // 2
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
    return ray_axes, point_axes


def _rotate_pairs(value: Tensor, phase: Tensor) -> Tensor:
    if value.shape[-1] != phase.shape[-1] * 2:
        raise ValueError("one phase value is required for each channel pair")
    pairs = value.unflatten(-1, (-1, 2))
    real = pairs[..., 0] * phase.cos() - pairs[..., 1] * phase.sin()
    imag = pairs[..., 0] * phase.sin() + pairs[..., 1] * phase.cos()
    return torch.stack((real, imag), dim=-1).flatten(-2)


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

        ray_axes, point_axes = build_flagrope_axes(
            self.head_dim, min_wavelength, max_wavelength
        )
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
        ray_scale: Tensor | None = None,
        point_scale: Tensor | None = None,
        ray_phase_scale: float | Tensor = 1.0,
        point_phase_scale: float | Tensor = 1.0,
    ) -> Tensor:
        """Rotate ``[..., H, N, D]`` heads with ``[..., N, G]`` geometry."""

        if (
            value.ndim < 4
            or rays.shape[:-1] != value.shape[:-3] + value.shape[-2:-1]
        ):
            raise ValueError("geometry prefixes must match [...,H,N,D] heads")
        output = value.clone()
        ray_start = self.num_content_heads
        point_start = ray_start + self.num_ray_heads
        if self.num_ray_heads:
            phase = (
                torch.einsum("...nd,kd->...nk", rays, self.ray_axes.to(rays))
                .mul(ray_phase_scale)
                .unsqueeze(-3)
            )
            rotated = _rotate_pairs(
                output[..., ray_start:point_start, :, :], phase
            )
            if ray_scale is not None:
                rotated = rotated * ray_scale.unsqueeze(-3).repeat_interleave(
                    2, dim=-1
                )
            output[..., ray_start:point_start, :, :] = rotated
        if self.num_point_heads:
            phase = (
                torch.einsum(
                    "...nd,kd->...nk", points, self.point_axes.to(points)
                )
                .mul(point_phase_scale)
                .unsqueeze(-3)
            )
            rotated = _rotate_pairs(output[..., point_start:, :, :], phase)
            if point_scale is not None:
                rotated = rotated * point_scale.unsqueeze(
                    -3
                ).repeat_interleave(2, dim=-1)
            output[..., point_start:, :, :] = rotated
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
