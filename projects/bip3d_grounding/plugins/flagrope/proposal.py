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

"""Proposal self-attention plugin for the BIP3D FlagRoPE pilot."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from projects.bip3d_grounding.plugins.flagrope.core import FlagRoPECore
from projects.bip3d_grounding.plugins.flagrope.geometry import (
    build_geometry_adapter,
)
from projects.bip3d_grounding.plugins.flagrope.uncertainty import (
    AnalyticPoseCharacteristicFunction,
    build_uncertainty_adapter,
)
from robo_orchard_lab.models.bip3d.grounding_decoder.context import (
    BBox3DAttentionContext,
)

__all__ = ["ProposalFlagRoPEAttention"]


class ProposalFlagRoPEAttention(FlagRoPECore):
    """BIP3D proposal MHA with ray/point rotary phases on learned queries.

    ``active_decoder_layers`` limits FlagRoPE to selected zero-based decoder
    layers. ``None`` applies it to every layer; other layers delegate exactly
    to the upstream multi-head attention path.
    """

    def __init__(
        self,
        embed_dims: int = 256,
        num_heads: int = 8,
        num_content_heads: int = 4,
        num_ray_heads: int = 2,
        num_point_heads: int = 2,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        batch_first: bool = True,
        scene_scale: float = 10.0,
        min_wavelength: float = 0.1,
        max_wavelength: float = 20.0,
        geometry_adapter: dict | nn.Module | None = None,
        uncertainty_adapter: dict | nn.Module | None = None,
        use_pose_cf: bool | None = None,
        enabled: bool = True,
        active_decoder_layers: tuple[int, ...] | list[int] | None = None,
        **kwargs,
    ) -> None:
        if not batch_first:
            raise ValueError(
                "ProposalFlagRoPEAttention requires batch_first=True"
            )
        super().__init__(
            embed_dims=embed_dims,
            num_heads=num_heads,
            num_content_heads=num_content_heads,
            num_ray_heads=num_ray_heads,
            num_point_heads=num_point_heads,
            min_wavelength=min_wavelength,
            max_wavelength=max_wavelength,
        )
        self.attn = nn.MultiheadAttention(
            embed_dims,
            num_heads,
            dropout=attn_drop,
            batch_first=False,
            **kwargs,
        )
        self.proj_drop = nn.Dropout(proj_drop)
        self.attn_drop = attn_drop
        if uncertainty_adapter is None and use_pose_cf is not None:
            uncertainty_adapter = {
                "type": "analytic_pose_cf" if use_pose_cf else "none"
            }
        self.geometry_adapter = build_geometry_adapter(
            geometry_adapter, default_scene_scale=scene_scale
        )
        self.uncertainty_adapter = build_uncertainty_adapter(
            uncertainty_adapter
        )
        self.enabled = enabled
        self.diagnostic_enabled = False
        self.last_diagnostics = None
        if active_decoder_layers is not None and any(
            isinstance(index, bool) or not isinstance(index, int) or index < 0
            for index in active_decoder_layers
        ):
            raise ValueError(
                "active_decoder_layers must contain non-negative integers"
            )
        self.active_decoder_layers = (
            None
            if active_decoder_layers is None
            else frozenset(active_decoder_layers)
        )

    def _baseline(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        identity: Tensor,
        query_pos: Tensor | None,
        key_pos: Tensor | None,
        attn_mask: Tensor | None,
        key_padding_mask: Tensor | None,
    ) -> Tensor:
        if (
            key_pos is None
            and query_pos is not None
            and query_pos.shape == key.shape
        ):
            key_pos = query_pos
        query_with_pos = query if query_pos is None else query + query_pos
        key_with_pos = key if key_pos is None else key + key_pos
        output = self.attn(
            query_with_pos.transpose(0, 1),
            key_with_pos.transpose(0, 1),
            value.transpose(0, 1),
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )[0].transpose(0, 1)
        return identity + self.proj_drop(output)

    def forward(
        self,
        query: Tensor,
        key: Tensor | None = None,
        value: Tensor | None = None,
        identity: Tensor | None = None,
        query_pos: Tensor | None = None,
        key_pos: Tensor | None = None,
        attn_mask: Tensor | None = None,
        key_padding_mask: Tensor | None = None,
        *,
        decoder_context: BBox3DAttentionContext | None = None,
        **kwargs,
    ) -> Tensor:
        """Apply FlagRoPE to free Q/K and upstream MHA to DN queries."""

        key = query if key is None else key
        value = key if value is None else value
        identity = query if identity is None else identity
        if not self.enabled:
            return self._baseline(
                query,
                key,
                value,
                identity,
                query_pos,
                key_pos,
                attn_mask,
                key_padding_mask,
            )
        if decoder_context is None:
            raise ValueError(
                "FlagRoPE proposal attention requires decoder_context"
            )
        if (
            self.active_decoder_layers is not None
            and decoder_context.decoder_layer_index
            not in self.active_decoder_layers
        ):
            return self._baseline(
                query,
                key,
                value,
                identity,
                query_pos,
                key_pos,
                attn_mask,
                key_padding_mask,
            )
        if (
            isinstance(
                self.uncertainty_adapter,
                AnalyticPoseCharacteristicFunction,
            )
            and decoder_context.point_ownership != "camera_attached"
        ):
            raise ValueError(
                "analytic pose CF requires camera_attached proposal points"
            )
        if "extrinsic" not in decoder_context.inputs:
            raise ValueError("decoder_context.inputs must contain extrinsic")
        free_queries = (
            query.shape[1]
            if decoder_context.num_free_queries is None
            else decoder_context.num_free_queries
        )
        if not 0 < free_queries <= query.shape[1]:
            raise ValueError("num_free_queries is outside the query sequence")

        if (
            key_pos is None
            and query_pos is not None
            and query_pos.shape == key.shape
        ):
            key_pos = query_pos
        query_with_pos = query if query_pos is None else query + query_pos
        key_with_pos = key if key_pos is None else key + key_pos
        query_weight, key_weight, value_weight = (
            self.attn.in_proj_weight.chunk(3)
        )
        if self.attn.in_proj_bias is None:
            query_bias = key_bias = value_bias = None
        else:
            query_bias, key_bias, value_bias = self.attn.in_proj_bias.chunk(3)
        query_heads = self._split_heads(
            F.linear(
                query_with_pos[:, :free_queries], query_weight, query_bias
            )
        )
        key_heads = self._split_heads(
            F.linear(key_with_pos[:, :free_queries], key_weight, key_bias)
        )
        value_heads = self._split_heads(
            F.linear(value[:, :free_queries], value_weight, value_bias)
        )

        world_to_camera_mat = decoder_context.inputs["extrinsic"]
        num_cameras = world_to_camera_mat.shape[1]
        camera_ids = decoder_context.initial_camera_ids
        if camera_ids is None:
            raise ValueError(
                "FlagRoPE proposal attention requires initial_camera_ids"
            )
        if camera_ids.ndim != 1 or camera_ids.numel() != free_queries:
            raise ValueError(
                "initial_camera_ids must have shape [num_free_queries]"
            )
        camera_ids = camera_ids.to(device=query.device, dtype=torch.long)
        if camera_ids.numel() and (
            camera_ids.min() < 0 or camera_ids.max() >= num_cameras
        ):
            raise ValueError(
                "initial camera index is outside the camera batch"
            )
        camera_counts = torch.bincount(camera_ids, minlength=num_cameras)
        if camera_counts.numel() != num_cameras or not torch.all(
            camera_counts == camera_counts[0]
        ):
            raise ValueError(
                "free proposals must contain the same number per camera"
            )
        proposals_per_camera = int(camera_counts[0].item())
        geometry = self.geometry_adapter(
            decoder_context.anchors[:, :free_queries, :3],
            world_to_camera_mat,
            camera_ids,
        )
        if self.diagnostic_enabled:
            self.last_diagnostics = {
                "rays": geometry.rays.detach(),
                "points": geometry.points.detach(),
                "scene_scale": geometry.scene_scale.detach(),
                "camera_ids": camera_ids.detach(),
                "anchors": decoder_context.anchors[
                    :, :free_queries, :3
                ].detach(),
            }
        indices = torch.stack(
            [
                torch.nonzero(camera_ids == camera, as_tuple=False).flatten()
                for camera in range(num_cameras)
            ]
        )
        batch_size = query.shape[0]
        query_index = indices.view(
            1, num_cameras, 1, proposals_per_camera, 1
        ).expand(batch_size, -1, self.num_heads, -1, self.head_dim)
        grouped_queries = (
            query_heads[:, None]
            .expand(-1, num_cameras, -1, -1, -1)
            .gather(3, query_index)
        )
        geometry_index = indices.view(1, num_cameras, proposals_per_camera, 1)
        query_rays = geometry.rays.gather(
            2, geometry_index.expand(batch_size, -1, -1, 6)
        )
        query_points = geometry.points.gather(
            2, geometry_index.expand(batch_size, -1, -1, 3)
        )
        grouped_queries = self._apply_geometry(
            grouped_queries, query_rays, query_points
        )

        ray_scale, point_scale = self.uncertainty_adapter.key_scales(
            geometry,
            decoder_context.inputs.get("pose_noise_sigma"),
            self.ray_axes,
            self.point_axes,
        )
        grouped_keys = key_heads[:, None].expand(-1, num_cameras, -1, -1, -1)
        grouped_values = value_heads[:, None].expand_as(grouped_keys)
        grouped_keys = self._apply_geometry(
            grouped_keys,
            geometry.rays,
            geometry.points,
            ray_scale=ray_scale,
            point_scale=point_scale,
        )

        mask = self._attention_mask(
            attn_mask,
            key_padding_mask,
            batch_size=batch_size,
            num_heads=self.num_heads,
            num_queries=free_queries,
            dtype=grouped_queries.dtype,
            device=grouped_queries.device,
        )
        if mask is not None:
            mask_index = indices.view(
                1, num_cameras, 1, proposals_per_camera, 1
            ).expand(
                batch_size,
                -1,
                self.num_heads,
                -1,
                free_queries,
            )
            mask = (
                mask[:, None]
                .expand(-1, num_cameras, -1, -1, -1)
                .gather(3, mask_index)
            )
            mask = mask.flatten(0, 1)
        output = F.scaled_dot_product_attention(
            grouped_queries.flatten(0, 1),
            grouped_keys.flatten(0, 1),
            grouped_values.flatten(0, 1),
            attn_mask=mask,
            dropout_p=self.attn_drop if self.training else 0.0,
        )
        output = output.unflatten(0, (batch_size, num_cameras))
        output = output.transpose(2, 3).flatten(-2)
        output = F.linear(
            output, self.attn.out_proj.weight, self.attn.out_proj.bias
        )
        ordered_output = output.new_empty(
            batch_size, free_queries, self.embed_dims
        )
        ordered_output[:, indices.flatten()] = output.flatten(1, 2)
        output = ordered_output
        free_output = identity[:, :free_queries] + self.proj_drop(output)
        if free_queries == query.shape[1]:
            return free_output

        baseline = self._baseline(
            query,
            key,
            value,
            identity,
            query_pos,
            key_pos,
            attn_mask,
            key_padding_mask,
        )
        return torch.cat((free_output, baseline[:, free_queries:]), dim=1)
