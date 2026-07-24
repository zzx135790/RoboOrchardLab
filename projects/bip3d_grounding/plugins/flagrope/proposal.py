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

from projects.bip3d_grounding.plugins.flagrope.core import (
    FlagRoPECore,
    proposal_flag_geometry,
)
from robo_orchard_lab.models.bip3d.grounding_decoder.context import (
    BBox3DAttentionContext,
)

__all__ = ["ProposalFlagRoPEAttention"]


class ProposalFlagRoPEAttention(FlagRoPECore):
    """BIP3D proposal MHA with ray/point rotary phases on learned queries."""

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
        use_pose_cf: bool = False,
        enabled: bool = True,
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
        self.scene_scale = scene_scale
        self.use_pose_cf = use_pose_cf
        self.enabled = enabled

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

        # The external `extrinsic` field is a world-to-camera matrix.
        world_to_camera_mat = decoder_context.inputs["extrinsic"]
        rays, points, camera_ids = proposal_flag_geometry(
            decoder_context.anchors[:, :free_queries],
            world_to_camera_mat,
            scene_scale=self.scene_scale,
        )
        query_heads = self._apply_geometry(query_heads, rays, points)
        pose_sigma = None
        if self.use_pose_cf and "pose_noise_sigma" in decoder_context.inputs:
            all_pose_sigma = decoder_context.inputs["pose_noise_sigma"]
            pose_sigma = all_pose_sigma.gather(
                1,
                camera_ids.view(1, -1, 1).expand(query.shape[0], -1, 6),
            )
        key_heads = self._apply_geometry(
            key_heads, rays, points, pose_sigma=pose_sigma
        )
        mask = self._attention_mask(
            attn_mask,
            key_padding_mask,
            batch_size=query.shape[0],
            num_heads=self.num_heads,
            num_queries=free_queries,
            dtype=query_heads.dtype,
            device=query_heads.device,
        )
        output = F.scaled_dot_product_attention(
            query_heads,
            key_heads,
            value_heads,
            attn_mask=mask,
            dropout_p=self.attn_drop if self.training else 0.0,
        )
        output = output.transpose(1, 2).flatten(-2)
        output = F.linear(
            output, self.attn.out_proj.weight, self.attn.out_proj.bias
        )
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
