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

"""Depth-aware deformable aggregation reserved for FlagRoPE Stage 2."""

from __future__ import annotations
from typing import List

import torch

from projects.bip3d_grounding.plugins.flagrope._decomposition import (
    camera_group_weighted_sum,
    decompose_camera_attention_logits,
)
from projects.bip3d_grounding.plugins.flagrope.camera import (
    CameraFlagRoPEFusion,
)
from robo_orchard_lab.models.bip3d.grounding_decoder.deformable_aggregation import (  # noqa: E501
    DeformableFeatureAggregation,
    deformable_aggregation_func,
)

__all__ = [
    "FlagRoPEDeformableFeatureAggregation",
]


class FlagRoPEDeformableFeatureAggregation(DeformableFeatureAggregation):
    """DAT with exact camera decomposition and gated camera FlagRoPE fusion."""

    def __init__(self, *args, flagrope: dict | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        flagrope = {} if flagrope is None else dict(flagrope)
        self.flagrope_enabled = bool(flagrope.pop("enabled", True))
        self.diagnostic_enabled = False
        self.last_diagnostics = None
        self.camera_flagrope = CameraFlagRoPEFusion(
            embed_dims=self.embed_dims, **flagrope
        )

    def _get_weight_logits(
        self,
        instance_feature: torch.Tensor,
        anchor_embed: torch.Tensor,
        metas: dict,
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        batch_size, num_queries = instance_feature.shape[:2]
        feature = instance_feature + anchor_embed
        if self.camera_encoder is not None:
            num_cameras = metas["projection_mat"].shape[1]
            camera_embed = self.camera_encoder(
                metas["projection_mat"][:, :, :3].reshape(
                    batch_size, num_cameras, -1
                )
            )
            feature = feature[:, :, None] + camera_embed[:, None]
            logits = self.weights_fc(feature).reshape(
                batch_size,
                num_queries,
                num_cameras,
                self.num_levels,
                self.num_pts,
                self.num_groups,
            )
        else:
            logits = self.weights_fc(feature).reshape(
                batch_size,
                num_queries,
                self.num_cams,
                self.num_levels,
                self.num_pts,
                self.num_groups,
            )
        if mask is not None and self.filter_outlier:
            visible = mask.permute(0, 2, 1, 3)[..., None, :, None]
            logits = logits.masked_fill(
                torch.logical_and(
                    ~visible, visible.sum(dim=2, keepdim=True) != 0
                ),
                float("-inf"),
            )
        return logits

    def forward(
        self,
        instance_feature: torch.Tensor,
        anchor: torch.Tensor,
        anchor_embed: torch.Tensor,
        feature_maps: List[torch.Tensor],
        metas: dict,
        depth_prob: torch.Tensor | None = None,
        **kwargs: dict,
    ) -> torch.Tensor:
        """Aggregate image features, delegating exactly when disabled."""

        if not self.flagrope_enabled:
            return super().forward(
                instance_feature,
                anchor,
                anchor_embed,
                feature_maps,
                metas,
                depth_prob=depth_prob,
                **kwargs,
            )
        if self.training and self.attn_drop:
            raise ValueError(
                "camera decomposition currently requires attn_drop=0"
            )
        batch_size, num_queries = instance_feature.shape[:2]
        key_points = (
            self.kps_generator(anchor, instance_feature)
            if self.kps_generator is not None
            else anchor[:, :, None]
        )
        points_2d, depth, visible = self.project_points(
            key_points, metas["projection_mat"], metas.get("image_wh")
        )
        logits = self._get_weight_logits(
            instance_feature, anchor_embed, metas, visible
        )
        within_camera, camera_prior, _ = decompose_camera_attention_logits(
            logits
        )
        num_cameras = logits.shape[2]
        if self.with_value_proj:
            feature_maps[0] = self.value_proj(feature_maps[0])
        formatted_features = feature_maps
        sampling_points = points_2d.permute(0, 2, 3, 1, 4).reshape(
            batch_size, num_queries * self.num_pts, num_cameras, 2
        )
        sampling_depth = None
        if self.with_depth:
            if depth_prob is None:
                raise ValueError("depth_prob is required when with_depth=True")
            sampling_depth = depth.permute(0, 2, 3, 1).reshape(
                batch_size, num_queries * self.num_pts, num_cameras, 1
            )
            sampling_depth = (sampling_depth - self.min_depth) / (
                self.max_depth - self.min_depth
            )
            sampling_depth = sampling_depth * (depth_prob.shape[-1] - 1)

        camera_summaries = []
        for camera_index in range(num_cameras):
            weights = instance_feature.new_zeros(
                batch_size,
                num_queries * self.num_pts,
                num_cameras,
                self.num_levels,
                self.num_groups,
            )
            camera_weights = within_camera[:, :, camera_index]
            camera_weights = camera_weights.permute(0, 1, 3, 2, 4).reshape(
                batch_size,
                num_queries * self.num_pts,
                self.num_levels,
                self.num_groups,
            )
            weights[:, :, camera_index] = camera_weights
            if self.with_depth:
                sampled = deformable_aggregation_func(
                    *formatted_features,
                    sampling_points,
                    weights,
                    depth_prob,
                    sampling_depth,
                )
            else:
                sampled = deformable_aggregation_func(
                    *formatted_features, sampling_points, weights
                )
            sampled = sampled.reshape(
                batch_size,
                num_queries,
                self.num_pts,
                self.embed_dims,
            ).sum(dim=2)
            camera_summaries.append(sampled)
        summaries = torch.stack(camera_summaries, dim=2)
        self.camera_flagrope.diagnostic_enabled = self.diagnostic_enabled
        if self.diagnostic_enabled:
            self.last_diagnostics = {
                "camera_prior": camera_prior.detach(),
                "anchors": anchor[..., :3].detach(),
            }
        camera_valid = torch.isfinite(logits).any(dim=(3, 4, 5))
        summaries = self.camera_flagrope(
            summaries,
            anchor,
            metas["extrinsic"],
            camera_valid=camera_valid,
            pose_sigma=metas.get("pose_noise_sigma"),
        )
        features = camera_group_weighted_sum(summaries, camera_prior)
        output = self.proj_drop(self.output_proj(features))
        if self.residual_mode == "add":
            output = output + instance_feature
        elif self.residual_mode == "cat":
            output = torch.cat([output, instance_feature], dim=-1)
        if self.ffn is not None:
            output = self.norms[0](output)
            output = self.ffn(output)
            output = self.norms[1](output)
        return output
