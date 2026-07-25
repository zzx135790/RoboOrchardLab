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
import math
from collections.abc import Iterator
from contextlib import contextmanager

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

__all__ = [
    "ProposalFlagRoPEAttention",
    "temporary_proposal_geometry_assignments",
    "temporary_proposal_geometry_strengths",
]


class ProposalFlagRoPEAttention(FlagRoPECore):
    """BIP3D proposal MHA with ray/point rotary phases on learned queries.

    ``active_decoder_layers`` limits FlagRoPE to selected zero-based decoder
    layers. ``None`` applies it to every layer; other layers delegate exactly
    to the upstream multi-head attention path. Use
    :func:`temporary_proposal_geometry_strengths` for channel ablations and
    :func:`temporary_proposal_geometry_assignments` for correspondence
    controls; both restore runtime state when their scope exits.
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
        ray_strength: float = 1.0,
        point_strength: float = 1.0,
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
        self.register_buffer(
            "_ray_strength",
            torch.tensor(
                self._validate_strength("ray_strength", ray_strength)
            ),
            persistent=False,
        )
        self.register_buffer(
            "_point_strength",
            torch.tensor(
                self._validate_strength("point_strength", point_strength)
            ),
            persistent=False,
        )
        self.diagnostic_enabled = False
        self.last_diagnostics = None
        self._ray_assignment_seed: int | None = None
        self._point_assignment_seed: int | None = None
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

    @staticmethod
    def _validate_strength(name: str, value: float) -> float:
        value = float(value)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
        return value

    @property
    def ray_strength(self) -> float:
        """Return the fixed rotary phase scale for proposal ray heads."""

        return float(self._ray_strength.item())

    @property
    def point_strength(self) -> float:
        """Return the fixed rotary phase scale for proposal point heads."""

        return float(self._point_strength.item())

    def set_geometry_strengths(
        self,
        *,
        ray_strength: float | None = None,
        point_strength: float | None = None,
    ) -> None:
        """Set proposal geometry channels without changing model state."""

        if ray_strength is not None:
            self._ray_strength.fill_(
                self._validate_strength("ray_strength", ray_strength)
            )
        if point_strength is not None:
            self._point_strength.fill_(
                self._validate_strength("point_strength", point_strength)
            )

    @staticmethod
    def _validate_assignment_seed(name: str, value: int | None) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer or None")
        return value

    @property
    def ray_assignment_seed(self) -> int | None:
        """Return the diagnostic ray-to-token assignment seed."""

        return self._ray_assignment_seed

    @property
    def point_assignment_seed(self) -> int | None:
        """Return the diagnostic point-to-token assignment seed."""

        return self._point_assignment_seed

    def _set_geometry_assignment_seeds(
        self,
        *,
        ray_seed: int | None,
        point_seed: int | None,
    ) -> None:
        """Set deterministic diagnostic geometry assignments for Q and K."""

        self._ray_assignment_seed = self._validate_assignment_seed(
            "ray_seed", ray_seed
        )
        self._point_assignment_seed = self._validate_assignment_seed(
            "point_seed", point_seed
        )

    @staticmethod
    def _assignment(
        size: int,
        seed: int | None,
        *,
        layer_index: int,
        device: torch.device,
    ) -> Tensor | None:
        if seed is None:
            return None
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed + 1009 * layer_index)
        assignment = torch.randperm(size, generator=generator)
        if size > 1 and torch.equal(assignment, torch.arange(size)):
            assignment = assignment.roll(1)
        return assignment.to(device)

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
        if self.diagnostic_enabled:
            self.last_diagnostics = None
        if not self.enabled or (
            self.ray_strength == 0.0 and self.point_strength == 0.0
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
        layer_index = int(decoder_context.decoder_layer_index or 0)
        ray_assignment = self._assignment(
            free_queries,
            self.ray_assignment_seed,
            layer_index=layer_index,
            device=query.device,
        )
        point_assignment = self._assignment(
            free_queries,
            self.point_assignment_seed,
            layer_index=layer_index,
            device=query.device,
        )
        assigned_rays = (
            geometry.rays
            if ray_assignment is None
            else geometry.rays.index_select(2, ray_assignment)
        )
        assigned_points = (
            geometry.points
            if point_assignment is None
            else geometry.points.index_select(2, point_assignment)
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
                "ray_strength": self.ray_strength,
                "point_strength": self.point_strength,
                "ray_assignment": (
                    None if ray_assignment is None else ray_assignment.detach()
                ),
                "point_assignment": (
                    None
                    if point_assignment is None
                    else point_assignment.detach()
                ),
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
        query_rays = assigned_rays.gather(
            2, geometry_index.expand(batch_size, -1, -1, 6)
        )
        query_points = assigned_points.gather(
            2, geometry_index.expand(batch_size, -1, -1, 3)
        )
        grouped_queries = self._apply_geometry(
            grouped_queries,
            query_rays,
            query_points,
            ray_phase_scale=self._ray_strength,
            point_phase_scale=self._point_strength,
        )

        ray_scale, point_scale = self.uncertainty_adapter.key_scales(
            geometry,
            decoder_context.inputs.get("pose_noise_sigma"),
            self.ray_axes,
            self.point_axes,
        )
        if ray_assignment is not None and ray_scale is not None:
            ray_scale = ray_scale.index_select(2, ray_assignment)
        if point_assignment is not None and point_scale is not None:
            point_scale = point_scale.index_select(2, point_assignment)
        grouped_keys = key_heads[:, None].expand(-1, num_cameras, -1, -1, -1)
        grouped_values = value_heads[:, None].expand_as(grouped_keys)
        grouped_keys = self._apply_geometry(
            grouped_keys,
            assigned_rays,
            assigned_points,
            ray_scale=ray_scale,
            point_scale=point_scale,
            ray_phase_scale=self._ray_strength,
            point_phase_scale=self._point_strength,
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
        if self.diagnostic_enabled and not self.training:
            logits = torch.matmul(
                grouped_queries.flatten(0, 1),
                grouped_keys.flatten(0, 1).transpose(-1, -2),
            ) / math.sqrt(self.head_dim)
            if mask is not None:
                logits = logits + mask
            probabilities = logits.float().softmax(dim=-1)
            entropy = -(
                probabilities
                * probabilities.clamp_min(
                    torch.finfo(probabilities.dtype).tiny
                ).log()
            ).sum(dim=-1)
            self.last_diagnostics.update(
                {
                    "attention_entropy": float(entropy.mean()),
                    "attention_probabilities": probabilities.detach(),
                }
            )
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


@contextmanager
def temporary_proposal_geometry_assignments(
    module: nn.Module,
    *,
    ray_seed: int | None = None,
    point_seed: int | None = None,
) -> Iterator[None]:
    """Temporarily shuffle proposal geometry-to-token assignments."""

    attentions = [
        item
        for item in module.modules()
        if isinstance(item, ProposalFlagRoPEAttention)
    ]
    previous = [
        (item.ray_assignment_seed, item.point_assignment_seed)
        for item in attentions
    ]
    try:
        for item in attentions:
            item._set_geometry_assignment_seeds(
                ray_seed=ray_seed,
                point_seed=point_seed,
            )
        yield
    finally:
        for item, (ray, point) in zip(attentions, previous, strict=True):
            item._set_geometry_assignment_seeds(
                ray_seed=ray,
                point_seed=point,
            )


@contextmanager
def temporary_proposal_geometry_strengths(
    module: nn.Module,
    *,
    ray_strength: float | None = None,
    point_strength: float | None = None,
) -> Iterator[None]:
    """Temporarily override every proposal FlagRoPE channel and restore it."""

    attentions = [
        item
        for item in module.modules()
        if isinstance(item, ProposalFlagRoPEAttention)
    ]
    previous = [
        (item.ray_strength, item.point_strength) for item in attentions
    ]
    try:
        for item in attentions:
            item.set_geometry_strengths(
                ray_strength=ray_strength,
                point_strength=point_strength,
            )
        yield
    finally:
        for item, (ray, point) in zip(attentions, previous, strict=True):
            item.set_geometry_strengths(
                ray_strength=ray,
                point_strength=point,
            )
