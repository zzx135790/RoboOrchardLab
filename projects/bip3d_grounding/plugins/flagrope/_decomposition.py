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

"""Pure tensor decomposition used by camera-level FlagRoPE aggregation."""

from __future__ import annotations

import torch

__all__ = ["camera_group_weighted_sum", "decompose_camera_attention_logits"]


def decompose_camera_attention_logits(
    logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Factor a global camera/level/point softmax without changing weights."""

    if logits.ndim != 6:
        raise ValueError("logits must have shape [B,N,C,L,P,G]")
    batch_size, num_queries, num_cameras, levels, points, groups = logits.shape
    flat = logits.reshape(
        batch_size, num_queries, num_cameras, levels * points, groups
    )
    camera_log_mass = torch.logsumexp(flat, dim=3)
    within_camera = torch.softmax(flat, dim=3).nan_to_num(0.0)
    camera_prior = torch.softmax(camera_log_mass, dim=2).nan_to_num(0.0)
    global_weights = within_camera * camera_prior.unsqueeze(3)
    return (
        within_camera.reshape_as(logits),
        camera_prior,
        global_weights.reshape_as(logits),
    )


def camera_group_weighted_sum(
    summaries: torch.Tensor,
    camera_prior: torch.Tensor,
) -> torch.Tensor:
    """Combine ``[B,N,C,D]`` summaries using one prior per DAT group."""

    if summaries.ndim != 4 or camera_prior.ndim != 4:
        raise ValueError("summaries and priors must be [B,N,C,D/G]")
    groups = camera_prior.shape[-1]
    if summaries.shape[-1] % groups:
        raise ValueError("summary channels must be divisible by DAT groups")
    grouped = summaries.unflatten(-1, (groups, summaries.shape[-1] // groups))
    return (grouped * camera_prior.unsqueeze(-1)).sum(dim=2).flatten(-2)
