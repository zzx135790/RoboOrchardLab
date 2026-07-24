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

"""Method-neutral runtime context for BIP3D decoder attention plugins."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Literal, Mapping

from torch import Tensor

__all__ = ["BBox3DAttentionContext"]


@dataclass(frozen=True, slots=True)
class BBox3DAttentionContext:
    """Geometry owned by ``BBox3DDecoder`` and exposed to graph attention.

    Args:
        anchors: Current decoder anchors with shape ``[B, N, D]``.
        inputs: Batch metadata. Geometry-aware plugins may consume external
            dataset keys such as ``extrinsic`` after validating them locally.
        num_free_queries: Number of learned proposals before denoising
            queries. ``None`` means every query is a learned proposal.
        decoder_layer_index: Zero-based decoder layer containing the graph
            attention call.
        initial_camera_ids: Camera lineage of the learned proposals before
            decoder refinement, ordered like the free-query sequence. ``None``
            means the instance bank does not define camera lineage.
        point_ownership: Whether the current anchor point remains rigidly
            attached to its initial camera or has become a refined world-fixed
            point.
    """

    anchors: Tensor
    inputs: Mapping[str, Any]
    num_free_queries: int | None
    decoder_layer_index: int = 0
    initial_camera_ids: Tensor | None = None
    point_ownership: Literal["camera_attached", "world_fixed"] = (
        "camera_attached"
    )
