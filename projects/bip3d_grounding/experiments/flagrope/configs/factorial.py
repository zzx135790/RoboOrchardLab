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

"""Resolve the fixed ScanNet6 camera/proposal factorial configurations."""

from __future__ import annotations
import copy
from typing import Any

from projects.bip3d_grounding.experiments.flagrope.configs.common import (
    build_dataset,
    build_model,
    build_optimizer,
    config as _common_config,
)

__all__ = [
    "FACTORIAL_ARMS",
    "SCALEUP_CORE_ARMS",
    "build_dataset",
    "build_model",
    "build_optimizer",
    "resolve_factorial_config",
]

_CAMERA_MODES = ("camera_off", "camera_plain", "camera_ray")
_PROPOSAL_MODES = (
    "proposal_off",
    "proposal_ray",
    "proposal_point",
    "proposal_dual",
)
FACTORIAL_ARMS = frozenset(
    f"{camera}__{proposal}"
    for camera in _CAMERA_MODES
    for proposal in _PROPOSAL_MODES
)
SCALEUP_CORE_ARMS = frozenset(
    {
        "camera_off__proposal_off",
        "camera_plain__proposal_off",
        "camera_ray__proposal_off",
        "camera_ray__proposal_ray",
    }
)


def resolve_factorial_config(arm: str) -> dict[str, Any]:
    """Build one of the twelve fixed camera/proposal experiment arms."""

    if arm not in FACTORIAL_ARMS:
        raise ValueError(f"unknown camera/proposal factorial arm: {arm!r}")
    camera_mode, proposal_mode = arm.split("__", maxsplit=1)
    config = copy.deepcopy(_common_config)
    config.update(
        experiment_arm=arm,
        decoder_overrides={
            "graph_model": {
                "type": (
                    "projects.bip3d_grounding.plugins.flagrope.proposal:"
                    "ProposalFlagRoPEAttention"
                ),
                "num_content_heads": 4,
                "num_ray_heads": 2,
                "num_point_heads": 2,
                "ray_strength": float(
                    proposal_mode in {"proposal_ray", "proposal_dual"}
                ),
                "point_strength": float(
                    proposal_mode in {"proposal_point", "proposal_dual"}
                ),
                "min_wavelength": 0.1,
                "max_wavelength": 3.0,
                "geometry_adapter": {
                    "type": "query_frame",
                    "scene_scale": 1.0,
                },
                "uncertainty_adapter": {"type": "none"},
                "enabled": True,
            },
            "deformable_model": {
                "type": (
                    "projects.bip3d_grounding.plugins.flagrope.deformable:"
                    "FlagRoPEDeformableFeatureAggregation"
                ),
                "flagrope": {
                    "enabled": True,
                    "num_content_heads": 4,
                    "num_ray_heads": 4,
                    "num_point_heads": 0,
                    "geometry_strength": float(camera_mode == "camera_ray"),
                    "scene_scale": 1.0,
                    "min_wavelength": 0.1,
                    "max_wavelength": 3.0,
                    "gate_init": 0.0,
                    "gate_trainable": camera_mode != "camera_off",
                    "geometry_adapter": {
                        "type": "query_frame",
                        "scene_scale": 1.0,
                    },
                    "uncertainty_adapter": {"type": "none"},
                },
            },
        },
    )
    return config
