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

"""Proposal FlagRoPE arm for the ScanNet6 panel."""

import copy

from projects.bip3d_grounding.experiments.flagrope.configs.common import (
    build_dataset,
    build_model,
    build_optimizer,
    config as _common_config,
)

__all__ = ["build_dataset", "build_model", "build_optimizer", "config"]

config = copy.deepcopy(_common_config)
config.update(
    experiment_arm="proposal_flagrope",
    decoder_overrides={
        "graph_model": {
            "type": (
                "projects.bip3d_grounding.plugins.flagrope.proposal:"
                "ProposalFlagRoPEAttention"
            ),
            "num_content_heads": 4,
            "num_ray_heads": 2,
            "num_point_heads": 2,
            "min_wavelength": 0.1,
            "max_wavelength": 20.0,
            "geometry_adapter": {
                "type": "query_frame",
                "scene_scale": 10.0,
            },
            "uncertainty_adapter": {"type": "none"},
            "enabled": True,
        }
    },
)
