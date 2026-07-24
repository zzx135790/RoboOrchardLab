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

"""First-decoder-layer proposal FlagRoPE arm for the mechanism screen."""

import copy

from projects.bip3d_grounding.experiments.flagrope.configs.proposal_panel import (  # noqa: E501
    build_dataset,
    build_model,
    build_optimizer,
    config as _proposal_config,
)

__all__ = ["build_dataset", "build_model", "build_optimizer", "config"]

config = copy.deepcopy(_proposal_config)
config["experiment_arm"] = "proposal_first_layer"
graph_model = config["decoder_overrides"]["graph_model"]
graph_model["min_wavelength"] = 0.1
graph_model["max_wavelength"] = 3.0
graph_model["geometry_adapter"]["scene_scale"] = 1.0
graph_model["active_decoder_layers"] = (0,)
