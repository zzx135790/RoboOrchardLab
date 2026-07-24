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

"""Compatibility entrypoint for the proposal FlagRoPE panel config."""

from projects.bip3d_grounding.experiments.flagrope.configs import (
    proposal_panel as _proposal_panel,
)

build_dataset = _proposal_panel.build_dataset
build_model = _proposal_panel.build_model
build_optimizer = _proposal_panel.build_optimizer
config = _proposal_panel.config

__all__ = ["build_dataset", "build_model", "build_optimizer", "config"]
