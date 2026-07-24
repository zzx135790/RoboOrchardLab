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

"""Baseline arm for the mechanism-focused ScanNet6 screen."""

import copy

from projects.bip3d_grounding.experiments.flagrope.configs.baseline_panel import (  # noqa: E501
    build_dataset,
    build_model,
    build_optimizer,
    config as _baseline_config,
)

__all__ = ["build_dataset", "build_model", "build_optimizer", "config"]

config = copy.deepcopy(_baseline_config)
config["experiment_arm"] = "mechanism_baseline"
