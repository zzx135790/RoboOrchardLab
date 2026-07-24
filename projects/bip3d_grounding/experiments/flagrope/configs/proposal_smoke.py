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

"""Two-scene one-step configuration for integration validation."""

import copy

from projects.bip3d_grounding.experiments.flagrope.configs.proposal_panel import (  # noqa: E501
    build_dataset,
    build_model,
    build_optimizer,
    config as _proposal_config,
)

__all__ = ["build_dataset", "build_model", "build_optimizer", "config"]

config = copy.deepcopy(_proposal_config)
config.update(
    train_ann_file="embodiedscan/embodiedscan_infos_train_smoke.pkl",
    val_ann_file="embodiedscan/embodiedscan_infos_val_smoke.pkl",
    train_num_views=1,
    max_num_views=1,
    val_num_views=1,
    val_max_num_views=1,
    max_step=1,
    eval_steps=(0, 1),
    final_noise_conditions={},
)
