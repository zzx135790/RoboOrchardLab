# Project RoboOrchard
#
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

"""Equal-capacity camera attention with a fixed five-percent residual."""

import copy
import math

from projects.bip3d_grounding.experiments.flagrope.configs.camera_plain import (  # noqa: E501
    build_dataset,
    build_model,
    build_optimizer,
    config as _plain_config,
)

__all__ = ["build_dataset", "build_model", "build_optimizer", "config"]

config = copy.deepcopy(_plain_config)
config["experiment_arm"] = "camera_plain_gate05"
config["decoder_overrides"]["deformable_model"]["flagrope"].update(
    gate_init=math.atanh(0.05),
    gate_trainable=False,
)
