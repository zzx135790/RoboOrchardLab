# Project RoboOrchard
#
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

"""Equal-structure scale-up control with the camera residual disabled."""

import copy

from projects.bip3d_grounding.experiments.flagrope.configs.camera_plain_gate05 import (  # noqa: E501
    build_dataset,
    build_model,
    build_optimizer,
    config as _plain_config,
)

__all__ = ["build_dataset", "build_model", "build_optimizer", "config"]

config = copy.deepcopy(_plain_config)
config["experiment_arm"] = "camera_off_scale"
config["decoder_overrides"]["deformable_model"]["flagrope"].update(
    gate_init=0.0,
    gate_trainable=False,
)
