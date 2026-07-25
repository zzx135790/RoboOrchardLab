# Project RoboOrchard
#
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

"""Low-frequency ray FlagRoPE with a fixed five-percent residual."""

import copy

from projects.bip3d_grounding.experiments.flagrope.configs.camera_plain_gate05 import (  # noqa: E501
    build_dataset,
    build_model,
    build_optimizer,
    config as _plain_config,
)

__all__ = ["build_dataset", "build_model", "build_optimizer", "config"]

config = copy.deepcopy(_plain_config)
config["experiment_arm"] = "camera_ray_gate05_lowfreq"
config["decoder_overrides"]["deformable_model"]["flagrope"].update(
    num_content_heads=4,
    num_ray_heads=4,
    scene_scale=10.0,
    min_wavelength=2.0,
    max_wavelength=20.0,
    geometry_adapter={"type": "query_frame", "scene_scale": 10.0},
)
