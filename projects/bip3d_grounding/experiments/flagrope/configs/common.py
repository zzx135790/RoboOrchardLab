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

"""Shared protocol for the BIP3D ScanNet6 pilot."""

from __future__ import annotations
import copy
import os

from projects.bip3d_grounding.config_bip3d_det import (
    build_dataset,
    build_model,
    build_optimizer,
    config as _upstream_config,
)

__all__ = ["build_dataset", "build_model", "build_optimizer", "config"]


config = copy.deepcopy(_upstream_config)
for _epoch_key in ("max_epoch", "epoch_eval_freq", "save_epoch_freq"):
    config.pop(_epoch_key, None)
config.update(
    mode="det",
    data_version="v1",
    trainval=False,
    data_root=os.environ.get("EMBODIEDSCAN_ROOT", ""),
    checkpoint=os.environ.get("BIP3D_PRETRAINED_CHECKPOINT"),
    bert_checkpoint=os.environ.get("BIP3D_BERT_CHECKPOINT", ""),
    anchor_file=os.environ.get("BIP3D_ANCHOR_FILE", ""),
    train_ann_file="embodiedscan/embodiedscan_infos_train_scannet6.pkl",
    val_ann_file="embodiedscan/embodiedscan_infos_val_scannet6.pkl",
    batch_size=1,
    val_batch_size=1,
    num_workers=0,
    max_step=200,
    step_log_freq=10,
    step_eval_freq=None,
    save_step_freq=None,
    lr=2e-5,
    weight_decay=5e-4,
    lr_scheduler="constant",
    train_num_views=4,
    max_num_views=4,
    train_sample_mode="fix",
    train_random_crop_range=None,
    val_num_views=12,
    val_max_num_views=12,
    use_grid_mask=False,
    pose_rotation_sigma_rad=0.0,
    pose_translation_sigma_m=0.0,
    pose_noise_seed=0,
    pose_noise_deterministic=True,
    decoder_overrides={},
    eval_steps=(0, 50, 100, 200),
    final_noise_conditions={
        "rotation_3deg": {
            "pose_rotation_sigma_rad": 0.05235987755982988,
            "pose_translation_sigma_m": 0.0,
        },
        "translation_5cm": {
            "pose_rotation_sigma_rad": 0.0,
            "pose_translation_sigma_m": 0.05,
        },
        "combined": {
            "pose_rotation_sigma_rad": 0.05235987755982988,
            "pose_translation_sigma_m": 0.05,
        },
    },
)
