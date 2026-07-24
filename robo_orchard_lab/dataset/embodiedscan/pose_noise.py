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

"""Deterministic pose-noise injection for BIP3D robustness evaluation."""

from __future__ import annotations
import hashlib

import numpy as np


class InjectPoseNoise:
    """Perturb aligned camera extrinsics and expose the injected GT sigma."""

    def __init__(
        self,
        rotation_sigma_rad: float = 0.0,
        translation_sigma_m: float = 0.0,
        seed: int = 0,
        deterministic_by_scan: bool = True,
    ):
        if rotation_sigma_rad < 0 or translation_sigma_m < 0:
            raise ValueError("pose noise sigmas must be nonnegative")
        self.rotation_sigma_rad = float(rotation_sigma_rad)
        self.translation_sigma_m = float(translation_sigma_m)
        self.seed = int(seed)
        self.deterministic_by_scan = deterministic_by_scan

    @staticmethod
    def _rotation_matrix(rotation_vector):
        angle = np.linalg.norm(rotation_vector)
        if angle == 0:
            return np.eye(3, dtype=np.float64)
        axis = rotation_vector / angle
        x, y, z = axis
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        return (
            np.eye(3)
            + np.sin(angle) * skew
            + (1 - np.cos(angle)) * (skew @ skew)
        )

    def _generator(self, data):
        if not self.deterministic_by_scan:
            return np.random.default_rng()
        scan_id = str(data.get("scan_id", ""))
        digest = hashlib.sha256(
            f"{self.seed}:{scan_id}".encode("utf-8")
        ).digest()
        return np.random.default_rng(int.from_bytes(digest[:8], "little"))

    def __call__(self, data):
        extrinsic = data["extrinsic"]
        num_cameras = extrinsic.shape[0]
        data["extrinsic_clean"] = extrinsic.copy()
        data["pose_noise_sigma"] = np.tile(
            np.array(
                [
                    self.rotation_sigma_rad,
                    self.rotation_sigma_rad,
                    self.rotation_sigma_rad,
                    self.translation_sigma_m,
                    self.translation_sigma_m,
                    self.translation_sigma_m,
                ],
                dtype=np.float32,
            ),
            (num_cameras, 1),
        )
        if self.rotation_sigma_rad == 0 and self.translation_sigma_m == 0:
            return data

        generator = self._generator(data)
        camera_to_world = np.linalg.inv(extrinsic.astype(np.float64))
        noisy_camera_to_world = camera_to_world.copy()
        for camera_index in range(num_cameras):
            delta = np.eye(4, dtype=np.float64)
            delta[:3, :3] = self._rotation_matrix(
                generator.normal(0, self.rotation_sigma_rad, size=3)
            )
            delta[:3, 3] = generator.normal(
                0, self.translation_sigma_m, size=3
            )
            noisy_camera_to_world[camera_index] = (
                camera_to_world[camera_index] @ delta
            )
        data["extrinsic"] = np.linalg.inv(noisy_camera_to_world).astype(
            extrinsic.dtype, copy=False
        )
        return data
