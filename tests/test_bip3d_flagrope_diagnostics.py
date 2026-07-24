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

import pytest
import torch

from projects.bip3d_grounding.plugins.flagrope.diagnostics import (
    assigned_camera_mass,
    camera_attention_phase_differences,
    geometry_phase_coverage_grid,
    phase_coverage,
    point_phase_degeneracy,
    proposal_attention_phase_differences,
    proposal_drift,
)


def test_proposal_drift_and_camera_summary_are_reproducible():
    initial = torch.zeros(1, 4, 3)
    current = initial.clone()
    current[0, 0, 0] = 1.0
    current[0, 3, 1] = 2.0
    summary = proposal_drift(
        initial, current, camera_ids=torch.tensor([0, 1, 0, 1])
    )
    assert summary["max_m"] == 2.0
    assert summary["median_m"] == 0.0

    one_camera = proposal_drift(
        initial[:, :1], current[:, :1], camera_ids=torch.tensor([0])
    )
    assert one_camera["camera_mean_std_m"] == 0.0

    weights = torch.tensor(
        [
            [
                [0.8, 0.2],
                [0.1, 0.9],
                [0.7, 0.3],
                [0.2, 0.8],
            ]
        ]
    )
    mass = assigned_camera_mass(weights, torch.tensor([0, 1, 0, 1]))
    assert mass["assigned_mass_mean"] == pytest.approx(0.8)
    assert mass["assigned_camera_top1_frac"] == 1.0


def test_phase_coverage_counts_blocks_not_only_samples():
    phase = torch.tensor([[[[1.0, 10.0, 100.0]]]])
    report = phase_coverage(phase, useful_low=0.5, useful_high=20.0)
    assert report["useful_blocks"] == 2
    assert report["num_blocks"] == 3


def test_point_phase_degeneracy_detects_camera_aliasing():
    same = torch.ones(1, 2, 3, 4)
    different = same.clone()
    different[:, :, 1] += 0.1
    assert point_phase_degeneracy(same)["degenerate"] == 1.0
    assert point_phase_degeneracy(different)["degenerate"] == 0.0


def test_attention_phase_differences_match_actual_query_grouping():
    proposal_phase = torch.arange(2 * 4.0).reshape(1, 2, 4, 1)
    proposal_delta = proposal_attention_phase_differences(
        proposal_phase, torch.tensor([0, 1, 0, 1])
    )
    assert proposal_delta.shape == (1, 4, 4, 1)
    assert proposal_delta[0, 0, :, 0].tolist() == [0.0, -1.0, -2.0, -3.0]

    camera_phase = torch.arange(3 * 3.0).reshape(1, 3, 3, 1)
    camera_delta = camera_attention_phase_differences(camera_phase)
    assert camera_delta.shape == camera_phase.shape
    assert torch.count_nonzero(camera_delta[:, :, 0, :]) > 0
    assert camera_delta[0, 1, 1, 0] == 0


def test_frequency_grid_rescales_points_and_moments_only():
    rays = torch.tensor([[[[1.0, 0.0, 0.0, 2.0, 0.0, 0.0]]]])
    points = torch.tensor([[[[2.0, 0.0, 0.0]]]])
    observed = []

    def capture_identity(phase):
        observed.append(phase.clone())
        return phase

    report = geometry_phase_coverage_grid(
        rays,
        points,
        torch.tensor([2.0]),
        capture_identity,
        head_dim=4,
        scene_scales=(1.0,),
        wavelength_ranges=((1.0, 1.0),),
    )

    assert len(report) == 1
    ray_phase, point_phase = observed
    assert ray_phase[0, 0, 0, 0] == pytest.approx(2.0 * torch.pi)
    assert ray_phase[0, 0, 0, 1] == pytest.approx(8.0 * torch.pi)
    assert point_phase[0, 0, 0, 0] == pytest.approx(8.0 * torch.pi)
