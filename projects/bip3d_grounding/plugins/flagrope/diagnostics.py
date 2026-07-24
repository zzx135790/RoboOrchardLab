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

"""Pure geometry diagnostics for the BIP3D FlagRoPE mechanism screen."""

from __future__ import annotations
from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import Tensor

from projects.bip3d_grounding.plugins.flagrope.core import (
    build_flagrope_axes,
)

__all__ = [
    "assigned_camera_mass",
    "camera_attention_phase_differences",
    "geometry_phase_coverage_grid",
    "phase_coverage",
    "point_phase_degeneracy",
    "proposal_attention_phase_differences",
    "proposal_drift",
]


def proposal_drift(
    initial_points: Tensor,
    current_points: Tensor,
    *,
    camera_ids: Tensor | None = None,
) -> dict[str, float]:
    """Summarize world-space proposal movement between decoder layers."""

    if initial_points.shape != current_points.shape:
        raise ValueError(
            "initial_points and current_points must have equal shape"
        )
    if initial_points.ndim != 3 or initial_points.shape[-1] != 3:
        raise ValueError("points must have shape [B,N,3]")
    drift = (current_points - initial_points).norm(dim=-1)
    result = {
        "mean_m": float(drift.mean()),
        "median_m": float(drift.median()),
        "max_m": float(drift.max()),
    }
    if camera_ids is not None:
        if camera_ids.ndim != 1 or camera_ids.numel() != drift.shape[1]:
            raise ValueError("camera_ids must have shape [N]")
        per_camera = []
        for camera in torch.unique(camera_ids).tolist():
            values = drift[:, camera_ids == camera]
            per_camera.append(values.mean())
        result["camera_mean_std_m"] = float(
            torch.stack(per_camera).std(unbiased=False)
        )
    return result


def assigned_camera_mass(
    weights: Tensor, camera_ids: Tensor
) -> dict[str, float]:
    """Measure mass that stays on each proposal's lineage camera.

    ``weights`` may be ``[B,N,C]``, ``[B,N,C,G]`` or
    ``[B,N,C,L,P,G]`` and is expected to be non-negative. The returned mass is
    normalized by all camera mass.
    """

    if camera_ids.ndim != 1 or camera_ids.numel() != weights.shape[1]:
        raise ValueError("camera_ids must match the proposal axis")
    if weights.ndim == 6:
        weights = weights.sum(dim=(3, 4, 5))
    elif weights.ndim == 4:
        weights = weights.sum(dim=-1)
    if weights.ndim != 3:
        raise ValueError(
            "weights must have shape [B,N,C], [B,N,C,G], or [B,N,C,L,P,G]"
        )
    total = weights.sum(dim=-1).clamp_min(torch.finfo(weights.dtype).eps)
    assigned = weights.gather(
        -1, camera_ids.view(1, -1, 1).expand(weights.shape[0], -1, 1)
    ).squeeze(-1)
    mass = assigned / total
    top1 = weights.argmax(dim=-1).eq(camera_ids.view(1, -1)).float()
    return {
        "assigned_mass_mean": float(mass.mean()),
        "assigned_mass_median": float(mass.median()),
        "assigned_camera_top1_frac": float(top1.mean()),
    }


def phase_coverage(
    phase: Tensor,
    *,
    useful_low: float = 0.1 * 2.0 * 3.141592653589793,
    useful_high: float = 10.0 * 2.0 * 3.141592653589793,
) -> dict[str, Any]:
    """Report useful frequency blocks from unwrapped attention phases."""

    if phase.ndim < 1:
        raise ValueError("phase must have a frequency-block dimension")
    magnitude = phase.detach().float().abs()
    block_mean = magnitude.reshape(-1, magnitude.shape[-1]).mean(dim=0)
    useful = (magnitude >= useful_low) & (magnitude <= useful_high)
    return {
        "useful_fraction": float(useful.float().mean()),
        "useful_blocks": int(
            ((block_mean >= useful_low) & (block_mean <= useful_high)).sum()
        ),
        "num_blocks": int(block_mean.numel()),
        "mean_abs": float(magnitude.mean()),
        "block_mean_abs": block_mean.tolist(),
    }


def proposal_attention_phase_differences(
    phase: Tensor, camera_ids: Tensor
) -> Tensor:
    """Build the Q-K phase differences used by grouped proposal attention."""

    if phase.ndim != 4:
        raise ValueError("phase must have shape [B,Q,N,K]")
    if camera_ids.ndim != 1 or camera_ids.numel() != phase.shape[2]:
        raise ValueError("camera_ids must match the token axis")
    groups = []
    for camera in range(phase.shape[1]):
        query_indices = torch.nonzero(
            camera_ids == camera, as_tuple=False
        ).flatten()
        query_phase = phase[:, camera, query_indices]
        key_phase = phase[:, camera]
        groups.append(query_phase[:, :, None] - key_phase[:, None])
    return torch.cat(groups, dim=1)


def camera_attention_phase_differences(phase: Tensor) -> Tensor:
    """Build Q-K phase differences for one camera token per query camera."""

    if phase.ndim < 4 or phase.shape[1] != phase.shape[2]:
        raise ValueError("phase must have shape [B,C,C,...]")
    diagonal = torch.arange(phase.shape[1], device=phase.device)
    query_phase = phase[:, diagonal, diagonal]
    return query_phase[:, :, None] - phase


def geometry_phase_coverage_grid(
    rays: Tensor,
    points: Tensor,
    current_scene_scale: Tensor,
    phase_differences: Callable[[Tensor], Tensor],
    *,
    head_dim: int,
    scene_scales: Sequence[float],
    wavelength_ranges: Sequence[tuple[float, float]],
) -> list[dict[str, Any]]:
    """Evaluate Q-K phase coverage without rebuilding the model geometry.

    Query-frame points and Plucker moments scale inversely with scene scale;
    ray directions do not. ``phase_differences`` applies the attention module's
    exact query/key grouping to the resulting absolute phases.
    """

    if rays.shape[:-1] != points.shape[:-1] or rays.shape[-1] != 6:
        raise ValueError("rays and points must have matching [...,6]/[...,3]")
    if points.shape[-1] != 3:
        raise ValueError("points must end in three coordinates")
    if current_scene_scale.ndim != 1 or (
        current_scene_scale.shape[0] != points.shape[0]
    ):
        raise ValueError("current_scene_scale must have shape [B]")

    reports = []
    for scene_scale in scene_scales:
        if scene_scale <= 0:
            raise ValueError("candidate scene scales must be positive")
        factor = current_scene_scale.to(points) / float(scene_scale)
        factor = factor.reshape((-1,) + (1,) * (points.ndim - 1))
        candidate_points = points * factor
        candidate_rays = torch.cat(
            (rays[..., :3], rays[..., 3:] * factor), dim=-1
        )
        for min_wavelength, max_wavelength in wavelength_ranges:
            ray_axes, point_axes = build_flagrope_axes(
                head_dim, min_wavelength, max_wavelength
            )
            ray_phase = torch.einsum(
                "...d,kd->...k", candidate_rays, ray_axes.to(rays)
            )
            point_phase = torch.einsum(
                "...d,kd->...k", candidate_points, point_axes.to(points)
            )
            reports.append(
                {
                    "scene_scale": float(scene_scale),
                    "min_wavelength": float(min_wavelength),
                    "max_wavelength": float(max_wavelength),
                    "ray": phase_coverage(phase_differences(ray_phase)),
                    "point": phase_coverage(phase_differences(point_phase)),
                }
            )
    return reports


def point_phase_degeneracy(
    point_phase: Tensor, *, tolerance: float = 1e-6
) -> dict[str, float]:
    """Measure whether source-camera point phases differ for a fixed query.

    Expected input is ``[B,Q,C,...]``. A zero result means point heads cannot
    distinguish camera keys in the attention logits.
    """

    if point_phase.ndim < 3:
        raise ValueError("point_phase must have [B,Q,C,...] dimensions")
    spread = point_phase.float().amax(dim=2) - point_phase.float().amin(dim=2)
    spread = spread.abs()
    return {
        "max_abs_difference": float(spread.max()),
        "mean_abs_difference": float(spread.mean()),
        "degenerate": float(bool(torch.all(spread <= tolerance))),
    }
