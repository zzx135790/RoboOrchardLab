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

"""Stability and paired-seed aggregation for the ScanNet6 pilot."""

from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from pytorch3d.transforms import euler_angles_to_matrix
from scipy.optimize import linear_sum_assignment

from projects.bip3d_grounding.experiments.flagrope.provenance import (
    load_managed_run,
)
from robo_orchard_lab.dataset.embodiedscan.metrics import (
    bbox_to_corners,
    compute_iou3d,
    compute_precision_recall_AP_multi_cls,
    format_results,
)

__all__ = [
    "add_condition_summaries",
    "aggregate_mechanism_runs",
    "aggregate_camera_causal_runs",
    "aggregate_camera_qualification_runs",
    "aggregate_runs",
    "prediction_stability",
    "localization_error_analysis",
]


def _top_predictions(result: dict[str, Any], limit: int = 100):
    scores = torch.as_tensor(result["scores_3d"]).detach().cpu().float()
    order = scores.argsort(descending=True)[:limit]
    boxes = torch.as_tensor(result["bboxes_3d"]).detach().cpu().float()[order]
    labels = torch.as_tensor(result["labels_3d"]).detach().cpu().long()[order]
    return boxes, labels, scores[order]


def prediction_stability(
    clean_results: Sequence[dict[str, Any]],
    noisy_results: Sequence[dict[str, Any]],
    *,
    iou_threshold: float = 0.25,
    limit: int = 100,
) -> dict[str, float | int | None]:
    """Compare clean/noisy predictions with same-class one-to-one matches.

    Hungarian assignment maximizes oriented 3D IoU after cross-class pairs
    are excluded. Only assignments at or above ``iou_threshold`` contribute
    to drift and score-change statistics.
    """

    clean_by_scan = {
        str(result["scan_id"]): result for result in clean_results
    }
    noisy_by_scan = {
        str(result["scan_id"]): result for result in noisy_results
    }
    if set(clean_by_scan) != set(noisy_by_scan):
        raise ValueError(
            "clean and noisy results must contain identical scans"
        )

    total_clean = 0
    matched = 0
    center_drifts = []
    score_changes = []
    for scan_id in sorted(clean_by_scan):
        clean_boxes, clean_labels, clean_scores = _top_predictions(
            clean_by_scan[scan_id], limit
        )
        noisy_boxes, noisy_labels, noisy_scores = _top_predictions(
            noisy_by_scan[scan_id], limit
        )
        total_clean += len(clean_boxes)
        if len(clean_boxes) == 0 or len(noisy_boxes) == 0:
            continue
        iou = compute_iou3d(clean_boxes, noisy_boxes).detach().cpu()
        same_class = clean_labels[:, None] == noisy_labels[None, :]
        admissible_iou = iou.masked_fill(~same_class, -1.0)
        clean_indices, noisy_indices = linear_sum_assignment(
            -admissible_iou.numpy()
        )
        for clean_index, noisy_index in zip(
            clean_indices, noisy_indices, strict=True
        ):
            if admissible_iou[clean_index, noisy_index] < iou_threshold:
                continue
            matched += 1
            center_drifts.append(
                torch.linalg.vector_norm(
                    clean_boxes[clean_index, :3] - noisy_boxes[noisy_index, :3]
                ).item()
            )
            score_changes.append(
                abs(
                    clean_scores[clean_index].item()
                    - noisy_scores[noisy_index].item()
                )
            )
    return {
        "top100_clean_predictions": total_clean,
        "top100_matches": matched,
        "top100_same_class_match_rate": (
            matched / total_clean if total_clean else None
        ),
        "matched_center_drift_m": (
            float(np.mean(center_drifts)) if center_drifts else None
        ),
        "matched_abs_score_change": (
            float(np.mean(score_changes)) if score_changes else None
        ),
    }


def _headline(condition_metrics: dict[str, Any]) -> dict[str, float]:
    keys = {
        "ap25": "Overall/mAP_0.25",
        "ar25": "Overall/mAR_0.25",
        "ap50": "Overall/mAP_0.50",
        "ar50": "Overall/mAR_0.50",
    }
    missing = [
        source for source in keys.values() if source not in condition_metrics
    ]
    if missing:
        raise ValueError(
            f"evaluation metrics are missing headline keys: {missing}"
        )
    return {
        name: float(condition_metrics[source]) for name, source in keys.items()
    }


def add_condition_summaries(payload: dict[str, Any]) -> None:
    """Add compact headline and retention values to a run result in place."""

    clean = _headline(payload["conditions"]["clean"]["metrics"])
    payload["conditions"]["clean"]["headline"] = clean
    for name, condition in payload["conditions"].items():
        if name == "clean":
            continue
        headline = _headline(condition["metrics"])
        condition["headline"] = headline
        condition["ap25_retention"] = (
            headline["ap25"] / clean["ap25"]
            if abs(clean["ap25"]) > 1e-8
            else None
        )


def _load_result(path: Path) -> dict[str, Any]:
    evidence = load_managed_run(path)
    status = evidence["status"]
    if status.get("status") != "completed" or status.get("exit_code") != 0:
        raise ValueError("aggregation accepts completed managed runs only")
    manifest = evidence["manifest"]
    if manifest["git"].get("dirty"):
        raise ValueError("aggregation accepts clean managed runs only")
    return evidence["result"]


PILOT_ARMS = (
    "baseline",
    "proposal_flagrope",
    "proposal_flagrope_pose_cf",
)

MECHANISM_ARMS = (
    "mechanism_baseline",
    "proposal_all_layers",
    "proposal_first_layer",
    "camera_plain",
    "camera_ray",
)
CAMERA_CAUSAL_ARMS = ("camera_off", "camera_plain", "camera_ray")
CAMERA_QUALIFICATION_ARMS = (
    "camera_plain_gate05",
    "camera_ray_gate05_lowfreq",
)


def aggregate_camera_qualification_runs(
    run_paths: Sequence[Path],
) -> dict[str, Any]:
    """Apply the predeclared mechanism gate before ScanNet60 download."""

    runs = [_load_result(path.resolve()) for path in run_paths]
    if len(runs) != 2:
        raise ValueError("camera qualification requires exactly two runs")
    by_arm = {run["arm"]: run for run in runs}
    if set(by_arm) != set(CAMERA_QUALIFICATION_ARMS):
        raise ValueError("camera qualification arms are incomplete")
    if {run.get("experiment_suite") for run in runs} != {
        "camera_qualification"
    }:
        raise ValueError("camera qualification suite results are required")
    if {int(run["seed"]) for run in runs} != {0}:
        raise ValueError("camera qualification requires seed 0")
    shared_fields = (
        "shared_protocol_sha256",
        "panel_manifest_sha256",
        "panel_fingerprint_sha256",
        "detector_checkpoint_sha256",
        "bert_checkpoint_sha256",
        "anchor_file_sha256",
        "source_commit",
        "rng_protocol_version",
    )
    for field in shared_fields:
        if len({run[field] for run in runs}) != 1:
            raise ValueError(f"camera qualification runs disagree on {field}")
    if len({run["camera_parameter_digest"] for run in runs}) != 1:
        raise ValueError("camera qualification initialization is not matched")

    plain = by_arm["camera_plain_gate05"]
    ray = by_arm["camera_ray_gate05_lowfreq"]
    final = ray["evaluation_history"][-1]
    comparison = final["geometry_attention_comparison"]
    stability = final["geometry_prediction_stability"]
    diagnostics = final["geometry_interventions"]["1.0"][
        "camera_diagnostics"
    ]
    residuals = [
        row["effective_residual_ratio"]
        for row in diagnostics
        if "effective_residual_ratio" in row
    ]
    phase_p99 = [
        row["ray_phase_p99_abs"]
        for row in diagnostics
        if "ray_phase_p99_abs" in row
    ]
    phase_max = [
        row["ray_phase_max_abs"]
        for row in diagnostics
        if "ray_phase_max_abs" in row
    ]
    if not residuals or not phase_p99 or not phase_max:
        raise ValueError("camera qualification diagnostics are incomplete")
    plain_headline = plain["conditions"]["clean"]["headline"]
    ray_headline = ray["conditions"]["clean"]["headline"]
    score_change = stability.get("matched_abs_score_change")
    center_drift = stability.get("matched_center_drift_m")
    checks = {
        "effective_residual_ratio_at_least_0_01": (
            float(np.median(residuals)) >= 0.01
        ),
        "phase_p99_at_most_pi": max(phase_p99) <= np.pi,
        "phase_max_at_most_2pi": max(phase_max) <= 2 * np.pi,
        "attention_symmetric_kl_at_least_1e_3": (
            comparison["median_symmetric_kl"] >= 1e-3
        ),
        "prediction_change_is_material": (
            (score_change is not None and score_change >= 1e-4)
            or (center_drift is not None and center_drift >= 1e-4)
        ),
        "ray_minus_plain_ap25_at_least_minus_0_05": (
            ray_headline["ap25"] - plain_headline["ap25"] >= -0.05
        ),
        "ray_minus_plain_ap50_at_least_minus_0_05": (
            ray_headline["ap50"] - plain_headline["ap50"] >= -0.05
        ),
    }
    rows = [
        {
            "arm": arm,
            "clean_ap25": by_arm[arm]["conditions"]["clean"]["headline"][
                "ap25"
            ],
            "clean_ap50": by_arm[arm]["conditions"]["clean"]["headline"][
                "ap50"
            ],
        }
        for arm in CAMERA_QUALIFICATION_ARMS
    ]
    return {
        **{field: runs[0][field] for field in shared_fields},
        "rows": rows,
        "median_effective_residual_ratio": float(np.median(residuals)),
        "max_phase_p99_abs": max(phase_p99),
        "max_phase_abs": max(phase_max),
        "geometry_attention_comparison": comparison,
        "geometry_prediction_stability": stability,
        "ray_minus_plain_ap25": (
            ray_headline["ap25"] - plain_headline["ap25"]
        ),
        "ray_minus_plain_ap50": (
            ray_headline["ap50"] - plain_headline["ap50"]
        ),
        "checks": checks,
        "passed": all(checks.values()),
    }


def _tensorize_predictions(results: Sequence[dict[str, Any]]):
    tensor_keys = {
        "bboxes_3d": torch.float32,
        "scores_3d": torch.float32,
        "labels_3d": torch.long,
        "gt_bboxes_3d": torch.float32,
        "gt_labels_3d": torch.long,
    }
    output = []
    for result in results:
        converted = dict(result)
        for key, dtype in tensor_keys.items():
            converted[key] = torch.as_tensor(result[key], dtype=dtype)
        output.append(converted)
    return output


def _map_at(results: Sequence[dict[str, Any]], threshold: float) -> float:
    pred, gt = format_results(_tensorize_predictions(results))
    _, _, ap = compute_precision_recall_AP_multi_cls(pred, gt, [threshold])
    values = list(ap[0].values())
    return float(np.mean(values)) if values else float("nan")


def localization_error_analysis(
    results: Sequence[dict[str, Any]], *, limit: int = 100
) -> dict[str, Any]:
    """Decompose matched 9DoF box error and run component oracles."""

    converted = _tensorize_predictions(results)
    oracle_results = {
        component: [
            {**row, "bboxes_3d": row["bboxes_3d"].clone()} for row in converted
        ]
        for component in ("center", "size", "orientation")
    }
    ious = []
    scores = []
    center_errors = []
    size_errors = []
    rotation_errors = []
    corner_errors = []
    for scene_index, result in enumerate(converted):
        order = result["scores_3d"].argsort(descending=True)[:limit]
        pred = result["bboxes_3d"][order].clone()
        gt = result["gt_bboxes_3d"].clone()
        if not len(pred) or not len(gt):
            continue
        pred[:, 3:6].clamp_(min=2e-2)
        gt[:, 3:6].clamp_(min=2e-2)
        iou = compute_iou3d(pred, gt).detach().cpu()
        same_class = (
            result["labels_3d"][order, None] == result["gt_labels_3d"][None, :]
        )
        admissible = iou.masked_fill(~same_class, -1.0)
        pred_indices, gt_indices = linear_sum_assignment(-admissible.numpy())
        for local_pred, gt_index in zip(pred_indices, gt_indices, strict=True):
            if admissible[local_pred, gt_index] < 0:
                continue
            pred_index = int(order[local_pred])
            pred_box = result["bboxes_3d"][pred_index]
            gt_box = gt[gt_index]
            matched_iou = float(iou[local_pred, gt_index])
            ious.append(matched_iou)
            scores.append(float(result["scores_3d"][pred_index]))
            diagonal = gt_box[3:6].norm().clamp_min(1e-6)
            center_errors.append(
                float((pred_box[:3] - gt_box[:3]).norm() / diagonal)
            )
            size_errors.append(
                float(
                    (
                        pred_box[3:6].clamp_min(1e-6)
                        / gt_box[3:6].clamp_min(1e-6)
                    )
                    .log()
                    .abs()
                    .mean()
                )
            )
            pred_rotation = euler_angles_to_matrix(pred_box[6:9], "ZXY")
            gt_rotation = euler_angles_to_matrix(gt_box[6:9], "ZXY")
            relative = pred_rotation.transpose(-1, -2) @ gt_rotation
            cosine = ((relative.trace() - 1.0) / 2.0).clamp(-1.0, 1.0)
            rotation_errors.append(float(torch.acos(cosine)))
            corners = bbox_to_corners(torch.stack((pred_box, gt_box)))
            corner_errors.append(
                float((corners[0] - corners[1]).norm(dim=-1).mean())
            )
            oracle_results["center"][scene_index]["bboxes_3d"][
                pred_index, :3
            ] = gt_box[:3]
            oracle_results["size"][scene_index]["bboxes_3d"][
                pred_index, 3:6
            ] = gt_box[3:6]
            oracle_results["orientation"][scene_index]["bboxes_3d"][
                pred_index, 6:9
            ] = gt_box[6:9]
    correlation = None
    if len(ious) > 1 and np.std(ious) > 0 and np.std(scores) > 0:
        correlation = float(np.corrcoef(scores, ious)[0, 1])
    baseline_ap50 = _map_at(converted, 0.5)
    return {
        "matches": len(ious),
        "iou_0.25_to_0.50": sum(0.25 <= value < 0.5 for value in ious),
        "iou_at_least_0.50": sum(value >= 0.5 for value in ious),
        "mean_iou": float(np.mean(ious)) if ious else None,
        "normalized_center_error": float(np.mean(center_errors))
        if center_errors
        else None,
        "mean_abs_size_log_ratio": float(np.mean(size_errors))
        if size_errors
        else None,
        "rotation_geodesic_rad": float(np.mean(rotation_errors))
        if rotation_errors
        else None,
        "corner_distance_m": float(np.mean(corner_errors))
        if corner_errors
        else None,
        "score_iou_correlation": correlation,
        "ap50": baseline_ap50,
        "oracle_ap50_recovery": {
            component: _map_at(component_results, 0.5) - baseline_ap50
            for component, component_results in oracle_results.items()
        },
    }


def _paired_scene_bootstrap(
    plain: Sequence[dict[str, Any]],
    ray: Sequence[dict[str, Any]],
    *,
    samples: int = 10_000,
    seed: int = 20260725,
) -> np.ndarray:
    plain_by_scan = {str(row["scan_id"]): row for row in plain}
    ray_by_scan = {str(row["scan_id"]): row for row in ray}
    if set(plain_by_scan) != set(ray_by_scan):
        raise ValueError("paired bootstrap requires identical scene IDs")
    scan_ids = sorted(plain_by_scan)
    if not scan_ids:
        raise ValueError("paired bootstrap requires at least one scene")
    generator = np.random.default_rng(seed)
    draws = generator.integers(0, len(scan_ids), size=(samples, len(scan_ids)))
    cache: dict[tuple[int, ...], float] = {}
    deltas = np.empty(samples, dtype=np.float64)
    for index, draw in enumerate(draws):
        key = tuple(int(item) for item in draw)
        if key not in cache:
            plain_sample = [plain_by_scan[scan_ids[item]] for item in key]
            ray_sample = [ray_by_scan[scan_ids[item]] for item in key]
            cache[key] = _map_at(ray_sample, 0.5) - _map_at(plain_sample, 0.5)
        deltas[index] = cache[key]
    return deltas


def aggregate_camera_causal_runs(run_paths: Sequence[Path]) -> dict[str, Any]:
    """Aggregate the three-arm, three-seed camera geometry causal suite."""

    runs = [_load_result(path.resolve()) for path in run_paths]
    if len(runs) != 9:
        raise ValueError(
            f"expected nine camera causal results, observed {len(runs)}"
        )
    by_key = {(run["arm"], int(run["seed"])): run for run in runs}
    expected = {
        (arm, seed) for arm in CAMERA_CAUSAL_ARMS for seed in (0, 1, 2)
    }
    if set(by_key) != expected:
        raise ValueError(
            "camera causal runs must cover three arms and three seeds"
        )
    if {run.get("experiment_suite") for run in runs} != {"camera_causal"}:
        raise ValueError(
            "aggregation accepts camera causal suite results only"
        )
    shared_fields = (
        "shared_protocol_sha256",
        "panel_manifest_sha256",
        "panel_fingerprint_sha256",
        "detector_checkpoint_sha256",
        "bert_checkpoint_sha256",
        "anchor_file_sha256",
        "source_commit",
        "rng_protocol_version",
    )
    for field in shared_fields:
        if len({run[field] for run in runs}) != 1:
            raise ValueError(f"camera causal runs disagree on {field}")
    for seed in (0, 1, 2):
        digests = {
            by_key[(arm, seed)]["camera_parameter_digest"]
            for arm in CAMERA_CAUSAL_ARMS
        }
        if len(digests) != 1:
            raise ValueError(
                f"camera parameter initialization differs for seed {seed}"
            )

    rows = []
    localization_by_seed = {}
    ap_sweep_by_seed = {}
    geometry_intervention_stability_by_seed = {}
    ap25_deltas = []
    ap50_deltas = []
    bootstrap_by_seed = []
    for seed in (0, 1, 2):
        off = by_key[("camera_off", seed)]
        plain = by_key[("camera_plain", seed)]
        ray = by_key[("camera_ray", seed)]
        off_headline = off["conditions"]["clean"]["headline"]
        plain_headline = plain["conditions"]["clean"]["headline"]
        ray_headline = ray["conditions"]["clean"]["headline"]
        ap25_delta = ray_headline["ap25"] - plain_headline["ap25"]
        ap50_delta = ray_headline["ap50"] - plain_headline["ap50"]
        ap25_deltas.append(ap25_delta)
        ap50_deltas.append(ap50_delta)
        bootstrap_by_seed.append(
            _paired_scene_bootstrap(
                plain["conditions"]["clean"]["predictions"],
                ray["conditions"]["clean"]["predictions"],
                seed=20260725 + seed,
            )
        )
        final_interventions = ray["evaluation_history"][-1][
            "geometry_interventions"
        ]
        strength_zero = _headline(final_interventions["0.0"]["metrics"])
        strength_one = _headline(final_interventions["1.0"]["metrics"])
        geometry_intervention_stability_by_seed[str(seed)] = {
            strength: prediction_stability(
                final_interventions["0.0"]["predictions"],
                intervention["predictions"],
            )
            for strength, intervention in sorted(
                final_interventions.items(), key=lambda item: float(item[0])
            )
            if float(strength) != 0.0
        }
        rows.append(
            {
                "seed": seed,
                "plain_minus_off_ap25": plain_headline["ap25"]
                - off_headline["ap25"],
                "plain_minus_off_ap50": plain_headline["ap50"]
                - off_headline["ap50"],
                "ray_minus_plain_ap25": ap25_delta,
                "ray_minus_plain_ap50": ap50_delta,
                "same_checkpoint_strength1_minus0_ap25": strength_one["ap25"]
                - strength_zero["ap25"],
                "same_checkpoint_strength1_minus0_ap50": strength_one["ap50"]
                - strength_zero["ap50"],
            }
        )
        localization_by_seed[str(seed)] = {
            arm: localization_error_analysis(
                by_key[(arm, seed)]["conditions"]["clean"]["predictions"]
            )
            for arm in ("camera_plain", "camera_ray")
        }
        ap_sweep_by_seed[str(seed)] = {
            arm: {
                f"{threshold:.2f}": _map_at(
                    by_key[(arm, seed)]["conditions"]["clean"]["predictions"],
                    threshold,
                )
                for threshold in np.arange(0.25, 0.751, 0.05)
            }
            for arm in ("camera_plain", "camera_ray")
        }
    pooled_bootstrap = np.median(np.stack(bootstrap_by_seed), axis=0)
    bootstrap_lower = float(np.quantile(pooled_bootstrap, 0.025))
    promotion = {
        "median_ap25_delta_positive": float(np.median(ap25_deltas)) > 0.0,
        "ap25_wins_at_least_2_of_3": sum(delta > 0 for delta in ap25_deltas)
        >= 2,
        "median_ap50_delta_at_least_minus_0_01": float(np.median(ap50_deltas))
        >= -0.01,
        "paired_scene_bootstrap_ap50_lower_at_least_minus_0_01": (
            bootstrap_lower >= -0.01
        ),
    }
    return {
        **{field: runs[0][field] for field in shared_fields},
        "rows": rows,
        "median_ray_minus_plain_ap25": float(np.median(ap25_deltas)),
        "median_ray_minus_plain_ap50": float(np.median(ap50_deltas)),
        "paired_scene_bootstrap_ap50_95ci": [
            bootstrap_lower,
            float(np.quantile(pooled_bootstrap, 0.975)),
        ],
        "localization_by_seed": localization_by_seed,
        "ap_sweep_by_seed": ap_sweep_by_seed,
        "geometry_intervention_stability_by_seed": (
            geometry_intervention_stability_by_seed
        ),
        "promotion": {**promotion, "passed": all(promotion.values())},
    }


def aggregate_runs(run_paths: Sequence[Path]) -> dict[str, Any]:
    """Aggregate three arms and three paired seeds for the v2 pilot."""

    runs = [_load_result(path.resolve()) for path in run_paths]
    if len(runs) != 9:
        raise ValueError(f"expected nine result files, observed {len(runs)}")
    by_key = {(run["arm"], int(run["seed"])): run for run in runs}
    expected = {(arm, seed) for arm in PILOT_ARMS for seed in (0, 1, 2)}
    if set(by_key) != expected:
        raise ValueError(
            f"expected nine arm/seed results, observed {sorted(by_key)}"
        )
    shared_protocol_hashes = {run["shared_protocol_sha256"] for run in runs}
    panel_manifest_hashes = {run["panel_manifest_sha256"] for run in runs}
    panel_fingerprint_hashes = {
        run["panel_fingerprint_sha256"] for run in runs
    }
    detector_hashes = {run["detector_checkpoint_sha256"] for run in runs}
    bert_hashes = {run["bert_checkpoint_sha256"] for run in runs}
    anchor_hashes = {run["anchor_file_sha256"] for run in runs}
    source_commits = {run["source_commit"] for run in runs}
    if {run["mode"] for run in runs} != {"pilot"}:
        raise ValueError("aggregation accepts formal pilot results only")
    if any(
        len(hashes) != 1
        for hashes in (
            shared_protocol_hashes,
            panel_manifest_hashes,
            panel_fingerprint_hashes,
            detector_hashes,
            bert_hashes,
            anchor_hashes,
            source_commits,
        )
    ):
        raise ValueError(
            "all runs must share protocol, panel, checkpoint, and source "
            "provenance"
        )
    for arm in PILOT_ARMS:
        arm_hashes = {
            run["arm_config_sha256"] for run in runs if run["arm"] == arm
        }
        if len(arm_hashes) != 1:
            raise ValueError(f"{arm} runs must share one arm config hash")

    rows = []
    gains = []
    retention_gaps = []
    cf_retention_gaps = []
    cf_retention_improvements = []
    ap25_by_arm = {"baseline": [], "proposal_flagrope": []}
    wins = 0
    cf_retention_wins = 0
    for seed in (0, 1, 2):
        baseline = by_key[("baseline", seed)]
        proposal = by_key[("proposal_flagrope", seed)]
        pose_cf = by_key[("proposal_flagrope_pose_cf", seed)]
        baseline_ap25 = baseline["conditions"]["clean"]["headline"]["ap25"]
        proposal_ap25 = proposal["conditions"]["clean"]["headline"]["ap25"]
        pose_cf_ap25 = pose_cf["conditions"]["clean"]["headline"]["ap25"]
        gain = proposal_ap25 - baseline_ap25
        gains.append(gain)
        wins += int(gain > 0)
        ap25_by_arm["baseline"].append(baseline_ap25)
        ap25_by_arm["proposal_flagrope"].append(proposal_ap25)
        baseline_retention = baseline["conditions"]["combined"][
            "ap25_retention"
        ]
        proposal_retention = proposal["conditions"]["combined"][
            "ap25_retention"
        ]
        pose_cf_retention = pose_cf["conditions"]["combined"]["ap25_retention"]
        retention_gap = (
            None
            if baseline_retention is None or proposal_retention is None
            else proposal_retention - baseline_retention
        )
        if retention_gap is not None:
            retention_gaps.append(retention_gap)
        cf_retention_gap = (
            None
            if baseline_retention is None or pose_cf_retention is None
            else pose_cf_retention - baseline_retention
        )
        cf_improvement = (
            None
            if proposal_retention is None or pose_cf_retention is None
            else pose_cf_retention - proposal_retention
        )
        if cf_retention_gap is not None:
            cf_retention_gaps.append(cf_retention_gap)
        if cf_improvement is not None:
            cf_retention_improvements.append(cf_improvement)
            cf_retention_wins += int(cf_improvement > 0)
        rows.append(
            {
                "seed": seed,
                "baseline_ap25": baseline_ap25,
                "proposal_flagrope_ap25": proposal_ap25,
                "proposal_flagrope_pose_cf_ap25": pose_cf_ap25,
                "paired_gain": gain,
                "combined_retention_gap": retention_gap,
                "pose_cf_combined_retention_gap": cf_retention_gap,
                "pose_cf_vs_deterministic_retention": cf_improvement,
            }
        )

    absolute_deviations = []
    for values in ap25_by_arm.values():
        median = float(np.median(values))
        absolute_deviations.extend(abs(value - median) for value in values)
    pooled_mad = float(np.median(absolute_deviations))
    median_gain = float(np.median(gains))
    median_retention_gap = (
        float(np.median(retention_gaps)) if len(retention_gaps) == 3 else None
    )
    median_cf_retention_gap = (
        float(np.median(cf_retention_gaps))
        if len(cf_retention_gaps) == 3
        else None
    )
    median_cf_improvement = (
        float(np.median(cf_retention_improvements))
        if len(cf_retention_improvements) == 3
        else None
    )
    promotion = {
        "wins_at_least_2_of_3": wins >= 2,
        "median_gain_exceeds_pooled_mad": median_gain > pooled_mad,
        "combined_retention_gap_at_least_minus_0_02": (
            median_retention_gap is not None and median_retention_gap >= -0.02
        ),
    }
    promotion["passed"] = all(promotion.values())
    return {
        "shared_protocol_sha256": shared_protocol_hashes.pop(),
        "panel_manifest_sha256": panel_manifest_hashes.pop(),
        "panel_fingerprint_sha256": panel_fingerprint_hashes.pop(),
        "detector_checkpoint_sha256": detector_hashes.pop(),
        "bert_checkpoint_sha256": bert_hashes.pop(),
        "anchor_file_sha256": anchor_hashes.pop(),
        "source_commit": source_commits.pop(),
        "arm_config_sha256": {
            arm: next(
                run["arm_config_sha256"] for run in runs if run["arm"] == arm
            )
            for arm in PILOT_ARMS
        },
        "paired_rows": rows,
        "wins": wins,
        "median_paired_gain": median_gain,
        "pooled_within_arm_mad": pooled_mad,
        "median_combined_retention_gap": median_retention_gap,
        "pose_cf": {
            "retention_wins_vs_deterministic": cf_retention_wins,
            "median_combined_retention_gap_vs_baseline": (
                median_cf_retention_gap
            ),
            "median_retention_improvement_vs_deterministic": (
                median_cf_improvement
            ),
        },
        "promotion": promotion,
    }


def aggregate_mechanism_runs(run_paths: Sequence[Path]) -> dict[str, Any]:
    """Aggregate one seed without overstating mechanism evidence."""

    runs = [_load_result(path.resolve()) for path in run_paths]
    if len(runs) != len(MECHANISM_ARMS):
        raise ValueError(
            f"expected {len(MECHANISM_ARMS)} mechanism results, "
            f"observed {len(runs)}"
        )
    by_arm = {run["arm"]: run for run in runs}
    if set(by_arm) != set(MECHANISM_ARMS):
        raise ValueError(
            "expected mechanism arms, observed " + str(sorted(by_arm))
        )
    if {int(run["seed"]) for run in runs} != {0}:
        raise ValueError("mechanism screen is defined for seed 0 only")
    if {run["mode"] for run in runs} != {"pilot"}:
        raise ValueError(
            "aggregation accepts formal mechanism pilot results only"
        )
    shared_fields = (
        "shared_protocol_sha256",
        "panel_manifest_sha256",
        "panel_fingerprint_sha256",
        "detector_checkpoint_sha256",
        "bert_checkpoint_sha256",
        "anchor_file_sha256",
        "source_commit",
    )
    for field in shared_fields:
        if len({run[field] for run in runs}) != 1:
            raise ValueError(f"mechanism runs disagree on {field}")

    def ap25(arm: str, condition: str = "clean") -> float:
        return float(by_arm[arm]["conditions"][condition]["headline"]["ap25"])

    def retention(arm: str) -> float | None:
        return by_arm[arm]["conditions"]["combined"].get("ap25_retention")

    camera_gain = ap25("camera_ray") - ap25("camera_plain")
    camera_retention_plain = retention("camera_plain")
    camera_retention_ray = retention("camera_ray")
    camera_retention_gap = (
        None
        if camera_retention_plain is None or camera_retention_ray is None
        else camera_retention_ray - camera_retention_plain
    )
    proposal_gap = ap25("proposal_first_layer") - ap25("proposal_all_layers")
    rows = [
        {
            "arm": arm,
            "clean_ap25": ap25(arm),
            "combined_ap25": ap25(arm, "combined"),
            "combined_ap25_retention": retention(arm),
        }
        for arm in MECHANISM_ARMS
    ]
    promotion = {
        "camera_ray_beats_plain": camera_gain > 0.0,
        "camera_combined_retention_gap_at_least_minus_0_01": (
            camera_retention_gap is not None and camera_retention_gap >= -0.01
        ),
        "proposal_first_layer_not_worse_than_all_layers_0_005": (
            proposal_gap >= -0.005
        ),
    }
    return {
        **{field: runs[0][field] for field in shared_fields},
        "seed": 0,
        "rows": rows,
        "camera_ray_minus_plain_clean_ap25": camera_gain,
        "camera_ray_minus_plain_combined_retention": camera_retention_gap,
        "proposal_first_minus_all_clean_ap25": proposal_gap,
        "promotion": promotion,
        "screen_passed": all(
            (
                promotion["camera_ray_beats_plain"],
                promotion["camera_combined_retention_gap_at_least_minus_0_01"],
                promotion[
                    "proposal_first_layer_not_worse_than_all_layers_0_005"
                ],
            )
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=(
            "pilot",
            "mechanism",
            "camera-causal",
            "camera-qualification",
        ),
        default="pilot",
    )
    parser.add_argument("--run", action="append", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            Path(os.environ["WORKSPACE_METRICS_DIR"])
            if "WORKSPACE_METRICS_DIR" in os.environ
            else None
        ),
    )
    args = parser.parse_args()
    if args.output_dir is None:
        raise RuntimeError("--output-dir or WORKSPACE_METRICS_DIR is required")
    if args.mode == "mechanism":
        report = aggregate_mechanism_runs(args.run)
    elif args.mode == "camera-causal":
        report = aggregate_camera_causal_runs(args.run)
    elif args.mode == "camera-qualification":
        report = aggregate_camera_qualification_runs(args.run)
    else:
        report = aggregate_runs(args.run)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "aggregate.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    rows_key = "rows" if args.mode != "pilot" else "paired_rows"
    csv_name = {
        "mechanism": "mechanism.csv",
        "camera-causal": "camera_causal.csv",
        "camera-qualification": "camera_qualification.csv",
        "pilot": "paired.csv",
    }[args.mode]
    with (args.output_dir / csv_name).open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report[rows_key][0]))
        writer.writeheader()
        writer.writerows(report[rows_key])
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
