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

"""Aggregate completed BIP3D token-geometry diagnostic runs."""

from __future__ import annotations
import argparse
import gzip
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from projects.bip3d_grounding.experiments.flagrope import (
    token_geometry_runtime,
)
from projects.bip3d_grounding.experiments.flagrope.provenance import (
    load_toml,
)
from projects.bip3d_grounding.experiments.flagrope.token_geometry import (
    factorial_interaction,
)

GeometryMode = token_geometry_runtime.GeometryMode
TextMode = token_geometry_runtime.TextMode

__all__ = ["aggregate", "compute_interactions", "main"]

A_A_TOLERANCE = 1e-6
CLASSIFIER_TOLERANCE = 1e-5


def _load_run(run_dir: Path) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    manifest = load_toml(run_dir / "run.toml")
    status = load_toml(run_dir / "status.toml")
    summary_path = run_dir / "metrics" / "token_geometry_summary.json"
    samples_path = run_dir / "metrics" / "token_geometry_samples.jsonl.gz"
    if not summary_path.is_file() or not samples_path.is_file():
        raise ValueError(
            f"run has incomplete token-geometry output: {run_dir}"
        )
    if status.get("status") != "completed" or status.get("exit_code") != 0:
        raise ValueError("aggregation accepts completed managed runs only")
    if manifest.get("owner") != "robo-orchard-lab":
        raise ValueError("aggregation accepts robo-orchard-lab runs only")
    run_id = manifest.get("run_id")
    if not run_id or status.get("run_id") != run_id:
        raise ValueError("managed run manifest and status IDs do not match")
    if manifest.get("git", {}).get("dirty"):
        raise ValueError("aggregation accepts clean managed runs only")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("managed_run_id") != run_id:
        raise ValueError("summary and managed run IDs do not match")
    commit = manifest.get("git", {}).get("commit")
    if summary.get("source_commit") != commit:
        raise ValueError("summary and managed source commits do not match")
    rows = []
    with gzip.open(samples_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
    return {
        "run_dir": str(run_dir),
        "manifest": manifest,
        "summary": summary,
        "rows": rows,
    }


def _metric_value(row: Mapping[str, Any], metric: str, layer: int) -> float:
    section, key = metric.split(".", 1)
    return float(row["metrics"][section]["layers"][layer][key])


def _find_row(
    rows: Sequence[Mapping[str, Any]],
    *,
    sample_index: int,
    text_mode: str,
    geometry_mode: str,
    seed: int,
    repeat: str = "primary",
) -> Mapping[str, Any]:
    selected = [
        row
        for row in rows
        if row["sample_index"] == sample_index
        and row["condition"]["text_mode"] == text_mode
        and row["condition"]["geometry_mode"] == geometry_mode
        and row["condition"]["seed"] == seed
        and row["condition"]["repeat"] == repeat
    ]
    if len(selected) != 1:
        raise ValueError(
            "expected exactly one row for "
            f"sample={sample_index}, text={text_mode}, "
            f"geometry={geometry_mode}, seed={seed}, repeat={repeat}"
        )
    return selected[0]


def compute_interactions(
    rows: Sequence[Mapping[str, Any]],
    *,
    metrics: Sequence[str] = (
        "text.category_span_mrr",
        "text.gt_distractor_attention_margin",
        "proposal.mean_iou",
        "proposal.mean_gt_score",
    ),
) -> dict[str, Any]:
    """Compute scene/seed/layer text-by-geometry interactions."""

    sample_indices = sorted({int(row["sample_index"]) for row in rows})
    seeds = sorted(
        {
            int(row["condition"]["seed"])
            for row in rows
            if row["condition"]["text_mode"]
            == TextMode.CROSS_SPAN_PERMUTE.value
        }
    )
    if not sample_indices or not seeds:
        raise ValueError("interaction rows are incomplete")
    interactions = {}
    for metric in metrics:
        metric_rows = []
        for sample_index in sample_indices:
            for seed in seeds:
                identity_on = _find_row(
                    rows,
                    sample_index=sample_index,
                    text_mode=TextMode.IDENTITY.value,
                    geometry_mode=GeometryMode.ON.value,
                    seed=seed,
                )
                identity_off = _find_row(
                    rows,
                    sample_index=sample_index,
                    text_mode=TextMode.IDENTITY.value,
                    geometry_mode=GeometryMode.OFF.value,
                    seed=seed,
                )
                permuted_on = _find_row(
                    rows,
                    sample_index=sample_index,
                    text_mode=TextMode.CROSS_SPAN_PERMUTE.value,
                    geometry_mode=GeometryMode.ON.value,
                    seed=seed,
                )
                permuted_off = _find_row(
                    rows,
                    sample_index=sample_index,
                    text_mode=TextMode.CROSS_SPAN_PERMUTE.value,
                    geometry_mode=GeometryMode.OFF.value,
                    seed=seed,
                )
                layers = len(
                    identity_on["metrics"][metric.split(".", 1)[0]]["layers"]
                )
                values = [
                    factorial_interaction(
                        _metric_value(identity_on, metric, layer),
                        _metric_value(identity_off, metric, layer),
                        _metric_value(permuted_on, metric, layer),
                        _metric_value(permuted_off, metric, layer),
                    )
                    for layer in range(layers)
                ]
                metric_rows.append(
                    {
                        "sample_index": sample_index,
                        "scan_id": identity_on["scan_id"],
                        "seed": seed,
                        "layers": values,
                    }
                )
        layer_values = np.asarray([row["layers"] for row in metric_rows])
        interactions[metric] = {
            "rows": metric_rows,
            "layer_mean": layer_values.mean(axis=0).tolist(),
            "layer_min": layer_values.min(axis=0).tolist(),
            "layer_max": layer_values.max(axis=0).tolist(),
        }
    return interactions


def _aa_noise(rows: Sequence[Mapping[str, Any]]) -> float:
    values = [
        float(row["reference_max_abs_diff"])
        for row in rows
        if row["condition"]["repeat"] == "aa"
    ]
    if not values:
        raise ValueError("A/A repeat is missing")
    return max(values)


def _plain_geometry_leakage(rows: Sequence[Mapping[str, Any]]) -> float:
    values = [
        float(row["reference_max_abs_diff"])
        for row in rows
        if row["condition"]["text_mode"] == TextMode.IDENTITY.value
        and row["condition"]["geometry_mode"]
        in {
            GeometryMode.CAMERA_SHUFFLE.value,
            GeometryMode.PROPOSAL_SHUFFLE.value,
        }
    ]
    if not values:
        raise ValueError("plain geometry negative controls are missing")
    return max(values)


def _classifier_control(rows: Sequence[Mapping[str, Any]]) -> float:
    values = [
        float(row["classifier_permutation_max_abs_error"])
        for row in rows
        if "classifier_permutation_max_abs_error" in row
    ]
    if not values:
        raise ValueError("classifier permutation positive control is missing")
    return max(values)


def _metric_aa_noise(
    rows: Sequence[Mapping[str, Any]], metric: str
) -> float:
    sample_indices = sorted({int(row["sample_index"]) for row in rows})
    values = []
    for sample_index in sample_indices:
        references = [
            row
            for row in rows
            if row["sample_index"] == sample_index
            and row["condition"]["text_mode"] == TextMode.IDENTITY.value
            and row["condition"]["geometry_mode"] == GeometryMode.ON.value
            and row["condition"]["repeat"] == "primary"
        ]
        aa_rows = [
            row
            for row in rows
            if row["sample_index"] == sample_index
            and row["condition"]["repeat"] == "aa"
        ]
        if not references or len(aa_rows) != 1:
            raise ValueError("metric A/A rows are incomplete")
        reference = next(
            (
                row
                for row in references
                if row["condition"]["seed"]
                == aa_rows[0]["condition"]["seed"]
            ),
            None,
        )
        if reference is None:
            raise ValueError("metric A/A reference is missing")
        section = metric.split(".", 1)[0]
        layers = len(reference["metrics"][section]["layers"])
        values.extend(
            abs(
                _metric_value(reference, metric, layer)
                - _metric_value(aa_rows[0], metric, layer)
            )
            for layer in range(layers)
        )
    return max(values, default=0.0)


def _metric_noise_floor(metric_aa_noise: float) -> float:
    return float(
        max(10.0 * metric_aa_noise, np.finfo(np.float32).eps)
    )


def _secondary_ap_interactions(
    summary: Mapping[str, Any], seeds: Sequence[int]
) -> dict[str, Any]:
    def headline(text_mode: str, geometry_mode: str, seed: int, key: str):
        condition_key = (
            f"{text_mode}__{geometry_mode}__seed{seed}__primary"
        )
        return float(summary["conditions"][condition_key]["headline"][key])

    output = {}
    for metric in ("ap25", "ap50"):
        values = [
            factorial_interaction(
                headline(
                    TextMode.IDENTITY.value,
                    GeometryMode.ON.value,
                    seed,
                    metric,
                ),
                headline(
                    TextMode.IDENTITY.value,
                    GeometryMode.OFF.value,
                    seed,
                    metric,
                ),
                headline(
                    TextMode.CROSS_SPAN_PERMUTE.value,
                    GeometryMode.ON.value,
                    seed,
                    metric,
                ),
                headline(
                    TextMode.CROSS_SPAN_PERMUTE.value,
                    GeometryMode.OFF.value,
                    seed,
                    metric,
                ),
            )
            for seed in seeds
        ]
        output[metric] = {
            "by_seed": [
                {"seed": seed, "interaction": value}
                for seed, value in zip(seeds, values, strict=True)
            ],
            "mean": float(np.mean(values)),
        }
    return output


def aggregate(ray_run: Path, plain_run: Path) -> dict[str, Any]:
    """Validate two managed lineages and emit a bounded causal verdict."""

    runs = [_load_run(ray_run), _load_run(plain_run)]
    by_arm = {run["summary"]["arm"]: run for run in runs}
    if set(by_arm) != {"camera_ray", "camera_plain"}:
        raise ValueError(
            "one camera_ray and one camera_plain run are required"
        )
    shared_fields = (
        "source_commit",
        "annotation_sha256",
        "bert_checkpoint_sha256",
        "anchor_file_sha256",
        "panel_manifest_sha256",
        "split",
        "max_samples",
    )
    for field in shared_fields:
        if len({run["summary"][field] for run in runs}) != 1:
            raise ValueError(f"diagnostic runs disagree on {field}")
    ray = by_arm["camera_ray"]
    plain = by_arm["camera_plain"]
    interactions = compute_interactions(ray["rows"])
    aa_noise = max(_aa_noise(ray["rows"]), _aa_noise(plain["rows"]))
    plain_leakage = _plain_geometry_leakage(plain["rows"])
    classifier_error = _classifier_control(ray["rows"])
    gates = {
        "aa_exact": {
            "value": aa_noise,
            "threshold": A_A_TOLERANCE,
            "passed": aa_noise <= A_A_TOLERANCE,
        },
        "plain_geometry_invariance": {
            "value": plain_leakage,
            "threshold": A_A_TOLERANCE,
            "passed": plain_leakage <= A_A_TOLERANCE,
        },
        "classifier_positive_control": {
            "value": classifier_error,
            "threshold": CLASSIFIER_TOLERANCE,
            "passed": classifier_error <= CLASSIFIER_TOLERANCE,
        },
    }
    primary_metric = "text.category_span_mrr"
    primary = interactions[primary_metric]["rows"]
    intervention_seeds = sorted({int(row["seed"]) for row in primary})
    next_layer_values = [row["layers"][-1] for row in primary]
    primary_aa_noise = _metric_aa_noise(ray["rows"], primary_metric)
    noise_floor = _metric_noise_floor(primary_aa_noise)
    same_nonzero_direction = bool(next_layer_values) and (
        all(value > noise_floor for value in next_layer_values)
        or all(value < -noise_floor for value in next_layer_values)
    )
    gates["replicated_coupling"] = {
        "metric_aa_noise": primary_aa_noise,
        "noise_floor": noise_floor,
        "values": next_layer_values,
        "passed": same_nonzero_direction,
    }
    beneficial_metrics = (
        "text.category_span_mrr",
        "proposal.mean_iou",
        "proposal.mean_gt_score",
    )
    beneficial_checks = {}
    for metric in beneficial_metrics:
        metric_noise = _metric_aa_noise(ray["rows"], metric)
        metric_floor = _metric_noise_floor(metric_noise)
        final_values = [
            row["layers"][-1] for row in interactions[metric]["rows"]
        ]
        beneficial_checks[metric] = {
            "metric_aa_noise": metric_noise,
            "noise_floor": metric_floor,
            "values": final_values,
            "passed": all(value > metric_floor for value in final_values),
        }
    beneficial = all(
        check["passed"] for check in beneficial_checks.values()
    )
    control_validity = all(
        gates[name]["passed"]
        for name in (
            "aa_exact",
            "plain_geometry_invariance",
            "classifier_positive_control",
        )
    )
    if not control_validity:
        verdict = "invalid_controls"
    elif not gates["replicated_coupling"]["passed"]:
        verdict = "no_replicated_coupling_on_two_scenes"
    elif beneficial:
        verdict = "supports_beneficial_alignment_on_two_scenes"
    else:
        verdict = "replicated_non_beneficial_coupling_on_two_scenes"
    return {
        "schema_version": 1,
        "scope": (
            "Two ScanNet validation scenes; no population significance or "
            "generalization claim."
        ),
        "runs": {
            arm: {
                "run_dir": run["run_dir"],
                "managed_run_id": run["summary"]["managed_run_id"],
                "checkpoint_sha256": run["summary"]["checkpoint_sha256"],
            }
            for arm, run in by_arm.items()
        },
        "shared_lineage": {
            field: ray["summary"][field] for field in shared_fields
        },
        "gates": gates,
        "interactions": interactions,
        "beneficial_final_layer_interactions": {
            metric: interactions[metric]["layer_mean"][-1]
            for metric in beneficial_metrics
        },
        "beneficial_alignment_checks": beneficial_checks,
        "secondary_ap_interactions": _secondary_ap_interactions(
            ray["summary"], intervention_seeds
        ),
        "verdict": verdict,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ray-run", type=Path, required=True)
    parser.add_argument("--plain-run", type=Path, required=True)
    args = parser.parse_args(argv)
    artifact_text = os.environ.get("WORKSPACE_ARTIFACT_DIR")
    if not artifact_text:
        raise RuntimeError(
            "aggregation must run inside a managed workspace run"
        )
    artifact_dir = Path(artifact_text)
    output = artifact_dir / "metrics" / "token_geometry_aggregate.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    report = aggregate(args.ray_run, args.plain_run)
    manifest = load_toml(artifact_dir / "run.toml")
    report["aggregation_managed_run_id"] = manifest["run_id"]
    report["aggregation_source_commit"] = manifest["git"]["commit"]
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(output), "verdict": report["verdict"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
