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

"""Run training-free category-span and camera-geometry interventions."""

from __future__ import annotations
import argparse
import fnmatch
import gzip
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration
from safetensors.torch import load_model

from projects.bip3d_grounding.experiments.flagrope import (
    run_pilot,
    token_geometry_runtime,
)
from projects.bip3d_grounding.experiments.flagrope._tracking import (
    TOKEN_GEOMETRY_WANDB_GROUP,
    initialize_wandb,
)
from projects.bip3d_grounding.experiments.flagrope.metrics import (
    prediction_stability,
)
from projects.bip3d_grounding.experiments.flagrope.prepare_panel import (
    MANIFEST_PATH,
)
from projects.bip3d_grounding.experiments.flagrope.provenance import (
    canonical_sha256,
    file_sha256,
    tree_sha256,
)
from projects.bip3d_grounding.experiments.flagrope.token_geometry import (
    category_span_attention_metrics,
    classifier_permutation_error,
    match_final_queries,
    max_abs_difference,
    proposal_trajectory_metrics,
    visible_camera_metrics,
)
from robo_orchard_lab.dataset.collates import collate_batch_dict
from robo_orchard_lab.dataset.embodiedscan.metrics import DetMetric

__all__ = ["build_conditions", "main", "run"]

INTERVENTION_SEEDS = (17, 29, 43)
GeometryMode = token_geometry_runtime.GeometryMode
TextMode = token_geometry_runtime.TextMode
TokenGeometryCapture = token_geometry_runtime.TokenGeometryCapture
TokenGeometrySession = token_geometry_runtime.TokenGeometrySession


@dataclass(frozen=True, slots=True)
class _Condition:
    text_mode: str
    geometry_mode: str
    seed: int
    repeat: str = "primary"

    @property
    def key(self) -> str:
        return (
            f"{self.text_mode}__{self.geometry_mode}__seed{self.seed}"
            f"__{self.repeat}"
        )


def build_conditions(
    arm: str,
    *,
    smoke: bool = False,
    text_modes: Sequence[str] | None = None,
    geometry_modes: Sequence[str] | None = None,
    intervention_seeds: Sequence[int] = INTERVENTION_SEEDS,
) -> list[dict[str, Any]]:
    """Resolve the declared ray/plain condition matrix.

    Explicit text or geometry modes select their Cartesian product over every
    supplied seed.  Otherwise, the ray arm uses the complete declared
    factorial matrix, while the plain arm uses the bounded negative-control
    matrix.  The reference condition is always first and an A/A repeat is
    always last.
    """

    if arm not in {"camera_ray", "camera_plain"}:
        raise ValueError("arm must be camera_ray or camera_plain")
    seeds = tuple(int(seed) for seed in intervention_seeds)
    if not seeds:
        raise ValueError("at least one intervention seed is required")
    reference = _Condition(
        TextMode.IDENTITY.value,
        GeometryMode.ON.value,
        seeds[0],
    )
    if smoke:
        conditions = [
            reference,
            _Condition(
                TextMode.IDENTITY.value,
                GeometryMode.OFF.value,
                seeds[0],
            ),
        ]
    elif text_modes is not None or geometry_modes is not None:
        texts = tuple(
            text_modes
            or [mode.value for mode in TextMode]
        )
        geometries = tuple(
            geometry_modes
            or [mode.value for mode in GeometryMode]
        )
        conditions = [
            _Condition(text, geometry, seed)
            for text in texts
            for geometry in geometries
            for seed in seeds
        ]
    elif arm == "camera_ray":
        conditions = [
            _Condition(text.value, geometry.value, seed)
            for text in TextMode
            for geometry in GeometryMode
            for seed in seeds
        ]
    else:
        conditions = [
            _Condition(TextMode.IDENTITY.value, geometry.value, seeds[0])
            for geometry in GeometryMode
        ]
        conditions.extend(
            _Condition(
                TextMode.CROSS_SPAN_PERMUTE.value,
                GeometryMode.ON.value,
                seed,
            )
            for seed in seeds
        )
    by_key = {condition.key: condition for condition in conditions}
    by_key[reference.key] = reference
    ordered = [reference]
    ordered.extend(
        condition
        for key, condition in by_key.items()
        if key != reference.key
    )
    ordered.append(
        _Condition(
            reference.text_mode,
            reference.geometry_mode,
            reference.seed,
            repeat="aa",
        )
    )
    return [
        {**asdict(condition), "key": condition.key}
        for condition in ordered
    ]


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if hasattr(value, "item"):
        return value.item()
    return value


def _make_loader(dataset):
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_batch_dict,
        persistent_workers=False,
    )


def _stack_layers(values: Mapping[int, torch.Tensor]) -> torch.Tensor:
    if not values:
        raise RuntimeError("diagnostic layer capture is empty")
    indices = sorted(values)
    if indices != list(range(len(indices))):
        raise RuntimeError("diagnostic layer indices are not contiguous")
    return torch.stack([values[index][0] for index in indices])


def _capture_max_abs(
    reference: TokenGeometryCapture, target: TokenGeometryCapture
) -> float:
    pairs = list(zip(reference.predictions, target.predictions, strict=True))
    pairs.extend(
        zip(reference.classifications, target.classifications, strict=True)
    )
    for name in ("text_attention", "camera_mass"):
        first = getattr(reference, name)
        second = getattr(target, name)
        if first.keys() != second.keys():
            raise RuntimeError(f"{name} layer keys changed between conditions")
        pairs.extend((first[key], second[key]) for key in first)
    return max(max_abs_difference(first, second) for first, second in pairs)


def _run_condition(model, batch, condition):
    with torch.no_grad(), TokenGeometrySession(
        model,
        text_mode=condition["text_mode"],
        geometry_mode=condition["geometry_mode"],
        seed=condition["seed"],
    ) as session:
        output = model(batch)
        capture = session.capture()
    return output, capture


def _sample_metrics(
    capture: TokenGeometryCapture,
    batch: dict[str, Any],
    matched_queries: torch.Tensor,
) -> dict[str, Any]:
    positive_map = capture.positive_maps[0]
    gt_boxes = batch["gt_bboxes_3d"][0]
    gt_labels = batch["gt_labels_3d"][0]
    text_attention = _stack_layers(capture.text_attention)
    camera_mass = _stack_layers(capture.camera_mass)
    return {
        "text": category_span_attention_metrics(
            text_attention,
            positive_map,
            matched_queries,
            gt_labels,
        ),
        "proposal": proposal_trajectory_metrics(
            [item[0] for item in capture.predictions],
            [item[0] for item in capture.classifications],
            positive_map,
            gt_boxes,
            gt_labels,
            matched_queries,
        ),
        "camera": visible_camera_metrics(
            camera_mass,
            matched_queries,
            batch["visible_instance_masks"][0],
        ),
    }


def _headline(values: Mapping[str, Any]) -> dict[str, float]:
    return {
        "ap25": float(values["Overall/mAP_0.25"]),
        "ap50": float(values["Overall/mAP_0.50"]),
    }


def _mean_final(rows: Sequence[dict[str, Any]], section: str, key: str):
    values = [row["metrics"][section]["layers"][-1][key] for row in rows]
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def run(
    *,
    arm: str,
    checkpoint: Path,
    split: str,
    max_samples: int,
    conditions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Execute one managed arm and persist its complete diagnostic evidence."""

    environment = run_pilot._configure_runtime(os.environ)
    artifact_dir = Path(environment["WORKSPACE_ARTIFACT_DIR"]).resolve()
    if not artifact_dir.is_dir():
        raise RuntimeError("WORKSPACE_ARTIFACT_DIR must be a managed run path")
    checkpoint = checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint is missing: {checkpoint}")
    config, build_model, build_dataset, _ = run_pilot._load_config(arm)
    config.update(
        data_root=environment["EMBODIEDSCAN_ROOT"],
        checkpoint=str(checkpoint),
        bert_checkpoint=environment["BIP3D_BERT_CHECKPOINT"],
        anchor_file=environment["BIP3D_ANCHOR_FILE"],
        num_workers=0,
    )
    train_dataset, val_dataset = build_dataset(config, lazy_init=True)
    loader = _make_loader(train_dataset if split == "train" else val_dataset)
    accelerator = Accelerator(
        log_with="wandb",
        project_config=ProjectConfiguration(
            project_dir=artifact_dir,
            logging_dir=Path(environment["WANDB_DIR"]),
        ),
    )
    model = build_model(config).to(accelerator.device).eval()
    missing, unexpected = load_model(model, str(checkpoint), strict=False)
    allowed = run_pilot._allowed_checkpoint_missing_keys(arm)
    unexpected_missing = [
        key
        for key in missing
        if not any(fnmatch.fnmatchcase(key, pattern) for pattern in allowed)
    ]
    if unexpected_missing or unexpected:
        raise RuntimeError(
            f"checkpoint mismatch: missing={unexpected_missing}, "
            f"unexpected={list(unexpected)}"
        )
    source = run_pilot._managed_source(artifact_dir)
    annotation_path = Path(config["data_root"]) / config[
        "train_ann_file" if split == "train" else "val_ann_file"
    ]
    protocol = {
        **source,
        "schema_version": 1,
        "arm": arm,
        "split": split,
        "max_samples": max_samples,
        "conditions": list(conditions),
        "conditions_sha256": canonical_sha256(list(conditions)),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "bert_checkpoint_sha256": tree_sha256(
            Path(environment["BIP3D_BERT_CHECKPOINT"])
        ),
        "anchor_file_sha256": file_sha256(
            Path(environment["BIP3D_ANCHOR_FILE"])
        ),
        "panel_manifest_sha256": file_sha256(MANIFEST_PATH),
        "annotation_sha256": file_sha256(annotation_path),
        "causal_timing": (
            "text_attn_l->geometry_l->proposal_l+1->text_attn_l+1"
        ),
    }
    (artifact_dir / "resolved_protocol.json").write_text(
        json.dumps(_json_safe(protocol), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    receipt = initialize_wandb(
        accelerator,
        environment=environment,
        arm=arm,
        seed=int(conditions[0]["seed"]),
        config=_json_safe(protocol),
        group=TOKEN_GEOMETRY_WANDB_GROUP,
        tags=["bip3d", "scannet6", "token-geometry-causal", arm],
    )

    metrics_by_condition = {
        condition["key"]: DetMetric(
            gather_device="cpu", eval_part=("scannet",), prefix_parts=True
        )
        for condition in conditions
    }
    rows = []
    arrays = {}
    classifier_references: dict[
        tuple[int, str, int], TokenGeometryCapture
    ] = {}
    reference_condition = conditions[0]
    try:
        for sample_index, batch in enumerate(loader):
            if sample_index >= max_samples:
                break
            scan_id = str(batch["scan_id"][0])
            reference_output, reference_capture = _run_condition(
                model, batch, reference_condition
            )
            matched_queries = match_final_queries(
                reference_capture.predictions[-1][0], batch["gt_bboxes_3d"][0]
            )
            reference_result = dict(reference_output[0], scan_id=scan_id)
            for condition_index, condition in enumerate(conditions):
                if condition_index == 0:
                    output, capture = reference_output, reference_capture
                else:
                    output, capture = _run_condition(model, batch, condition)
                metrics_by_condition[condition["key"]].update(batch, output)
                metrics = _sample_metrics(capture, batch, matched_queries)
                target_result = dict(output[0], scan_id=scan_id)
                row = {
                    "sample_index": sample_index,
                    "scan_id": scan_id,
                    "condition": dict(condition),
                    "matched_query_indices": matched_queries.tolist(),
                    "metrics": metrics,
                    "prediction_stability": prediction_stability(
                        [reference_result], [target_result]
                    ),
                    "reference_max_abs_diff": _capture_max_abs(
                        reference_capture, capture
                    ),
                    "span_permutation_sha256": [
                        item.sha256 for item in capture.span_permutations
                    ],
                    "camera_permutations": {
                        str(key): value.tolist()
                        for key, value in capture.camera_permutations.items()
                    },
                    "camera_permutation_sha256": {
                        str(key): canonical_sha256(value.tolist())
                        for key, value in capture.camera_permutations.items()
                    },
                    "proposal_permutation_sha256": {
                        str(key): canonical_sha256(value.tolist())
                        for key, value in capture.proposal_permutations.items()
                    },
                }
                reference_key = (
                    sample_index,
                    condition["geometry_mode"],
                    int(condition["seed"]),
                )
                if condition["text_mode"] == TextMode.IDENTITY.value:
                    classifier_references[reference_key] = capture
                elif (
                    condition["text_mode"]
                    == TextMode.CLASSIFIER_SPAN_PERMUTE.value
                    and reference_key in classifier_references
                ):
                    identity = classifier_references[reference_key]
                    row["classifier_permutation_max_abs_error"] = max(
                        classifier_permutation_error(
                            first[0],
                            second[0],
                            capture.token_spans[0],
                            capture.span_permutations[0],
                        )
                        for first, second in zip(
                            identity.classifications,
                            capture.classifications,
                            strict=True,
                        )
                    )
                rows.append(row)
                prefix = f"s{sample_index}_c{condition_index}"
                arrays[f"{prefix}_text"] = (
                    _stack_layers(capture.text_attention).numpy().astype(np.float16)
                )
                arrays[f"{prefix}_camera"] = (
                    _stack_layers(capture.camera_mass).numpy().astype(np.float16)
                )
        if not rows:
            raise RuntimeError("dataset produced no diagnostic samples")
        condition_rows = {
            condition["key"]: [
                row
                for row in rows
                if row["condition"]["key"] == condition["key"]
            ]
            for condition in conditions
        }
        summary_conditions = {}
        for condition in conditions:
            key = condition["key"]
            values = metrics_by_condition[key].compute(accelerator=accelerator)
            metrics_by_condition[key].reset()
            selected = condition_rows[key]
            summary_conditions[key] = {
                "condition": dict(condition),
                "headline": _headline(values),
                "samples": len(selected),
                "final_category_span_mrr": _mean_final(
                    selected, "text", "category_span_mrr"
                ),
                "final_gt_distractor_attention_margin": _mean_final(
                    selected, "text", "gt_distractor_attention_margin"
                ),
                "final_proposal_iou": _mean_final(
                    selected, "proposal", "mean_iou"
                ),
                "final_center_error_m": _mean_final(
                    selected, "proposal", "mean_center_error_m"
                ),
                "final_gt_score": _mean_final(
                    selected, "proposal", "mean_gt_score"
                ),
                "final_visible_camera_auroc": _mean_final(
                    selected, "camera", "visible_camera_auroc"
                ),
                "final_visible_camera_mass_gap": _mean_final(
                    selected, "camera", "visible_camera_mass_gap"
                ),
                "max_reference_abs_diff": max(
                    row["reference_max_abs_diff"] for row in selected
                ),
            }
        summary = {
            **protocol,
            "wandb": receipt,
            "samples": len({row["sample_index"] for row in rows}),
            "conditions": summary_conditions,
        }
        metrics_dir = artifact_dir / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        (metrics_dir / "token_geometry_summary.json").write_text(
            json.dumps(_json_safe(summary), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        with gzip.open(
            metrics_dir / "token_geometry_samples.jsonl.gz",
            "wt",
            encoding="utf-8",
        ) as handle:
            for row in rows:
                handle.write(
                    json.dumps(_json_safe(row), sort_keys=True) + "\n"
                )
        np.savez_compressed(
            metrics_dir / "token_geometry_attention.npz", **arrays
        )
        accelerator.log(
            {
                f"diagnostic/{key}/mrr": value["final_category_span_mrr"]
                for key, value in summary_conditions.items()
            }
        )
        return summary
    finally:
        accelerator.end_training()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--arm", choices=("camera_ray", "camera_plain"), required=True
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--max-samples", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--text-modes",
        nargs="+",
        choices=tuple(mode.value for mode in TextMode),
    )
    parser.add_argument(
        "--geometry-modes",
        nargs="+",
        choices=tuple(mode.value for mode in GeometryMode),
    )
    parser.add_argument(
        "--intervention-seeds", nargs="+", type=int, default=INTERVENTION_SEEDS
    )
    args = parser.parse_args(argv)
    if args.max_samples <= 0:
        parser.error("--max-samples must be positive")
    conditions = build_conditions(
        args.arm,
        smoke=args.smoke,
        text_modes=args.text_modes,
        geometry_modes=args.geometry_modes,
        intervention_seeds=args.intervention_seeds,
    )
    summary = run(
        arm=args.arm,
        checkpoint=args.checkpoint,
        split=args.split,
        max_samples=args.max_samples,
        conditions=conditions,
    )
    print(
        json.dumps(
            {
                "arm": args.arm,
                "samples": summary["samples"],
                "conditions": len(summary["conditions"]),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
