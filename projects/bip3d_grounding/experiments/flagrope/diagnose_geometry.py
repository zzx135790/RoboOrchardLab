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

"""Collect training-free BIP3D geometry diagnostics.

The output is used for FlagRoPE frequency calibration.
"""

from __future__ import annotations
import argparse
import fnmatch
import json
import os
import subprocess
from functools import partial
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_model

from projects.bip3d_grounding.experiments.flagrope import run_pilot
from projects.bip3d_grounding.plugins.flagrope.diagnostics import (
    assigned_camera_mass,
    camera_attention_phase_differences,
    geometry_phase_coverage_grid,
    phase_coverage,
    point_phase_degeneracy,
    proposal_attention_phase_differences,
    proposal_drift,
)
from robo_orchard_lab.dataset.collates import collate_batch_dict

SCENE_SCALE_GRID = (1.0, 2.0, 5.0, 10.0)
WAVELENGTH_GRID = (
    (0.05, 3.0),
    (0.1, 3.0),
    (0.1, 5.0),
    (0.1, 10.0),
    (0.1, 20.0),
)


def _make_loader(dataset):
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_batch_dict,
        persistent_workers=False,
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def _move_to_device(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {
            key: _move_to_device(item, device) for key, item in value.items()
        }
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device) for item in value)
    return value


def collect(arm: str, split: str, max_samples: int) -> dict[str, Any]:
    environment = run_pilot._configure_runtime(os.environ)
    config, build_model, build_dataset, _ = run_pilot._load_config(arm)
    config.update(
        data_root=environment["EMBODIEDSCAN_ROOT"],
        checkpoint=environment["BIP3D_PRETRAINED_CHECKPOINT"],
        bert_checkpoint=environment["BIP3D_BERT_CHECKPOINT"],
        anchor_file=environment["BIP3D_ANCHOR_FILE"],
        num_workers=0,
    )
    train_dataset, val_dataset = build_dataset(config, lazy_init=True)
    loader = _make_loader(train_dataset if split == "train" else val_dataset)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config).to(device).eval()
    missing, unexpected = load_model(model, config["checkpoint"], strict=False)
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

    decoder = model.decoder
    graph_modules = [
        module
        for op, module in zip(
            decoder.operation_order, decoder.layers, strict=False
        )
        if op == "gnn"
    ]
    deformable_modules = [
        module
        for op, module in zip(
            decoder.operation_order, decoder.layers, strict=False
        )
        if op == "deformable" and hasattr(module, "diagnostic_enabled")
    ]
    for module in graph_modules + deformable_modules:
        module.diagnostic_enabled = True
    contexts: dict[int, Any] = {}

    def capture_context(module, args, kwargs):
        context = kwargs.get("decoder_context")
        if context is not None:
            contexts[context.decoder_layer_index] = context

    handles = [
        module.register_forward_pre_hook(capture_context, with_kwargs=True)
        for module in graph_modules
    ]
    rows: list[dict[str, Any]] = []
    try:
        with torch.no_grad():
            for sample_index, batch in enumerate(loader):
                if sample_index >= max_samples:
                    break
                batch = _move_to_device(batch, device)
                model(batch)
                if not contexts:
                    continue
                initial = contexts[min(contexts)].anchors[..., :3]
                camera_ids = contexts[min(contexts)].initial_camera_ids
                sample: dict[str, Any] = {"sample_index": sample_index}
                layers = {}
                for layer_index, context in sorted(contexts.items()):
                    free_queries = (
                        context.num_free_queries
                        if context.num_free_queries is not None
                        else context.anchors.shape[1]
                    )
                    current = context.anchors[:, :free_queries, :3]
                    layer_report: dict[str, Any] = {
                        "point_ownership": context.point_ownership,
                        "drift": proposal_drift(
                            initial[:, : current.shape[1]],
                            current,
                            camera_ids=(
                                camera_ids[: current.shape[1]]
                                if camera_ids is not None
                                else None
                            ),
                        ),
                    }
                    layers[str(layer_index)] = layer_report
                sample["layers"] = layers
                for module in deformable_modules:
                    if module.last_diagnostics is None or camera_ids is None:
                        continue
                    sample.setdefault("camera", []).append(
                        assigned_camera_mass(
                            module.last_diagnostics["camera_prior"], camera_ids
                        )
                    )
                    if module.camera_flagrope.last_diagnostics is not None:
                        flagrope = module.camera_flagrope
                        geometry = flagrope.last_diagnostics
                        ray_phase = torch.einsum(
                            "bqnd,kd->bqnk",
                            geometry["rays"],
                            flagrope.ray_axes.to(device),
                        )
                        point_phase = torch.einsum(
                            "bqnd,kd->bqnk",
                            geometry["points"],
                            flagrope.point_axes.to(device),
                        )
                        ray_difference = camera_attention_phase_differences(
                            ray_phase
                        )
                        point_difference = camera_attention_phase_differences(
                            point_phase
                        )
                        sample.setdefault("camera_phase", []).append(
                            {
                                "ray": phase_coverage(ray_difference),
                                "point": phase_coverage(point_difference),
                                "frequency_grid": geometry_phase_coverage_grid(
                                    geometry["rays"],
                                    geometry["points"],
                                    geometry["scene_scale"],
                                    camera_attention_phase_differences,
                                    head_dim=flagrope.head_dim,
                                    scene_scales=SCENE_SCALE_GRID,
                                    wavelength_ranges=WAVELENGTH_GRID,
                                ),
                            }
                        )
                        sample.setdefault("camera_point_phase", []).append(
                            point_phase_degeneracy(point_difference)
                        )
                for module in graph_modules:
                    if not hasattr(module, "last_diagnostics"):
                        continue
                    if module.last_diagnostics is None:
                        continue
                    geometry = module.last_diagnostics
                    camera_ids_for_module = geometry["camera_ids"]
                    ray_phase = torch.einsum(
                        "bqnd,kd->bqnk",
                        geometry["rays"],
                        module.ray_axes.to(device),
                    )
                    point_phase = torch.einsum(
                        "bqnd,kd->bqnk",
                        geometry["points"],
                        module.point_axes.to(device),
                    )

                    proposal_differences = partial(
                        proposal_attention_phase_differences,
                        camera_ids=camera_ids_for_module,
                    )

                    sample.setdefault("proposal_phase", []).append(
                        {
                            "ray": phase_coverage(
                                proposal_differences(ray_phase)
                            ),
                            "point": phase_coverage(
                                proposal_differences(point_phase)
                            ),
                            "frequency_grid": geometry_phase_coverage_grid(
                                geometry["rays"],
                                geometry["points"],
                                geometry["scene_scale"],
                                proposal_differences,
                                head_dim=module.head_dim,
                                scene_scales=SCENE_SCALE_GRID,
                                wavelength_ranges=WAVELENGTH_GRID,
                            ),
                        }
                    )
                rows.append(sample)
    finally:
        for handle in handles:
            handle.remove()
    source_root = Path(__file__).resolve().parents[4]
    source_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=source_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    source_dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            cwd=source_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    return {
        "arm": arm,
        "split": split,
        "max_samples": max_samples,
        "source_commit": source_commit,
        "source_dirty": source_dirty,
        "frequency_grid": {
            "scene_scales": list(SCENE_SCALE_GRID),
            "wavelength_ranges": [list(item) for item in WAVELENGTH_GRID],
        },
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--arm", choices=("proposal_all_layers", "camera_ray"), required=True
    )
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--max-samples", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = collect(args.arm, args.split, args.max_samples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(_json_safe(report), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps({"output": str(args.output), "rows": len(report["rows"])})
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
