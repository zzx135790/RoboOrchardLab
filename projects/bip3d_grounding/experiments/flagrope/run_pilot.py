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

"""Run one managed arm/seed of the BIP3D ScanNet6 FlagRoPE pilot."""

from __future__ import annotations
import argparse
import copy
import fnmatch
import gzip
import hashlib
import json
import logging
import math
import os
import random
import shutil
import sys
import time
from contextlib import ExitStack, contextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import (
    DataLoaderConfiguration,
    InitProcessGroupKwargs,
    ProjectConfiguration,
    set_seed,
)
from safetensors.torch import load_model
from torch import Tensor

from projects.bip3d_grounding.experiments.flagrope import (
    metrics as pilot_metrics,
)
from projects.bip3d_grounding.experiments.flagrope._tracking import (
    CAMERA_CAUSAL_WANDB_GROUP,
    CAMERA_PROPOSAL_SCALEUP_WANDB_GROUP,
    CAMERA_QUALIFICATION_WANDB_GROUP,
    CAMERA_SCALEUP_WANDB_GROUP,
    FACTORIAL_WANDB_GROUP,
    MECHANISM_WANDB_GROUP,
    initialize_wandb,
    wandb_identity,
)
from projects.bip3d_grounding.experiments.flagrope.configs.factorial import (
    FACTORIAL_ARMS,
    SCALEUP_CORE_ARMS,
    build_dataset as build_factorial_dataset,
    build_model as build_factorial_model,
    build_optimizer as build_factorial_optimizer,
    resolve_factorial_config,
)
from projects.bip3d_grounding.experiments.flagrope.preflight import preflight
from projects.bip3d_grounding.experiments.flagrope.prepare_panel import (
    MANIFEST_PATH,
    _load_manifest,
)
from projects.bip3d_grounding.experiments.flagrope.provenance import (
    canonical_sha256,
    file_sha256,
    load_toml,
    tree_sha256,
)
from projects.bip3d_grounding.plugins.flagrope.camera import (
    CameraFlagRoPEFusion,
    temporary_camera_geometry_strength,
)
from projects.bip3d_grounding.plugins.flagrope.proposal import (
    ProposalFlagRoPEAttention,
    temporary_proposal_geometry_assignments,
    temporary_proposal_geometry_strengths,
)
from projects.bip3d_grounding.train import MyBatchProcessor
from robo_orchard_lab.dataset.collates import collate_batch_dict
from robo_orchard_lab.dataset.embodiedscan.metrics import DetMetric
from robo_orchard_lab.pipeline import SimpleTrainer
from robo_orchard_lab.pipeline.hooks import (
    LossTrackerConfig,
    SaveModelConfig,
    StatsMonitorConfig,
)
from robo_orchard_lab.utils import log_basic_config

__all__ = ["build_launch_spec", "main"]

CONFIG_MODULES = {
    "camera_off": (
        "projects.bip3d_grounding.experiments.flagrope.configs.camera_off"
    ),
    "baseline": (
        "projects.bip3d_grounding.experiments.flagrope.configs.baseline_panel"
    ),
    "proposal_flagrope": (
        "projects.bip3d_grounding.experiments.flagrope.configs.proposal_panel"
    ),
    "proposal_flagrope_pose_cf": (
        "projects.bip3d_grounding.experiments.flagrope.configs."
        "proposal_pose_cf_panel"
    ),
    "mechanism_baseline": (
        "projects.bip3d_grounding.experiments.flagrope.configs."
        "mechanism_baseline"
    ),
    "proposal_all_layers": (
        "projects.bip3d_grounding.experiments.flagrope.configs."
        "proposal_all_layers"
    ),
    "proposal_first_layer": (
        "projects.bip3d_grounding.experiments.flagrope.configs."
        "proposal_first_layer"
    ),
    "camera_plain": (
        "projects.bip3d_grounding.experiments.flagrope.configs.camera_plain"
    ),
    "camera_ray": (
        "projects.bip3d_grounding.experiments.flagrope.configs.camera_ray"
    ),
    "camera_off_scale": (
        "projects.bip3d_grounding.experiments.flagrope.configs."
        "camera_off_scale"
    ),
    "camera_plain_gate05": (
        "projects.bip3d_grounding.experiments.flagrope.configs."
        "camera_plain_gate05"
    ),
    "camera_ray_gate05_lowfreq": (
        "projects.bip3d_grounding.experiments.flagrope.configs."
        "camera_ray_gate05_lowfreq"
    ),
}

CAMERA_CAUSAL_ARMS = frozenset({"camera_off", "camera_plain", "camera_ray"})
CAMERA_QUALIFICATION_ARMS = frozenset(
    {"camera_plain_gate05", "camera_ray_gate05_lowfreq"}
)
CAMERA_SCALEUP_ARMS = frozenset(
    {
        "camera_off_scale",
        "camera_plain_gate05",
        "camera_ray_gate05_lowfreq",
    }
)
ALL_CAMERA_ARMS = CAMERA_CAUSAL_ARMS | CAMERA_SCALEUP_ARMS
RNG_PROTOCOL_VERSION = "camera-causal-v1-post-load-reseed-explicit-loader"
SCALEUP_RNG_PROTOCOL_VERSION = (
    "camera-scaleup-v1-random-views-isolated-evaluation"
)
FACTORIAL_RNG_PROTOCOL_VERSION = (
    "camera-proposal-factorial-v1-independent-strengths-assignment-controls"
)
CAMERA_PROPOSAL_SCALEUP_RNG_PROTOCOL_VERSION = (
    "camera-proposal-scaleup-v1-random-views-isolated-evaluation-controls"
)


def _factorial_intervention_conditions(
    arm: str,
) -> tuple[dict[str, float], ...]:
    """Return the predeclared same-checkpoint conditions for a key arm."""

    if arm == "camera_ray__proposal_off":
        values = ((camera, 0.0, 0.0) for camera in (0.0, 1.0))
    elif arm == "camera_off__proposal_dual":
        values = (
            (0.0, ray, point) for ray in (0.0, 1.0) for point in (0.0, 1.0)
        )
    elif arm == "camera_ray__proposal_dual":
        values = (
            (camera, ray, point)
            for camera in (0.0, 1.0)
            for ray in (0.0, 1.0)
            for point in (0.0, 1.0)
        )
    else:
        return ()
    return tuple(
        {
            "camera_strength": camera,
            "proposal_ray_strength": ray,
            "proposal_point_strength": point,
        }
        for camera, ray, point in values
    )


def _factorial_condition_key(condition: Mapping[str, float]) -> str:
    return (
        "camera{camera_strength:.0f}_ray{proposal_ray_strength:.0f}_"
        "point{proposal_point_strength:.0f}"
    ).format(**condition)


def _factorial_alignment_conditions(arm: str) -> tuple[dict[str, Any], ...]:
    """Return token-to-geometry assignment controls for the combined arm."""

    if arm != "camera_ray__proposal_dual":
        return ()
    return (
        {"key": "identity", "ray_seed": None, "point_seed": None},
        {
            "key": "ray_assignment_shuffle",
            "ray_seed": 1729,
            "point_seed": None,
        },
        {
            "key": "point_assignment_shuffle",
            "ray_seed": None,
            "point_seed": 3253,
        },
        {
            "key": "ray_point_assignment_shuffle",
            "ray_seed": 1729,
            "point_seed": 3253,
        },
    )


def _scaleup_intervention_conditions(
    arm: str,
) -> tuple[dict[str, float], ...]:
    """Return final strength controls for the two scale-up ray arms."""

    if arm == "camera_ray__proposal_off":
        values = ((camera, 0.0, 0.0) for camera in (0.0, 1.0))
    elif arm == "camera_ray__proposal_ray":
        values = (
            (camera, ray, 0.0) for camera in (0.0, 1.0) for ray in (0.0, 1.0)
        )
    else:
        return ()
    return tuple(
        {
            "camera_strength": camera,
            "proposal_ray_strength": ray,
            "proposal_point_strength": point,
        }
        for camera, ray, point in values
    )


def _scaleup_alignment_conditions(arm: str) -> tuple[dict[str, Any], ...]:
    """Return proposal-ray assignment controls for the combined candidate."""

    if arm != "camera_ray__proposal_ray":
        return ()
    return (
        {"key": "identity", "ray_seed": None, "point_seed": None},
        {
            "key": "ray_assignment_shuffle",
            "ray_seed": 1729,
            "point_seed": None,
        },
    )


@contextmanager
def _isolated_evaluation_rng(seed: int):
    """Make evaluation repeatable without advancing the training RNG stream."""

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = (
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    )
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states:
            torch.cuda.set_rng_state_all(cuda_states)


def _configure_runtime(environment: Mapping[str, str]) -> dict[str, str]:
    """Configure managed paths for JIT build tools and extension output."""

    resolved = dict(environment)
    python_bin = str(Path(sys.executable).resolve().parent)
    path_entries = resolved.get("PATH", "").split(os.pathsep)
    resolved["PATH"] = os.pathsep.join(
        [python_bin, *(entry for entry in path_entries if entry != python_bin)]
    )
    torch_home = Path(resolved["TORCH_HOME"])
    if not resolved.get("TORCH_EXTENSIONS_DIR"):
        resolved["TORCH_EXTENSIONS_DIR"] = str(torch_home / "extensions")
    os.environ.update(
        {
            "PATH": resolved["PATH"],
            "TORCH_EXTENSIONS_DIR": resolved["TORCH_EXTENSIONS_DIR"],
        }
    )
    return resolved


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    return value


def _load_config(arm: str) -> tuple[dict[str, Any], Any, Any, Any]:
    import importlib

    if arm in FACTORIAL_ARMS:
        return (
            resolve_factorial_config(arm),
            build_factorial_model,
            build_factorial_dataset,
            build_factorial_optimizer,
        )
    module = importlib.import_module(CONFIG_MODULES[arm])
    return (
        copy.deepcopy(module.config),
        module.build_model,
        module.build_dataset,
        module.build_optimizer,
    )


def _protocol(config: Mapping[str, Any], *, panel_id: str) -> dict[str, Any]:
    return {
        "experiment_suite": config.get("experiment_suite", "pilot"),
        "rng_protocol_version": config.get("rng_protocol_version"),
        "panel": panel_id,
        "max_step": config["max_step"],
        "batch_size": config["batch_size"],
        "train_views": config["train_num_views"],
        "val_views": config["val_num_views"],
        "precision": "fp32",
        "optimizer": "AdamW",
        "learning_rates": {
            "backbone": config["lr"] * 0.1,
            "text_encoder": config["lr"] * 0.05,
            "other": config["lr"],
        },
        "weight_decay": config["weight_decay"],
        "lr_scheduler": config["lr_scheduler"],
        "grad_clip_norm": 10.0,
        "eval_steps": list(config["eval_steps"]),
        "geometry_strengths": list(config.get("geometry_strengths", ())),
        "geometry_eval_steps": list(
            config.get("geometry_eval_steps", config["eval_steps"])
        ),
        "prediction_steps": list(config.get("prediction_steps", ())),
        "final_noise_conditions": config["final_noise_conditions"],
    }


def _arm_config(config: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "experiment_arm": config["experiment_arm"],
        "decoder_overrides": config["decoder_overrides"],
        "factorial_interventions": list(
            config.get("factorial_interventions", ())
        ),
        "factorial_alignment_controls": list(
            config.get("factorial_alignment_controls", ())
        ),
    }


MECHANISM_ARMS = frozenset(
    {
        "mechanism_baseline",
        "proposal_all_layers",
        "proposal_first_layer",
        "camera_plain",
        "camera_ray",
        "camera_plain_gate05",
        "camera_ray_gate05_lowfreq",
    }
)


def _allowed_checkpoint_missing_keys(arm: str) -> tuple[str, ...]:
    if arm in ALL_CAMERA_ARMS or arm in FACTORIAL_ARMS:
        return tuple(
            f"decoder.layers.*.camera_flagrope.{parameter}"
            for parameter in (
                "gate",
                "qkv.weight",
                "qkv.bias",
                "output_proj.weight",
                "output_proj.bias",
            )
        )
    return ()


def _managed_source(artifact_dir: Path) -> dict[str, Any]:
    manifest = load_toml(artifact_dir / "run.toml")
    if manifest.get("owner") != "robo-orchard-lab":
        raise RuntimeError(
            "BIP3D pilot requires a robo-orchard-lab managed run"
        )
    if manifest.get("run_id") != artifact_dir.name:
        raise RuntimeError("managed run ID does not match artifact directory")
    git = manifest.get("git", {})
    comparison = manifest.get("comparison", {})
    if comparison.get("robo_orchard_lab_commit") != git.get("commit"):
        raise RuntimeError("managed run source commit evidence does not match")
    return {
        "managed_run_id": manifest["run_id"],
        "source_commit": git["commit"],
        "source_dirty": git["dirty"],
    }


def build_launch_spec(
    arm: str,
    seed: int,
    *,
    smoke: bool,
    environment: Mapping[str, str],
    suite: str = "mechanism",
    manifest_path: Path = MANIFEST_PATH,
) -> dict[str, Any]:
    """Resolve config, provenance, output paths, and W&B identity."""

    if suite not in {
        "mechanism",
        "camera_causal",
        "camera_qualification",
        "camera_scaleup",
        "camera_proposal_scaleup",
        "factorial",
        "pilot",
    }:
        raise ValueError(f"unknown experiment suite: {suite}")
    if suite == "mechanism" and arm in MECHANISM_ARMS and seed != 0:
        raise ValueError("mechanism screen requires seed 0")
    if suite == "factorial" and arm not in FACTORIAL_ARMS:
        raise ValueError("factorial suite requires a factorial arm")
    if suite == "factorial" and seed != 0:
        raise ValueError("factorial screen requires seed 0")
    if suite == "camera_proposal_scaleup" and arm not in SCALEUP_CORE_ARMS:
        raise ValueError(
            "camera/proposal scale-up requires one of the four core arms"
        )
    if suite == "camera_proposal_scaleup" and seed != 0:
        raise ValueError("camera/proposal scale-up requires seed 0")
    if suite == "camera_causal" and arm not in CAMERA_CAUSAL_ARMS:
        raise ValueError("camera causal suite requires a camera arm")
    if (
        suite == "camera_qualification"
        and arm not in CAMERA_QUALIFICATION_ARMS
    ):
        raise ValueError("camera qualification requires a qualification arm")
    if suite == "camera_qualification" and seed != 0:
        raise ValueError("camera qualification requires seed 0")
    if suite == "camera_scaleup" and arm not in CAMERA_SCALEUP_ARMS:
        raise ValueError("camera scale-up requires a scale-up arm")
    if arm == "camera_off" and suite != "camera_causal":
        raise ValueError("camera_off is reserved for the camera causal suite")
    manifest_path = manifest_path.resolve()
    manifest = _load_manifest(manifest_path)
    if (
        suite == "camera_proposal_scaleup"
        and manifest["panel_id"] != "scannet60-v1"
    ):
        raise ValueError("camera/proposal scale-up requires scannet60-v1")
    readiness = preflight(
        environment,
        require_runtime_paths=True,
        manifest_path=manifest_path,
    )
    if readiness["status"] != "ready":
        raise RuntimeError(
            "BIP3D ScanNet subset preflight failed: "
            + json.dumps(readiness["checks"], sort_keys=True)
        )
    config, _, _, _ = _load_config(arm)
    config.update(
        seed=seed,
        experiment_suite=suite,
        pose_noise_seed=1234,
        data_root=environment["EMBODIEDSCAN_ROOT"],
        checkpoint=environment["BIP3D_PRETRAINED_CHECKPOINT"],
        bert_checkpoint=environment["BIP3D_BERT_CHECKPOINT"],
        anchor_file=environment["BIP3D_ANCHOR_FILE"],
    )
    if suite == "camera_causal":
        config.update(
            eval_steps=(0, 25, 50, 75, 100, 125, 150, 175, 200),
            geometry_strengths=(0.0, 0.25, 0.5, 1.0),
            geometry_eval_steps=(0, 25, 50, 75, 100, 125, 150, 175, 200),
            prediction_steps=(200,),
            rng_protocol_version=RNG_PROTOCOL_VERSION,
        )
    elif suite == "camera_qualification":
        config.update(
            eval_steps=(0, 50, 100, 200),
            geometry_strengths=(0.0, 1.0),
            geometry_eval_steps=(0, 50, 100, 200),
            prediction_steps=(200,),
            rng_protocol_version=SCALEUP_RNG_PROTOCOL_VERSION,
        )
    elif suite == "camera_scaleup":
        config.update(
            train_ann_file=manifest["annotations"]["train"]["output"],
            val_ann_file=manifest["annotations"]["val"]["output"],
            train_sample_mode="random",
            max_step=2400,
            eval_steps=(0, 1200, 2400),
            geometry_strengths=(0.0, 1.0),
            geometry_eval_steps=(2400,),
            prediction_steps=(2400,),
            rng_protocol_version=SCALEUP_RNG_PROTOCOL_VERSION,
        )
    elif suite == "factorial":
        config.update(
            prediction_steps=(200,),
            rng_protocol_version=FACTORIAL_RNG_PROTOCOL_VERSION,
            factorial_interventions=_factorial_intervention_conditions(arm),
            factorial_alignment_controls=_factorial_alignment_conditions(arm),
        )
    elif suite == "camera_proposal_scaleup":
        config.update(
            train_ann_file=manifest["annotations"]["train"]["output"],
            val_ann_file=manifest["annotations"]["val"]["output"],
            train_sample_mode="random",
            max_step=2400,
            eval_steps=(0, 1200, 2400),
            geometry_strengths=(),
            geometry_eval_steps=(2400,),
            prediction_steps=(2400,),
            rng_protocol_version=(
                CAMERA_PROPOSAL_SCALEUP_RNG_PROTOCOL_VERSION
            ),
            factorial_interventions=_scaleup_intervention_conditions(arm),
            factorial_alignment_controls=_scaleup_alignment_conditions(arm),
        )
    if smoke:
        config.update(
            train_ann_file=manifest["annotations"]["train"]["smoke_output"],
            val_ann_file=manifest["annotations"]["val"]["smoke_output"],
            train_num_views=1,
            max_num_views=1,
            val_num_views=1,
            val_max_num_views=1,
            max_step=1,
            eval_steps=(0, 1),
            final_noise_conditions={},
            geometry_eval_steps=(0, 1),
            prediction_steps=(1,),
        )
    artifact_dir = Path(environment["WORKSPACE_ARTIFACT_DIR"])
    checkpoint_path = Path(environment["BIP3D_PRETRAINED_CHECKPOINT"])
    bert_path = Path(environment["BIP3D_BERT_CHECKPOINT"])
    anchor_path = Path(environment["BIP3D_ANCHOR_FILE"])
    source = _managed_source(artifact_dir)
    shared_protocol = _protocol(config, panel_id=manifest["panel_id"])
    arm_config = _arm_config(config)
    return {
        **source,
        "arm": arm,
        "seed": seed,
        "mode": (
            "smoke"
            if smoke
            else "formal"
            if suite
            in {
                "camera_qualification",
                "camera_scaleup",
                "factorial",
                "camera_proposal_scaleup",
            }
            else "pilot"
        ),
        "config": config,
        "shared_protocol": shared_protocol,
        "shared_protocol_sha256": canonical_sha256(
            _json_safe(shared_protocol)
        ),
        "arm_config": arm_config,
        "arm_config_sha256": canonical_sha256(_json_safe(arm_config)),
        "resolved_config_sha256": canonical_sha256(_json_safe(config)),
        "panel_id": manifest["panel_id"],
        "manifest_path": str(manifest_path),
        "panel_manifest_sha256": file_sha256(manifest_path),
        "panel_fingerprint_sha256": readiness["panel"][
            "panel_fingerprint_sha256"
        ],
        "detector_checkpoint_sha256": file_sha256(checkpoint_path),
        "bert_checkpoint_sha256": tree_sha256(bert_path),
        "anchor_file_sha256": file_sha256(anchor_path),
        "artifact_dir": str(artifact_dir),
        "wandb": wandb_identity(
            environment,
            arm,
            seed,
            group=(
                CAMERA_CAUSAL_WANDB_GROUP
                if suite == "camera_causal"
                else CAMERA_QUALIFICATION_WANDB_GROUP
                if suite == "camera_qualification"
                else CAMERA_SCALEUP_WANDB_GROUP
                if suite == "camera_scaleup"
                else FACTORIAL_WANDB_GROUP
                if suite == "factorial"
                else CAMERA_PROPOSAL_SCALEUP_WANDB_GROUP
                if suite == "camera_proposal_scaleup"
                else MECHANISM_WANDB_GROUP
                if arm in MECHANISM_ARMS
                else None
            )
            or "bip3d-scannet6-flagrope-pilot-v2",
            tags=(
                [
                    "bip3d",
                    manifest["panel_id"],
                    (
                        "camera-geometry-causal"
                        if suite == "camera_causal"
                        else "camera-mechanism-qualification"
                        if suite == "camera_qualification"
                        else "camera-scaleup"
                        if suite == "camera_scaleup"
                        else "camera-proposal-factorial"
                        if suite == "factorial"
                        else "camera-proposal-scaleup"
                        if suite == "camera_proposal_scaleup"
                        else "mechanism-screen"
                    ),
                    "fp32",
                    arm,
                    f"seed-{seed}",
                ]
                if arm in MECHANISM_ARMS
                or suite
                in {
                    "camera_causal",
                    "camera_qualification",
                    "camera_scaleup",
                    "factorial",
                    "camera_proposal_scaleup",
                }
                else None
            ),
        ),
        "allowed_checkpoint_missing_keys": _allowed_checkpoint_missing_keys(
            arm
        ),
    }


def _make_dataloader(dataset, *, shuffle: bool, seed: int = 0):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=shuffle,
        collate_fn=collate_batch_dict,
        persistent_workers=False,
        generator=generator,
    )


def _camera_parameter_digest(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for module_name, module in model.named_modules():
        if not isinstance(module, CameraFlagRoPEFusion):
            continue
        for parameter_name, parameter in module.named_parameters():
            digest.update(f"{module_name}.{parameter_name}".encode("utf-8"))
            digest.update(
                parameter.detach().cpu().contiguous().numpy().tobytes()
            )
    return digest.hexdigest()


def _camera_diagnostics(model: torch.nn.Module) -> list[dict[str, Any]]:
    rows = []
    for module_name, module in model.named_modules():
        if not isinstance(module, CameraFlagRoPEFusion):
            continue
        diagnostics = module.last_diagnostics or {}
        row = {
            "module": module_name,
            "gate": float(module.gate.detach().tanh()),
            "geometry_strength": module.geometry_strength,
            "gradient_norms": dict(module.last_gradient_norms),
        }
        for key in (
            "attention_entropy",
            "update_norm",
            "summary_norm",
            "valid_camera_count_mean",
            "valid_camera_count_max",
            "multi_camera_query_fraction",
        ):
            if key in diagnostics:
                row[key] = diagnostics[key]
        if "rays" in diagnostics and module.num_ray_heads:
            phase = torch.einsum(
                "...d,kd->...k",
                diagnostics["rays"],
                module.ray_axes.to(diagnostics["rays"]),
            ).abs()
            phase = phase.float().flatten()
            row.update(
                {
                    "ray_phase_mean_abs": float(phase.mean()),
                    "ray_phase_p50_abs": float(torch.quantile(phase, 0.50)),
                    "ray_phase_p95_abs": float(torch.quantile(phase, 0.95)),
                    "ray_phase_p99_abs": float(torch.quantile(phase, 0.99)),
                    "ray_phase_max_abs": float(phase.max()),
                }
            )
        update_norm = row.get("update_norm")
        summary_norm = row.get("summary_norm")
        if update_norm is not None and summary_norm:
            row["effective_residual_ratio"] = (
                abs(row["gate"]) * update_norm / summary_norm
            )
        rows.append(row)
    return rows


def _camera_attention_snapshots(
    model: torch.nn.Module,
) -> dict[str, Tensor]:
    snapshots = {}
    for module_name, module in model.named_modules():
        if not isinstance(module, CameraFlagRoPEFusion):
            continue
        probabilities = (module.last_diagnostics or {}).get(
            "attention_probabilities"
        )
        if probabilities is not None:
            snapshots[module_name] = probabilities.detach().float().cpu()
    return snapshots


def _phase_coverage(
    geometry: Tensor, axes: Tensor, *, prefix: str
) -> dict[str, float]:
    phase = torch.einsum("...d,kd->...k", geometry, axes.to(geometry)).float()
    absolute = phase.abs().flatten()
    return {
        f"{prefix}_phase_mean_abs": float(absolute.mean()),
        f"{prefix}_phase_p50_abs": float(torch.quantile(absolute, 0.50)),
        f"{prefix}_phase_p95_abs": float(torch.quantile(absolute, 0.95)),
        f"{prefix}_phase_p99_abs": float(torch.quantile(absolute, 0.99)),
        f"{prefix}_phase_max_abs": float(absolute.max()),
        f"{prefix}_phase_token_std_mean": float(
            phase.std(dim=-2, unbiased=False).mean()
        ),
    }


def _proposal_diagnostics(model: torch.nn.Module) -> list[dict[str, Any]]:
    """Summarize proposal phase coverage and token non-degeneracy."""

    rows = []
    for module_name, module in model.named_modules():
        if not isinstance(module, ProposalFlagRoPEAttention):
            continue
        diagnostics = module.last_diagnostics or {}
        row = {
            "module": module_name,
            "ray_strength": module.ray_strength,
            "point_strength": module.point_strength,
            "ray_assignment_seed": module.ray_assignment_seed,
            "point_assignment_seed": module.point_assignment_seed,
        }
        if "attention_entropy" in diagnostics:
            row["attention_entropy"] = diagnostics["attention_entropy"]
        if "rays" in diagnostics and module.num_ray_heads:
            row.update(
                _phase_coverage(
                    diagnostics["rays"], module.ray_axes, prefix="ray"
                )
            )
        if "points" in diagnostics and module.num_point_heads:
            points = diagnostics["points"].float()
            row.update(
                _phase_coverage(
                    diagnostics["points"], module.point_axes, prefix="point"
                )
            )
            row["point_token_std_mean"] = float(
                points.std(dim=-2, unbiased=False).mean()
            )
        anchors = diagnostics.get("anchors")
        if anchors is not None:
            row["anchor_token_std_mean"] = float(
                anchors.float().std(dim=1, unbiased=False).mean()
            )
        for channel in ("ray", "point"):
            assignment = diagnostics.get(f"{channel}_assignment")
            if assignment is not None:
                identity = torch.arange(
                    assignment.numel(), device=assignment.device
                )
                row[f"{channel}_assignment_fixed_fraction"] = float(
                    (assignment == identity).float().mean()
                )
        rows.append(row)
    return rows


def _proposal_attention_snapshots(
    model: torch.nn.Module,
) -> dict[str, Tensor]:
    snapshots = {}
    for module_name, module in model.named_modules():
        if not isinstance(module, ProposalFlagRoPEAttention):
            continue
        probabilities = (module.last_diagnostics or {}).get(
            "attention_probabilities"
        )
        if probabilities is not None:
            snapshots[module_name] = probabilities.detach().float().cpu()
    return snapshots


def _attention_comparison(
    reference: list[dict[str, Tensor]],
    target: list[dict[str, Tensor]],
    *,
    top1_axis_name: str = "camera",
) -> dict[str, Any]:
    if len(reference) != len(target):
        raise RuntimeError("geometry evaluations produced different batches")
    totals: dict[str, dict[str, float]] = {}
    for reference_batch, target_batch in zip(reference, target, strict=True):
        if reference_batch.keys() != target_batch.keys():
            raise RuntimeError(
                "geometry evaluations produced different layers"
            )
        for module_name in reference_batch:
            first = reference_batch[module_name]
            second = target_batch[module_name]
            if first.shape != second.shape:
                raise RuntimeError("geometry attention shapes do not match")
            eps = torch.finfo(first.dtype).tiny
            first = first.clamp_min(eps)
            second = second.clamp_min(eps)
            symmetric_kl = 0.5 * (
                (first * (first.log() - second.log())).sum(dim=-1)
                + (second * (second.log() - first.log())).sum(dim=-1)
            )
            row = totals.setdefault(
                module_name,
                {
                    "kl_sum": 0.0,
                    "distribution_count": 0.0,
                    "absolute_sum": 0.0,
                    "element_count": 0.0,
                    "top1_flips": 0.0,
                },
            )
            row["kl_sum"] += float(symmetric_kl.sum())
            row["distribution_count"] += symmetric_kl.numel()
            row["absolute_sum"] += float((first - second).abs().sum())
            row["element_count"] += first.numel()
            row["top1_flips"] += float(
                (first.argmax(dim=-1) != second.argmax(dim=-1)).sum()
            )
    by_module = {}
    for module_name, row in totals.items():
        by_module[module_name] = {
            "symmetric_kl": row["kl_sum"] / row["distribution_count"],
            "mean_absolute_probability_change": (
                row["absolute_sum"] / row["element_count"]
            ),
            f"top1_{top1_axis_name}_flip_fraction": (
                row["top1_flips"] / row["distribution_count"]
            ),
            "attention_distributions": int(row["distribution_count"]),
        }
    if not by_module:
        return {"by_module": {}}
    return {
        "by_module": by_module,
        "median_symmetric_kl": float(
            np.median([row["symmetric_kl"] for row in by_module.values()])
        ),
        "median_mean_absolute_probability_change": float(
            np.median(
                [
                    row["mean_absolute_probability_change"]
                    for row in by_module.values()
                ]
            )
        ),
        f"median_top1_{top1_axis_name}_flip_fraction": float(
            np.median(
                [
                    row[f"top1_{top1_axis_name}_flip_fraction"]
                    for row in by_module.values()
                ]
            )
        ),
    }


def _enable_camera_diagnostics(model: torch.nn.Module) -> None:
    for module in model.modules():
        fusion = getattr(module, "camera_flagrope", None)
        if isinstance(fusion, CameraFlagRoPEFusion):
            module.diagnostic_enabled = True
            fusion.diagnostic_enabled = True


def _enable_proposal_diagnostics(model: torch.nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, ProposalFlagRoPEAttention):
            module.diagnostic_enabled = True


def _has_attention_snapshots(snapshots: list[dict[str, Tensor]]) -> bool:
    return bool(snapshots) and all(bool(batch) for batch in snapshots)


def _step_eval_frequency(eval_steps, max_step: int) -> int:
    if max_step <= 1:
        return 1
    differences = tuple(
        right - left
        for left, right in zip(eval_steps, eval_steps[1:], strict=False)
    )
    if not differences or any(difference <= 0 for difference in differences):
        raise ValueError("eval_steps must be strictly increasing")
    return min(differences)


class _PanelTrainer(SimpleTrainer):
    def __init__(
        self,
        *,
        experiment_config: Mapping[str, Any],
        condition_loaders: Mapping[str, Any],
        metrics_dir: Path,
        run_payload: dict[str, Any],
        **kwargs,
    ) -> None:
        self.eval_steps = set(experiment_config["eval_steps"])
        self.metrics_dir = metrics_dir
        self.run_payload = run_payload
        self.experiment_arm = experiment_config["experiment_arm"]
        self.seed = int(experiment_config["seed"])
        self.geometry_strengths = tuple(
            experiment_config.get("geometry_strengths", ())
        )
        self.geometry_eval_steps = set(
            experiment_config.get("geometry_eval_steps", self.eval_steps)
        )
        self.prediction_steps = set(
            experiment_config.get("prediction_steps", ())
        )
        self.factorial_interventions = tuple(
            experiment_config.get("factorial_interventions", ())
        )
        self.factorial_alignment_controls = tuple(
            experiment_config.get("factorial_alignment_controls", ())
        )
        experiment_suite = experiment_config.get("experiment_suite")
        self.diagnostics_enabled = (
            bool(self.geometry_strengths)
            or experiment_suite
            in {
                "camera_qualification",
                "camera_scaleup",
                "factorial",
                "camera_proposal_scaleup",
            }
            or bool(self.factorial_interventions)
        )
        if self.diagnostics_enabled:
            _enable_camera_diagnostics(kwargs["model"])
            _enable_proposal_diagnostics(kwargs["model"])
        clean_loader = condition_loaders["clean"]
        super().__init__(
            val_dataloader=clean_loader,
            metric=DetMetric(gather_device="cpu", prefix_parts=True),
            **kwargs,
        )
        self.condition_loaders = {"clean": self.val_dataloader}
        for name, loader in condition_loaders.items():
            if name != "clean":
                self.condition_loaders[name] = self.accelerator.prepare(loader)

    @torch.no_grad()
    def _evaluate_condition(self, name: str):
        metric = DetMetric(
            gather_device="cpu",
            eval_part=("scannet",),
            prefix_parts=True,
        )
        diagnostics = []
        attention_snapshots = []
        proposal_diagnostics = []
        proposal_attention_snapshots = []
        for batch in self.condition_loaders[name]:
            model_outputs = self.model(batch)
            metric.update(batch, model_outputs)
            if self.diagnostics_enabled:
                diagnostics.extend(_camera_diagnostics(self.model))
                attention_snapshots.append(
                    _camera_attention_snapshots(self.model)
                )
                proposal_diagnostics.extend(_proposal_diagnostics(self.model))
                proposal_attention_snapshots.append(
                    _proposal_attention_snapshots(self.model)
                )
        raw_results = list(metric.results)
        values = metric.compute(accelerator=self.accelerator)
        metric.reset()
        return (
            values,
            raw_results,
            diagnostics,
            attention_snapshots,
            proposal_diagnostics,
            proposal_attention_snapshots,
        )

    @torch.no_grad()
    def eval(self):
        step = self.trainer_progress_state.global_step_id
        if step not in self.eval_steps:
            return None
        training = self.model.training
        self.model.eval()
        torch.cuda.empty_cache()
        condition_names = ["clean"]
        if step == max(self.eval_steps):
            condition_names.extend(
                name for name in self.condition_loaders if name != "clean"
            )
        evaluation = {
            "step": step,
            "conditions": {},
            "geometry_interventions": {},
            "factorial_interventions": {},
            "factorial_alignment_controls": {},
        }
        clean_results = None
        clean_cache = None
        clean_diagnostics = []
        clean_proposal_diagnostics = []
        evaluation_seed = self.seed * 100_000 + int(step)
        save_predictions = step in self.prediction_steps
        geometry_active = (
            "ray" in self.experiment_arm
            and bool(self.geometry_strengths)
            and step in self.geometry_eval_steps
        )
        attention_by_strength = {}
        results_by_strength = {}
        if geometry_active:
            for strength in self.geometry_strengths:
                with _isolated_evaluation_rng(evaluation_seed):
                    with temporary_camera_geometry_strength(
                        self.model, strength
                    ):
                        (
                            values,
                            raw_results,
                            diagnostics,
                            snapshots,
                            proposal_diagnostics,
                            _,
                        ) = self._evaluate_condition("clean")
                intervention = {
                    "metrics": _json_safe(values),
                    "camera_diagnostics": diagnostics,
                    "proposal_diagnostics": proposal_diagnostics,
                }
                if save_predictions:
                    intervention["predictions"] = _json_safe(raw_results)
                evaluation["geometry_interventions"][str(strength)] = (
                    intervention
                )
                attention_by_strength[float(strength)] = snapshots
                results_by_strength[float(strength)] = raw_results
                if strength == 1.0:
                    clean_cache = (
                        values,
                        raw_results,
                        diagnostics,
                        snapshots,
                        proposal_diagnostics,
                    )
                self.accelerator.log(
                    {
                        f"intervention/strength_{strength}/{key}": value
                        for key, value in values.items()
                        if isinstance(value, (int, float))
                        and math.isfinite(value)
                    },
                    step=step,
                )
            if 0.0 in attention_by_strength and 1.0 in attention_by_strength:
                evaluation["geometry_attention_comparison"] = (
                    _attention_comparison(
                        attention_by_strength[0.0], attention_by_strength[1.0]
                    )
                )
                if save_predictions:
                    evaluation["geometry_prediction_stability"] = (
                        pilot_metrics.prediction_stability(
                            results_by_strength[0.0], results_by_strength[1.0]
                        )
                    )
        if self.factorial_interventions and step == max(self.eval_steps):
            intervention_results = {}
            camera_attention_by_key = {}
            proposal_attention_by_key = {}
            for condition in self.factorial_interventions:
                key = _factorial_condition_key(condition)
                with _isolated_evaluation_rng(evaluation_seed):
                    with (
                        temporary_camera_geometry_strength(
                            self.model, condition["camera_strength"]
                        ),
                        temporary_proposal_geometry_strengths(
                            self.model,
                            ray_strength=condition["proposal_ray_strength"],
                            point_strength=condition[
                                "proposal_point_strength"
                            ],
                        ),
                    ):
                        (
                            values,
                            raw_results,
                            diagnostics,
                            camera_snapshots,
                            proposal_diagnostics,
                            proposal_snapshots,
                        ) = self._evaluate_condition("clean")
                intervention_results[key] = raw_results
                camera_attention_by_key[key] = camera_snapshots
                proposal_attention_by_key[key] = proposal_snapshots
                evaluation["factorial_interventions"][key] = {
                    "strengths": dict(condition),
                    "metrics": _json_safe(values),
                    "predictions": _json_safe(raw_results),
                    "camera_diagnostics": diagnostics,
                    "proposal_diagnostics": proposal_diagnostics,
                }
                self.accelerator.log(
                    {
                        f"factorial/{key}/{metric}": value
                        for metric, value in values.items()
                        if isinstance(value, (int, float))
                        and math.isfinite(value)
                    },
                    step=step,
                )
            reference_key = _factorial_condition_key(
                self.factorial_interventions[-1]
            )
            reference_results = intervention_results[reference_key]
            for key, results in intervention_results.items():
                row = evaluation["factorial_interventions"][key]
                row["stability"] = pilot_metrics.prediction_stability(
                    reference_results, results
                )
                reference_camera = camera_attention_by_key[reference_key]
                target_camera = camera_attention_by_key[key]
                if _has_attention_snapshots(
                    reference_camera
                ) and _has_attention_snapshots(target_camera):
                    row["camera_attention_vs_reference"] = (
                        _attention_comparison(reference_camera, target_camera)
                    )
                reference_proposal = proposal_attention_by_key[reference_key]
                target_proposal = proposal_attention_by_key[key]
                if _has_attention_snapshots(
                    reference_proposal
                ) and _has_attention_snapshots(target_proposal):
                    row["proposal_attention_vs_reference"] = (
                        _attention_comparison(
                            reference_proposal,
                            target_proposal,
                            top1_axis_name="proposal",
                        )
                    )
        if self.factorial_alignment_controls and step == max(self.eval_steps):
            alignment_results = {}
            alignment_attention = {}
            for control in self.factorial_alignment_controls:
                key = control["key"]
                with _isolated_evaluation_rng(evaluation_seed):
                    with temporary_proposal_geometry_assignments(
                        self.model,
                        ray_seed=control["ray_seed"],
                        point_seed=control["point_seed"],
                    ):
                        (
                            values,
                            raw_results,
                            _,
                            _,
                            proposal_diagnostics,
                            proposal_snapshots,
                        ) = self._evaluate_condition("clean")
                alignment_results[key] = raw_results
                alignment_attention[key] = proposal_snapshots
                evaluation["factorial_alignment_controls"][key] = {
                    "assignment": dict(control),
                    "metrics": _json_safe(values),
                    "predictions": _json_safe(raw_results),
                    "proposal_diagnostics": proposal_diagnostics,
                }
                self.accelerator.log(
                    {
                        f"alignment/{key}/{metric}": value
                        for metric, value in values.items()
                        if isinstance(value, (int, float))
                        and math.isfinite(value)
                    },
                    step=step,
                )
            identity_results = alignment_results["identity"]
            identity_attention = alignment_attention["identity"]
            for key, results in alignment_results.items():
                row = evaluation["factorial_alignment_controls"][key]
                row["stability"] = pilot_metrics.prediction_stability(
                    identity_results, results
                )
                target_attention = alignment_attention[key]
                if _has_attention_snapshots(
                    identity_attention
                ) and _has_attention_snapshots(target_attention):
                    row["proposal_attention_vs_identity"] = (
                        _attention_comparison(
                            identity_attention,
                            target_attention,
                            top1_axis_name="proposal",
                        )
                    )
        for name in condition_names:
            if name == "clean" and clean_cache is not None:
                (
                    values,
                    raw_results,
                    diagnostics,
                    _,
                    proposal_diagnostics,
                ) = clean_cache
            else:
                with _isolated_evaluation_rng(evaluation_seed):
                    (
                        values,
                        raw_results,
                        diagnostics,
                        _,
                        proposal_diagnostics,
                        _,
                    ) = self._evaluate_condition(name)
            if values is None:
                continue
            condition = {"metrics": _json_safe(values)}
            if save_predictions:
                condition["predictions"] = _json_safe(raw_results)
            if name == "clean":
                clean_results = raw_results
                clean_diagnostics = diagnostics
                clean_proposal_diagnostics = proposal_diagnostics
            else:
                if clean_results is None:
                    raise RuntimeError("clean evaluation must precede noise")
                condition["stability"] = pilot_metrics.prediction_stability(
                    clean_results, raw_results
                )
            evaluation["conditions"][name] = condition
            logged = {
                f"eval/{name}/{key}": value
                for key, value in values.items()
                if isinstance(value, (int, float)) and math.isfinite(value)
            }
            stability = condition.get("stability", {})
            logged.update(
                {
                    f"stability/{name}/{key}": value
                    for key, value in stability.items()
                    if isinstance(value, (int, float)) and math.isfinite(value)
                }
            )
            self.accelerator.log(logged, step=step)
        if self.diagnostics_enabled:
            evaluation["camera_diagnostics"] = clean_diagnostics
            evaluation["proposal_diagnostics"] = clean_proposal_diagnostics
            diagnostic_log = {}
            for layer_index, row in enumerate(
                evaluation["camera_diagnostics"]
            ):
                for key in (
                    "gate",
                    "attention_entropy",
                    "update_norm",
                    "summary_norm",
                    "ray_phase_mean_abs",
                    "ray_phase_p50_abs",
                    "ray_phase_p95_abs",
                    "ray_phase_p99_abs",
                    "ray_phase_max_abs",
                    "effective_residual_ratio",
                    "valid_camera_count_mean",
                    "valid_camera_count_max",
                    "multi_camera_query_fraction",
                ):
                    value = row.get(key)
                    if isinstance(value, (int, float)) and math.isfinite(
                        value
                    ):
                        diagnostic_log[f"camera/layer_{layer_index}/{key}"] = (
                            value
                        )
                for key, value in row["gradient_norms"].items():
                    diagnostic_log[
                        f"camera/layer_{layer_index}/grad_{key}"
                    ] = value
            proposal_diagnostic_keys = (
                "attention_entropy",
                "ray_phase_mean_abs",
                "ray_phase_p50_abs",
                "ray_phase_p95_abs",
                "ray_phase_p99_abs",
                "ray_phase_max_abs",
                "ray_phase_token_std_mean",
                "point_phase_mean_abs",
                "point_phase_p50_abs",
                "point_phase_p95_abs",
                "point_phase_p99_abs",
                "point_phase_max_abs",
                "point_phase_token_std_mean",
                "point_token_std_mean",
                "anchor_token_std_mean",
            )
            for layer_index, row in enumerate(
                evaluation["proposal_diagnostics"]
            ):
                for key in proposal_diagnostic_keys:
                    value = row.get(key)
                    if isinstance(value, (int, float)) and math.isfinite(
                        value
                    ):
                        diagnostic_log[
                            f"proposal/layer_{layer_index}/{key}"
                        ] = value
            self.accelerator.log(diagnostic_log, step=step)
        self.run_payload["evaluation_history"].append(evaluation)
        if step == max(self.eval_steps):
            self.run_payload["conditions"] = evaluation["conditions"]
            pilot_metrics.add_condition_summaries(self.run_payload)
        if self.accelerator.is_main_process:
            path = self.metrics_dir / f"eval_step_{step:04d}.json"
            path.write_text(
                json.dumps(evaluation, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        torch.cuda.empty_cache()
        self.model.train(training)
        return evaluation


def _condition_loaders(config, build_dataset):
    _, clean_dataset = build_dataset(config, lazy_init=True)
    loaders = {
        "clean": _make_dataloader(
            clean_dataset, shuffle=False, seed=int(config["seed"])
        )
    }
    for name, noise in config["final_noise_conditions"].items():
        noise_config = copy.deepcopy(config)
        noise_config.update(noise)
        noise_config["pose_noise_seed"] = 1234
        _, noise_dataset = build_dataset(noise_config, lazy_init=True)
        loaders[name] = _make_dataloader(
            noise_dataset, shuffle=False, seed=int(config["seed"])
        )
    return loaders


def _log_result_artifact(accelerator: Accelerator, paths: list[Path]) -> None:
    import wandb

    if not accelerator.is_main_process:
        return
    run = accelerator.get_tracker("wandb", unwrap=True)
    artifact = wandb.Artifact(f"{run.id}-metrics", type="evaluation")
    for path in paths:
        artifact.add_file(str(path), name=path.name)
    run.log_artifact(artifact)


def _compress_result_artifact(result_path: Path) -> Path:
    """Create a deterministic gzip copy for bounded W&B transfer."""

    artifact_path = result_path.with_suffix(result_path.suffix + ".gz")
    temporary_path = artifact_path.with_suffix(artifact_path.suffix + ".tmp")
    try:
        with (
            result_path.open("rb") as source,
            temporary_path.open("wb") as output,
        ):
            with gzip.GzipFile(
                filename="", mode="wb", fileobj=output, mtime=0
            ) as compressed:
                shutil.copyfileobj(source, compressed)
        os.replace(temporary_path, artifact_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return artifact_path


def _final_checkpoint_evidence(
    checkpoint_dir: Path, *, artifact_dir: Path
) -> dict[str, Any]:
    """Require one content-identical final model and record its digest."""

    model_paths = sorted(checkpoint_dir.glob("**/model.safetensors"))
    if not model_paths:
        raise RuntimeError("factorial run produced no final model checkpoint")
    digests = {file_sha256(path) for path in model_paths}
    if len(digests) != 1:
        raise RuntimeError(
            "factorial run produced conflicting final checkpoints"
        )
    return {
        "sha256": digests.pop(),
        "paths": [str(path.relative_to(artifact_dir)) for path in model_paths],
    }


def _finish_tracking(accelerator: Accelerator, *, succeeded: bool) -> None:
    """Finish W&B with a terminal code without masking an active failure."""

    if succeeded:
        accelerator.end_training()
        return
    try:
        run = accelerator.get_tracker("wandb", unwrap=True)
        run.finish(exit_code=1)
    except Exception:
        logging.exception("failed to mark the W&B run as failed")


def _run(spec: dict[str, Any], environment: Mapping[str, str]) -> None:
    artifact_dir = Path(spec["artifact_dir"])
    metrics_dir = Path(environment["WORKSPACE_METRICS_DIR"])
    logs_dir = Path(environment["WORKSPACE_LOG_DIR"])
    set_seed(spec["seed"], device_specific=False)
    accelerator = Accelerator(
        cpu=False,
        mixed_precision="no",
        log_with="wandb",
        step_scheduler_with_optimizer=False,
        project_config=ProjectConfiguration(
            project_dir=str(artifact_dir),
            logging_dir=str(logs_dir),
            automatic_checkpoint_naming=False,
        ),
        dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True),
        kwargs_handlers=[
            InitProcessGroupKwargs(timeout=timedelta(seconds=7200))
        ],
    )
    with ExitStack() as cleanup:
        if accelerator.num_processes != 1:
            raise RuntimeError(
                "BIP3D subset experiments support exactly one process"
            )
        try:
            wandb_spec = spec.get("wandb", {})
            receipt = initialize_wandb(
                accelerator,
                environment=environment,
                arm=spec["arm"],
                seed=spec["seed"],
                config=_json_safe(spec),
                group=wandb_spec.get(
                    "group", "bip3d-scannet6-flagrope-pilot-v2"
                ),
                tags=wandb_spec.get("tags"),
            )
        except BaseException:
            _finish_tracking(accelerator, succeeded=False)
            raise
        tracking_state = {"succeeded": False}
        cleanup.callback(
            lambda: _finish_tracking(
                accelerator, succeeded=tracking_state["succeeded"]
            )
        )
        resolved_config_path = artifact_dir / "resolved_config.json"
        resolved_config_path.write_text(
            json.dumps(_json_safe(spec), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        config, build_model, build_dataset, build_optimizer = _load_config(
            spec["arm"]
        )
        config.update(spec["config"])
        started = time.monotonic()
        model = build_model(config)
        missing_keys, unexpected_keys = load_model(
            model, config["checkpoint"], strict=False
        )
        allowed_missing_patterns = tuple(
            spec.get("allowed_checkpoint_missing_keys", ())
        )
        unexpected_missing = [
            key
            for key in missing_keys
            if not any(
                fnmatch.fnmatchcase(key, pattern)
                for pattern in allowed_missing_patterns
            )
        ]
        load_report = {
            "checkpoint": config["checkpoint"],
            "checkpoint_sha256": spec["detector_checkpoint_sha256"],
            "missing_keys": sorted(missing_keys),
            "allowed_missing_key_patterns": list(allowed_missing_patterns),
            "unexpected_missing_keys": sorted(unexpected_missing),
            "unexpected_keys": sorted(unexpected_keys),
        }
        load_report_path = artifact_dir / "checkpoint_load_report.json"
        load_report_path.write_text(
            json.dumps(load_report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if unexpected_missing or unexpected_keys:
            mismatch = (
                f"missing={len(unexpected_missing)}, "
                f"unexpected={len(unexpected_keys)}"
            )
            raise RuntimeError(
                "official BIP3D checkpoint is not structurally compatible: "
                + mismatch
            )

        camera_parameter_digest = _camera_parameter_digest(model)
        set_seed(spec["seed"], device_specific=False)

        train_dataset, _ = build_dataset(config, lazy_init=True)
        train_loader = _make_dataloader(
            train_dataset, shuffle=True, seed=spec["seed"]
        )
        condition_loaders = _condition_loaders(config, build_dataset)
        optimizer, scheduler = build_optimizer(config, model)
        run_payload = {
            "managed_run_id": spec["managed_run_id"],
            "source_commit": spec["source_commit"],
            "source_dirty": spec["source_dirty"],
            "arm": spec["arm"],
            "seed": spec["seed"],
            "mode": spec["mode"],
            "experiment_suite": config.get("experiment_suite", "pilot"),
            "shared_protocol_sha256": spec["shared_protocol_sha256"],
            "arm_config_sha256": spec["arm_config_sha256"],
            "resolved_config_sha256": spec["resolved_config_sha256"],
            "panel_id": spec["panel_id"],
            "panel_manifest_sha256": spec["panel_manifest_sha256"],
            "panel_fingerprint_sha256": spec["panel_fingerprint_sha256"],
            "detector_checkpoint_sha256": spec["detector_checkpoint_sha256"],
            "bert_checkpoint_sha256": spec["bert_checkpoint_sha256"],
            "anchor_file_sha256": spec["anchor_file_sha256"],
            "wandb": receipt,
            "evaluation_history": [],
            "rng_protocol_version": config.get("rng_protocol_version"),
            "train_dataloader_seed": spec["seed"],
            "camera_parameter_digest": camera_parameter_digest,
        }
        hooks = [
            StatsMonitorConfig(step_log_freq=config["step_log_freq"]),
            LossTrackerConfig(
                step_log_freq=config["step_log_freq"], log_total_loss=True
            ),
        ]
        if config.get("experiment_suite") in {
            "camera_qualification",
            "camera_scaleup",
            "factorial",
            "camera_proposal_scaleup",
        }:
            hooks.append(
                SaveModelConfig(
                    save_root=environment["WORKSPACE_CHECKPOINT_DIR"],
                    save_epoch_freq=None,
                    save_step_freq=config["max_step"],
                    save_when_loop_end=True,
                )
            )
        trainer = _PanelTrainer(
            experiment_config=config,
            condition_loaders=condition_loaders,
            metrics_dir=metrics_dir,
            run_payload=run_payload,
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            lr_scheduler=scheduler,
            accelerator=accelerator,
            grad_clip_mode="norm",
            grad_max_norm=10,
            batch_processor=MyBatchProcessor(need_backward=True),
            hooks=hooks,
            max_step=config["max_step"],
            step_eval_freq=_step_eval_frequency(
                config["eval_steps"], config["max_step"]
            ),
            lr_scheduler_step_at="step",
        )
        trainer.eval()
        trainer()
        if config.get("experiment_suite") in {
            "factorial",
            "camera_proposal_scaleup",
        }:
            run_payload["final_checkpoint"] = _final_checkpoint_evidence(
                Path(environment["WORKSPACE_CHECKPOINT_DIR"]),
                artifact_dir=artifact_dir,
            )
        run_payload["runtime_seconds"] = time.monotonic() - started
        run_payload["peak_cuda_memory_bytes"] = (
            torch.cuda.max_memory_allocated()
        )
        clean = run_payload["conditions"]["clean"]["headline"]
        accelerator.log(
            {
                "runtime/seconds": run_payload["runtime_seconds"],
                "runtime/peak_cuda_memory_bytes": run_payload[
                    "peak_cuda_memory_bytes"
                ],
            },
            step=config["max_step"],
        )
        run = accelerator.get_tracker("wandb", unwrap=True)
        run.summary.update(
            {
                "clean_ap25": clean["ap25"],
                "clean_ap50": clean["ap50"],
                "runtime_seconds": run_payload["runtime_seconds"],
                "peak_cuda_memory_bytes": run_payload[
                    "peak_cuda_memory_bytes"
                ],
                **(
                    {
                        "final_checkpoint_sha256": run_payload[
                            "final_checkpoint"
                        ]["sha256"]
                    }
                    if "final_checkpoint" in run_payload
                    else {}
                ),
            }
        )
        for condition_name, condition in run_payload["conditions"].items():
            if condition_name != "clean":
                run.summary[f"{condition_name}_ap25_retention"] = condition[
                    "ap25_retention"
                ]
        result_path = metrics_dir / "result.json"
        result_path.write_text(
            json.dumps(_json_safe(run_payload), indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        result_artifact_path = _compress_result_artifact(result_path)
        _log_result_artifact(
            accelerator,
            [
                resolved_config_path,
                load_report_path,
                result_artifact_path,
                Path(spec["manifest_path"]),
            ],
        )
        tracking_state["succeeded"] = True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--arm",
        choices=sorted(set(CONFIG_MODULES) | FACTORIAL_ARMS),
        required=True,
    )
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--suite",
        choices=(
            "mechanism",
            "camera_causal",
            "camera_qualification",
            "camera_scaleup",
            "camera_proposal_scaleup",
            "factorial",
            "pilot",
        ),
        default="mechanism",
    )
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    args = parser.parse_args(argv)
    environment = _configure_runtime(os.environ)
    spec = build_launch_spec(
        args.arm,
        args.seed,
        smoke=args.smoke,
        environment=environment,
        suite=args.suite,
        manifest_path=args.manifest,
    )
    if args.check_only:
        print(json.dumps(_json_safe(spec), sort_keys=True))
        return 0
    log_basic_config(level=logging.INFO)
    _run(spec, environment)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
