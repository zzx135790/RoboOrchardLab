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

"""Fail-fast validation for managed BIP3D ScanNet subset runs."""

from __future__ import annotations
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping

from projects.bip3d_grounding.experiments.flagrope.prepare_panel import (
    MANIFEST_PATH,
    _load_manifest,
    validate_panel,
)

__all__ = ["preflight"]


def preflight(
    environment: Mapping[str, str] | None = None,
    *,
    require_runtime_paths: bool = True,
    manifest_path: Path = MANIFEST_PATH,
) -> dict[str, Any]:
    """Return structured readiness evidence without creating a W&B run."""

    environment = os.environ if environment is None else environment
    checks = []

    def check_path(name: str, *, directory: bool = False) -> Path | None:
        value = environment.get(name)
        path = None if not value else Path(value).expanduser().resolve()
        ready = bool(path and (path.is_dir() if directory else path.is_file()))
        checks.append(
            {
                "name": name,
                "path": None if path is None else str(path),
                "status": "ok" if ready else "missing",
            }
        )
        return path if ready else None

    dataset_root = check_path("EMBODIEDSCAN_ROOT", directory=True)
    check_path("BIP3D_PRETRAINED_CHECKPOINT")
    check_path("BIP3D_BERT_CHECKPOINT", directory=True)
    check_path("BIP3D_ANCHOR_FILE")
    if require_runtime_paths:
        for name in (
            "WORKSPACE_ARTIFACT_DIR",
            "WORKSPACE_LOG_DIR",
            "WORKSPACE_METRICS_DIR",
            "WORKSPACE_CHECKPOINT_DIR",
            "WANDB_DIR",
            "TORCH_HOME",
        ):
            check_path(name, directory=True)
    checks.append(
        {
            "name": "python:wandb",
            "path": None,
            "status": (
                "ok"
                if importlib.util.find_spec("wandb") is not None
                else "missing"
            ),
        }
    )
    ninja_path = Path(sys.executable).resolve().parent / "ninja"
    checks.append(
        {
            "name": "python:ninja",
            "path": str(ninja_path),
            "status": "ok" if ninja_path.is_file() else "missing",
        }
    )

    panel = None
    if dataset_root is not None:
        try:
            manifest = _load_manifest(manifest_path.resolve())
            panel = validate_panel(manifest, dataset_root)
        except Exception as error:
            checks.append(
                {
                    "name": f"dataset:{manifest_path.stem}",
                    "path": str(dataset_root),
                    "status": "invalid",
                    "reason": str(error),
                }
            )
        else:
            checks.append(
                {
                    "name": f"dataset:{manifest_path.stem}",
                    "path": str(dataset_root),
                    "status": "ok",
                }
            )
    missing = [check["name"] for check in checks if check["status"] != "ok"]
    return {
        "status": "ready" if not missing else "blocked",
        "checks": checks,
        "missing": missing,
        "panel": panel,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--no-runtime-paths", action="store_true")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    args = parser.parse_args()
    result = preflight(
        require_runtime_paths=not args.no_runtime_paths,
        manifest_path=args.manifest,
    )
    if args.json:
        print(json.dumps(result, sort_keys=True))
    else:
        print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "ready" else 2


if __name__ == "__main__":
    raise SystemExit(main())
