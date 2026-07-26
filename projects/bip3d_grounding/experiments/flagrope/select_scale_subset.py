# Project RoboOrchard
#
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

"""Select and lock the deterministic ScanNet60 scale-up subset."""

from __future__ import annotations
import argparse
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from projects.bip3d_grounding.experiments.flagrope.prepare_panel import (
    MANIFEST_PATH,
    _load_manifest,
    _sha256,
    _tool_path,
)

SELECTION_SEED = 20260725
PANEL_SCENES = (
    "scene0636_00",
    "scene0333_00",
    "scene0183_00",
    "scene0258_00",
    "scene0150_02",
    "scene0143_00",
)

__all__ = ["build_locked_manifest", "select_records"]


def _scene_id(record: Mapping[str, Any]) -> str:
    return str(record["sample_idx"]).split("/")[-1]


def _space_id(record: Mapping[str, Any]) -> str:
    return _scene_id(record).rsplit("_", 1)[0]


def _hash_key(split: str, record: Mapping[str, Any], seed: int) -> str:
    value = f"{seed}:{split}:{record['sample_idx']}".encode()
    return hashlib.sha256(value).hexdigest()


def _largest_remainder_counts(
    bin_counts: Mapping[tuple[int, int], int], target: int
) -> dict[tuple[int, int], int]:
    total = sum(bin_counts.values())
    exact = {key: target * count / total for key, count in bin_counts.items()}
    output = {key: int(np.floor(value)) for key, value in exact.items()}
    remaining = target - sum(output.values())
    order = sorted(
        exact,
        key=lambda key: (-(exact[key] - output[key]), key),
    )
    for key in order[:remaining]:
        output[key] += 1
    return output


def _select_split(
    records: Iterable[Mapping[str, Any]],
    *,
    split: str,
    target: int,
    include_ids: set[str],
    seed: int,
) -> list[Mapping[str, Any]]:
    scannet = [
        record
        for record in records
        if str(record["sample_idx"]).startswith("scannet/")
        and len(record.get("images", ())) >= 12
    ]
    by_id = {_scene_id(record): record for record in scannet}
    missing = sorted(include_ids - set(by_id))
    if missing:
        raise ValueError(f"included scenes are absent from {split}: {missing}")
    representatives = {}
    for record in sorted(
        scannet, key=lambda item: _hash_key(split, item, seed)
    ):
        representatives.setdefault(_space_id(record), record)
    for scene_id in include_ids:
        representatives[_space_id(by_id[scene_id])] = by_id[scene_id]
    candidates = list(representatives.values())
    if len(candidates) < target:
        raise ValueError(f"{split} has fewer than {target} unique spaces")

    view_values = np.asarray([len(row["images"]) for row in candidates])
    instance_values = np.asarray(
        [len(row.get("instances", ())) for row in candidates]
    )
    view_edges = np.quantile(view_values, (1 / 3, 2 / 3))
    instance_edges = np.quantile(instance_values, (1 / 3, 2 / 3))

    def bin_key(record: Mapping[str, Any]) -> tuple[int, int]:
        return (
            int(
                np.searchsorted(
                    view_edges, len(record["images"]), side="right"
                )
            ),
            int(
                np.searchsorted(
                    instance_edges,
                    len(record.get("instances", ())),
                    side="right",
                )
            ),
        )

    grouped: dict[tuple[int, int], list[Mapping[str, Any]]] = defaultdict(list)
    for record in candidates:
        grouped[bin_key(record)].append(record)
    for rows in grouped.values():
        rows.sort(key=lambda item: _hash_key(split, item, seed))
    quotas = _largest_remainder_counts(
        {key: len(rows) for key, rows in grouped.items()}, target
    )
    included = [by_id[scene_id] for scene_id in sorted(include_ids)]
    selected = list(included)
    selected_ids = {_scene_id(record) for record in selected}
    included_counts = Counter(bin_key(record) for record in included)
    for key in sorted(grouped):
        need = max(0, quotas[key] - included_counts[key])
        if need == 0:
            continue
        for record in grouped[key]:
            if _scene_id(record) in selected_ids:
                continue
            selected.append(record)
            selected_ids.add(_scene_id(record))
            need -= 1
            if need == 0:
                break
    if len(selected) < target:
        remaining = sorted(
            (
                record
                for record in candidates
                if _scene_id(record) not in selected_ids
            ),
            key=lambda item: _hash_key(split, item, seed),
        )
        selected.extend(remaining[: target - len(selected)])
    if len(selected) != target:
        raise RuntimeError(f"failed to select exactly {target} {split} scenes")
    return sorted(selected, key=lambda item: _hash_key(split, item, seed))


def select_records(
    train_records: Iterable[Mapping[str, Any]],
    val_records: Iterable[Mapping[str, Any]],
    *,
    train_count: int = 48,
    val_count: int = 12,
    seed: int = SELECTION_SEED,
) -> dict[str, list[Mapping[str, Any]]]:
    train_panel = set(PANEL_SCENES[:4])
    val_panel = set(PANEL_SCENES[4:])
    return {
        "train": _select_split(
            train_records,
            split="train",
            target=train_count,
            include_ids=train_panel,
            seed=seed,
        ),
        "val": _select_split(
            val_records,
            split="val",
            target=val_count,
            include_ids=val_panel,
            seed=seed,
        ),
    }


def _load_annotation(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        return pickle.load(handle)


def _download_scene(
    downloader: Path,
    scannet_root: Path,
    scene_id: str,
    *,
    max_attempts: int = 8,
    initial_backoff_seconds: float = 15.0,
    maximum_backoff_seconds: float = 120.0,
    attempt_timeout_seconds: float = 300.0,
) -> None:
    scene_root = scannet_root / "scans" / scene_id
    sens_path = scene_root / f"{scene_id}.sens"
    for attempt in range(1, max_attempts + 1):
        files_before = (
            set(scene_root.iterdir()) if scene_root.exists() else set()
        )
        try:
            subprocess.run(
                [
                    sys.executable,
                    str(downloader),
                    "-o",
                    str(scannet_root),
                    "--id",
                    scene_id,
                    "--type",
                    ".sens",
                    "--skip_existing",
                ],
                input="\n\n",
                text=True,
                check=True,
                timeout=attempt_timeout_seconds,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            if scene_root.exists():
                for path in set(scene_root.iterdir()) - files_before:
                    if path.is_file() and path != sens_path:
                        path.unlink()
            if attempt == max_attempts:
                raise
            delay = min(
                initial_backoff_seconds * 2 ** (attempt - 1),
                maximum_backoff_seconds,
            )
            print(
                f"ScanNet download failed for {scene_id} "
                f"(attempt {attempt}/{max_attempts}); retrying in {delay:g}s",
                file=sys.stderr,
            )
            time.sleep(delay)
        else:
            return


def build_locked_manifest(
    base_manifest: Mapping[str, Any],
    selected: Mapping[str, list[Mapping[str, Any]]],
    dataset_root: Path,
) -> dict[str, Any]:
    scenes = []
    for split in ("train", "val"):
        for record in selected[split]:
            scene_id = _scene_id(record)
            sens_path = (
                dataset_root
                / "scannet"
                / "scans"
                / scene_id
                / f"{scene_id}.sens"
            )
            if not sens_path.is_file():
                raise RuntimeError(f"missing selected stream: {sens_path}")
            scenes.append(
                {
                    "scene_id": scene_id,
                    "split": split,
                    "sens_bytes": sens_path.stat().st_size,
                    "sens_sha256": _sha256(sens_path),
                }
            )
    return {
        "schema_version": 1,
        "panel_id": "scannet60-v1",
        "expected_counts": {"train": 48, "val": 12},
        "selection": {
            "seed": SELECTION_SEED,
            "strata": "view-count-tertile-x-instance-count-tertile",
            "unique_space_per_split": True,
            "included_panel": "scannet6-v1",
        },
        "converter_fast_stride": base_manifest["converter_fast_stride"],
        "tools": base_manifest["tools"],
        "annotations": {
            "train": {
                "source": "embodiedscan/embodiedscan_infos_train.pkl",
                "output": (
                    "embodiedscan/embodiedscan_infos_train_scannet60.pkl"
                ),
                "smoke_output": (
                    "embodiedscan/embodiedscan_infos_train_scannet60_smoke.pkl"
                ),
            },
            "val": {
                "source": "embodiedscan/embodiedscan_infos_val.pkl",
                "output": "embodiedscan/embodiedscan_infos_val_scannet60.pkl",
                "smoke_output": (
                    "embodiedscan/embodiedscan_infos_val_scannet60_smoke.pkl"
                ),
            },
        },
        "scenes": scenes,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    workspace_root = Path(os.environ["WORKSPACE_ROOT"]).resolve()
    dataset_root = Path(os.environ["EMBODIEDSCAN_ROOT"]).resolve()
    base_manifest = _load_manifest(MANIFEST_PATH)
    selected = select_records(
        _load_annotation(
            dataset_root / base_manifest["annotations"]["train"]["source"]
        )["data_list"],
        _load_annotation(
            dataset_root / base_manifest["annotations"]["val"]["source"]
        )["data_list"],
    )
    if args.download:
        downloader = _tool_path(base_manifest, workspace_root, "downloader")
        scannet_root = dataset_root / "scannet"
        for split in ("train", "val"):
            for record in selected[split]:
                scene_id = _scene_id(record)
                sens_path = (
                    scannet_root / "scans" / scene_id / f"{scene_id}.sens"
                )
                if not sens_path.is_file():
                    _download_scene(downloader, scannet_root, scene_id)
    manifest = build_locked_manifest(base_manifest, selected, dataset_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {"output": str(args.output), "counts": manifest["expected_counts"]}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
