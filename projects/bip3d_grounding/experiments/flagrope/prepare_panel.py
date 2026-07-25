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

"""Prepare a manifest-pinned ScanNet subset for FlagRoPE experiments."""

from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

__all__ = ["MANIFEST_PATH", "prepare_panel", "validate_panel"]

MANIFEST_PATH = Path(__file__).parent / "manifests" / "scannet_panel_v1.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise RuntimeError("unsupported ScanNet panel manifest schema")
    panel_id = manifest.get("panel_id", "")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", panel_id):
        raise RuntimeError("invalid ScanNet subset panel_id")
    scenes = manifest.get("scenes", [])
    scene_ids = [scene["scene_id"] for scene in scenes]
    if not scene_ids or len(set(scene_ids)) != len(scene_ids):
        raise RuntimeError("ScanNet subset must contain unique scenes")
    annotations = manifest.get("annotations", {})
    if set(annotations) != {"train", "val"}:
        raise RuntimeError("ScanNet subset requires train and val annotations")
    observed_counts = {split: 0 for split in annotations}
    observed_spaces: dict[str, set[str]] = {
        split: set() for split in annotations
    }
    for scene in manifest["scenes"]:
        scene_id = scene.get("scene_id", "")
        if not re.fullmatch(r"scene\d{4}_\d{2}", scene_id):
            raise RuntimeError(f"invalid ScanNet scene id: {scene_id!r}")
        split = scene.get("split")
        if split not in annotations:
            raise RuntimeError(f"invalid split for {scene_id}: {split!r}")
        observed_counts[split] += 1
        space_id = scene_id.rsplit("_", 1)[0]
        if space_id in observed_spaces[split]:
            raise RuntimeError(
                f"duplicate ScanNet space in {split}: {space_id}"
            )
        observed_spaces[split].add(space_id)
        if not isinstance(scene.get("sens_bytes"), int) or scene[
            "sens_bytes"
        ] <= 0:
            raise RuntimeError(f"invalid .sens size for {scene_id}")
        digest = scene.get("sens_sha256", "")
        if len(digest) != 64 or any(
            character not in "0123456789abcdef" for character in digest
        ):
            raise RuntimeError(f"invalid .sens sha256 for {scene['scene_id']}")
    expected_counts = manifest.get("expected_counts")
    if expected_counts is not None and expected_counts != observed_counts:
        raise RuntimeError(
            "ScanNet subset split counts do not match expected_counts"
        )
    return manifest


def _require_environment_path(name: str, environment: dict[str, str]) -> Path:
    value = environment.get(name)
    if not value:
        raise RuntimeError(f"{name} is required")
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise RuntimeError(f"{name} is not a directory: {path}")
    return path


def _tool_path(
    manifest: dict[str, Any], workspace_root: Path, tool_name: str
) -> Path:
    tool = manifest["tools"][tool_name]
    path = (workspace_root / tool["workspace_path"]).resolve()
    if not path.is_file():
        raise RuntimeError(f"missing {tool_name}: {path}")
    observed_hash = _sha256(path)
    if observed_hash != tool["sha256"]:
        raise RuntimeError(
            f"{tool_name} hash mismatch: expected {tool['sha256']}, "
            f"observed {observed_hash}"
        )
    return path


def _download_missing_scenes(
    manifest: dict[str, Any],
    dataset_root: Path,
    downloader: Path,
) -> None:
    scannet_root = dataset_root / "scannet"
    for scene in manifest["scenes"]:
        scene_id = scene["scene_id"]
        sens_path = scannet_root / "scans" / scene_id / f"{scene_id}.sens"
        if (
            sens_path.is_file()
            and sens_path.stat().st_size == scene["sens_bytes"]
            and _sha256(sens_path) == scene["sens_sha256"]
        ):
            continue
        for attempt in range(1, 4):
            scene_root = sens_path.parent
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
                )
            except subprocess.CalledProcessError:
                if scene_root.exists():
                    for path in set(scene_root.iterdir()) - files_before:
                        if path.is_file() and path != sens_path:
                            path.unlink()
                if attempt == 3:
                    raise
            else:
                break
        observed_bytes = (
            sens_path.stat().st_size if sens_path.is_file() else None
        )
        if observed_bytes != scene["sens_bytes"]:
            raise RuntimeError(
                f"downloaded .sens size mismatch for {scene_id}: expected "
                f"{scene['sens_bytes']}, observed {observed_bytes}"
            )
        observed_hash = _sha256(sens_path)
        if observed_hash != scene["sens_sha256"]:
            raise RuntimeError(
                f"downloaded .sens hash mismatch for {scene_id}: expected "
                f"{scene['sens_sha256']}, observed {observed_hash}"
            )


def _load_converter(converter_path: Path):
    spec = importlib.util.spec_from_file_location(
        "embodiedscan_scannet_subset_converter", converter_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load converter: {converter_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _scene_frame_paths(record: dict[str, Any]) -> list[Path]:
    paths = []
    for image in record.get("images", []):
        for key in ("img_path", "depth_path"):
            value = image.get(key)
            if value:
                paths.append(Path(value))
        image_path = image.get("img_path")
        if image_path:
            paths.append(Path(image_path).with_suffix(".txt"))
    return paths


def _write_pickle_atomic(payload: dict[str, Any], output_path: Path) -> None:
    """Publish one generated annotation without exposing a partial pickle."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=output_path.parent, delete=False
        ) as handle:
            temporary_path = Path(handle.name)
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _filter_annotations(
    manifest: dict[str, Any], dataset_root: Path
) -> dict[str, dict[str, Any]]:
    reports = {}
    for split, annotation in manifest["annotations"].items():
        source_path = dataset_root / annotation["source"]
        with source_path.open("rb") as handle:
            source = pickle.load(handle)
        expected_ids = [
            f"scannet/{scene['scene_id']}"
            for scene in manifest["scenes"]
            if scene["split"] == split
        ]
        records_by_id = {
            record["sample_idx"]: record for record in source["data_list"]
        }
        missing = sorted(set(expected_ids) - set(records_by_id))
        if missing:
            raise RuntimeError(
                f"{split} annotations are missing subset scenes: {missing}"
            )
        filtered = {
            "metainfo": source["metainfo"],
            "data_list": [
                records_by_id[sample_id] for sample_id in expected_ids
            ],
        }
        smoke = {
            "metainfo": source["metainfo"],
            "data_list": filtered["data_list"][:1],
        }
        split_reports = {}
        for name, payload, output_key in (
            ("panel", filtered, "output"),
            ("smoke", smoke, "smoke_output"),
        ):
            output_path = dataset_root / annotation[output_key]
            _write_pickle_atomic(payload, output_path)
            split_reports[name] = {
                "path": str(output_path),
                "records": len(payload["data_list"]),
                "sha256": _sha256(output_path),
            }
        reports[split] = split_reports
    return reports


def validate_panel(
    manifest: dict[str, Any], dataset_root: Path
) -> dict[str, Any]:
    """Validate streams, annotations, and referenced frame files."""

    scene_reports = []
    fingerprint_files = []
    records_by_sample = {}
    for split, annotation in manifest["annotations"].items():
        output_path = dataset_root / annotation["output"]
        if not output_path.is_file():
            raise RuntimeError(f"missing filtered annotation: {output_path}")
        with output_path.open("rb") as handle:
            payload = pickle.load(handle)
        expected_ids = [
            f"scannet/{scene['scene_id']}"
            for scene in manifest["scenes"]
            if scene["split"] == split
        ]
        observed_ids = [
            record["sample_idx"] for record in payload["data_list"]
        ]
        if observed_ids != expected_ids:
            raise RuntimeError(
                f"invalid {split} subset annotation IDs: {observed_ids}"
            )
        records_by_sample.update(
            {record["sample_idx"]: record for record in payload["data_list"]}
        )
        smoke_path = dataset_root / annotation["smoke_output"]
        if not smoke_path.is_file():
            raise RuntimeError(f"missing smoke annotation: {smoke_path}")
        with smoke_path.open("rb") as handle:
            smoke_payload = pickle.load(handle)
        expected_smoke_id = next(
            f"scannet/{scene['scene_id']}"
            for scene in manifest["scenes"]
            if scene["split"] == split
        )
        observed_smoke_ids = [
            record["sample_idx"] for record in smoke_payload["data_list"]
        ]
        if observed_smoke_ids != [expected_smoke_id]:
            raise RuntimeError(
                f"invalid {split} smoke annotation IDs: {observed_smoke_ids}"
            )
        for annotation_path in (output_path, smoke_path):
            fingerprint_files.append(
                {
                    "path": annotation_path.relative_to(
                        dataset_root
                    ).as_posix(),
                    "bytes": annotation_path.stat().st_size,
                    "sha256": _sha256(annotation_path),
                }
            )

    for scene in manifest["scenes"]:
        scene_id = scene["scene_id"]
        sens_path = (
            dataset_root / "scannet" / "scans" / scene_id / f"{scene_id}.sens"
        )
        observed_bytes = (
            sens_path.stat().st_size if sens_path.is_file() else None
        )
        if observed_bytes != scene["sens_bytes"]:
            raise RuntimeError(
                f"invalid .sens size for {scene_id}: expected "
                f"{scene['sens_bytes']}, observed {observed_bytes}"
            )
        observed_hash = _sha256(sens_path)
        if observed_hash != scene["sens_sha256"]:
            raise RuntimeError(
                f"invalid .sens hash for {scene_id}: expected "
                f"{scene['sens_sha256']}, observed {observed_hash}"
            )
        sample_id = f"scannet/{scene_id}"
        record = records_by_sample.get(sample_id)
        if record is None:
            raise RuntimeError(f"filtered annotations omit {sample_id}")
        frame_paths = _scene_frame_paths(record)
        posed_root = dataset_root / "scannet" / "posed_images" / scene_id
        for intrinsic_name in ("intrinsic.txt", "depth_intrinsic.txt"):
            frame_paths.append(
                (posed_root / intrinsic_name).relative_to(dataset_root)
            )
        frame_paths = sorted(
            set(frame_paths), key=lambda path: path.as_posix()
        )
        missing_frames = [
            str(path)
            for path in frame_paths
            if not (dataset_root / path).is_file()
        ]
        if missing_frames:
            raise RuntimeError(
                f"{scene_id} has {len(missing_frames)} missing frame files; "
                f"first={missing_frames[0]}"
            )
        fingerprint_files.append(
            {
                "path": sens_path.relative_to(dataset_root).as_posix(),
                "bytes": observed_bytes,
                "sha256": observed_hash,
            }
        )
        for relative_path in frame_paths:
            frame_path = dataset_root / relative_path
            fingerprint_files.append(
                {
                    "path": relative_path.as_posix(),
                    "bytes": frame_path.stat().st_size,
                    "sha256": _sha256(frame_path),
                }
            )
        scene_reports.append(
            {
                "scene_id": scene_id,
                "split": scene["split"],
                "sens_bytes": observed_bytes,
                "sens_sha256": observed_hash,
                "annotation_images": len(record.get("images", [])),
            }
        )
    fingerprint_payload = {
        "panel_id": manifest["panel_id"],
        "scene_ids": [scene["scene_id"] for scene in manifest["scenes"]],
        "files": sorted(fingerprint_files, key=lambda item: item["path"]),
    }
    panel_fingerprint = hashlib.sha256(
        json.dumps(
            fingerprint_payload, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    return {
        "status": "ready",
        "panel_id": manifest["panel_id"],
        "panel_fingerprint_sha256": panel_fingerprint,
        "fingerprinted_files": len(fingerprint_files),
        "scenes": scene_reports,
    }


def prepare_panel(
    *,
    download: bool,
    manifest_path: Path = MANIFEST_PATH,
    environment: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Download streams, extract frames, and build panel annotations."""

    environment = dict(os.environ if environment is None else environment)
    manifest = _load_manifest(manifest_path.resolve())
    dataset_root = _require_environment_path("EMBODIEDSCAN_ROOT", environment)
    workspace_root = _require_environment_path("WORKSPACE_ROOT", environment)
    downloader = _tool_path(manifest, workspace_root, "downloader")
    converter_path = _tool_path(manifest, workspace_root, "converter")
    if download:
        _download_missing_scenes(manifest, dataset_root, downloader)

    scannet_root = dataset_root / "scannet"
    converter = _load_converter(converter_path)
    previous_cwd = Path.cwd()
    try:
        os.chdir(scannet_root)
        for scene in manifest["scenes"]:
            scene_id = scene["scene_id"]
            sens_path = scannet_root / "scans" / scene_id / f"{scene_id}.sens"
            if not sens_path.is_file():
                raise RuntimeError(
                    f"missing {sens_path}; rerun with --download"
                )
            output_root = scannet_root / "posed_images" / scene_id
            if not output_root.is_dir():
                converter.process_scene("scans", True, scene_id)
    finally:
        os.chdir(previous_cwd)

    annotation_reports = _filter_annotations(manifest, dataset_root)
    report = validate_panel(manifest, dataset_root)
    report["annotations"] = annotation_reports
    report["manifest_sha256"] = _sha256(manifest_path.resolve())
    resolved_relative = manifest.get(
        "resolved_output",
        f"embodiedscan/{manifest['panel_id']}_resolved_manifest.json",
    )
    resolved_path = dataset_root / resolved_relative
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report["resolved_manifest"] = str(resolved_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    manifest = _load_manifest(manifest_path)
    dataset_root = _require_environment_path(
        "EMBODIEDSCAN_ROOT", dict(os.environ)
    )
    result = (
        validate_panel(manifest, dataset_root)
        if args.check_only
        else prepare_panel(download=args.download, manifest_path=manifest_path)
    )
    if args.json:
        print(json.dumps(result, sort_keys=True))
    else:
        print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
