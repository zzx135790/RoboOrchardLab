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

from __future__ import annotations
import copy
import json
import pickle
import struct
from pathlib import Path

import numpy as np
import pytest
from rope_contract.dataset import UnsupportedDatasetProfile

from robo_orchard_lab.dataset.embodiedscan._dataset_contract import (
    EmbodiedScanContractAdapter,
)
from robo_orchard_lab.dataset.embodiedscan.embodiedscan_det_grounding_dataset import (  # noqa: E501
    EmbodiedScanDetGroundingDataset,
)

IDENTITY_4X4 = np.eye(4).tolist()
CLASSES = ("chair",)


def _png(path: Path, width: int = 64, height: int = 48) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + b"\x00\x00\x00\rIHDR"
        + struct.pack(">II", width, height)
    )


def _payload(
    root: Path,
    *,
    grounding: bool = True,
    visible_instance_ids: bool = True,
) -> None:
    scenes = []
    for scene_index in range(2):
        scene_id = f"scannet/scene-{scene_index}"
        images = []
        for frame_index in range(2):
            image_uri = (
                f"scannet/posed_images/scene-{scene_index}/{frame_index}.png"
            )
            depth_uri = (
                f"scannet/posed_images/scene-{scene_index}/"
                f"{frame_index}.depth.png"
            )
            _png(root / image_uri)
            _png(root / depth_uri)
            camera_to_world = np.eye(4)
            camera_to_world[0, 3] = frame_index
            image = {
                "img_path": image_uri,
                "depth_path": depth_uri,
                "cam2global": camera_to_world,
            }
            if visible_instance_ids:
                image["visible_instance_ids"] = [0]
            images.append(image)
        scenes.append(
            {
                "sample_idx": scene_id,
                "cam2img": np.array(
                    [
                        [40, 0, 32, 0],
                        [0, 41, 24, 0],
                        [0, 0, 1, 0],
                        [0, 0, 0, 1],
                    ],
                    dtype=np.float32,
                ),
                "depth_cam2img": np.array(
                    [
                        [20, 0, 16, 0],
                        [0, 21, 12, 0],
                        [0, 0, 1, 0],
                        [0, 0, 0, 1],
                    ],
                    dtype=np.float32,
                ),
                "axis_align_matrix": np.eye(4),
                "images": images,
                "instances": [
                    {
                        "bbox_3d": [1, 2, 3, 4, 5, 6, 0, 0, 0],
                        "bbox_label_3d": 7,
                        "bbox_id": 10 + scene_index,
                    }
                ],
            }
        )
    annotation = {
        "metainfo": {"categories": {"chair": 7}},
        "data_list": scenes,
    }
    annotation_path = root / "embodiedscan" / "fixture.pkl"
    annotation_path.parent.mkdir(parents=True)
    annotation_path.write_bytes(pickle.dumps(annotation))
    if grounding:
        rows = [
            {
                "scan_id": "scannet/scene-1",
                "text": "second chair",
                "target_id": 11,
                "target": "chair",
                "distractor_ids": [],
                "tokens_positive": [[7, 12]],
            },
            {
                "scan_id": "scannet/scene-0",
                "text": "first chair",
                "target_id": 10,
                "target": "chair",
                "anchor_ids": [11],
                "tokens_positive": [[6, 11]],
            },
        ]
        (root / "embodiedscan" / "fixture_vg.json").write_text(
            json.dumps(rows), encoding="utf-8"
        )


def _environment(monkeypatch, root: Path, *, mode: str, task: str) -> None:
    profile = (
        "multiview-3d-detection-v1"
        if task == "detection"
        else "multiview-3d-grounding-v1"
    )
    consumer = (
        "bip3d-detection-v1" if task == "detection" else "bip3d-grounding-v1"
    )
    values = {
        "WORKSPACE_DATASET_ID": "embodiedscan-v1",
        "WORKSPACE_DATASET_LOGICAL_ID": "embodiedscan",
        "WORKSPACE_DATASET_ROOT": str(root.resolve()),
        "WORKSPACE_DATASET_PROVIDER_ID": "embodiedscan-pickle-v1",
        "WORKSPACE_DATASET_CONTRACT_VERSION": "1.0.0",
        "WORKSPACE_DATASET_PROFILE": profile,
        "WORKSPACE_DATASET_CONSUMER_ADAPTER": consumer,
        "WORKSPACE_DATASET_MODE": mode,
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)


def _adapter(task: str) -> EmbodiedScanContractAdapter:
    return EmbodiedScanContractAdapter(
        ann_file="embodiedscan/fixture.pkl",
        vg_file=(
            "embodiedscan/fixture_vg.json" if task == "grounding" else None
        ),
        split="test",
        task=task,
    )


def test_detection_contract_preserves_bip3d_row(monkeypatch, tmp_path):
    _payload(tmp_path)
    _environment(monkeypatch, tmp_path, mode="contract", task="detection")
    adapter = _adapter("detection")
    rows = adapter.load_data_list(
        adapter.list_scene_ids(),
        classes=CLASSES,
        load_anns=True,
        remove_dontcare=False,
        legacy_loader=lambda: pytest.fail("contract invoked legacy loader"),
    )

    assert [row["scan_id"] for row in rows] == [
        "scannet/scene-0",
        "scannet/scene-1",
    ]
    row = rows[0]
    assert row["intrinsic"].shape == (4, 4)
    assert row["depth_intrinsic"][0, 0] == 20
    assert row["extrinsic"][1][0, 3] == -1
    assert row["ann_info"]["bbox_id"].tolist() == [10]
    assert row["ann_info"]["visible_instance_masks"].tolist() == [[True, True]]


def test_detection_contract_filters_without_optional_visibility(
    monkeypatch, tmp_path
):
    _payload(tmp_path, visible_instance_ids=False)
    _environment(monkeypatch, tmp_path, mode="contract", task="detection")
    adapter = _adapter("detection")

    rows = adapter.load_data_list(
        adapter.list_scene_ids(),
        classes=CLASSES,
        load_anns=True,
        remove_dontcare=True,
    )

    assert rows[0]["ann_info"]["gt_labels_3d"].tolist() == [0]
    assert "visible_instance_masks" not in rows[0]["ann_info"]


def test_grounding_contract_restores_global_json_order(monkeypatch, tmp_path):
    _payload(tmp_path)
    _environment(monkeypatch, tmp_path, mode="contract", task="grounding")
    adapter = _adapter("grounding")
    adapter.load_data_list(
        adapter.list_scene_ids(),
        classes=CLASSES,
        load_anns=True,
        remove_dontcare=False,
    )

    rows = adapter.load_grounding_rows()
    assert [row["scan_id"] for row in rows] == [
        "scannet/scene-1",
        "scannet/scene-0",
    ]
    assert rows[0]["distractor_ids"] == []
    assert rows[1]["anchor_ids"] == [11]


def test_grounding_contract_rejects_missing_capability(monkeypatch, tmp_path):
    _payload(tmp_path, grounding=False)
    _environment(monkeypatch, tmp_path, mode="contract", task="grounding")
    adapter = EmbodiedScanContractAdapter(
        ann_file="embodiedscan/fixture.pkl",
        split="test",
        task="grounding",
    )
    adapter.load_data_list(
        adapter.list_scene_ids(),
        classes=CLASSES,
        load_anns=True,
        remove_dontcare=False,
    )

    with pytest.raises(UnsupportedDatasetProfile, match="no grounding rows"):
        adapter.load_grounding_rows()


def test_compare_publishes_scene_and_grounding_receipts(monkeypatch, tmp_path):
    _payload(tmp_path)
    _environment(monkeypatch, tmp_path, mode="contract", task="grounding")
    expected_adapter = _adapter("grounding")
    expected_scenes = expected_adapter.load_data_list(
        expected_adapter.list_scene_ids(),
        classes=CLASSES,
        load_anns=True,
        remove_dontcare=False,
    )
    expected_grounding = expected_adapter.load_grounding_rows()

    _environment(monkeypatch, tmp_path, mode="compare", task="grounding")
    artifact_dir = tmp_path / "artifacts"
    monkeypatch.setenv("WORKSPACE_ARTIFACT_DIR", str(artifact_dir.resolve()))
    adapter = _adapter("grounding")
    actual_scenes = adapter.load_data_list(
        adapter.list_scene_ids(),
        classes=CLASSES,
        load_anns=True,
        remove_dontcare=False,
        legacy_loader=lambda: copy.deepcopy(expected_scenes),
    )
    actual_grounding = adapter.load_grounding_rows(
        legacy_loader=lambda: copy.deepcopy(expected_grounding)
    )

    assert actual_scenes[0]["scan_id"] == expected_scenes[0]["scan_id"]
    assert actual_grounding == expected_grounding
    receipts = list(artifact_dir.rglob("*.json"))
    assert len(receipts) == 4
    assert all(
        json.loads(path.read_text())["status"] == "verified"
        for path in receipts
    )


def test_adapter_rejects_wrong_task_binding(monkeypatch, tmp_path):
    _payload(tmp_path)
    _environment(monkeypatch, tmp_path, mode="contract", task="detection")

    with pytest.raises(Exception, match="consumer adapter identity mismatch"):
        _adapter("grounding")


class _MarkTransform:
    def __call__(self, data):
        data["transformed"] = True
        return data


def test_dataset_legacy_mode_keeps_original_loader(monkeypatch, tmp_path):
    _payload(tmp_path)
    monkeypatch.delenv("WORKSPACE_DATASET_MODE", raising=False)

    dataset = EmbodiedScanDetGroundingDataset(
        ann_file="embodiedscan/fixture.pkl",
        data_root=str(tmp_path),
        classes=list(CLASSES),
        transforms=[_MarkTransform()],
        test_mode=True,
    )

    assert dataset.dataset_contract_adapter is None
    assert dataset[0]["transformed"] is True
    assert dataset.data_list[0]["scan_id"] == "scannet/scene-0"


def test_dataset_contract_routes_before_existing_transforms(
    monkeypatch, tmp_path
):
    _payload(tmp_path)
    _environment(monkeypatch, tmp_path, mode="contract", task="detection")

    dataset = EmbodiedScanDetGroundingDataset(
        ann_file="embodiedscan/fixture.pkl",
        data_root=str(tmp_path),
        classes=list(CLASSES),
        transforms=[_MarkTransform()],
        test_mode=True,
        split="test",
    )

    assert dataset.dataset_contract_adapter is not None
    assert dataset[0]["transformed"] is True
    assert dataset.data_list[0]["ann_info"]["bbox_id"].tolist() == [10]


def test_dataset_compare_returns_legacy_after_parity(monkeypatch, tmp_path):
    _payload(tmp_path)
    _environment(monkeypatch, tmp_path, mode="compare", task="detection")
    artifact_dir = tmp_path / "compare-artifacts"
    monkeypatch.setenv("WORKSPACE_ARTIFACT_DIR", str(artifact_dir.resolve()))

    dataset = EmbodiedScanDetGroundingDataset(
        ann_file="embodiedscan/fixture.pkl",
        data_root=str(tmp_path),
        classes=list(CLASSES),
        dataset_length=1,
        test_mode=True,
        split="test",
    )

    assert dataset.data_list[0]["scan_id"] == "scannet/scene-0"
    assert len(list(artifact_dir.rglob("*.json"))) == 1


def test_grounding_dataset_uses_canonical_rows(monkeypatch, tmp_path):
    _payload(tmp_path)
    _environment(monkeypatch, tmp_path, mode="contract", task="grounding")

    dataset = EmbodiedScanDetGroundingDataset(
        ann_file="embodiedscan/fixture.pkl",
        vg_file="embodiedscan/fixture_vg.json",
        data_root=str(tmp_path),
        classes=list(CLASSES),
        mode="grounding",
        test_mode=True,
        split="test",
    )

    assert [row["scan_id"] for row in dataset.data_list] == [
        "scannet/scene-1",
        "scannet/scene-0",
    ]
    item = dataset[0]
    assert item["scan_id"] == "scannet/scene-1"
    assert item["text"] == "second chair"
    assert item["ann_info"]["bbox_id"].tolist() == [11]
