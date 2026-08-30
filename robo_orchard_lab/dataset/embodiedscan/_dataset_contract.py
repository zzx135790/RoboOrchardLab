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

"""BIP3D conversion boundary for canonical EmbodiedScan scenes."""

from __future__ import annotations
import copy
import hashlib
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from rope_contract.dataset import UnsupportedDatasetProfile
from rope_contract.dataset.migration import (
    DatasetMigrationDispatcher,
    DatasetRuntimeBinding,
    FrozenSamplePlan,
    resolve_provider_factory,
    source_snapshot_digest,
)

__all__ = ["EmbodiedScanContractAdapter"]


PROVIDER_ID = "embodiedscan-pickle-v1"
DETECTION_PROFILE_ID = "multiview-3d-detection-v1"
GROUNDING_PROFILE_ID = "multiview-3d-grounding-v1"
CONSUMER_IDS = {
    "detection": "bip3d-detection-v1",
    "grounding": "bip3d-grounding-v1",
}


def _consumer_source_digest() -> str:
    root = Path(__file__).resolve().parents[3]
    paths = (
        "projects/bip3d_grounding/config_bip3d_det.py",
        "robo_orchard_lab/dataset/embodiedscan/_dataset_contract.py",
        "robo_orchard_lab/dataset/embodiedscan/embodiedscan_det_grounding_dataset.py",
    )
    return source_snapshot_digest({path: root / path for path in paths})


class EmbodiedScanContractAdapter:
    """Convert canonical EmbodiedScan scenes into BIP3D dataset rows.

    The adapter owns workspace-binding validation and canonical-to-BIP3D
    conversion. Callers retain dataset filtering, transform execution, and
    item retry behavior. In compare mode it returns legacy values only after
    scene and grounding-row parity succeeds.

    Args:
        ann_file (str): Root-relative EmbodiedScan pickle path.
        split (str): Provider split identity used for annotation lookup.
        task (Literal["detection", "grounding"]): BIP3D dataset task.
        vg_file (str, optional): Root-relative grounding JSON path. Default is
            ``None``.
    """

    def __init__(
        self,
        *,
        ann_file: str,
        split: str,
        task: Literal["detection", "grounding"],
        vg_file: str | None = None,
    ) -> None:
        self.task = task
        try:
            expected_consumer = CONSUMER_IDS[task]
        except KeyError as exc:
            raise ValueError(
                f"unsupported BIP3D dataset task: {task}"
            ) from exc
        self.binding = DatasetRuntimeBinding.from_environment(
            expected_consumer_adapter_id=expected_consumer
        )
        expected_profile = (
            DETECTION_PROFILE_ID
            if task == "detection"
            else GROUNDING_PROFILE_ID
        )
        if self.binding.profile_id != expected_profile:
            raise ValueError(
                "BIP3D dataset task and workspace profile disagree: "
                f"expected {expected_profile}, got {self.binding.profile_id}"
            )
        if self.binding.provider_id != PROVIDER_ID:
            raise ValueError(
                "BIP3D consumer requires the declared EmbodiedScan provider"
            )
        factory = resolve_provider_factory(self.binding.provider_id)
        grounding_files = None if vg_file is None else {split: vg_file}
        self.provider = factory(
            self.binding.root,
            dataset_id=self.binding.logical_dataset_id,
            annotation_files={split: ann_file},
            grounding_files=grounding_files,
        )
        self.split = split
        self._scenes: dict[str, Any] = {}

    def list_scene_ids(self) -> tuple[str, ...]:
        """Return annotation scene IDs in their source pickle order."""

        return self.provider.list_scene_ids(split=self.split)

    def load_data_list(
        self,
        scene_ids: Sequence[str],
        *,
        classes: Sequence[str],
        load_anns: bool,
        remove_dontcare: bool,
        legacy_loader: Callable[[], list[dict[str, Any]]] | None = None,
    ) -> list[dict[str, Any]]:
        """Load selected scenes as BIP3D rows and optionally prove parity.

        Args:
            scene_ids (Sequence[str]): Frozen scene IDs in dataset order.
            classes (Sequence[str]): BIP3D class order used for label mapping.
            load_anns (bool): Whether rows include ``ann_info``.
            remove_dontcare (bool): Whether labels outside ``classes`` are
                removed.
            legacy_loader (Callable, optional): Loader used only in compare
                mode. Default is ``None``.

        Returns:
            list[dict[str, Any]]: Contract rows, or verified legacy rows in
            compare mode.

        Raises:
            ValueError: If compare mode lacks a legacy loader or scene order
                differs between the two paths.
        """

        frozen_scene_ids = tuple(scene_ids)
        contract_rows = [
            self._scene_to_row(
                self._scene(scene_id),
                classes=classes,
                load_anns=load_anns,
                remove_dontcare=remove_dontcare,
            )
            for scene_id in frozen_scene_ids
        ]
        if self.binding.mode == "contract":
            return contract_rows
        if self.binding.mode != "compare" or legacy_loader is None:
            raise ValueError(
                "BIP3D compare mode requires a legacy scene loader"
            )
        legacy_rows = legacy_loader()
        if [row["scan_id"] for row in legacy_rows] != list(frozen_scene_ids):
            raise ValueError(
                "BIP3D legacy and contract scene order differ in compare mode"
            )
        sample_ids = tuple(
            self._sample_id("scene", scene_id) for scene_id in frozen_scene_ids
        )
        plan = FrozenSamplePlan(sample_ids)
        for sample_id, legacy, contract in zip(
            sample_ids, legacy_rows, contract_rows, strict=True
        ):
            self._dispatcher(
                plan,
                legacy_loader=lambda _sample_id, row=legacy: row,
                contract_loader=lambda _sample_id, row=contract: row,
            ).load(sample_id)
        return legacy_rows

    def load_grounding_rows(
        self,
        *,
        legacy_loader: Callable[[], list[dict[str, Any]]] | None = None,
    ) -> list[dict[str, Any]]:
        """Load grounding rows in their original global JSON order.

        Raises:
            UnsupportedDatasetProfile: If the configured payload has no
                grounding records.
            ValueError: If compare mode lacks a legacy loader or row counts
                differ.
        """

        indexed_rows: list[tuple[int, str, dict[str, Any]]] = []
        for scene_id, base_scene in self._scenes.items():
            if not base_scene.frames[0].grounding:
                continue
            scene = self.provider.load_scene(
                scene_id, self.binding.profile_id, split=self.split
            )
            for annotation in scene.frames[0].grounding:
                source_index = annotation.metadata.get("source_index")
                source_record = annotation.metadata.get("source_record")
                if not isinstance(source_index, int) or not isinstance(
                    source_record, Mapping
                ):
                    raise ValueError(
                        "canonical grounding annotation lacks source identity"
                    )
                indexed_rows.append(
                    (
                        source_index,
                        scene_id,
                        copy.deepcopy(dict(source_record)),
                    )
                )
        indexed_rows.sort(key=lambda item: item[0])
        if not indexed_rows:
            raise UnsupportedDatasetProfile(
                "configured EmbodiedScan payload has no grounding rows",
                profile_id=self.binding.profile_id,
            )
        indices = [item[0] for item in indexed_rows]
        if len(indices) != len(set(indices)):
            raise ValueError(
                "canonical grounding source indices are not unique"
            )
        contract_rows = [item[2] for item in indexed_rows]
        if self.binding.mode == "contract":
            return contract_rows
        if self.binding.mode != "compare" or legacy_loader is None:
            raise ValueError(
                "BIP3D compare mode requires a legacy grounding loader"
            )
        legacy_rows = legacy_loader()
        if len(legacy_rows) != len(contract_rows):
            raise ValueError(
                "BIP3D legacy and contract grounding row counts differ"
            )
        sample_ids = tuple(
            self._sample_id("grounding", f"{scene_id}:{source_index}")
            for source_index, scene_id, _row in indexed_rows
        )
        plan = FrozenSamplePlan(sample_ids)
        for sample_id, legacy, contract in zip(
            sample_ids, legacy_rows, contract_rows, strict=True
        ):
            self._dispatcher(
                plan,
                legacy_loader=lambda _sample_id, row=legacy: row,
                contract_loader=lambda _sample_id, row=contract: row,
            ).load(sample_id)
        return legacy_rows

    def _scene(self, scene_id: str) -> Any:
        if scene_id not in self._scenes:
            # Grounding rows are joined after the base scan list is built, so
            # base scenes use the detection profile in both dataset tasks.
            self._scenes[scene_id] = self.provider.load_scene(
                scene_id, DETECTION_PROFILE_ID, split=self.split
            )
        return self._scenes[scene_id]

    def _scene_to_row(
        self,
        scene: Any,
        *,
        classes: Sequence[str],
        load_anns: bool,
        remove_dontcare: bool,
    ) -> dict[str, Any]:
        frames = scene.frames
        img_paths: list[str] = []
        depth_paths: list[str] = []
        extrinsics: list[np.ndarray] = []
        intrinsics: list[np.ndarray] = []
        for frame in frames:
            if frame.image is None:
                raise ValueError(
                    "canonical EmbodiedScan frame has no image: "
                    f"{frame.frame_id}"
                )
            depth_uri = frame.metadata.get("optional_depth_uri")
            if not isinstance(depth_uri, str):
                raise ValueError(
                    "canonical EmbodiedScan frame has no depth: "
                    f"{frame.frame_id}"
                )
            source_intrinsic = frame.metadata.get("source_cam2img")
            intrinsic = np.asarray(source_intrinsic, dtype=np.float32)
            if intrinsic.shape not in {(3, 3), (4, 4)}:
                raise ValueError(
                    "canonical EmbodiedScan source intrinsic has invalid shape"
                )
            camera_to_world = np.asarray(
                frame.camera.camera_to_world, dtype=np.float64
            ).reshape(4, 4)
            img_paths.append(str(self.provider.root / frame.image.uri))
            depth_paths.append(str(self.provider.root / depth_uri))
            intrinsics.append(intrinsic)
            extrinsics.append(
                np.linalg.inv(camera_to_world).astype(np.float32)
            )
        shared_intrinsics = scene.metadata.get("source_has_shared_cam2img")
        row: dict[str, Any] = {
            "scan_id": scene.scene_id,
            "sample_idx": scene.scene_id,
            "img_path": img_paths,
            "depth_img_path": [],
            "depth_shift": (
                4000.0 if "matterport3d" in scene.scene_id else 1000.0
            ),
            "depth_path": depth_paths,
            "intrinsic": intrinsics[0] if shared_intrinsics else intrinsics,
            "extrinsic": extrinsics,
        }
        depth_intrinsic = scene.metadata.get("source_depth_cam2img")
        row["depth_intrinsic"] = (
            np.asarray(depth_intrinsic, dtype=np.float32)
            if depth_intrinsic is not None
            else row["intrinsic"]
        )
        if load_anns:
            row["ann_info"] = self._annotation_row(
                frames,
                classes=classes,
                remove_dontcare=remove_dontcare,
            )
        return row

    @staticmethod
    def _annotation_row(
        frames: Sequence[Any],
        *,
        classes: Sequence[str],
        remove_dontcare: bool,
    ) -> dict[str, Any]:
        boxes = frames[0].boxes
        ann_info: dict[str, Any] = {
            "gt_bboxes_3d": np.zeros((len(boxes), 9), dtype=np.float32),
            "gt_labels_3d": np.zeros((len(boxes),), dtype=np.int64),
            "gt_names": [],
            "bbox_id": np.zeros((len(boxes),), dtype=np.int64) - 1,
        }
        for index, box in enumerate(boxes):
            source_bbox = box.metadata.get("source_bbox_3d")
            source_bbox_id = box.metadata.get("source_bbox_id")
            if source_bbox is None or source_bbox_id is None:
                raise ValueError(
                    "canonical EmbodiedScan box lacks source fields"
                )
            ann_info["gt_bboxes_3d"][index] = source_bbox
            try:
                label = classes.index(box.category_id)
            except ValueError:
                label = -1
            ann_info["gt_labels_3d"][index] = label
            ann_info["gt_names"].append(
                classes[label] if label >= 0 else "others"
            )
            ann_info["bbox_id"][index] = source_bbox_id

        if "visible_instance_ids" in frames[0].metadata:
            masks = []
            for frame in frames:
                visible_ids = frame.metadata.get("visible_instance_ids")
                if not isinstance(visible_ids, list):
                    raise ValueError(
                        "canonical EmbodiedScan visibility metadata is "
                        "incomplete"
                    )
                mask = np.zeros((len(boxes),), dtype=bool)
                try:
                    mask[visible_ids] = True
                except IndexError as exc:
                    raise ValueError(
                        "canonical EmbodiedScan visibility index is invalid"
                    ) from exc
                masks.append(mask)
            ann_info["visible_instance_masks"] = np.stack(masks, axis=1)

        if remove_dontcare:
            filter_mask = ann_info["gt_labels_3d"] >= 0
            for key in (
                "gt_bboxes_3d",
                "gt_labels_3d",
                "bbox_id",
                "visible_instance_masks",
            ):
                if key in ann_info:
                    ann_info[key] = ann_info[key][filter_mask]
            ann_info["gt_names"] = [
                name
                for index, name in enumerate(ann_info["gt_names"])
                if filter_mask[index]
            ]
        return ann_info

    def _dispatcher(
        self,
        plan: FrozenSamplePlan,
        *,
        legacy_loader: Callable[[str], Any],
        contract_loader: Callable[[str], Any],
    ) -> DatasetMigrationDispatcher:
        artifact_root = os.environ.get("WORKSPACE_ARTIFACT_DIR")
        if not artifact_root or not os.path.isabs(artifact_root):
            raise ValueError(
                "BIP3D compare mode requires an absolute "
                "WORKSPACE_ARTIFACT_DIR"
            )
        return DatasetMigrationDispatcher(
            mode="compare",
            plan=plan,
            legacy_loader=legacy_loader,
            contract_loader=contract_loader,
            dataset_id=self.binding.dataset_id,
            provider_id=self.binding.provider_id,
            profile_id=self.binding.profile_id,
            consumer_adapter_id=self.binding.consumer_adapter_id,
            receipt_dir=(
                Path(artifact_root)
                / "dataset-contract-receipts"
                / self.binding.consumer_adapter_id
            ),
            absolute_tolerance=1e-5,
            relative_tolerance=1e-6,
            consumer_source_digest=_consumer_source_digest(),
        )

    @staticmethod
    def _sample_id(kind: str, source_id: str) -> str:
        return hashlib.sha256(f"{kind}:{source_id}".encode()).hexdigest()
