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

"""Boundary tests for the managed BIP3D ScanNet6 FlagRoPE pilot."""

from __future__ import annotations
import fnmatch
import gzip
import hashlib
import json
import pickle
import random
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from projects.bip3d_grounding.experiments.flagrope import (
    metrics,
    prepare_panel,
    run_pilot,
    select_scale_subset,
)
from projects.bip3d_grounding.experiments.flagrope._tracking import (
    WANDB_GROUP,
    initialize_wandb,
    wandb_identity,
)
from projects.bip3d_grounding.experiments.flagrope.configs import (
    baseline_panel,
    camera_off,
    camera_off_scale,
    camera_plain,
    camera_plain_gate05,
    camera_ray,
    camera_ray_gate05_lowfreq,
    common,
    mechanism_baseline,
    proposal_all_layers,
    proposal_first_layer,
    proposal_panel,
    proposal_pose_cf_panel,
    stage2,
)
from projects.bip3d_grounding.plugins.flagrope.deformable import (
    FlagRoPEDeformableFeatureAggregation,
)
from projects.bip3d_grounding.plugins.flagrope.proposal import (
    ProposalFlagRoPEAttention,
)
from robo_orchard_lab.dataset.embodiedscan import metrics as detection_metrics
from robo_orchard_lab.models.bip3d.grounding_decoder.bbox3d_decoder import (
    BBox3DDecoder,
)
from robo_orchard_lab.models.bip3d.grounding_decoder.context import (
    BBox3DAttentionContext,
)
from robo_orchard_lab.models.bip3d.grounding_decoder.deformable_aggregation import (  # noqa: E501
    DeformableFeatureAggregation,
)
from robo_orchard_lab.models.bip3d.grounding_decoder.instance_bank import (
    InstanceBank,
)
from robo_orchard_lab.models.layers.transformer_layers import (
    MultiheadAttention,
)


class _InstanceBank(nn.Module):
    embed_dims = 4

    def get(self, batch_size, inputs):
        return (
            torch.zeros(batch_size, 3, self.embed_dims),
            torch.zeros(batch_size, 3, 9),
        )

    def get_initial_camera_ids(self, inputs, *, device=None):
        return torch.arange(3, device=device)


class _CapturingAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.context = None

    def forward(self, query, *, decoder_context, **kwargs):
        self.context = decoder_context
        return query


class _Refine(nn.Module):
    def forward(self, instance_feature, anchor, anchor_embed, **kwargs):
        classification = instance_feature.new_zeros(
            instance_feature.shape[:2] + (1,)
        )
        return anchor, classification


class _TextAttention(nn.Module):
    def forward(self, query, **kwargs):
        return query


def test_decoder_forwards_method_neutral_attention_context():
    decoder = BBox3DDecoder.__new__(BBox3DDecoder)
    nn.Module.__init__(decoder)
    first_attention = _CapturingAttention()
    second_attention = _CapturingAttention()
    decoder.instance_bank = _InstanceBank()
    decoder.anchor_encoder = nn.Linear(9, 4, bias=False)
    decoder.sampler = None
    decoder.post_processor = nn.Identity()
    decoder.operation_order = [
        "gnn",
        "text_cross_attn",
        "refine",
        "gnn",
        "text_cross_attn",
        "refine",
    ]
    decoder.layers = nn.ModuleList(
        [
            first_attention,
            _TextAttention(),
            _Refine(),
            second_attention,
            _TextAttention(),
            _Refine(),
        ]
    )
    decoder.norm = nn.Identity()
    decoder.look_forward_twice = True
    decoder.eval()
    inputs = {"extrinsic": torch.eye(4).repeat(1, 3, 1, 1)}

    decoder(
        [torch.zeros(1, 4, 2, 2)],
        text_dict={
            "embedded": torch.zeros(1, 2, 4),
            "text_token_mask": torch.ones(1, 2, dtype=torch.bool),
        },
        inputs=inputs,
    )

    assert isinstance(first_attention.context, BBox3DAttentionContext)
    assert first_attention.context.inputs is inputs
    assert first_attention.context.anchors.shape == (1, 3, 9)
    assert first_attention.context.num_free_queries is None
    assert first_attention.context.decoder_layer_index == 0
    assert first_attention.context.point_ownership == "camera_attached"
    assert first_attention.context.initial_camera_ids.tolist() == [0, 1, 2]
    assert second_attention.context.decoder_layer_index == 1
    assert second_attention.context.point_ownership == "world_fixed"
    assert second_attention.context.initial_camera_ids.tolist() == [0, 1, 2]


def test_instance_bank_exposes_anchor_major_camera_lineage():
    bank = InstanceBank(
        num_anchor=2,
        embed_dims=4,
        anchor=[[0.0] * 9, [1.0] * 9],
        anchor_in_camera=True,
    )
    inputs = {"extrinsic": torch.eye(4).repeat(1, 3, 1, 1)}

    _, anchors = bank.get(batch_size=1, inputs=inputs)
    camera_ids = bank.get_initial_camera_ids(inputs, device=anchors.device)

    assert anchors.shape == (1, 6, 9)
    assert camera_ids.tolist() == [0, 1, 2, 0, 1, 2]


def test_proposal_plugin_preserves_upstream_attention_state_keys():
    upstream = MultiheadAttention(
        embed_dims=256, num_heads=8, batch_first=True
    )
    plugin = ProposalFlagRoPEAttention()

    assert plugin.state_dict().keys() == upstream.state_dict().keys()
    plugin.load_state_dict(upstream.state_dict(), strict=True)


def test_arm_configs_replace_only_requested_decoder_components():
    assert common.config["decoder_overrides"] == {}
    assert baseline_panel.config["decoder_overrides"] == {}
    assert proposal_panel.config["decoder_overrides"] == {
        "graph_model": proposal_panel.config["decoder_overrides"][
            "graph_model"
        ]
    }
    assert proposal_panel.config["decoder_overrides"]["graph_model"][
        "type"
    ].endswith(":ProposalFlagRoPEAttention")
    assert proposal_panel.config["decoder_overrides"]["graph_model"][
        "uncertainty_adapter"
    ] == {"type": "none"}
    assert proposal_pose_cf_panel.config["decoder_overrides"]["graph_model"][
        "uncertainty_adapter"
    ] == {"type": "analytic_pose_cf"}
    assert "deformable_model" not in proposal_panel.config["decoder_overrides"]
    assert stage2.config["decoder_overrides"]["deformable_model"][
        "type"
    ].endswith(":FlagRoPEDeformableFeatureAggregation")
    assert mechanism_baseline.config["decoder_overrides"] == {}
    assert (
        proposal_all_layers.config["experiment_arm"] == "proposal_all_layers"
    )
    for module in (proposal_all_layers, proposal_first_layer):
        graph_model = module.config["decoder_overrides"]["graph_model"]
        assert graph_model["min_wavelength"] == 0.1
        assert graph_model["max_wavelength"] == 3.0
        assert graph_model["geometry_adapter"]["scene_scale"] == 1.0
    assert proposal_first_layer.config["decoder_overrides"]["graph_model"][
        "active_decoder_layers"
    ] == (0,)
    for module in (camera_off, camera_plain, camera_ray):
        assert module.config["decoder_overrides"]["deformable_model"][
            "type"
        ].endswith(":FlagRoPEDeformableFeatureAggregation")
    assert camera_plain.config["experiment_arm"] == "camera_plain"
    assert camera_ray.config["experiment_arm"] == "camera_ray"
    assert camera_off.config["experiment_arm"] == "camera_off"
    assert (
        camera_off.config["decoder_overrides"]["deformable_model"]["flagrope"][
            "gate_trainable"
        ]
        is False
    )
    plain_flagrope = camera_plain.config["decoder_overrides"][
        "deformable_model"
    ]["flagrope"]
    ray_flagrope = camera_ray.config["decoder_overrides"]["deformable_model"][
        "flagrope"
    ]
    assert (
        plain_flagrope["num_content_heads"],
        plain_flagrope["num_ray_heads"],
    ) == (8, 0)
    assert (
        ray_flagrope["num_content_heads"],
        ray_flagrope["num_ray_heads"],
    ) == (4, 4)
    assert (
        plain_flagrope["num_point_heads"]
        == ray_flagrope["num_point_heads"]
        == 0
    )
    scale_plain = camera_plain_gate05.config["decoder_overrides"][
        "deformable_model"
    ]["flagrope"]
    scale_ray = camera_ray_gate05_lowfreq.config["decoder_overrides"][
        "deformable_model"
    ]["flagrope"]
    assert scale_plain["gate_trainable"] is False
    assert torch.tanh(torch.tensor(scale_plain["gate_init"])).item() == (
        pytest.approx(0.05)
    )
    assert scale_ray["gate_init"] == scale_plain["gate_init"]
    assert scale_ray["scene_scale"] == 10.0
    assert scale_ray["min_wavelength"] == 2.0
    assert scale_ray["max_wavelength"] == 20.0
    assert camera_off_scale.config["decoder_overrides"]["deformable_model"][
        "flagrope"
    ]["gate_init"] == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_stage2_zero_gate_matches_six_upstream_dat_layers():
    torch.manual_seed(21)
    device = torch.device("cuda")
    common_kwargs = {
        "embed_dims": 16,
        "num_groups": 4,
        "num_levels": 1,
        "num_cams": 2,
        "with_value_proj": True,
        "filter_outlier": False,
    }
    baseline_layers = nn.ModuleList()
    plugin_layers = nn.ModuleList()
    for _ in range(6):
        baseline = DeformableFeatureAggregation(**common_kwargs).to(device)
        plugin = FlagRoPEDeformableFeatureAggregation(
            **common_kwargs,
            flagrope={
                "enabled": True,
                "num_content_heads": 4,
                "num_ray_heads": 2,
                "num_point_heads": 2,
                "gate_init": 0.0,
            },
        ).to(device)
        plugin.load_state_dict(baseline.state_dict(), strict=False)
        baseline.eval()
        plugin.eval()
        baseline_layers.append(baseline)
        plugin_layers.append(plugin)

    instance = torch.randn(1, 3, 16, device=device)
    plugin_instance = instance.clone()
    anchor = torch.tensor([[[0.5, 0.5, 2.0]] * 3], device=device)
    anchor_embed = torch.randn_like(instance)
    feature = torch.randn(1, 2, 4, 16, device=device)
    baseline_features = [
        feature.clone(),
        torch.tensor([[2, 2]], device=device, dtype=torch.long),
        torch.tensor([0], device=device, dtype=torch.long),
    ]
    plugin_features = [item.clone() for item in baseline_features]
    projection = torch.eye(4, device=device).reshape(1, 1, 4, 4)
    projection = projection.repeat(1, 2, 1, 1)
    metas = {
        "projection_mat": projection,
        "extrinsic": projection.clone(),
    }

    for baseline, plugin in zip(baseline_layers, plugin_layers, strict=True):
        instance = baseline(
            instance, anchor, anchor_embed, baseline_features, metas
        )
        plugin_instance = plugin(
            plugin_instance, anchor, anchor_embed, plugin_features, metas
        )
        torch.testing.assert_close(
            plugin_instance, instance, rtol=1e-5, atol=1e-6
        )
        torch.testing.assert_close(
            plugin_features[0], baseline_features[0], rtol=1e-6, atol=1e-7
        )


def test_detection_metric_part_prefixing_is_opt_in(monkeypatch):
    monkeypatch.setattr(
        detection_metrics,
        "format_results",
        lambda results: (results, results),
    )
    monkeypatch.setattr(
        detection_metrics,
        "eval_function",
        lambda *args, part, **kwargs: {"mAP": len(part)},
    )

    class Accelerator:
        is_main_process = True
        num_processes = 1

    upstream = detection_metrics.DetMetric(eval_part=())
    prefixed = detection_metrics.DetMetric(eval_part=(), prefix_parts=True)
    upstream.results = prefixed.results = [{"scan_id": "scannet/fixture"}]

    assert upstream.compute(Accelerator()) == {"mAP": len("overall")}
    assert prefixed.compute(Accelerator()) == {"Overall/mAP": len("overall")}


def _panel_fixture(dataset_root: Path) -> dict:
    scenes = []
    records = {"train": [], "val": []}
    for index in range(6):
        split = "train" if index < 4 else "val"
        scene_id = f"scene{index:04d}_00"
        sens_payload = f"sens-{scene_id}".encode()
        sens_path = (
            dataset_root / "scannet" / "scans" / scene_id / f"{scene_id}.sens"
        )
        sens_path.parent.mkdir(parents=True, exist_ok=True)
        sens_path.write_bytes(sens_payload)
        posed_root = dataset_root / "scannet" / "posed_images" / scene_id
        posed_root.mkdir(parents=True)
        for filename in (
            "00000.jpg",
            "00000.png",
            "00000.txt",
            "intrinsic.txt",
            "depth_intrinsic.txt",
        ):
            (posed_root / filename).write_text("fixture\n", encoding="utf-8")
        records[split].append(
            {
                "sample_idx": f"scannet/{scene_id}",
                "images": [
                    {
                        "img_path": (
                            f"scannet/posed_images/{scene_id}/00000.jpg"
                        ),
                        "depth_path": (
                            f"scannet/posed_images/{scene_id}/00000.png"
                        ),
                    }
                ],
            }
        )
        scenes.append(
            {
                "scene_id": scene_id,
                "split": split,
                "sens_bytes": len(sens_payload),
                "sens_sha256": hashlib.sha256(sens_payload).hexdigest(),
            }
        )
    annotations = {}
    annotation_root = dataset_root / "embodiedscan"
    annotation_root.mkdir()
    for split in ("train", "val"):
        source = annotation_root / f"{split}.pkl"
        with source.open("wb") as handle:
            pickle.dump(
                {
                    "metainfo": {"split": split},
                    "data_list": [
                        {"sample_idx": f"other/{split}"},
                        *reversed(records[split]),
                    ],
                },
                handle,
            )
        annotations[split] = {
            "source": f"embodiedscan/{split}.pkl",
            "output": f"embodiedscan/{split}_panel.pkl",
            "smoke_output": f"embodiedscan/{split}_smoke.pkl",
        }
    return {
        "schema_version": 1,
        "panel_id": "fixture-panel",
        "annotations": annotations,
        "scenes": scenes,
    }


def test_panel_filtering_preserves_manifest_order_and_builds_smoke(tmp_path):
    manifest = _panel_fixture(tmp_path)

    report = prepare_panel._filter_annotations(manifest, tmp_path)
    validation = prepare_panel.validate_panel(manifest, tmp_path)

    assert report["train"]["panel"]["records"] == 4
    assert report["val"]["panel"]["records"] == 2
    assert report["train"]["smoke"]["records"] == 1
    assert validation["status"] == "ready"
    assert len(validation["panel_fingerprint_sha256"]) == 64
    for split, annotation in manifest["annotations"].items():
        with (tmp_path / annotation["output"]).open("rb") as handle:
            panel = pickle.load(handle)
        with (tmp_path / annotation["smoke_output"]).open("rb") as handle:
            smoke = pickle.load(handle)
        expected_ids = [
            f"scannet/{scene['scene_id']}"
            for scene in manifest["scenes"]
            if scene["split"] == split
        ]
        assert [
            item["sample_idx"] for item in panel["data_list"]
        ] == expected_ids
        assert [item["sample_idx"] for item in smoke["data_list"]] == [
            expected_ids[0]
        ]


def test_manifest_loader_accepts_arbitrary_counts_and_rejects_same_space(
    tmp_path,
):
    manifest = _panel_fixture(tmp_path)
    manifest["expected_counts"] = {"train": 4, "val": 2}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    assert len(prepare_panel._load_manifest(path)["scenes"]) == 6

    manifest["scenes"][1]["scene_id"] = "scene0000_01"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="duplicate ScanNet space"):
        prepare_panel._load_manifest(path)


def test_scale_selection_is_deterministic_nested_and_space_unique():
    def records(scene_ids):
        return [
            {
                "sample_idx": f"scannet/{scene_id}",
                "images": [{}] * (12 + index),
                "instances": [{}] * (4 + index % 20),
            }
            for index, scene_id in enumerate(scene_ids)
        ]

    train_ids = list(select_scale_subset.PANEL_SCENES[:4]) + [
        f"scene{1000 + index:04d}_00" for index in range(50)
    ]
    val_ids = list(select_scale_subset.PANEL_SCENES[4:]) + [
        f"scene{2000 + index:04d}_00" for index in range(15)
    ]

    first = select_scale_subset.select_records(
        records(train_ids), records(val_ids)
    )
    second = select_scale_subset.select_records(
        records(train_ids), records(val_ids)
    )

    assert [row["sample_idx"] for row in first["train"]] == [
        row["sample_idx"] for row in second["train"]
    ]
    assert len(first["train"]) == 48
    assert len(first["val"]) == 12
    selected = {
        row["sample_idx"].split("/")[-1]
        for rows in first.values()
        for row in rows
    }
    assert set(select_scale_subset.PANEL_SCENES) <= selected
    for rows in first.values():
        spaces = [
            row["sample_idx"].split("/")[-1].rsplit("_", 1)[0]
            for row in rows
        ]
        assert len(spaces) == len(set(spaces))


def test_scale_selection_skips_a_stratum_filled_by_required_scenes(
    monkeypatch,
):
    included = set(select_scale_subset.PANEL_SCENES[4:])
    scene_ids = [*sorted(included)] + [
        f"scene{3000 + index:04d}_00" for index in range(30)
    ]
    records = [
        {
            "sample_idx": f"scannet/{scene_id}",
            "images": [{}] * (12 + index),
            "instances": [{}] * (4 + index),
        }
        for index, scene_id in enumerate(scene_ids)
    ]

    def quotas(bin_counts, target):
        output = {key: 0 for key in bin_counts}
        keys = sorted(bin_counts)
        output[keys[0]] = len(included)
        remaining = target - len(included)
        for key in keys[1:]:
            take = min(bin_counts[key], remaining)
            output[key] = take
            remaining -= take
        assert remaining == 0
        return output

    monkeypatch.setattr(
        select_scale_subset, "_largest_remainder_counts", quotas
    )

    selected = select_scale_subset._select_split(
        records,
        split="val",
        target=12,
        include_ids=included,
        seed=select_scale_subset.SELECTION_SEED,
    )

    assert len(selected) == 12
    assert included <= {
        select_scale_subset._scene_id(record) for record in selected
    }


def test_scale_download_retries_with_exponential_backoff(
    tmp_path, monkeypatch
):
    attempts = []
    sleeps = []

    def run(*args, **kwargs):
        attempts.append((args, kwargs))
        if len(attempts) < 4:
            raise select_scale_subset.subprocess.CalledProcessError(1, "scan")

    monkeypatch.setattr(select_scale_subset.subprocess, "run", run)
    monkeypatch.setattr(select_scale_subset.time, "sleep", sleeps.append)

    select_scale_subset._download_scene(
        tmp_path / "download-scannet.py",
        tmp_path / "scannet",
        "scene0000_00",
        max_attempts=4,
        initial_backoff_seconds=0.25,
    )

    assert len(attempts) == 4
    assert sleeps == [0.25, 0.5, 1.0]


def test_scale_download_retries_a_timed_out_transfer(tmp_path, monkeypatch):
    attempts = []
    sleeps = []
    scene_root = tmp_path / "scannet" / "scans" / "scene0000_00"
    scene_root.mkdir(parents=True)
    partial = scene_root / "tmp-partial"

    def run(*args, **kwargs):
        attempts.append((args, kwargs))
        if len(attempts) == 1:
            partial.write_bytes(b"partial")
            raise select_scale_subset.subprocess.TimeoutExpired("scan", 300)

    monkeypatch.setattr(select_scale_subset.subprocess, "run", run)
    monkeypatch.setattr(select_scale_subset.time, "sleep", sleeps.append)

    select_scale_subset._download_scene(
        tmp_path / "download-scannet.py",
        tmp_path / "scannet",
        "scene0000_00",
        max_attempts=2,
        initial_backoff_seconds=0.25,
        attempt_timeout_seconds=300.0,
    )

    assert [call[1]["timeout"] for call in attempts] == [300.0, 300.0]
    assert sleeps == [0.25]
    assert not partial.exists()


def test_panel_validation_rejects_extra_records_and_same_size_sens_drift(
    tmp_path,
):
    manifest = _panel_fixture(tmp_path)
    prepare_panel._filter_annotations(manifest, tmp_path)
    train_path = tmp_path / manifest["annotations"]["train"]["output"]
    with train_path.open("rb") as handle:
        train = pickle.load(handle)
    train["data_list"].append({"sample_idx": "scannet/extra"})
    with train_path.open("wb") as handle:
        pickle.dump(train, handle)
    with pytest.raises(RuntimeError, match="annotation IDs"):
        prepare_panel.validate_panel(manifest, tmp_path)

    prepare_panel._filter_annotations(manifest, tmp_path)
    scene = manifest["scenes"][0]
    sens_path = (
        tmp_path
        / "scannet"
        / "scans"
        / scene["scene_id"]
        / f"{scene['scene_id']}.sens"
    )
    sens_path.write_bytes(b"x" * scene["sens_bytes"])
    with pytest.raises(RuntimeError, match=".sens hash"):
        prepare_panel.validate_panel(manifest, tmp_path)


def test_panel_fingerprint_changes_with_consumed_frame_content(tmp_path):
    manifest = _panel_fixture(tmp_path)
    prepare_panel._filter_annotations(manifest, tmp_path)
    before = prepare_panel.validate_panel(manifest, tmp_path)
    scene_id = manifest["scenes"][0]["scene_id"]
    frame = tmp_path / "scannet" / "posed_images" / scene_id / "00000.jpg"
    frame.write_text("changed fixture\n", encoding="utf-8")

    after = prepare_panel.validate_panel(manifest, tmp_path)

    assert (
        after["panel_fingerprint_sha256"] != before["panel_fingerprint_sha256"]
    )


def test_scene_download_retries_and_removes_failed_attempt_temp(
    tmp_path, monkeypatch
):
    dataset_root = tmp_path / "dataset"
    downloader = tmp_path / "download-scannet.py"
    downloader.write_text("# fixture\n", encoding="utf-8")
    scene_id = "scene0000_00"
    expected_payload = b"complete-sens"
    calls = 0

    def fake_run(*args, **kwargs):
        nonlocal calls
        calls += 1
        scene_root = dataset_root / "scannet" / "scans" / scene_id
        scene_root.mkdir(parents=True, exist_ok=True)
        if calls == 1:
            (scene_root / "tmp-partial").write_bytes(b"partial")
            raise prepare_panel.subprocess.CalledProcessError(1, args[0])
        (scene_root / f"{scene_id}.sens").write_bytes(expected_payload)

    monkeypatch.setattr(prepare_panel.subprocess, "run", fake_run)
    prepare_panel._download_missing_scenes(
        {
            "scenes": [
                {
                    "scene_id": scene_id,
                    "sens_bytes": len(expected_payload),
                    "sens_sha256": hashlib.sha256(
                        expected_payload
                    ).hexdigest(),
                }
            ]
        },
        dataset_root,
        downloader,
    )

    assert calls == 2
    assert not (
        dataset_root / "scannet" / "scans" / scene_id / "tmp-partial"
    ).exists()


def test_wandb_identity_is_derived_from_managed_run(tmp_path):
    artifact_dir = (tmp_path / "run-123").resolve()
    wandb_dir = artifact_dir / "wandb"
    wandb_dir.mkdir(parents=True)

    identity = wandb_identity(
        {
            "WORKSPACE_ARTIFACT_DIR": str(artifact_dir),
            "WANDB_DIR": str(wandb_dir),
        },
        "proposal_flagrope",
        2,
    )

    assert identity["group"] == WANDB_GROUP
    assert identity["name"] == "proposal_flagrope-seed2"
    assert identity["id"] == "bip3d-run-123"
    assert identity["mode"] == "online"
    assert identity["resume"] == "never"


def test_result_artifact_copy_is_lossless_compressed_json(tmp_path):
    result_path = tmp_path / "result.json"
    payload = (b'{"predictions": [' + b'"repeated",' * 100_000 + b"]}\n")
    result_path.write_bytes(payload)

    artifact_path = run_pilot._compress_result_artifact(result_path)

    assert artifact_path == tmp_path / "result.json.gz"
    assert gzip.decompress(artifact_path.read_bytes()) == payload
    assert artifact_path.stat().st_size < result_path.stat().st_size


def test_mechanism_launch_rejects_nonzero_seed_before_preflight(monkeypatch):
    def unexpected_preflight(*args, **kwargs):
        raise AssertionError("preflight must not run for an invalid seed")

    monkeypatch.setattr(run_pilot, "preflight", unexpected_preflight)

    with pytest.raises(ValueError, match="mechanism screen requires seed 0"):
        run_pilot.build_launch_spec(
            "camera_ray", seed=1, smoke=False, environment={}
        )


def test_camera_causal_suite_accepts_three_seeds_before_preflight(monkeypatch):
    def stop_after_suite_validation(*args, **kwargs):
        raise RuntimeError("preflight reached")

    monkeypatch.setattr(run_pilot, "preflight", stop_after_suite_validation)
    with pytest.raises(RuntimeError, match="preflight reached"):
        run_pilot.build_launch_spec(
            "camera_ray",
            seed=2,
            smoke=False,
            environment={},
            suite="camera_causal",
        )


def test_camera_checkpoint_allowlist_is_parameter_specific():
    patterns = run_pilot._allowed_checkpoint_missing_keys("camera_ray")

    for key in (
        "decoder.layers.4.camera_flagrope.gate",
        "decoder.layers.4.camera_flagrope.qkv.weight",
        "decoder.layers.4.camera_flagrope.qkv.bias",
        "decoder.layers.4.camera_flagrope.output_proj.weight",
        "decoder.layers.4.camera_flagrope.output_proj.bias",
    ):
        assert any(fnmatch.fnmatchcase(key, pattern) for pattern in patterns)
    assert not any(
        fnmatch.fnmatchcase(
            "decoder.layers.4.camera_flagrope.geometry_adapter.scale", pattern
        )
        for pattern in patterns
    )
    assert run_pilot._allowed_checkpoint_missing_keys("camera_off") == patterns


def test_camera_parameter_digest_ignores_head_roles_but_tracks_seed():
    from projects.bip3d_grounding.plugins.flagrope.camera import (
        CameraFlagRoPEFusion,
    )

    class Model(nn.Module):
        def __init__(self, ray_heads):
            super().__init__()
            self.fusion = CameraFlagRoPEFusion(
                embed_dims=16,
                num_heads=4,
                num_content_heads=4 - ray_heads,
                num_ray_heads=ray_heads,
                num_point_heads=0,
            )

    torch.manual_seed(9)
    plain = Model(0)
    torch.manual_seed(9)
    ray = Model(2)
    torch.manual_seed(10)
    different = Model(2)

    assert run_pilot._camera_parameter_digest(
        plain
    ) == run_pilot._camera_parameter_digest(ray)
    assert run_pilot._camera_parameter_digest(
        ray
    ) != run_pilot._camera_parameter_digest(different)


def test_camera_diagnostics_enable_parent_and_nested_fusion():
    from projects.bip3d_grounding.plugins.flagrope.camera import (
        CameraFlagRoPEFusion,
    )

    class Parent(nn.Module):
        def __init__(self):
            super().__init__()
            self.diagnostic_enabled = False
            self.camera_flagrope = CameraFlagRoPEFusion(
                embed_dims=16,
                num_heads=4,
                num_content_heads=2,
                num_ray_heads=2,
                num_point_heads=0,
            )

    parent = Parent()
    run_pilot._enable_camera_diagnostics(parent)

    assert parent.diagnostic_enabled is True
    assert parent.camera_flagrope.diagnostic_enabled is True
    parent.camera_flagrope(
        torch.randn(1, 2, 3, 16),
        torch.randn(1, 2, 9),
        torch.eye(4).repeat(1, 3, 1, 1),
        camera_valid=torch.tensor(
            [[[True, False, False], [True, True, False]]]
        ),
    )
    diagnostics = run_pilot._camera_diagnostics(parent)[0]
    assert diagnostics["valid_camera_count_mean"] == 1.5
    assert diagnostics["valid_camera_count_max"] == 2
    assert diagnostics["multi_camera_query_fraction"] == 0.5


def test_attention_comparison_reports_geometry_changes():
    reference = [
        {"layer": torch.tensor([[[[[0.5, 0.5]]]]], dtype=torch.float32)}
    ]
    identical = run_pilot._attention_comparison(reference, reference)
    changed = run_pilot._attention_comparison(
        reference,
        [{"layer": torch.tensor([[[[[0.9, 0.1]]]]])}],
    )

    assert identical["median_symmetric_kl"] == 0.0
    assert changed["median_symmetric_kl"] > 0.0
    assert changed["median_top1_camera_flip_fraction"] == 0.0


def test_required_wandb_initialization_failure_is_explicit(tmp_path):
    artifact_dir = (tmp_path / "run-123").resolve()
    wandb_dir = artifact_dir / "wandb"
    wandb_dir.mkdir(parents=True)

    class FailingAccelerator:
        def init_trackers(self, *args, **kwargs):
            raise ConnectionError("offline")

    with pytest.raises(RuntimeError, match="required W&B run failed"):
        initialize_wandb(
            FailingAccelerator(),
            environment={
                "WORKSPACE_ARTIFACT_DIR": str(artifact_dir),
                "WANDB_DIR": str(wandb_dir),
            },
            arm="baseline",
            seed=0,
            config={},
        )


def test_runner_marks_partially_initialized_wandb_failure_nonzero(
    tmp_path, monkeypatch
):
    class Run:
        def __init__(self):
            self.exit_codes = []

        def finish(self, exit_code=None):
            self.exit_codes.append(exit_code)

    class FakeAccelerator:
        instance = None

        def __init__(self, *args, **kwargs):
            self.num_processes = 1
            self.ended = False
            self.run = Run()
            type(self).instance = self

        def get_tracker(self, name, unwrap=False):
            assert (name, unwrap) == ("wandb", True)
            return self.run

        def end_training(self):
            self.ended = True

    def fail_tracking(*args, **kwargs):
        raise RuntimeError("tracking failed")

    monkeypatch.setattr(run_pilot, "Accelerator", FakeAccelerator)
    monkeypatch.setattr(run_pilot, "initialize_wandb", fail_tracking)
    artifact_dir = tmp_path / "artifact"
    metrics_dir = artifact_dir / "metrics"
    logs_dir = artifact_dir / "logs"
    for path in (artifact_dir, metrics_dir, logs_dir):
        path.mkdir(exist_ok=True)
    with pytest.raises(RuntimeError, match="tracking failed"):
        run_pilot._run(
            {
                "config": {},
                "artifact_dir": str(artifact_dir),
                "seed": 0,
                "arm": "baseline",
            },
            {
                "WORKSPACE_METRICS_DIR": str(metrics_dir),
                "WORKSPACE_LOG_DIR": str(logs_dir),
            },
        )
    assert not FakeAccelerator.instance.ended
    assert FakeAccelerator.instance.run.exit_codes == [1]


def test_runner_marks_initialized_wandb_failure_nonzero():
    class Run:
        def __init__(self):
            self.exit_codes = []

        def finish(self, exit_code=None):
            self.exit_codes.append(exit_code)

    class Accelerator:
        def __init__(self):
            self.run = Run()
            self.ended = False

        def get_tracker(self, name, unwrap=False):
            assert (name, unwrap) == ("wandb", True)
            return self.run

        def end_training(self):
            self.ended = True

    accelerator = Accelerator()

    run_pilot._finish_tracking(accelerator, succeeded=False)

    assert accelerator.run.exit_codes == [1]
    assert not accelerator.ended


def test_runtime_configuration_uses_current_environment_and_torch_cache(
    tmp_path, monkeypatch
):
    torch_home = tmp_path / "torch"
    torch_home.mkdir()
    monkeypatch.setenv("PATH", run_pilot.os.environ.get("PATH", ""))
    monkeypatch.setenv(
        "TORCH_EXTENSIONS_DIR",
        run_pilot.os.environ.get("TORCH_EXTENSIONS_DIR", ""),
    )

    configured = run_pilot._configure_runtime(
        {
            "PATH": "/usr/bin",
            "TORCH_HOME": str(torch_home),
            "TORCH_EXTENSIONS_DIR": "",
        }
    )

    assert configured["PATH"].split(":")[0] == str(
        Path(run_pilot.sys.executable).resolve().parent
    )
    assert configured["TORCH_EXTENSIONS_DIR"] == str(torch_home / "extensions")
    assert run_pilot.os.environ["PATH"] == configured["PATH"]
    assert (
        run_pilot.os.environ["TORCH_EXTENSIONS_DIR"]
        == configured["TORCH_EXTENSIONS_DIR"]
    )

    custom_extensions = tmp_path / "custom-extensions"
    configured = run_pilot._configure_runtime(
        {
            "PATH": "/usr/bin",
            "TORCH_HOME": str(torch_home),
            "TORCH_EXTENSIONS_DIR": str(custom_extensions),
        }
    )
    assert configured["TORCH_EXTENSIONS_DIR"] == str(custom_extensions)


def test_evaluation_rng_is_repeatable_and_restores_training_stream():
    random.seed(3)
    torch.manual_seed(3)
    python_before = random.getstate()
    torch_before = torch.random.get_rng_state().clone()
    samples = []
    for _ in range(2):
        with run_pilot._isolated_evaluation_rng(17):
            samples.append((random.random(), torch.rand(3)))
        assert random.getstate() == python_before
        assert torch.equal(torch.random.get_rng_state(), torch_before)
    assert samples[0][0] == samples[1][0]
    torch.testing.assert_close(samples[0][1], samples[1][1])


def test_step_eval_frequency_uses_adjacent_declared_steps():
    assert (
        run_pilot._step_eval_frequency(
            (0, 25, 50, 75, 100, 125, 150, 175, 200), 200
        )
        == 25
    )
    assert run_pilot._step_eval_frequency((0, 1), 1) == 1
    with pytest.raises(ValueError, match="strictly increasing"):
        run_pilot._step_eval_frequency((0, 50, 50), 200)


def test_prediction_stability_uses_same_class_hungarian_matches(monkeypatch):
    monkeypatch.setattr(
        metrics,
        "compute_iou3d",
        lambda clean, noisy: torch.tensor([[0.8, 0.1], [0.2, 0.7]]),
    )
    clean = [
        {
            "scan_id": "scene-a",
            "bboxes_3d": torch.tensor(
                [
                    [0.0, 0.0, 0.0, 1, 1, 1, 0, 0, 0],
                    [2, 0, 0, 1, 1, 1, 0, 0, 0],
                ]
            ),
            "labels_3d": torch.tensor([1, 2]),
            "scores_3d": torch.tensor([0.9, 0.8]),
        }
    ]
    noisy = [
        {
            "scan_id": "scene-a",
            "bboxes_3d": torch.tensor(
                [
                    [0.1, 0.0, 0.0, 1, 1, 1, 0, 0, 0],
                    [2.2, 0, 0, 1, 1, 1, 0, 0, 0],
                ]
            ),
            "labels_3d": torch.tensor([1, 2]),
            "scores_3d": torch.tensor([0.85, 0.7]),
        }
    ]

    stability = metrics.prediction_stability(clean, noisy)

    assert stability["top100_matches"] == 2
    assert stability["top100_same_class_match_rate"] == 1.0
    assert stability["matched_center_drift_m"] == pytest.approx(0.15)
    assert stability["matched_abs_score_change"] == pytest.approx(0.075)


def _write_managed_result(
    root: Path,
    *,
    arm: str,
    seed: int,
    ap25: float,
    retention: float,
) -> Path:
    run_id = f"{arm}-{seed}"
    run_dir = root / run_id
    metrics_dir = run_dir / "metrics"
    metrics_dir.mkdir(parents=True)
    commit = "a" * 40
    (run_dir / "run.toml").write_text(
        "\n".join(
            (
                f'run_id = "{run_id}"',
                'owner = "robo-orchard-lab"',
                "[git]",
                f'commit = "{commit}"',
                'branch = "research/test"',
                'common_dir = "/tmp/git"',
                "dirty = false",
                "[comparison]",
                f'robo_orchard_lab_commit = "{commit}"',
                "",
            )
        ),
        encoding="utf-8",
    )
    (run_dir / "status.toml").write_text(
        "\n".join(
            (
                'status = "completed"',
                f'run_id = "{run_id}"',
                "exit_code = 0",
                'finished_at = "2026-07-22T00:00:00+00:00"',
                'manifest_path = "run.toml"',
                'stdout_path = "stdout.log"',
                'stderr_path = "stderr.log"',
                "",
            )
        ),
        encoding="utf-8",
    )
    (metrics_dir / "result.json").write_text(
        json.dumps(
            {
                "managed_run_id": run_id,
                "source_commit": commit,
                "source_dirty": False,
                "arm": arm,
                "seed": seed,
                "mode": "pilot",
                "shared_protocol_sha256": "protocol",
                "arm_config_sha256": f"config-{arm}",
                "resolved_config_sha256": f"resolved-{arm}-{seed}",
                "panel_manifest_sha256": "manifest",
                "panel_fingerprint_sha256": "panel",
                "detector_checkpoint_sha256": "detector",
                "bert_checkpoint_sha256": "bert",
                "anchor_file_sha256": "anchor",
                "conditions": {
                    "clean": {"headline": {"ap25": ap25}},
                    "combined": {
                        "headline": {"ap25": ap25 * retention},
                        "ap25_retention": retention,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    return run_dir


def test_nine_run_aggregation_applies_paired_promotion_gate(tmp_path):
    paths = []
    clean_ap25 = {
        "baseline": [0.20, 0.21, 0.19],
        "proposal_flagrope": [0.22, 0.20, 0.23],
        "proposal_flagrope_pose_cf": [0.22, 0.20, 0.23],
    }
    retention = {
        "baseline": 0.80,
        "proposal_flagrope": 0.81,
        "proposal_flagrope_pose_cf": 0.84,
    }
    for arm in metrics.PILOT_ARMS:
        for seed in (0, 1, 2):
            paths.append(
                _write_managed_result(
                    tmp_path,
                    arm=arm,
                    seed=seed,
                    ap25=clean_ap25[arm][seed],
                    retention=retention[arm],
                )
            )

    report = metrics.aggregate_runs(paths)

    assert report["wins"] == 2
    assert report["median_paired_gain"] == pytest.approx(0.02)
    assert report["median_combined_retention_gap"] == pytest.approx(0.01)
    assert report["pose_cf"][
        "median_retention_improvement_vs_deterministic"
    ] == pytest.approx(0.03)
    assert report["pose_cf"]["retention_wins_vs_deterministic"] == 3
    assert report["promotion"]["passed"]

    result_path = paths[0] / "metrics" / "result.json"
    smoke = json.loads(result_path.read_text(encoding="utf-8"))
    smoke["mode"] = "smoke"
    result_path.write_text(json.dumps(smoke), encoding="utf-8")
    with pytest.raises(ValueError, match="formal pilot results only"):
        metrics.aggregate_runs(paths)


def test_camera_causal_aggregation_applies_dual_metric_gate(monkeypatch):
    prediction = {
        "scan_id": "scannet/scene",
        "bboxes_3d": [[0, 0, 0, 1, 1, 1, 0, 0, 0]],
        "scores_3d": [0.9],
        "labels_3d": [0],
        "gt_bboxes_3d": [[0, 0, 0, 1, 1, 1, 0, 0, 0]],
        "gt_labels_3d": [0],
    }
    runs = {}
    for arm in metrics.CAMERA_CAUSAL_ARMS:
        for seed in (0, 1, 2):
            ap25 = {
                "camera_off": 0.70,
                "camera_plain": 0.72,
                "camera_ray": 0.74,
            }[arm]
            ap50 = {
                "camera_off": 0.60,
                "camera_plain": 0.62,
                "camera_ray": 0.615,
            }[arm]
            interventions = {
                "0.0": {
                    "metrics": {
                        "Overall/mAP_0.25": ap25 - 0.01,
                        "Overall/mAR_0.25": 0.8,
                        "Overall/mAP_0.50": ap50 + 0.002,
                        "Overall/mAR_0.50": 0.7,
                    },
                    "predictions": [prediction],
                },
                "1.0": {
                    "metrics": {
                        "Overall/mAP_0.25": ap25,
                        "Overall/mAR_0.25": 0.8,
                        "Overall/mAP_0.50": ap50,
                        "Overall/mAR_0.50": 0.7,
                    },
                    "predictions": [prediction],
                },
            }
            runs[f"{arm}-{seed}"] = {
                "arm": arm,
                "seed": seed,
                "experiment_suite": "camera_causal",
                "shared_protocol_sha256": "protocol",
                "panel_manifest_sha256": "manifest",
                "panel_fingerprint_sha256": "panel",
                "detector_checkpoint_sha256": "detector",
                "bert_checkpoint_sha256": "bert",
                "anchor_file_sha256": "anchor",
                "source_commit": "commit",
                "rng_protocol_version": "rng-v1",
                "camera_parameter_digest": f"seed-{seed}",
                "conditions": {
                    "clean": {
                        "headline": {"ap25": ap25, "ap50": ap50},
                        "predictions": [prediction],
                    }
                },
                "evaluation_history": [
                    {"geometry_interventions": interventions}
                ],
            }

    monkeypatch.setattr(metrics, "_load_result", lambda path: runs[path.name])
    report = metrics.aggregate_camera_causal_runs(
        [Path(name) for name in runs]
    )

    assert report["median_ray_minus_plain_ap25"] == pytest.approx(0.02)
    assert report["median_ray_minus_plain_ap50"] == pytest.approx(-0.005)
    assert report["geometry_intervention_stability_by_seed"]["0"]["1.0"] == {
        "top100_clean_predictions": 1,
        "top100_matches": 1,
        "top100_same_class_match_rate": 1.0,
        "matched_center_drift_m": 0.0,
        "matched_abs_score_change": 0.0,
    }
    assert report["promotion"]["passed"] is True


def test_camera_qualification_applies_mechanism_thresholds(monkeypatch):
    shared = {
        "experiment_suite": "camera_qualification",
        "seed": 0,
        "shared_protocol_sha256": "protocol",
        "panel_manifest_sha256": "manifest",
        "panel_fingerprint_sha256": "panel",
        "detector_checkpoint_sha256": "detector",
        "bert_checkpoint_sha256": "bert",
        "anchor_file_sha256": "anchor",
        "source_commit": "commit",
        "rng_protocol_version": "rng",
        "camera_parameter_digest": "matched",
    }
    plain = {
        **shared,
        "arm": "camera_plain_gate05",
        "conditions": {
            "clean": {"headline": {"ap25": 0.70, "ap50": 0.60}}
        },
    }
    ray = {
        **shared,
        "arm": "camera_ray_gate05_lowfreq",
        "conditions": {
            "clean": {"headline": {"ap25": 0.71, "ap50": 0.60}}
        },
        "evaluation_history": [
            {
                "geometry_attention_comparison": {
                    "median_symmetric_kl": 0.002,
                    "by_module": {},
                },
                "geometry_prediction_stability": {
                    "matched_abs_score_change": 0.001,
                    "matched_center_drift_m": 0.001,
                },
                "geometry_interventions": {
                    "1.0": {
                        "camera_diagnostics": [
                            {
                                "effective_residual_ratio": 0.02,
                                "ray_phase_p99_abs": 3.0,
                                "ray_phase_max_abs": 5.0,
                            }
                        ]
                    }
                },
            }
        ],
    }
    runs = {"plain": plain, "ray": ray}
    monkeypatch.setattr(metrics, "_load_result", lambda path: runs[path.name])

    report = metrics.aggregate_camera_qualification_runs(
        [Path("plain"), Path("ray")]
    )

    assert report["passed"] is True
    assert report["median_effective_residual_ratio"] == pytest.approx(0.02)


def test_mechanism_aggregation_requires_ray_to_beat_plain(tmp_path):
    values = {
        "mechanism_baseline": (0.70, 0.80),
        "proposal_all_layers": (0.72, 0.81),
        "proposal_first_layer": (0.73, 0.82),
        "camera_plain": (0.71, 0.80),
        "camera_ray": (0.74, 0.805),
    }
    paths = [
        _write_managed_result(
            tmp_path,
            arm=arm,
            seed=0,
            ap25=ap25,
            retention=retention,
        )
        for arm, (ap25, retention) in values.items()
    ]

    report = metrics.aggregate_mechanism_runs(paths)

    assert report["camera_ray_minus_plain_clean_ap25"] == pytest.approx(0.03)
    assert report["screen_passed"] is True

    result_path = paths[0] / "metrics" / "result.json"
    smoke = json.loads(result_path.read_text(encoding="utf-8"))
    smoke["mode"] = "smoke"
    result_path.write_text(json.dumps(smoke), encoding="utf-8")
    with pytest.raises(ValueError, match="formal mechanism pilot results"):
        metrics.aggregate_mechanism_runs(paths)


def test_mechanism_aggregation_requires_first_layer_proposal_gate(tmp_path):
    values = {
        "mechanism_baseline": (0.70, 0.80),
        "proposal_all_layers": (0.72, 0.81),
        "proposal_first_layer": (0.70, 0.82),
        "camera_plain": (0.71, 0.80),
        "camera_ray": (0.74, 0.805),
    }
    paths = [
        _write_managed_result(
            tmp_path,
            arm=arm,
            seed=0,
            ap25=ap25,
            retention=retention,
        )
        for arm, (ap25, retention) in values.items()
    ]

    report = metrics.aggregate_mechanism_runs(paths)

    assert (
        report["promotion"][
            "proposal_first_layer_not_worse_than_all_layers_0_005"
        ]
        is False
    )
    assert report["screen_passed"] is False


def test_mechanism_aggregation_cli_writes_mechanism_outputs(
    tmp_path, monkeypatch
):
    values = {
        "mechanism_baseline": (0.70, 0.80),
        "proposal_all_layers": (0.72, 0.81),
        "proposal_first_layer": (0.73, 0.82),
        "camera_plain": (0.71, 0.80),
        "camera_ray": (0.74, 0.805),
    }
    paths = [
        _write_managed_result(
            tmp_path,
            arm=arm,
            seed=0,
            ap25=ap25,
            retention=retention,
        )
        for arm, (ap25, retention) in values.items()
    ]
    output_dir = tmp_path / "aggregate"
    argv = [
        "metrics.py",
        "--mode",
        "mechanism",
        "--output-dir",
        str(output_dir),
    ]
    for path in paths:
        argv.extend(("--run", str(path)))
    monkeypatch.setattr(sys, "argv", argv)

    assert metrics.main() == 0

    report = json.loads(
        (output_dir / "aggregate.json").read_text(encoding="utf-8")
    )
    assert report["screen_passed"] is True
    assert (output_dir / "mechanism.csv").is_file()
    assert not (output_dir / "paired.csv").exists()


def test_aggregation_rejects_failed_or_dirty_managed_runs(tmp_path):
    paths = [
        _write_managed_result(
            tmp_path,
            arm=arm,
            seed=seed,
            ap25=0.2,
            retention=0.8,
        )
        for arm in metrics.PILOT_ARMS
        for seed in (0, 1, 2)
    ]
    status_path = paths[0] / "status.toml"
    status_path.write_text(
        status_path.read_text(encoding="utf-8")
        .replace('status = "completed"', 'status = "failed"')
        .replace("exit_code = 0", 'failure_stage = "process"\nexit_code = 9'),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="completed managed runs"):
        metrics.aggregate_runs(paths)

    status_path.write_text(
        status_path.read_text(encoding="utf-8")
        .replace('status = "failed"', 'status = "completed"')
        .replace('failure_stage = "process"\n', "")
        .replace("exit_code = 9", "exit_code = 0"),
        encoding="utf-8",
    )
    manifest_path = paths[0] / "run.toml"
    manifest_path.write_text(
        manifest_path.read_text(encoding="utf-8").replace(
            "dirty = false", "dirty = true"
        ),
        encoding="utf-8",
    )
    result_path = paths[0] / "metrics" / "result.json"
    dirty_result = json.loads(result_path.read_text(encoding="utf-8"))
    dirty_result["source_dirty"] = True
    result_path.write_text(json.dumps(dirty_result), encoding="utf-8")
    with pytest.raises(ValueError, match="clean managed runs"):
        metrics.aggregate_runs(paths)
