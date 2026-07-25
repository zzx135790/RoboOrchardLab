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
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from projects.bip3d_grounding.experiments.flagrope import (
    aggregate_token_geometry,
    diagnose_token_geometry,
    token_geometry_runtime,
)
from projects.bip3d_grounding.experiments.flagrope.token_geometry import (
    build_category_positive_maps,
    category_span_attention_metrics,
    classifier_permutation_error,
    factorial_interaction,
    length_preserving_span_permutation,
    max_abs_difference,
    permute_span_features,
    token_spans_from_positive_map,
    visible_camera_metrics,
)
from projects.bip3d_grounding.plugins.flagrope.camera import (
    CameraFlagRoPEFusion,
)
from robo_orchard_lab.dataset.embodiedscan.transforms import (
    CategoryGroundingDataPrepare,
    Format,
)

GeometryMode = token_geometry_runtime.GeometryMode
TextMode = token_geometry_runtime.TextMode
TokenGeometrySession = token_geometry_runtime.TokenGeometrySession
build_conditions = diagnose_token_geometry.build_conditions
compute_interactions = aggregate_token_geometry.compute_interactions


class _Tokenized:
    def __init__(self, offsets, input_ids):
        self.offsets = offsets
        self.input_ids = input_ids

    def char_to_token(self, batch_index, position):
        for token_index, (start, end) in enumerate(self.offsets[batch_index]):
            if start <= position < end:
                return token_index
        return None


def _text_dict():
    return {
        "embedded": torch.arange(6 * 4.0).reshape(1, 6, 4),
        "text_token_mask": torch.ones(1, 6, dtype=torch.bool),
        "tokenized": _Tokenized(
            [[(0, 0), (0, 3), (3, 4), (4, 7), (7, 8), (0, 0)]],
            torch.tensor([[101, 10, 102, 20, 102, 0]]),
        ),
    }


def test_official_char_spans_map_to_category_tokens():
    positive_map = build_category_positive_maps(
        [[[[0, 3]], [[4, 7]]]], _text_dict()
    )[0]
    assert token_spans_from_positive_map(positive_map) == ((1,), (3,))
    assert positive_map.sum(dim=-1).tolist() == pytest.approx([1.0, 1.0])


def test_length_preserving_permutation_preserves_special_tokens_and_mask():
    spans = ((1,), (3,), (5, 6), (8, 9))
    permutation = length_preserving_span_permutation(spans, seed=17)
    assert permutation == length_preserving_span_permutation(spans, seed=17)
    assert permutation.destination_to_source[0] != 0
    assert permutation.destination_to_source[1] != 1
    assert permutation.destination_to_source[2] != 2
    assert permutation.destination_to_source[3] != 3

    features = torch.arange(10.0).reshape(1, 10, 1)
    mask = torch.tensor([[True] * 7 + [False] * 3])
    output = permute_span_features(features, spans, permutation)
    category_tokens = {token for span in spans for token in span}
    for token_index in set(range(10)) - category_tokens:
        assert output[:, token_index].equal(features[:, token_index])
    assert mask.equal(mask.clone())


def test_span_attention_and_visible_camera_metrics_have_expected_direction():
    attention = torch.tensor(
        [[[0.0, 0.8, 0.0, 0.2], [0.0, 0.1, 0.0, 0.9]]]
    )
    positive_map = torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    result = category_span_attention_metrics(
        attention,
        positive_map,
        torch.tensor([0, 1]),
        torch.tensor([0, 1]),
    )
    assert result["layers"][0]["category_span_mrr"] == 1.0
    assert result["layers"][0][
        "gt_distractor_attention_margin"
    ] == pytest.approx(0.7)

    camera = visible_camera_metrics(
        torch.tensor([[[0.9, 0.1], [0.2, 0.8]]]),
        torch.tensor([0, 1]),
        torch.tensor([[True, False], [False, True]]),
    )["layers"][0]
    assert camera["visible_camera_auroc"] == 1.0
    assert camera["visible_camera_mass_gap"] == pytest.approx(0.7)


def test_classifier_positive_control_and_interaction_fixture():
    spans = ((1,), (3,))
    permutation = length_preserving_span_permutation(spans, seed=29)
    identity = torch.tensor([[0.0, 2.0, 0.0, 7.0]])
    permuted = torch.tensor([[0.0, 7.0, 0.0, 2.0]])
    assert (
        classifier_permutation_error(identity, permuted, spans, permutation)
        == 0.0
    )
    assert factorial_interaction(0.8, 0.5, 0.55, 0.5) == pytest.approx(0.25)
    assert max_abs_difference(
        torch.tensor([1.0, float("-inf")]),
        torch.tensor([1.0, float("-inf")]),
    ) == 0.0


def test_declared_ray_and_plain_condition_matrices_are_bounded():
    ray = build_conditions("camera_ray")
    plain = build_conditions("camera_plain")
    assert len(ray) == 37
    assert len(plain) == 8
    assert ray[0]["text_mode"] == TextMode.IDENTITY.value
    assert ray[0]["geometry_mode"] == GeometryMode.ON.value
    assert ray[-1]["repeat"] == "aa"
    assert plain[-1]["repeat"] == "aa"


def test_interaction_aggregation_uses_scene_seed_and_layer_pairs():
    def row(text_mode, geometry_mode, value):
        condition = {
            "text_mode": text_mode,
            "geometry_mode": geometry_mode,
            "seed": 17,
            "repeat": "primary",
        }
        layer = {
            "category_span_mrr": value,
            "gt_distractor_attention_margin": value,
        }
        proposal = {"mean_iou": value, "mean_gt_score": value}
        return {
            "sample_index": 0,
            "scan_id": "scene",
            "condition": condition,
            "metrics": {
                "text": {"layers": [layer, layer]},
                "proposal": {"layers": [proposal, proposal]},
            },
        }

    rows = [
        row(TextMode.IDENTITY.value, GeometryMode.ON.value, 0.8),
        row(TextMode.IDENTITY.value, GeometryMode.OFF.value, 0.5),
        row(
            TextMode.CROSS_SPAN_PERMUTE.value,
            GeometryMode.ON.value,
            0.55,
        ),
        row(
            TextMode.CROSS_SPAN_PERMUTE.value,
            GeometryMode.OFF.value,
            0.5,
        ),
    ]
    interactions = compute_interactions(rows)
    assert interactions["text.category_span_mrr"][
        "layer_mean"
    ] == pytest.approx([0.25, 0.25])
    assert json.dumps(
        {
            "noise_floor": aggregate_token_geometry._metric_noise_floor(0.0)
        }
    )


def test_secondary_ap_interactions_are_kept_out_of_primary_gate():
    conditions = {}
    values = {
        (TextMode.IDENTITY.value, GeometryMode.ON.value): 0.8,
        (TextMode.IDENTITY.value, GeometryMode.OFF.value): 0.5,
        (TextMode.CROSS_SPAN_PERMUTE.value, GeometryMode.ON.value): 0.55,
        (TextMode.CROSS_SPAN_PERMUTE.value, GeometryMode.OFF.value): 0.5,
    }
    for (text_mode, geometry_mode), value in values.items():
        key = f"{text_mode}__{geometry_mode}__seed17__primary"
        conditions[key] = {"headline": {"ap25": value, "ap50": value}}
    secondary = aggregate_token_geometry._secondary_ap_interactions(
        {"conditions": conditions}, [17]
    )
    assert secondary["ap25"]["mean"] == pytest.approx(0.25)
    assert secondary["ap50"]["by_seed"][0]["seed"] == 17
    assert secondary["ap50"]["by_seed"][0][
        "interaction"
    ] == pytest.approx(0.25)


def test_format_preserves_view_aligned_visibility_masks():
    data = {
        "intrinsic": np.eye(4, dtype=np.float32)[None],
        "extrinsic": np.eye(4, dtype=np.float32)[None],
        "ann_info": {
            "gt_bboxes_3d": np.zeros((2, 9), dtype=np.float32),
            "gt_labels_3d": np.array([1, 2], dtype=np.int64),
            "gt_names": ["a", "b"],
            "visible_instance_masks": np.array(
                [[True, False], [False, True]], dtype=bool
            ),
        },
    }
    output = Format()(data)
    assert output["visible_instance_masks"].dtype is torch.bool
    assert output["visible_instance_masks"].tolist() == [
        [True, False],
        [False, True],
    ]


def test_category_filter_keeps_per_view_visibility_aligned():
    data = {
        "ann_info": {
            "gt_bboxes_3d": np.zeros((3, 9), dtype=np.float32),
            "gt_labels_3d": np.array([0, -1, 1], dtype=np.int64),
            "gt_names": ["a", "others", "b"],
            "visible_instance_masks": np.array(
                [[True, False], [True, True], [False, True]], dtype=bool
            ),
        }
    }
    output = CategoryGroundingDataPrepare(
        training=False, classes=("a", "b"), filter_others=True
    )(data)
    ann_info = output["ann_info"]
    assert ann_info["gt_bboxes_3d"].shape[0] == 2
    assert ann_info["gt_labels_3d"].tolist() == [0, 1]
    assert ann_info["visible_instance_masks"].tolist() == [
        [True, False],
        [False, True],
    ]


class _TextLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.MultiheadAttention(4, 1, batch_first=True, dropout=0.0)

    def forward(self, query, key, value, **kwargs):
        return self.attn(query, key, value)[0]


class _RefineLayer(nn.Module):
    def forward(self, instance_feature, anchor, text_feature=None, **kwargs):
        logits = (
            None
            if text_feature is None
            else instance_feature @ text_feature.transpose(-1, -2)
        )
        return anchor, logits


class _GraphLayer(nn.Module):
    def forward(self, query, **kwargs):
        return query


class _DeformableLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.diagnostic_enabled = False
        self.camera_flagrope = CameraFlagRoPEFusion(
            embed_dims=4,
            num_heads=1,
            num_content_heads=1,
            num_ray_heads=0,
            num_point_heads=0,
            gate_init=0.5,
        )

    def forward(self, instance_feature, anchor, inputs):
        cameras = inputs["extrinsic"].shape[1]
        summaries = instance_feature[:, :, None].expand(-1, -1, cameras, -1)
        self.camera_flagrope.diagnostic_enabled = self.diagnostic_enabled
        fused = self.camera_flagrope(
            summaries,
            anchor,
            inputs["extrinsic"],
            camera_valid=torch.ones(
                anchor.shape[0], anchor.shape[1], cameras, dtype=torch.bool
            ),
        )
        return fused.mean(dim=2)


class _Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.graph = _GraphLayer()
        self.text = _TextLayer()
        self.deformable = _DeformableLayer()
        self.refine = _RefineLayer()
        self.operation_order = [
            "gnn",
            "text_cross_attn",
            "deformable",
            "refine",
        ]
        self.layers = nn.ModuleList(
            [self.graph, self.text, self.deformable, self.refine]
        )

    def forward(self, feature_maps=None, text_dict=None, inputs=None):
        instance = torch.ones(1, 2, 4)
        anchor = torch.zeros(1, 2, 9)
        context = SimpleNamespace(anchors=anchor)
        instance = self.graph(query=instance, decoder_context=context)
        instance = self.text(
            query=instance,
            key=text_dict["embedded"],
            value=text_dict["embedded"],
        )
        instance = self.deformable(instance, anchor, inputs)
        prediction, classification = self.refine(
            instance, anchor, text_feature=text_dict["embedded"]
        )
        self.refine(instance, anchor)
        return {
            "prediction": [prediction],
            "classification": [classification],
        }


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = _Decoder()


def _runtime_inputs():
    return {
        "tokens_positive": [[[[0, 3]], [[4, 7]]]],
        "extrinsic": torch.eye(4).reshape(1, 1, 4, 4).repeat(1, 2, 1, 1),
    }


def test_session_captures_attention_and_changes_only_geometry_argument():
    model = _Model().eval()
    original_extrinsic = _runtime_inputs()["extrinsic"]
    with TokenGeometrySession(
        model,
        text_mode=TextMode.IDENTITY,
        geometry_mode=GeometryMode.CAMERA_SHUFFLE,
        seed=17,
    ) as session:
        model.decoder(text_dict=_text_dict(), inputs=_runtime_inputs())
        capture = session.capture()
    assert capture.text_attention[0].shape == (1, 2, 6)
    assert capture.camera_mass[0].shape == (1, 2, 2)
    assert capture.camera_permutations[0].shape == (2,)
    assert original_extrinsic.equal(_runtime_inputs()["extrinsic"])


def test_session_restores_fusion_state_after_exception():
    model = _Model().eval()
    fusion = model.decoder.deformable.camera_flagrope
    original_strength = fusion.geometry_strength
    original_diagnostic = fusion.diagnostic_enabled
    original_parent_diagnostic = model.decoder.deformable.diagnostic_enabled
    with pytest.raises(RuntimeError, match="synthetic"):
        with TokenGeometrySession(
            model,
            text_mode=TextMode.IDENTITY,
            geometry_mode=GeometryMode.OFF,
            seed=17,
        ):
            assert fusion.geometry_strength == 0.0
            raise RuntimeError("synthetic")
    assert fusion.geometry_strength == original_strength
    assert fusion.diagnostic_enabled is original_diagnostic
    assert (
        model.decoder.deformable.diagnostic_enabled
        is original_parent_diagnostic
    )
    assert not fusion._forward_pre_hooks


def test_classifier_session_ignores_anchor_only_refine_call():
    model = _Model().eval()
    with TokenGeometrySession(
        model,
        text_mode=TextMode.CLASSIFIER_SPAN_PERMUTE,
        geometry_mode=GeometryMode.ON,
        seed=29,
    ) as session:
        model.decoder(text_dict=_text_dict(), inputs=_runtime_inputs())
        capture = session.capture()
    assert len(capture.classifications) == 1
    assert capture.span_permutations[0].destination_to_source == (1, 0)


def test_plain_geometry_shuffle_is_an_exact_noop_and_aa_is_exact():
    model = _Model().eval()

    def run(mode):
        with torch.no_grad(), TokenGeometrySession(
            model,
            text_mode=TextMode.IDENTITY,
            geometry_mode=mode,
            seed=43,
        ):
            return model.decoder(
                text_dict=_text_dict(), inputs=_runtime_inputs()
            )["prediction"][0]

    identity_first = run(GeometryMode.ON)
    identity_second = run(GeometryMode.ON)
    shuffled = run(GeometryMode.CAMERA_SHUFFLE)
    assert torch.equal(identity_first, identity_second)
    assert torch.equal(identity_first, shuffled)
