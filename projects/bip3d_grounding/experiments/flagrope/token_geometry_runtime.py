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

"""Scoped runtime hooks for BIP3D token-geometry causal diagnostics."""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from types import TracebackType
from typing import Any

import torch
from torch import Tensor, nn

from projects.bip3d_grounding.experiments.flagrope.token_geometry import (
    SpanPermutation,
    build_category_positive_maps,
    length_preserving_span_permutation,
    permute_span_features,
    token_spans_from_positive_map,
)
from projects.bip3d_grounding.plugins.flagrope.camera import (
    CameraFlagRoPEFusion,
)

__all__ = [
    "GeometryMode",
    "TextMode",
    "TokenGeometryCapture",
    "TokenGeometrySession",
]


class TextMode(str, Enum):
    """Text-side diagnostic intervention."""

    IDENTITY = "text_identity"
    CROSS_SPAN_PERMUTE = "cross_span_permute"
    CLASSIFIER_SPAN_PERMUTE = "classifier_span_permute"


class GeometryMode(str, Enum):
    """Camera FlagRoPE diagnostic intervention."""

    OFF = "geometry_off"
    ON = "geometry_on"
    CAMERA_SHUFFLE = "camera_shuffle"
    PROPOSAL_SHUFFLE = "proposal_shuffle"


@dataclass(slots=True)
class TokenGeometryCapture:
    """Detached outputs captured from one BIP3D forward pass."""

    positive_maps: list[Tensor]
    token_spans: list[tuple[tuple[int, ...], ...]]
    span_permutations: list[SpanPermutation]
    text_attention: dict[int, Tensor]
    camera_mass: dict[int, Tensor]
    decoder_anchors: dict[int, Tensor]
    predictions: list[Tensor]
    classifications: list[Tensor]
    camera_permutations: dict[int, Tensor]
    proposal_permutations: dict[int, Tensor]
    text_token_mask: Tensor | None
    input_ids: Tensor | None


class TokenGeometrySession:
    """Capture and intervene on one model forward without changing its API.

    The model must expose a BIP3D decoder with ``operation_order`` and
    ``layers``.  Enter the session, execute exactly one forward pass, then call
    :meth:`capture`.  All hooks and temporary module state are restored on
    exit, including exceptional exits.

    Args:
        model (nn.Module): BIP3D model to instrument.
        text_mode (TextMode): Text intervention applied in decoder-only paths.
        geometry_mode (GeometryMode): Camera fusion intervention.
        seed (int): Deterministic intervention seed.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        text_mode: TextMode | str,
        geometry_mode: GeometryMode | str,
        seed: int,
    ) -> None:
        self.model = model
        self.decoder = model.decoder
        self.text_mode = TextMode(text_mode)
        self.geometry_mode = GeometryMode(geometry_mode)
        self.seed = int(seed)
        self._handles: list[Any] = []
        self._fusion_state: list[
            tuple[nn.Module, CameraFlagRoPEFusion, float, bool, bool]
        ] = []
        self._positive_maps: list[Tensor] = []
        self._token_spans: list[tuple[tuple[int, ...], ...]] = []
        self._span_permutations: list[SpanPermutation] = []
        self._text_attention: dict[int, Tensor] = {}
        self._camera_mass: dict[int, Tensor] = {}
        self._decoder_anchors: dict[int, Tensor] = {}
        self._predictions: list[Tensor] = []
        self._classifications: list[Tensor] = []
        self._camera_permutations: dict[int, Tensor] = {}
        self._proposal_permutations: dict[int, Tensor] = {}
        self._text_token_mask: Tensor | None = None
        self._input_ids: Tensor | None = None
        self._entered = False
        self._forward_count = 0

    def __enter__(self) -> "TokenGeometrySession":
        if self._entered:
            raise RuntimeError("TokenGeometrySession cannot be re-entered")
        self._entered = True
        operations = list(
            zip(
                self.decoder.operation_order,
                self.decoder.layers,
                strict=False,
            )
        )
        text_layers = [
            layer for op, layer in operations if op == "text_cross_attn"
        ]
        refine_layers = [layer for op, layer in operations if op == "refine"]
        graph_layers = [layer for op, layer in operations if op == "gnn"]
        deformable_layers = [
            layer
            for op, layer in operations
            if op == "deformable"
            and isinstance(
                getattr(layer, "camera_flagrope", None), CameraFlagRoPEFusion
            )
        ]
        if not text_layers or not refine_layers:
            raise RuntimeError(
                "BIP3D decoder text/refine layers were not found"
            )
        self._handles.append(
            self.decoder.register_forward_pre_hook(
                self._prepare_text_protocol, with_kwargs=True
            )
        )
        self._handles.append(
            self.decoder.register_forward_hook(
                self._capture_decoder_output, with_kwargs=True
            )
        )
        for layer_index, layer in enumerate(text_layers):
            self._handles.append(
                layer.register_forward_pre_hook(
                    self._text_cross_pre_hook, with_kwargs=True
                )
            )
            self._handles.append(
                layer.attn.register_forward_hook(
                    self._make_text_attention_hook(layer_index)
                )
            )
        if self.text_mode is TextMode.CLASSIFIER_SPAN_PERMUTE:
            for layer in refine_layers:
                self._handles.append(
                    layer.register_forward_pre_hook(
                        self._classifier_pre_hook, with_kwargs=True
                    )
                )
        for layer_index, layer in enumerate(graph_layers):
            self._handles.append(
                layer.register_forward_pre_hook(
                    self._make_anchor_hook(layer_index), with_kwargs=True
                )
            )
        for layer_index, layer in enumerate(deformable_layers):
            fusion = layer.camera_flagrope
            self._fusion_state.append(
                (
                    layer,
                    fusion,
                    fusion.geometry_strength,
                    bool(getattr(layer, "diagnostic_enabled", False)),
                    fusion.diagnostic_enabled,
                )
            )
            layer.diagnostic_enabled = True
            fusion.diagnostic_enabled = True
            fusion.set_geometry_strength(
                0.0 if self.geometry_mode is GeometryMode.OFF else 1.0
            )
            self._handles.append(
                fusion.register_forward_pre_hook(
                    self._make_geometry_hook(layer_index), with_kwargs=True
                )
            )
            self._handles.append(
                fusion.register_forward_hook(
                    self._make_camera_attention_hook(layer_index),
                    with_kwargs=True,
                )
            )
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        for handle in reversed(self._handles):
            handle.remove()
        self._handles.clear()
        for (
            layer,
            fusion,
            strength,
            layer_diagnostic_enabled,
            fusion_diagnostic_enabled,
        ) in self._fusion_state:
            layer.diagnostic_enabled = layer_diagnostic_enabled
            fusion.set_geometry_strength(strength)
            fusion.diagnostic_enabled = fusion_diagnostic_enabled
        self._fusion_state.clear()
        self._entered = False

    def capture(self) -> TokenGeometryCapture:
        """Return detached diagnostic data after the session forward."""

        if self._forward_count != 1:
            raise RuntimeError(
                "TokenGeometrySession requires exactly one decoder forward"
            )
        if not self._positive_maps or not self._predictions:
            raise RuntimeError("diagnostic capture is incomplete")
        return TokenGeometryCapture(
            positive_maps=self._positive_maps,
            token_spans=self._token_spans,
            span_permutations=self._span_permutations,
            text_attention=self._text_attention,
            camera_mass=self._camera_mass,
            decoder_anchors=self._decoder_anchors,
            predictions=self._predictions,
            classifications=self._classifications,
            camera_permutations=self._camera_permutations,
            proposal_permutations=self._proposal_permutations,
            text_token_mask=self._text_token_mask,
            input_ids=self._input_ids,
        )

    def _prepare_text_protocol(self, module, args, kwargs):
        self._forward_count += 1
        if self._forward_count != 1:
            raise RuntimeError(
                "one TokenGeometrySession may capture one forward"
            )
        text_dict = kwargs.get("text_dict")
        inputs = kwargs.get("inputs")
        if text_dict is None or inputs is None:
            raise RuntimeError("decoder text_dict and inputs are required")
        positive_maps = build_category_positive_maps(
            inputs["tokens_positive"], text_dict
        )
        self._positive_maps = [
            item.detach().float().cpu() for item in positive_maps
        ]
        self._token_spans = [
            token_spans_from_positive_map(item) for item in positive_maps
        ]
        self._span_permutations = [
            length_preserving_span_permutation(spans, self.seed + batch_index)
            for batch_index, spans in enumerate(self._token_spans)
        ]
        self._text_token_mask = text_dict["text_token_mask"].detach().cpu()
        tokenized = text_dict.get("tokenized")
        input_ids = getattr(tokenized, "input_ids", None)
        self._input_ids = (
            input_ids.detach().cpu() if torch.is_tensor(input_ids) else None
        )
        return args, kwargs

    def _permute_batch_features(self, features: Tensor) -> Tensor:
        if len(self._token_spans) != features.shape[0]:
            raise RuntimeError(
                "text protocol batch size changed inside decoder"
            )
        return torch.cat(
            [
                permute_span_features(
                    features[index : index + 1],
                    self._token_spans[index],
                    self._span_permutations[index],
                )
                for index in range(features.shape[0])
            ],
            dim=0,
        )

    def _text_cross_pre_hook(self, module, args, kwargs):
        if self.text_mode is not TextMode.CROSS_SPAN_PERMUTE:
            return args, kwargs
        updated = dict(kwargs)
        key = updated.get("key")
        value = updated.get("value")
        if key is None or value is None:
            raise RuntimeError("text cross-attention key/value are required")
        updated["key"] = self._permute_batch_features(key)
        updated["value"] = self._permute_batch_features(value)
        return args, updated

    def _classifier_pre_hook(self, module, args, kwargs):
        updated = dict(kwargs)
        text_feature = updated.get("text_feature")
        if text_feature is None:
            raise RuntimeError("refine classifier text_feature is required")
        updated["text_feature"] = self._permute_batch_features(text_feature)
        return args, updated

    def _make_text_attention_hook(self, layer_index: int):
        def capture(module, args, output):
            weights = output[1]
            if weights is None or weights.ndim != 3:
                raise RuntimeError("expected head-averaged [B,Q,T] attention")
            self._text_attention[layer_index] = weights.detach().float().cpu()

        return capture

    def _make_anchor_hook(self, layer_index: int):
        def capture(module, args, kwargs):
            context = kwargs.get("decoder_context")
            if context is not None:
                self._decoder_anchors[layer_index] = (
                    context.anchors.detach().float().cpu()
                )
            return args, kwargs

        return capture

    @staticmethod
    def _deterministic_permutation(
        size: int, seed: int, device: torch.device
    ) -> Tensor:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        return torch.randperm(size, generator=generator).to(device)

    def _make_geometry_hook(self, layer_index: int):
        def intervene(module, args, kwargs):
            if len(args) < 3:
                raise RuntimeError(
                    "camera fusion positional inputs are required"
                )
            updated = list(args)
            if self.geometry_mode is GeometryMode.CAMERA_SHUFFLE:
                world_to_camera_mat = updated[2]
                permutation = self._deterministic_permutation(
                    world_to_camera_mat.shape[1],
                    self.seed + 1009 * layer_index,
                    world_to_camera_mat.device,
                )
                updated[2] = world_to_camera_mat.index_select(1, permutation)
                self._camera_permutations[layer_index] = permutation.cpu()
            elif self.geometry_mode is GeometryMode.PROPOSAL_SHUFFLE:
                anchors = updated[1]
                permutation = self._deterministic_permutation(
                    anchors.shape[1],
                    self.seed + 1009 * layer_index,
                    anchors.device,
                )
                updated[1] = anchors.index_select(1, permutation)
                self._proposal_permutations[layer_index] = permutation.cpu()
            return tuple(updated), kwargs

        return intervene

    def _make_camera_attention_hook(self, layer_index: int):
        def capture(module, args, kwargs, output):
            probabilities = (module.last_diagnostics or {}).get(
                "attention_probabilities"
            )
            if probabilities is None:
                raise RuntimeError(
                    "camera attention diagnostics were not captured"
                )
            batch_size, num_queries, num_cameras = args[0].shape[:3]
            shaped = probabilities.unflatten(0, (batch_size, num_queries))
            if (
                shaped.shape[2] != num_cameras
                or shaped.shape[-1] != num_cameras
            ):
                raise RuntimeError(
                    "camera attention shape does not match summaries"
                )
            mass = shaped.mean(dim=(2, 3, 4))
            self._camera_mass[layer_index] = mass.detach().float().cpu()

        return capture

    def _capture_decoder_output(self, module, args, kwargs, output):
        self._predictions = [
            item.detach().float().cpu() for item in output["prediction"]
        ]
        self._classifications = [
            item.detach().float().cpu() for item in output["classification"]
        ]
