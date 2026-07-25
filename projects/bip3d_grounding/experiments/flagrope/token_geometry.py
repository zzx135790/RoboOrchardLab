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

"""Pure category-span and proposal-geometry diagnostic utilities."""

from __future__ import annotations
import hashlib
import json
import random
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor

from robo_orchard_lab.dataset.embodiedscan.metrics import compute_iou3d
from robo_orchard_lab.models.bip3d.grounding_decoder.bbox3d_decoder import (
    decode_box,
)
from robo_orchard_lab.models.bip3d.grounding_decoder.utils import (
    get_positive_map,
)

__all__ = [
    "SpanPermutation",
    "build_category_positive_maps",
    "category_span_attention_metrics",
    "classifier_permutation_error",
    "factorial_interaction",
    "length_preserving_span_permutation",
    "match_final_queries",
    "max_abs_difference",
    "permute_span_features",
    "proposal_trajectory_metrics",
    "token_spans_from_positive_map",
    "visible_camera_metrics",
]


@dataclass(frozen=True, slots=True)
class SpanPermutation:
    """Map each destination category span to an equal-length source span."""

    destination_to_source: tuple[int, ...]
    sha256: str


def build_category_positive_maps(
    char_spans: Sequence[Sequence[Sequence[Sequence[int]]]],
    text_dict: dict[str, Any],
) -> list[Tensor]:
    """Convert official character spans into normalized token maps.

    This deliberately delegates character-to-token boundary handling to
    BIP3D's canonical ``get_positive_map`` implementation.
    """

    maps = get_positive_map(char_spans, text_dict)
    for positive_map in maps:
        if positive_map.ndim != 2 or positive_map.shape[1] != text_dict[
            "embedded"
        ].shape[1]:
            raise ValueError("category positive map has an invalid shape")
        if torch.any(positive_map.sum(dim=-1) <= 0):
            raise ValueError("every category must map to at least one token")
    return maps


def token_spans_from_positive_map(
    positive_map: Tensor,
) -> tuple[tuple[int, ...], ...]:
    """Return ordered token indices for every category in a positive map."""

    if positive_map.ndim != 2:
        raise ValueError("positive_map must have shape [categories,tokens]")
    spans = tuple(
        tuple(torch.nonzero(row > 0, as_tuple=False).flatten().tolist())
        for row in positive_map
    )
    if any(not span for span in spans):
        raise ValueError("every category must contain at least one token")
    flattened = [token for span in spans for token in span]
    if len(flattened) != len(set(flattened)):
        raise ValueError("category token spans must not overlap")
    return spans


def length_preserving_span_permutation(
    spans: Sequence[Sequence[int]], seed: int
) -> SpanPermutation:
    """Build a deterministic derangement within each token-length group.

    Singleton length groups necessarily remain unchanged.  Every group with
    two or more categories is cyclically shifted after a seeded shuffle, so
    no category in that group maps to itself.
    """

    by_length: dict[int, list[int]] = {}
    for category_index, span in enumerate(spans):
        if not span:
            raise ValueError("category spans must not be empty")
        by_length.setdefault(len(span), []).append(category_index)
    destination_to_source = list(range(len(spans)))
    generator = random.Random(int(seed))
    for group in by_length.values():
        if len(group) < 2:
            continue
        shuffled = list(group)
        generator.shuffle(shuffled)
        for destination, source in zip(
            shuffled, shuffled[1:] + shuffled[:1], strict=True
        ):
            destination_to_source[destination] = source
    payload = json.dumps(
        destination_to_source, separators=(",", ":")
    ).encode("ascii")
    return SpanPermutation(
        destination_to_source=tuple(destination_to_source),
        sha256=hashlib.sha256(payload).hexdigest(),
    )


def permute_span_features(
    features: Tensor,
    spans: Sequence[Sequence[int]],
    permutation: SpanPermutation,
) -> Tensor:
    """Copy source category features into destination spans.

    Tokens outside category spans, including ``[CLS]``, ``[SEP]``, and
    padding, are copied unchanged.  The input tensor is never mutated.
    """

    if features.ndim != 3:
        raise ValueError("features must have shape [batch,tokens,channels]")
    if len(spans) != len(permutation.destination_to_source):
        raise ValueError("span and permutation category counts disagree")
    output = features.clone()
    for destination, source in enumerate(
        permutation.destination_to_source
    ):
        destination_tokens = tuple(spans[destination])
        source_tokens = tuple(spans[source])
        if len(destination_tokens) != len(source_tokens):
            raise ValueError("span permutation must preserve token length")
        output[:, destination_tokens] = features[:, source_tokens]
    return output


def category_span_attention_metrics(
    attention: Tensor,
    positive_map: Tensor,
    matched_query_indices: Tensor,
    gt_labels: Tensor,
) -> dict[str, Any]:
    """Measure GT category rank and hard-distractor margin for proposals.

    Args:
        attention (Tensor): Head-averaged text attention with shape
            ``[layers,queries,tokens]``.
        positive_map (Tensor): Official normalized category-token map with
            shape ``[categories,tokens]``.
        matched_query_indices (Tensor): One frozen proposal index per GT box.
        gt_labels (Tensor): Category index for every GT box.

    Returns:
        dict[str, Any]: Layer summaries and per-object values.
    """

    if attention.ndim != 3:
        raise ValueError("attention must have shape [layers,queries,tokens]")
    if attention.shape[-1] != positive_map.shape[-1]:
        raise ValueError("attention and positive map token counts disagree")
    matched_query_indices = matched_query_indices.long().cpu()
    gt_labels = gt_labels.long().cpu()
    if matched_query_indices.numel() != gt_labels.numel():
        raise ValueError("each GT label must have one matched proposal")
    span_scores = torch.matmul(
        attention.float().cpu(), positive_map.float().cpu().transpose(0, 1)
    )
    layers = []
    for layer_index, layer_scores in enumerate(span_scores):
        reciprocal_ranks = []
        margins = []
        objects = []
        for object_index, (query_index, label) in enumerate(
            zip(matched_query_indices, gt_labels, strict=True)
        ):
            scores = layer_scores[int(query_index)]
            target = scores[int(label)]
            rank = 1 + int(torch.count_nonzero(scores > target))
            distractors = scores.clone()
            distractors[int(label)] = float("-inf")
            margin = target - distractors.max()
            reciprocal_ranks.append(1.0 / rank)
            margins.append(float(margin))
            objects.append(
                {
                    "object_index": object_index,
                    "query_index": int(query_index),
                    "category_index": int(label),
                    "reciprocal_rank": 1.0 / rank,
                    "gt_distractor_margin": float(margin),
                }
            )
        layers.append(
            {
                "layer": layer_index,
                "category_span_mrr": float(np.mean(reciprocal_ranks)),
                "gt_distractor_attention_margin": float(np.mean(margins)),
                "objects": objects,
            }
        )
    return {"layers": layers}


def match_final_queries(final_prediction: Tensor, gt_boxes: Tensor) -> Tensor:
    """Freeze one proposal per GT box using final-layer oriented 3D IoU."""

    if final_prediction.ndim != 2 or gt_boxes.ndim != 2:
        raise ValueError("predictions and GT boxes must be rank-two tensors")
    if len(gt_boxes) == 0:
        return torch.empty(0, dtype=torch.long)
    decoded = decode_box(final_prediction.float().cpu(), 0.1, 20)
    iou = compute_iou3d(decoded, gt_boxes.float().cpu())
    query_indices, gt_indices = linear_sum_assignment(-iou.numpy())
    by_gt = torch.full((len(gt_boxes),), -1, dtype=torch.long)
    by_gt[torch.as_tensor(gt_indices)] = torch.as_tensor(query_indices)
    if torch.any(by_gt < 0):
        raise ValueError("there are fewer proposals than GT boxes")
    return by_gt


def proposal_trajectory_metrics(
    predictions: Sequence[Tensor],
    classifications: Sequence[Tensor],
    positive_map: Tensor,
    gt_boxes: Tensor,
    gt_labels: Tensor,
    matched_query_indices: Tensor,
) -> dict[str, Any]:
    """Measure the same frozen proposals after every decoder refinement."""

    if len(predictions) != len(classifications):
        raise ValueError("prediction and classification layers disagree")
    gt_boxes = gt_boxes.float().cpu()
    gt_labels = gt_labels.long().cpu()
    queries = matched_query_indices.long().cpu()
    layers = []
    for layer_index, (prediction, classification) in enumerate(
        zip(predictions, classifications, strict=True)
    ):
        decoded = decode_box(prediction.float().cpu(), 0.1, 20)
        selected = decoded[queries]
        pairwise_iou = compute_iou3d(selected, gt_boxes)
        iou = pairwise_iou.diagonal()
        center_error = torch.linalg.vector_norm(
            selected[:, :3] - gt_boxes[:, :3], dim=-1
        )
        token_scores = classification.float().cpu().sigmoid()
        category_scores = token_scores @ positive_map.float().cpu().T
        gt_scores = category_scores[queries, gt_labels]
        layers.append(
            {
                "layer": layer_index,
                "mean_iou": float(iou.mean()),
                "mean_center_error_m": float(center_error.mean()),
                "mean_gt_score": float(gt_scores.mean()),
                "objects": [
                    {
                        "object_index": object_index,
                        "query_index": int(queries[object_index]),
                        "iou": float(iou[object_index]),
                        "center_error_m": float(center_error[object_index]),
                        "gt_score": float(gt_scores[object_index]),
                    }
                    for object_index in range(len(gt_boxes))
                ],
            }
        )
    return {"layers": layers}


def visible_camera_metrics(
    camera_mass: Tensor,
    matched_query_indices: Tensor,
    visible_instance_masks: Tensor,
) -> dict[str, float | int | None]:
    """Score proposal camera mass against annotated GT visibility.

    ``camera_mass`` has shape ``[layers,queries,cameras]`` and is expected to
    sum to one over cameras.  AUROC and the visible-minus-invisible mean mass
    gap are reported over frozen GT/proposal pairs.
    """

    if camera_mass.ndim != 3:
        raise ValueError(
            "camera_mass must have shape [layers,queries,cameras]"
        )
    visibility = visible_instance_masks.bool().cpu()
    queries = matched_query_indices.long().cpu()
    if visibility.shape != (len(queries), camera_mass.shape[-1]):
        raise ValueError("visibility shape does not match GT objects/cameras")
    layers = []
    for layer_index, layer_mass in enumerate(camera_mass.float().cpu()):
        scores = layer_mass[queries]
        positives = scores[visibility]
        negatives = scores[~visibility]
        if positives.numel() and negatives.numel():
            comparisons = positives[:, None] - negatives[None, :]
            auroc = float(
                ((comparisons > 0).float() + 0.5 * (comparisons == 0).float())
                .mean()
                .item()
            )
        else:
            auroc = None
        gaps = []
        visible_mass = []
        for object_scores, object_visibility in zip(
            scores, visibility, strict=True
        ):
            if object_visibility.any():
                visible_mass.append(float(object_scores[object_visibility].sum()))
            if object_visibility.any() and (~object_visibility).any():
                gaps.append(
                    float(
                        object_scores[object_visibility].mean()
                        - object_scores[~object_visibility].mean()
                    )
                )
        layers.append(
            {
                "layer": layer_index,
                "visible_camera_auroc": auroc,
                "visible_camera_mass_gap": (
                    float(np.mean(gaps)) if gaps else None
                ),
                "visible_camera_mass": (
                    float(np.mean(visible_mass)) if visible_mass else None
                ),
                "positive_camera_pairs": int(positives.numel()),
                "negative_camera_pairs": int(negatives.numel()),
            }
        )
    return {"layers": layers}


def factorial_interaction(
    identity_on: float,
    identity_off: float,
    permuted_on: float,
    permuted_off: float,
) -> float:
    """Return the declared text-by-geometry difference in differences."""

    return (identity_on - identity_off) - (permuted_on - permuted_off)


def max_abs_difference(first: Tensor, second: Tensor) -> float:
    """Compare non-finite entries exactly and finite entries numerically."""

    if first.shape != second.shape:
        raise ValueError("tensor shapes do not match")
    first = first.detach().cpu()
    second = second.detach().cpu()
    first_finite = torch.isfinite(first)
    second_finite = torch.isfinite(second)
    if not torch.equal(first_finite, second_finite):
        return float("inf")
    nonfinite = ~first_finite
    if nonfinite.any() and not torch.equal(
        first[nonfinite], second[nonfinite]
    ):
        return float("inf")
    if not first_finite.any():
        return 0.0
    return float((first[first_finite] - second[second_finite]).abs().max())


def classifier_permutation_error(
    identity_logits: Tensor,
    permuted_logits: Tensor,
    spans: Sequence[Sequence[int]],
    permutation: SpanPermutation,
) -> float:
    """Check that classifier logits follow the declared span permutation."""

    expected = permute_span_features(
        identity_logits.transpose(0, 1).unsqueeze(0), spans, permutation
    ).squeeze(0).transpose(0, 1)
    return max_abs_difference(expected, permuted_logits)
