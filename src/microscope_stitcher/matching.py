"""Independent translation-only matchers and image-evidence verification."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import cv2
import numpy as np

from .models import GraphOptions, Translation
from .preprocess import PreparedTile


@dataclass(frozen=True)
class MatchEvidence:
    method: str
    translation: Translation
    score: float
    inlier_count: int = 0
    mad_px: float = math.inf
    overlap_pixels: int = 0
    edge_clipped: bool = False
    accepted: bool = False
    reason: str = "unverified"
    phase_response: float = 0.0
    verification_ncc: float = float("-inf")


@dataclass(frozen=True)
class Verification:
    ncc: float
    signal_pixels: int
    accepted: bool
    reason: str


def _failed(method: str, reason: str, **values) -> MatchEvidence:
    return MatchEvidence(
        method=method,
        translation=Translation(0.0, 0.0),
        score=0.0,
        accepted=False,
        reason=reason,
        **values,
    )


def _source_shape(tile: PreparedTile) -> tuple[int, int]:
    height, width = tile.blue.shape
    return (
        max(1, round(height / tile.scale_y)),
        max(1, round(width / tile.scale_x)),
    )


def _overlap_pixels(
    first_shape: tuple[int, int],
    second_shape: tuple[int, int],
    translation: Translation,
) -> int:
    first_height, first_width = first_shape
    second_height, second_width = second_shape
    left = max(0.0, translation.dx)
    top = max(0.0, translation.dy)
    right = min(float(first_width), translation.dx + second_width)
    bottom = min(float(first_height), translation.dy + second_height)
    return max(0, round(right - left)) * max(0, round(bottom - top))


def match_sift_translation(
    first: PreparedTile,
    second: PreparedTile,
    *,
    direction: int = 0,
    options: GraphOptions | None = None,
) -> MatchEvidence:
    """Cluster SIFT displacements without fitting rotation or scale."""

    options = options or GraphOptions()
    if direction not in {-1, 0, 1}:
        raise ValueError("SIFT snake direction must be -1, 0, or 1")
    if first.descriptors is None or second.descriptors is None:
        return _failed("sift", "insufficient_features")
    if len(first.keypoints) < 2 or len(second.keypoints) < 2:
        return _failed("sift", "insufficient_features")

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    neighbors = matcher.knnMatch(first.descriptors, second.descriptors, k=2)
    vectors = []
    for pair in neighbors:
        if len(pair) < 2:
            continue
        best, runner_up = pair
        if best.distance >= options.feature_ratio * runner_up.distance:
            continue
        first_point = first.keypoints[best.queryIdx].pt
        second_point = second.keypoints[best.trainIdx].pt
        dx = (first_point[0] - second_point[0]) / first.scale_x
        dy = (first_point[1] - second_point[1]) / first.scale_y
        vectors.append((dx, dy))

    if not vectors:
        return _failed("sift", "no_ratio_matches")
    vectors_array = np.asarray(vectors, dtype=np.float64)
    source_height, source_width = _source_shape(first)
    bin_size = max(8.0, 0.002 * source_width)
    if direction:
        vectors_array = vectors_array[
            direction * vectors_array[:, 0] >= -bin_size
        ]
    if len(vectors_array) == 0:
        return _failed("sift", "wrong_snake_direction")

    bins = np.floor(vectors_array / bin_size + 0.5).astype(np.int64)
    unique_bins, counts = np.unique(bins, axis=0, return_counts=True)
    winning_bin = unique_bins[int(np.argmax(counts))]
    center = winning_bin.astype(np.float64) * bin_size
    inlier_mask = np.all(np.abs(vectors_array - center) <= 2 * bin_size, axis=1)
    cluster = vectors_array[inlier_mask]
    translation_values = np.median(cluster, axis=0)
    radial_errors = np.linalg.norm(cluster - translation_values, axis=1)
    mad_px = float(np.median(radial_errors))
    translation = Translation(
        float(translation_values[0]), float(translation_values[1])
    )
    accepted = bool(
        len(cluster) >= options.feature_min_inliers
        and mad_px <= options.feature_max_mad_px
    )
    reason = "accepted" if accepted else (
        "insufficient_inliers"
        if len(cluster) < options.feature_min_inliers
        else "displacement_scatter"
    )
    score = float(
        min(1.0, len(cluster) / max(50, options.feature_min_inliers))
        * math.exp(-mad_px / max(bin_size, 1.0))
    )
    return MatchEvidence(
        method="sift",
        translation=translation,
        score=score,
        inlier_count=int(len(cluster)),
        mad_px=mad_px,
        overlap_pixels=_overlap_pixels(
            _source_shape(first), _source_shape(second), translation
        ),
        accepted=accepted,
        reason=reason,
    )


def match_phase_translation(
    first: PreparedTile,
    second: PreparedTile,
    *,
    options: GraphOptions | None = None,
) -> MatchEvidence:
    """Estimate translation from high-pass phase correlation."""

    options = options or GraphOptions()
    if first.normalized.shape != second.normalized.shape:
        raise ValueError("phase images must have equal dimensions")
    first_values = first.normalized.astype(np.float32, copy=False)
    second_values = second.normalized.astype(np.float32, copy=False)
    first_high = first_values - cv2.GaussianBlur(first_values, (0, 0), 3.0)
    second_high = second_values - cv2.GaussianBlur(second_values, (0, 0), 3.0)
    height, width = first_high.shape
    window = cv2.createHanningWindow((width, height), cv2.CV_32F)
    shift, response = cv2.phaseCorrelate(first_high, second_high, window)
    values = np.asarray([shift[0], shift[1], response], dtype=np.float64)
    if not np.isfinite(values).all():
        return _failed("phase", "nonfinite_phase")
    translation = Translation(
        -float(shift[0]) / first.scale_x,
        -float(shift[1]) / first.scale_y,
    )
    accepted = bool(response >= options.phase_min_response)
    return MatchEvidence(
        method="phase",
        translation=translation,
        score=float(max(0.0, min(1.0, response))),
        overlap_pixels=_overlap_pixels(
            _source_shape(first), _source_shape(second), translation
        ),
        accepted=accepted,
        reason="accepted" if accepted else "weak_phase_response",
        phase_response=float(response),
    )


def match_m2(
    first: PreparedTile,
    second: PreparedTile,
    *,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    translation_module: Any | None = None,
) -> MatchEvidence:
    """Call the verified m2stitch 0.7.2 private translation API."""

    if first.normalized.shape != second.normalized.shape:
        raise ValueError("m2stitch pair images must have equal dimensions")
    if translation_module is None:
        try:
            from m2stitch import _translation_computation as translation_module
        except (ImportError, AttributeError) as error:
            raise RuntimeError(
                "m2stitch 0.7.2 translation API is unavailable"
            ) from error

    height, width = first.normalized.shape
    xmin = max(-width + 1, math.ceil(x_bounds[0] * first.scale_x))
    xmax = min(width - 1, math.floor(x_bounds[1] * first.scale_x))
    ymin = max(-height + 1, math.ceil(y_bounds[0] * first.scale_y))
    ymax = min(height - 1, math.floor(y_bounds[1] * first.scale_y))
    if xmin > xmax or ymin > ymax:
        return _failed("m2", "empty_search_bounds")

    first_values = first.normalized.astype(np.float32, copy=False)
    second_values = second.normalized.astype(np.float32, copy=False)
    matrix = translation_module.pcm(first_values, second_values)
    rows, cols, _ = translation_module.multi_peak_max(matrix)
    try:
        ncc, matched_y, matched_x = translation_module.interpret_translation(
            first_values,
            second_values,
            rows,
            cols,
            ymin,
            ymax,
            xmin,
            xmax,
            n=100,
        )
    except AssertionError:
        return _failed("m2", "no_valid_pcm_peak")
    values = np.asarray([ncc, matched_x, matched_y], dtype=np.float64)
    if not np.isfinite(values).all():
        return _failed("m2", "nonfinite_m2_result")

    translation = Translation(
        float(matched_x) / first.scale_x,
        float(matched_y) / first.scale_y,
    )
    edge_margin_x = max(1.0, 0.02 * max(1, xmax - xmin))
    edge_margin_y = max(1.0, 0.02 * max(1, ymax - ymin))
    edge_clipped = bool(
        min(abs(matched_x - xmin), abs(matched_x - xmax)) <= edge_margin_x
        or min(abs(matched_y - ymin), abs(matched_y - ymax)) <= edge_margin_y
    )
    accepted = bool(ncc > 0.0 and not edge_clipped)
    reason = "accepted" if accepted else (
        "search_edge" if edge_clipped else "nonpositive_ncc"
    )
    return MatchEvidence(
        method="m2",
        translation=translation,
        score=float(ncc),
        overlap_pixels=_overlap_pixels(
            _source_shape(first), _source_shape(second), translation
        ),
        edge_clipped=edge_clipped,
        accepted=accepted,
        reason=reason,
    )


def _overlap_crops(
    first: np.ndarray,
    second: np.ndarray,
    translation: Translation,
) -> tuple[np.ndarray, np.ndarray] | None:
    shift_x = int(round(translation.dx))
    shift_y = int(round(translation.dy))
    left = max(0, shift_x)
    top = max(0, shift_y)
    right = min(first.shape[1], shift_x + second.shape[1])
    bottom = min(first.shape[0], shift_y + second.shape[0])
    if right <= left or bottom <= top:
        return None
    return (
        first[top:bottom, left:right],
        second[
            top - shift_y : bottom - shift_y,
            left - shift_x : right - shift_x,
        ],
    )


def verify_translation(
    first: np.ndarray,
    second: np.ndarray,
    translation: Translation,
    *,
    minimum_signal_pixels: int = 64,
    minimum_ncc: float = 0.10,
) -> Verification:
    """Verify a translation on the real overlap without rewarding background."""

    if first.ndim != 2 or second.ndim != 2:
        raise ValueError("translation verification requires blue-channel images")
    crops = _overlap_crops(first, second, translation)
    if crops is None:
        return Verification(float("-inf"), 0, False, "no_geometric_overlap")
    first_crop, second_crop = crops
    first_values = first_crop.astype(np.float32)
    second_values = second_crop.astype(np.float32)

    def signal_mask(values):
        p1, median, p99 = np.percentile(values, (1, 50, 99))
        threshold = median + max(3.0, 0.10 * float(p99 - p1))
        return values > threshold

    signal = signal_mask(first_values) & signal_mask(second_values)
    signal_pixels = int(signal.sum())
    if signal_pixels < minimum_signal_pixels:
        return Verification(
            float("-inf"), signal_pixels, False, "no_signal_overlap"
        )

    first_high = first_values - cv2.GaussianBlur(first_values, (0, 0), 3.0)
    second_high = second_values - cv2.GaussianBlur(second_values, (0, 0), 3.0)
    first_vector = first_high[signal].astype(np.float64)
    second_vector = second_high[signal].astype(np.float64)
    first_vector -= first_vector.mean()
    second_vector -= second_vector.mean()
    denominator = float(
        np.sqrt(
            np.dot(first_vector, first_vector)
            * np.dot(second_vector, second_vector)
        )
    )
    if denominator <= 0:
        return Verification(float("-inf"), signal_pixels, False, "flat_signal")
    ncc = float(np.dot(first_vector, second_vector) / denominator)
    accepted = bool(ncc >= minimum_ncc)
    return Verification(
        ncc,
        signal_pixels,
        accepted,
        "accepted" if accepted else "low_verification_ncc",
    )
