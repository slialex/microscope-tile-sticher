"""Deterministic registration-image preprocessing and feature caching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm

from .models import TileInformation


@dataclass(frozen=True)
class PreparedTile:
    """A downsampled blue-channel tile and its cached registration evidence."""

    blue: np.ndarray
    normalized: np.ndarray
    scale_x: float
    scale_y: float
    information: TileInformation
    keypoints: tuple[Any, ...]
    descriptors: np.ndarray | None


@dataclass(frozen=True)
class PreparedBatch:
    """Prepared tiles in discovery order plus their shared source dimensions."""

    records: tuple[Any, ...]
    tiles: tuple[PreparedTile, ...]
    source_width: int
    source_height: int


def make_sift():
    """Create the single SIFT configuration used throughout graph stitching."""

    return cv2.SIFT_create(
        nfeatures=6000,
        contrastThreshold=0.012,
        edgeThreshold=14,
    )


def analyze_information(
    blue: np.ndarray,
    feature_count: int | None = None,
    *,
    sift=None,
) -> TileInformation:
    """Measure whether a registration image contains usable tissue structure."""

    if blue.ndim != 2:
        raise ValueError("information analysis requires a single-channel image")
    if blue.size == 0:
        raise ValueError("information analysis requires a non-empty image")

    values = blue.astype(np.float32, copy=False)
    p1, median, p99 = np.percentile(values, (1, 50, 99))
    dynamic_range = float(p99 - p1)
    gx = cv2.Sobel(values, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(values, cv2.CV_32F, 0, 1, ksize=3)
    gradient_energy = float(np.mean(cv2.magnitude(gx, gy)))

    if feature_count is None:
        keypoints = (sift or make_sift()).detect(blue, None)
        feature_count = len(keypoints)

    foreground_threshold = median + max(3.0, 0.15 * dynamic_range)
    foreground_fraction = float(np.mean(values > foreground_threshold))

    # A tile is considered blank only if all independent evidence sources fail.
    low_information = bool(
        dynamic_range < 6.0
        and gradient_energy < 2.0
        and feature_count < 4
    )
    return TileInformation(
        dynamic_range=dynamic_range,
        gradient_energy=gradient_energy,
        feature_count=int(feature_count),
        foreground_fraction=foreground_fraction,
        low_information=low_information,
    )


def prepare_array(
    image: np.ndarray,
    max_dimension: int,
    sift=None,
) -> PreparedTile:
    """Downsample one BGR source image and cache its registration features."""

    if max_dimension < 16:
        raise ValueError("registration max dimension must be at least 16")
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError("graph preprocessing requires a BGR image")
    height, width = image.shape[:2]
    if height < 1 or width < 1:
        raise ValueError("graph preprocessing requires a non-empty BGR image")

    scale = min(1.0, max_dimension / max(width, height))
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA,
    )
    blue = np.ascontiguousarray(resized[:, :, 0])
    p1, p99 = np.percentile(blue, (1, 99))
    normalized = np.clip(
        (blue.astype(np.float32) - float(p1)) / max(float(p99 - p1), 1.0),
        0.0,
        1.0,
    )

    detector = sift or make_sift()
    keypoints, descriptors = detector.detectAndCompute(blue, None)
    information = analyze_information(blue, len(keypoints))
    return PreparedTile(
        blue=blue,
        normalized=normalized,
        scale_x=resized_width / width,
        scale_y=resized_height / height,
        information=information,
        keypoints=tuple(keypoints),
        descriptors=descriptors,
    )


def load_prepared_tiles(
    records,
    max_dimension: int,
) -> PreparedBatch:
    """Read every source exactly once and prepare it in discovery order."""

    if max_dimension < 16:
        raise ValueError("registration max dimension must be at least 16")
    records = tuple(records)
    if not records:
        raise ValueError("No tile records supplied")

    detector = make_sift()
    prepared = []
    source_size = None
    for record in tqdm(records, desc="Reading graph tiles", unit="tile"):
        image = cv2.imread(str(record.path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read image: {record.path}")
        height, width = image.shape[:2]
        if source_size is None:
            source_size = (width, height)
        elif source_size != (width, height):
            raise ValueError("All source tiles must have the same dimensions")
        prepared.append(prepare_array(image, max_dimension, detector))

    source_width, source_height = source_size
    return PreparedBatch(
        records=records,
        tiles=tuple(prepared),
        source_width=source_width,
        source_height=source_height,
    )


def load_prepared_tile(record, max_dimension: int) -> PreparedTile:
    """Read and prepare one tile for a lazy higher-resolution retry."""

    image = cv2.imread(str(record.path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {record.path}")
    return prepare_array(image, max_dimension)
