"""Deterministic synthetic snake acquisitions used by public tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


TILE_WIDTH = 240
TILE_HEIGHT = 180


def _textured_canvas() -> np.ndarray:
    rng = np.random.default_rng(20260722)
    canvas = np.full((480, 840, 3), 12, np.uint8)
    for _ in range(3200):
        x = int(rng.integers(4, canvas.shape[1] - 4))
        y = int(rng.integers(4, canvas.shape[0] - 4))
        radius = int(rng.integers(1, 4))
        value = int(rng.integers(45, 250))
        cv2.circle(canvas, (x, y), radius, (value, 12, 12), -1)
    for index in range(18):
        start = (int(rng.integers(0, 760)), int(rng.integers(0, 440)))
        end = (start[0] + int(rng.integers(20, 70)), start[1] + 20)
        cv2.line(canvas, start, end, (120 + index * 5, 12, 12), 2)
    return canvas


def create_synthetic_acquisition(base_dir: Path) -> list[Path]:
    """Write three ragged rows, including variable overlap and one wide gap."""

    canvas = _textured_canvas()
    physical_origins = {
        "R01": [(0, 4), (150, 6), (320, 3), (470, 7)],
        "R02": [(40, 124), (210, 122), (380, 126)],
        "R03": [(0, 244), (150, 247), (390, 242), (540, 245)],
    }
    written: list[Path] = []
    for row_index, (row_name, origins) in enumerate(physical_origins.items()):
        acquisition = origins if row_index % 2 == 0 else list(reversed(origins))
        row_dir = base_dir / row_name
        row_dir.mkdir(parents=True)
        for tile_index, (x, y) in enumerate(acquisition, start=1):
            tile = canvas[y : y + TILE_HEIGHT, x : x + TILE_WIDTH].copy()
            path = row_dir / f"tile_{tile_index:03d}.jpg"
            if not cv2.imwrite(
                str(path), tile, [cv2.IMWRITE_JPEG_QUALITY, 96]
            ):
                raise OSError(f"Cannot write synthetic tile: {path}")
            written.append(path)
    return written
