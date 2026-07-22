"""Validated graph outputs, atomic writers, and masked diagnostic previews."""

from __future__ import annotations

import os
from pathlib import Path
import uuid

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from .models import Translation


def ensure_replaceable(path: Path, force: bool = False) -> None:
    """Reject an existing output unless replacement was explicitly allowed."""

    if path.exists() and not force:
        raise FileExistsError(
            f"Output already exists: {path}. Use --force to replace it."
        )


POSITION_COLUMNS = (
    "relative_path", "row", "col", "tile_index", "segment_id",
    "segment_local_x", "segment_local_y", "segment_global_x",
    "segment_global_y", "x", "y", "width", "height", "registration_x",
    "registration_y", "scale_x", "scale_y", "rotation", "incoming_status",
    "confidence_tier", "inferred", "match_sources",
)


def build_positions_table(
    segments,
    solved_offsets: dict[str, Translation],
    links,
    scales: dict[str, tuple[float, float]],
    width: int,
    height: int,
) -> pd.DataFrame:
    """Assemble exact and integer coordinates, then shift the mosaic nonnegative."""

    incoming = {link.second_path: link for link in links}
    raw = []
    for segment in segments:
        offset = solved_offsets[segment.id]
        for record in segment.records:
            path = record.relative_path
            local_x, local_y = segment.local_positions[path]
            link = incoming.get(path)
            scale_x, scale_y = scales[path]
            raw.append(
                dict(
                    relative_path=path,
                    row=record.row,
                    col=record.col,
                    tile_index=record.tile_index,
                    segment_id=segment.id,
                    segment_local_x=float(local_x),
                    segment_local_y=float(local_y),
                    raw_global_x=float(offset.dx),
                    raw_global_y=float(offset.dy),
                    raw_x=float(local_x + offset.dx),
                    raw_y=float(local_y + offset.dy),
                    width=int(width),
                    height=int(height),
                    scale_x=float(scale_x),
                    scale_y=float(scale_y),
                    incoming_status="anchor" if link is None else link.status,
                    confidence_tier="anchor" if link is None else link.confidence_tier,
                    inferred=False if link is None else bool(link.inferred),
                    match_sources="" if link is None else ",".join(link.match_sources),
                )
            )
    if not raw:
        raise ValueError("cannot build an empty graph position table")
    shift_x = -min(value["raw_x"] for value in raw)
    shift_y = -min(value["raw_y"] for value in raw)
    rows = []
    for value in raw:
        registration_x = value.pop("raw_x") + shift_x
        registration_y = value.pop("raw_y") + shift_y
        segment_global_x = value.pop("raw_global_x") + shift_x
        segment_global_y = value.pop("raw_global_y") + shift_y
        rows.append(
            {
                **value,
                "segment_global_x": segment_global_x,
                "segment_global_y": segment_global_y,
                "x": int(round(registration_x)),
                "y": int(round(registration_y)),
                "registration_x": registration_x,
                "registration_y": registration_y,
                "rotation": 0.0,
            }
        )
    table = pd.DataFrame(rows)
    return table.loc[:, POSITION_COLUMNS]


def validate_positions_table(table: pd.DataFrame, expected_paths=None) -> None:
    missing = set(POSITION_COLUMNS).difference(table.columns)
    if missing:
        raise ValueError(f"position table missing columns: {sorted(missing)}")
    if table["relative_path"].duplicated().any():
        raise ValueError("position table contains duplicate source paths")
    if expected_paths is not None and set(table["relative_path"]) != set(expected_paths):
        raise ValueError("position table paths do not match discovered source images")
    numeric = [
        "segment_local_x", "segment_local_y", "segment_global_x",
        "segment_global_y", "x", "y", "width", "height",
        "registration_x", "registration_y", "scale_x", "scale_y", "rotation",
    ]
    if not np.isfinite(table[numeric].to_numpy(dtype=np.float64)).all():
        raise ValueError("position table coordinates must be finite")
    if (table[["x", "y"]] < 0).any().any():
        raise ValueError("position table integer coordinates must be nonnegative")
    if not np.allclose(table["rotation"], 0):
        raise ValueError("graph position rotation must remain zero")
    if (table[["width", "height", "scale_x", "scale_y"]] <= 0).any().any():
        raise ValueError("position dimensions and scales must be positive")
    for segment_id, group in table.groupby("segment_id"):
        dx = group["registration_x"] - group["segment_local_x"]
        dy = group["registration_y"] - group["segment_local_y"]
        if dx.max() - dx.min() > 1e-6 or dy.max() - dy.min() > 1e-6:
            raise ValueError(f"segment {segment_id} violates rigid translation")


def validate_final_row_order(table: pd.DataFrame) -> None:
    """Require final row medians—not arbitrary segment anchors—to descend."""

    medians = (
        table.groupby("row", sort=True)["registration_y"].median().items()
    )
    previous = None
    for row, median_y in medians:
        if previous is not None and median_y <= previous[1]:
            raise ValueError(
                f"final row order invalid: row {row} is not below row {previous[0]}"
            )
        previous = (row, float(median_y))


def build_masked_preview(
    base_dir: Path,
    table: pd.DataFrame,
    *,
    max_dimension: int,
    background_threshold: int,
) -> np.ndarray:
    """Maximum-composite real signal while suppressing camera background."""

    canvas_width = int((table["x"] + table["width"]).max())
    canvas_height = int((table["y"] + table["height"]).max())
    scale = min(1.0, max_dimension / max(canvas_width, canvas_height))
    output_width = max(1, round(canvas_width * scale))
    output_height = max(1, round(canvas_height * scale))
    canvas = np.zeros((output_height, output_width, 3), np.uint8)
    for row in tqdm(
        tuple(table.itertuples(index=False)),
        desc="Building graph preview",
        unit="tile",
    ):
        image = cv2.imread(str(base_dir / row.relative_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read image: {base_dir / row.relative_path}")
        tile_width = max(1, round(row.width * scale))
        tile_height = max(1, round(row.height * scale))
        resized = cv2.resize(
            image, (tile_width, tile_height), interpolation=cv2.INTER_AREA
        )
        left = round(row.x * scale)
        top = round(row.y * scale)
        right = min(output_width, left + tile_width)
        bottom = min(output_height, top + tile_height)
        resized = resized[: bottom - top, : right - left]
        mask = np.max(resized, axis=2) > background_threshold
        target = canvas[top:bottom, left:right]
        target[mask] = np.maximum(target[mask], resized[mask])
    return canvas


def build_labeled_preview(preview: np.ndarray, table: pd.DataFrame) -> np.ndarray:
    labeled = preview.copy()
    scale_x = preview.shape[1] / max(1, int((table["x"] + table["width"]).max()))
    scale_y = preview.shape[0] / max(1, int((table["y"] + table["height"]).max()))
    colors = [(0, 255, 255), (0, 200, 0), (255, 128, 0), (255, 0, 255)]
    for row in table.itertuples(index=False):
        left, top = round(row.x * scale_x), round(row.y * scale_y)
        right = round((row.x + row.width) * scale_x) - 1
        bottom = round((row.y + row.height) * scale_y) - 1
        color = colors[int(row.row) % len(colors)]
        cv2.rectangle(labeled, (left, top), (right, bottom), color, 1)
        cv2.putText(
            labeled,
            f"R{int(row.row) + 1:02d} T{int(row.tile_index):03d}",
            (left + 3, min(labeled.shape[0] - 3, top + 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            color,
            1,
            cv2.LINE_AA,
        )
    return labeled


def _temporary_sibling(path: Path) -> Path:
    return path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")


def atomic_write_csv(table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_sibling(path)
    try:
        table.to_csv(temporary, index=False)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_write_image(image: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_sibling(path).with_suffix(path.suffix)
    try:
        if not cv2.imwrite(str(temporary), image):
            raise ValueError(f"Cannot write image: {temporary}")
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_sibling(path)
    try:
        temporary.write_text(text, encoding="utf-8")
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()
