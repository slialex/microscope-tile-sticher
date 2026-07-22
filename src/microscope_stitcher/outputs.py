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


def resolve_source(base_dir: Path, relative_path: str) -> Path:
    """Resolve one recorded source path without allowing directory traversal."""

    base = Path(base_dir).resolve()
    source = (base / relative_path).resolve()
    try:
        source.relative_to(base)
    except ValueError as error:
        raise ValueError(
            f"Source path resolves outside dataset: {relative_path}"
        ) from error
    return source


def validate_positions_table(
    table: pd.DataFrame,
    expected_paths=None,
    *,
    base_dir: Path | None = None,
) -> None:
    missing = set(POSITION_COLUMNS).difference(table.columns)
    if missing:
        raise ValueError(f"position table missing columns: {sorted(missing)}")
    if table["relative_path"].duplicated().any():
        raise ValueError("position table contains duplicate source paths")
    if expected_paths is not None and set(table["relative_path"]) != set(expected_paths):
        raise ValueError("position table paths do not match discovered source images")
    if base_dir is not None:
        for relative_path in table["relative_path"]:
            resolve_source(base_dir, str(relative_path))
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


def _ensure_output_outside_source_rows(base_dir: Path, output_path: Path) -> None:
    target = output_path.resolve()
    for row_dir in base_dir.resolve().iterdir():
        if not row_dir.is_dir():
            continue
        name = row_dir.name
        if len(name) < 2 or name[0].upper() != "R" or not name[1:].isdigit():
            continue
        try:
            target.relative_to(row_dir.resolve())
        except ValueError:
            continue
        raise ValueError(
            f"Output must not be inside a source row directory: {target}"
        )


def export_bigtiff(
    base_dir: Path,
    table: pd.DataFrame,
    output_path: Path,
    *,
    confirm_preview: bool,
    compression: str = "jpeg",
    quality: int = 90,
    force: bool = False,
) -> tuple[int, int]:
    """Stream reviewed coordinates into a tiled pyramidal BigTIFF."""

    if not confirm_preview:
        raise ValueError(
            "Refusing export until --confirm-preview is supplied"
        )
    if compression not in {"jpeg", "deflate", "zstd"}:
        raise ValueError(f"Unsupported TIFF compression: {compression}")
    if not 1 <= quality <= 100:
        raise ValueError("JPEG quality must be between 1 and 100")

    base_dir = Path(base_dir).resolve()
    output_path = Path(output_path).resolve()
    validate_positions_table(table, base_dir=base_dir)
    _ensure_output_outside_source_rows(base_dir, output_path)
    ensure_replaceable(output_path, force=force)

    import pyvips

    width = int((table["x"] + table["width"]).max())
    height = int((table["y"] + table["height"]).max())
    canvas = pyvips.Image.black(width, height, bands=3).copy(
        interpretation="srgb"
    )

    for row in tqdm(
        table.itertuples(index=False),
        total=len(table),
        desc="Building pyvips pipeline",
        unit="tile",
    ):
        source = resolve_source(base_dir, row.relative_path)
        if not source.is_file():
            raise ValueError(f"Missing source image: {row.relative_path}")
        tile = pyvips.Image.new_from_file(str(source), access="sequential")
        if (tile.width, tile.height) != (int(row.width), int(row.height)):
            raise ValueError(f"Source dimensions changed: {row.relative_path}")
        if tile.bands == 1:
            tile = tile.bandjoin([tile, tile])
        elif tile.bands == 2:
            mono = tile.extract_band(0)
            tile = mono.bandjoin([mono, mono])
        elif tile.bands > 3:
            tile = tile.extract_band(0, n=3)
        canvas = canvas.insert(tile, int(row.x), int(row.y), expand=False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_sibling(output_path).with_suffix(output_path.suffix)
    options = {
        "tile": True,
        "tile_width": 256,
        "tile_height": 256,
        "pyramid": True,
        "bigtiff": True,
        "subifd": True,
        "compression": compression,
    }
    if compression == "jpeg":
        options["Q"] = quality

    try:
        with tqdm(
            total=1,
            desc="Writing pyramidal BigTIFF",
            unit="file",
        ) as progress:
            canvas.tiffsave(str(temporary), **options)
            progress.update(1)
        temporary.replace(output_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return width, height
