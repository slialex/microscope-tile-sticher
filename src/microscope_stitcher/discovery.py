"""Discover snake-scanned microscope tiles without modifying source files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


ROW_RE = re.compile(r"^R(\d+)$", re.IGNORECASE)
TILE_RE = re.compile(r"^tile_(\d+)\.jpe?g$", re.IGNORECASE)


@dataclass(frozen=True)
class TileRecord:
    path: Path
    relative_path: str
    row_name: str
    row: int
    tile_index: int
    col: int


def _numeric_rows(base_dir: Path) -> list[tuple[int, Path]]:
    rows: list[tuple[int, Path]] = []
    seen: dict[int, Path] = {}
    for path in base_dir.iterdir():
        match = ROW_RE.fullmatch(path.name)
        if not path.is_dir() or match is None:
            continue
        number = int(match.group(1))
        if number in seen:
            raise ValueError(
                "duplicate row number "
                f"{number}: {seen[number].name}, {path.name}"
            )
        seen[number] = path
        rows.append((number, path))
    rows.sort(key=lambda item: (item[0], item[1].name.casefold()))
    if not rows:
        raise ValueError("No numeric Rxx row directories found")
    return rows


def _numeric_tiles(row_dir: Path) -> list[tuple[int, Path]]:
    tiles: list[tuple[int, Path]] = []
    seen: dict[int, Path] = {}
    for path in row_dir.iterdir():
        match = TILE_RE.fullmatch(path.name)
        if not path.is_file() or match is None:
            continue
        number = int(match.group(1))
        if number in seen:
            raise ValueError(
                f"duplicate tile index {number} in {row_dir.name}: "
                f"{seen[number].name}, {path.name}"
            )
        seen[number] = path
        tiles.append((number, path))
    tiles.sort(key=lambda item: (item[0], item[1].name.casefold()))
    if not tiles:
        raise ValueError(f"No tile_NNN.jpg files found in {row_dir.name}")
    return tiles


def _validate_image_shapes(records: list[TileRecord]) -> None:
    import cv2

    expected: tuple[int, int, int] | None = None
    for record in records:
        image = cv2.imread(str(record.path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Cannot read image: {record.relative_path}")
        height, width = image.shape[:2]
        channels = 1 if image.ndim == 2 else int(image.shape[2])
        shape = (int(height), int(width), channels)
        if expected is None:
            expected = shape
        elif shape != expected:
            raise ValueError(
                "Image dimensions/channels differ: "
                f"{record.relative_path} has {shape}, expected {expected}"
            )


def discover_tiles(
    base_dir: Path,
    *,
    validate_images: bool = True,
) -> list[TileRecord]:
    """Return acquisition-ordered records with physical left-to-right columns."""

    base_dir = Path(base_dir)
    if not base_dir.exists():
        raise ValueError(f"Input directory does not exist: {base_dir}")
    if not base_dir.is_dir():
        raise ValueError(f"Input path is not a directory: {base_dir}")

    records: list[TileRecord] = []
    for row_index, (_, row_dir) in enumerate(_numeric_rows(base_dir)):
        tiles = _numeric_tiles(row_dir)
        count = len(tiles)
        for offset, (tile_index, path) in enumerate(tiles):
            col = offset if row_index % 2 == 0 else count - 1 - offset
            records.append(
                TileRecord(
                    path=path.resolve(),
                    relative_path=path.relative_to(base_dir).as_posix(),
                    row_name=row_dir.name,
                    row=row_index,
                    tile_index=tile_index,
                    col=col,
                )
            )

    if validate_images:
        _validate_image_shapes(records)
    return records
