from pathlib import Path

import pytest

from microscope_stitcher.discovery import discover_tiles


def _touch_tiles(base: Path, row: str, names: list[str]) -> None:
    folder = base / row
    folder.mkdir()
    for name in names:
        (folder / name).touch()


def test_rows_are_top_to_bottom_and_even_row_columns_are_reversed(tmp_path):
    _touch_tiles(
        tmp_path,
        "R02",
        ["tile_001.jpg", "tile_002.jpg", "tile_003.jpg"],
    )
    _touch_tiles(tmp_path, "R01", ["tile_001.jpg", "tile_002.jpg"])

    records = discover_tiles(tmp_path, validate_images=False)

    assert [(r.row, r.tile_index, r.col) for r in records] == [
        (0, 1, 0),
        (0, 2, 1),
        (1, 1, 2),
        (1, 2, 1),
        (1, 3, 0),
    ]


def test_ragged_rows_are_not_padded(tmp_path):
    _touch_tiles(
        tmp_path,
        "R01",
        ["tile_001.jpg", "tile_002.jpg", "tile_003.jpg"],
    )
    _touch_tiles(tmp_path, "R02", ["tile_001.jpg"])

    records = discover_tiles(tmp_path, validate_images=False)

    assert [r.relative_path for r in records] == [
        "R01/tile_001.jpg",
        "R01/tile_002.jpg",
        "R01/tile_003.jpg",
        "R02/tile_001.jpg",
    ]


def test_duplicate_numeric_tile_index_is_rejected(tmp_path):
    _touch_tiles(tmp_path, "R01", ["tile_001.jpg", "tile_001.JPG"])

    with pytest.raises(ValueError, match="duplicate tile index"):
        discover_tiles(tmp_path, validate_images=False)


def test_duplicate_numeric_row_is_rejected(tmp_path):
    _touch_tiles(tmp_path, "R1", ["tile_001.jpg"])
    _touch_tiles(tmp_path, "R01", ["tile_001.jpg"])

    with pytest.raises(ValueError, match="duplicate row number"):
        discover_tiles(tmp_path, validate_images=False)


def test_empty_numeric_row_is_rejected(tmp_path):
    (tmp_path / "R01").mkdir()

    with pytest.raises(ValueError, match="No tile_NNN"):
        discover_tiles(tmp_path, validate_images=False)


def test_missing_input_directory_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        discover_tiles(tmp_path / "missing", validate_images=False)
