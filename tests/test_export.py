from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest


def _positions(relative_path: str = "R01/tile_001.jpg") -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "relative_path": relative_path,
                "row": 0,
                "col": 0,
                "tile_index": 1,
                "segment_id": "R01_S001",
                "segment_local_x": 0.0,
                "segment_local_y": 0.0,
                "segment_global_x": 0.0,
                "segment_global_y": 0.0,
                "x": 0,
                "y": 0,
                "width": 64,
                "height": 64,
                "registration_x": 0.0,
                "registration_y": 0.0,
                "scale_x": 1.0,
                "scale_y": 1.0,
                "rotation": 0.0,
                "incoming_status": "anchor",
                "confidence_tier": "anchor",
                "inferred": False,
                "match_sources": "",
            }
        ]
    )


def _write_tile(base: Path, shape: tuple[int, int] = (64, 64)) -> None:
    row = base / "R01"
    row.mkdir(parents=True)
    image = np.zeros((shape[0], shape[1], 3), np.uint8)
    image[12:52, 16:48, 0] = 180
    assert cv2.imwrite(str(row / "tile_001.jpg"), image)


def test_export_requires_preview_confirmation(tmp_path):
    from microscope_stitcher.outputs import export_bigtiff

    with pytest.raises(ValueError, match="confirm-preview"):
        export_bigtiff(
            tmp_path,
            _positions(),
            tmp_path / "result.tif",
            confirm_preview=False,
        )


def test_positions_validation_rejects_path_traversal(tmp_path):
    from microscope_stitcher.outputs import validate_positions_table

    with pytest.raises(ValueError, match="outside dataset"):
        validate_positions_table(_positions("../private.jpg"), base_dir=tmp_path)


def test_export_rejects_changed_source_dimensions(tmp_path):
    from microscope_stitcher.outputs import export_bigtiff

    _write_tile(tmp_path, (63, 64))
    with pytest.raises(ValueError, match="dimensions changed"):
        export_bigtiff(
            tmp_path,
            _positions(),
            tmp_path / "result.tif",
            confirm_preview=True,
        )


def test_export_streams_a_small_pyramidal_tiff(tmp_path):
    import pyvips

    from microscope_stitcher.outputs import export_bigtiff

    _write_tile(tmp_path)
    output = tmp_path / "result.tif"

    width, height = export_bigtiff(
        tmp_path,
        _positions(),
        output,
        confirm_preview=True,
        compression="deflate",
    )

    assert (width, height) == (64, 64)
    assert output.is_file()
    result = pyvips.Image.new_from_file(str(output), access="sequential")
    assert (result.width, result.height, result.bands) == (64, 64, 3)


def test_export_requires_force_for_existing_output(tmp_path):
    from microscope_stitcher.outputs import export_bigtiff

    _write_tile(tmp_path)
    output = tmp_path / "result.tif"
    output.write_bytes(b"existing")

    with pytest.raises(FileExistsError, match="already exists"):
        export_bigtiff(
            tmp_path,
            _positions(),
            output,
            confirm_preview=True,
            force=False,
        )
