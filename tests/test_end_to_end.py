from hashlib import sha256
from pathlib import Path

import pandas as pd

from microscope_stitcher.cli import main
from microscope_stitcher.pipeline import public_output_names
from tests.synthetic import create_synthetic_acquisition


def _hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def test_synthetic_snake_stitch_is_complete_and_read_only(tmp_path):
    dataset = tmp_path / "synthetic_acquisition"
    output = tmp_path / "result"
    sources = create_synthetic_acquisition(dataset)
    before = {path: _hash(path) for path in sources}

    result = main(
        [
            "stitch",
            str(dataset),
            "--output-dir",
            str(output),
            "--registration-max-dim",
            "240",
            "--retry-max-dim",
            "320",
            "--preview-max-dim",
            "1200",
        ]
    )

    assert result == 0
    assert {path.name for path in output.iterdir()} == set(public_output_names())
    positions = pd.read_csv(output / "positions.csv")
    assert len(positions) == 11
    assert positions["relative_path"].is_unique
    assert (positions["rotation"] == 0).all()
    assert (positions[["x", "y"]].to_numpy() >= 0).all()
    row_medians = positions.groupby("row")["y"].median().to_numpy()
    assert (row_medians[1:] > row_medians[:-1]).all()
    assert (output / "preview.jpg").stat().st_size > 0
    assert (output / "preview_labels.jpg").stat().st_size > 0
    gaps = pd.read_csv(output / "gaps.csv")
    assert not gaps.empty
    pair_matches = pd.read_csv(output / "pair_matches.csv")
    assert "row_retry" in set(pair_matches["stage"])
    assert {path: _hash(path) for path in sources} == before
