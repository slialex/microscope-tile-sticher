from importlib.metadata import version
from pathlib import Path

import microscope_stitcher


def test_public_version_matches_distribution():
    assert microscope_stitcher.__version__ == "0.1.0"
    assert version("microscope-tile-stitcher") == "0.1.0"


def test_readme_documents_acquisition_and_review_gate():
    text = Path("README.md").read_text(encoding="utf-8")
    for phrase in (
        "R01",
        "tile_001.jpg",
        "snake",
        "right-to-left",
        "variable overlap",
        "no rotation",
        "confirm-preview",
        "positions.csv",
    ):
        assert phrase.lower() in text.lower()
