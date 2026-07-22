from importlib.metadata import version

import microscope_stitcher


def test_public_version_matches_distribution():
    assert microscope_stitcher.__version__ == "0.1.0"
    assert version("microscope-tile-stitcher") == "0.1.0"
