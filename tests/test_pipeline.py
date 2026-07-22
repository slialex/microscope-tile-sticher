from pathlib import Path

import pytest

from microscope_stitcher.pipeline import (
    check_overwrite,
    public_output_names,
    validate_output_scope,
)


def test_stitch_uses_generic_public_output_names():
    assert set(public_output_names()) == {
        "positions.csv",
        "pair_matches.csv",
        "cross_row_matches.csv",
        "segments.csv",
        "gaps.csv",
        "preview.jpg",
        "preview_labels.jpg",
        "registration_report.txt",
    }


def test_output_directory_cannot_be_inside_source_row(tmp_path):
    source_row = tmp_path / "R01"
    source_row.mkdir()

    with pytest.raises(ValueError, match="inside a source row"):
        validate_output_scope(tmp_path, source_row / "stitch_output")


def test_output_directory_outside_dataset_is_allowed(tmp_path):
    base = tmp_path / "dataset"
    base.mkdir()
    output = tmp_path / "result"

    validate_output_scope(base, output)


def test_existing_output_requires_force(tmp_path):
    output = tmp_path / "result"
    output.mkdir()
    (output / "positions.csv").write_text("existing", encoding="utf-8")

    with pytest.raises(ValueError, match="already exist"):
        check_overwrite(output, public_output_names(), force=False)
    check_overwrite(output, public_output_names(), force=True)


def test_non_row_directory_starting_with_r_is_allowed(tmp_path):
    base = tmp_path / "dataset"
    base.mkdir()
    reports = base / "reports"

    validate_output_scope(base, reports)
