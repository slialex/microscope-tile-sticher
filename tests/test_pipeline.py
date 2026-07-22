from pathlib import Path
from types import SimpleNamespace
from unittest import mock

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


def test_failed_initial_match_retries_at_requested_resolution(monkeypatch):
    import microscope_stitcher.pipeline as pipeline
    from microscope_stitcher.models import GraphOptions

    records = [
        SimpleNamespace(relative_path="R01/tile_001.jpg"),
        SimpleNamespace(relative_path="R01/tile_002.jpg"),
    ]
    initial = {
        records[0].relative_path: SimpleNamespace(information="initial-a"),
        records[1].relative_path: SimpleNamespace(information="initial-b"),
    }
    initial_evidence = (object(),)
    retry_evidence = (object(),)
    initial_decision = SimpleNamespace(accepted=False)
    retry_decision = SimpleNamespace(accepted=True)
    prepared_retries = iter(
        [
            SimpleNamespace(information="retry-a"),
            SimpleNamespace(information="retry-b"),
        ]
    )
    match = monkeypatch.setattr
    match(pipeline, "_match_pair", mock.Mock(
        side_effect=[initial_evidence, retry_evidence]
    ))
    match(pipeline, "fuse_pair_evidence", mock.Mock(
        side_effect=[initial_decision, retry_decision]
    ))
    loader = mock.Mock(
        side_effect=lambda record, maximum: next(prepared_retries)
    )
    match(pipeline, "load_prepared_tile", loader)

    decision, attempts = pipeline._match_pair_with_retry(
        records[0],
        records[1],
        initial,
        {},
        direction=1,
        width=1000,
        height=800,
        options=GraphOptions(registration_max_dim=400, retry_max_dim=800),
        cross_row=False,
    )

    assert decision is retry_decision
    assert [attempt[0] for attempt in attempts] == ["initial", "retry"]
    assert loader.call_count == 2
    assert {call.args[1] for call in loader.call_args_list} == {800}


def test_disabled_high_precision_does_not_load_retry_tiles(monkeypatch):
    import microscope_stitcher.pipeline as pipeline
    from microscope_stitcher.models import GraphOptions

    records = [
        SimpleNamespace(relative_path="R01/tile_001.jpg"),
        SimpleNamespace(relative_path="R01/tile_002.jpg"),
    ]
    initial = {
        records[0].relative_path: SimpleNamespace(information="initial-a"),
        records[1].relative_path: SimpleNamespace(information="initial-b"),
    }
    rejected = SimpleNamespace(accepted=False)
    monkeypatch.setattr(pipeline, "_match_pair", lambda *args, **kwargs: (object(),))
    monkeypatch.setattr(
        pipeline, "fuse_pair_evidence", lambda *args, **kwargs: rejected
    )
    loader = mock.Mock()
    monkeypatch.setattr(pipeline, "load_prepared_tile", loader)

    decision, attempts = pipeline._match_pair_with_retry(
        records[0],
        records[1],
        initial,
        {},
        direction=1,
        width=1000,
        height=800,
        options=GraphOptions(high_precision=False),
        cross_row=False,
    )

    assert decision is rejected
    assert [attempt[0] for attempt in attempts] == ["initial"]
    loader.assert_not_called()
