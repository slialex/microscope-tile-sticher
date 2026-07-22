from pathlib import Path

import pytest

from microscope_stitcher.cli import main, make_parser


def test_cli_exposes_only_public_commands():
    parser = make_parser()
    assert parser.parse_args(["stitch", "/images"]).command == "stitch"
    assert (
        parser.parse_args(["export", "/images", "--confirm-preview"]).command
        == "export"
    )


def test_stitch_defaults_are_generic():
    args = make_parser().parse_args(["stitch", "/images"])
    assert args.output_dir.name == "stitch_output"
    assert args.registration_max_dim == 400
    assert args.retry_max_dim == 800
    assert args.preview_max_dim == 4000
    assert args.high_precision is True


def test_removed_legacy_command_is_rejected():
    with pytest.raises(SystemExit):
        make_parser().parse_args(["row-strips", "/images"])


def test_export_defaults_and_confirmation():
    args = make_parser().parse_args(["export", "/images", "--confirm-preview"])
    assert args.confirm_preview is True
    assert args.compression == "jpeg"
    assert args.quality == 90
    assert args.positions is None
    assert args.output is None


def test_main_reports_missing_input_without_traceback(tmp_path, capsys):
    result = main(["stitch", str(tmp_path / "missing")])

    captured = capsys.readouterr()
    assert result == 1
    assert captured.err.startswith("ERROR:")
    assert "Traceback" not in captured.err


def test_export_paths_default_under_input(tmp_path, monkeypatch):
    import microscope_stitcher.cli as cli

    input_dir = tmp_path / "images"
    input_dir.mkdir()
    positions = input_dir / "stitch_output" / "positions.csv"
    positions.parent.mkdir()
    positions.write_text("relative_path\n", encoding="utf-8")
    observed = {}

    def fake_read_csv(path):
        observed["positions"] = Path(path)
        return object()

    def fake_export(base_dir, table, output_path, **kwargs):
        observed["base_dir"] = Path(base_dir)
        observed["output"] = Path(output_path)
        observed["confirmed"] = kwargs["confirm_preview"]
        return 1, 1

    monkeypatch.setattr(cli.pd, "read_csv", fake_read_csv)
    monkeypatch.setattr(cli, "export_bigtiff", fake_export)

    assert main(["export", str(input_dir), "--confirm-preview"]) == 0
    assert observed == {
        "positions": positions,
        "base_dir": input_dir,
        "output": input_dir / "stitch_output" / "stitched_pyramid.tif",
        "confirmed": True,
    }
