# Public Microscope Tile Stitcher Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a clean, installable, data-free Git repository containing only the proven translation-only segment-graph microscope stitcher, a BigTIFF exporter, synthetic tests, and acquisition documentation.

**Architecture:** Port the verified graph modules into a standard `src/` package, replace the sample-bound script with a two-command CLI, and keep image discovery, matching, graph solving, preview generation, and streaming export behind focused modules. All behavioral migration is protected by tests written and observed failing before production modules are added; real microscope files remain outside the repository.

**Tech Stack:** Python 3.11-3.13, M2Stitch 0.7.2, OpenCV headless, NumPy, pandas, SciPy, scikit-learn, NetworkX, tqdm, pyvips, pytest, GitHub Actions.

---

## Source-to-Package Map

The implementation source is the already verified private graph-stitching workspace. Do not write its absolute path, sample directory name, coordinates, previews, or output records into this repository. Port these modules by responsibility:

| Public file | Verified source responsibility | Public changes |
|---|---|---|
| `models.py` | translation, tile-information, and graph option models | Package rename only |
| `preprocess.py` | read-only image loading and thumbnail preparation | Package rename only |
| `matching.py` | M2Stitch, SIFT, phase correlation, and NCC verification | Package rename only |
| `segments.py` | evidence fusion, inference gates, and row segmentation | Package rename only |
| `constraints.py` | cross-row proposal aggregation and scaffold edges | Package rename only |
| `solver.py` | robust translation graph optimization | Package rename only |
| `outputs.py` | positions, preview, atomic writes, and BigTIFF export | Add exporter extracted from the private CLI |
| `pipeline.py` | end-to-end graph registration | Rename public entry point to `run_stitch` and use generic filenames |
| `discovery.py` | row/tile discovery currently embedded in the private CLI | Reimplement with row-local left-to-right columns |
| `cli.py` | argument parsing and error boundary currently embedded in the private CLI | Expose only `stitch` and `export` |

## Task 1: Create the installable package and publication guardrails

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `LICENSE`
- Create: `CITATION.cff`
- Create: `src/microscope_stitcher/__init__.py`
- Create: `tests/test_package.py`

- [ ] **Step 1: Write the failing package metadata test**

```python
from importlib.metadata import version

import microscope_stitcher


def test_public_version_matches_distribution():
    assert microscope_stitcher.__version__ == "0.1.0"
    assert version("microscope-tile-stitcher") == "0.1.0"
```

- [ ] **Step 2: Run the test and verify the package does not exist yet**

Run: `python -m pytest tests/test_package.py -v`

Expected: collection fails with `ModuleNotFoundError: No module named 'microscope_stitcher'`.

- [ ] **Step 3: Add packaging metadata and the minimal package**

Use this `pyproject.toml` dependency contract:

```toml
[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
name = "microscope-tile-stitcher"
version = "0.1.0"
description = "Translation-only stitching for snake-scanned microscope tiles"
requires-python = ">=3.11"
license = "MIT"
authors = [{name = "microscope-tile-stitcher contributors"}]
dependencies = [
  "m2stitch==0.7.2",
  "numpy>=2.3,<3",
  "pandas>=2,<3",
  "scipy>=1.6.3,<2",
  "scikit-learn>=1.0.2,<2",
  "networkx>=3.6.1,<4",
  "opencv-python-headless>=5,<6",
  "tqdm>=4.67,<5",
  "pyvips[binary]==3.1.1",
]

[project.optional-dependencies]
test = ["pytest>=8,<10"]

[project.scripts]
microscope-stitcher = "microscope_stitcher.cli:main"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra"
```

Use this public package initializer:

```python
"""Translation-only microscope tile stitching."""

__version__ = "0.1.0"
```

`.gitignore` must exclude caches, environments, build products, local input/output trees, logs, and large microscopy formats while allowing synthetic documentation assets:

```gitignore
__pycache__/
*.py[cod]
.pytest_cache/
.coverage
htmlcov/
build/
dist/
*.egg-info/
.venv*/
venv/
.worktrees/

data/
raw/
output/
outputs/
stitch_output*/
Row_graph/
*.log
system_status_*.txt
*.nd2
*.tif
*.tiff

!tests/fixtures/**/*.jpg
!tests/fixtures/**/*.png
!docs/images/**/*.jpg
!docs/images/**/*.png
```

Add the standard MIT text with copyright `2026 microscope-tile-stitcher contributors`. Add a valid Citation File Format 1.2 file for version `0.1.0`, title `microscope-tile-stitcher`, type `software`, release date `2026-07-22`, and an entity author named `microscope-tile-stitcher contributors`.

- [ ] **Step 4: Install editable and verify the metadata test passes**

Run: `python -m pip install -e '.[test]'`

Expected: editable installation succeeds without copying any dataset.

Run: `python -m pytest tests/test_package.py -v`

Expected: `1 passed`.

- [ ] **Step 5: Commit the package skeleton**

```bash
git add pyproject.toml .gitignore LICENSE CITATION.cff src/microscope_stitcher/__init__.py tests/test_package.py
git commit -m "build: add publishable Python package skeleton"
```

## Task 2: Implement safe tile discovery and snake topology

**Files:**
- Create: `src/microscope_stitcher/discovery.py`
- Create: `tests/test_discovery.py`

- [ ] **Step 1: Write failing discovery tests**

```python
from pathlib import Path

import pytest

from microscope_stitcher.discovery import discover_tiles


def _touch_tiles(base: Path, row: str, names: list[str]) -> None:
    folder = base / row
    folder.mkdir()
    for name in names:
        (folder / name).touch()


def test_rows_are_top_to_bottom_and_even_row_columns_are_reversed(tmp_path):
    _touch_tiles(tmp_path, "R02", ["tile_001.jpg", "tile_002.jpg", "tile_003.jpg"])
    _touch_tiles(tmp_path, "R01", ["tile_001.jpg", "tile_002.jpg"])

    records = discover_tiles(tmp_path, validate_images=False)

    assert [(r.row, r.tile_index, r.col) for r in records] == [
        (0, 1, 0), (0, 2, 1),
        (1, 1, 2), (1, 2, 1), (1, 3, 0),
    ]


def test_ragged_rows_are_not_padded(tmp_path):
    _touch_tiles(tmp_path, "R01", ["tile_001.jpg", "tile_002.jpg", "tile_003.jpg"])
    _touch_tiles(tmp_path, "R02", ["tile_001.jpg"])

    records = discover_tiles(tmp_path, validate_images=False)

    assert [r.relative_path for r in records] == [
        "R01/tile_001.jpg", "R01/tile_002.jpg", "R01/tile_003.jpg",
        "R02/tile_001.jpg",
    ]


def test_duplicate_numeric_tile_index_is_rejected(tmp_path):
    _touch_tiles(tmp_path, "R01", ["tile_001.jpg", "tile_001.JPG"])

    with pytest.raises(ValueError, match="duplicate tile index"):
        discover_tiles(tmp_path, validate_images=False)


def test_empty_numeric_row_is_rejected(tmp_path):
    (tmp_path / "R01").mkdir()

    with pytest.raises(ValueError, match="No tile_NNN"):
        discover_tiles(tmp_path, validate_images=False)
```

- [ ] **Step 2: Run and verify the tests fail for the missing module**

Run: `python -m pytest tests/test_discovery.py -v`

Expected: collection fails because `microscope_stitcher.discovery` does not exist.

- [ ] **Step 3: Implement the discovery API**

Create `TileRecord(path, relative_path, row_name, row, tile_index, col)` as a frozen dataclass. Match row names with `^R(\d+)$` and JPEG tile names with `^tile_(\d+)\.jpe?g$`, both case-insensitive. Sort rows and tile numbers numerically. Assign `col=offset` for zero-based even rows and `col=count-1-offset` for zero-based odd rows. Reject a missing dataset directory, no numeric rows, empty numeric rows, duplicate row numbers, duplicate numeric tile indices, unreadable images, and inconsistent dimensions/channels. `validate_images=False` skips only image decoding so discovery topology can be tested with empty files.

- [ ] **Step 4: Verify discovery behavior**

Run: `python -m pytest tests/test_discovery.py -v`

Expected: `4 passed`.

- [ ] **Step 5: Commit discovery**

```bash
git add src/microscope_stitcher/discovery.py tests/test_discovery.py
git commit -m "feat: discover ragged snake-scanned tile rows"
```

## Task 3: Port preprocessing and pair-matching primitives

**Files:**
- Create: `src/microscope_stitcher/models.py`
- Create: `src/microscope_stitcher/preprocess.py`
- Create: `src/microscope_stitcher/matching.py`
- Create: `tests/test_models.py`
- Create: `tests/test_preprocess.py`
- Create: `tests/test_matching.py`

- [ ] **Step 1: Port the private graph model, preprocessing, and matching tests first**

Change imports to `microscope_stitcher`. Preserve tests for:

```python
def test_translation_has_no_rotation_or_scale():
    from microscope_stitcher.models import Translation

    value = Translation(12.5, -3.0)
    assert (value.dx, value.dy) == (12.5, -3.0)
    assert not hasattr(value, "rotation")
    assert not hasattr(value, "scale")


def test_graph_defaults_preserve_high_precision_gates():
    from microscope_stitcher.models import GraphOptions

    options = GraphOptions()
    assert options.registration_max_dim == 400
    assert options.retry_max_dim == 800
    assert options.max_inferred_fraction == 0.20
    assert options.max_consecutive_inferred == 2
    assert options.high_precision is True
```

The ported preprocessing tests must cover blank-image detection, scale factors, blue-channel preservation, and SIFT availability. The ported matching tests must cover horizontal direction bounds, SIFT translation, phase translation, M2Stitch candidate translation, clipped edges, and NCC verification.

- [ ] **Step 2: Run and verify the ported tests fail on missing symbols**

Run: `python -m pytest tests/test_models.py tests/test_preprocess.py tests/test_matching.py -v`

Expected: collection fails because the three public modules do not exist.

- [ ] **Step 3: Port the three verified modules**

Port the tested implementation without algorithm changes. Replace only the package namespace. Keep `GraphStitchError`, `Translation`, `TileInformation`, `GraphOptions`, `PreparedTile`, `PreparedBatch`, `MatchEvidence`, and `Verification` public within their modules. M2Stitch remains the first estimator used by the pipeline, and no type may contain a rotation or scale transform.

- [ ] **Step 4: Run the low-level matching suite**

Run: `python -m pytest tests/test_models.py tests/test_preprocess.py tests/test_matching.py -v`

Expected: all ported tests pass.

- [ ] **Step 5: Commit the low-level registration core**

```bash
git add src/microscope_stitcher/models.py src/microscope_stitcher/preprocess.py src/microscope_stitcher/matching.py tests/test_models.py tests/test_preprocess.py tests/test_matching.py
git commit -m "feat: add translation-only pair registration"
```

## Task 4: Port row segmentation and robust graph solving

**Files:**
- Create: `src/microscope_stitcher/segments.py`
- Create: `src/microscope_stitcher/constraints.py`
- Create: `src/microscope_stitcher/solver.py`
- Create: `tests/test_segments.py`
- Create: `tests/test_constraints.py`
- Create: `tests/test_solver.py`

- [ ] **Step 1: Port graph-structure tests before implementation**

Change the private test imports to the public package and retain the complete cases for evidence consensus, conflicting evidence, low-information frames, isolated inference, inference-fraction gates, multiple row segments, constraint clustering, ambiguous constraints, scaffold connectivity, robust outlier rejection, disconnected graphs, and row-order validation.

Include this explicit no-rotation solution check:

```python
def test_solution_contains_only_xy_offsets():
    from microscope_stitcher.constraints import ConstraintEdge
    from microscope_stitcher.models import Translation
    from microscope_stitcher.solver import solve_segment_graph

    edges = [
        ConstraintEdge(
            "R01-S01",
            "R02-S01",
            Translation(8.0, 90.0),
            1.0,
            3,
            ("a", "b", "c"),
        )
    ]
    solution = solve_segment_graph(
        nodes=["R01-S01", "R02-S01"],
        edges=edges,
        anchor="R01-S01",
        node_rows={"R01-S01": 0, "R02-S01": 1},
    )
    offset = solution.offsets["R02-S01"]
    assert (offset.dx, offset.dy) == (8.0, 90.0)
    assert not hasattr(offset, "rotation")
    assert not hasattr(offset, "scale")
```

- [ ] **Step 2: Run and observe missing-module failures**

Run: `python -m pytest tests/test_segments.py tests/test_constraints.py tests/test_solver.py -v`

Expected: collection fails because the segment, constraint, and solver modules are absent.

- [ ] **Step 3: Port the verified graph modules**

Port `PairDecision`, `RowLink`, `RowSegment`, evidence fusion, segment construction, `ConstraintProposal`, `ConstraintEdge`, constraint aggregation, scaffold connection, `SegmentSolution`, and robust least-squares graph solving. Keep all inference safety gates and disconnected-graph failures unchanged.

- [ ] **Step 4: Run the graph suite**

Run: `python -m pytest tests/test_segments.py tests/test_constraints.py tests/test_solver.py -v`

Expected: all graph tests pass.

- [ ] **Step 5: Commit graph construction and solving**

```bash
git add src/microscope_stitcher/segments.py src/microscope_stitcher/constraints.py src/microscope_stitcher/solver.py tests/test_segments.py tests/test_constraints.py tests/test_solver.py
git commit -m "feat: solve segmented row registration graph"
```

## Task 5: Port coordinate, diagnostic, and preview outputs

**Files:**
- Create: `src/microscope_stitcher/outputs.py`
- Create: `tests/test_outputs.py`

- [ ] **Step 1: Port output tests before the implementation**

Retain the private cases for unique source paths, normalized non-negative X/Y coordinates, row-order validation, masked maximum-composite preview, labeled preview, and atomic CSV/image/text writes. Add an output-collision case:

```python
def test_atomic_output_refuses_existing_file_without_force(tmp_path):
    from microscope_stitcher.outputs import ensure_replaceable

    target = tmp_path / "positions.csv"
    target.write_text("existing", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already exists"):
        ensure_replaceable(target, force=False)
```

- [ ] **Step 2: Run and verify the output module is missing**

Run: `python -m pytest tests/test_outputs.py -v`

Expected: collection fails because `microscope_stitcher.outputs` does not exist.

- [ ] **Step 3: Port the verified output implementation**

Port position-table construction and validation, unlabeled and labeled previews, safe source resolution, replace checks, and atomic writers. Generic public filenames are supplied by the pipeline rather than hard-coded into this module. Ensure temporary files are sibling files and are removed after failures.

- [ ] **Step 4: Verify output tests**

Run: `python -m pytest tests/test_outputs.py -v`

Expected: all output tests pass.

- [ ] **Step 5: Commit outputs**

```bash
git add src/microscope_stitcher/outputs.py tests/test_outputs.py
git commit -m "feat: write safe coordinates and stitch previews"
```

## Task 6: Build the public end-to-end stitch pipeline

**Files:**
- Create: `src/microscope_stitcher/pipeline.py`
- Create: `tests/test_pipeline.py`

- [ ] **Step 1: Write a failing pipeline contract test**

Start with the public filename and output-scope contracts, which do not require real files:

```python
from pathlib import Path

import pytest

from microscope_stitcher.pipeline import public_output_names, validate_output_scope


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
```

The same file must test that existing outputs require `force=True`, a disconnected constraint graph returns a clear error, and all accepted transforms remain translations.

- [ ] **Step 2: Run and verify pipeline tests fail**

Run: `python -m pytest tests/test_pipeline.py -v`

Expected: collection fails because `microscope_stitcher.pipeline` does not exist.

- [ ] **Step 3: Port and expose the verified graph pipeline**

Rename `run_graph_stitch` to `run_stitch`. Import `discover_tiles` from `discovery.py` rather than accepting the private monolithic script. Add `public_output_names()` and `validate_output_scope()` as the tested public orchestration helpers. Keep independent row-pair estimates, low-confidence segmentation, multi-candidate adjacent-row matching, robust graph optimization, progress bars, and report generation. Change only output defaults from suffixed private names to the eight public names asserted above.

- [ ] **Step 4: Verify pipeline orchestration**

Run: `python -m pytest tests/test_pipeline.py -v`

Expected: all pipeline contract tests pass.

- [ ] **Step 5: Commit the public stitch pipeline**

```bash
git add src/microscope_stitcher/pipeline.py tests/test_pipeline.py
git commit -m "feat: expose high-precision stitch pipeline"
```

## Task 7: Add reviewed-coordinate pyvips export

**Files:**
- Modify: `src/microscope_stitcher/outputs.py`
- Create: `tests/test_export.py`

- [ ] **Step 1: Write failing export safety tests**

```python
import pandas as pd
import pytest


def _positions(relative_path: str = "R01/tile_001.jpg") -> pd.DataFrame:
    return pd.DataFrame([{
        "relative_path": relative_path,
        "row": 0,
        "col": 0,
        "tile_index": 1,
        "x": 0,
        "y": 0,
        "width": 64,
        "height": 64,
        "registration_x": 0.0,
        "registration_y": 0.0,
        "scale_x": 1.0,
        "scale_y": 1.0,
    }])


def test_export_requires_preview_confirmation(tmp_path):
    from microscope_stitcher.outputs import export_bigtiff

    with pytest.raises(ValueError, match="confirm-preview"):
        export_bigtiff(
            tmp_path,
            _positions(),
            tmp_path / "result.tif",
            confirm_preview=False,
        )


def test_export_rejects_path_traversal(tmp_path):
    from microscope_stitcher.outputs import validate_positions_table

    with pytest.raises(ValueError, match="outside dataset"):
        validate_positions_table(_positions("../private.jpg"), base_dir=tmp_path)
```

Add mocked-pyvips tests for one-band expansion, four-band truncation, changed source dimensions, supported compression, JPEG quality range, tiled pyramid options, atomic replacement, and `force` behavior. Mock only pyvips I/O; retain real table/path validation.

- [ ] **Step 2: Run and verify the exporter is missing**

Run: `python -m pytest tests/test_export.py -v`

Expected: tests fail because `export_bigtiff` is absent.

- [ ] **Step 3: Extract the verified streaming exporter into `outputs.py`**

Keep lazy `pyvips.Image.new_from_file(..., access="sequential")`, band normalization, positioned insertion, 256-pixel tiles, pyramid, BigTIFF, SubIFDs, selectable `jpeg|deflate|zstd` compression, JPEG quality validation, tqdm progress, sibling temporary output, and atomic rename. Do not construct a full-resolution NumPy mosaic.

- [ ] **Step 4: Verify exporter safety**

Run: `python -m pytest tests/test_export.py -v`

Expected: all exporter tests pass without creating a real BigTIFF.

- [ ] **Step 5: Commit export support**

```bash
git add src/microscope_stitcher/outputs.py tests/test_export.py
git commit -m "feat: stream reviewed coordinates to pyramidal BigTIFF"
```

## Task 8: Expose only the `stitch` and `export` CLI commands

**Files:**
- Create: `src/microscope_stitcher/cli.py`
- Create: `tests/test_cli.py`

- [ ] **Step 1: Write failing CLI tests**

```python
from microscope_stitcher.cli import make_parser


def test_cli_exposes_only_public_commands():
    parser = make_parser()
    assert parser.parse_args(["stitch", "/images"]).command == "stitch"
    assert parser.parse_args(["export", "/images", "--confirm-preview"]).command == "export"


def test_stitch_defaults_are_generic():
    args = make_parser().parse_args(["stitch", "/images"])
    assert args.output_dir.name == "stitch_output"
    assert args.registration_max_dim == 400
    assert args.retry_max_dim == 800
    assert args.high_precision is True


def test_removed_legacy_command_is_rejected():
    with pytest.raises(SystemExit):
        make_parser().parse_args(["row-strips", "/images"])
```

Also test `--version`, nonzero return with a concise `ERROR:` line, export defaults, compression/quality arguments, and `--confirm-preview` forwarding.

- [ ] **Step 2: Run and observe the missing CLI module**

Run: `python -m pytest tests/test_cli.py -v`

Expected: collection fails because `microscope_stitcher.cli` does not exist.

- [ ] **Step 3: Implement the focused CLI**

Use a required positional input directory for both commands. `stitch` accepts output directory, registration/retry/preview dimensions, inference gates, high-precision toggle, and force. `export` accepts positions path, output path, preview confirmation, compression, quality, and force. `main()` catches `OSError`, `ValueError`, and `RuntimeError`, writes one `ERROR:` message to stderr, and returns 1; successful subcommands return 0.

- [ ] **Step 4: Verify the CLI and installed entry point**

Run: `python -m pytest tests/test_cli.py -v`

Expected: all CLI tests pass.

Run: `microscope-stitcher --help`

Expected: help lists exactly `stitch` and `export`.

- [ ] **Step 5: Commit the CLI**

```bash
git add src/microscope_stitcher/cli.py tests/test_cli.py
git commit -m "feat: add stitch and export command line interface"
```

## Task 9: Add synthetic end-to-end coverage

**Files:**
- Create: `tests/synthetic.py`
- Create: `tests/test_end_to_end.py`
- Create: `docs/images/synthetic_preview.jpg`

- [ ] **Step 1: Write the synthetic acquisition factory and failing end-to-end assertions**

The factory must generate a textured canvas with deterministic random seed `20260722`, then crop JPEG tiles into `R01`, `R02`, and `R03` with:

- alternating acquisition direction;
- row lengths 4, 3, and 4;
- horizontal overlaps of 31%, 27%, and 35%;
- per-tile vertical drift of at most 3 pixels;
- one acquisition gap wider than normal overlap;
- fixed dimensions and channels.

The test invokes `main(["stitch", ...])` and asserts exit code 0, 11 unique position rows, eight diagnostic files, nonempty previews, zero rotation fields, monotonically increasing solved row Y, and unchanged SHA-256 hashes for every source JPEG.

- [ ] **Step 2: Run the synthetic acceptance test**

Run: `python -m pytest tests/test_end_to_end.py -v`

Expected: the end-to-end behavior passes because every production behavior was introduced by the earlier red-green tasks. If it fails, first reduce the observed failure to a focused regression test, run that focused test to confirm the failure, then make the smallest production correction.

- [ ] **Step 3: Make only the integration corrections demonstrated by the failing test**

Correct public imports, output names, scale conversions, or synthetic thresholds as demonstrated by the failure. Do not weaken source-hash, translation-only, ragged-row, or output-schema assertions. Generate `docs/images/synthetic_preview.jpg` from the passing deterministic run.

- [ ] **Step 4: Verify end-to-end behavior and the full suite**

Run: `python -m pytest tests/test_end_to_end.py -v`

Expected: end-to-end test passes.

Run: `python -m pytest -v`

Expected: complete suite passes with no test reading the private workspace.

- [ ] **Step 5: Commit synthetic verification**

```bash
git add tests/synthetic.py tests/test_end_to_end.py docs/images/synthetic_preview.jpg
git commit -m "test: verify stitching with synthetic snake acquisition"
```

## Task 10: Write acquisition and usage documentation

**Files:**
- Create: `README.md`
- Create: `examples/config.example.yaml`
- Modify: `pyproject.toml`
- Modify: `tests/test_package.py`

- [ ] **Step 1: Add a README content test**

```python
from pathlib import Path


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
```

- [ ] **Step 2: Run and verify README is absent**

Run: `python -m pytest tests/test_package.py::test_readme_documents_acquisition_and_review_gate -v`

Expected: failure with `FileNotFoundError`.

- [ ] **Step 3: Write the bilingual public README**

Cover these sections in English with a concise Chinese quick-start directly below each operational section:

1. project purpose and translation-only scope;
2. a complete acquisition checklist matching the approved design;
3. odd/even snake diagram and example input tree;
4. overlap, stage drift, row-length, and missing-coverage guidance;
5. installation in a fresh virtual environment;
6. `stitch` command and important controls;
7. inspection of positions, diagnostics, and both previews;
8. explicit preview review before `export --confirm-preview`;
9. BigTIFF export and pyvips/libvips notes;
10. output file reference and troubleshooting;
11. data/privacy statement, citation, and MIT license.

Embed only `docs/images/synthetic_preview.jpg`. State clearly that `examples/config.example.yaml` is a human-readable record of recommended CLI values, not a file consumed by the CLI. Use these exact values in it:

```yaml
registration_max_dim: 400
retry_max_dim: 800
preview_max_dim: 4000
max_inferred_fraction: 0.20
max_consecutive_inferred: 2
high_precision: true
compression: jpeg
quality: 90
```

Add `readme = "README.md"` under `[project]` in `pyproject.toml` after the complete README exists.

- [ ] **Step 4: Verify README coverage and command examples**

Run: `python -m pytest tests/test_package.py -v`

Expected: README content test passes.

Run: `python -m compileall -q src tests`

Expected: exit code 0.

- [ ] **Step 5: Commit documentation**

```bash
git add README.md examples/config.example.yaml pyproject.toml tests/test_package.py
git commit -m "docs: explain microscope acquisition and stitching workflow"
```

## Task 11: Add CI and perform the publication audit

**Files:**
- Create: `.github/workflows/tests.yml`
- Create: `scripts/__init__.py`
- Create: `scripts/audit_public_repo.py`
- Create: `tests/test_public_audit.py`

- [ ] **Step 1: Write a failing repository-audit test**

```python
from pathlib import Path

from scripts.audit_public_repo import audit_repository


def test_repository_contains_no_private_or_large_tracked_files():
    findings = audit_repository(Path.cwd())
    assert findings == []
```

The audit must inspect `git ls-files -z`, reject tracked files over 5 MiB, reject TIFF/ND2 extensions, reject virtual-environment/cache/output directory names, reject system-status filenames, and reject sample identifiers matching `\d{2}\.\d{2}-P\d+-T\d+-R\d+-S\d+` without printing file contents.

- [ ] **Step 2: Run and verify the audit module is absent**

Run: `python -m pytest tests/test_public_audit.py -v`

Expected: collection fails because `scripts.audit_public_repo` does not exist.

- [ ] **Step 3: Implement the audit and GitHub Actions workflow**

`audit_public_repo.py` returns a sorted list of path-only findings and exits nonzero when invoked directly with findings. The workflow runs on pushes and pull requests, uses Python 3.11, 3.12, and 3.13, installs `.[test]`, runs `python -m pytest -v`, runs `python -m compileall -q src tests scripts`, and runs `python scripts/audit_public_repo.py`.

- [ ] **Step 4: Run the complete release verification**

Run: `python -m pytest -v`

Expected: all tests pass.

Run: `python -m compileall -q src tests scripts`

Expected: exit code 0.

Run: `python scripts/audit_public_repo.py`

Expected: prints `Public repository audit passed` and exits 0.

Run: `git ls-files -z | xargs -0 du -h | sort -h`

Expected: only source, tests, documentation, metadata, and the small synthetic preview are listed; no private images or oversized binaries appear.

Run: `git status --short`

Expected: only the CI/audit task files are uncommitted before the final task commit.

- [ ] **Step 5: Commit CI and publication safeguards**

```bash
git add .github/workflows/tests.yml scripts/__init__.py scripts/audit_public_repo.py tests/test_public_audit.py
git commit -m "ci: test package and audit public repository"
```

## Task 12: Final clean-environment and history verification

**Files:**
- Verify only; modify a failing component only when a verification command identifies it.

- [ ] **Step 1: Create a disposable environment outside the repository**

Run: `python -m venv /tmp/microscope-tile-stitcher-release-venv`

Expected: environment creation succeeds.

- [ ] **Step 2: Install the repository and run public commands**

Run: `/tmp/microscope-tile-stitcher-release-venv/bin/python -m pip install -e '.[test]'`

Expected: installation succeeds.

Run: `/tmp/microscope-tile-stitcher-release-venv/bin/microscope-stitcher --help`

Expected: help contains only `stitch` and `export` subcommands.

Run: `/tmp/microscope-tile-stitcher-release-venv/bin/microscope-stitcher stitch --help`

Expected: stitch arguments and acquisition input are documented.

Run: `/tmp/microscope-tile-stitcher-release-venv/bin/microscope-stitcher export --help`

Expected: export help includes `--confirm-preview`.

- [ ] **Step 3: Run the full suite in the disposable environment**

Run: `/tmp/microscope-tile-stitcher-release-venv/bin/python -m pytest -v`

Expected: all tests pass.

- [ ] **Step 4: Audit Git history and working tree**

Run: `python scripts/audit_public_repo.py`

Expected: audit passes.

Run: `git status --short`

Expected: no output.

Run: `git log --oneline --decorate -12`

Expected: the design, plan, and implementation commits are present on `main` with no data-import commit.

- [ ] **Step 5: Record the remote-publication handoff**

Report the local repository path, package version, test count, audit result, and current commit. Ask the user whether the GitHub repository should be public or private before creating a remote or pushing.
