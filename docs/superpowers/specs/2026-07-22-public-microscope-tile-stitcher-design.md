# Public Microscope Tile Stitcher Design

## 1. Objective

Create a standalone, publishable Python repository named
`microscope-tile-stitcher`. The repository extracts the proven high-precision
translation-only graph stitching workflow from the private `DAPI_Analysis`
workspace while leaving that workspace unchanged.

The public project contains only reusable source code, tests, documentation,
configuration examples, and synthetic test assets. It must not contain real
microscope images, real sample identifiers, registered coordinates, generated
BigTIFF files, machine-status logs, virtual environments, or private experiment
notes.

## 2. Supported Workflow

The public CLI exposes two operations:

```bash
microscope-stitcher stitch /path/to/images
microscope-stitcher export /path/to/images \
  --positions stitch_output/positions.csv \
  --output stitch_output/stitched_pyramid.tif
```

`stitch` reads and validates the acquisition layout, performs downsampled
registration, solves translation-only image positions, and writes coordinates,
diagnostics, and previews. `export` consumes reviewed coordinates and streams a
pyramidal BigTIFF through pyvips.

Legacy commands (`register`, `refine-rows`, `row-first`, and `row-strips`) are
outside the public repository scope.

## 3. Acquisition Contract Documented in README

The README must explain how to acquire compatible source images:

1. Keep camera and specimen orientation fixed. The registration model does not
   rotate tiles.
2. Capture one horizontal row at a time and store rows in `R01`, `R02`, `R03`,
   and so on. Lexical row order is physical top-to-bottom order.
3. Use a snake scan: odd rows are captured left-to-right and even rows are
   captured right-to-left. Therefore, `R02/tile_001.jpg` is the rightmost tile
   in row 2.
4. Name tiles by acquisition order as `tile_001.jpg`, `tile_002.jpg`, and so on.
5. Preserve recognizable overlap between adjacent images. The overlap fraction
   may vary for every image pair.
6. Small X/Y stage deviations are supported, including small vertical drift
   within a nominally horizontal row.
7. Rows may contain different numbers of images. Missing coverage during a row
   transition is allowed and is not filled with fabricated tiles.
8. Within one continuous run, stage movement should remain approximately
   regular; abrupt jumps spanning multiple fields of view should be avoided.
9. Exposure, gain, illumination, focus, and white balance should remain fixed
   whenever the microscope permits it.
10. A small pilot region should be captured and stitched before acquiring the
    complete specimen.

The README uses only a synthetic directory example and a synthetic preview.

## 4. Repository Layout

```text
microscope-tile-stitcher/
├── src/
│   └── microscope_stitcher/
│       ├── __init__.py
│       ├── cli.py
│       ├── models.py
│       ├── preprocess.py
│       ├── matching.py
│       ├── segments.py
│       ├── constraints.py
│       ├── solver.py
│       ├── outputs.py
│       └── pipeline.py
├── tests/
├── examples/
│   └── config.example.yaml
├── docs/
│   ├── images/
│   └── superpowers/
│       ├── specs/
│       └── plans/
├── pyproject.toml
├── README.md
├── LICENSE
├── CITATION.cff
└── .gitignore
```

The import package uses the valid Python name `microscope_stitcher`; the GitHub
repository and distribution use the hyphenated name
`microscope-tile-stitcher`.

## 5. Registration Architecture

### 5.1 Discovery and logical layout

The input loader discovers row directories by natural numeric order and tiles
by the numeric suffix in `tile_NNN`. It records acquisition index, physical row,
and logical left-to-right column. Even-row acquisition order is reversed when
assigning logical columns. Rows remain ragged and are never padded.

### 5.2 Preprocessing

Images are decoded read-only, validated for compatible dimensions and channels,
converted to registration grayscale, and downsampled before matching. Full
resolution source images are not accumulated into a NumPy mosaic.

### 5.3 Within-row registration

Adjacent tiles in acquisition order are matched independently so that overlap
is not assumed to be constant. M2Stitch is the preferred displacement estimator.
SIFT-based matching and phase correlation provide supporting candidates and
confidence checks. Every accepted transform is translation-only.

Low-confidence discontinuities split a row into independent continuous
segments. This prevents one incorrect pair from displacing the remainder of a
row and explicitly represents acquisition gaps.

### 5.4 Cross-row registration

The system evaluates several geometrically plausible overlaps between adjacent
rows instead of relying only on the snake turn tile. Multiple accepted
cross-row constraints locate completed row segments even when a turn region is
missing.

### 5.5 Robust graph solution

Continuous row segments form graph nodes. Accepted within-row and cross-row
matches form weighted translation constraints. Robust optimization solves the
global segment offsets and rejects inconsistent constraints without introducing
rotation. Disconnected or weakly connected components remain visible in the
diagnostic report rather than being silently presented as a reliable mosaic.

## 6. Inputs, Outputs, and Safety

The default `stitch` output directory is `stitch_output/` under the current
working directory unless the user explicitly chooses another location. It
contains:

- `positions.csv`: final full-resolution X/Y position for every source tile;
- `pair_matches.csv`: within-row candidate and confidence diagnostics;
- `cross_row_matches.csv`: cross-row candidate and confidence diagnostics;
- `segments.csv`: continuous segment membership and solved offsets;
- `gaps.csv`: detected or inferred acquisition discontinuities;
- `registration_report.txt`: concise validation and solution summary;
- `preview.jpg`: low-resolution unlabeled mosaic;
- `preview_labels.jpg`: low-resolution mosaic with row/tile labels.

No source image is renamed, overwritten, moved, or modified. Output paths are
checked to prevent accidental placement on top of input files. `export` requires
an existing reviewed positions file and refuses to proceed when required tiles
or coordinates are missing.

## 7. Validation and Failure Behavior

Before registration, the CLI checks:

- row directory names and ordering;
- parseable and non-duplicated tile numbers;
- readable images;
- compatible image dimensions and channels;
- empty row directories;
- unsafe output/input path collisions.

Individual failed matches are recorded and may create segment boundaries. The
pipeline continues when other segments remain solvable. It stops with a clear
nonzero exit status when the input layout is invalid, the constraint graph
cannot establish meaningful positions, or a requested export is incomplete.

## 8. Packaging and Dependencies

`pyproject.toml` defines a Python package, runtime dependencies, optional test
dependencies, version `0.1.0`, and the console entry point
`microscope-stitcher = microscope_stitcher.cli:main`.

Core dependencies are M2Stitch, NumPy, pandas, SciPy, scikit-learn, NetworkX,
OpenCV headless, tqdm, and pyvips. Dependency bounds are taken from the verified
working environment and documented installation includes any libvips platform
requirements.

The repository is licensed under the MIT License and includes `CITATION.cff`.

## 9. Testing and Continuous Integration

Tests use generated synthetic tiles rather than private images. Coverage must
include:

- snake ordering and even-row reversal;
- ragged rows;
- independently varying horizontal overlap;
- small within-row vertical drift;
- a missing tile that creates a segment boundary;
- cross-row matching away from the turn point;
- translation-only solving with rotation fixed to zero;
- coordinate and diagnostic output schemas;
- preview generation;
- CLI help and small end-to-end registration smoke tests;
- refusal to overwrite source inputs;
- export argument validation.

GitHub Actions installs the package in a clean environment and runs the unit and
CLI smoke tests on the declared supported Python versions. CI does not download
private datasets.

## 10. Publication Exclusions

`.gitignore` and a pre-commit audit exclude at minimum:

- `.venv*`, `__pycache__`, `.pytest_cache`, build and coverage artifacts;
- `stitch_output*`, `Row_graph`, logs, and system-status captures;
- microscope formats and large output formats including TIFF, BigTIFF, and ND2;
- local `data/`, `raw/`, and `output/` trees;
- sample-specific directories and identifiers from the private workspace.

Small synthetic JPEG/PNG assets under `tests/fixtures/` or `docs/images/` are
explicitly allowed. Before the first push, the tracked-file list and object
sizes are audited to confirm that no private image or oversized binary is in Git
history.

## 11. Acceptance Criteria

The repository is ready for remote publication when all of the following hold:

1. A fresh virtual environment can install the project from the repository.
2. `microscope-stitcher --help`, `stitch --help`, and `export --help` succeed.
3. All unit and synthetic end-to-end tests pass.
4. A synthetic stitch produces coordinates, diagnostics, and both previews.
5. Export validation works without requiring any private dataset in CI.
6. Git tracks no real sample data, private identifiers, generated mosaics,
   virtual environments, system logs, or oversized files.
7. README documents acquisition, installation, commands, outputs, and review
   before BigTIFF export.
8. The original `DAPI_Analysis` directory remains unchanged.
