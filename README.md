# microscope-tile-stitcher

Translation-only stitching for manually moved, snake-scanned microscope tiles.
The program registers each row from its acquisition sequence, detects likely
acquisition gaps, aligns neighboring row segments, solves global X/Y positions,
and creates a review preview before streaming a pyramidal BigTIFF.

显微镜蛇形拍摄图像的纯平移拼接工具。程序先逐行配准，识别可能的拍摄缺口，再通过
相邻行之间的多组重叠关系求解全局 X/Y 坐标。确认低分辨率预览后，才流式导出金字塔
BigTIFF。

![Synthetic registration preview](docs/images/synthetic_preview.jpg)

The image above is generated entirely from synthetic dots and contains no
experimental data. 上图完全由程序生成，不包含真实实验图像。

## What it supports / 适用范围

- Horizontal rows stored in separate `R01`, `R02`, ... directories.
- Snake acquisition: odd rows left-to-right, even rows right-to-left.
- Variable overlap between every adjacent pair.
- Different tile counts in different rows.
- Small X/Y stage jitter, including slight vertical drift within a row.
- Missing coverage or an accidentally skipped field of view.
- Translation only: **no rotation**, scaling, or deformation is applied.
- Downsampled registration followed by full-resolution coordinate output.
- Streaming pyvips export instead of a full-resolution NumPy canvas.

支持逐行文件夹、蛇形拍摄、每张图不同的重叠率、不等长行、轻微载物台抖动和局部
缺图。算法只计算平移，**不会旋转、缩放或形变原图**。

## How to acquire the images / 如何拍摄

1. Fix the camera and specimen orientation. Do not rotate the camera or sample
   between tiles.
2. Capture one horizontal row at a time. Create row directories in physical
   top-to-bottom order: `R01`, `R02`, `R03`, and so on.
3. Use a snake path:
   - `R01` is captured left-to-right;
   - `R02` is captured right-to-left;
   - later rows alternate in the same way.
4. Name files by **acquisition time**, not physical left-to-right position:
   `tile_001.jpg`, `tile_002.jpg`, ... . Consequently,
   `R02/tile_001.jpg` is the rightmost image in the second row.
5. Keep recognizable content in every intended overlap. The overlap need not be
   constant; 20-40% is a practical starting range when the specimen allows it.
6. Small perpendicular movement is acceptable, so images in one row may have
   slightly different Y coordinates. Avoid abrupt jumps spanning several fields
   of view.
7. Rows may contain different numbers of tiles. Do not create blank placeholder
   images for missing areas.
8. Lock exposure, gain, illumination, focus, and white balance whenever the
   microscope permits it.
9. First capture a small pilot region and verify its preview before scanning the
   whole specimen.

中文拍摄要点：固定相机和样本方向；按从上到下建立 `R01`、`R02`；第一行从左到右，
第二行从右到左并继续交替；文件名严格按拍摄时间编号。相邻图应保留可识别重叠，但
允许 variable overlap。人工移动造成少量 X/Y 抖动是允许的，换行处缺失也可以，
不要用空白图片补齐。

Expected input:

```text
sample/
├── R01/
│   ├── tile_001.jpg   # leftmost tile
│   ├── tile_002.jpg
│   └── tile_003.jpg   # rightmost tile
├── R02/
│   ├── tile_001.jpg   # rightmost tile
│   ├── tile_002.jpg
│   └── tile_003.jpg   # leftmost tile
└── R03/
    ├── tile_001.jpg
    └── tile_002.jpg
```

The application never renames, moves, or overwrites these source files.
程序不会重命名、移动或覆盖原图。

## Installation / 安装

Python 3.11-3.13 is supported.

```bash
cd microscope-tile-stitcher
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
```

Clone the repository using the URL displayed by GitHub before running these
commands.

The declared `pyvips[binary]` dependency supplies libvips on common Linux
platforms. If no binary wheel exists for a platform, install the system libvips
package before installing this project.

## Register and inspect / 配准并检查

Choose an output directory outside all `Rxx` source directories:

```bash
microscope-stitcher stitch /data/sample \
  --output-dir /work/sample_stitch_output
```

Registration reads reduced images and estimates every adjacent displacement
independently. M2Stitch is tried first; SIFT, phase correlation, overlap
verification, row segmentation, and robust graph optimization provide additional
evidence and reject inconsistent links.

配准阶段只读取缩小图。每一对图像独立计算位移，不假设固定重叠率。低可信连接会被
记录为缺口并切分行片段，避免一个错误匹配拖偏整行。

Important controls:

```text
--registration-max-dim 400     initial thumbnail maximum dimension
--retry-max-dim 800            higher-resolution retry dimension
--preview-max-dim 4000         preview maximum dimension
--max-inferred-fraction 0.20   maximum inferred share within a row
--max-consecutive-inferred 2   maximum consecutive inferred links
--force                         replace only this program's existing outputs
```

The values in [`examples/config.example.yaml`](examples/config.example.yaml)
are a readable record of defaults. The CLI does not load that YAML file.

## Review the results / 检查结果

`stitch` creates:

| File | Purpose |
|---|---|
| `positions.csv` | Final full-resolution X/Y coordinate for every tile |
| `pair_matches.csv` | Within-row estimates and confidence diagnostics |
| `cross_row_matches.csv` | Candidate matches between neighboring rows |
| `segments.csv` | Continuous row segments and solved offsets |
| `gaps.csv` | Detected or inferred acquisition discontinuities |
| `registration_report.txt` | Summary, retained edges, residuals, and warnings |
| `preview.jpg` | Low-resolution maximum-composite preview |
| `preview_labels.jpg` | Preview with row and tile labels |

Before exporting, inspect both previews at 100% zoom. Check especially:

- nuclei or texture continuity in overlap areas;
- the first and last tiles of each row;
- the upper-left region and every snake turn;
- rows marked by `gaps.csv`;
- unexpected duplicate structures, narrow seams, or large blank wedges.

导出前请放大检查两张预览，重点查看每行首尾、左上角、蛇形转弯点和 `gaps.csv`
记录的位置。如果预览不正确，不要执行最终导出。

## Export pyramidal BigTIFF / 导出金字塔 BigTIFF

Export requires the explicit `--confirm-preview` review gate:

```bash
microscope-stitcher export /data/sample \
  --positions /work/sample_stitch_output/positions.csv \
  --output /work/sample_stitch_output/stitched_pyramid.tif \
  --compression jpeg \
  --quality 90 \
  --confirm-preview
```

`jpeg`, `deflate`, and `zstd` TIFF compression are supported. pyvips builds a
lazy, tiled pipeline and writes the pyramid without first allocating the whole
mosaic as a NumPy array.

只有确认预览后才添加 `--confirm-preview`。最终文件通过 pyvips 流式写出，适合超大
显微镜拼图。

## Troubleshooting / 常见问题

- **No numeric Rxx row directories found**: rows must be directories such as
  `R01`, not flat files beside the command.
- **Cannot read image**: verify that the JPEG is complete and readable.
- **Image dimensions/channels differ**: export images with the same pixel size
  and channel layout.
- **No reliable horizontal image step**: adjacent fields likely lack enough
  recognizable overlap or contain nearly blank signal.
- **Segment graph has orphan segments**: one region has no trustworthy row or
  cross-row connection. Inspect the corresponding diagnostics instead of
  forcing an unreliable mosaic.
- **Outputs already exist**: review them or rerun with `--force`; source tiles
  are never replacement targets.

## Data and privacy / 数据与隐私

This repository contains no real microscope tiles, sample identifiers,
registered experimental coordinates, or finished experimental mosaics. Tests
generate deterministic synthetic images at runtime. Keep raw datasets in local,
institutional, or dedicated research-data storage rather than Git history.

仓库不包含真实显微镜图像、样本编号、实验坐标或真实拼接结果。原始数据应保存在本地、
单位存储或科研数据仓库中，不应提交到 Git。

## Development

```bash
python -m pip install -e '.[test]'
python -m pytest -v
```

## Citation and license

Citation metadata is provided in [`CITATION.cff`](CITATION.cff). The software is
released under the [MIT License](LICENSE).
