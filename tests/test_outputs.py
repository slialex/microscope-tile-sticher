import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np



class OutputTests(unittest.TestCase):
    def fixture(self):
        from microscope_stitcher.models import Translation
        from microscope_stitcher.segments import RowLink, RowSegment

        records = tuple(
            SimpleNamespace(
                relative_path=f"R01/tile_{index + 1:03d}.jpg",
                row=0,
                col=index,
                tile_index=index + 1,
            )
            for index in range(2)
        )
        segment = RowSegment(
            "R01_S001",
            0,
            "R01",
            records,
            tuple(record.relative_path for record in records),
            {records[0].relative_path: (0.0, 0.0), records[1].relative_path: (75.5, 2.0)},
        )
        link = RowLink(
            records[0].relative_path,
            records[1].relative_path,
            "strong_consensus",
            Translation(75.5, 2),
            True,
            False,
            "high",
            ("m2", "sift"),
            "accepted",
        )
        return records, segment, link

    def test_position_table_has_required_columns_and_invariants(self):
        from microscope_stitcher.models import Translation
        from microscope_stitcher.outputs import build_positions_table, validate_positions_table

        records, segment, link = self.fixture()
        table = build_positions_table(
            [segment],
            {segment.id: Translation(-20.25, -3.0)},
            [link],
            {record.relative_path: (0.5, 0.49) for record in records},
            width=100,
            height=80,
        )

        required = {
            "relative_path", "row", "col", "tile_index", "segment_id",
            "segment_local_x", "segment_local_y", "segment_global_x",
            "segment_global_y", "x", "y", "width", "height",
            "registration_x", "registration_y", "scale_x", "scale_y",
            "rotation", "incoming_status", "confidence_tier", "inferred",
            "match_sources",
        }
        self.assertTrue(required.issubset(table.columns))
        self.assertEqual(len(table), 2)
        self.assertTrue((table["rotation"] == 0).all())
        self.assertTrue((table[["x", "y"]].to_numpy() >= 0).all())
        offsets = table["registration_x"] - table["segment_local_x"]
        self.assertAlmostEqual(offsets.max(), offsets.min())
        validate_positions_table(table, expected_paths=set(segment.paths))

    def test_validation_rejects_duplicate_nonfinite_and_rotation(self):
        from microscope_stitcher.models import Translation
        from microscope_stitcher.outputs import build_positions_table, validate_positions_table

        records, segment, link = self.fixture()
        table = build_positions_table(
            [segment], {segment.id: Translation(0, 0)}, [link],
            {record.relative_path: (1, 1) for record in records}, 100, 80,
        )
        duplicate = table.copy()
        duplicate.loc[1, "relative_path"] = duplicate.loc[0, "relative_path"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_positions_table(duplicate)
        rotated = table.copy()
        rotated.loc[0, "rotation"] = 1
        with self.assertRaisesRegex(ValueError, "rotation"):
            validate_positions_table(rotated)
        nonfinite = table.copy()
        nonfinite.loc[0, "registration_x"] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_positions_table(nonfinite)

    def test_row_order_uses_final_tile_medians_not_segment_anchors(self):
        import pandas as pd
        from microscope_stitcher.outputs import validate_final_row_order

        valid = pd.DataFrame(
            {"row": [0, 0, 1, 1], "registration_y": [100, 110, 220, 230]}
        )
        validate_final_row_order(valid)
        invalid = valid.copy()
        invalid.loc[invalid.row == 1, "registration_y"] = [90, 95]
        with self.assertRaisesRegex(ValueError, "row order"):
            validate_final_row_order(invalid)

    def test_masked_preview_keeps_signal_and_does_not_modify_source(self):
        from microscope_stitcher.outputs import build_masked_preview

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = root / "R01"
            row.mkdir()
            source = np.full((50, 60, 3), 17, np.uint8)
            source[15:30, 20:40, 0] = 90
            before = source.copy()
            path = row / "tile_001.jpg"
            cv2.imwrite(str(path), source)
            table = __import__("pandas").DataFrame([
                {"relative_path": "R01/tile_001.jpg", "x": 0, "y": 0, "width": 60, "height": 50}
            ])

            preview = build_masked_preview(root, table, max_dimension=100, background_threshold=22)

            self.assertEqual(int(preview[0, 0].max()), 0)
            self.assertGreater(int(preview[20, 30, 0]), 0)
            np.testing.assert_array_equal(source, before)


    def test_existing_output_requires_force(self):
        from microscope_stitcher.outputs import ensure_replaceable

        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "positions.csv"
            target.write_text("existing", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                ensure_replaceable(target, force=False)
            ensure_replaceable(target, force=True)

    def test_atomic_text_writer_replaces_sibling_temporary(self):
        from microscope_stitcher.outputs import atomic_write_text

        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "report.txt"
            atomic_write_text("complete\\n", target)
            self.assertEqual(target.read_text(encoding="utf-8"), "complete\\n")
            self.assertEqual(list(Path(directory).glob(".*.tmp*")), [])


if __name__ == "__main__":
    unittest.main()
