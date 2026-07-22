import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np



class PreprocessTests(unittest.TestCase):
    def test_flat_camera_background_is_low_information(self):
        from microscope_stitcher.preprocess import prepare_array

        image = np.full((200, 300, 3), 17, np.uint8)
        prepared = prepare_array(image, max_dimension=100)

        self.assertTrue(prepared.information.low_information)
        self.assertLess(prepared.information.dynamic_range, 4)

    def test_textured_dapi_is_not_low_information(self):
        from microscope_stitcher.preprocess import prepare_array

        image = np.full((200, 300, 3), 17, np.uint8)
        for y in range(35, 170, 18):
            for x in range(45, 265, 18):
                cv2.circle(image, (x, y), 4, (190, 17, 17), -1)
        prepared = prepare_array(image, max_dimension=100)

        self.assertFalse(prepared.information.low_information)
        self.assertGreater(prepared.information.feature_count, 0)

    def test_scale_x_and_scale_y_are_recorded_independently(self):
        from microscope_stitcher.preprocess import prepare_array

        prepared = prepare_array(
            np.zeros((81, 121, 3), np.uint8), max_dimension=60
        )

        self.assertEqual(prepared.blue.shape, (40, 60))
        self.assertAlmostEqual(prepared.scale_x, 60 / 121)
        self.assertAlmostEqual(prepared.scale_y, 40 / 81)
        self.assertNotEqual(prepared.scale_x, prepared.scale_y)

    def test_prepare_array_rejects_invalid_input(self):
        from microscope_stitcher.preprocess import prepare_array

        with self.assertRaisesRegex(ValueError, "BGR"):
            prepare_array(np.zeros((20, 20), np.uint8), 20)
        with self.assertRaisesRegex(ValueError, "at least 16"):
            prepare_array(np.zeros((20, 20, 3), np.uint8), 15)

    def test_load_prepared_tiles_reads_once_and_preserves_order(self):
        from microscope_stitcher.preprocess import load_prepared_tiles

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / "second.jpg", root / "first.jpg"]
            for index, path in enumerate(paths):
                image = np.full((48, 64, 3), 15 + index, np.uint8)
                self.assertTrue(cv2.imwrite(str(path), image))
            records = [SimpleNamespace(path=path) for path in paths]
            progress_calls = []

            def fake_tqdm(iterable, **kwargs):
                progress_calls.append(kwargs)
                return iterable

            real_imread = cv2.imread
            with mock.patch(
                "microscope_stitcher.preprocess.cv2.imread",
                wraps=real_imread,
            ) as imread, mock.patch(
                "microscope_stitcher.preprocess.tqdm", side_effect=fake_tqdm
            ):
                batch = load_prepared_tiles(records, max_dimension=32)

            self.assertEqual(imread.call_count, 2)
            self.assertEqual(batch.records, tuple(records))
            self.assertEqual(len(batch.tiles), 2)
            self.assertEqual((batch.source_width, batch.source_height), (64, 48))
            self.assertEqual(progress_calls[0]["desc"], "Reading graph tiles")

    def test_load_prepared_tiles_rejects_inconsistent_dimensions(self):
        from microscope_stitcher.preprocess import load_prepared_tiles

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "one.jpg"
            second = root / "two.jpg"
            cv2.imwrite(str(first), np.zeros((48, 64, 3), np.uint8))
            cv2.imwrite(str(second), np.zeros((49, 64, 3), np.uint8))
            records = [SimpleNamespace(path=first), SimpleNamespace(path=second)]

            with self.assertRaisesRegex(ValueError, "same dimensions"):
                load_prepared_tiles(records, max_dimension=32)

    def test_load_prepared_tiles_rejects_missing_and_empty_input(self):
        from microscope_stitcher.preprocess import load_prepared_tiles

        with self.assertRaisesRegex(ValueError, "No tile records"):
            load_prepared_tiles([], max_dimension=32)
        missing = SimpleNamespace(path=Path("/definitely/missing/tile.jpg"))
        with self.assertRaisesRegex(ValueError, "Cannot read image"):
            load_prepared_tiles([missing], max_dimension=32)


if __name__ == "__main__":
    unittest.main()
