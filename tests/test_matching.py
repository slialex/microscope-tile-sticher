import unittest
from unittest import mock

import cv2
import numpy as np



def overlapping_dots(dx, dy, *, width=480, height=320, seed=7):
    rng = np.random.default_rng(seed)
    margin = 100
    first_origin = (margin + max(0, -dx), margin + max(0, -dy))
    second_origin = (first_origin[0] + dx, first_origin[1] + dy)
    canvas_width = max(first_origin[0], second_origin[0]) + width + margin
    canvas_height = max(first_origin[1], second_origin[1]) + height + margin
    canvas = np.full((canvas_height, canvas_width, 3), 12, np.uint8)
    for _ in range(900):
        x = int(rng.integers(10, canvas_width - 10))
        y = int(rng.integers(10, canvas_height - 10))
        radius = int(rng.integers(1, 5))
        value = int(rng.integers(60, 255))
        cv2.circle(canvas, (x, y), radius, (value, 12, 12), -1)

    def crop(origin):
        x, y = origin
        return canvas[y : y + height, x : x + width].copy()

    return crop(first_origin), crop(second_origin)


class GraphMatchingTests(unittest.TestCase):
    def test_sift_recovers_second_origin_relative_to_first(self):
        from microscope_stitcher.matching import match_sift_translation
        from microscope_stitcher.models import GraphOptions
        from microscope_stitcher.preprocess import prepare_array

        first, second = overlapping_dots(173, -27)
        prepared_first = prepare_array(first, 480)
        prepared_second = prepare_array(second, 480)
        evidence = match_sift_translation(
            prepared_first,
            prepared_second,
            direction=1,
            options=GraphOptions(feature_min_inliers=12),
        )

        self.assertTrue(evidence.accepted, evidence.reason)
        self.assertLess(abs(evidence.translation.dx - 173), 3)
        self.assertLess(abs(evidence.translation.dy + 27), 3)
        self.assertGreaterEqual(evidence.inlier_count, 12)
        self.assertLess(evidence.mad_px, 5)

    def test_sift_accepts_near_zero_step_and_both_snake_directions(self):
        from microscope_stitcher.matching import match_sift_translation
        from microscope_stitcher.preprocess import prepare_array

        for dx, direction in ((0, 1), (181, 1), (-181, -1)):
            with self.subTest(dx=dx, direction=direction):
                first, second = overlapping_dots(dx, 11, seed=19)
                evidence = match_sift_translation(
                    prepare_array(first, 480),
                    prepare_array(second, 480),
                    direction=direction,
                )
                self.assertTrue(evidence.accepted, evidence.reason)
                self.assertLess(abs(evidence.translation.dx - dx), 3)
                self.assertLess(abs(evidence.translation.dy - 11), 3)

    def test_phase_recovers_translation_and_reports_response(self):
        from microscope_stitcher.matching import match_phase_translation
        from microscope_stitcher.models import GraphOptions
        from microscope_stitcher.preprocess import prepare_array

        first, second = overlapping_dots(73, -19, width=320, height=240)
        evidence = match_phase_translation(
            prepare_array(first, 320),
            prepare_array(second, 320),
            options=GraphOptions(phase_min_response=0.10),
        )

        self.assertTrue(evidence.accepted, evidence.reason)
        self.assertLess(abs(evidence.translation.dx - 73), 5)
        self.assertLess(abs(evidence.translation.dy + 19), 5)
        self.assertGreater(evidence.phase_response, 0.10)

    def test_m2_adapter_uses_installed_072_api_shape(self):
        from microscope_stitcher.matching import match_m2
        from microscope_stitcher.preprocess import prepare_array

        first, second = overlapping_dots(12, -3, width=80, height=60)
        prepared_first = prepare_array(first, 80)
        prepared_second = prepare_array(second, 80)
        api = mock.Mock()
        api.pcm.return_value = np.zeros((60, 80), np.float32)
        api.multi_peak_max.return_value = (
            np.array([0]),
            np.array([0]),
            np.array([1.0]),
        )
        api.interpret_translation.return_value = (0.91, -3, 12)

        evidence = match_m2(
            prepared_first,
            prepared_second,
            x_bounds=(-79, 79),
            y_bounds=(-59, 59),
            translation_module=api,
        )

        api.pcm.assert_called_once()
        api.multi_peak_max.assert_called_once()
        call = api.interpret_translation.call_args
        self.assertEqual(call.args[4:8], (-59, 59, -79, 79))
        self.assertEqual(call.kwargs, {"n": 100})
        self.assertTrue(evidence.accepted)
        self.assertEqual(evidence.translation.dx, 12)
        self.assertEqual(evidence.translation.dy, -3)

    def test_verifier_rejects_flat_background_and_accepts_signal(self):
        from microscope_stitcher.matching import verify_translation
        from microscope_stitcher.models import Translation

        flat = np.full((120, 180), 17, np.uint8)
        rejected = verify_translation(flat, flat.copy(), Translation(20, 0))
        self.assertFalse(rejected.accepted)
        self.assertEqual(rejected.reason, "no_signal_overlap")

        first, second = overlapping_dots(35, 8, width=180, height=120)
        accepted = verify_translation(
            first[:, :, 0], second[:, :, 0], Translation(35, 8)
        )
        self.assertTrue(accepted.accepted, accepted.reason)
        self.assertGreater(accepted.signal_pixels, 64)
        self.assertGreater(accepted.ncc, 0.5)


if __name__ == "__main__":
    unittest.main()
