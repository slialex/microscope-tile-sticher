import unittest


class GraphModelTests(unittest.TestCase):
    def test_high_precision_defaults_and_inference_gate(self):
        from microscope_stitcher.models import GraphOptions

        options = GraphOptions()

        self.assertEqual(options.registration_max_dim, 400)
        self.assertEqual(options.retry_max_dim, 800)
        self.assertEqual(options.max_inferred_fraction, 0.20)
        self.assertEqual(options.max_consecutive_inferred, 2)
        self.assertTrue(options.high_precision)

    def test_translation_has_no_rotation_or_scale(self):
        from microscope_stitcher.models import Translation

        value = Translation(12.5, -3.0)

        self.assertEqual((value.dx, value.dy), (12.5, -3.0))
        self.assertFalse(hasattr(value, "rotation"))
        self.assertFalse(hasattr(value, "scale"))

    def test_information_model_marks_blank_image(self):
        from microscope_stitcher.models import TileInformation

        info = TileInformation(0.2, 0.1, 0, 0.0, True)

        self.assertTrue(info.low_information)

    def test_graph_options_reject_invalid_inference_fraction(self):
        from microscope_stitcher.models import GraphOptions, validate_graph_options

        with self.assertRaisesRegex(ValueError, "inferred fraction"):
            validate_graph_options(GraphOptions(max_inferred_fraction=1.1))

    def test_retry_dimension_cannot_be_smaller_than_initial_dimension(self):
        from microscope_stitcher.models import GraphOptions, validate_graph_options

        with self.assertRaisesRegex(ValueError, "retry.*initial"):
            validate_graph_options(
                GraphOptions(registration_max_dim=800, retry_max_dim=400)
            )


if __name__ == "__main__":
    unittest.main()
