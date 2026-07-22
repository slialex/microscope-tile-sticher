import unittest



def edge(upper, lower, dx, dy, weight=1.0):
    from microscope_stitcher.constraints import ConstraintEdge
    from microscope_stitcher.models import Translation

    return ConstraintEdge(upper, lower, Translation(dx, dy), weight, 3, ("x", "y"))


class SolverTests(unittest.TestCase):
    def assertTranslationClose(self, actual, expected, delta=1e-5):
        self.assertAlmostEqual(actual.dx, expected[0], delta=delta)
        self.assertAlmostEqual(actual.dy, expected[1], delta=delta)

    def test_chain_solution_recovers_segment_offsets(self):
        from microscope_stitcher.solver import solve_segment_graph

        solved = solve_segment_graph(
            ["a", "b", "c"],
            [edge("a", "b", 100, 50), edge("b", "c", -20, 60)],
            "a",
        )

        self.assertTranslationClose(solved["a"], (0, 0))
        self.assertTranslationClose(solved["b"], (100, 50))
        self.assertTranslationClose(solved["c"], (80, 110))
        self.assertEqual(solved.rejected_edge_count, 0)

    def test_one_large_low_weight_outlier_is_rejected(self):
        from microscope_stitcher.solver import solve_segment_graph

        edges = [
            edge("a", "b", 100, 0),
            edge("a", "c", 0, 100),
            edge("b", "d", 0, 100),
            edge("c", "d", 100, 0),
            edge("a", "d", 9000, -6000, 0.1),
        ]
        solved = solve_segment_graph(["a", "b", "c", "d"], edges, "a")

        self.assertTranslationClose(solved["d"], (100, 100), delta=0.1)
        self.assertEqual(solved.rejected_edge_count, 1)
        self.assertLess(solved.max_retained_residual, 1)

    def test_disconnected_graph_names_orphan_segments(self):
        from microscope_stitcher.models import GraphStitchError
        from microscope_stitcher.solver import solve_segment_graph

        with self.assertRaisesRegex(GraphStitchError, "orphan.*c"):
            solve_segment_graph(["a", "b", "c"], [edge("a", "b", 10, 20)], "a")

    def test_rejection_that_disconnects_graph_is_reported(self):
        from microscope_stitcher.models import GraphOptions, GraphStitchError
        from microscope_stitcher.solver import solve_segment_graph

        # Two contradictory parallel routes cause the weak bridge to exceed a tiny gate.
        with self.assertRaisesRegex(GraphStitchError, "disconnected after residual rejection"):
            solve_segment_graph(
                ["a", "b", "c", "d"],
                [
                    edge("a", "b", 0, 0),
                    edge("c", "d", 0, 0),
                    edge("a", "c", 0, 0),
                    edge("b", "d", 1000, 0),
                ],
                "a",
                GraphOptions(residual_reject_px=1, huber_scale_px=10000),
            )

    def test_solver_remains_translation_only_for_negative_anchor_dy(self):
        from microscope_stitcher.solver import solve_segment_graph

        solved = solve_segment_graph(
            ["upper", "lower"],
            [edge("upper", "lower", 5, -20)],
            "upper",
        )
        self.assertTranslationClose(solved["lower"], (5, -20))
        self.assertFalse(hasattr(solved["lower"], "rotation"))


if __name__ == "__main__":
    unittest.main()
