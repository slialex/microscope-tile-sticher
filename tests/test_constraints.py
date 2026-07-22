import unittest
from types import SimpleNamespace



class ConstraintTests(unittest.TestCase):
    def proposal(self, dx, dy, index, weight=0.8):
        from microscope_stitcher.constraints import ConstraintProposal
        from microscope_stitcher.models import Translation

        return ConstraintProposal(
            "R01_S001",
            "R02_S001",
            Translation(dx, dy),
            weight,
            f"pair-{index}",
        )

    def test_consensus_retains_three_pairs_and_rejects_outlier(self):
        from microscope_stitcher.constraints import aggregate_constraint

        result = aggregate_constraint(
            [
                self.proposal(700, 1200, 1),
                self.proposal(706, 1195, 2),
                self.proposal(698, 1204, 3),
                self.proposal(4000, 200, 4),
            ]
        )

        self.assertEqual(result.pair_count, 3)
        self.assertEqual(set(result.evidence_ids), {"pair-1", "pair-2", "pair-3"})
        self.assertAlmostEqual(result.translation.dx, 700, delta=5)
        self.assertAlmostEqual(result.translation.dy, 1200, delta=5)
        self.assertGreaterEqual(result.weight, 0.05)
        self.assertLessEqual(result.weight, 1.0)

    def test_one_pair_cannot_anchor_segment(self):
        from microscope_stitcher.constraints import InsufficientConstraintError, aggregate_constraint

        with self.assertRaises(InsufficientConstraintError):
            aggregate_constraint([self.proposal(700, 1200, 1)])

    def test_equal_displacement_clusters_are_ambiguous(self):
        from microscope_stitcher.constraints import AmbiguousConstraintError, aggregate_constraint

        values = [
            self.proposal(700, 1200, 1),
            self.proposal(705, 1198, 2),
            self.proposal(3000, 500, 3),
            self.proposal(3004, 505, 4),
        ]
        with self.assertRaises(AmbiguousConstraintError):
            aggregate_constraint(values)

    def test_candidate_enumeration_uses_only_adjacent_rows(self):
        from microscope_stitcher.constraints import enumerate_adjacent_segment_pairs

        segments = [
            SimpleNamespace(id="a", row=0),
            SimpleNamespace(id="b", row=1),
            SimpleNamespace(id="c", row=2),
            SimpleNamespace(id="d", row=4),
        ]
        pairs = enumerate_adjacent_segment_pairs(segments)

        self.assertIn((segments[0], segments[1]), pairs)
        self.assertIn((segments[1], segments[2]), pairs)
        self.assertNotIn((segments[0], segments[2]), pairs)
        self.assertFalse(any("d" in (a.id, b.id) for a, b in pairs))

    def test_scaffold_connects_only_disconnected_components(self):
        from microscope_stitcher.constraints import connect_components_with_scaffold
        from microscope_stitcher.models import Translation

        existing = [
            __import__("microscope_stitcher.constraints", fromlist=["ConstraintEdge"]).ConstraintEdge(
                "b", "c", Translation(5, 100), 0.8, 3, ("image",)
            )
        ]
        combined, inferred = connect_components_with_scaffold(
            ["a", "b", "c"],
            existing,
            {"a": Translation(0, 0), "b": Translation(20, 100), "c": Translation(25, 200)},
            {"a": 0, "b": 1, "c": 2},
        )

        self.assertEqual(len(combined), 2)
        self.assertEqual(len(inferred), 1)
        self.assertEqual(inferred[0].upper_segment, "a")
        self.assertEqual(inferred[0].lower_segment, "b")
        self.assertEqual(inferred[0].translation, Translation(20, 100))
        self.assertEqual(inferred[0].pair_count, 0)
        self.assertIn("inferred_acquisition_scaffold", inferred[0].evidence_ids)


if __name__ == "__main__":
    unittest.main()
