import unittest
from types import SimpleNamespace



def evidence(method, dx, dy, **kwargs):
    from microscope_stitcher.matching import MatchEvidence
    from microscope_stitcher.models import Translation

    defaults = dict(
        score=0.8,
        inlier_count=0,
        mad_px=2.0,
        accepted=True,
        reason="accepted",
    )
    defaults.update(kwargs)
    return MatchEvidence(method, Translation(dx, dy), **defaults)


def info(low=False):
    from microscope_stitcher.models import TileInformation

    return TileInformation(80, 12, 40, 0.2, low)


def decision(status, dx=None, dy=None):
    from microscope_stitcher.models import Translation
    from microscope_stitcher.segments import PairDecision

    translation = None if dx is None else Translation(dx, dy)
    return PairDecision(
        status=status,
        translation=translation,
        accepted=translation is not None,
        confidence_tier="high" if translation is not None else "unresolved",
        inferred=False,
        match_sources=("test",) if translation is not None else (),
        reason=status,
    )


def records(count, row=0):
    return [
        SimpleNamespace(
            relative_path=f"R{row + 1:02d}/tile_{index + 1:03d}.jpg",
            row=row,
            row_name=f"R{row + 1:02d}",
            tile_index=index + 1,
        )
        for index in range(count)
    ]


class EvidenceFusionTests(unittest.TestCase):
    def test_two_agreeing_methods_form_strong_consensus(self):
        from microscope_stitcher.segments import fuse_pair_evidence

        result = fuse_pair_evidence(
            [evidence("m2", 901, 8), evidence("sift", 896, 11, inlier_count=35)],
            (info(), info()),
        )

        self.assertEqual(result.status, "strong_consensus")
        self.assertTrue(result.accepted)
        self.assertAlmostEqual(result.translation.dx, 898.5)

    def test_hundreds_of_tight_features_override_weak_conflict(self):
        from microscope_stitcher.segments import fuse_pair_evidence

        result = fuse_pair_evidence(
            [
                evidence("sift", 1200, -7, inlier_count=240, mad_px=1.2),
                evidence("m2", 2800, 100, score=0.08),
            ],
            (info(), info()),
        )

        self.assertEqual(result.status, "feature_override")
        self.assertEqual(result.translation.dx, 1200)

    def test_blank_endpoint_wins_over_background_correlation(self):
        from microscope_stitcher.segments import fuse_pair_evidence

        result = fuse_pair_evidence(
            [evidence("m2", 900, 0, score=0.99)],
            (info(), info(low=True)),
        )

        self.assertEqual(result.status, "low_information")
        self.assertFalse(result.accepted)

    def test_conflicting_weak_methods_stay_ambiguous(self):
        from microscope_stitcher.segments import fuse_pair_evidence

        result = fuse_pair_evidence(
            [
                evidence("m2", 700, 0, score=0.15),
                evidence("phase", 1700, 90, score=0.3, phase_response=0.3),
            ],
            (info(), info()),
        )

        self.assertEqual(result.status, "ambiguous")
        self.assertFalse(result.accepted)


class RowSegmentTests(unittest.TestCase):
    def test_reliable_links_preserve_y_jitter_and_snake_direction(self):
        from microscope_stitcher.segments import build_row_segments

        positive, positive_links = build_row_segments(
            records(3, row=0),
            [decision("strong_consensus", 100, 3), decision("strong_consensus", 96, -2)],
        )
        negative, negative_links = build_row_segments(
            records(3, row=1),
            [decision("strong_consensus", -101, 4), decision("strong_consensus", -98, -1)],
        )

        self.assertEqual(len(positive), 1)
        self.assertEqual(len(negative), 1)
        self.assertEqual(positive[0].local_positions["R01/tile_003.jpg"], (196, 1))
        self.assertEqual(negative[0].local_positions["R02/tile_003.jpg"], (-199, 3))
        self.assertTrue(all(link.accepted for link in positive_links + negative_links))

    def test_ambiguous_link_splits_segments_without_placeholder(self):
        from microscope_stitcher.segments import build_row_segments

        row_records = records(4)
        segments, links = build_row_segments(
            row_records,
            [
                decision("strong_consensus", 100, 0),
                decision("ambiguous"),
                decision("strong_consensus", 97, 2),
            ],
        )

        self.assertEqual(len(segments), 2)
        paths = [path for segment in segments for path in segment.paths]
        self.assertEqual(paths, [record.relative_path for record in row_records])
        self.assertEqual(len(set(paths)), 4)
        self.assertFalse(links[1].accepted)

    def test_isolated_break_is_inferred_but_three_are_not(self):
        from microscope_stitcher.models import GraphOptions
        from microscope_stitcher.segments import build_row_segments

        links = [decision("strong_consensus", 100, 1) for _ in range(6)]
        links[2] = decision("ambiguous")
        segments, measured = build_row_segments(
            records(7),
            links,
            GraphOptions(max_inferred_fraction=0.20, max_consecutive_inferred=2),
        )
        self.assertEqual(len(segments), 1)
        self.assertEqual(measured[2].status, "inferred_row_prior")
        self.assertTrue(measured[2].inferred)

        three_gaps = [decision("strong_consensus", 100, 0) for _ in range(7)]
        three_gaps[2:5] = [decision("ambiguous") for _ in range(3)]
        split, measured = build_row_segments(
            records(8), three_gaps, GraphOptions(max_inferred_fraction=1.0)
        )
        self.assertGreater(len(split), 1)
        self.assertFalse(any(link.inferred for link in measured[2:5]))

    def test_consecutive_blank_acquisition_frames_use_audited_row_prior(self):
        from microscope_stitcher.segments import build_row_segments

        decisions = [
            decision("strong_consensus", 100, 2),
            decision("low_information"),
            decision("low_information"),
            decision("low_information"),
            decision("strong_consensus", 104, -2),
        ]
        segments, measured = build_row_segments(records(6), decisions)

        self.assertEqual(len(segments), 1)
        self.assertEqual(
            [link.status for link in measured[1:4]],
            ["acquisition_gap_prior"] * 3,
        )
        self.assertTrue(all(link.inferred for link in measured[1:4]))
        self.assertEqual(
            segments[0].local_positions["R01/tile_005.jpg"],
            (406, 2),
        )

    def test_validate_inference_gates_accepts_20_percent_rejects_above(self):
        from microscope_stitcher.models import GraphOptions, GraphStitchError
        from microscope_stitcher.segments import RowLink, validate_inference_gates

        def links(total, inferred_indices):
            return [
                RowLink(
                    first_path=f"R01/tile_{index + 1:03d}.jpg",
                    second_path=f"R01/tile_{index + 2:03d}.jpg",
                    status="inferred_row_prior" if index in inferred_indices else "strong_consensus",
                    translation=None,
                    accepted=True,
                    inferred=index in inferred_indices,
                    confidence_tier="inferred" if index in inferred_indices else "high",
                    match_sources=(),
                    reason="test",
                )
                for index in range(total)
            ]

        validate_inference_gates(links(5, {2}), GraphOptions(), "R01")
        with self.assertRaisesRegex(GraphStitchError, "R01.*inferred fraction"):
            validate_inference_gates(links(9, {2, 6}), GraphOptions(), "R01")
        with self.assertRaisesRegex(GraphStitchError, "tile_003.*tile_006"):
            validate_inference_gates(
                links(6, {2, 3, 4}),
                GraphOptions(max_inferred_fraction=1.0),
                "R01",
            )


if __name__ == "__main__":
    unittest.main()
