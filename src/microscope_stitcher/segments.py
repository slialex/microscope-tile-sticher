"""Evidence fusion, controlled inference, and row-local segment geometry."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Iterable

import numpy as np

from .matching import MatchEvidence
from .models import GraphOptions, GraphStitchError, TileInformation, Translation


@dataclass(frozen=True)
class PairDecision:
    status: str
    translation: Translation | None
    accepted: bool
    confidence_tier: str
    inferred: bool
    match_sources: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class RowLink:
    first_path: str
    second_path: str
    status: str
    translation: Translation | None
    accepted: bool
    inferred: bool
    confidence_tier: str
    match_sources: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class RowSegment:
    id: str
    row: int
    row_name: str
    records: tuple[Any, ...]
    paths: tuple[str, ...]
    local_positions: dict[str, tuple[float, float]]


def _distance(first: MatchEvidence, second: MatchEvidence) -> float:
    return math.hypot(
        first.translation.dx - second.translation.dx,
        first.translation.dy - second.translation.dy,
    )


def fuse_pair_evidence(
    evidence: Iterable[MatchEvidence],
    endpoint_information: tuple[TileInformation, TileInformation],
    options: GraphOptions | None = None,
) -> PairDecision:
    """Fuse independent methods in a fixed, auditable priority order."""

    options = options or GraphOptions()
    evidence = tuple(evidence)
    if any(value.low_information for value in endpoint_information):
        return PairDecision(
            "low_information", None, False, "unresolved", False, (),
            "one or both endpoints contain insufficient image information",
        )

    accepted = [value for value in evidence if value.accepted]
    agreeing_pairs = [
        (first, second)
        for index, first in enumerate(accepted)
        for second in accepted[index + 1 :]
        if first.method != second.method
        and _distance(first, second) <= options.matcher_agreement_px
    ]
    if agreeing_pairs:
        first, second = min(agreeing_pairs, key=lambda pair: _distance(*pair))
        translation = Translation(
            (first.translation.dx + second.translation.dx) / 2.0,
            (first.translation.dy + second.translation.dy) / 2.0,
        )
        return PairDecision(
            "strong_consensus",
            translation,
            True,
            "high",
            False,
            tuple(sorted((first.method, second.method))),
            "two independent translation methods agree",
        )

    strong_features = [
        value
        for value in accepted
        if value.method == "sift"
        and value.inlier_count >= max(100, 4 * options.feature_min_inliers)
        and value.mad_px <= options.feature_max_mad_px / 2.0
    ]
    if strong_features:
        selected = max(strong_features, key=lambda value: value.inlier_count)
        return PairDecision(
            "feature_override",
            selected.translation,
            True,
            "high",
            False,
            ("sift",),
            "dense low-scatter SIFT translation overrides weaker conflict",
        )

    verified_phase = [
        value
        for value in accepted
        if value.method == "phase"
        and value.phase_response >= max(0.35, options.phase_min_response)
        and getattr(value, "verification_ncc", float("-inf")) >= 0.35
    ]
    if verified_phase:
        selected = max(verified_phase, key=lambda value: value.phase_response)
        return PairDecision(
            "phase_override",
            selected.translation,
            True,
            "medium",
            False,
            ("phase", "verification"),
            "strong phase response passed signal-aware verification",
        )

    return PairDecision(
        "ambiguous",
        None,
        False,
        "unresolved",
        False,
        tuple(sorted({value.method for value in accepted})),
        "independent image evidence does not agree",
    )


def validate_inference_gates(
    links: Iterable[RowLink],
    options: GraphOptions,
    row_name: str,
) -> None:
    links = tuple(links)
    gated = [link for link in links if link.status == "inferred_row_prior"]
    inferred_count = len(gated)
    fraction = inferred_count / max(1, len(links))
    if fraction > options.max_inferred_fraction + 1e-12:
        raise GraphStitchError(
            f"{row_name} inferred fraction {fraction:.1%} exceeds "
            f"{options.max_inferred_fraction:.1%}"
        )

    run = []
    for link in (*links, None):
        if link is not None and link.status == "inferred_row_prior":
            run.append(link)
            continue
        if len(run) > options.max_consecutive_inferred:
            raise GraphStitchError(
                f"{row_name} inferred run {run[0].first_path} through "
                f"{run[-1].second_path} exceeds "
                f"{options.max_consecutive_inferred} consecutive links"
            )
        run = []


def _infer_isolated_decisions(
    decisions: list[PairDecision],
    options: GraphOptions,
) -> list[PairDecision]:
    inferred = list(decisions)
    for index in range(1, len(decisions) - 1):
        current = decisions[index]
        previous = decisions[index - 1]
        following = decisions[index + 1]
        if (
            current.accepted
            or not previous.accepted
            or not following.accepted
            or previous.translation is None
            or following.translation is None
        ):
            continue
        proposed_fraction = (
            sum(value.inferred for value in inferred) + 1
        ) / max(1, len(decisions))
        if proposed_fraction > options.max_inferred_fraction + 1e-12:
            continue
        translation = Translation(
            (previous.translation.dx + following.translation.dx) / 2.0,
            (previous.translation.dy + following.translation.dy) / 2.0,
        )
        inferred[index] = PairDecision(
            "inferred_row_prior",
            translation,
            True,
            "inferred",
            True,
            (),
            "isolated link inferred from its two reliable neighboring steps",
        )
    return inferred


def _place_low_information_frames(
    decisions: list[PairDecision],
) -> list[PairDecision]:
    """Place true blank acquisition frames without treating background as evidence."""

    reliable = [
        value.translation
        for value in decisions
        if value.accepted
        and not value.inferred
        and value.translation is not None
    ]
    if not reliable:
        return list(decisions)
    prior = Translation(
        float(np.median([value.dx for value in reliable])),
        float(np.median([value.dy for value in reliable])),
    )
    return [
        PairDecision(
            "acquisition_gap_prior",
            prior,
            True,
            "acquisition_gap",
            True,
            (),
            "blank acquisition frame placed from robust same-row step; no image match claimed",
        )
        if value.status == "low_information"
        else value
        for value in decisions
    ]


def build_row_segments(
    records: Iterable[Any],
    decisions: Iterable[PairDecision],
    options: GraphOptions | None = None,
) -> tuple[list[RowSegment], list[RowLink]]:
    """Accumulate accepted row translations and split at unresolved links."""

    options = options or GraphOptions()
    records = tuple(records)
    decisions = list(decisions)
    if not records:
        raise ValueError("row segmentation requires at least one record")
    if len(decisions) != len(records) - 1:
        raise ValueError("row decisions must connect every adjacent record pair")
    row = records[0].row
    row_name = records[0].row_name
    if any(record.row != row for record in records):
        raise ValueError("row segmentation records must belong to one row")

    decisions = _place_low_information_frames(decisions)
    decisions = _infer_isolated_decisions(decisions, options)
    links = [
        RowLink(
            first_path=records[index].relative_path,
            second_path=records[index + 1].relative_path,
            status=value.status,
            translation=value.translation,
            accepted=value.accepted,
            inferred=value.inferred,
            confidence_tier=value.confidence_tier,
            match_sources=value.match_sources,
            reason=value.reason,
        )
        for index, value in enumerate(decisions)
    ]
    validate_inference_gates(links, options, row_name)

    segment_records = []
    local_positions: dict[str, tuple[float, float]] = {}
    segments = []
    x = y = 0.0

    def append_segment():
        if not segment_records:
            return
        segment_number = len(segments) + 1
        paths = tuple(record.relative_path for record in segment_records)
        segments.append(
            RowSegment(
                id=f"{row_name}_S{segment_number:03d}",
                row=row,
                row_name=row_name,
                records=tuple(segment_records),
                paths=paths,
                local_positions={path: local_positions[path] for path in paths},
            )
        )

    segment_records.append(records[0])
    local_positions[records[0].relative_path] = (x, y)
    for index, link in enumerate(links):
        next_record = records[index + 1]
        if link.accepted and link.translation is not None:
            x += link.translation.dx
            y += link.translation.dy
        else:
            append_segment()
            segment_records = []
            local_positions = {}
            x = y = 0.0
        segment_records.append(next_record)
        local_positions[next_record.relative_path] = (x, y)
    append_segment()
    return segments, links
