"""End-to-end high-precision segment-graph registration pipeline."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, replace
import math
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from .constraints import (
    AmbiguousConstraintError,
    ConstraintProposal,
    InsufficientConstraintError,
    aggregate_constraint,
    connect_components_with_scaffold,
)
from .matching import (
    MatchEvidence,
    match_m2,
    match_phase_translation,
    match_sift_translation,
    verify_translation,
)
from .models import GraphOptions, GraphStitchError, Translation, validate_graph_options
from .outputs import (
    atomic_write_csv,
    atomic_write_image,
    atomic_write_text,
    build_labeled_preview,
    build_masked_preview,
    build_positions_table,
    validate_final_row_order,
    validate_positions_table,
)
from .preprocess import load_prepared_tile, load_prepared_tiles
from .segments import build_row_segments, fuse_pair_evidence
from .solver import solve_segment_graph


OUTPUT_FILES = {
    "positions": "positions.csv",
    "pair_matches": "pair_matches.csv",
    "cross_row_matches": "cross_row_matches.csv",
    "segments": "segments.csv",
    "gaps": "gaps.csv",
    "preview": "preview.jpg",
    "labels": "preview_labels.jpg",
    "report": "registration_report.txt",
}


def public_output_names() -> tuple[str, ...]:
    """Return the complete set of files created by one stitch run."""

    return tuple(OUTPUT_FILES.values())


def _verified(evidence, first, second):
    if not evidence.accepted:
        return evidence
    thumbnail_translation = Translation(
        evidence.translation.dx * first.scale_x,
        evidence.translation.dy * first.scale_y,
    )
    verification = verify_translation(
        first.blue,
        second.blue,
        thumbnail_translation,
        minimum_signal_pixels=20,
        minimum_ncc=0.08,
    )
    return replace(
        evidence,
        accepted=evidence.accepted and verification.accepted,
        reason=(
            evidence.reason
            if verification.accepted
            else f"verification_{verification.reason}"
        ),
        verification_ncc=verification.ncc,
    )


def _match_pair(first, second, *, direction, width, height, options, cross_row):
    if cross_row:
        x_bounds = (-width + 1, width - 1)
        y_bounds = (0, height - 1)
    else:
        x_bounds = (0, width - 1) if direction > 0 else (-width + 1, 0)
        y_bounds = (-0.40 * height, 0.40 * height)
    results = [
        match_m2(first, second, x_bounds=x_bounds, y_bounds=y_bounds),
        match_sift_translation(first, second, direction=direction, options=options),
        match_phase_translation(first, second, options=options),
    ]
    return tuple(_verified(value, first, second) for value in results)


def _match_pair_with_retry(
    first_record,
    second_record,
    prepared,
    retry_cache,
    *,
    direction,
    width,
    height,
    options,
    cross_row,
):
    """Retry a rejected pair lazily at the requested higher resolution."""

    first = prepared[first_record.relative_path]
    second = prepared[second_record.relative_path]
    evidence = _match_pair(
        first,
        second,
        direction=direction,
        width=width,
        height=height,
        options=options,
        cross_row=cross_row,
    )
    decision = fuse_pair_evidence(
        evidence, (first.information, second.information), options
    )
    attempts = [("initial", evidence, decision)]
    should_retry = bool(
        options.high_precision
        and options.retry_max_dim > options.registration_max_dim
        and not decision.accepted
    )
    if not should_retry:
        return decision, attempts

    for record in (first_record, second_record):
        if record.relative_path not in retry_cache:
            retry_cache[record.relative_path] = load_prepared_tile(
                record, options.retry_max_dim
            )
    retry_first = retry_cache[first_record.relative_path]
    retry_second = retry_cache[second_record.relative_path]
    retry_evidence = _match_pair(
        retry_first,
        retry_second,
        direction=direction,
        width=width,
        height=height,
        options=options,
        cross_row=cross_row,
    )
    retry_decision = fuse_pair_evidence(
        retry_evidence,
        (retry_first.information, retry_second.information),
        options,
    )
    attempts.append(("retry", retry_evidence, retry_decision))
    return retry_decision, attempts


def _evidence_row(stage, first_path, second_path, evidence, decision=None):
    row = {
        "stage": stage,
        "first_relative_path": first_path,
        "second_relative_path": second_path,
        "method": evidence.method,
        "translation_x": evidence.translation.dx,
        "translation_y": evidence.translation.dy,
        "score": evidence.score,
        "inlier_count": evidence.inlier_count,
        "mad_px": evidence.mad_px,
        "phase_response": evidence.phase_response,
        "verification_ncc": evidence.verification_ncc,
        "overlap_pixels": evidence.overlap_pixels,
        "edge_clipped": evidence.edge_clipped,
        "accepted": evidence.accepted,
        "reason": evidence.reason,
    }
    if decision is not None:
        row.update(
            fusion_status=decision.status,
            fusion_accepted=decision.accepted,
            confidence_tier=decision.confidence_tier,
        )
    return row


def validate_output_scope(base_dir: Path, output_dir: Path):
    base_dir = base_dir.resolve()
    output_dir = output_dir.resolve()
    try:
        relative = output_dir.relative_to(base_dir)
    except ValueError:
        return
    if relative.parts and relative.parts[0].upper().startswith("R"):
        suffix = relative.parts[0][1:]
        if suffix.isdigit():
            raise ValueError("graph output directory cannot be inside a source row")


def check_overwrite(output_dir, names, force):
    existing = [output_dir / name for name in names if (output_dir / name).exists()]
    if existing and not force:
        raise ValueError(
            "graph outputs already exist; use --force to replace only graph outputs: "
            + ", ".join(path.name for path in existing)
        )


def run_stitch(args) -> int:
    started = time.monotonic()
    base_dir = args.input.resolve()
    output_dir = args.output_dir.resolve()
    options = GraphOptions(
        registration_max_dim=args.registration_max_dim,
        retry_max_dim=args.retry_max_dim,
        high_precision=args.high_precision,
        max_inferred_fraction=args.max_inferred_fraction,
        max_consecutive_inferred=args.max_consecutive_inferred,
    )
    validate_graph_options(options)
    validate_output_scope(base_dir, output_dir)
    output_names = public_output_names()
    check_overwrite(output_dir, output_names, args.force)

    from .discovery import discover_tiles

    records = discover_tiles(base_dir, validate_images=False)
    batch = load_prepared_tiles(records, options.registration_max_dim)
    prepared = {
        record.relative_path: tile
        for record, tile in zip(batch.records, batch.tiles)
    }
    retry_cache = {}
    by_row = defaultdict(list)
    for record in records:
        by_row[record.row].append(record)

    pair_diagnostics = []
    all_segments = []
    all_links = []
    pair_total = sum(max(0, len(values) - 1) for values in by_row.values())
    progress = tqdm(total=pair_total, desc="Registering row pairs", unit="pair")
    try:
        for row, row_records in sorted(by_row.items()):
            direction = 1 if row % 2 == 0 else -1
            decisions = []
            for first_record, second_record in zip(row_records, row_records[1:]):
                decision, attempts = _match_pair_with_retry(
                    first_record,
                    second_record,
                    prepared,
                    retry_cache,
                    direction=direction,
                    width=batch.source_width, height=batch.source_height,
                    options=options, cross_row=False,
                )
                decisions.append(decision)
                for attempt, evidence, attempt_decision in attempts:
                    stage = "row" if attempt == "initial" else "row_retry"
                    pair_diagnostics.extend(
                        _evidence_row(
                            stage,
                            first_record.relative_path,
                            second_record.relative_path,
                            value,
                            attempt_decision,
                        )
                        for value in evidence
                    )
                progress.update()
            segments, links = build_row_segments(row_records, decisions, options)
            all_segments.extend(segments)
            all_links.extend(links)
    finally:
        progress.close()

    segment_by_path = {
        path: segment for segment in all_segments for path in segment.paths
    }
    local_by_path = {
        path: segment.local_positions[path]
        for segment in all_segments for path in segment.paths
    }
    cross_diagnostics = []
    proposals_by_segments = defaultdict(list)
    cross_candidates = []
    all_adjacent_pairs = []
    for upper_row in sorted(by_row):
        lower_row = upper_row + 1
        if lower_row not in by_row:
            continue
        for upper in by_row[upper_row]:
            for lower in by_row[lower_row]:
                all_adjacent_pairs.append((upper, lower))

    for upper, lower in tqdm(
        all_adjacent_pairs,
        desc="Discovering cross-row overlap",
        unit="pair",
    ):
        scout = match_sift_translation(
            prepared[upper.relative_path],
            prepared[lower.relative_path],
            direction=0,
            options=options,
        )
        if scout.accepted or abs(upper.col - lower.col) <= 2:
            cross_candidates.append((upper, lower))

    cross_tile_translations = []
    for upper, lower in tqdm(
        cross_candidates, desc="Registering cross-row pairs", unit="pair"
    ):
        decision, attempts = _match_pair_with_retry(
            upper,
            lower,
            prepared,
            retry_cache,
            direction=0,
            width=batch.source_width, height=batch.source_height,
            options=options, cross_row=True,
        )
        for attempt, evidence, attempt_decision in attempts:
            stage = "cross_row" if attempt == "initial" else "cross_row_retry"
            cross_diagnostics.extend(
                _evidence_row(
                    stage,
                    upper.relative_path,
                    lower.relative_path,
                    value,
                    attempt_decision,
                )
                for value in evidence
            )
        if not decision.accepted or decision.translation is None:
            continue
        evidence = attempts[-1][1]
        cross_tile_translations.append(decision.translation)
        upper_segment = segment_by_path[upper.relative_path]
        lower_segment = segment_by_path[lower.relative_path]
        upper_local = local_by_path[upper.relative_path]
        lower_local = local_by_path[lower.relative_path]
        segment_translation = Translation(
            upper_local[0] + decision.translation.dx - lower_local[0],
            upper_local[1] + decision.translation.dy - lower_local[1],
        )
        accepted_evidence = [value for value in evidence if value.accepted]
        weight = max(
            0.05,
            min(1.0, np.mean([value.score for value in accepted_evidence])),
        )
        key = (upper_segment.id, lower_segment.id)
        proposals_by_segments[key].append(
            ConstraintProposal(
                upper_segment.id,
                lower_segment.id,
                segment_translation,
                float(weight),
                f"{upper.relative_path}|{lower.relative_path}",
            )
        )

    edges = []
    constraint_failures = []
    for key, proposals in tqdm(
        tuple(proposals_by_segments.items()),
        desc="Building segment constraints",
        unit="edge",
    ):
        try:
            edges.append(aggregate_constraint(proposals, options))
        except (InsufficientConstraintError, AmbiguousConstraintError) as error:
            constraint_failures.append(f"{key[0]}->{key[1]}: {error}")

    nodes = [segment.id for segment in all_segments]
    reliable_horizontal_steps = [
        abs(link.translation.dx)
        for link in all_links
        if link.accepted
        and not link.inferred
        and link.translation is not None
        and abs(link.translation.dx) > 1
    ]
    if not reliable_horizontal_steps:
        raise GraphStitchError("no reliable horizontal image step is available")
    horizontal_step = float(np.median(reliable_horizontal_steps))
    positive_vertical_steps = [
        value.dy for value in cross_tile_translations if value.dy > 1
    ]
    if not positive_vertical_steps:
        raise GraphStitchError(
            "no reliable cross-row vertical image step is available"
        )
    vertical_step = float(np.median(positive_vertical_steps))
    expected_offsets = {}
    for segment in all_segments:
        expected_x = [
            record.col * horizontal_step
            - segment.local_positions[record.relative_path][0]
            for record in segment.records
        ]
        expected_y = [
            segment.row * vertical_step
            - segment.local_positions[record.relative_path][1]
            for record in segment.records
        ]
        expected_offsets[segment.id] = Translation(
            float(np.median(expected_x)), float(np.median(expected_y))
        )
    edges, scaffold_edges = connect_components_with_scaffold(
        nodes,
        edges,
        expected_offsets,
        {segment.id: segment.row for segment in all_segments},
    )
    for edge in scaffold_edges:
        cross_diagnostics.append(
            {
                "stage": "acquisition_scaffold",
                "first_relative_path": edge.upper_segment,
                "second_relative_path": edge.lower_segment,
                "method": "inferred_acquisition_scaffold",
                "translation_x": edge.translation.dx,
                "translation_y": edge.translation.dy,
                "score": edge.weight,
                "inlier_count": 0,
                "mad_px": np.nan,
                "phase_response": np.nan,
                "verification_ncc": np.nan,
                "overlap_pixels": 0,
                "edge_clipped": False,
                "accepted": True,
                "reason": "no image-evidence path connected these graph components",
                "fusion_status": "inferred_acquisition_scaffold",
                "fusion_accepted": True,
                "confidence_tier": "inferred",
            }
        )
    anchor = all_segments[0].id
    solution = solve_segment_graph(
        nodes,
        edges,
        anchor,
        options,
    ) if len(nodes) > 1 else type(
        "SingleSolution", (), {
            "offsets": {anchor: Translation(0, 0)},
            "retained_edges": (), "rejected_edges": (),
            "max_retained_residual": 0.0,
        }
    )()

    scales = {
        path: (tile.scale_x, tile.scale_y) for path, tile in prepared.items()
    }
    positions = build_positions_table(
        all_segments, solution.offsets, all_links, scales,
        batch.source_width, batch.source_height,
    )
    validate_positions_table(
        positions, expected_paths={record.relative_path for record in records}
    )
    validate_final_row_order(positions)
    segment_rows = []
    for segment in all_segments:
        offset = positions.loc[
            positions.segment_id == segment.id,
            ["segment_global_x", "segment_global_y"],
        ].iloc[0]
        segment_rows.append(
            {
                "segment_id": segment.id,
                "row": segment.row,
                "row_name": segment.row_name,
                "first_path": segment.paths[0],
                "last_path": segment.paths[-1],
                "tile_count": len(segment.paths),
                "segment_global_x": offset.segment_global_x,
                "segment_global_y": offset.segment_global_y,
            }
        )
    gaps = [
        {
            "gap_type": (
                "acquisition_gap"
                if link.status == "acquisition_gap_prior"
                else "low_information_break"
                if link.status == "low_information"
                else "ambiguous_break"
            ),
            "first_path": link.first_path,
            "second_path": link.second_path,
            "reason": link.reason,
        }
        for link in all_links
        if not link.accepted or link.status == "acquisition_gap_prior"
    ]
    pair_table = pd.DataFrame(pair_diagnostics)
    cross_table = pd.DataFrame(cross_diagnostics)
    segment_table = pd.DataFrame(segment_rows)
    gaps_table = pd.DataFrame(gaps, columns=["gap_type", "first_path", "second_path", "reason"])
    preview = build_masked_preview(
        base_dir, positions, max_dimension=args.preview_max_dim,
        background_threshold=options.preview_background_threshold,
    )
    labels = build_labeled_preview(preview, positions)
    elapsed = time.monotonic() - started
    inferred = sum(link.status == "inferred_row_prior" for link in all_links)
    acquisition_gaps = sum(
        link.status == "acquisition_gap_prior" for link in all_links
    )
    report_lines = [
        "SUCCESS: high-precision segment-graph registration",
        f"tiles: {len(records)}",
        f"rows: {len(by_row)}",
        f"segments: {len(all_segments)}",
        f"retained_graph_edges: {len(solution.retained_edges)}",
        f"rejected_graph_edges: {len(solution.rejected_edges)}",
        f"maximum_retained_residual_px: {solution.max_retained_residual:.3f}",
        f"inferred_row_links: {inferred}/{len(all_links)}",
        f"blank_acquisition_gap_links: {acquisition_gaps}",
        f"inferred_acquisition_scaffold_edges: {len(scaffold_edges)}",
        f"recorded_gaps: {len(gaps)}",
        f"high_resolution_retry_tiles_loaded: {len(retry_cache)}",
        f"elapsed_seconds: {elapsed:.2f}",
        "rotation: 0 for every tile",
        "preview masking only; source and BigTIFF pixels are unchanged",
    ]
    if constraint_failures:
        report_lines.append("unused_constraints:")
        report_lines.extend(f"  - {value}" for value in constraint_failures)

    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(positions, output_dir / OUTPUT_FILES["positions"])
    atomic_write_csv(pair_table, output_dir / OUTPUT_FILES["pair_matches"])
    atomic_write_csv(cross_table, output_dir / OUTPUT_FILES["cross_row_matches"])
    atomic_write_csv(segment_table, output_dir / OUTPUT_FILES["segments"])
    atomic_write_csv(gaps_table, output_dir / OUTPUT_FILES["gaps"])
    atomic_write_image(preview, output_dir / OUTPUT_FILES["preview"])
    atomic_write_image(labels, output_dir / OUTPUT_FILES["labels"])
    atomic_write_text(
        "\n".join(report_lines) + "\n", output_dir / OUTPUT_FILES["report"]
    )
    print(f"Positions: {output_dir / OUTPUT_FILES['positions']}")
    print(f"Preview: {output_dir / OUTPUT_FILES['preview']}")
    return 0
