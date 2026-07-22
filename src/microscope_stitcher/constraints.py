"""Cross-row segment proposal clustering and graph-edge construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import networkx as nx
import numpy as np

from .models import GraphOptions, Translation


class InsufficientConstraintError(RuntimeError):
    pass


class AmbiguousConstraintError(RuntimeError):
    pass


@dataclass(frozen=True)
class ConstraintProposal:
    upper_segment: str
    lower_segment: str
    translation: Translation
    weight: float
    evidence_id: str


@dataclass(frozen=True)
class ConstraintEdge:
    upper_segment: str
    lower_segment: str
    translation: Translation
    weight: float
    pair_count: int
    evidence_ids: tuple[str, ...]


def enumerate_adjacent_segment_pairs(segments: Iterable[Any]):
    """Return all segment pairs whose discovered rows are directly adjacent."""

    segments = tuple(segments)
    return [
        (upper, lower)
        for upper in segments
        for lower in segments
        if lower.row == upper.row + 1
    ]


def _components(values: np.ndarray, radius: float) -> list[list[int]]:
    remaining = set(range(len(values)))
    components = []
    while remaining:
        pending = [remaining.pop()]
        component = []
        while pending:
            current = pending.pop()
            component.append(current)
            neighbors = {
                index
                for index in remaining
                if np.linalg.norm(values[current] - values[index]) <= radius
            }
            remaining.difference_update(neighbors)
            pending.extend(neighbors)
        components.append(component)
    return components


def aggregate_constraint(
    proposals: Iterable[ConstraintProposal],
    options: GraphOptions | None = None,
) -> ConstraintEdge:
    """Build one segment edge from a unique multi-pair displacement cluster."""

    options = options or GraphOptions()
    proposals = tuple(proposals)
    if len(proposals) < 2:
        raise InsufficientConstraintError(
            "at least two independent image pairs must anchor a segment edge"
        )
    identities = {
        (value.upper_segment, value.lower_segment) for value in proposals
    }
    if len(identities) != 1:
        raise ValueError("constraint proposals must refer to one segment pair")

    values = np.asarray(
        [(value.translation.dx, value.translation.dy) for value in proposals],
        dtype=np.float64,
    )
    radius = max(60.0, 2.0 * options.matcher_agreement_px)
    components = sorted(_components(values, radius), key=len, reverse=True)
    if len(components[0]) < 2:
        raise InsufficientConstraintError("no repeated cross-row displacement")
    if len(components) > 1 and len(components[0]) == len(components[1]):
        raise AmbiguousConstraintError(
            "two equally supported cross-row displacement clusters"
        )

    selected_indices = components[0]
    selected_values = values[selected_indices]
    center = np.median(selected_values, axis=0)
    residuals = np.linalg.norm(selected_values - center, axis=1)
    median_residual = float(np.median(residuals))
    mad = float(np.median(np.abs(residuals - median_residual)))
    cutoff = max(options.matcher_agreement_px, median_residual + 3 * max(mad, 1.0))
    retained_indices = [
        selected_indices[index]
        for index, residual in enumerate(residuals)
        if residual <= cutoff
    ]
    if len(retained_indices) < 2:
        raise InsufficientConstraintError(
            "fewer than two cross-row pairs survive robust filtering"
        )
    retained = [proposals[index] for index in retained_indices]
    retained_values = values[retained_indices]
    center = np.median(retained_values, axis=0)
    scatter = float(
        np.median(np.linalg.norm(retained_values - center, axis=1))
    )
    base_weight = float(np.median([value.weight for value in retained]))
    pair_factor = min(1.0, len(retained) / 3.0)
    scatter_factor = 1.0 / (1.0 + scatter / max(radius, 1.0))
    weight = float(np.clip(base_weight * pair_factor * scatter_factor, 0.05, 1.0))
    upper_segment, lower_segment = next(iter(identities))
    return ConstraintEdge(
        upper_segment=upper_segment,
        lower_segment=lower_segment,
        translation=Translation(float(center[0]), float(center[1])),
        weight=weight,
        pair_count=len(retained),
        evidence_ids=tuple(value.evidence_id for value in retained),
    )


def connect_components_with_scaffold(
    nodes: Iterable[str],
    edges: Iterable[ConstraintEdge],
    expected_offsets: dict[str, Translation],
    node_rows: dict[str, int],
) -> tuple[list[ConstraintEdge], list[ConstraintEdge]]:
    """Add explicit low-weight priors only where image evidence cannot connect."""

    nodes = tuple(nodes)
    combined = list(edges)
    inferred = []
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(
        (edge.upper_segment, edge.lower_segment) for edge in combined
    )
    while nx.number_connected_components(graph) > 1:
        component_index = {
            node: index
            for index, component in enumerate(nx.connected_components(graph))
            for node in component
        }
        candidates = []
        for first_index, first in enumerate(nodes):
            for second in nodes[first_index + 1 :]:
                if component_index[first] == component_index[second]:
                    continue
                row_distance = abs(node_rows[first] - node_rows[second])
                first_expected = expected_offsets[first]
                second_expected = expected_offsets[second]
                spatial_distance = float(
                    np.hypot(
                        second_expected.dx - first_expected.dx,
                        second_expected.dy - first_expected.dy,
                    )
                )
                candidates.append(
                    (row_distance, spatial_distance, first, second)
                )
        if not candidates:
            raise InsufficientConstraintError(
                "cannot construct acquisition scaffold for graph components"
            )
        _, _, first, second = min(candidates)
        if (node_rows[first], first) <= (node_rows[second], second):
            upper, lower = first, second
        else:
            upper, lower = second, first
        upper_expected = expected_offsets[upper]
        lower_expected = expected_offsets[lower]
        edge = ConstraintEdge(
            upper_segment=upper,
            lower_segment=lower,
            translation=Translation(
                lower_expected.dx - upper_expected.dx,
                lower_expected.dy - upper_expected.dy,
            ),
            weight=0.05,
            pair_count=0,
            evidence_ids=("inferred_acquisition_scaffold",),
        )
        combined.append(edge)
        inferred.append(edge)
        graph.add_edge(upper, lower)
    return combined, inferred
