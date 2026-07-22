"""Robust translation-only optimization for the segment constraint graph."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import networkx as nx
import numpy as np
from scipy.optimize import least_squares

from .constraints import ConstraintEdge
from .models import GraphOptions, GraphStitchError, Translation


@dataclass(frozen=True)
class SegmentSolution:
    offsets: dict[str, Translation]
    retained_edges: tuple[ConstraintEdge, ...]
    rejected_edges: tuple[ConstraintEdge, ...]
    max_retained_residual: float

    def __getitem__(self, node: str) -> Translation:
        return self.offsets[node]

    @property
    def rejected_edge_count(self) -> int:
        return len(self.rejected_edges)


def _graph(nodes, edges):
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    for index, edge in enumerate(edges):
        graph.add_edge(
            edge.upper_segment,
            edge.lower_segment,
            weight=edge.weight,
            edge_index=index,
        )
    return graph


def _require_connected(nodes, edges, anchor, *, after_rejection=False):
    graph = _graph(nodes, edges)
    reachable = nx.node_connected_component(graph, anchor)
    missing = sorted(set(nodes).difference(reachable))
    if missing:
        if after_rejection:
            raise GraphStitchError(
                "segment graph disconnected after residual rejection; "
                f"orphan segments: {', '.join(missing)}"
            )
        raise GraphStitchError(
            f"segment graph has orphan segments: {', '.join(missing)}"
        )
    return graph


def _tree_initialization(nodes, edges, anchor):
    graph = _require_connected(nodes, edges, anchor)
    tree = nx.maximum_spanning_tree(graph, weight="weight")
    edge_lookup = {}
    for edge in edges:
        edge_lookup[frozenset((edge.upper_segment, edge.lower_segment))] = edge
    offsets = {anchor: np.zeros(2, dtype=np.float64)}
    for parent, child in nx.bfs_edges(tree, anchor):
        edge = edge_lookup[frozenset((parent, child))]
        translation = np.asarray(
            [edge.translation.dx, edge.translation.dy], dtype=np.float64
        )
        if parent == edge.upper_segment:
            offsets[child] = offsets[parent] + translation
        else:
            offsets[child] = offsets[parent] - translation
    return offsets


def _optimize(nodes, edges, anchor, initial, options):
    free_nodes = [node for node in nodes if node != anchor]
    node_index = {node: index for index, node in enumerate(free_nodes)}

    def pack(offsets):
        return np.concatenate([offsets[node] for node in free_nodes])

    def unpack(vector):
        offsets = {anchor: np.zeros(2, dtype=np.float64)}
        for node, index in node_index.items():
            offsets[node] = vector[2 * index : 2 * index + 2]
        return offsets

    def residuals(vector):
        offsets = unpack(vector)
        values = []
        for edge in edges:
            expected = np.asarray(
                [edge.translation.dx, edge.translation.dy], dtype=np.float64
            )
            difference = (
                offsets[edge.lower_segment]
                - offsets[edge.upper_segment]
                - expected
            )
            values.extend(np.sqrt(edge.weight) * difference)
        return np.asarray(values, dtype=np.float64)

    result = least_squares(
        residuals,
        pack(initial),
        loss="huber",
        f_scale=options.huber_scale_px,
    )
    if not result.success or not np.isfinite(result.x).all():
        raise GraphStitchError(f"segment graph optimization failed: {result.message}")
    return unpack(result.x)


def _raw_residual(edge, offsets):
    predicted = (
        offsets[edge.lower_segment] - offsets[edge.upper_segment]
    )
    expected = np.asarray(
        [edge.translation.dx, edge.translation.dy], dtype=np.float64
    )
    return float(np.linalg.norm(predicted - expected))


def _validate_row_order(offsets, node_rows):
    by_row = {}
    for node, row in node_rows.items():
        by_row.setdefault(row, []).append(offsets[node][1])
    medians = [(row, float(np.median(values))) for row, values in by_row.items()]
    medians.sort()
    for (upper_row, upper_y), (lower_row, lower_y) in zip(medians, medians[1:]):
        if lower_row > upper_row and lower_y <= upper_y:
            raise GraphStitchError(
                f"segment row order invalid: row {lower_row} is not below row {upper_row}"
            )


def solve_segment_graph(
    nodes: Iterable[str],
    edges: Iterable[ConstraintEdge],
    anchor: str,
    options: GraphOptions | None = None,
    *,
    node_rows: Mapping[str, int] | None = None,
) -> SegmentSolution:
    """Solve robust X/Y offsets and reject incompatible graph constraints."""

    options = options or GraphOptions()
    nodes = tuple(nodes)
    edges = tuple(edges)
    if not nodes or anchor not in nodes:
        raise ValueError("segment graph anchor must be one of its nodes")
    initial = _tree_initialization(nodes, edges, anchor)
    offsets = _optimize(nodes, edges, anchor, initial, options)
    retained = tuple(
        edge
        for edge in edges
        if _raw_residual(edge, offsets) <= options.residual_reject_px
    )
    rejected = tuple(edge for edge in edges if edge not in retained)
    _require_connected(nodes, retained, anchor, after_rejection=True)
    if rejected:
        initial = _tree_initialization(nodes, retained, anchor)
        offsets = _optimize(nodes, retained, anchor, initial, options)

    if node_rows is not None:
        _validate_row_order(offsets, node_rows)
    residuals = [_raw_residual(edge, offsets) for edge in retained]
    return SegmentSolution(
        offsets={
            node: Translation(float(value[0]), float(value[1]))
            for node, value in offsets.items()
        },
        retained_edges=retained,
        rejected_edges=rejected,
        max_retained_residual=max(residuals, default=0.0),
    )
