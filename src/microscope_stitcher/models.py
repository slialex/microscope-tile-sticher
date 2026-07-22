"""Shared immutable models for high-precision graph stitching."""

from dataclasses import dataclass


class GraphStitchError(RuntimeError):
    """Raised when image evidence cannot support a safe graph solution."""


@dataclass(frozen=True)
class Translation:
    dx: float
    dy: float


@dataclass(frozen=True)
class TileInformation:
    dynamic_range: float
    gradient_energy: float
    feature_count: int
    foreground_fraction: float
    low_information: bool


@dataclass(frozen=True)
class GraphOptions:
    registration_max_dim: int = 400
    retry_max_dim: int = 800
    high_precision: bool = True
    max_inferred_fraction: float = 0.20
    max_consecutive_inferred: int = 2
    feature_ratio: float = 0.72
    feature_min_inliers: int = 12
    feature_max_mad_px: float = 12.0
    phase_min_response: float = 0.25
    matcher_agreement_px: float = 40.0
    huber_scale_px: float = 80.0
    residual_reject_px: float = 240.0
    preview_background_threshold: int = 22


def validate_graph_options(options: GraphOptions) -> None:
    if options.registration_max_dim < 16 or options.retry_max_dim < 16:
        raise ValueError("graph registration dimensions must be at least 16")
    if options.retry_max_dim < options.registration_max_dim:
        raise ValueError(
            "graph retry dimension must be at least the initial dimension"
        )
    if not 0 <= options.max_inferred_fraction <= 1:
        raise ValueError("graph maximum inferred fraction must be in [0, 1]")
    if options.max_consecutive_inferred < 0:
        raise ValueError("graph maximum consecutive inferred must be non-negative")
    if not 0 < options.feature_ratio < 1:
        raise ValueError("graph feature ratio must be in (0, 1)")
    if options.feature_min_inliers < 1:
        raise ValueError("graph feature minimum inliers must be positive")
    positive = (
        options.feature_max_mad_px,
        options.phase_min_response,
        options.matcher_agreement_px,
        options.huber_scale_px,
        options.residual_reject_px,
    )
    if any(value <= 0 for value in positive):
        raise ValueError("graph matching and residual thresholds must be positive")
    if not 0 <= options.preview_background_threshold <= 255:
        raise ValueError("graph preview background threshold must be in [0, 255]")
