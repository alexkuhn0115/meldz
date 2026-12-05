"""Deterministic quadrature rules used by MELDz."""

from __future__ import annotations

import math

import numpy as np


def uniform_midpoint_rule(*, lower, upper, cells):
    """Return cell midpoints and normalized weights for a uniform prior."""
    lower = float(lower)
    upper = float(upper)
    if not math.isfinite(lower) or not math.isfinite(upper) or upper <= lower:
        raise ValueError("quadrature bounds must be finite with lower < upper")
    if isinstance(cells, bool) or int(cells) != cells or int(cells) < 1:
        raise ValueError("quadrature cells must be a positive integer")

    cells = int(cells)
    edges = np.linspace(lower, upper, cells + 1)
    nodes = 0.5 * (edges[:-1] + edges[1:])
    weights = np.full(cells, 1.0 / cells)
    return nodes, weights


def uniform_gauss_legendre_rule(*, lower, upper, order):
    """Return nodes and normalized weights for a uniform prior."""
    lower = float(lower)
    upper = float(upper)
    if not math.isfinite(lower) or not math.isfinite(upper) or upper <= lower:
        raise ValueError("quadrature bounds must be finite with lower < upper")
    if (
        isinstance(order, (bool, np.bool_))
        or not np.isfinite(order)
        or order < 1
        or int(order) != order
    ):
        raise ValueError("quadrature order must be a positive integer")

    order = int(order)
    standard_nodes, standard_weights = np.polynomial.legendre.leggauss(order)
    midpoint = 0.5 * (lower + upper)
    half_width = 0.5 * (upper - lower)
    nodes = midpoint + half_width * standard_nodes
    weights = 0.5 * standard_weights
    return nodes, weights


def validated_quadrature_weights(nodes, weights=None):
    """Return normalized positive weights aligned with quadrature nodes."""
    nodes = np.asarray(nodes, dtype=float).reshape(-1)
    if nodes.size == 0 or not np.all(np.isfinite(nodes)):
        raise ValueError("quadrature nodes must be a nonempty finite vector")
    if weights is None:
        return np.full(nodes.size, 1.0 / nodes.size)

    weights = np.asarray(weights, dtype=float).reshape(-1)
    if weights.size != nodes.size:
        raise ValueError("quadrature weights must match the quadrature nodes")
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError("quadrature weights must be finite and strictly positive")
    if not math.isclose(float(weights.sum()), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("quadrature weights must sum to one")
    return weights.copy()
