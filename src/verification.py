"""Independent Fourier reference and mesh refinement on the unit square."""

from typing import NamedTuple

import numpy as np

from .solver import solve_2d_heat


def analytical_solution(x, y):
    """Evaluate the odd sine series at broadcastable unit-square coordinates."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    if not np.all((0 <= x) & (x <= 1) & (0 <= y) & (y <= 1)):
        raise ValueError("Coordinates must lie in the unit square")

    # Split sinh(n*pi*y)/sinh(n*pi) into r**n minus a small correction.
    # Sum the slowly decaying part exactly using Im(atanh(r*exp(i*pi*x))).
    distance = np.pi * (1 - y)
    leading = 0.5 * np.arctan2(2 * np.exp(-distance) * np.sin(np.pi * x),
                               -np.expm1(-2 * distance))
    correction = np.zeros_like(leading)
    for n in range(1, 14, 2):  # remaining terms decay at least as fast as exp(-15*pi)
        k = n * np.pi
        weight = np.exp(-k * (1 + y)) * np.expm1(-2 * n * distance) / np.expm1(-2 * k)
        correction += weight * np.sin(k * x) / n

    interior = (4 / np.pi) * (leading - correction)
    # The hot edge owns both corners, as in solve_2d_heat.
    return np.where(y == 1, 1.0, np.where((x == 0) | (x == 1) | (y == 0), 0.0, interior))


class GridError(NamedTuple):
    nodes: int
    h: float
    l2: float
    linf: float
    full_l2: float
    full_linf: float


def grid_convergence(sizes=(17, 33, 65, 129)):
    """Compare fixed interior and full-square norms including corner effects."""
    results = []
    for n in sizes:
        if n < 9 or (n - 1) % 8:
            raise ValueError("Use multiples of eight intervals to align the interior box")
        h = 1 / (n - 1)
        x = np.linspace(0, 1, n)
        exact = analytical_solution(x[None, :], x[::-1, None])
        field, _, _ = solve_2d_heat(n, epsilon=1e-12, method="sor")
        error = np.abs(field - exact)
        pad = (n - 1) // 8
        box = error[pad:-pad, pad:-pad]
        # Tensor trapezoidal weights integrate squared error on the fixed box.
        weights = np.ones(len(box))
        weights[[0, -1]] = 0.5
        l2 = h * np.sqrt(weights @ (box ** 2) @ weights)
        results.append(GridError(n, h, l2, box.max(), h * np.linalg.norm(error), error.max()))
    return results


def observed_orders(results):
    """Least-squares slopes of log(error) against log(h) on the interior box."""
    log_h = np.log([r.h for r in results])
    errors = np.array([(r.l2, r.linf) for r in results])
    return np.polyfit(log_h, np.log(errors), 1)[0]
