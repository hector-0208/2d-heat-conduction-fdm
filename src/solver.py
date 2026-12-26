"""Five-point Laplace solver with a hot top edge."""

import math

import numpy as np


def solve_2d_heat(N=51, L=1.0, epsilon=1e-8, max_iter=20000, *,
                  method="gauss-seidel", omega=None):
    """Return (temperature, sweeps, max updates). Row 0 is y=L.

    L cancels from the equal-spacing stencil. Only SOR uses omega.
    The default relaxation factor is for the square Dirichlet problem.
    """
    if N < 3 or max_iter < 1:
        raise ValueError("Need at least three nodes and one sweep")
    if not all(math.isfinite(x) and x > 0 for x in (L, epsilon)):
        raise ValueError("L and epsilon must be positive and finite")
    if method not in ("gauss-seidel", "jacobi", "sor"):
        raise ValueError(f"Unknown method: {method}")
    if method == "sor":
        if omega is None:
            omega = 2 / (1 + math.sin(math.pi / (N - 1)))
        if not 0 < omega < 2:
            raise ValueError("SOR requires 0 < omega < 2")
    elif omega is not None:
        raise ValueError("omega is only used by SOR")

    # Python floats keep scalar sweeps inexpensive. Only Jacobi needs two grids.
    grid = [[0.0] * N for _ in range(N)]
    grid[0] = [1.0] * N
    target = [row.copy() for row in grid] if method == "jacobi" else grid
    history = []
    for sweep in range(1, max_iter + 1):
        max_change = 0.0
        for i in range(1, N - 1):
            above, row, below = grid[i - 1], grid[i], grid[i + 1]
            out = target[i]
            for j in range(1, N - 1):
                old = row[j]
                average = 0.25 * (below[j] + above[j] + row[j + 1] + row[j - 1])
                new = average if omega is None else old + omega * (average - old)
                out[j] = new
                max_change = max(max_change, abs(new - old))

        grid, target = target, grid
        history.append(max_change)
        if max_change < epsilon:
            return np.asarray(grid), sweep, history

    raise RuntimeError(f"{method} failed to converge in {max_iter} sweeps "
                       f"(max update {max_change:.3g})")
