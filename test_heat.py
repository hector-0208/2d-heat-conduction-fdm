import numpy as np
import pytest

from src.solver import solve_2d_heat
from src.verification import analytical_solution, grid_convergence, observed_orders


def test_fourier_reference():
    assert analytical_solution(0.5, 0.5) == pytest.approx(0.25, abs=1e-15)
    # Independent, direct sinh sum away from the hot edge.
    n = np.arange(1, 100, 2)
    series = 4 / np.pi * np.sum(np.sin(n * np.pi * 0.3) * np.sinh(n * np.pi * 0.7)
                                / (n * np.sinh(n * np.pi)))
    assert analytical_solution(0.3, 0.7) == pytest.approx(series, abs=1e-14)
    assert analytical_solution(0.5, 1 - 1e-10) == pytest.approx(1, abs=1e-9)


@pytest.mark.parametrize("method", ["jacobi", "gauss-seidel", "sor"])
def test_field_and_stopping_rule(method):
    t, sweeps, changes = solve_2d_heat(17, epsilon=1e-12, method=method)
    assert len(changes) == sweeps
    assert changes[-1] < 1e-12 <= changes[-2]
    assert np.all(t[0] == 1) and np.all(t[-1] == 0)
    assert np.all(t[1:, [0, -1]] == 0)
    assert t[8, 8] == pytest.approx(0.25, abs=1e-10)
    assert t[4, 8] > t[8, 8] > t[12, 8]
    np.testing.assert_allclose(t, t[:, ::-1], atol=1e-10, rtol=0)


def test_first_sweep_and_update_norm():
    gs, _, changes = solve_2d_heat(4, epsilon=1)
    jacobi, _, _ = solve_2d_heat(4, epsilon=1, method="jacobi")
    np.testing.assert_array_equal(gs[1:3, 1:3], [[0.25, 0.3125], [0.0625, 0.09375]])
    np.testing.assert_array_equal(jacobi[1:3, 1:3], [[0.25, 0.25], [0, 0]])
    assert changes == [0.3125]


def test_refinement():
    results = grid_convergence((17, 33, 65))
    np.testing.assert_allclose(observed_orders(results), [2, 2], atol=0.18)
    assert results[-1].full_linf > results[-1].linf


def test_invalid_or_unconverged_solve():
    with pytest.raises(RuntimeError):
        solve_2d_heat(9, max_iter=1)
    with pytest.raises(ValueError):
        solve_2d_heat(9, method="sor", omega=2)


def test_headless_output(tmp_path):
    from PIL import Image
    from main import main

    out = tmp_path / "figures"
    main(["--grid", "10", "--tol", "1e-6", "--save-dir", str(out), "--no-show"])
    for filename in ("temperature_field.png", "convergence.png"):
        with Image.open(out / filename) as image:
            assert min(image.info["dpi"]) >= 150
