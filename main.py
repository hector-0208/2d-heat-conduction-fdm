"""Run the square-plate solver and optionally reproduce the verification plots."""

import argparse
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np

from src.solver import solve_2d_heat
from src.verification import analytical_solution, grid_convergence, observed_orders


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=int, default=51, help="nodes per side (default 51)")
    parser.add_argument("--tol", type=float, default=1e-8, help="maximum update threshold")
    parser.add_argument("--save-dir", type=Path, default=Path("assets"))
    parser.add_argument("--no-show", action="store_true", help="save without a GUI")
    parser.add_argument("--verify", action="store_true", help="compare methods and refine the mesh")
    args = parser.parse_args(argv)
    if args.grid < 3 or not np.isfinite(args.tol) or args.tol <= 0:
        parser.error("use at least 3 nodes and a finite, positive tolerance")
    if args.no_show:
        matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from src import visualize

    args.save_dir.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.savefig(args.save_dir / name, dpi=200)
        if args.no_show:
            plt.close(fig)

    methods = ["gauss-seidel", "jacobi", "sor"] if args.verify else ["gauss-seidel"]
    timings = []
    for method in methods:
        start = perf_counter()
        field, count, updates = solve_2d_heat(
            args.grid, epsilon=args.tol, method=method, max_iter=max(20000, 8 * args.grid**2)
        )
        elapsed = perf_counter() - start
        timings.append((count, elapsed))
        print(f"{method:12} {count:6} sweeps   {elapsed:.4f} s   max update {updates[-1]:.3e}")
        if method == "gauss-seidel":
            mid = args.grid // 2
            center = field[(args.grid - 1) // 2:mid + 1, (args.grid - 1) // 2:mid + 1].mean()
            print(f"Center: {center:.10f}   Fourier: {analytical_solution(0.5, 0.5):.10f}")
            save(visualize.plot_temperature_field(field), "temperature_field.png")
            save(visualize.plot_convergence(updates), "convergence.png")

    if args.verify:
        save(visualize.plot_comparison(timings, args.grid, args.tol), "method_comparison.png")
        results = grid_convergence()
        orders = observed_orders(results)
        print("  N   interior L2  interior Linf     full L2    full Linf")
        for row in results:
            print(f"{row.nodes:3}   {row.l2:11.4e}  {row.linf:13.4e} "
                  f" {row.full_l2:11.4e}  {row.full_linf:11.4e}")
        print(f"Interior orders: L2 = {orders[0]:.3f}, Linf = {orders[1]:.3f}")
        save(visualize.plot_refinement(results, orders), "grid_convergence.png")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
