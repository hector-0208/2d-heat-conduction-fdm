"""Figure builders. The caller controls file output and interactive display."""

import matplotlib.pyplot as plt
import numpy as np

INK, BLUE, TEAL, ORANGE = "#183149", "#3166ad", "#008379", "#c25626"


def _style(ax, title):
    ax.set_title(title, loc="left", color=INK, weight="bold", pad=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#bccad5")
    ax.tick_params(colors=INK, length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e1e8ee")


def plot_temperature_field(T, L=1.0):
    fig, ax = plt.subplots(figsize=(5.7, 4.8), layout="constrained")
    x = np.linspace(0, L, len(T))
    fill = ax.contourf(x, x[::-1], T, levels=np.linspace(0, 1, 101), cmap="inferno")
    lines = ax.contour(x, x[::-1], T, levels=[0.1, 0.25, 0.5, 0.75],
                       colors="white", linewidths=0.8)
    ax.clabel(lines, fmt="%g", fontsize=9)
    fig.colorbar(fill, ax=ax, label="Temperature  T", ticks=np.linspace(0, 1, 6))
    ax.set(aspect="equal", xlabel="x", ylabel="y")
    ax.set_title("Steady temperature", loc="left", weight="bold", color=INK, pad=12)
    return fig


def plot_convergence(residuals):
    fig, ax = plt.subplots(figsize=(5.7, 4.8), layout="constrained")
    _style(ax, "Gauss–Seidel convergence")
    ax.semilogy(range(1, len(residuals) + 1), residuals, color=TEAL, lw=2)
    ax.set(xlabel="Sweep", ylabel=r"Maximum update  $\|\Delta T\|_\infty$")
    return fig


def plot_comparison(timings, n, tol):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.1), layout="constrained")
    fig.suptitle(f"{n} × {n} nodes    /    Update tolerance {tol:g}", color=INK)
    labels = ["Gauss–Seidel", "Jacobi", "SOR"]
    for ax, values, title, fmt in zip(axes, zip(*timings), ["Sweeps", "Wall time (s)"], [",d", ".3g"]):
        _style(ax, title)
        ax.grid(False)
        bars = ax.barh(labels, values, color=[BLUE, ORANGE, TEAL], height=0.55)
        ax.bar_label(bars, labels=[format(v, fmt) for v in values], padding=5, color=INK)
        ax.set_xlim(0, 1.35 * max(values))
        ax.invert_yaxis()
        ax.xaxis.set_visible(False)
        ax.spines["bottom"].set_visible(False)
    return fig


def plot_refinement(results, orders):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), layout="constrained")
    nodes, h, l2, linf, full_l2, full_linf = np.array(results).T
    titles = [f"Interior slopes   {orders[0]:.2f}  /  {orders[1]:.2f}", "Full square"]
    for ax, title, l2_error, maximum in zip(axes, titles, [l2, full_l2], [linf, full_linf]):
        _style(ax, title)
        ax.loglog(h, l2_error, "o-", color=BLUE, lw=2, label=r"$L^2$")
        ax.loglog(h, maximum, "s-", color=ORANGE, lw=2, label=r"$L^\infty$")
        ax.set_xticks(h, [f"1/{int(n)-1}" for n in nodes])
        ax.minorticks_off()
        ax.invert_xaxis()
        ax.set(xlabel="Grid spacing  h", ylabel="Error vs. Fourier solution")
        ax.margins(y=0.18)
        ax.legend(frameon=False, loc="lower left", ncols=2)
    return fig
