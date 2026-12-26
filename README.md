# Steady heat conduction on a square plate

A unit square has one hot edge and three cold edges. The five-point finite difference solver computes the steady temperature with Gauss–Seidel, Jacobi or successive over-relaxation (SOR).

| Temperature field | Largest update per sweep |
|:---:|:---:|
| ![Temperature contours with the hot edge at the top](assets/temperature_field.png) | ![Gauss–Seidel maximum update decays to below 1e-8](assets/convergence.png) |

| Verification | Result |
|---|---:|
| Exact center temperature | 0.25 |
| Gauss–Seidel center, 51 × 51 nodes, tolerance $10^{-8}$ | 0.2499974824 |
| Sweeps at that tolerance, Jacobi / Gauss–Seidel / SOR | 5,716 / 3,023 / 151 |
| Observed interior order, $L^2$ / $L^\infty$ | 1.990 / 1.907 |

## Run

From the repository root, install the dependencies and reproduce all four 200 dpi figures.

```bash
python -m pip install -r requirements.txt
python main.py --grid 51 --tol 1e-8 --save-dir assets --no-show --verify
python -m pytest -q
```

Running `python main.py` uses the same grid, tolerance and output directory. It saves the two Gauss–Seidel plots and displays them together. Use `--no-show` for a headless run. The optional `--verify` flag compares all three methods on the requested grid and runs a separate fixed refinement study. Choose a different `--save-dir` to keep the reference figures intact.

## Physics and indexing

For constant isotropic conductivity and zero internal heat generation, the steady energy balance reduces to Laplace's equation, $\nabla^2 T=0$. The top edge at $y=1$ is held at $T=1$. Both sides and the bottom are at $T=0$, except at the two top corners where the hot edge takes precedence.

The array uses `T[i, j]` at $(x,y)=(jh,1-ih)$ with $h=1/(N-1)$. Row zero is the top. The spacing cancels in the equal-spacing stencil. Each interior node has a target value

$$
A_{i,j}=\frac{T_{i-1,j}+T_{i+1,j}+T_{i,j-1}+T_{i,j+1}}{4}.
$$

Gauss–Seidel sweeps from top to bottom and left to right, so the upper and left neighbors already hold new values. Jacobi reads only from the previous grid. SOR updates in the same order as Gauss–Seidel using $T\gets T+\omega(A-T)$, with $\omega=2/(1+\sin(\pi/(N-1)))$ by default.

All three start with a zero interior and stop when $\max_{i,j}|T_{i,j}^{k+1}-T_{i,j}^k|$ falls below the tolerance. This measures the update per sweep. It differs from both the discrete equation residual and the error against the exact solution. The comparison times include only the solver call and vary by machine.

![Sweeps and wall time for the three solvers](assets/method_comparison.png)

## Fourier verification

Separating variables and expanding the constant top boundary in a sine series gives

$$
T(x,y)=\frac{4}{\pi}\sum_{n=1,3,5,\ldots}
\frac{\sin(n\pi x)}{n}\frac{\sinh(n\pi y)}{\sinh(n\pi)}.
$$

Rotating the hot edge through all four sides and adding the solutions gives a uniform temperature of one. Symmetry makes the four center contributions identical, so each is exactly $1/4$. The [reference evaluator](src/verification.py) sums the slowly decaying part analytically and uses bounded exponentials for the remainder.

![Interior and full-square L2 and maximum errors versus grid spacing](assets/grid_convergence.png)

The refinement study uses SOR with a $10^{-12}$ update threshold on 17, 33, 65 and 129 nodes per side. The $L^2$ error is the square root of the trapezoidal integral of squared nodal error. $L^\infty$ is the largest absolute nodal error. Slopes come from a linear fit of log error against log spacing.

**Why two regions?** The hot edge meets cold sides abruptly. On the fixed interior square $[1/8,7/8]^2$, both errors decay approximately quadratically. Across the full square, $L^2$ falls roughly linearly and the maximum stays near 0.00718 as nodes approach the corner jumps. A single center value cannot establish spatial order.

[MIT license](LICENSE)
