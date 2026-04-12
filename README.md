# CVI — Convex Volatility Interpolation

Python implementation of **Convex Volatility Interpolation** (CVI): arbitrage-aware fitting of an implied volatility surface with **pure quadratic programming** (CVXPY), plus Matplotlib and Plotly visualization.

## Reference

The method is due to **Fabrice Deschâtres** (*Convex Volatility Interpolation*, Risk, Cutting Edge, February 2026). Official research hub (abstract, links to Risk.net and PDFs): [volptima.com/research](https://volptima.com/research). Preprint: [SSRN 4831218](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4831218).

In this repository, the full mathematical specification, notation, and implementation checklist are in [`cvi-implementation-plan.md`](cvi-implementation-plan.md) (see its opening section for the same citation). A standalone spec for a TypeScript port is in [`cvi-typescript-spec.md`](cvi-typescript-spec.md).

## The model (short)

CVI represents **implied variance** *v* = σ² per expiry as a **cubic B-spline** in normalized log-moneyness *z* = log(*K*/*F*) / (σ\*√*T*), with *F* the forward and σ\* an ATM anchor. We **optimize B-spline weights** so that *v*(*z*) is a linear functional of the QP variables.

- **Objective:** weighted least squares to mid variance where bid and ask exist; soft penalties for crossing bid/ask via slack variables; optional **total-variation-style** regularization on convexity along *z* (implemented with linear inequalities and auxiliary variables so the problem stays a **QP**).
- **Constraints:** variance positivity, linear tails in log-strike, **no calendar spread** on total variance *T·v* (with *z* adjusted per expiry and forward), tail calendar conditions, **Lee** tail slope bounds, and **no butterfly** conditions on the risk-neutral density. Butterfly constraints use a **linearization** of a convex function of (*v*, *v*′, *v*″) around the previous iterate; the solver **re-solves the QP** until convergence.

Together, this yields a **convex QP** at each iteration, fast enough for production-style surfaces. Details, equation numbers, and constraint numbering match the narrative in [`cvi-implementation-plan.md`](cvi-implementation-plan.md).

## Example output (BTC)

Figures are stored as PNG files under [`docs/images/`](docs/images/). Each plot below is a **clickable link** to that file (useful in GitHub or any viewer that resolves repository-relative URLs).

### 3D implied volatility surface

[![3D implied volatility surface](docs/images/btc_surface_3d.png)](docs/images/btc_surface_3d.png)

[Open `btc_surface_3d.png`](docs/images/btc_surface_3d.png)

### Fit vs market

[![Volatility fit vs mid quotes](docs/images/btc_vol_fit.png)](docs/images/btc_vol_fit.png)

[Open `btc_vol_fit.png`](docs/images/btc_vol_fit.png)

### Total variance (T · v(z))

[![Total variance by expiry](docs/images/btc_total_variance.png)](docs/images/btc_total_variance.png)

[Open `btc_total_variance.png`](docs/images/btc_total_variance.png)

### Spline shape (v, v′, v″)

[![Spline shape](docs/images/btc_spline_shape.png)](docs/images/btc_spline_shape.png)

[Open `btc_spline_shape.png`](docs/images/btc_spline_shape.png)

### Risk-neutral PDF (butterfly margin)

[![PDF](docs/images/btc_pdf.png)](docs/images/btc_pdf.png)

[Open `btc_pdf.png`](docs/images/btc_pdf.png)

### Shape function v(z) / v*

[![Shape function across expiries](docs/images/btc_shape_function.png)](docs/images/btc_shape_function.png)

[Open `btc_shape_function.png`](docs/images/btc_shape_function.png)

Regenerate plots (e.g. into `figures/`) with:

```bash
uv run python scripts/run_surface.py --source btc --save figures/
```

Interactive Plotly surface:

```bash
uv run python scripts/run_surface_plotly.py --source btc --save figures/
```

## Tech stack

| Layer | Technology | Notes |
|-------|------------|--------|
| Language | Python ≥ 3.11 | |
| Package manager | [uv](https://github.com/astral-sh/uv) | Use `uv run` / `uv sync`; avoid `pip` in this repo |
| Optimization | CVXPY + QP solvers | No SOCP/SDP atoms; slacks + linear constraints only |
| Numerics | NumPy, Sciipy | B-splines (`scipy.interpolate.BSpline`) |
| Data | pandas, pyarrow | |
| Market data | yfinance (equities), HTTP API (crypto) | |
| Plots | Matplotlib, Plotly | |

## Project layout

| Path | Role |
|------|------|
| `src/cvi/basis.py` | B-spline basis |
| `src/cvi/data.py` | Load SPY / BTC / ETH option chains |
| `src/cvi/qp_builder.py` | CVXPY problem construction |
| `src/cvi/solver.py` | Multi-pass calibration, butterfly linearization |
| `src/cvi/viz.py` | Matplotlib figures and calibration report |
| `src/cvi/types.py` | Dataclasses (`CVIConfig`, `CVIResult`, …) |
| `scripts/run_surface.py` | CLI: calibrate + save PNGs |
| `scripts/run_surface_plotly.py` | CLI: Plotly surface |
| `tests/` | Pytest suite |
| `cvi-implementation-plan.md` | Full math spec and implementation plan |
| `cvi-typescript-spec.md` | TS port specification |

## Common tasks

```bash
uv sync                           # install deps (including dev group)
uv run pytest                     # tests (add -m "not slow" to skip live data)
uv run ruff check src/ tests/     # lint
uv run mypy src/cvi/              # types
```


