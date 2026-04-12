"""Run CVI volatility surface calibration with interactive Plotly plots.

Usage:
    uv run python scripts/run_surface_plotly.py --source btc
    uv run python scripts/run_surface_plotly.py --source spy
    uv run python scripts/run_surface_plotly.py --source btc --lambda 0.1 --max-dte 90
    uv run python scripts/run_surface_plotly.py --source spy --save figures/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from cvi.basis import CVIBasis
from cvi.qp_builder import butterfly_g
from cvi.types import CVIConfig, CVIResult, MarketSlice

# ══════════════════════════════════════════════════════════════════════════
# Plotly plotting functions
# ══════════════════════════════════════════════════════════════════════════

COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]


def plot_vol_fit(
    result: CVIResult,
    config: CVIConfig,
    slices: list[MarketSlice],
    n_curve: int = 200,
) -> go.Figure:
    """Plot fitted IV curves vs market bid/mid/ask per expiry."""
    basis = CVIBasis(config.knots)
    z_curve = np.linspace(config.knots[0], config.knots[-1], n_curve)
    sorted_slices = sorted(slices, key=lambda s: s.T)
    n_exp = len(sorted_slices)

    fig = make_subplots(
        rows=1, cols=n_exp,
        subplot_titles=[f"T={sl.T:.4f} ({sl.T*365:.0f}d)" for sl in sorted_slices],
    )

    for i, sl in enumerate(sorted_slices, 1):
        T = sl.T
        if T not in result.weights:
            continue
        w = result.weights[T]

        v_fit = basis.eval(z_curve, w)
        iv_fit = np.sqrt(np.maximum(v_fit, 0.0)) * 100

        fig.add_trace(
            go.Scatter(x=z_curve, y=iv_fit, mode="lines", name="CVI fit",
                       line=dict(color="#1f77b4", width=2),
                       showlegend=(i == 1)),
            row=1, col=i,
        )

        both = sl.has_bid & sl.has_ask
        if np.any(both):
            iv_mid = np.sqrt(np.maximum(sl.v_mid[both], 0.0)) * 100
            iv_bid = np.sqrt(np.maximum(sl.v_bid[both], 0.0)) * 100
            iv_ask = np.sqrt(np.maximum(sl.v_ask[both], 0.0)) * 100

            fig.add_trace(
                go.Scatter(x=sl.z[both], y=iv_ask, mode="lines",
                           line=dict(width=0), showlegend=False),
                row=1, col=i,
            )
            fig.add_trace(
                go.Scatter(x=sl.z[both], y=iv_bid, mode="lines",
                           fill="tonexty", fillcolor="rgba(128,128,128,0.15)",
                           line=dict(width=0), name="bid-ask",
                           showlegend=(i == 1)),
                row=1, col=i,
            )
            fig.add_trace(
                go.Scatter(x=sl.z[both], y=iv_mid, mode="markers",
                           marker=dict(color="black", size=3),
                           name="mid", showlegend=(i == 1)),
                row=1, col=i,
            )

    fig.update_layout(title="CVI Implied Volatility Fit", height=450)
    fig.update_xaxes(title_text="z (normalized moneyness)")
    fig.update_yaxes(title_text="IV (%)")
    return fig


def plot_spline_shape(
    result: CVIResult,
    config: CVIConfig,
    slices: list[MarketSlice],
    n_curve: int = 300,
) -> go.Figure:
    """Plot v(z), v'(z), v''(z) for each expiry."""
    basis = CVIBasis(config.knots)
    z_curve = np.linspace(config.knots[0], config.knots[-1], n_curve)
    sorted_slices = sorted(slices, key=lambda s: s.T)

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        subplot_titles=["Variance v(z)", "First derivative v'(z)", "Second derivative v''(z)"],
    )

    for j, sl in enumerate(sorted_slices):
        T = sl.T
        if T not in result.weights:
            continue
        w = result.weights[T]
        dte = T * 365
        label = f"{dte:.0f}d"
        color = COLORS[j % len(COLORS)]

        v = basis.eval(z_curve, w, deriv=0)
        v1 = basis.eval(z_curve, w, deriv=1)
        v2 = basis.eval(z_curve, w, deriv=2)

        fig.add_trace(go.Scatter(x=z_curve, y=v, mode="lines", name=label,
                                 line=dict(color=color), legendgroup=label,
                                 showlegend=True), row=1, col=1)
        fig.add_trace(go.Scatter(x=z_curve, y=v1, mode="lines", name=label,
                                 line=dict(color=color), legendgroup=label,
                                 showlegend=False), row=2, col=1)
        fig.add_trace(go.Scatter(x=z_curve, y=v2, mode="lines", name=label,
                                 line=dict(color=color), legendgroup=label,
                                 showlegend=False), row=3, col=1)

    for row in range(1, 4):
        fig.add_hline(y=0, line_dash="dot", line_color="black", opacity=0.5, row=row, col=1)

    fig.update_layout(title="CVI Cubic Spline Shape", height=700)
    fig.update_xaxes(title_text="z", row=3, col=1)
    fig.update_yaxes(title_text="v(z)", row=1, col=1)
    fig.update_yaxes(title_text="v'(z)", row=2, col=1)
    fig.update_yaxes(title_text="v''(z)", row=3, col=1)
    return fig


def plot_pdf(
    result: CVIResult,
    config: CVIConfig,
    slices: list[MarketSlice],
    n_curve: int = 500,
) -> go.Figure:
    """Plot the butterfly margin c(z) - g(v,s) per expiry."""
    basis = CVIBasis(config.knots)
    z_curve = np.linspace(config.knots[0], config.knots[-1], n_curve)
    sorted_slices = sorted(slices, key=lambda s: s.T)

    fig = go.Figure()

    for j, sl in enumerate(sorted_slices):
        T = sl.T
        if T not in result.weights:
            continue
        w = result.weights[T]
        v_star = sl.sigma_star**2
        dte = T * 365

        v = basis.eval(z_curve, w, deriv=0)
        s = (1.0 / v_star) * basis.eval(z_curve, w, deriv=1)
        c = (1.0 / v_star) * basis.eval(z_curve, w, deriv=2)
        k = z_curve * sl.sigma_star * np.sqrt(T)

        v_safe = np.maximum(v, 1e-10)
        g = butterfly_g(v_safe, s, k, v_star, T)
        margin = c - g

        fig.add_trace(go.Scatter(
            x=z_curve, y=margin, mode="lines", name=f"{dte:.0f}d",
            line=dict(color=COLORS[j % len(COLORS)]),
        ))

    fig.add_hline(y=0, line_dash="dash", line_color="red", opacity=0.7)
    fig.update_layout(
        title="Butterfly Margin (PDF non-negativity check)",
        xaxis_title="z",
        yaxis_title="c(z) - g(v, s)",
        height=400,
    )
    return fig


def plot_total_variance(
    result: CVIResult,
    config: CVIConfig,
    slices: list[MarketSlice],
    n_curve: int = 200,
) -> go.Figure:
    """Plot total variance T*v(z) across expiries."""
    basis = CVIBasis(config.knots)
    z_curve = np.linspace(config.knots[0], config.knots[-1], n_curve)
    sorted_slices = sorted(slices, key=lambda s: s.T)

    fig = go.Figure()

    for j, sl in enumerate(sorted_slices):
        T = sl.T
        if T not in result.weights:
            continue
        w = result.weights[T]
        dte = T * 365
        tv = T * basis.eval(z_curve, w)

        fig.add_trace(go.Scatter(
            x=z_curve, y=tv, mode="lines", name=f"{dte:.0f}d",
            line=dict(color=COLORS[j % len(COLORS)]),
        ))

    fig.update_layout(
        title="Total Variance (non-crossing = no calendar arbitrage)",
        xaxis_title="z",
        yaxis_title="T * v(z)",
        height=450,
    )
    return fig


def plot_shape_function(
    result: CVIResult,
    config: CVIConfig,
    slices: list[MarketSlice],
    n_curve: int = 200,
) -> go.Figure:
    """Plot shape function v(z)/v_star across expiries."""
    basis = CVIBasis(config.knots)
    z_curve = np.linspace(config.knots[0], config.knots[-1], n_curve)
    sorted_slices = sorted(slices, key=lambda s: s.T)

    fig = go.Figure()

    for j, sl in enumerate(sorted_slices):
        T = sl.T
        if T not in result.weights:
            continue
        w = result.weights[T]
        v_star = sl.sigma_star**2
        dte = T * 365
        shape = basis.eval(z_curve, w) / v_star

        fig.add_trace(go.Scatter(
            x=z_curve, y=shape, mode="lines", name=f"{dte:.0f}d",
            line=dict(color=COLORS[j % len(COLORS)]),
        ))

    fig.add_hline(y=1, line_dash="dot", line_color="black", opacity=0.5)
    fig.update_layout(
        title="Shape Function (normalized by ATM variance)",
        xaxis_title="z",
        yaxis_title="v(z) / v*",
        height=450,
    )
    return fig


def plot_surface_3d(
    result: CVIResult,
    config: CVIConfig,
    slices: list[MarketSlice],
    n_z: int = 80,
) -> go.Figure:
    """3-D surface plot of implied volatility: IV(z, T)."""
    basis = CVIBasis(config.knots)
    z_curve = np.linspace(config.knots[0], config.knots[-1], n_z)
    sorted_slices = sorted(slices, key=lambda s: s.T)
    Ts = [sl.T for sl in sorted_slices if sl.T in result.weights]

    if len(Ts) < 2:
        fig = go.Figure()
        fig.add_annotation(text="Need >= 2 expiries for 3-D surface",
                           xref="paper", yref="paper", x=0.5, y=0.5,
                           showarrow=False, font=dict(size=16))
        return fig

    IV = np.zeros((len(Ts), len(z_curve)))
    for i, T in enumerate(Ts):
        w = result.weights[T]
        v = basis.eval(z_curve, w)
        IV[i, :] = np.sqrt(np.maximum(v, 0.0)) * 100

    DTE = np.array(Ts) * 365

    fig = go.Figure(data=[go.Surface(
        x=z_curve, y=DTE, z=IV,
        colorscale="Viridis", opacity=0.9,
        colorbar=dict(title="IV (%)"),
    )])

    fig.update_layout(
        title="CVI Implied Volatility Surface",
        scene=dict(
            xaxis_title="z (moneyness)",
            yaxis_title="DTE (days)",
            zaxis_title="IV (%)",
        ),
        height=650,
    )
    return fig


def plot_all(
    result: CVIResult,
    config: CVIConfig,
    slices: list[MarketSlice],
    show: bool = True,
) -> dict[str, go.Figure]:
    """Generate all standard plots and optionally show them in browser."""
    figs: dict[str, go.Figure] = {}
    figs["vol_fit"] = plot_vol_fit(result, config, slices)
    figs["spline_shape"] = plot_spline_shape(result, config, slices)
    figs["pdf"] = plot_pdf(result, config, slices)
    figs["total_variance"] = plot_total_variance(result, config, slices)
    figs["shape_function"] = plot_shape_function(result, config, slices)
    figs["surface_3d"] = plot_surface_3d(result, config, slices)

    if show:
        for fig in figs.values():
            fig.show()

    return figs


# ══════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════


def main() -> int:
    parser = argparse.ArgumentParser(description="CVI volatility surface (Plotly)")
    parser.add_argument(
        "--source", choices=["spy", "btc", "eth"], default="btc",
        help="Data source: spy (yfinance), btc/eth (Deribit live API)",
    )
    parser.add_argument("--lambda", dest="lambda_reg", type=float, default=0.1,
                        help="TV regularization weight (default: 0.1)")
    parser.add_argument("--knots", type=int, default=20,
                        help="Number of knots (default: 20)")
    parser.add_argument("--min-dte", type=int, default=7, help="Min days to expiry")
    parser.add_argument("--max-dte", type=int, default=180, help="Max days to expiry")
    parser.add_argument("--max-iter", type=int, default=5, help="Max butterfly iterations")
    parser.add_argument("--save", type=str, default=None,
                        help="Directory to save figures as HTML (omit to open in browser)")
    args = parser.parse_args()

    # -- Load data -----------------------------------------------------------
    print(f"Loading {args.source.upper()} options (DTE {args.min_dte}-{args.max_dte})...")

    if args.source == "spy":
        from cvi.data import load_spy_options
        slices = load_spy_options(min_dte=args.min_dte, max_dte=args.max_dte)
    else:
        from cvi.data import load_btc_options
        slices = load_btc_options(
            currency=args.source.upper(),
            min_dte=args.min_dte,
            max_dte=args.max_dte,
        )

    if not slices:
        print("ERROR: No expiries loaded. Check network / parameters.")
        return 1

    print(f"Loaded {len(slices)} expiries, {sum(len(s.z) for s in slices)} total quotes")

    # -- Configure -----------------------------------------------------------
    knots = np.linspace(-6, 6, args.knots)
    knots[np.argmin(np.abs(knots))] = 0.0

    config = CVIConfig(
        knots=knots,
        lambda_reg=args.lambda_reg,
        max_iter=args.max_iter,
        convergence_tol=1e-6,
        n_butterfly_points=50,
        n_pdf_check=500,
    )

    # -- Calibrate -----------------------------------------------------------
    from cvi.viz import calibrate_and_report, print_report

    result, report = calibrate_and_report(slices, config)
    print_report(report)

    # -- Plot ----------------------------------------------------------------
    figs = plot_all(result, config, slices, show=(args.save is None))

    if args.save:
        save_dir = Path(args.save)
        save_dir.mkdir(parents=True, exist_ok=True)
        for name, fig in figs.items():
            out = save_dir / f"{args.source}_{name}.html"
            fig.write_html(str(out))
            print(f"Saved {out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
