"""Interactive CVI 3D volatility surface with a snapshot-time slider.

Calibrates CVI from scratch for every snapshot in the consolidated parquet,
then renders a Plotly 3D surface where a slider lets you step through time.

Usage:
    uv run python scripts/interactive_surface_plotly.py --currency BTC
    uv run python scripts/interactive_surface_plotly.py --currency ETH
"""

from __future__ import annotations

import argparse
import sys
import time
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from cvi.basis import CVIBasis
from cvi.data import load_options_from_snapshot
from cvi.types import CVIConfig
from cvi.viz import calibrate_and_report

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "consolidated"
OUTPUT_DIR = REPO_ROOT / "plots" / "cvi"

N_Z_GRID = 80
Z_RANGE = (-6.0, 6.0)  # match the CVI knot range so the surface covers all calibrated points
N_T_GRID = 50  # dense T-grid for visualization (interpolation in total variance T*v(z))


def _build_config(lambda_reg: float, n_knots: int, max_iter: int) -> CVIConfig:
    knots = np.linspace(-6.0, 6.0, n_knots)
    knots[np.argmin(np.abs(knots))] = 0.0
    return CVIConfig(
        knots=knots,
        lambda_reg=lambda_reg,
        max_iter=max_iter,
        convergence_tol=1e-6,
        n_butterfly_points=50,
        n_pdf_check=500,
    )


def calibrate_all(
    currency: str,
    config: CVIConfig,
    min_dte: int,
    max_dte: int,
) -> list[dict]:
    parquet_path = DATA_DIR / f"{currency}_options_consolidated.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"Missing consolidated file: {parquet_path}")

    df_all = pd.read_parquet(parquet_path)
    df_all["snapshot_timestamp"] = pd.to_datetime(df_all["snapshot_timestamp"])
    snapshots = sorted(df_all["snapshot_timestamp"].unique())
    print(f"Loaded {len(snapshots)} snapshots from {parquet_path.name}")

    results: list[dict] = []
    for i, ts in enumerate(snapshots):
        t0 = time.perf_counter()
        print(f"[{i + 1}/{len(snapshots)}] {ts} ...", end=" ", flush=True)

        df_snap = df_all[df_all["snapshot_timestamp"] == ts]
        try:
            slices = load_options_from_snapshot(
                df_snap, snapshot_ts=ts, min_dte=min_dte, max_dte=max_dte
            )
        except Exception as exc:
            print(f"SKIP (load error: {exc})")
            continue

        if len(slices) < 2:
            print(f"SKIP (only {len(slices)} expiries)")
            continue

        try:
            result, report = calibrate_and_report(slices, config)
        except Exception as exc:
            print(f"SKIP (calibration error: {exc})")
            continue

        if not result.weights:
            print(f"SKIP (no weights; status={result.solver_status})")
            continue

        elapsed = time.perf_counter() - t0
        bf_total = sum(result.butterfly_violations.values())
        status = "OK (PDF>=0)" if bf_total == 0 else f"WARN ({bf_total} pdf violations)"
        print(f"{status} ({elapsed:.2f}s, chi2={report.chi_squared_total:.2f})")

        results.append({
            "timestamp": ts,
            "result": result,
            "slices": slices,
        })

    print(f"\nCalibrated {len(results)}/{len(snapshots)} snapshots successfully.")
    return results


def _evaluate_surface(
    basis: CVIBasis,
    result,
    slices,
    z_grid: np.ndarray,
    t_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate the IV surface on a dense (z, T) grid.

    CVI calibrates each expiry independently and the paper does not prescribe a
    time-interpolation scheme (Deschâtres 2026 Conclusion: "developing a
    sensible time-interpolation scheme between listed expiries with provable
    no-arbitrage guarantees would complement the framework").

    For visualization we interpolate **linearly in total variance T*v(z)**
    along T at fixed z. This is the safest choice: the no-calendar-spread
    constraint is exactly that T*v(z) is non-decreasing in T, so a linear
    interpolant cannot introduce calendar arbitrage between two arbitrage-free
    expiries.
    """
    sorted_slices = sorted(
        (sl for sl in slices if sl.T in result.weights), key=lambda s: s.T
    )
    if not sorted_slices:
        return z_grid, t_grid * 365.0, np.zeros((len(t_grid), len(z_grid)))

    Ts = np.array([sl.T for sl in sorted_slices])
    # Restrict the T grid to the calibrated range — outside is extrapolation we don't trust.
    t_clip = np.clip(t_grid, Ts[0], Ts[-1])

    # Variance per expiry per z: shape (n_expiries, n_z)
    v_per_expiry = np.stack(
        [basis.eval(z_grid, result.weights[sl.T]) for sl in sorted_slices]
    )
    tv_per_expiry = (Ts[:, None]) * v_per_expiry  # total variance T*v(z)

    # Linear interpolation in T of total variance, per z column.
    tv_dense = np.empty((len(t_clip), len(z_grid)))
    for j in range(len(z_grid)):
        tv_dense[:, j] = np.interp(t_clip, Ts, tv_per_expiry[:, j])

    v_dense = tv_dense / np.maximum(t_clip[:, None], 1e-10)
    IV = np.sqrt(np.maximum(v_dense, 0.0)) * 100.0
    return z_grid, t_clip * 365.0, IV


def _collect_market_points(slices) -> dict[str, np.ndarray]:
    z_all, dte_all, iv_all = [], [], []
    for sl in slices:
        both = sl.has_bid & sl.has_ask
        if not np.any(both):
            continue
        iv_mid = np.sqrt(np.maximum(sl.v_mid[both], 0.0)) * 100.0
        z_all.append(sl.z[both])
        dte_all.append(np.full(int(both.sum()), sl.T * 365.0))
        iv_all.append(iv_mid)
    if not z_all:
        return {"z": np.array([]), "dte": np.array([]), "iv": np.array([])}
    return {
        "z": np.concatenate(z_all),
        "dte": np.concatenate(dte_all),
        "iv": np.concatenate(iv_all),
    }


def build_plotly_figure(results: list[dict], currency: str, basis: CVIBasis) -> go.Figure:
    z_grid = np.linspace(Z_RANGE[0], Z_RANGE[1], N_Z_GRID)

    # Build a single shared T grid spanning the union of all snapshots' expiries
    # so the slider doesn't shift the y-axis range between frames.
    all_T = np.concatenate([
        np.array([sl.T for sl in r["slices"] if sl.T in r["result"].weights])
        for r in results
    ])
    t_grid = np.linspace(all_T.min(), all_T.max(), N_T_GRID)

    frames_data = []
    for r in results:
        z, dte, IV = _evaluate_surface(basis, r["result"], r["slices"], z_grid, t_grid)
        mkt = _collect_market_points(r["slices"])
        frames_data.append((z, dte, IV, mkt))

    z0, dte0, IV0, mkt0 = frames_data[0]
    surface_trace = go.Surface(
        x=z0, y=dte0, z=IV0,
        colorscale="Plasma", opacity=0.85, showscale=True,
        colorbar=dict(title=dict(text="IV (%)", font=dict(color="white")),
                      tickfont=dict(color="white")),
        name="CVI Surface",
    )
    scatter_trace = go.Scatter3d(
        x=mkt0["z"], y=mkt0["dte"], z=mkt0["iv"],
        mode="markers",
        marker=dict(size=3, color="red", line=dict(width=0.5, color="white")),
        name="Market IV",
    )

    frames = []
    slider_steps = []
    for r, (z, dte, IV, mkt) in zip(results, frames_data, strict=True):
        label = pd.Timestamp(r["timestamp"]).strftime("%Y-%m-%d %H:%M")
        frames.append(go.Frame(
            data=[
                go.Surface(x=z, y=dte, z=IV, colorscale="Plasma", opacity=0.85,
                           showscale=True,
                           colorbar=dict(title=dict(text="IV (%)", font=dict(color="white")),
                                         tickfont=dict(color="white"))),
                go.Scatter3d(x=mkt["z"], y=mkt["dte"], z=mkt["iv"], mode="markers",
                             marker=dict(size=3, color="red",
                                         line=dict(width=0.5, color="white"))),
            ],
            name=label,
        ))
        slider_steps.append(dict(
            method="animate",
            args=[[label], dict(mode="immediate",
                                frame=dict(duration=0, redraw=True),
                                transition=dict(duration=0))],
            label=label,
        ))

    fig = go.Figure(data=[surface_trace, scatter_trace], frames=frames)
    fig.update_layout(
        sliders=[dict(
            active=0,
            currentvalue=dict(prefix="Snapshot: ",
                              font=dict(color="white", size=14)),
            pad=dict(t=40),
            steps=slider_steps,
            font=dict(color="white"),
            bgcolor="#2a2a2a",
            activebgcolor="#4fc3f7",
            bordercolor="#555",
        )],
        scene=dict(
            xaxis=dict(title="z (normalized moneyness)", color="white", gridcolor="#333"),
            yaxis=dict(title="DTE (days)", color="white", gridcolor="#333"),
            zaxis=dict(title="Implied Volatility (%)", color="white", gridcolor="#333"),
            bgcolor="#121212",
        ),
        title=dict(
            text=f"CVI Volatility Surface — {currency} (Interactive)",
            font=dict(color="white", size=18),
            x=0.5,
        ),
        paper_bgcolor="#121212",
        plot_bgcolor="#121212",
        font=dict(color="white"),
        legend=dict(font=dict(color="white")),
        margin=dict(l=0, r=0, t=60, b=0),
    )
    return fig


def run(
    currency: str,
    lambda_reg: float,
    n_knots: int,
    min_dte: int,
    max_dte: int,
    max_iter: int,
    open_browser: bool,
) -> None:
    print("=" * 60)
    print(f"CVI INTERACTIVE SURFACE — {currency}")
    print("=" * 60)

    config = _build_config(lambda_reg, n_knots, max_iter)
    results = calibrate_all(currency, config, min_dte, max_dte)
    if not results:
        print("No successful calibrations. Nothing to plot.")
        return

    basis = CVIBasis(config.knots)
    print("\nAssembling Plotly figure...")
    fig = build_plotly_figure(results, currency, basis)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"cvi_interactive_surface_{currency}.html"
    fig.write_html(str(output_path), include_plotlyjs=True)
    print(f"\nSaved: {output_path}")

    if open_browser:
        webbrowser.open(f"file://{output_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Interactive CVI surface with snapshot slider."
    )
    parser.add_argument("--currency", default="BTC", choices=["BTC", "ETH"])
    parser.add_argument("--lambda", dest="lambda_reg", type=float, default=0.1)
    parser.add_argument("--knots", type=int, default=20)
    parser.add_argument("--min-dte", type=int, default=7)
    parser.add_argument("--max-dte", type=int, default=180)
    parser.add_argument("--max-iter", type=int, default=2,
                        help="Butterfly linearization iterations (paper default: 2)")
    parser.add_argument("--no-open", action="store_true",
                        help="Do not auto-open the HTML in a browser")
    args = parser.parse_args(argv)

    run(
        currency=args.currency,
        lambda_reg=args.lambda_reg,
        n_knots=args.knots,
        min_dte=args.min_dte,
        max_dte=args.max_dte,
        max_iter=args.max_iter,
        open_browser=not args.no_open,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
