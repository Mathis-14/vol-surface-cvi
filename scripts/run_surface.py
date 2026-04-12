"""Run CVI volatility surface calibration and display results.

Usage:
    uv run python scripts/run_surface.py --source btc
    uv run python scripts/run_surface.py --source spy
    uv run python scripts/run_surface.py --source btc --lambda 0.1 --max-dte 90
    uv run python scripts/run_surface.py --source spy --save figures/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description="CVI volatility surface calibration")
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
                        help="Directory to save figures (omit to show interactively)")
    args = parser.parse_args()

    # ��─ Load data ───────────────────────────────────────────────────────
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

    # ── Configure ───────────────────────────────────────────────────────
    from cvi.types import CVIConfig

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

    # ── Calibrate ───────────────────────────────────────────────────────
    from cvi.viz import calibrate_and_report, plot_all, print_report

    result, report = calibrate_and_report(slices, config)
    print_report(report)

    # ── Plot ────────────────────────────────────────────────────────────
    if args.save:
        import matplotlib
        matplotlib.use("Agg")

    figs = plot_all(result, config, slices, show=(args.save is None))

    if args.save:
        save_dir = Path(args.save)
        save_dir.mkdir(parents=True, exist_ok=True)
        for name, fig in figs.items():
            out = save_dir / f"{args.source}_{name}.png"
            fig.savefig(out, dpi=150, bbox_inches="tight")
            print(f"Saved {out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
