"""Dataclasses for CVI: CVIResult, MarketData, CVIConfig."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class MarketSlice:
    """Market data for a single expiry."""

    T: float  # time to expiry in years
    F: float  # forward price
    sigma_star: float  # anchor ATM volatility
    z: np.ndarray  # normalized log-moneyness per option
    k: np.ndarray  # log-forward moneyness per option
    v_mid: np.ndarray  # mid variance (IV_mid^2), NaN if no bid or no ask
    v_bid: np.ndarray  # bid variance, NaN if no bid
    v_ask: np.ndarray  # ask variance, NaN if no ask
    vega_bid: np.ndarray  # Black-Scholes vega at bid IV
    vega_ask: np.ndarray  # Black-Scholes vega at ask IV
    has_bid: np.ndarray  # boolean mask: option has a bid quote
    has_ask: np.ndarray  # boolean mask: option has an ask quote


@dataclass
class CVIConfig:
    """Configuration for CVI calibration."""

    knots: np.ndarray  # interior knots z_0 ... z_{n-1}
    n_calendar_strikes: int = 20  # number of strikes for calendar spread discretization
    n_butterfly_points: int = 50  # number of points for butterfly discretization
    lambda_reg: float = 0.05  # TV regularization weight
    max_iter: int = 2  # butterfly linearization iterations (Deschâtres 2026 §"Numerical Results": two iterations)
    convergence_tol: float = 1e-6  # informational early-exit tol on relative weight change
    n_pdf_check: int = 500  # fine grid size for PDF verification


@dataclass
class CVIResult:
    """Result of CVI calibration for one or more expiries."""

    weights: dict[float, np.ndarray] = field(default_factory=dict)  # T -> B-spline weights
    cvi_params: dict[float, np.ndarray] = field(default_factory=dict)  # T -> [v_atm, skew, c_0..c_{n-1}]
    iterations: int = 0
    converged: bool = False  # paper-faithful: True iff final surface is arbitrage-free (no PDF violations)
    solver_status: str = ""
    objective_value: float = 0.0
    butterfly_violations: dict[float, int] = field(default_factory=dict)  # T -> count
    final_weight_change: float = 0.0  # informational: ||w_k - w_{k-1}||_inf / ||w_k||_inf at final iter


@dataclass
class RawOptionData:
    """Raw options data before CVI-specific processing."""

    calls: pd.DataFrame
    puts: pd.DataFrame
    expiry_dates: list[str]
    spot: float
    risk_free_rate: float = 0.0
