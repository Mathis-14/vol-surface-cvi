"""Module 0: Data pipelines for SPY (yfinance) and BTC (Deribit).

Processing steps (SPY):
1. Estimate forward F per expiry via put-call parity
2. Compute mid/bid/ask in variance space: v = IV²
3. Estimate sigma_star per expiry: weighted median of near-ATM IVs
4. Compute z = log(K/F) / (sigma_star * sqrt(T)) for each option
5. Filter: keep options with z in [z_min, z_max], IV in [1%, 450%]
6. Select tightest quotes across calls and puts
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf  # type: ignore[import-untyped]
from scipy.stats import norm

from cvi.types import MarketSlice


def black_scholes_vega(
    S: float, K: np.ndarray, T: float, r: float, sigma: np.ndarray
) -> np.ndarray:
    """Black-Scholes vega (dPrice/dσ)."""
    k_arr = np.asarray(K, dtype=np.float64)
    sig = np.asarray(sigma, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(S / k_arr) + (r + 0.5 * sig**2) * T) / (sig * np.sqrt(T))
    return np.asarray(S * norm.pdf(d1) * np.sqrt(T))


def load_spy_options(
    ticker: str = "SPY",
    min_dte: int = 7,
    max_dte: int = 365,
    iv_min: float = 0.01,
    iv_max: float = 4.50,
    z_range: tuple[float, float] = (-6.0, 6.0),
    near_atm_threshold: float = 0.06,
    parity_threshold: float = 0.16,
) -> list[MarketSlice]:
    """Load and process SPY option chain data from yfinance.

    Parameters
    ----------
    ticker : yfinance ticker symbol
    min_dte / max_dte : filter expiries by days to expiry
    iv_min / iv_max : IV filter bounds (as decimals, e.g. 0.01 = 1%)
    z_range : (z_min, z_max) filter on normalized moneyness
    near_atm_threshold : |k| threshold for sigma_star estimation
    parity_threshold : |log(K/S)| threshold for forward estimation

    Returns
    -------
    List of MarketSlice, one per expiry, sorted by T.
    """
    tk = yf.Ticker(ticker)
    spot = tk.info.get("regularMarketPrice") or tk.info.get("previousClose")
    if spot is None:
        raise ValueError(f"Could not get spot price for {ticker}")
    spot = float(spot)

    expiry_strings = tk.options
    if not expiry_strings:
        raise ValueError(f"No options found for {ticker}")

    today = dt.date.today()
    slices: list[MarketSlice] = []

    for exp_str in expiry_strings:
        exp_date = dt.date.fromisoformat(exp_str)
        dte = (exp_date - today).days
        if dte < min_dte or dte > max_dte:
            continue

        T = dte / 365.0
        chain = tk.option_chain(exp_str)
        calls = chain.calls.copy()
        puts = chain.puts.copy()

        # Basic cleaning
        for df in (calls, puts):
            df.rename(columns={"impliedVolatility": "iv"}, inplace=True)

        slice_result = _process_expiry(
            calls, puts, spot, T,
            iv_min=iv_min, iv_max=iv_max,
            z_range=z_range,
            near_atm_threshold=near_atm_threshold,
            parity_threshold=parity_threshold,
        )
        if slice_result is not None:
            slices.append(slice_result)

    slices.sort(key=lambda s: s.T)
    return slices


def _estimate_forward(
    calls: pd.DataFrame,
    puts: pd.DataFrame,
    spot: float,
    T: float,
    parity_threshold: float,
) -> float:
    """Estimate forward price via put-call parity on near-ATM options."""
    # Merge calls and puts on strike
    merged = pd.merge(
        calls[["strike", "bid", "ask"]],
        puts[["strike", "bid", "ask"]],
        on="strike",
        suffixes=("_call", "_put"),
    )

    log_moneyness = np.abs(np.log(merged["strike"] / spot))
    near_atm = merged[log_moneyness < parity_threshold].copy()

    if len(near_atm) < 2:
        # Fallback: use spot as forward
        return spot

    # F = K + C_mid - P_mid (assuming r ≈ 0 for simplicity, or F = (C-P)*e^(rT) + K)
    c_mid = (near_atm["bid_call"] + near_atm["ask_call"]) / 2
    p_mid = (near_atm["bid_put"] + near_atm["ask_put"]) / 2
    f_estimates = near_atm["strike"].values + c_mid.values - p_mid.values

    # Weighted by inverse distance to ATM
    weights = 1.0 / (np.abs(np.log(near_atm["strike"].values / spot)) + 0.01)
    F = float(np.average(f_estimates, weights=weights))

    if F <= 0 or np.isnan(F):
        return spot
    return F


def _estimate_sigma_star(
    iv_arr: np.ndarray, k_arr: np.ndarray, threshold: float
) -> float:
    """Weighted median of near-ATM implied volatilities."""
    mask = np.abs(k_arr) < threshold
    if mask.sum() < 2:
        # Fallback: use median of all
        return float(np.median(iv_arr))

    near_iv = iv_arr[mask]
    near_k = k_arr[mask]
    weights = 1.0 / (np.abs(near_k) + 0.01)

    # Weighted median via sorted cumulative weights
    sorted_idx = np.argsort(near_iv)
    sorted_iv = near_iv[sorted_idx]
    sorted_w = weights[sorted_idx]
    cum_w = np.cumsum(sorted_w)
    median_idx = np.searchsorted(cum_w, cum_w[-1] / 2)
    return float(sorted_iv[min(median_idx, len(sorted_iv) - 1)])


def _process_expiry(
    calls: pd.DataFrame,
    puts: pd.DataFrame,
    spot: float,
    T: float,
    iv_min: float,
    iv_max: float,
    z_range: tuple[float, float],
    near_atm_threshold: float,
    parity_threshold: float,
) -> MarketSlice | None:
    """Process a single expiry into a MarketSlice."""
    F = _estimate_forward(calls, puts, spot, T, parity_threshold)

    # Build unified quote table: best of calls and puts per strike
    all_strikes = np.union1d(
        np.asarray(calls["strike"].values), np.asarray(puts["strike"].values)
    )
    records: list[dict[str, Any]] = []

    calls_indexed = calls.set_index("strike")
    puts_indexed = puts.set_index("strike")

    for K in all_strikes:
        best: dict[str, Any] = {"strike": K}
        c = calls_indexed.loc[K] if K in calls_indexed.index else None
        p = puts_indexed.loc[K] if K in puts_indexed.index else None

        # Pick the quote with tighter spread or available data
        candidates = []
        for q, label in [(c, "call"), (p, "put")]:
            if q is None:
                continue
            # Handle MultiIndex (duplicate strikes)
            if isinstance(q, pd.DataFrame):
                q = q.iloc[0]
            iv = q.get("iv", np.nan)
            bid = q.get("bid", 0.0)
            ask = q.get("ask", 0.0)
            if np.isnan(iv) or iv < iv_min or iv > iv_max:
                continue
            candidates.append({"iv": iv, "bid": bid, "ask": ask, "label": label})

        if not candidates:
            continue

        # Prefer candidate with tightest IV spread, or just first available
        if len(candidates) == 1:
            chosen = candidates[0]
        else:
            # Both available: prefer the one with smaller bid-ask spread in IV
            spreads = []
            for cand in candidates:
                if cand["bid"] > 0 and cand["ask"] > 0:
                    spreads.append(cand["ask"] - cand["bid"])
                else:
                    spreads.append(np.inf)
            chosen = candidates[int(np.argmin(spreads))]

        best["iv"] = chosen["iv"]
        best["bid_price"] = chosen["bid"]
        best["ask_price"] = chosen["ask"]
        records.append(best)

    if len(records) < 5:
        return None

    df = pd.DataFrame(records)
    k_arr = np.asarray(np.log(np.asarray(df["strike"].values, dtype=np.float64) / F))

    sigma_star = _estimate_sigma_star(
        np.asarray(df["iv"].values, dtype=np.float64), k_arr, near_atm_threshold
    )
    if sigma_star <= 0:
        return None

    sqrt_T = np.sqrt(T)
    z_arr = k_arr / (sigma_star * sqrt_T)

    # Filter by z range
    mask = (z_arr >= z_range[0]) & (z_arr <= z_range[1])
    if mask.sum() < 5:
        return None

    df = df[mask].reset_index(drop=True)
    k_arr = k_arr[mask]
    z_arr = z_arr[mask]

    # Variance space
    iv = df["iv"].values

    # Bid/ask in variance space
    bid_prices = df["bid_price"].values
    ask_prices = df["ask_price"].values

    has_bid = bid_prices > 0
    has_ask = ask_prices > 0

    # For options with both bid and ask, compute variance bid/ask
    # Approximation: v_bid ≈ (IV - spread_factor)^2, v_ask ≈ (IV + spread_factor)^2
    # More precisely, use the quoted IVs as-is (yfinance gives mid IV)
    # We approximate bid/ask IVs from price bid/ask via vega
    vega = black_scholes_vega(F, df["strike"].values, T, 0.0, iv)
    vega = np.maximum(vega, 1e-10)

    # IV adjustment from price spread
    iv_bid = iv.copy()
    iv_ask = iv.copy()

    both_mask = has_bid & has_ask
    if both_mask.any():
        half_spread_iv = (ask_prices[both_mask] - bid_prices[both_mask]) / (2 * vega[both_mask])
        iv_bid[both_mask] = np.maximum(iv[both_mask] - half_spread_iv, iv_min)
        iv_ask[both_mask] = iv[both_mask] + half_spread_iv

    v_bid = np.where(has_bid, iv_bid**2, np.nan)
    v_ask = np.where(has_ask, iv_ask**2, np.nan)
    v_mid = np.where(both_mask, iv**2, np.nan)

    vega_bid = np.where(has_bid, black_scholes_vega(F, df["strike"].values, T, 0.0, iv_bid), 0.0)
    vega_ask = np.where(has_ask, black_scholes_vega(F, df["strike"].values, T, 0.0, iv_ask), 0.0)

    return MarketSlice(
        T=T,
        F=F,
        sigma_star=sigma_star,
        z=z_arr,
        k=k_arr,
        v_mid=v_mid,
        v_bid=v_bid,
        v_ask=v_ask,
        vega_bid=vega_bid,
        vega_ask=vega_ask,
        has_bid=has_bid,
        has_ask=has_ask,
    )
