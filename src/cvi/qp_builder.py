"""Module 2: QP construction (objective + constraints) for CVI calibration.

Builds a CVXPY quadratic program with:
  Objective:  Term 1 (LS mid) + Term 2 (above ask) + Term 3 (below bid) + Term 4 (TV reg)
  Constraints: C1-C6 (structural), C7-C8 (butterfly, linearized with DPP Parameters)

All formulated as pure QP: quadratic objective + linear constraints.
No cp.pos(), cp.tv(), cp.norm() or any SOCP/SDP atom.
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np

from cvi.basis import CVIBasis
from cvi.types import CVIConfig, MarketSlice

# ══════════════════════════════════════════════════════════════════════════
# Butterfly math helpers
# ══════════════════════════════════════════════════════════════════════════


def butterfly_g(
    v: np.ndarray, s: np.ndarray, k: np.ndarray, v_star: float, T: float
) -> np.ndarray:
    """Nonlinear butterfly lower bound: c >= g(v, s).

    The PDF is non-negative iff c(z) >= g(v(z), s(z)) for all z.

    Parameters
    ----------
    v : variance at evaluation points
    s : normalized skew (1/v_star * dv/dz) at evaluation points
    k : log-forward moneyness at evaluation points
    v_star : anchor ATM variance (sigma_star^2)
    T : time to expiry
    """
    sqrt_vT = np.sqrt(v * T)
    d1 = (-k + v * T / 2) / sqrt_vT
    d2 = (-k - v * T / 2) / sqrt_vT

    return np.asarray(
        (v_star / (2 * v)) * s**2
        + np.sqrt(v_star * T) * s
        - 2 * (1 + d1 * np.sqrt(v_star / v) * s + d1 * d2 * (v_star / (4 * v)) * s**2)
    )


def butterfly_dg_ds(
    v: np.ndarray, s: np.ndarray, k: np.ndarray, v_star: float, T: float
) -> np.ndarray:
    """Analytical dg/ds (beta_1) — derivative of butterfly bound w.r.t. normalized skew."""
    sqrt_vT = np.sqrt(v * T)
    d1 = (-k + v * T / 2) / sqrt_vT
    d2 = (-k - v * T / 2) / sqrt_vT

    return np.asarray(
        (v_star / v) * s
        + np.sqrt(v_star * T)
        - 2 * (d1 * np.sqrt(v_star / v) + d1 * d2 * (v_star / (2 * v)) * s)
    )


def butterfly_dg_dv(
    v: np.ndarray, s: np.ndarray, k: np.ndarray, v_star: float, T: float, dv: float = 1e-8
) -> np.ndarray:
    """Numerical dg/dv (beta_2) — derivative of butterfly bound w.r.t. variance."""
    g_plus = butterfly_g(v + dv, s, k, v_star, T)
    g_minus = butterfly_g(v - dv, s, k, v_star, T)
    return np.asarray((g_plus - g_minus) / (2 * dv))


def edge_s_bounds(v: float, k: float, v_star: float, T: float) -> tuple[float, float]:
    """Compute (s_lower, s_upper) from the butterfly quadratic at edge knots.

    At edges c=0, so the butterfly condition 0 >= g(v, s) becomes a quadratic in s.
    Returns the two roots; the PDF is non-negative when s is outside [s_lower, s_upper].

    Prerequisite: d1*d2 > 1 at the edge (ensures A_s < 0 and real roots).
    """
    d1d2 = k**2 / (v * T) - v * T / 4
    A = (v_star / (2 * v)) * (1 - d1d2)
    B = 2 * k * np.sqrt(v_star) / (v * np.sqrt(T))
    disc = v_star * (T + 4 / v)
    sqrt_disc = np.sqrt(disc)
    s1 = (-B + sqrt_disc) / (2 * A)
    s2 = (-B - sqrt_disc) / (2 * A)
    return (min(s1, s2), max(s1, s2))


def edge_bound_linearized(
    v_ref: float, k: float, v_star: float, T: float, which: str, dv: float = 1e-8
) -> tuple[float, float]:
    """Linearized edge bound: (s_bound_ref, ds_bound/dv).

    Parameters
    ----------
    which : 'lower' for z_{n-1} (right edge), 'upper' for z_0 (left edge).
    """
    s_lower, s_upper = edge_s_bounds(v_ref, k, v_star, T)
    bound_ref = s_lower if which == "lower" else s_upper

    s_lower_p, s_upper_p = edge_s_bounds(v_ref + dv, k, v_star, T)
    s_lower_m, s_upper_m = edge_s_bounds(v_ref - dv, k, v_star, T)

    bound_p = s_lower_p if which == "lower" else s_upper_p
    bound_m = s_lower_m if which == "lower" else s_upper_m
    ds_dv = (bound_p - bound_m) / (2 * dv)

    return bound_ref, ds_dv


def check_d1d2_condition(v: float, k: float, T: float) -> bool:
    """Verify d1*d2 > 1 prerequisite for edge butterfly constraints."""
    d1d2 = k**2 / (v * T) - v * T / 4
    return bool(d1d2 > 1)


# ══════════════════════════════════════════════════════════════════════════
# QP Builder
# ══════════════════════════════════════════════════════════════════════════


class CVIQPBuilder:
    """Build and manage the CVXPY QP for CVI calibration.

    Parameters
    ----------
    basis : CVIBasis
        B-spline basis (shared across expiries).
    slices : list[MarketSlice]
        Market data per expiry.
    config : CVIConfig
        Calibration configuration.
    """

    def __init__(
        self,
        basis: CVIBasis,
        slices: list[MarketSlice],
        config: CVIConfig,
    ) -> None:
        self.basis = basis
        self.slices = sorted(slices, key=lambda s: s.T)
        self.config = config
        self.expiries = [s.T for s in self.slices]

        # ── Decision variables ────────────────────────────────────
        self.w: dict[float, cp.Variable] = {
            s.T: cp.Variable(basis.n_basis, name=f"w_{i}") for i, s in enumerate(self.slices)
        }

        # Slack variables for above-ask / below-bid
        self.s_above: dict[float, cp.Variable] = {}
        self.s_below: dict[float, cp.Variable] = {}

        # TV regularization auxiliaries
        self.u_tv: dict[float, cp.Variable] = {}

        # ── C7/C8 butterfly DPP Parameters ────────────────────────
        # C7: A_bf_param @ w >= b_bf_param  (per expiry)
        # C8: a_edge_{left,right}_param @ w {>=,<=} b_edge_{left,right}_param
        self._bf_params: dict[float, dict[str, cp.Parameter]] = {}
        n_bf = config.n_butterfly_points

        for sl in self.slices:
            T = sl.T
            self._bf_params[T] = {
                "A_bf": cp.Parameter((n_bf, basis.n_basis), name=f"A_bf_{T:.4f}"),
                "b_bf": cp.Parameter(n_bf, name=f"b_bf_{T:.4f}"),
                "a_edge_left": cp.Parameter(basis.n_basis, name=f"a_eleft_{T:.4f}"),
                "b_edge_left": cp.Parameter(name=f"b_eleft_{T:.4f}"),
                "a_edge_right": cp.Parameter(basis.n_basis, name=f"a_eright_{T:.4f}"),
                "b_edge_right": cp.Parameter(name=f"b_eright_{T:.4f}"),
            }
            # Initialize to trivially satisfied but well-scaled.
            # C7: use the actual convexity evaluation matrix with a loose lower bound.
            v_star = sl.sigma_star**2
            z_bf_init = np.linspace(basis.knots[0], basis.knots[-1], n_bf + 2)[1:-1]
            B2_init = basis.design_matrix(z_bf_init, deriv=2)
            self._bf_params[T]["A_bf"].value = (1.0 / v_star) * B2_init
            self._bf_params[T]["b_bf"].value = -100.0 * np.ones(n_bf)
            # C8: use derivative evaluation vectors with loose bounds.
            B1_left_init = basis.design_matrix(np.array([basis.knots[0]]), deriv=1)[0]
            B1_right_init = basis.design_matrix(np.array([basis.knots[-1]]), deriv=1)[0]
            self._bf_params[T]["a_edge_left"].value = (1.0 / v_star) * B1_left_init
            self._bf_params[T]["b_edge_left"].value = -100.0
            self._bf_params[T]["a_edge_right"].value = (1.0 / v_star) * B1_right_init
            self._bf_params[T]["b_edge_right"].value = 100.0

        # ── Build problem ─────────────────────────────────────────
        obj_expr, obj_constraints = self._build_objective()
        struct_constraints = self._build_constraints()
        bf_constraints = self._build_butterfly_constraints()

        self.problem = cp.Problem(
            cp.Minimize(obj_expr),
            obj_constraints + struct_constraints + bf_constraints,
        )

    # ──────────────────────────────────────────────────────────────
    # Objective (4 terms)
    # ──────────────────────────────────────────────────────────────

    def _build_objective(self) -> tuple[cp.Expression, list[cp.Constraint]]:
        """Build the 4-term objective and associated slack constraints."""
        terms: list[cp.Expression] = []
        constraints: list[cp.Constraint] = []

        for sl in self.slices:
            T = sl.T
            w_T = self.w[T]
            v_star = sl.sigma_star**2

            # ── Term 1: Least-squares fit to mid ──────────────────
            has_both = sl.has_bid & sl.has_ask
            if has_both.any():
                z_mid = sl.z[has_both]
                v_mid = sl.v_mid[has_both]
                v_bid_both = sl.v_bid[has_both]
                v_ask_both = sl.v_ask[has_both]
                spread = v_ask_both - v_bid_both
                spread = np.maximum(spread, 1e-10)
                pen_weights = 1.0 / spread**2
                N_mid = float(has_both.sum())

                B_mid = self.basis.design_matrix(z_mid, deriv=0)
                residual = B_mid @ w_T - v_mid
                term1 = (1.0 / N_mid) * cp.sum(cp.multiply(pen_weights, cp.square(residual)))
                terms.append(term1)

                q_T = float(pen_weights.sum())
            else:
                q_T = 1.0

            # ── Term 2: Above-ask penalty (ask-only options) ──────
            ask_only = sl.has_ask & ~sl.has_bid
            if ask_only.any():
                z_ask = sl.z[ask_only]
                v_ask_vals = sl.v_ask[ask_only]
                vega_ask_vals = sl.vega_ask[ask_only]
                vega_sum = float(np.sum(vega_ask_vals)) + 1e-20
                ask_weights = q_T * vega_ask_vals / vega_sum
                N_ask = float(ask_only.sum())

                B_ask = self.basis.design_matrix(z_ask, deriv=0)
                n_ask = int(ask_only.sum())
                s_ab = cp.Variable(n_ask, nonneg=True, name=f"s_above_{T:.4f}")
                self.s_above[T] = s_ab

                constraints.append(s_ab >= B_ask @ w_T - v_ask_vals)
                term2 = (1.0 / N_ask) * cp.sum(cp.multiply(ask_weights, cp.square(s_ab)))
                terms.append(term2)

            # ── Term 3: Below-bid penalty (bid-only options) ──────
            bid_only = sl.has_bid & ~sl.has_ask
            if bid_only.any():
                z_bid = sl.z[bid_only]
                v_bid_vals = sl.v_bid[bid_only]
                vega_bid_vals = sl.vega_bid[bid_only]
                vega_sum = float(np.sum(vega_bid_vals)) + 1e-20
                bid_weights = q_T * vega_bid_vals / vega_sum
                N_bid = float(bid_only.sum())

                B_bid = self.basis.design_matrix(z_bid, deriv=0)
                n_bid = int(bid_only.sum())
                s_bl = cp.Variable(n_bid, nonneg=True, name=f"s_below_{T:.4f}")
                self.s_below[T] = s_bl

                constraints.append(s_bl >= v_bid_vals - B_bid @ w_T)
                term3 = (1.0 / N_bid) * cp.sum(cp.multiply(bid_weights, cp.square(s_bl)))
                terms.append(term3)

            # ── Term 4: TV regularization on normalized convexities ──
            n_knots = self.basis.n
            B2_knots = self.basis.design_matrix(self.basis.knots, deriv=2)
            n_tv = n_knots - 1
            u = cp.Variable(n_tv, nonneg=True, name=f"u_tv_{T:.4f}")
            self.u_tv[T] = u

            diff_B2 = (B2_knots[1:] - B2_knots[:-1]) / v_star
            diff_c = diff_B2 @ w_T
            constraints.append(u >= diff_c)
            constraints.append(u >= -diff_c)

            terms.append(self.config.lambda_reg * cp.sum(u))

        objective = cp.sum(terms) if terms else cp.Constant(0.0)
        return objective, constraints

    # ──────────────────────────────────────────────────────────────
    # Constraints C1-C6
    # ──────────────────────────────────────────────────────────────

    def _build_constraints(self) -> list[cp.Constraint]:
        """Build structural constraints C1-C6."""
        constraints: list[cp.Constraint] = []

        for i, sl in enumerate(self.slices):
            T = sl.T
            w_T = self.w[T]
            v_star = sl.sigma_star**2
            z_0 = self.basis.knots[0]
            z_n = self.basis.knots[-1]

            # ── C1: Linear extrapolation ──────────────────────────
            B2_left = self.basis.design_matrix(np.array([z_0]), deriv=2)
            B2_right = self.basis.design_matrix(np.array([z_n]), deriv=2)
            constraints.append(B2_left @ w_T == 0)
            constraints.append(B2_right @ w_T == 0)

            # ── C2: Positivity of variance (first expiry only) ───
            if i == 0:
                z_grid = np.linspace(z_0, z_n, 100)
                B_grid = self.basis.design_matrix(z_grid, deriv=0)
                constraints.append(B_grid @ w_T >= 0)

            # ── C3: Positivity in the tails ──────────────────────
            B1_left = self.basis.design_matrix(np.array([z_0]), deriv=1)
            B1_right = self.basis.design_matrix(np.array([z_n]), deriv=1)
            constraints.append(B1_left @ w_T <= 0)
            constraints.append(B1_right @ w_T >= 0)

            # ── C6: Lee's tail slope bounds ──────────────────────
            lee_bound = 0.999 * 2.0 * np.sqrt(v_star / T)
            constraints.append(B1_right @ w_T <= lee_bound)
            constraints.append(B1_left @ w_T >= -lee_bound)

        # ── C4: No calendar spread ───────────────────────────────
        constraints.extend(self._build_calendar_constraints())

        # ── C5: No calendar spread in tails ──────────────────────
        constraints.extend(self._build_tail_calendar_constraints())

        return constraints

    def _build_calendar_constraints(self) -> list[cp.Constraint]:
        """C4: Total variance non-decreasing across expiries."""
        constraints: list[cp.Constraint] = []
        r = self.config.n_calendar_strikes
        z_0 = self.basis.knots[0]
        z_n = self.basis.knots[-1]

        for idx in range(len(self.slices) - 1):
            sl_j = self.slices[idx]
            sl_next = self.slices[idx + 1]
            w_j = self.w[sl_j.T]
            w_next = self.w[sl_next.T]

            z_cal = np.linspace(z_0, z_n, r)
            k_cal = z_cal * sl_j.sigma_star * np.sqrt(sl_j.T)
            log_F_ratio = np.log(sl_j.F / sl_next.F)
            k_adj = k_cal + log_F_ratio
            z_adj = k_adj / (sl_next.sigma_star * np.sqrt(sl_next.T))
            z_adj_clipped = np.clip(z_adj, z_0, z_n)

            B_j = self.basis.design_matrix(z_cal, deriv=0)
            B_next = self.basis.design_matrix(z_adj_clipped, deriv=0)

            constraints.append(sl_j.T * (B_j @ w_j) <= sl_next.T * (B_next @ w_next))

        return constraints

    def _build_tail_calendar_constraints(self) -> list[cp.Constraint]:
        """C5: No calendar spread in the linear tails."""
        constraints: list[cp.Constraint] = []
        z_0 = self.basis.knots[0]
        z_n = self.basis.knots[-1]
        B1_left = self.basis.design_matrix(np.array([z_0]), deriv=1)
        B1_right = self.basis.design_matrix(np.array([z_n]), deriv=1)

        for idx in range(len(self.slices) - 1):
            sl_j = self.slices[idx]
            sl_next = self.slices[idx + 1]
            w_j = self.w[sl_j.T]
            w_next = self.w[sl_next.T]

            alpha_j = np.sqrt(sl_j.T / sl_j.sigma_star**2)
            alpha_next = np.sqrt(sl_next.T / sl_next.sigma_star**2)

            constraints.append(alpha_j * (B1_left @ w_j) >= alpha_next * (B1_left @ w_next))
            constraints.append(alpha_j * (B1_right @ w_j) <= alpha_next * (B1_right @ w_next))

        return constraints

    # ──────────────────────────────────────────────────────────────
    # C7-C8: Butterfly constraints (DPP Parameters)
    # ──────────────────────────────────────────────────────────────

    def _build_butterfly_constraints(self) -> list[cp.Constraint]:
        """C7/C8 with DPP Parameters, initialized to trivially satisfied."""
        constraints: list[cp.Constraint] = []

        for sl in self.slices:
            T = sl.T
            w_T = self.w[T]
            params = self._bf_params[T]

            # C7: A_bf @ w >= b_bf  (interior butterfly, n_butterfly_points constraints)
            constraints.append(params["A_bf"] @ w_T >= params["b_bf"])

            # C8 left: a_edge_left @ w >= b_edge_left  (s(z_0) >= bound)
            constraints.append(params["a_edge_left"] @ w_T >= params["b_edge_left"])

            # C8 right: a_edge_right @ w <= b_edge_right  (s(z_{n-1}) <= bound)
            constraints.append(params["a_edge_right"] @ w_T <= params["b_edge_right"])

        return constraints

    def update_butterfly_params(self, prev_weights: dict[float, np.ndarray]) -> None:
        """Update C7/C8 Parameters from the reference solution.

        Called at iterations k >= 1 (after iteration 0 provides the reference).
        """
        z_0 = self.basis.knots[0]
        z_n = self.basis.knots[-1]
        n_bf = self.config.n_butterfly_points

        # Interior butterfly grid (strictly between boundaries)
        z_bf = np.linspace(z_0, z_n, n_bf + 2)[1:-1]  # exclude endpoints

        # Precompute design matrices at butterfly grid
        B0_bf = self.basis.design_matrix(z_bf, deriv=0)   # (n_bf, n_basis)
        B1_bf = self.basis.design_matrix(z_bf, deriv=1)   # (n_bf, n_basis)
        B2_bf = self.basis.design_matrix(z_bf, deriv=2)   # (n_bf, n_basis)

        # Edge design matrices
        B0_left = self.basis.design_matrix(np.array([z_0]), deriv=0)[0]   # (n_basis,)
        B1_left = self.basis.design_matrix(np.array([z_0]), deriv=1)[0]
        B0_right = self.basis.design_matrix(np.array([z_n]), deriv=0)[0]
        B1_right = self.basis.design_matrix(np.array([z_n]), deriv=1)[0]

        for sl in self.slices:
            T = sl.T
            v_star = sl.sigma_star**2
            w_prev = prev_weights[T]

            # ── C7: Interior butterfly linearization ──────────────
            # Reference values at butterfly grid
            v_ref = B0_bf @ w_prev                      # variance
            s_ref = (1 / v_star) * (B1_bf @ w_prev)     # normalized skew
            k_bf = z_bf * sl.sigma_star * np.sqrt(T)     # log-moneyness

            # Ensure v_ref is positive for numerical stability
            v_ref = np.maximum(v_ref, 1e-10)

            # Compute linearization coefficients
            beta_0 = butterfly_g(v_ref, s_ref, k_bf, v_star, T)
            beta_1 = butterfly_dg_ds(v_ref, s_ref, k_bf, v_star, T)
            beta_2 = butterfly_dg_dv(v_ref, s_ref, k_bf, v_star, T)

            # Constraint: c >= beta_0 + beta_1*(s - s_ref) + beta_2*(v - v_ref)
            # In matrix form: A_bf @ w >= b_bf
            # A_bf[p,:] = (1/v_star)*B2[p,:] - beta_1[p]*(1/v_star)*B1[p,:] - beta_2[p]*B0[p,:]
            # b_bf[p] = beta_0[p] - beta_1[p]*s_ref[p] - beta_2[p]*v_ref[p]
            A_bf = (
                (1.0 / v_star) * B2_bf
                - (beta_1[:, None] / v_star) * B1_bf
                - beta_2[:, None] * B0_bf
            )
            b_bf = beta_0 - beta_1 * s_ref - beta_2 * v_ref

            self._bf_params[T]["A_bf"].value = A_bf
            self._bf_params[T]["b_bf"].value = b_bf

            # ── C8: Edge butterfly linearization ──────────────────
            # Right edge (z_{n-1}): s <= s_lower(v)
            k_right = z_n * sl.sigma_star * np.sqrt(T)
            v_ref_right = float(B0_right @ w_prev)
            v_ref_right = max(v_ref_right, 1e-10)

            if check_d1d2_condition(v_ref_right, k_right, T):
                s_bound_right, ds_dv_right = edge_bound_linearized(
                    v_ref_right, k_right, v_star, T, which="lower"
                )
                # Constraint: (1/v_star)*B1_right @ w - ds_dv*B0_right @ w <= rhs
                a_right = (1.0 / v_star) * B1_right - ds_dv_right * B0_right
                b_right = s_bound_right - ds_dv_right * v_ref_right
                self._bf_params[T]["a_edge_right"].value = a_right
                self._bf_params[T]["b_edge_right"].value = b_right

            # Left edge (z_0): s >= s_upper(v)
            k_left = z_0 * sl.sigma_star * np.sqrt(T)
            v_ref_left = float(B0_left @ w_prev)
            v_ref_left = max(v_ref_left, 1e-10)

            if check_d1d2_condition(v_ref_left, k_left, T):
                s_bound_left, ds_dv_left = edge_bound_linearized(
                    v_ref_left, k_left, v_star, T, which="upper"
                )
                # Constraint: (1/v_star)*B1_left @ w - ds_dv*B0_left @ w >= rhs
                a_left = (1.0 / v_star) * B1_left - ds_dv_left * B0_left
                b_left = s_bound_left - ds_dv_left * v_ref_left
                self._bf_params[T]["a_edge_left"].value = a_left
                self._bf_params[T]["b_edge_left"].value = b_left

    def extract_weights(self) -> dict[float, np.ndarray]:
        """Extract solved B-spline weights per expiry."""
        return {T: np.array(self.w[T].value, dtype=np.float64) for T in self.expiries}
