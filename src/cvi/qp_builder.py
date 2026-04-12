"""Module 2: QP construction (objective + constraints) for CVI calibration.

Builds a CVXPY quadratic program with:
  Objective:  Term 1 (LS mid) + Term 2 (above ask) + Term 3 (below bid) + Term 4 (TV reg)
  Constraints: C1-C6 (Phase 2), C7-C8 added in Phase 3

All formulated as pure QP: quadratic objective + linear constraints.
No cp.pos(), cp.tv(), cp.norm() or any SOCP/SDP atom.
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np

from cvi.basis import CVIBasis
from cvi.types import CVIConfig, MarketSlice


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
        # B-spline weights per expiry
        self.w: dict[float, cp.Variable] = {
            s.T: cp.Variable(basis.n_basis, name=f"w_{i}") for i, s in enumerate(self.slices)
        }

        # Slack variables for above-ask / below-bid (populated per expiry)
        self.s_above: dict[float, cp.Variable] = {}
        self.s_below: dict[float, cp.Variable] = {}

        # TV regularization auxiliaries (n-1 per expiry)
        self.u_tv: dict[float, cp.Variable] = {}

        # ── Build problem ─────────────────────────────────────────
        obj_expr, obj_constraints = self._build_objective()
        struct_constraints = self._build_constraints()

        self.problem = cp.Problem(
            cp.Minimize(obj_expr),
            obj_constraints + struct_constraints,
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
                spread = np.maximum(spread, 1e-10)  # guard against zero spread
                pen_weights = 1.0 / spread**2
                N_mid = float(has_both.sum())

                B_mid = self.basis.design_matrix(z_mid, deriv=0)
                residual = B_mid @ w_T - v_mid
                term1 = (1.0 / N_mid) * cp.sum(cp.multiply(pen_weights, cp.square(residual)))
                terms.append(term1)

                # q_T for normalizing ask/bid-only weights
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
            # Normalized convexities: c_i = (1/v_star) * B''(z_i) @ w
            # TV on consecutive differences: u_i >= |c[i+1] - c[i]|
            n_tv = n_knots - 1
            u = cp.Variable(n_tv, nonneg=True, name=f"u_tv_{T:.4f}")
            self.u_tv[T] = u

            # Difference of consecutive normalized convexities
            diff_B2 = (B2_knots[1:] - B2_knots[:-1]) / v_star  # (n-1, n_basis)
            diff_c = diff_B2 @ w_T  # (n-1,) CVXPY expression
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

            # ── C1: Linear extrapolation (d²v/dz²=0 at boundaries) ──
            B2_left = self.basis.design_matrix(np.array([z_0]), deriv=2)   # (1, n_basis)
            B2_right = self.basis.design_matrix(np.array([z_n]), deriv=2)  # (1, n_basis)
            constraints.append(B2_left @ w_T == 0)
            constraints.append(B2_right @ w_T == 0)

            # ── C2: Positivity of variance (first expiry only) ───────
            if i == 0:
                z_grid = np.linspace(z_0, z_n, 100)
                B_grid = self.basis.design_matrix(z_grid, deriv=0)
                constraints.append(B_grid @ w_T >= 0)

            # ── C3: Positivity in the tails ──────────────────────────
            # dv/dz(z_0) <= 0 (left tail slopes down)
            # dv/dz(z_{n-1}) >= 0 (right tail slopes up)
            B1_left = self.basis.design_matrix(np.array([z_0]), deriv=1)
            B1_right = self.basis.design_matrix(np.array([z_n]), deriv=1)
            constraints.append(B1_left @ w_T <= 0)
            constraints.append(B1_right @ w_T >= 0)

            # ── C6: Lee's tail slope bounds ──────────────────────────
            # s(z_{n-1}) < 0.999 * 2/sqrt(v_star*T)
            #   => B'(z_{n-1}) @ w < 0.999 * 2 * sqrt(v_star / T)
            # s(z_0) > -0.999 * 2/sqrt(v_star*T)
            #   => B'(z_0) @ w > -0.999 * 2 * sqrt(v_star / T)
            lee_bound = 0.999 * 2.0 * np.sqrt(v_star / T)
            constraints.append(B1_right @ w_T <= lee_bound)
            constraints.append(B1_left @ w_T >= -lee_bound)

        # ── C4: No calendar spread (consecutive expiries) ────────
        constraints.extend(self._build_calendar_constraints())

        # ── C5: No calendar spread in tails ──────────────────────
        constraints.extend(self._build_tail_calendar_constraints())

        return constraints

    def _build_calendar_constraints(self) -> list[cp.Constraint]:
        """C4: Total variance non-decreasing for same strikes across expiries."""
        constraints: list[cp.Constraint] = []
        r = self.config.n_calendar_strikes
        z_0 = self.basis.knots[0]
        z_n = self.basis.knots[-1]

        for idx in range(len(self.slices) - 1):
            sl_j = self.slices[idx]
            sl_next = self.slices[idx + 1]
            T_j = sl_j.T
            T_next = sl_next.T
            w_j = self.w[T_j]
            w_next = self.w[T_next]

            # Choose r z-values for expiry T_j
            z_cal = np.linspace(z_0, z_n, r)

            # Corresponding log-forward moneyness
            k_cal = z_cal * sl_j.sigma_star * np.sqrt(T_j)

            # Adjusted z for the next expiry (same absolute strike)
            # z_adj = log(K/F_next) / (sigma_star_next * sqrt(T_next))
            # log(K/F_next) = log(K/F_j) + log(F_j/F_next) = k + log(F_j/F_next)
            log_F_ratio = np.log(sl_j.F / sl_next.F)
            k_adj = k_cal + log_F_ratio
            z_adj = k_adj / (sl_next.sigma_star * np.sqrt(T_next))

            # Clip z_adj to knot domain (design_matrix clips internally, but be explicit)
            z_adj_clipped = np.clip(z_adj, z_0, z_n)

            B_j = self.basis.design_matrix(z_cal, deriv=0)
            B_next = self.basis.design_matrix(z_adj_clipped, deriv=0)

            # T_j * v(z, T_j) <= T_next * v(z_adj, T_next)
            constraints.append(T_j * (B_j @ w_j) <= T_next * (B_next @ w_next))

        return constraints

    def _build_tail_calendar_constraints(self) -> list[cp.Constraint]:
        """C5: No calendar spread in the linear tails."""
        constraints: list[cp.Constraint] = []
        z_0 = self.basis.knots[0]
        z_n = self.basis.knots[-1]
        B1_left = self.basis.design_matrix(np.array([z_0]), deriv=1)   # (1, n_basis)
        B1_right = self.basis.design_matrix(np.array([z_n]), deriv=1)  # (1, n_basis)

        for idx in range(len(self.slices) - 1):
            sl_j = self.slices[idx]
            sl_next = self.slices[idx + 1]
            w_j = self.w[sl_j.T]
            w_next = self.w[sl_next.T]

            # alpha_j = sqrt(T_j / v_star_j)
            alpha_j = np.sqrt(sl_j.T / sl_j.sigma_star**2)
            alpha_next = np.sqrt(sl_next.T / sl_next.sigma_star**2)

            # Left tail: s decreasing => alpha_j * dv/dz(z_0) >= alpha_next * dv/dz(z_0)
            # (s is negative at left tail, and s*sqrt(v*T) must decrease)
            constraints.append(
                alpha_j * (B1_left @ w_j) >= alpha_next * (B1_left @ w_next)
            )

            # Right tail: s increasing => alpha_j * dv/dz(z_n) <= alpha_next * dv/dz(z_n)
            constraints.append(
                alpha_j * (B1_right @ w_j) <= alpha_next * (B1_right @ w_next)
            )

        return constraints

    def extract_weights(self) -> dict[float, np.ndarray]:
        """Extract solved B-spline weights per expiry."""
        return {
            T: np.array(self.w[T].value, dtype=np.float64) for T in self.expiries
        }
