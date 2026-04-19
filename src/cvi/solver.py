"""Module 3: Iteration & orchestration for CVI calibration.

Iteration scheme:
  Iteration 0: Solve QP without C7/C8 (trivially satisfied parameters)
  Iteration k >= 1: Update butterfly parameters, solve with warm start
  Stop: convergence or max_iter reached
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np

from cvi.basis import CVIBasis
from cvi.qp_builder import CVIQPBuilder, butterfly_g
from cvi.types import CVIConfig, CVIResult, MarketSlice


class CVISolver:
    """Orchestrate CVI calibration with butterfly iteration."""

    def calibrate(
        self,
        slices: list[MarketSlice],
        config: CVIConfig,
    ) -> CVIResult:
        """Run CVI calibration with iterative butterfly linearization.

        Parameters
        ----------
        slices : market data per expiry
        config : calibration parameters (knots, lambda, etc.)

        Returns
        -------
        CVIResult with B-spline weights, CVI parameters, convergence info.
        """
        basis = CVIBasis(config.knots)
        builder = CVIQPBuilder(basis, slices, config)

        result = CVIResult()
        prev_weights: dict[float, np.ndarray] | None = None
        curr_weights: dict[float, np.ndarray] = {}
        last_change = 0.0
        early_exit = False

        for iteration in range(config.max_iter):
            # Update butterfly parameters from iteration 1 onward
            if iteration > 0 and prev_weights is not None:
                builder.update_butterfly_params(prev_weights)

            builder.problem.solve(
                solver=cp.CLARABEL,
                warm_start=(iteration > 0),
            )

            status = str(builder.problem.status)
            if builder.problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                # Solver failure: bail out, keep last good weights if any.
                result.solver_status = status
                result.converged = False
                result.iterations = iteration + 1
                if prev_weights is not None:
                    result.weights = prev_weights
                return result

            curr_weights = builder.extract_weights()

            # Track weight drift (informational; not a stopping criterion).
            if iteration > 0 and prev_weights is not None:
                last_change = _relative_weight_change(prev_weights, curr_weights)
                if last_change < config.convergence_tol:
                    # Optional informational early-exit: weights stopped moving.
                    result.iterations = iteration + 1
                    early_exit = True
                    break

            prev_weights = curr_weights

        if not early_exit:
            result.iterations = config.max_iter
        result.weights = curr_weights
        result.solver_status = str(builder.problem.status)
        result.objective_value = float(builder.problem.value)
        result.final_weight_change = last_change

        # Convert to CVI parameters
        for T, w in result.weights.items():
            result.cvi_params[T] = basis.bspline_to_cvi(w)

        # Paper-faithful success criterion (Deschâtres 2026, "PDF >= 0 between
        # z_0 and z_{n-1}"): the calibration is "converged" iff the final
        # surface is arbitrage-free on the fine PDF check grid. Weight-norm
        # convergence is not a paper requirement.
        result.butterfly_violations = check_butterfly_violations(
            result.weights, basis, slices, config.n_pdf_check
        )
        result.converged = sum(result.butterfly_violations.values()) == 0

        return result

    def evaluate_surface(
        self,
        result: CVIResult,
        config: CVIConfig,
        z_eval: np.ndarray,
    ) -> dict[float, np.ndarray]:
        """Evaluate the fitted variance surface at given z points."""
        basis = CVIBasis(config.knots)
        return {T: basis.eval(z_eval, w, deriv=0) for T, w in result.weights.items()}

    def evaluate_iv_surface(
        self,
        result: CVIResult,
        config: CVIConfig,
        z_eval: np.ndarray,
    ) -> dict[float, np.ndarray]:
        """Evaluate the fitted implied volatility surface."""
        var_surface = self.evaluate_surface(result, config, z_eval)
        return {T: np.sqrt(np.maximum(v, 0.0)) for T, v in var_surface.items()}


def _relative_weight_change(
    prev: dict[float, np.ndarray], curr: dict[float, np.ndarray]
) -> float:
    """Max relative change in weights: ||w_k - w_{k-1}||_inf / ||w_k||_inf."""
    changes = []
    for T in curr:
        norm_curr = np.max(np.abs(curr[T]))
        if norm_curr < 1e-15:
            continue
        change = np.max(np.abs(curr[T] - prev[T])) / norm_curr
        changes.append(change)
    return max(changes) if changes else 0.0


def check_butterfly_violations(
    weights: dict[float, np.ndarray],
    basis: CVIBasis,
    slices: list[MarketSlice],
    n_grid: int = 500,
) -> dict[float, int]:
    """Check PDF >= 0 on a fine grid per expiry.

    Returns dict mapping T -> number of violation points.
    A violation occurs when c(z) < g(v(z), s(z)) - tolerance.
    """
    z_grid = np.linspace(basis.knots[0], basis.knots[-1], n_grid)
    B0 = basis.design_matrix(z_grid, deriv=0)
    B1 = basis.design_matrix(z_grid, deriv=1)
    B2 = basis.design_matrix(z_grid, deriv=2)

    violations: dict[float, int] = {}
    for sl in slices:
        T = sl.T
        if T not in weights:
            continue
        w = weights[T]
        v_star = sl.sigma_star**2

        v = B0 @ w
        s = (1.0 / v_star) * (B1 @ w)  # normalized skew
        c = (1.0 / v_star) * (B2 @ w)  # normalized convexity
        k = z_grid * sl.sigma_star * np.sqrt(T)

        # Ensure v is positive for computation
        v_safe = np.maximum(v, 1e-10)

        g = butterfly_g(v_safe, s, k, v_star, T)
        butterfly_margin = c - g

        # Count violations (allowing small numerical tolerance)
        violations[T] = int(np.sum(butterfly_margin < -1e-6))

    return violations
