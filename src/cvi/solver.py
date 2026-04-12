"""Module 3: Iteration & orchestration for CVI calibration.

Phase 2: single-iteration solve (iteration 0, no C7-C8 butterfly constraints).
Phase 3 will add butterfly linearization and multi-pass iteration.
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np

from cvi.basis import CVIBasis
from cvi.qp_builder import CVIQPBuilder
from cvi.types import CVIConfig, CVIResult, MarketSlice


class CVISolver:
    """Orchestrate CVI calibration."""

    def calibrate(
        self,
        slices: list[MarketSlice],
        config: CVIConfig,
    ) -> CVIResult:
        """Run CVI calibration.

        Parameters
        ----------
        slices : market data per expiry
        config : calibration parameters (knots, lambda, etc.)

        Returns
        -------
        CVIResult with B-spline weights and CVI parameters per expiry.
        """
        basis = CVIBasis(config.knots)
        builder = CVIQPBuilder(basis, slices, config)

        # Phase 2: single iteration (no butterfly constraints)
        problem = builder.problem

        problem.solve(solver=cp.CLARABEL, warm_start=False)

        result = CVIResult()
        result.solver_status = str(problem.status)
        result.iterations = 1

        if problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            result.converged = True
            result.objective_value = float(problem.value)
            result.weights = builder.extract_weights()

            # Convert to CVI parameters
            for T, w in result.weights.items():
                result.cvi_params[T] = basis.bspline_to_cvi(w)
        else:
            result.converged = False

        return result

    def evaluate_surface(
        self,
        result: CVIResult,
        config: CVIConfig,
        z_eval: np.ndarray,
    ) -> dict[float, np.ndarray]:
        """Evaluate the fitted variance surface at given z points.

        Returns
        -------
        Dict mapping expiry T -> variance values at z_eval.
        """
        basis = CVIBasis(config.knots)
        return {
            T: basis.eval(z_eval, w, deriv=0)
            for T, w in result.weights.items()
        }

    def evaluate_iv_surface(
        self,
        result: CVIResult,
        config: CVIConfig,
        z_eval: np.ndarray,
    ) -> dict[float, np.ndarray]:
        """Evaluate the fitted implied volatility surface.

        Returns
        -------
        Dict mapping expiry T -> IV values at z_eval.
        """
        var_surface = self.evaluate_surface(result, config, z_eval)
        return {T: np.sqrt(np.maximum(v, 0.0)) for T, v in var_surface.items()}
