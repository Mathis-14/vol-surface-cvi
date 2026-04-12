"""Module 1: B-spline basis engine for CVI parameterization.

The CVI parameterization defines a cubic spline for variance v(z) via:
  - v(0):        ATM variance
  - dv/dz(0):    ATM skew
  - d²v/dz²(zᵢ): anchored convexities at each knot

This module handles the bijection between CVI parameters and B-spline weights,
and provides collocation (design) matrices for evaluation, derivatives, etc.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline


def _derivative_design_matrix(
    z_eval: np.ndarray, t: np.ndarray, k: int, nu: int
) -> np.ndarray:
    """Compute the design matrix for the nu-th derivative of a B-spline basis.

    Since scipy's BSpline.design_matrix doesn't support a `nu` parameter,
    we build each basis function as a BSpline with a unit coefficient vector,
    differentiate it, and evaluate.

    Parameters
    ----------
    z_eval : evaluation points (1-D)
    t : clamped knot vector
    k : spline degree
    nu : derivative order (0, 1, or 2)

    Returns
    -------
    Dense matrix of shape (len(z_eval), n_basis) where n_basis = len(t) - k - 1.
    """
    n_basis = len(t) - k - 1
    n_pts = len(z_eval)
    result = np.zeros((n_pts, n_basis))

    for i in range(n_basis):
        c = np.zeros(n_basis)
        c[i] = 1.0
        spl = BSpline(t, c, k, extrapolate=True)
        dspl = spl.derivative(nu)
        result[:, i] = dspl(z_eval)

    return result


class CVIBasis:
    """Cubic B-spline basis for one expiry's variance curve.

    Parameters
    ----------
    knots : array of n points z_0, ..., z_{n-1} (must include 0 or very close).
        These are the *interior* knots of the CVI parameterization.

    Attributes
    ----------
    n : int
        Number of knots.
    n_basis : int
        Number of B-spline basis functions (n + 2).
    t : ndarray
        Clamped knot vector of length n + 6.
    """

    def __init__(self, knots: np.ndarray) -> None:
        knots = np.asarray(knots, dtype=np.float64)
        if knots.ndim != 1 or len(knots) < 4:
            raise ValueError("knots must be a 1-D array with at least 4 elements")
        if not np.all(np.diff(knots) > 0):
            raise ValueError("knots must be strictly increasing")

        self.knots = knots
        self.n = len(knots)
        # Clamped cubic knot vector: repeat first/last knot 4 times
        self.t = np.concatenate([[knots[0]] * 4, knots[1:-1], [knots[-1]] * 4])
        self.k = 3  # cubic
        self.n_basis = self.n + 2  # number of B-spline basis functions

        # Precompute the CVI <-> B-spline transformation matrices
        self._M: np.ndarray | None = None  # B-spline weights -> CVI params
        self._L: np.ndarray | None = None  # CVI params -> B-spline weights
        self._build_transforms()

    def design_matrix(self, z_eval: np.ndarray, deriv: int = 0) -> np.ndarray:
        """Collocation matrix B[j, i] = B_i^{(deriv)}(z_j).

        Parameters
        ----------
        z_eval : 1-D array of evaluation points.
        deriv : derivative order (0, 1, or 2).

        Returns
        -------
        Dense matrix of shape (len(z_eval), n_basis).
        """
        z_eval = np.asarray(z_eval, dtype=np.float64).ravel()
        # Clamp to knot domain for evaluation
        z_clamped = np.clip(z_eval, self.knots[0], self.knots[-1])

        if deriv == 0:
            return BSpline.design_matrix(z_clamped, self.t, self.k).toarray()
        else:
            return _derivative_design_matrix(z_clamped, self.t, self.k, deriv)

    def eval(self, z_eval: np.ndarray, weights: np.ndarray, deriv: int = 0) -> np.ndarray:
        """Evaluate the spline (or its derivative) at given points.

        Parameters
        ----------
        z_eval : evaluation points
        weights : B-spline coefficient vector of length n_basis
        deriv : derivative order

        Returns
        -------
        Array of values v^{(deriv)}(z_eval).
        """
        B = self.design_matrix(z_eval, deriv=deriv)
        return np.asarray(B @ weights)

    def cvi_to_bspline(self, cvi_params: np.ndarray) -> np.ndarray:
        """Convert CVI parameters to B-spline weights.

        Parameters
        ----------
        cvi_params : [v_atm, skew_atm, c_0, c_1, ..., c_{n-1}]
            Length n + 2.

        Returns
        -------
        B-spline weights of length n + 2.
        """
        assert self._L is not None
        return np.asarray(self._L @ cvi_params)

    def bspline_to_cvi(self, weights: np.ndarray) -> np.ndarray:
        """Convert B-spline weights to CVI parameters.

        Returns
        -------
        [v_atm, skew_atm, c_0, ..., c_{n-1}] of length n + 2.
        """
        assert self._M is not None
        return np.asarray(self._M @ weights)

    @property
    def M(self) -> np.ndarray:
        """B-spline weights -> CVI params matrix."""
        assert self._M is not None
        return self._M

    @property
    def L(self) -> np.ndarray:
        """CVI params -> B-spline weights matrix."""
        assert self._L is not None
        return self._L

    def _build_transforms(self) -> None:
        """Build the invertible linear maps between CVI params and B-spline weights.

        CVI params = M @ weights, where:
          Row 0:  v(0)         = B(0) @ w
          Row 1:  dv/dz(0)     = B'(0) @ w
          Rows 2..n+1: d²v/dz²(zᵢ) = B''(zᵢ) @ w  for i = 0..n-1
        """
        n_b = self.n_basis
        M = np.zeros((n_b, n_b))

        z0 = np.array([0.0])

        # Row 0: v(0) = B(0) @ w
        M[0, :] = BSpline.design_matrix(z0, self.t, self.k).toarray()[0]

        # Row 1: dv/dz(0) = B'(0) @ w
        M[1, :] = _derivative_design_matrix(z0, self.t, self.k, nu=1)[0]

        # Rows 2..n+1: d²v/dz²(zᵢ) = B''(zᵢ) @ w
        M[2:, :] = _derivative_design_matrix(self.knots, self.t, self.k, nu=2)

        cond = np.linalg.cond(M)
        if cond > 1e8:
            raise ValueError(
                f"Transformation matrix M is ill-conditioned (cond={cond:.2e}). "
                "Check knot spacing."
            )

        self._M = M
        self._L = np.linalg.inv(M)
