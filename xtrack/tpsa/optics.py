"""Xtrack Twiss observables extracted from a TPSA-normalising map.

The map has canonical (zeta, pzeta) coordinates. Xtrack's public dispersion
is expressed with respect to delta, and is extracted from the W-matrix using
its usual longitudinal-coordinate elimination. Parameter derivatives include
both the W-matrix derivative and the off-momentum pzeta/delta conversion.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from madng_tpsa import TpsaMap

import numpy as np

if TYPE_CHECKING:
    from .particles import ParticlesTpsa

# (name -> the plane's 2x2 block origin (i0, j0) in A: x at (0,0), y at (2,2)).
_PLANE = {"x": (0, 0), "y": (2, 2)}


class TpsaOptics:
    """Uncoupled optics of a map, with per-parameter first-order derivatives.

    Values (``.betx``, ``.alfx``, ``.mux``, ``.dx``, ... floats) come from the map's Jacobian.
    ``.gradient(name)`` returns ``d name / d parameter`` (length ``num_params``); needs a parametric
    map of order >= 2 (the mixed derivative is an order-2 term).
    """

    _NAMES = ("betx", "bety", "alfx", "alfy", "mux", "muy", "dx", "dpx", "dy", "dpy")

    def __init__(self, map: TpsaMap, beta0: float | None = None) -> None:
        self._num_params = map.num_params
        self.param_names = map.descriptor.param_names
        self._jacobian = np.asarray(map.evaluate_jacobian(), dtype=float)
        self._map = map
        self._num_vars = map.num_vars
        self._dJ: dict[tuple[int, int], np.ndarray] = {}
        if beta0 is None:
            if not hasattr(map, 'beta0'):
                raise ValueError("beta0 is required when extracting optics from a bare map")
            beta0 = float(map.beta0)
        self._beta0 = beta0
        pzeta = float(map.components[5].const_part)
        one_plus_delta = np.sqrt(1 + 2 * pzeta + beta0**2 * pzeta**2)
        denominator = 1 + beta0**2 * pzeta
        self._rvv = one_plus_delta / denominator
        # d(rvv)/d(pzeta) at the output expansion point.
        derivative = 1 / one_plus_delta - beta0**2 * one_plus_delta / denominator**2
        self._rvv_param_grad = derivative * np.asarray(map.components[5].param_grad())

    def _dJij(self, i: int, j: int) -> np.ndarray:
        """``d A(i,j) / d parameter`` (length-np), read from the map's mixed coefficients once."""
        v = self._dJ.get((i, j))
        if v is None:
            monos = np.zeros(
                (self._num_params, self._num_vars + self._num_params),
                dtype=int,
            )
            monos[:, j] = 1
            for k in range(self._num_params):
                monos[k, self._num_vars + k] += 1
            v = np.atleast_1d([self._map[i].get(mono) for mono in monos])
            self._dJ[(i, j)] = v
        return v

    # --- values -------------------------------------------------------------- #

    def _bet(self, plane: str) -> float:
        i0, j0 = _PLANE[plane]
        return self._jacobian[i0, j0] ** 2 + self._jacobian[i0, j0 + 1] ** 2

    def _alf(self, plane: str) -> float:
        i0, j0 = _PLANE[plane]
        return -(self._jacobian[i0, j0] * self._jacobian[i0 + 1, j0]
                 + self._jacobian[i0, j0 + 1] * self._jacobian[i0 + 1, j0 + 1])

    def _mu(self, plane: str) -> float:
        i0, j0 = _PLANE[plane]
        return (
            np.arctan2(self._jacobian[i0, j0 + 1], self._jacobian[i0, j0])
            / (2.0 * np.pi)
        )

    @property
    def betx(self) -> float:
        return self._bet("x")

    @property
    def beta0(self) -> float:
        """Local reference relativistic beta for delta/pzeta conversion."""
        return self._beta0

    @property
    def bety(self) -> float:
        return self._bet("y")

    @property
    def alfx(self) -> float:
        return self._alf("x")

    @property
    def alfy(self) -> float:
        return self._alf("y")

    @property
    def mux(self) -> float:
        return self._mu("x")

    @property
    def muy(self) -> float:
        return self._mu("y")

    def _dispersion(self, index: int) -> float:
        # The same elimination of the longitudinal normalised coordinate as
        # TwissInit.dx. Convert the resulting pzeta dispersion to delta.
        jj = self._jacobian
        ratio = jj[4, 5] / jj[4, 4]
        numerator = jj[index, 5] - jj[index, 4] * ratio
        denominator = jj[5, 5] - jj[5, 4] * ratio
        return float(self._rvv * numerator / denominator)

    @property
    def dx(self) -> float:
        return self._dispersion(0)

    @property
    def dpx(self) -> float:
        return self._dispersion(1)

    @property
    def dy(self) -> float:
        return self._dispersion(2)

    @property
    def dpy(self) -> float:
        return self._dispersion(3)

    def to_dict(self) -> dict[str, float]:
        """All optical function values as ``{name: value}``."""
        return {n: getattr(self, n) for n in self._NAMES}

    # --- parameter gradients ------------------------------------------------- #

    def _need_parameters(self) -> None:
        if self._num_params == 0:
            raise ValueError("no parameters: use a descriptor with num_params > 0")
        if self._map.truncation_order < 2:
            raise ValueError("parameter gradient needs a map of order >= 2 "
                             "(the mixed d A/d parameter is an order-2 term)")

    def gradient(self, name: str) -> np.ndarray:
        """``d name / d parameter`` as a length-``num_params`` array."""
        self._need_parameters()
        if name not in self._NAMES:
            raise KeyError(f"unknown optical function {name!r}; one of {self._NAMES}")
        return getattr(self, "_grad_" + name)()

    def gradients(self) -> dict[str, np.ndarray]:
        """All parameter gradients as ``{name: array}``."""
        return {n: self.gradient(n) for n in self._NAMES}

    def _grad_bet(self, plane: str) -> np.ndarray:
        i0, j0 = _PLANE[plane]
        return (2 * self._jacobian[i0, j0] * self._dJij(i0, j0)
                + 2 * self._jacobian[i0, j0 + 1] * self._dJij(i0, j0 + 1))

    def _grad_alf(self, plane: str) -> np.ndarray:
        i0, j0 = _PLANE[plane]
        J = self._jacobian
        return -(self._dJij(i0, j0) * J[i0 + 1, j0] + J[i0, j0] * self._dJij(i0 + 1, j0)
                 + self._dJij(i0, j0 + 1) * J[i0 + 1, j0 + 1]
                 + J[i0, j0 + 1] * self._dJij(i0 + 1, j0 + 1))

    def _grad_mu(self, plane: str) -> np.ndarray:
        i0, j0 = _PLANE[plane]
        a11, a12 = self._jacobian[i0, j0], self._jacobian[i0, j0 + 1]
        return ((a11 * self._dJij(i0, j0 + 1) - a12 * self._dJij(i0, j0))
                / (a11 ** 2 + a12 ** 2) / (2.0 * np.pi))

    def _grad_betx(self):
        return self._grad_bet("x")

    def _grad_bety(self):
        return self._grad_bet("y")

    def _grad_alfx(self):
        return self._grad_alf("x")

    def _grad_alfy(self):
        return self._grad_alf("y")

    def _grad_mux(self):
        return self._grad_mu("x")

    def _grad_muy(self):
        return self._grad_mu("y")

    def _grad_dispersion(self, index: int) -> np.ndarray:
        jj = self._jacobian
        ratio = jj[4, 5] / jj[4, 4]
        d_ratio = (self._dJij(4, 5) - ratio * self._dJij(4, 4)) / jj[4, 4]
        numerator = jj[index, 5] - jj[index, 4] * ratio
        denominator = jj[5, 5] - jj[5, 4] * ratio
        d_num = (self._dJij(index, 5) - self._dJij(index, 4) * ratio
                 - jj[index, 4] * d_ratio)
        d_den = (self._dJij(5, 5) - self._dJij(5, 4) * ratio
                 - jj[5, 4] * d_ratio)
        return (self._rvv * (d_num / denominator
                - numerator * d_den / denominator**2)
                + self._rvv_param_grad * numerator / denominator)

    def _grad_dx(self):
        return self._grad_dispersion(0)

    def _grad_dpx(self):
        return self._grad_dispersion(1)

    def _grad_dy(self):
        return self._grad_dispersion(2)

    def _grad_dpy(self):
        return self._grad_dispersion(3)

    def __repr__(self) -> str:
        return (f"TpsaOptics(betx={self.betx:.6g}, bety={self.bety:.6g}, "
                f"params={self.param_names})")
