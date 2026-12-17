"""Xtrack Twiss observables extracted from a TPSA-normalising map.

The map has canonical (zeta, pzeta) coordinates. Xtrack's public dispersion
is expressed with respect to delta, and is extracted from the W-matrix using
its usual longitudinal-coordinate elimination. Parameter derivatives include
both the W-matrix derivative and the off-momentum pzeta/delta conversion.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING
from madng_tpsa import TpsaMap

import numpy as np

if TYPE_CHECKING:
    from .particles import ParticlesTpsa

# (name -> the plane's 2x2 block origin (i0, j0) in A: x at (0,0), y at (2,2)).
_PLANE = {"x": (0, 0), "y": (2, 2)}


def _optics_entries(names):
    """Jacobian entries needed by the selected optical functions."""
    entries = set()
    for name in names:
        if name in ("betx", "bety", "alfx", "alfy", "mux", "muy"):
            i, j = _PLANE[name[-1]]
            entries.update(((i, j), (i, j + 1)))
            if name.startswith("alf"):
                entries.update(((i + 1, j), (i + 1, j + 1)))
        elif name in ("dx", "dpx", "dy", "dpy"):
            i = ("dx", "dpx", "dy", "dpy").index(name)
            entries.update((row, col) for row in (i, 4, 5) for col in (4, 5))
        else:
            raise KeyError(f"unknown optical function {name!r}")
    return sorted(entries)


@lru_cache(maxsize=32)
def _mixed_indices(descriptor, j):
    nv, np_ = descriptor.num_vars, descriptor.num_params
    monomials = np.zeros((np_, nv + np_), dtype=int)
    monomials[:, j] = 1
    monomials[np.arange(np_), nv + np.arange(np_)] = 1
    return descriptor.monomial_index(monomials)


class TpsaOptics:
    """Uncoupled optics of a map, with per-parameter first-order derivatives.

    Values (``.betx``, ``.alfx``, ``.mux``, ``.dx``, ... floats) come from the map's Jacobian.
    ``.gradient(name)`` returns ``d name / d parameter`` (length ``num_params``); needs a parametric
    map of order >= 2 (the mixed derivative is an order-2 term).
    """

    _NAMES = ("betx", "bety", "alfx", "alfy", "mux", "muy", "dx", "dpx", "dy", "dpy")

    def __init__(self, map: TpsaMap, beta0: float | None = None, *, quantities=None) -> None:
        """Snapshot the numerical coefficients, independently of subsequent map edits.

        By default all optical functions are available. With ``quantities``,
        only those functions and their gradients are available.
        """
        names = self._NAMES if quantities is None else tuple(quantities)
        entries = _optics_entries(names)
        if beta0 is None:
            if not hasattr(map, 'beta0'):
                raise ValueError("beta0 is required when extracting optics from a bare map")
            beta0 = float(map.beta0)
        jacobian = np.asarray(map.linear_coefficients, dtype=float)
        mixed = {}
        if map.num_params and map.truncation_order >= 2:
            for i, j in entries:
                mixed[i, j] = map[i].get_coefficients_by_index(
                    _mixed_indices(map.descriptor, j))
        dispersion = any(n in ("dx", "dpx", "dy", "dpy") for n in names)
        pzeta = float(map[5].const_part) if dispersion else 0.
        pzeta_grad = (map[5].linear_param_coefficients if dispersion
                      else np.zeros(map.num_params))
        self._init_coefficients(jacobian, mixed, pzeta, pzeta_grad, beta0,
                                map.descriptor.param_names, map.truncation_order, names)

    @classmethod
    def from_coefficients(cls, jacobian, mixed, pzeta, pzeta_grad, beta0,
                          param_names, order, quantities=None):
        """Construct an optics snapshot from selected numerical coefficients."""
        names = cls._NAMES if quantities is None else tuple(quantities)
        result = cls.__new__(cls)
        result._init_coefficients(jacobian, mixed, pzeta, pzeta_grad, beta0,
                                  param_names, order, names)
        return result

    def _init_coefficients(self, jacobian, mixed, pzeta, pzeta_grad, beta0,
                           param_names, order, names):
        self.param_names = tuple(param_names)
        self._num_params = len(self.param_names)
        self._order = order
        self._jacobian = np.array(jacobian, dtype=float, copy=True)
        self._dJ = {key: np.array(value, dtype=float, copy=True)
                    for key, value in mixed.items()}
        self._quantities = frozenset(names)
        self._beta0 = float(beta0)
        one_plus_delta = np.sqrt(1 + 2 * pzeta + beta0**2 * pzeta**2)
        denominator = 1 + beta0**2 * pzeta
        self._rvv = one_plus_delta / denominator
        derivative = 1 / one_plus_delta - beta0**2 * one_plus_delta / denominator**2
        self._rvv_param_grad = derivative * np.asarray(pzeta_grad)

    def _require_quantity(self, name):
        if name not in self._quantities:
            raise ValueError(f"Optical function {name!r} was not requested")

    def _dJij(self, i: int, j: int) -> np.ndarray:
        return self._dJ[i, j]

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
        self._require_quantity("betx")
        return self._bet("x")

    @property
    def beta0(self) -> float:
        """Local reference relativistic beta for delta/pzeta conversion."""
        return self._beta0

    @property
    def bety(self) -> float:
        self._require_quantity("bety")
        return self._bet("y")

    @property
    def alfx(self) -> float:
        self._require_quantity("alfx")
        return self._alf("x")

    @property
    def alfy(self) -> float:
        self._require_quantity("alfy")
        return self._alf("y")

    @property
    def mux(self) -> float:
        self._require_quantity("mux")
        return self._mu("x")

    @property
    def muy(self) -> float:
        self._require_quantity("muy")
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
        self._require_quantity("dx")
        return self._dispersion(0)

    @property
    def dpx(self) -> float:
        self._require_quantity("dpx")
        return self._dispersion(1)

    @property
    def dy(self) -> float:
        self._require_quantity("dy")
        return self._dispersion(2)

    @property
    def dpy(self) -> float:
        self._require_quantity("dpy")
        return self._dispersion(3)

    def to_dict(self) -> dict[str, float]:
        """All optical function values as ``{name: value}``."""
        return {n: getattr(self, n) for n in self._NAMES if n in self._quantities}

    # --- parameter gradients ------------------------------------------------- #

    def _need_parameters(self) -> None:
        if self._num_params == 0:
            raise ValueError("no parameters: use a descriptor with num_params > 0")
        if self._order < 2:
            raise ValueError("parameter gradient needs a map of order >= 2 "
                             "(the mixed d A/d parameter is an order-2 term)")

    def gradient(self, name: str) -> np.ndarray:
        """``d name / d parameter`` as a length-``num_params`` array."""
        self._need_parameters()
        if name not in self._NAMES:
            raise KeyError(f"unknown optical function {name!r}; one of {self._NAMES}")
        self._require_quantity(name)
        return getattr(self, "_grad_" + name)()

    def gradients(self) -> dict[str, np.ndarray]:
        """All parameter gradients as ``{name: array}``."""
        return {n: self.gradient(n) for n in self._NAMES if n in self._quantities}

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
        return f"TpsaOptics({self.to_dict()}, params={self.param_names})"
