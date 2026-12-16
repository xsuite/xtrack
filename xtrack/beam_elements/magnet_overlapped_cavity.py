# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

from copy import copy

import xobjects as xo
import xtrack as xt

from ..random import RandomExponential, RandomUniformAccurate
from ._common import (SynchrotronRadiationRecord, _HasKnlKsl, _docstring_general_notes,
                      _for_docstring_alignment)
from .cavity import Cavity, _CAVITY_MODELS, _RF_FIELD_MODELS, _thin_slice_class

# The longitudinal kicks with the magnet's own body and faces, and the RF
# models; MagnetOverlappedCavity takes no drift-model names.
_MOC_MODELS = {0: 'adaptive', 1: 'longitudinal-kick',
               **{index: name for index, name in _CAVITY_MODELS.items()
                  if index in _RF_FIELD_MODELS}}
_MOC_MODEL_IDS = {name: index for index, name in _MOC_MODELS.items()}


class MagnetOverlappedCavity(_HasKnlKsl, Cavity):

    _docstring_start = '''RF cavity overlapped with a static solenoid and
    normal and skew multipole fields, uniform along its length.

    Parameters
    ----------
    The RF parameters (`length`, `voltage`, `frequency`, `harmonic`, `phase`,
    `lag`, `absolute_time` and the experimental ones) are those of Cavity.
    ks : float
        Strength of the solenoid (B_s / reference_rigidity) in 1/m. Default
        is 0.
    edge_entry_active, edge_exit_active : bool
        Whether the faces of the static fields are applied, as those of a Magnet
        with "full" edges and of a UniformSolenoid. Default is True.
    model : str
        "adaptive" (default) is "longitudinal-kick": the static fields tracked
        as a straight magnet, an exact drift or the solenoid's map with the
        multipole kicks and its faces, with the RF energy kick added at each of
        the magnet's kicks. The static fields turn the spin and radiate, under
        the line's radiation model, as the magnet's; the RF kick, as Cavity's
        longitudinal maps, does neither. The RF models of Cavity track
        the static fields with the RF field: "_phase-resolved" in its
        potential, the reduced models using the exact solenoid helix or, in
        its absence, the normal quadrupole's exact quadratic flow split with
        the nonquadratic kinematic remainder. Other multipoles use thin kicks. In
        every model the faces of the static fields are the magnet's, and inside
        the solenoid `px` and `py` are canonical with the particle's `ax` and
        `ay`, as in a UniformSolenoid. In the RF models, under the line's
        radiation model, the coherent Lienard power of the total RF and
        static Lorentz force is integrated along the body. Quantum radiation
        uses Cavity's local transverse synchrotron spectrum and deterministic
        longitudinal loss; the static-only path is the magnet convention.
    integrator : str
        As for Cavity's longitudinal or RF models, respectively.
    num_kicks : int
        Number of kicks for the longitudinal models, or integration cells for
        the RF models, as for Cavity. Check convergence with the static fields
        as well as with the RF phase and voltage.'''

    __doc__ = '\n    '.join([_docstring_start, _HasKnlKsl._for_docstring,
                             _for_docstring_alignment, '\n', _docstring_general_notes, '\n\n'])

    _xofields = {
        # A Field stores its struct offset, so Cavity's cannot be shared.
        **{name: copy(field) for name, field in Cavity._xofields.items()},
        'edge_entry_active': xo.Field(xo.Int64, default=1),
        'edge_exit_active': xo.Field(xo.Int64, default=1),
        'ks': xo.Float64,
        'order': xo.Int64,
        'inv_factorial_order': xo.Float64,
        'knl': xo.Float64[:],
        'ksl': xo.Float64[:],
        'radiation_flag': xo.Int64,
        'delta_taper': xo.Float64,
    }

    # _HasKnlKsl, first in the order, would answer from its own rule.
    isthick = True

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/magnet_overlapped_cavity.h"',
    ]

    _rename = {**Cavity._rename, 'order': '_order'}

    # The magnet body's radiation, as a Quadrupole's.
    _depends_on = [RandomUniformAccurate, RandomExponential]

    _internal_record_class = SynchrotronRadiationRecord

    @property
    def _radiation_diffusion_excluded(self):
        return self._model in _RF_FIELD_MODELS and self.voltage != 0.

    def __init__(self, **kwargs):
        if '_xobject' in kwargs and kwargs['_xobject'] is not None:
            self.xoinitialize(**kwargs)
            return
        order = kwargs.pop('order', 5)
        kwargs.update(self._prepare_multipolar_params(
            order, knl=kwargs.pop('knl', None), ksl=kwargs.pop('ksl', None)))
        # _HasKnlKsl comes first in the order and has its own __init__.
        Cavity.__init__(self, **kwargs)

    @property
    def model(self):
        return _MOC_MODELS[self._model]

    @model.setter
    def model(self, value):
        if value not in _MOC_MODEL_IDS:
            raise ValueError(f'Invalid MagnetOverlappedCavity model: {value}')
        # The RF models are Cavity's, with its checks.
        if _MOC_MODEL_IDS[value] in _RF_FIELD_MODELS:
            Cavity.model.fset(self, value)
        else:
            Cavity.model.fset(self, 'adaptive')
            self._model = _MOC_MODEL_IDS[value]

    @staticmethod
    def get_available_models():
        return list(_MOC_MODEL_IDS)

    @property
    def _thin_slice_class(self):
        return _thin_slice_class(self, xt.ThinSliceMagnetOverlappedCavity)

    @property
    def _thick_slice_class(self):
        return xt.ThickSliceMagnetOverlappedCavity

    @property
    def _drift_slice_class(self):
        return _thin_slice_class(self, xt.DriftSliceMagnetOverlappedCavity)

    @property
    def _entry_slice_class(self):
        return xt.ThinSliceMagnetOverlappedCavityEntry

    @property
    def _exit_slice_class(self):
        return xt.ThinSliceMagnetOverlappedCavityExit
