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

    _docstring_start = '''RF cavity with optional static solenoid and multipole fields.

    The static fields are uniform along the cavity and default to zero.

    Parameters
    ----------
    length : float
        Length of the RF cavity in meters. Default is ``0``. Field models
        require a positive length.
    voltage : float
        Crest voltage in volts, as for Cavity. Default is ``0``.
    frequency : float
        RF frequency in Hertz. It can be set only if harmonic is zero.
        Default is ``0``.
    harmonic : float
        RF harmonic number. It can be set only if frequency is zero.
        A nonzero harmonic sets the frequency from the reference revolution
        time and requires tracking within a Line. Default is ``0``.
    phase : float
        RF phase in radians, as for Cavity. Default is ``0``.
    lag : float
        Deprecated phase shift in degrees, added to `phase`. Default is ``0``.
    absolute_time : bool
        If True, the cavity phase is computed from the absolute time of the
        simulation, otherwise the cavity is synchronized with the arrival time of
        the reference particle (zeta=0). Default is False.
    ks : float
        Strength of the solenoid component (defined as B_s / reference_rigidity).
        Default is ``0``.
    edge_entry_active : bool
        Fringe field at the entrance edge is active if True. Default is True.
    edge_exit_active : bool
        Fringe field at the exit edge is active if True. Default is True.
    model : str
        Model used for the element. Default is "adaptive", equivalent to
        "longitudinal-kick". This model applies longitudinal RF kicks within
        the static map. Spin and radiation come from the static fields.

        The experimental field models "_phase-resolved", "_phase-averaged",
        "_phase-resolved-paraxial" and "_phase-resolved-frozen" are as for
        Cavity, with the static fields included in the map.
    integrator : str
        Integrator used for the element. Default is "adaptive", which uses
        uniform steps for "longitudinal-kick". For the field models the
        available integrators and defaults are as for Cavity.
    num_kicks : int
        Number of kicks for the longitudinal model, or of cells for field
        models. The default ``0`` requests one longitudinal kick or an automatic
        field-model mesh.
    counter_wave_amplitude : float
        Relative backward-wave amplitude for field models, as for Cavity.
        Default is ``1``.
    counter_wave_phase : float
        Backward-wave phase offset in radians, as for Cavity. Default is ``0``.
    n_cells : int
        Number of pi-mode cells for field models, as for Cavity. Default is ``0``.
    radial_order : int
        Axial field expansion order in transverse offset for "_phase-resolved".
        Available orders are 2, 4, 6 and 8. Default is ``6``.'''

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
