# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2025.                 #
# ######################################### #

from ..base_element import BeamElement
from ..general import DEPRECATION_INFO_PREP_1_0
from ..random import RandomExponential, RandomUniformAccurate
from math import isfinite
from warnings import warn
import numpy as np
from scipy.constants import c as clight
import xobjects as xo
import xtrack as xt
from ._common import (
    SynchrotronRadiationRecord,
    _HasIntegrator,
    _HasModelRF,
    _INDEX_TO_MODEL_RF,
    _NOEXPR_FIELDS,
    _docstring_general_notes,
    _for_docstring_alignment,
)

# The RF models are experimental, hence the underscores.
_PHASE_RESOLVED = 10
_PHASE_AVERAGED = 11
_PARAXIAL = 12
_FROZEN = 13
_RF_FIELD_MODELS = (_PHASE_RESOLVED, _PHASE_AVERAGED, _PARAXIAL, _FROZEN)
_CAVITY_MODELS = {**_INDEX_TO_MODEL_RF, _PHASE_RESOLVED: '_phase-resolved',
                  _PHASE_AVERAGED: '_phase-averaged', _PARAXIAL: '_phase-resolved-paraxial',
                  _FROZEN: '_phase-resolved-frozen'}
_CAVITY_MODEL_IDS = {name: index for index, name in _CAVITY_MODELS.items()}
_RADIAL_ORDER = 6
_RADIAL_ORDERS = (2, 4, 6, 8)
_GAUSS_INTEGRATORS = ('_gauss-4', '_gauss-6', '_gauss-8')
_PHASE_RESOLVED_UNSUPPORTED_INTEGRATORS = ('uniform', 'yoshida-4')


def _thin_slice_class(element, cls):
    if element is not None and (element._model in _RF_FIELD_MODELS
                                or getattr(element, 'ks', 0.) != 0.):
        return None
    return cls

class Cavity(_HasModelRF, _HasIntegrator, BeamElement):

    _available_integrators = _HasIntegrator._available_integrators + _GAUSS_INTEGRATORS

    _docstring_start = \
    '''RF cavity element.

    Parameters
    ----------
    length : float
        Length of the RF cavity in meters. Default is ``0``.
    voltage : float
        Voltage of the RF cavity in Volts. Default is ``0``.
        For the field models, this is the on-axis crest voltage at the
        calibration speed in the constant-speed limit.
    frequency : float
        Frequency of the RF cavity in Hertz. It can be set only if harmonic is zero.
        Default is ``0``.
    harmonic : float
        Harmonic number of the RF cavity. It can be set only if frequency is zero.
        If `harmonic` is non-zero, the frequency is computed from the length of the
        beam_line and the speed of the reference particle (beta0 * clight).
        When `harmonic` is set, the cavity can only be used within a Line and not
        in standalone tracking (i.e. Cavity.track(...) will raise an error).
        Default is ``0``.
    phase : float
        Phase in radians seen at the arrival time of the reference particle (zeta = 0).
        When `absolute_time` is True, `phase` is the phase at time zero. Default is ``0``.
        For the field models, the phase describes the integrated gain and
        the arrival time is measured at the parent entrance.
    lag : float
        Deprecated phase shift in degrees, added to `phase`. Default is ``0``.
    absolute_time : bool
        If True, the cavity phase is computed from the absolute time of the
        simulation, otherwise the cavity is synchronized with the arrival time of
        the reference particle (zeta=0). Default is False.
    model : str
        Model used for the element. Default is "adaptive".
        The longitudinal models "adaptive", "drift-kick-drift-exact",
        "drift-kick-drift-expanded", "rot-kick-rot-low-order" and
        "rot-kick-rot-high-order" apply the RF energy kick between drifts.

        The experimental field models include transverse RF forces.

        - "_phase-resolved" integrates the phase-dependent motion in the
          expanded field.
        - "_phase-averaged" averages the fast counter-wave transverse motion.
        - "_phase-resolved-paraxial" retains the RF Hamiltonian through
          quadratic order in transverse position.
        - "_phase-resolved-frozen" follows a travelling wave synchronous with
          the nominal accelerating trajectory. It requires
          `counter_wave_amplitude=0` and `n_cells=0`.
    integrator : str
        Integrator used for the element. For the longitudinal models the
        available integrators are "adaptive", "teapot", "yoshida-4",
        "yoshida-6", "yoshida-8" and "uniform". Default is "adaptive".
        For "_phase-resolved", "_gauss-4", "_gauss-6" and "_gauss-8" select
        two-, three- and four-stage Gauss--Legendre collocation. "adaptive"
        selects the three-stage rule. "yoshida-6" and "yoshida-8" compose the
        two-stage rule. The reduced field models support "adaptive", "uniform",
        "yoshida-4", "yoshida-6" and "yoshida-8".
    num_kicks : int
        Number of kicks for longitudinal models, or integration cells for
        field models. The default ``0`` requests one longitudinal kick or an
        automatic mesh for the field models.
    counter_wave_amplitude : float
        RF models only. Amplitude of the backward wave relative to the forward one:
        ``0`` for a travelling wave, ``1`` for a standing wave and values between
        for a partly reflected one. Default is ``1``.
    counter_wave_phase : float
        RF models only. Phase of the backward wave in radians. Default is ``0``.
        The backward-wave phasor includes the factor `exp(-i * counter_wave_phase)`.
    n_cells : int
        RF models only. Number of pi-mode cells, each ``length / n_cells`` long.
        They set the wave number to ``pi * n_cells / length`` and the calibration
        speed to their synchronous speed, or to c if that is faster.
        Default is ``0``: waves travelling at c, with calibration speed c.
    radial_order : int
        "_phase-resolved" only. Order in the transverse offset r to which the field
        off axis is kept: E_z to r**radial_order, one of 2, 4, 6 or 8. Default is
        ``6``.
    '''.strip()

    __doc__ = '\n    '.join([_docstring_start, _for_docstring_alignment,
        '\n', _docstring_general_notes, '\n\n'])

    _depends_on = [RandomUniformAccurate, RandomExponential]
    _internal_record_class = SynchrotronRadiationRecord
    _radiation_diffusion_excluded = True

    isthick = True
    has_backtrack = True
    allow_loss_refinement = True

    _xofields = {
        'length': xo.Float64,
        'voltage': xo.Float64,
        'frequency': xo.Float64,
        'lag': xo.Float64,
        'phase': xo.Float64,
        'harmonic': xo.Float64,
        'lag_taper': xo.Float64,
        'phase_taper': xo.Float64,
        'absolute_time': xo.Int64,
        'num_kicks': xo.Int64,
        'model': xo.Int64,
        'integrator': xo.Int64,
        'radiation_flag': xo.Int64,
        'counter_wave_amplitude': xo.Field(xo.Float64, default=1.),
        'counter_wave_phase': xo.Float64,
        'n_cells': xo.Int64,
        'radial_order': xo.Field(xo.Int64, default=_RADIAL_ORDER),
        '_rf_edge_entry_active': xo.Field(xo.Int64, default=1),
        '_rf_edge_exit_active': xo.Field(xo.Int64, default=1),
        '_rf_reversed': xo.Int64,
    }

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/cavity.h"',
    ]

    _skip_in_to_dict = ['_order', 'inv_factorial_order']  # defined by knl, etc.

    _rename = {
        'model': '_model',
        'integrator': '_integrator',
        'frequency': '_frequency',
        'harmonic': '_harmonic',
        'lag': '_lag',
        'n_cells': '_n_cells',
        'radial_order': '_radial_order',
    }

    _default_frequency = 0.0
    _default_harmonic = 0.0

    _noexpr_fields = _NOEXPR_FIELDS

    def __init__(self, **kwargs):

        if '_xobject' in kwargs and kwargs['_xobject'] is not None:
            self.xoinitialize(**kwargs)
            return

        model = kwargs.pop('model', None)
        integrator = kwargs.pop('integrator', None)
        frequency = kwargs.pop('frequency', None)
        harmonic = kwargs.pop('harmonic', None)
        lag = kwargs.pop('lag', None)
        n_cells = kwargs.pop('n_cells', None)
        radial_order = kwargs.pop('radial_order', None)

        self.xoinitialize(**kwargs)

        # Trigger properties; the model after the settings it checks, the
        # radial order and the integrator after the model they depend on.
        if frequency is not None:
            self.frequency = frequency

        if harmonic is not None:
            self.harmonic = harmonic

        if lag is not None:
            self.lag = lag

        if n_cells is not None:
            self.n_cells = n_cells

        if model is not None:
            self.model = model

        if radial_order is not None:
            self.radial_order = radial_order

        if integrator is not None:
            self.integrator = integrator

    def track(self, particles, *args, **kwargs):

        if self.harmonic != 0:
            raise RuntimeError("Cavity cannot be used in standalone tracking "
                               "when harmonic is not zero. Please use the "
                               "cavity within a Line or set frequency instead"
                               " of harmonic.")
        return super().track(particles, *args, **kwargs)

    @property
    def frequency(self):
        return self._frequency

    @frequency.setter
    def frequency(self, value):
        if self._harmonic != 0 and value != 0:
            raise ValueError("Cannot set non-zero frequency when harmonic is not zero.")
        self._frequency = value

    @property
    def lag(self):
        return self._lag

    @lag.setter
    def lag(self, value):
        if value != 0:
            warn("`lag` (in degrees) is deprecated and will be removed in a future version. "
                 "Please use `phase` (in radians) instead. If you see this warning "
                 "while loading a saved line from a previous version of Xsuite, please "
                 "regenerate the line with the current version to use phase instead of lag. "
                 "Note that if both `lag` and `phase` are set, the effect is the sum of the two, "
                 "with `lag` converted to radians. "
                 + DEPRECATION_INFO_PREP_1_0,
                 FutureWarning, stacklevel=2)
        self._lag = value

    @property
    def harmonic(self):
        return self._harmonic

    @harmonic.setter
    def harmonic(self, value):
        if self._frequency != 0 and value != 0:
            raise ValueError("Cannot set non-zero harmonic when frequency is not zero.")
        self._harmonic = value

    @property
    def model(self):
        return _CAVITY_MODELS[self._model]

    @model.setter
    def model(self, value):
        if value not in _CAVITY_MODEL_IDS:
            raise ValueError(f'Invalid RF model: {value}')
        index = _CAVITY_MODEL_IDS[value]
        if index != _PHASE_RESOLVED and self.integrator in _GAUSS_INTEGRATORS:
            raise ValueError(f'"{self.integrator}" applies to "_phase-resolved" only')
        if index == _PHASE_RESOLVED and self.integrator in _PHASE_RESOLVED_UNSUPPORTED_INTEGRATORS:
            raise ValueError(f'"{self.integrator}" is unsupported for "_phase-resolved". Use "_gauss-4".')
        if index != _PHASE_RESOLVED and self.radial_order != _RADIAL_ORDER:
            raise ValueError('radial_order applies to "_phase-resolved" only: the other models '
                             'keep their own radial order')
        if index in _RF_FIELD_MODELS:
            self._check_rf_model_settings(value)
        self._model = _CAVITY_MODEL_IDS[value]

    @staticmethod
    def get_available_models():
        return list(_CAVITY_MODEL_IDS)

    @_HasIntegrator.integrator.setter
    def integrator(self, value):
        if value in _GAUSS_INTEGRATORS and self._model != _PHASE_RESOLVED:
            raise ValueError(f'"{value}" applies to "_phase-resolved" only')
        if self._model == _PHASE_RESOLVED and value in _PHASE_RESOLVED_UNSUPPORTED_INTEGRATORS:
            raise ValueError(f'"{value}" is unsupported for "_phase-resolved". Use "_gauss-4".')
        if value == 'teapot' and self._model in _RF_FIELD_MODELS:
            raise ValueError(f'{self.model} has symmetric cells: "teapot" does not apply')
        _HasIntegrator.integrator.fset(self, value)

    def _check_rf_model_settings(self, model):
        """Raise for settings the RF model cannot track, as it is chosen.
        Settings changed later are checked by their own setters, as for the
        other elements; the kernel kills a particle it cannot track."""
        if not (isfinite(self.length) and self.length > 0.):
            raise ValueError(f'{model} needs a positive length that is finite')
        for name in ('voltage', 'frequency', 'harmonic', 'lag', 'phase', 'lag_taper',
                     'phase_taper', 'counter_wave_amplitude', 'counter_wave_phase'):
            if not isfinite(getattr(self, name)):
                raise ValueError(f'{name} must be finite for {model}')
        if self.frequency < 0.:
            raise ValueError('frequency must be non-negative')
        if self.voltage != 0. and self.frequency == 0. and self.harmonic == 0.:
            raise ValueError(f'{model} needs a frequency or a harmonic')
        if self.counter_wave_amplitude < 0.:
            raise ValueError('counter_wave_amplitude must be non-negative')
        if self.num_kicks < 0:
            raise ValueError('num_kicks must be non-negative')
        if self.integrator == 'teapot':
            raise ValueError(f'{model} has symmetric cells: "teapot" does not apply')
        if model == '_phase-resolved-frozen' and (self.counter_wave_amplitude != 0.
                                                  or self.n_cells != 0):
            raise ValueError('_phase-resolved-frozen tracks one travelling wave moving with the '
                             'nominal particle: it needs counter_wave_amplitude=0 and n_cells=0')
        if model == '_phase-resolved-frozen' and self._rf_reversed:
            raise ValueError('_phase-resolved-frozen cannot track a reversed cavity: its wave '
                             'runs against the nominal particle')

    @property
    def radial_order(self):
        return self._radial_order

    @radial_order.setter
    def radial_order(self, value):
        if value not in _RADIAL_ORDERS:
            raise ValueError(f'radial_order must be one of {_RADIAL_ORDERS}')
        if value != _RADIAL_ORDER and self._model != _PHASE_RESOLVED:
            raise ValueError('radial_order applies to "_phase-resolved" only: the other models '
                             'keep their own radial order')
        self._radial_order = value

    @property
    def n_cells(self):
        return self._n_cells

    @n_cells.setter
    def n_cells(self, value):
        if not (isinstance(value, (int, float, np.integer, np.floating)) and isfinite(value)
                and value >= 0 and int(value) == value):
            raise ValueError('n_cells must be a non-negative integer')
        if value != 0 and self._model == _FROZEN:
            raise ValueError('_phase-resolved-frozen tracks one travelling wave moving with the '
                             'nominal particle: it needs counter_wave_amplitude=0 and n_cells=0')
        self._n_cells = int(value)

    @property
    def cell_length(self):
        """Length of a cell [m], or None without cells."""
        return self.length / self.n_cells if self.n_cells else None

    @property
    def wave_number(self):
        """Cell or vacuum wave number [1/m], or None when the frequency requires a line."""
        if self.n_cells:
            return np.pi * self.n_cells / self.length
        if self.harmonic:
            return None
        return 2 * np.pi * self.frequency / clight

    @property
    def synchronous_beta(self):
        """Cell geometry's synchronous speed over c, or 1 for vacuum geometry.

        None when the cell speed requires a line's harmonic frequency. The
        frozen model's moving synchronous wave is not this vacuum geometry.
        """
        if not self.n_cells:
            return 1.
        if self.harmonic:
            return None
        return 2 * self.frequency * self.cell_length / clight

    @property
    def _thin_slice_class(self):
        return _thin_slice_class(self, xt.ThinSliceCavity)

    @property
    def _thick_slice_class(self):
        return xt.ThickSliceCavity

    @property
    def _drift_slice_class(self):
        return _thin_slice_class(self, xt.DriftSliceCavity)
