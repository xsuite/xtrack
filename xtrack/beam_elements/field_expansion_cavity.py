# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

from math import isfinite

import numpy as np
import xobjects as xo
import xtrack as xt

from ..base_element import BeamElement
from ..footprint import _trapezoid
from ..random import RandomExponential, RandomUniformAccurate
from ._common import SynchrotronRadiationRecord, _HasIntegrator, _HasKnlKsl, _NOEXPR_FIELDS
from .cavity import (Cavity, _PHASE_RESOLVED, _PHASE_RESOLVED_UNSUPPORTED_INTEGRATORS,
                     _RADIAL_ORDER, _RADIAL_ORDERS)

# Jets 0 to 2M + 1 of the largest radial order and their next two derivatives,
# as RF_MODEL_TABLE_JETS in track_rf_field.h.
_FIELD_TABLE_JETS = max(_RADIAL_ORDERS) + 4
_FEC_MODELS = {0: 'adaptive', _PHASE_RESOLVED: '_phase-resolved'}
_FEC_MODEL_IDS = {name: index for index, name in _FEC_MODELS.items()}


class FieldExpansionCavity(_HasKnlKsl, _HasIntegrator, BeamElement):

    __doc__ = '''RF cavity whose on-axis field is a sum of space harmonics.

    Over the element, the on-axis longitudinal field is
    E_z(z, t) = Re[G(z) exp(-i omega t)], G(z) = sum_m c_m exp(i k_m z), with z
    from the centre. The field off axis follows from Maxwell's equations, and
    the element ends in hard faces, outside which there is no field. A Cavity
    of `n_cells` and counter-wave amplitude r is the case k = [k_z, -k_z],
    c = [1, r exp(-i counter_wave_phase)], k_z = pi n_cells / length. Its model,
    "adaptive" (default), is the experimental "_phase-resolved", its only one,
    as described for Cavity.

    Parameters
    ----------
    length, voltage, frequency, harmonic, phase, lag, absolute_time
        As for Cavity: in the constant-speed, on-axis limit, `voltage` is
        the integrated crest gain per unit of absolute reference charge at
        `calibration_beta` and `phase` is the phase of that gain for zero
        entrance zeta (with the arrival-time offset for absolute_time).
        The overall scale of the amplitudes is free.
    calibration_beta : float
        Field map's design speed, 0 < beta <= 1. Default is 1. A Cavity's is the
        synchronous speed of its cells, capped at c.
    wave_numbers : array of float
        Wave numbers k_m of the space harmonics, in rad/m; positive ones travel
        with the beam.
    amplitudes : array of complex
        Their relative amplitudes c_m, as many as there are wave numbers.
        The returned array is read-only; assign the whole array to change it.
        Define knob expressions on `amplitudes_re` and `amplitudes_im` in
        an Environment; assigning `amplitudes` with `env.set` replaces them.
    integrator, num_kicks, radial_order
        As for Cavity's "_phase-resolved" model; the automatic cell count also
        accounts for the wave numbers of the field harmonics.
    field_table_points : int or None
        The field and its derivatives are tabulated over the element at this
        many points and interpolated while tracking, which makes the cost per
        step independent of the number of harmonics. With at least 20 intervals
        per shortest harmonic wavelength, the quintic Hermite interpolation error
        in derivative j of G is bounded in exact arithmetic by 2.1e-8 times
        sum_m |c_m| |k_m|**j, not relative to the possibly cancelling sum.
        Increase the point count for higher accuracy. None (default) takes
        at least 20 intervals per shortest harmonic wavelength and at least 64
        points; 0 evaluates the harmonic sum directly. On CPU, spatial nodes
        of a fixed mesh can be reused within a tracking call. The table follows
        `amplitudes`, `length` and `wave_numbers` at its fixed number of points. If that grid has fewer than 20
        intervals per shortest harmonic wavelength, the table is not rebuilt
        and tracking sums the harmonics directly. After an edit of `wave_numbers`,
        `amplitudes_re` or `amplitudes_im` in place, the harmonics are summed
        directly while the table no longer matches.

    ks, knl, ksl, order
        Static solenoid and integrated multipole strengths, uniform along the
        cavity, in the units of MagnetOverlappedCavity. Default is zero field.
    edge_entry_active, edge_exit_active
        Apply the magnetic faces at the corresponding external boundaries.
        Default is True. The RF face flags are independent.

    Mean radiation uses the coherent Lienard power of the total RF and
    static fields.
    Quantum radiation uses Cavity's local synchrotron spectrum of the total
    transverse force, with deterministic longitudinal loss. Hard faces use
    exact harmonic moments, independently of the body table. Each thick slice
    tracks its interval of the field, as for Cavity; thin slicing raises an error.
    '''

    _available_integrators = tuple(
        name for name in Cavity._available_integrators
        if name != 'teapot' and name not in _PHASE_RESOLVED_UNSUPPORTED_INTEGRATORS)

    _depends_on = [RandomUniformAccurate, RandomExponential]
    _internal_record_class = SynchrotronRadiationRecord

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
        'calibration_beta': xo.Field(xo.Float64, default=1.),
        'wave_numbers': xo.Float64[:],
        'amplitudes_re': xo.Float64[:],
        'amplitudes_im': xo.Float64[:],
        'field_table': xo.Float64[:],
        'field_table_z0': xo.Float64,
        'field_table_dz': xo.Float64,
        'field_table_key': xo.Float64[:],
        'absolute_time': xo.Int64,
        'num_kicks': xo.Int64,
        'model': xo.Int64,
        'integrator': xo.Int64,
        'radiation_flag': xo.Int64,
        'ks': xo.Float64,
        'order': xo.Int64,
        'inv_factorial_order': xo.Float64,
        'knl': xo.Float64[:],
        'ksl': xo.Float64[:],
        'edge_entry_active': xo.Field(xo.Int64, default=1),
        'edge_exit_active': xo.Field(xo.Int64, default=1),
        'delta_taper': xo.Float64,
        'radial_order': xo.Field(xo.Int64, default=_RADIAL_ORDER),
        '_rf_edge_entry_active': xo.Field(xo.Int64, default=1),
        '_rf_edge_exit_active': xo.Field(xo.Int64, default=1),
        '_rf_reversed': xo.Int64,
    }

    _extra_c_sources = [
        '#include "xtrack/beam_elements/elements_src/field_expansion_cavity.h"',
    ]

    _rename = {
        'length': '_length',
        'wave_numbers': '_wave_numbers',
        'model': '_model',
        'integrator': '_integrator',
        'frequency': '_frequency',
        'harmonic': '_harmonic',
        'lag': '_lag',
        'radial_order': '_radial_order',
        'order': '_order',
    }

    # Rebuild derived fields on loading.
    _skip_in_to_dict = ['field_table', 'field_table_z0', 'field_table_dz', 'field_table_key',
                        'inv_factorial_order']
    _store_in_to_dict = ['field_table_points']

    _default_frequency = 0.0
    _default_harmonic = 0.0

    _noexpr_fields = _NOEXPR_FIELDS

    frequency = Cavity.frequency
    harmonic = Cavity.harmonic
    lag = Cavity.lag

    @property
    def _radiation_diffusion_excluded(self):
        return self.voltage != 0.

    def __init__(self, **kwargs):
        if '_xobject' in kwargs and kwargs['_xobject'] is not None:
            self.xoinitialize(**kwargs)
            return
        model = kwargs.pop('model', None)
        integrator = kwargs.pop('integrator', None)
        frequency = kwargs.pop('frequency', None)
        harmonic = kwargs.pop('harmonic', None)
        lag = kwargs.pop('lag', None)
        radial_order = kwargs.pop('radial_order', None)
        if 'wave_numbers' not in kwargs:
            raise ValueError('FieldExpansionCavity needs wave_numbers and amplitudes')
        wave_numbers = np.atleast_1d(np.asarray(kwargs.pop('wave_numbers'), dtype=float))
        amplitudes = kwargs.pop('amplitudes', None)
        if amplitudes is None:
            real = np.asarray(kwargs.pop('amplitudes_re'), dtype=float)
            imag = np.asarray(kwargs.pop('amplitudes_im'), dtype=float)
            if not (np.all(np.isfinite(real)) and np.all(np.isfinite(imag))):
                raise ValueError('The space harmonics must be finite and not all zero')
            amplitudes = real + 1j * imag
        amplitudes = np.atleast_1d(np.asarray(amplitudes, dtype=complex))
        if (wave_numbers.ndim != 1 or amplitudes.shape != wave_numbers.shape
                or not len(wave_numbers)):
            raise ValueError('wave_numbers and amplitudes must be equal-length, '
                             'non-empty one-dimensional arrays')
        points = kwargs.pop('field_table_points', None)
        length = float(kwargs.get('length', 0.))
        if not (isfinite(length) and length > 0.):
            raise ValueError('_phase-resolved needs a positive length that is finite')
        if not (np.all(np.isfinite(wave_numbers)) and np.all(np.isfinite(amplitudes))
                and np.any(amplitudes != 0.)):
            raise ValueError('The space harmonics must be finite and not all zero')
        if points is None:
            shortest = 2 * np.pi / max(np.max(np.abs(wave_numbers)), 1e-300)
            points = max(64, int(np.ceil(20 * length / shortest)) + 1)
        if (not isinstance(points, (int, float, np.integer, np.floating))
                or not isfinite(points) or points != int(points) or points == 1 or points < 0):
            raise ValueError('field_table_points must be an integer, 0 or at least 2')
        points = int(points)
        kwargs['wave_numbers'] = wave_numbers
        kwargs['amplitudes_re'] = amplitudes.real.copy()
        kwargs['amplitudes_im'] = amplitudes.imag.copy()
        kwargs['field_table'] = 2 * _FIELD_TABLE_JETS * points
        kwargs['field_table_key'] = 1 + 3 * len(wave_numbers)
        order = kwargs.pop('order', 5)
        kwargs.update(self._prepare_multipolar_params(
            order, knl=kwargs.pop('knl', None), ksl=kwargs.pop('ksl', None)))

        self.xoinitialize(**kwargs)
        self._build_field_table()

        if frequency is not None:
            self.frequency = frequency
        if harmonic is not None:
            self.harmonic = harmonic
        if lag is not None:
            self.lag = lag
        if radial_order is not None:
            self.radial_order = radial_order
        if integrator is not None:
            self.integrator = integrator
        self.model = 'adaptive' if model is None else model

    def to_dict(self, copy_to_cpu=True):
        # Preserve the array allocation and the tracking cutoff independently.
        out = BeamElement.to_dict(self, copy_to_cpu=copy_to_cpu)
        out['order'] = self.order
        return out

    @classmethod
    def from_dict(cls, dct, **kwargs):
        element = super().from_dict(dct, **kwargs)
        order = dct.get('order')
        if order is not None and order != element.order:
            element.order = order
        return element

    def track(self, particles, *args, **kwargs):
        if self.harmonic != 0:
            raise RuntimeError('FieldExpansionCavity cannot be used in standalone tracking '
                               'when harmonic is not zero: use it within a Line or set '
                               'frequency instead of harmonic.')
        return super().track(particles, *args, **kwargs)

    @classmethod
    def from_fourier_series(cls, cos_coefficients, sin_coefficients=None, period=None,
                            **kwargs):
        """A standing wave whose on-axis profile is the Fourier series
        a_0/2 + sum_n (a_n cos(2 pi n z / P) + b_n sin(2 pi n z / P)), z from the
        centre, of period P, by default the element's `length`."""
        a = np.asarray(cos_coefficients, dtype=float)
        b = np.zeros_like(a)
        if sin_coefficients is not None:
            b[:len(sin_coefficients)] = sin_coefficients
        k = 2 * np.pi * np.arange(1, len(a)) / (kwargs['length'] if period is None else period)
        return cls(wave_numbers=np.concatenate([[0.], k, -k]),
                   amplitudes=np.concatenate([[a[0] / 2], (a[1:] - 1j * b[1:]) / 2,
                                              (a[1:] + 1j * b[1:]) / 2]), **kwargs)

    @classmethod
    def from_samples(cls, values, num_harmonics=None, **kwargs):
        """The space harmonics of a field sampled at equal steps over the element,
        both ends included: real values are a standing wave's profile, complex
        ones the phasor G. The field is read as periodic over the element, so it
        should vanish, or match, at both ends. The truncated series is corrected
        to take the samples' end value exactly: otherwise it misses it by O(1/N),
        and the hard faces kick on the difference. The Nyquist coefficient is
        shared between the two coincident harmonics when both are included."""
        values = np.asarray(values)
        if values.ndim != 1 or len(values) < 3:
            raise ValueError('values must be at least three samples')
        max_harmonics = (len(values) - 1) // 2
        if num_harmonics is None:
            num_harmonics = max_harmonics
        if not 0 <= num_harmonics <= max_harmonics or num_harmonics != int(num_harmonics):
            raise ValueError(f'num_harmonics must be an integer between 0 and {max_harmonics}')
        length = kwargs['length']
        z = np.linspace(-length / 2, length / 2, len(values))
        m = np.arange(-num_harmonics, num_harmonics + 1)
        k = 2 * np.pi * m / length
        amplitudes = _trapezoid(np, values[None, :] * np.exp(-1j * k[:, None] * z[None, :]),
                                z, axis=1) / length
        if 2 * num_harmonics == len(values) - 1:
            amplitudes[[0, -1]] *= .5
        # Both ends are one point of the period, where harmonic m is (-1)^m: the
        # least change meeting the end value is alternating and equal in size.
        sign = (-1.) ** m
        miss = sign @ amplitudes - (values[0] + values[-1]) / 2
        amplitudes = amplitudes - miss * sign / len(m)
        return cls(wave_numbers=k, amplitudes=amplitudes, **kwargs)

    @property
    def model(self):
        return _FEC_MODELS[self._model]

    @model.setter
    def model(self, value):
        if value not in _FEC_MODEL_IDS:
            raise ValueError(f'Invalid FieldExpansionCavity model: {value}')
        self._check_rf_model_settings()
        self._model = _FEC_MODEL_IDS[value]

    @staticmethod
    def get_available_models():
        return list(_FEC_MODEL_IDS)

    @_HasIntegrator.integrator.setter
    def integrator(self, value):
        if value == 'teapot':
            raise ValueError('_phase-resolved has symmetric cells: "teapot" does not apply')
        if value in _PHASE_RESOLVED_UNSUPPORTED_INTEGRATORS:
            raise ValueError(f'"{value}" is unsupported for "_phase-resolved". Use "_gauss-4".')
        _HasIntegrator.integrator.fset(self, value)

    @property
    def radial_order(self):
        return self._radial_order

    @radial_order.setter
    def radial_order(self, value):
        if value not in _RADIAL_ORDERS:
            raise ValueError(f'radial_order must be one of {_RADIAL_ORDERS}')
        self._radial_order = value

    def _check_rf_model_settings(self):
        """Raise for settings the phase-resolved model cannot track, as the
        model is chosen; the kernel kills a particle it cannot track."""
        if not (isfinite(self.length) and self.length > 0.):
            raise ValueError('_phase-resolved needs a positive length that is finite')
        for name in ('voltage', 'frequency', 'harmonic', 'lag', 'phase', 'lag_taper',
                     'phase_taper'):
            if not isfinite(getattr(self, name)):
                raise ValueError(f'{name} must be finite for _phase-resolved')
        if self.frequency < 0.:
            raise ValueError('frequency must be non-negative')
        if self.voltage != 0. and self.frequency == 0. and self.harmonic == 0.:
            raise ValueError('_phase-resolved needs a frequency or a harmonic')
        if self.num_kicks < 0:
            raise ValueError('num_kicks must be non-negative')
        if not (isfinite(self.calibration_beta) and 0. < self.calibration_beta <= 1.):
            raise ValueError('calibration_beta must be in (0, 1]')
        amplitudes = self.amplitudes
        if not (np.all(np.isfinite(self._context.nparray_from_context_array(self.wave_numbers)))
                and np.all(np.isfinite(amplitudes)) and np.any(amplitudes != 0.)):
            raise ValueError('The space harmonics must be finite and not all zero')

    @property
    def length(self):
        return self._length

    @length.setter
    def length(self, value):
        self._length = value
        self._build_field_table()

    @property
    def wave_numbers(self):
        return self._wave_numbers

    @wave_numbers.setter
    def wave_numbers(self, value):
        if np.shape(value) != (len(self.amplitudes_re),):
            raise ValueError('wave_numbers must have one value per amplitude')
        self._wave_numbers = value
        self._build_field_table()

    @property
    def amplitudes(self):
        context = self._context
        amplitudes = (context.nparray_from_context_array(self.amplitudes_re)
                      + 1j * context.nparray_from_context_array(self.amplitudes_im))
        amplitudes.flags.writeable = False
        return amplitudes

    @amplitudes.setter
    def amplitudes(self, value):
        value = np.asarray(value, dtype=complex)
        if value.shape != (len(self.wave_numbers),):
            raise ValueError('amplitudes must have one value per wave number')
        self.amplitudes_re[:] = self._context.nparray_to_context_array(value.real.copy())
        self.amplitudes_im[:] = self._context.nparray_to_context_array(value.imag.copy())
        self._build_field_table()

    @property
    def field_table_points(self):
        return len(self.field_table) // (2 * _FIELD_TABLE_JETS)

    def _build_field_table(self):
        """Tabulate jets 0 to 11 of the unit-amplitude field over the element."""
        points = self.field_table_points
        if points < 2 or not self.length > 0.:
            return
        context = self._context
        wave_numbers = context.nparray_from_context_array(self.wave_numbers)
        shortest = 2 * np.pi / max(np.max(np.abs(wave_numbers)), 1e-300)
        if 20 * self.length / shortest > points - 1:
            return
        amplitudes = self.amplitudes
        scale = max(np.max(np.abs(amplitudes.real)), np.max(np.abs(amplitudes.imag)))
        if not (isfinite(scale) and scale > 0.):
            return
        normalized = amplitudes.real / scale + 1j * (amplitudes.imag / scale)
        z = np.linspace(-self.length / 2, self.length / 2, points)
        table = np.empty((points, 2 * _FIELD_TABLE_JETS))
        for start in range(0, points, 4096):
            phasors = normalized * np.exp(1j * np.outer(z[start:start + 4096], wave_numbers))
            for order in range(_FIELD_TABLE_JETS):
                jet = (phasors * (1j * wave_numbers)**order).sum(axis=1)
                table[start:start + 4096, order] = jet.real
                table[start:start + 4096, _FIELD_TABLE_JETS + order] = jet.imag
        self.field_table[:] = context.nparray_to_context_array(table.ravel())
        self.field_table_z0 = -self.length / 2
        self.field_table_dz = self.length / (points - 1)
        self.field_table_key[:] = context.nparray_to_context_array(np.concatenate(
            ([self.length], wave_numbers, amplitudes.real, amplitudes.imag)))

    _thin_slice_class = None
    _drift_slice_class = None

    @property
    def _thick_slice_class(self):
        return xt.ThickSliceFieldExpansionCavity
