# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #
import numpy as np
import pytest
import xobjects as xo
from scipy.constants import c as clight

import xtrack as xt

FREQUENCY = 1.3e9
HALF_WAVE = clight / FREQUENCY / 2
MODELS = ('_phase-resolved', '_phase-averaged', '_phase-resolved-paraxial')
REDUCED_MODELS = ('_phase-averaged', '_phase-resolved-paraxial')


@pytest.mark.parametrize('model', (*MODELS, '_phase-resolved-frozen'))
def test_cavity_rf_model_settings_refused(model):
    settings = dict(length=5 * HALF_WAVE, voltage=5e6, frequency=FREQUENCY, phase=1.2,
                    counter_wave_amplitude=0.)
    for name, value, message in [
            ('length', 0., 'needs a positive length'),
            ('voltage', np.inf, 'voltage must be finite'),
            ('phase', np.nan, 'phase must be finite'),
            ('frequency', -1., 'frequency must be non-negative'),
            ('frequency', 0., 'needs a frequency or a harmonic'),
            ('counter_wave_amplitude', -.1, 'counter_wave_amplitude must be non-negative'),
            ('num_kicks', -1, 'num_kicks must be non-negative'),
            ('integrator', 'teapot', '"teapot" does not apply')]:
        with pytest.raises(ValueError, match=message):
            xt.Cavity(model=model, **{**settings, name: value})
        # A switch to the model refuses it too and keeps the previous model.
        cavity = xt.Cavity(model='adaptive', **{**settings, name: value})
        with pytest.raises(ValueError, match=message):
            cavity.model = model
        assert cavity.model == 'adaptive'
    # Every model refuses cells that are not a count.
    for n_cells in (-1, 2.5, np.inf, 'five'):
        with pytest.raises(ValueError, match='n_cells must be a non-negative integer'):
            xt.Cavity(model=model, n_cells=n_cells, **settings)


def test_cavity_rf_model_setters():
    cavity = xt.Cavity(model='_phase-resolved', length=5 * HALF_WAVE, voltage=5e6,
                       frequency=FREQUENCY, phase=1.2, integrator='yoshida-6')
    for name, value, message in [('integrator', 'teapot', '"teapot" does not apply'),
                                 ('radial_order', 3, 'radial_order must be one of'),
                                 ('n_cells', 2.5, 'n_cells must be a non-negative integer')]:
        before = getattr(cavity, name)
        with pytest.raises(ValueError, match=message):
            setattr(cavity, name, value)
        assert getattr(cavity, name) == before

    # As for the other elements, a setting changed later is not checked against
    # the others: the kernel kills a particle it cannot track.
    cavity.frequency = 0.
    particles = xt.Particles('proton', p0c=1e9, x=1e-3)
    cavity.track(particles)
    assert particles.state[0] == -61  # XT_RF_MODEL_NOT_SUPPORTED


@pytest.mark.parametrize('cavity_class', [xt.Cavity, xt.MagnetOverlappedCavity,
                                          xt.FieldExpansionCavity])
@pytest.mark.parametrize('integrator', ['_gauss-4', '_gauss-6'])
def test_gauss_rf_integrator_selection(cavity_class, integrator):
    settings = dict(length=.3, voltage=1e6, frequency=FREQUENCY,
                    model='_phase-resolved', integrator=integrator)
    if cavity_class is xt.FieldExpansionCavity:
        settings.update(wave_numbers=[20., -20.], amplitudes=[1., .3j])
    else:
        settings['counter_wave_amplitude'] = 0.
    cavity = cavity_class(**settings)
    assert integrator in cavity_class.get_available_integrators()
    assert cavity.integrator == integrator
    assert cavity_class.from_dict(cavity.to_dict()).integrator == integrator
    with pytest.raises(ValueError, match='Use "_gauss-4"'):
        cavity.integrator = 'yoshida-4'
    with pytest.raises(ValueError, match='Use "_gauss-4"'):
        cavity_class(**{**settings, 'integrator': 'yoshida-4'})
    assert cavity.integrator == integrator
    if cavity_class is not xt.FieldExpansionCavity:
        for model in cavity.get_available_models():
            if model == '_phase-resolved':
                continue
            with pytest.raises(ValueError, match='applies to "_phase-resolved" only'):
                cavity.model = model
            with pytest.raises(ValueError, match='applies to "_phase-resolved" only'):
                cavity_class(**{**settings, 'model': model})
        assert cavity.model == '_phase-resolved'
        legacy = cavity_class(**{**settings, 'model': 'adaptive', 'integrator': 'yoshida-4'})
        with pytest.raises(ValueError, match='Use "_gauss-4"'):
            legacy.model = '_phase-resolved'
        assert legacy.model == 'adaptive'
        assert legacy.integrator == 'yoshida-4'
    assert integrator not in xt.Quadrupole.get_available_integrators()
    with pytest.raises(ValueError, match='Invalid integrator'):
        xt.Quadrupole(length=.3, integrator=integrator)


@pytest.mark.parametrize('cavity_class', [xt.Cavity, xt.MagnetOverlappedCavity])
def test_rf_model_nonfinite_length_refused(cavity_class):
    settings = dict(voltage=1e6, frequency=FREQUENCY)
    for length in (np.inf, np.nan):
        with pytest.raises(ValueError, match='positive length'):
            cavity_class(model='_phase-resolved', length=length, **settings)
        cavity = cavity_class(model='adaptive', length=length, **settings)
        with pytest.raises(ValueError, match='positive length'):
            cavity.model = '_phase-resolved'
        assert cavity.model == 'adaptive'


@pytest.mark.parametrize('cavity_class', [xt.Cavity, xt.MagnetOverlappedCavity,
                                          xt.FieldExpansionCavity])
@pytest.mark.parametrize('q0', [1., 0.])
def test_rf_model_invalid_num_kicks_after_selection(cavity_class, q0):
    settings = dict(length=.3, voltage=1e6, frequency=FREQUENCY,
                    model='_phase-resolved')
    if cavity_class is xt.FieldExpansionCavity:
        settings.update(wave_numbers=[20.], amplitudes=[1.])
    cavity = cavity_class(**settings)
    particles = xt.Particles(q0=q0, mass0=xt.PROTON_MASS_EV, p0c=1e9, x=1e-3)
    valid = particles.copy()
    cavity.track(valid)
    assert valid.state[0] == 1
    cavity.num_kicks = -2
    cavity.track(particles)
    assert particles.state[0] == -61  # XT_RF_MODEL_NOT_SUPPORTED


@pytest.mark.parametrize('model', (*REDUCED_MODELS, '_phase-resolved-frozen'))
def test_cavity_rf_model_radial_order_refused(model):
    """The other models keep their own radial order."""
    settings = dict(length=5 * HALF_WAVE, voltage=5e6, frequency=FREQUENCY, phase=1.2,
                    counter_wave_amplitude=0.)
    with pytest.raises(ValueError, match='radial_order applies to "_phase-resolved" only'):
        xt.Cavity(model=model, radial_order=4, **settings)
    cavity = xt.Cavity(model='_phase-resolved', radial_order=4, **settings)
    with pytest.raises(ValueError, match='radial_order applies to "_phase-resolved" only'):
        cavity.model = model
    assert cavity.model == '_phase-resolved'


def test_cavity_rf_model_cells():
    cavity = xt.Cavity(model='_phase-resolved', length=4 * HALF_WAVE, voltage=5e6,
                       frequency=FREQUENCY, phase=1.2, n_cells=5)
    assert cavity.cell_length == 4 * HALF_WAVE / 5
    xo.assert_allclose(cavity.wave_number, 5 * np.pi / (4 * HALF_WAVE), rtol=1e-15, atol=0)
    xo.assert_allclose(cavity.synchronous_beta, .8, rtol=1e-15, atol=0)

    cavity.n_cells = 0
    assert cavity.cell_length is None
    assert cavity.synchronous_beta == 1.
    xo.assert_allclose(cavity.wave_number, 2 * np.pi * FREQUENCY / clight, rtol=1e-15, atol=0)


def test_cavity_harmonic_geometry_accessors():
    cavity = xt.Cavity(model='_phase-resolved', length=.3, harmonic=100)
    assert cavity.wave_number is None
    assert cavity.synchronous_beta == 1.
    cavity.n_cells = 3
    xo.assert_allclose(cavity.wave_number, 3 * np.pi / .3, rtol=1e-15, atol=0)
    assert cavity.synchronous_beta is None


@pytest.mark.parametrize('model', MODELS)
def test_cavity_rf_model_serialization(model):
    cavity = xt.Cavity(model=model, length=5 * HALF_WAVE, voltage=5e6, frequency=FREQUENCY,
                       phase=1.2, n_cells=4, counter_wave_amplitude=.4,
                       counter_wave_phase=.3, num_kicks=200, _rf_edge_exit_active=0)
    restored = xt.Cavity.from_dict(cavity.to_dict())
    for name in ('model', 'length', 'voltage', 'frequency', 'phase', 'n_cells',
                 'counter_wave_amplitude', 'counter_wave_phase', 'num_kicks', 'radial_order',
                 '_rf_edge_entry_active', '_rf_edge_exit_active'):
        assert getattr(restored, name) == getattr(cavity, name), name

    particles = xt.Particles('proton', p0c=1e9, x=[1e-3, -2e-3], px=[1e-4, 0.],
                             zeta=[1e-3, 0.])
    restored_particles = particles.copy()
    cavity.track(particles)
    restored.track(restored_particles)
    for name in ('x', 'px', 'y', 'py', 'zeta', 'delta'):
        xo.assert_allclose(getattr(restored_particles, name), getattr(particles, name),
                           rtol=0, atol=0)


def test_cavity_frozen_settings_refused():
    """The frozen model tracks one travelling wave, moving with the nominal
    particle."""
    settings = dict(length=5 * HALF_WAVE, voltage=5e6, frequency=FREQUENCY, phase=1.2)
    message = 'it needs counter_wave_amplitude=0 and n_cells=0'
    for wave in (dict(counter_wave_amplitude=.5), dict(counter_wave_amplitude=0., n_cells=5)):
        with pytest.raises(ValueError, match=message):
            xt.Cavity(model='_phase-resolved-frozen', **settings, **wave)
        cavity = xt.Cavity(model='_phase-resolved', **settings, **wave)
        with pytest.raises(ValueError, match=message):
            cavity.model = '_phase-resolved-frozen'
        assert cavity.model == '_phase-resolved'
    cavity = xt.Cavity(model='_phase-resolved-frozen', counter_wave_amplitude=0., **settings)
    with pytest.raises(ValueError, match=message):
        cavity.n_cells = 5
    assert cavity.n_cells == 0


def test_cavity_frozen_invalid_phase():
    import ctypes
    import platform

    # FE_INVALID has the value 1 on these Unix architectures.
    if (platform.system() not in ('Darwin', 'Linux')
            or platform.machine() not in ('arm64', 'aarch64', 'x86_64')):
        pytest.skip('FE_INVALID mask not known for this platform')
    libc = ctypes.CDLL(None)
    if not hasattr(libc, 'feclearexcept') or not hasattr(libc, 'fetestexcept'):
        pytest.skip('floating-point exceptions unavailable')

    cavity = xt.Cavity(model='_phase-resolved-frozen', length=1., voltage=1e6,
                       frequency=FREQUENCY, counter_wave_amplitude=0.)
    reference = xt.Particles('proton', p0c=1e9)
    cavity.track(reference.copy())
    cavity.phase = np.inf
    particles = reference.copy()
    libc.feclearexcept(1)
    cavity.track(particles)
    invalid = libc.fetestexcept(1)
    libc.feclearexcept(1)
    assert particles.state[0] == -61
    assert invalid == 0


def test_cavity_frozen_serialization():
    cavity = xt.Cavity(model='_phase-resolved-frozen', length=5 * HALF_WAVE, voltage=5e6,
                       frequency=FREQUENCY, phase=1.2, counter_wave_amplitude=0.,
                       num_kicks=20, _rf_edge_exit_active=0)
    restored = xt.Cavity.from_dict(cavity.to_dict())
    for name in ('model', 'length', 'voltage', 'frequency', 'phase', 'counter_wave_amplitude',
                 'num_kicks', '_rf_edge_entry_active', '_rf_edge_exit_active'):
        assert getattr(restored, name) == getattr(cavity, name), name

    particles = xt.Particles('proton', p0c=1e9, x=[1e-3, -2e-3], px=[1e-4, 0.],
                             zeta=[1e-3, 0.])
    restored_particles = particles.copy()
    cavity.track(particles)
    restored.track(restored_particles)
    for name in ('x', 'px', 'y', 'py', 'zeta', 'delta'):
        xo.assert_allclose(getattr(restored_particles, name), getattr(particles, name),
                           rtol=0, atol=0)
