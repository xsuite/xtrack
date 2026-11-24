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


@pytest.mark.parametrize('model', MODELS)
def test_cavity_rf_model_settings_refused(model):
    settings = dict(length=5 * HALF_WAVE, voltage=5e6, frequency=FREQUENCY, phase=1.2)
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


@pytest.mark.parametrize('model', REDUCED_MODELS)
def test_cavity_rf_model_radial_order_refused(model):
    """The other models keep their own radial order."""
    settings = dict(length=5 * HALF_WAVE, voltage=5e6, frequency=FREQUENCY, phase=1.2)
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
