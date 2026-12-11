# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #
"""
Cavity's RF models against xtrack._temp.lorentz_reference, which
integrates the Lorentz force and the Thomas-BMT spin through the cavity's field
written from Maxwell's equations, with hard faces as the exact flow of each
end's first-order generator. Tolerances are in metres for positions, relative
to the largest kick for momenta and relative to the energy gain for energies.
"""
import numpy as np
import pytest
import xobjects as xo
from scipy.constants import c as clight

import xtrack as xt
from xobjects.test_helpers import allow_kernel_compilation, for_all_test_contexts
from xtrack._temp.lorentz_reference import HarmonicField, LorentzIntegrator

FREQUENCY = 1.3e9
HALF_WAVE = clight / FREQUENCY / 2
LAUNCHES = dict(x=[1e-3, -2e-3, 5e-4], px=[1e-4, -2e-4, 0.], y=[-1.5e-3, 1e-3, 0.],
                py=[5e-5, 1e-4, 0.], zeta=[1e-3, -2e-3, 0.], delta=[1e-3, -1e-3, 0.])
MODELS = ('_phase-resolved', '_phase-averaged', '_phase-resolved-paraxial')
_REFERENCE_EXITS = {}


def reference(cavity, species, p0c, faces=None, spin=False, **launch):
    """The reference's exit through the cavity's field, from LAUNCHES updated by
    `launch`, with hard faces where the cavity has them, and for a reversed cavity
    the field read from its exit, its wave numbers negated. Integrated once per
    field and launch, for every model."""
    if faces is None:
        faces = (bool(cavity._rf_edge_entry_active), bool(cavity._rf_edge_exit_active))
    key = (cavity.length, cavity.voltage, cavity.frequency, cavity.phase,
           cavity.counter_wave_amplitude, cavity.counter_wave_phase, cavity.n_cells,
           cavity.radial_order, cavity._rf_reversed, species, p0c, faces, spin,
           tuple((name, tuple(np.atleast_1d(value))) for name, value in launch.items()))
    if key not in _REFERENCE_EXITS:
        particles = xt.Particles(species, p0c=p0c, **{**LAUNCHES, **launch})
        k_z, beta_c = cavity.wave_number, min(cavity.synchronous_beta, 1.)
        amplitudes = [1., cavity.counter_wave_amplitude * np.exp(-1j * cavity.counter_wave_phase)]
        field = HarmonicField.from_voltage([k_z, -k_z], amplitudes, cavity.frequency,
                                           cavity.length, cavity.voltage, cavity.phase, beta_c,
                                           charge=particles.q0)
        # The cavity's reference particle enters with the calibration particle;
        # the reference's clock has it cross the centre at t = 0 instead.
        delay = field.k * cavity.length / 2 * (1 / particles.beta0[0] - 1 / beta_c)
        mirror = -1. if cavity._rf_reversed else 1.
        field = HarmonicField(mirror * field.wave_numbers, field.amplitudes * np.exp(-1j * delay),
                              field.frequency)
        LorentzIntegrator(cavity.length, rf=field, order=cavity.radial_order, faces=faces,
                          spin=spin, rtol=1e-13, backend='c').track(particles)
        # Copies, so that the cache holds no xobjects buffer.
        _REFERENCE_EXITS[key] = {name: value.copy() if isinstance(value, np.ndarray) else value
                                 for name, value in particles.to_dict().items()}
    return xt.Particles.from_dict(_REFERENCE_EXITS[key])


@for_all_test_contexts
@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('gamma, gradient', [(20., 5e6), (400., 20e6), (4000., 20e6)])
@pytest.mark.parametrize('half_waves, amplitude, phase, counter_wave_phase', [
    (2, 0., np.pi / 2, 0.), (5.3, 0., 1.2, 0.), (5, 1., 1.2, 0.), (15, 1., 1.2, 0.),
    (5, .4, -.3, .7), (5.3, 1., 1.2, 0.)],
    ids=['travelling on crest', 'travelling mid-cell', 'standing', 'long standing',
         'partly reflected', 'standing mid-cell'])
@allow_kernel_compilation
def test_cavity_rf_model_orbit(test_context, model, gamma, gradient, half_waves, amplitude,
                               phase, counter_wave_phase):
    length = half_waves * HALF_WAVE
    p0c = xt.ELECTRON_MASS_EV * np.sqrt(gamma**2 - 1)
    cavity = xt.Cavity(_context=test_context, model=model, length=length,
                       voltage=gradient * length, frequency=FREQUENCY, phase=phase,
                       counter_wave_amplitude=amplitude, counter_wave_phase=counter_wave_phase,
                       num_kicks=int(np.ceil(32 * half_waves)) if model == '_phase-resolved'
                       else 0)
    particles = xt.Particles('electron', _context=test_context, p0c=p0c, **LAUNCHES)
    cavity.track(particles)
    particles.move(_context=xo.ContextCpu())
    truth = reference(cavity, 'electron', p0c)

    # The reduced maps truncate at second order in the RF strength s; the
    # averaged map's counter wave beat leaves up to s / 5 over whole cells and
    # 3 s ending mid-cell.
    s = gradient / (cavity.wave_number * p0c)
    averaged = ((5e-7, s**2 + 1e-5, 1e-5) if amplitude == 0.
                else (1e-6, s / 5 + 1e-5, 1e-5) if half_waves == int(half_waves)
                else (1e-6, 3 * s, 2e-5))
    position, kick, energy = {'_phase-resolved': (1e-11, 1e-7, 5e-8),
                              '_phase-averaged': averaged,
                              '_phase-resolved-paraxial': (2e-7, 2 * s**2 + 1e-4, 5e-6)}[model]
    largest_kick = max(np.max(abs(truth.px - LAUNCHES['px'])),
                       np.max(abs(truth.py - LAUNCHES['py'])))
    assert np.all(particles.state == 1)
    xo.assert_allclose(particles.x, truth.x, rtol=0, atol=position)
    xo.assert_allclose(particles.y, truth.y, rtol=0, atol=position)
    xo.assert_allclose(particles.zeta, truth.zeta, rtol=0, atol=position)
    xo.assert_allclose(particles.px, truth.px, rtol=0, atol=kick * largest_kick)
    xo.assert_allclose(particles.py, truth.py, rtol=0, atol=kick * largest_kick)
    xo.assert_allclose(particles.energy, truth.energy, rtol=0, atol=energy * gradient * length)


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('amplitude, counter_wave_phase', [(0., 0.), (.4, .7), (1., 0.)],
                         ids=['travelling', 'partly reflected', 'standing'])
@allow_kernel_compilation
def test_cavity_rf_model_reversed_orbit(model, amplitude, counter_wave_phase):
    """Reversed, the field is read from the exit: against the Lorentz force through
    the mirrored field, where the travelling wave meets the beam as a backward
    wave."""
    gamma, gradient, length = 20., 5e6, 5.3 * HALF_WAVE
    p0c = xt.ELECTRON_MASS_EV * np.sqrt(gamma**2 - 1)
    cavity = xt.Cavity(model=model, length=length, voltage=gradient * length,
                       frequency=FREQUENCY, phase=1.2, counter_wave_amplitude=amplitude,
                       counter_wave_phase=counter_wave_phase, _rf_reversed=1,
                       num_kicks=340 if model == '_phase-resolved' else 0)
    particles = xt.Particles('electron', p0c=p0c, **LAUNCHES)
    cavity.track(particles)
    truth = reference(cavity, 'electron', p0c)
    # As for the orbit ending mid-cell; reversed, the travelling wave gains next to nothing.
    s = gradient / (cavity.wave_number * p0c)
    position, kick, energy = {'_phase-resolved': (1e-11, 1e-7, 5e-8),
                              '_phase-averaged': (1e-6, 3 * s, 2e-5),
                              '_phase-resolved-paraxial': (2e-7, 2 * s**2 + 1e-4, 5e-6)}[model]
    largest_kick = max(np.max(abs(truth.px - LAUNCHES['px'])),
                       np.max(abs(truth.py - LAUNCHES['py'])))
    assert np.all(particles.state == 1)
    for name in ('x', 'y', 'zeta'):
        xo.assert_allclose(getattr(particles, name), getattr(truth, name), rtol=0, atol=position)
    xo.assert_allclose(particles.px, truth.px, rtol=0, atol=kick * largest_kick)
    xo.assert_allclose(particles.py, truth.py, rtol=0, atol=kick * largest_kick)
    xo.assert_allclose(particles.energy, truth.energy, rtol=0, atol=energy * gradient * length)


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('gamma', [1.2, 2.])
@allow_kernel_compilation
def test_cavity_rf_model_slow_protons(model, gamma):
    """Cells of length beta lambda / 2 at the protons' speed: the waves are slower
    than light, and the reduced maps drop the force's cubic term in the offset."""
    beta = np.sqrt(1 - 1 / gamma**2)
    length = 5 * beta * HALF_WAVE
    p0c = xt.PROTON_MASS_EV * np.sqrt(gamma**2 - 1)
    cavity = xt.Cavity(model=model, length=length, voltage=3e6 * length, frequency=FREQUENCY,
                       phase=1.2, counter_wave_amplitude=.5, n_cells=5,
                       num_kicks=160 if model == '_phase-resolved' else 0)
    assert abs(cavity.synchronous_beta - beta) < 1e-12
    particles = xt.Particles('proton', p0c=p0c, **LAUNCHES)
    cavity.track(particles)
    truth = reference(cavity, 'proton', p0c)

    position, kick, energy = {'_phase-resolved': (5e-12, 1e-8, 5e-10),
                              '_phase-averaged': (2e-6, 3e-3, 1e-5),
                              '_phase-resolved-paraxial': (1e-8, 3e-3, 5e-6)}[model]
    largest_kick = max(np.max(abs(truth.px - LAUNCHES['px'])),
                       np.max(abs(truth.py - LAUNCHES['py'])))
    assert np.all(particles.state == 1)
    xo.assert_allclose(particles.x, truth.x, rtol=0, atol=position)
    xo.assert_allclose(particles.y, truth.y, rtol=0, atol=position)
    xo.assert_allclose(particles.zeta, truth.zeta, rtol=0, atol=position)
    xo.assert_allclose(particles.px, truth.px, rtol=0, atol=kick * largest_kick)
    xo.assert_allclose(particles.py, truth.py, rtol=0, atol=kick * largest_kick)
    xo.assert_allclose(particles.energy, truth.energy, rtol=0, atol=energy * 3e6 * length)


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('species', ['positron', 'He4'])
@allow_kernel_compilation
def test_cavity_rf_model_charge(model, species):
    """Positrons and helium nuclei at gamma 40, against the electrons of the
    other tests: either sign of charge gains the voltage on crest, as for the
    longitudinal models, and a charge of 2 twice of it."""
    length = 5 * HALF_WAVE
    particles = xt.Particles(species, gamma0=40., **LAUNCHES)
    p0c = particles.p0c[0]
    cavity = xt.Cavity(model=model, length=length, voltage=10e6 * length, frequency=FREQUENCY,
                       phase=1.2, counter_wave_amplitude=1.,
                       num_kicks=160 if model == '_phase-resolved' else 0)
    cavity.track(particles)
    truth = reference(cavity, species, p0c)

    s = abs(particles.q0) * 10e6 / (cavity.wave_number * p0c)
    position, kick, energy = {'_phase-resolved': (1e-11, 1e-7, 5e-8),
                              '_phase-averaged': (1e-6, s / 5 + 1e-5, 1e-5),
                              '_phase-resolved-paraxial': (2e-7, 2 * s**2 + 1e-4, 5e-6)}[model]
    largest_kick = max(np.max(abs(truth.px - LAUNCHES['px'])),
                       np.max(abs(truth.py - LAUNCHES['py'])))
    assert np.all(particles.state == 1)
    xo.assert_allclose(particles.x, truth.x, rtol=0, atol=position)
    xo.assert_allclose(particles.y, truth.y, rtol=0, atol=position)
    xo.assert_allclose(particles.zeta, truth.zeta, rtol=0, atol=position)
    xo.assert_allclose(particles.px, truth.px, rtol=0, atol=kick * largest_kick)
    xo.assert_allclose(particles.py, truth.py, rtol=0, atol=kick * largest_kick)
    xo.assert_allclose(particles.energy, truth.energy, rtol=0,
                       atol=energy * abs(particles.q0) * 10e6 * length)


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('mass_ratio, charge_ratio', [(2., 1.), (.5, -1.)])
@allow_kernel_compilation
def test_cavity_rf_model_other_species(model, mass_ratio, charge_ratio):
    """Particles of another mass and charge than the protons of the reference
    particle, at the same momenta, follow the orbit of their own species. They
    are slower than the waves, so the reduced maps miss by more than their
    truncation at c."""
    length, p0c = 5 * HALF_WAVE, 2e9
    species = dict(mass_ratio=[mass_ratio] * 3, charge_ratio=[charge_ratio] * 3)
    cavity = xt.Cavity(model=model, length=length, voltage=10e6 * length, frequency=FREQUENCY,
                       phase=1.2, counter_wave_amplitude=0.,
                       num_kicks=640 if model == '_phase-resolved' else 0)
    particles = xt.Particles('proton', p0c=p0c, **LAUNCHES, **species)
    cavity.track(particles)
    truth = reference(cavity, 'proton', p0c, **species)

    position, kick, energy = {'_phase-resolved': (1e-11, 1e-7, 5e-8),
                              '_phase-averaged': (1e-6, 1e-3, 5e-5),
                              '_phase-resolved-paraxial': (1e-6, 1e-3, 5e-5)}[model]
    largest_kick = max(np.max(abs(truth.px - LAUNCHES['px'])),
                       np.max(abs(truth.py - LAUNCHES['py'])))
    assert np.all(particles.state == 1)
    xo.assert_allclose(particles.x, truth.x, rtol=0, atol=position)
    xo.assert_allclose(particles.y, truth.y, rtol=0, atol=position)
    xo.assert_allclose(particles.zeta, truth.zeta, rtol=0, atol=position)
    xo.assert_allclose(particles.px, truth.px, rtol=0, atol=kick * largest_kick)
    xo.assert_allclose(particles.py, truth.py, rtol=0, atol=kick * largest_kick)
    xo.assert_allclose(particles.energy, truth.energy, rtol=0, atol=energy * 10e6 * length)


@pytest.mark.parametrize('model, integrator, amplitude, reversed', [
    *((model, 'adaptive', amplitude, reversed) for model in MODELS for amplitude in (0., 1.)
      for reversed in (0, 1)),
    ('_phase-resolved-frozen', 'adaptive', 0., 0),
    *(('_phase-resolved', '_gauss-6', amplitude, reversed)
      for amplitude in (0., 1.) for reversed in (0, 1))])
@allow_kernel_compilation
def test_cavity_rf_model_spin(model, integrator, amplitude, reversed):
    """Electrons at gamma 200 with their own anomaly, the spin against the
    reference's Thomas-BMT spin as a fraction of its turn; reversed, through the
    field read from the exit."""
    length = 15 * HALF_WAVE
    p0c = xt.ELECTRON_MASS_EV * np.sqrt(200.**2 - 1)
    spin = dict(spin_x=[.6, 0., .8], spin_y=[0., .6, 0.], spin_z=[.8, .8, .6])
    cavity = xt.Cavity(model=model, integrator=integrator, length=length, voltage=20e6 * length, frequency=FREQUENCY,
                       phase=1.2, counter_wave_amplitude=amplitude, _rf_reversed=reversed,
                       num_kicks=960 if model == '_phase-resolved' else 0)
    line = xt.Line(elements={'rf': cavity})
    line.particle_ref = xt.Particles('electron', p0c=p0c)
    line.configure_spin(True)
    particles = xt.Particles('electron', p0c=p0c, **LAUNCHES, **spin)
    line.track(particles)
    truth = reference(cavity, 'electron', p0c, spin=True, **spin)

    turn = max(np.max(abs(truth.spin_x - spin['spin_x'])),
               np.max(abs(truth.spin_y - spin['spin_y'])))
    assert turn > 1e-8
    tolerance = {'_phase-resolved': 3e-6, '_phase-averaged': 1e-2,
                 '_phase-resolved-paraxial': 3e-3, '_phase-resolved-frozen': 1e-2}[model] * turn
    # A backward wave alone, the travelling wave reversed: the reduced maps' own error,
    # 1.8e-2 averaged and 7e-3 paraxial, as in a cavity dominated by its counter wave.
    if reversed and amplitude == 0. and model != '_phase-resolved':
        tolerance *= 3.
    xo.assert_allclose(particles.spin_x, truth.spin_x, rtol=0, atol=tolerance)
    xo.assert_allclose(particles.spin_y, truth.spin_y, rtol=0, atol=tolerance)
    xo.assert_allclose(particles.spin_z, truth.spin_z, rtol=0, atol=tolerance)


@pytest.mark.parametrize('integrator, order', [('_gauss-4', 4), ('_gauss-6', 6)])
@allow_kernel_compilation
def test_gauss_orbit_and_spin_convergence(integrator, order):
    """The conservative orbit and Thomas-BMT spin converge at the selected order."""
    gamma = 10.
    beta = np.sqrt(1 - 1 / gamma**2)
    p0c = xt.ELECTRON_MASS_EV * np.sqrt(gamma**2 - 1)
    spin = dict(spin_x=[.6, 0., .8], spin_y=[0., .6, 0.], spin_z=[.8, .8, .6])
    cavity = xt.Cavity(model='_phase-resolved', integrator=integrator,
                       length=5 * beta * HALF_WAVE, voltage=1e6, frequency=FREQUENCY,
                       phase=1.2, n_cells=5, counter_wave_amplitude=.5,
                       _rf_edge_entry_active=0, _rf_edge_exit_active=0)
    truth = reference(cavity, 'electron', p0c, spin=True, **spin)
    errors = []
    for cells in (16, 32, 64):
        cavity.num_kicks = cells
        p = xt.Particles('electron', p0c=p0c, **LAUNCHES, **spin)
        cavity.track(p)
        assert np.all(p.state == 1)
        kick_error = max(np.max(abs(getattr(p, name) - getattr(truth, name)))
                         for name in ('px', 'py'))
        spin_error = max(np.max(abs(getattr(p, name) - getattr(truth, name)))
                         for name in spin)
        errors.append([kick_error, spin_error])
        xo.assert_allclose(p.spin_x**2 + p.spin_y**2 + p.spin_z**2, 1.,
                           rtol=0, atol=1e-13)
    # Halving the step reduces an order-p error by 2**p, up to
    # higher-order terms and the reference's finite precision.
    errors = np.array(errors)
    assert np.all(errors[:-1] / errors[1:] > 2.**(order - 1))


@pytest.mark.parametrize('model', MODELS)
@allow_kernel_compilation
def test_cavity_rf_model_misalignment(model):
    """A cavity shifted by dx is the reference's field seen from x - dx."""
    length, shift = 5 * HALF_WAVE, 4e-4
    p0c = xt.ELECTRON_MASS_EV * np.sqrt(40.**2 - 1)
    cavity = xt.Cavity(model=model, length=length, voltage=10e6 * length, frequency=FREQUENCY,
                       phase=1.2, counter_wave_amplitude=0., shift_x=shift,
                       num_kicks=160 if model == '_phase-resolved' else 0)
    particles = xt.Particles('electron', p0c=p0c, **LAUNCHES)
    cavity.track(particles)
    truth = reference(cavity, 'electron', p0c, x=np.array(LAUNCHES['x']) - shift)
    truth.x += shift

    s = 10e6 / (cavity.wave_number * p0c)
    position, kick, energy = {'_phase-resolved': (1e-11, 1e-7, 5e-8),
                              '_phase-averaged': (5e-7, s**2 + 1e-5, 1e-5),
                              '_phase-resolved-paraxial': (2e-7, 2 * s**2 + 1e-4, 5e-6)}[model]
    largest_kick = max(np.max(abs(truth.px - LAUNCHES['px'])),
                       np.max(abs(truth.py - LAUNCHES['py'])))
    assert np.all(particles.state == 1)
    xo.assert_allclose(particles.x, truth.x, rtol=0, atol=position)
    xo.assert_allclose(particles.y, truth.y, rtol=0, atol=position)
    xo.assert_allclose(particles.zeta, truth.zeta, rtol=0, atol=position)
    xo.assert_allclose(particles.px, truth.px, rtol=0, atol=kick * largest_kick)
    xo.assert_allclose(particles.py, truth.py, rtol=0, atol=kick * largest_kick)
    xo.assert_allclose(particles.energy, truth.energy, rtol=0, atol=energy * 10e6 * length)


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('amplitude', [0., .5, 1.], ids=['travelling', 'partly reflected',
                                                         'standing'])
@allow_kernel_compilation
def test_cavity_rf_model_open_ends(model, amplitude):
    """With the faces off the field continues past the planes and the particle
    crosses them with its kinetic momentum continuous, which differs from the
    hard-faced orbit; the reduced maps change gauge there, and the averaged one
    undoes its averaging's boundary term. A travelling wave at c kicks little
    without its faces, so the kick errors are relative to the faced kick."""
    length = 5.3 * HALF_WAVE
    p0c = xt.ELECTRON_MASS_EV * np.sqrt(400.**2 - 1)
    cavity = xt.Cavity(model=model, length=length, voltage=20e6 * length, frequency=FREQUENCY,
                       phase=1.2, counter_wave_amplitude=amplitude,
                       num_kicks=170 if model == '_phase-resolved' else 0,
                       _rf_edge_entry_active=0, _rf_edge_exit_active=0)
    particles = xt.Particles('electron', p0c=p0c, **LAUNCHES)
    cavity.track(particles)
    truth = reference(cavity, 'electron', p0c)
    faced = reference(cavity, 'electron', p0c, faces=True)
    assert np.max(abs(faced.px - truth.px)) > 1e-7

    s = 20e6 / (cavity.wave_number * p0c)
    averaged = (5e-7, s**2 + 1e-5, 1e-5) if amplitude == 0. else (1e-6, 3 * s, 2e-5)
    position, kick, energy = {'_phase-resolved': (1e-11, 1e-7, 5e-8),
                              '_phase-averaged': averaged,
                              '_phase-resolved-paraxial': (2e-7, 2 * s**2 + 1e-4, 5e-6)}[model]
    largest_kick = max(np.max(abs(faced.px - LAUNCHES['px'])),
                       np.max(abs(faced.py - LAUNCHES['py'])))
    assert np.all(particles.state == 1)
    xo.assert_allclose(particles.x, truth.x, rtol=0, atol=position)
    xo.assert_allclose(particles.y, truth.y, rtol=0, atol=position)
    xo.assert_allclose(particles.zeta, truth.zeta, rtol=0, atol=position)
    xo.assert_allclose(particles.px, truth.px, rtol=0, atol=kick * largest_kick)
    xo.assert_allclose(particles.py, truth.py, rtol=0, atol=kick * largest_kick)
    xo.assert_allclose(particles.energy, truth.energy, rtol=0, atol=energy * 20e6 * length)


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('phase', [.6, -1.2])
@allow_kernel_compilation
def test_cavity_rf_model_large_energy_change(model, phase):
    """Electrons at gamma 5 changing their energy by up to 10 %: the reduced maps
    read their radial kicks at each step's mean energy, which read at one end
    would miss by (dE/E per step) / 2, a few 1e-3 here."""
    length = 6.4 * HALF_WAVE
    p0c = xt.ELECTRON_MASS_EV * np.sqrt(5.**2 - 1)
    voltage = .5 * xt.ELECTRON_MASS_EV
    cavity = xt.Cavity(model=model, length=length, voltage=voltage, frequency=FREQUENCY,
                       phase=phase, counter_wave_amplitude=0.,
                       num_kicks=205 if model == '_phase-resolved' else 0)
    particles = xt.Particles('electron', p0c=p0c, **LAUNCHES)
    cavity.track(particles)
    truth = reference(cavity, 'electron', p0c)

    position, kick, energy = {'_phase-resolved': (1e-11, 1e-7, 5e-8),
                              '_phase-averaged': (1e-6, 1e-3, 1e-4),
                              '_phase-resolved-paraxial': (1e-6, 1e-3, 1e-4)}[model]
    largest_kick = max(np.max(abs(truth.px - LAUNCHES['px'])),
                       np.max(abs(truth.py - LAUNCHES['py'])))
    assert np.all(particles.state == 1)
    xo.assert_allclose(particles.x, truth.x, rtol=0, atol=position)
    xo.assert_allclose(particles.y, truth.y, rtol=0, atol=position)
    xo.assert_allclose(particles.zeta, truth.zeta, rtol=0, atol=position)
    xo.assert_allclose(particles.px, truth.px, rtol=0, atol=kick * largest_kick)
    xo.assert_allclose(particles.py, truth.py, rtol=0, atol=kick * largest_kick)
    xo.assert_allclose(particles.energy, truth.energy, rtol=0, atol=energy * voltage)


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('amplitude, counter_wave_phase', [(1., 0.), (.5, .7)])
@allow_kernel_compilation
def test_cavity_rf_model_short_cavity_counter_wave_gain(model, amplitude, counter_wave_phase):
    """At 182.5 GeV through 2.7 RF wavelengths the counter wave's direct gain does
    not average away."""
    length, frequency, voltage = 1., 801.58e6, 350e6
    cavity = xt.Cavity(model=model, length=length, voltage=voltage, frequency=frequency,
                       phase=2.6, counter_wave_amplitude=amplitude,
                       counter_wave_phase=counter_wave_phase)
    particles = xt.Particles('electron', p0c=182.5e9)
    cavity.track(particles)
    field = HarmonicField.from_voltage(
        [cavity.wave_number, -cavity.wave_number],
        [1., amplitude * np.exp(-1j * counter_wave_phase)], frequency, length, voltage, 2.6,
        charge=-1.)
    truth = xt.Particles('electron', p0c=182.5e9)
    LorentzIntegrator(length, rf=field, rtol=1e-13, backend='c').track(truth)
    xo.assert_allclose(particles.energy, truth.energy, rtol=0, atol=1e-6 * voltage)


@pytest.mark.parametrize('radial_order', [2, 4, 6, 8])
@allow_kernel_compilation
def test_cavity_phase_resolved_radial_orders(radial_order):
    """Slow protons 1 cm off axis, where the series' orders differ: each order
    follows the reference truncated to the same order."""
    beta = np.sqrt(1 - 1 / 1.3**2)
    length = 5 * beta * HALF_WAVE
    p0c = xt.PROTON_MASS_EV * np.sqrt(1.3**2 - 1)
    launch = dict(x=[1e-2, -8e-3, 5e-3], y=[-5e-3, 1e-2, 0.])
    cavity = xt.Cavity(model='_phase-resolved', length=length, voltage=3e6 * length,
                       frequency=FREQUENCY, phase=1.2, n_cells=5, num_kicks=320,
                       radial_order=radial_order)
    particles = xt.Particles('proton', p0c=p0c, **{**LAUNCHES, **launch})
    cavity.track(particles)
    truth = reference(cavity, 'proton', p0c, **launch)

    largest_kick = max(np.max(abs(truth.px - LAUNCHES['px'])),
                       np.max(abs(truth.py - LAUNCHES['py'])))
    assert np.all(particles.state == 1)
    xo.assert_allclose(particles.x, truth.x, rtol=0, atol=1e-12)
    xo.assert_allclose(particles.y, truth.y, rtol=0, atol=1e-12)
    xo.assert_allclose(particles.zeta, truth.zeta, rtol=0, atol=1e-12)
    xo.assert_allclose(particles.px, truth.px, rtol=0, atol=1e-10 * largest_kick)
    xo.assert_allclose(particles.py, truth.py, rtol=0, atol=1e-10 * largest_kick)
    xo.assert_allclose(particles.energy, truth.energy, rtol=0, atol=1e-10 * 3e6 * length)



@pytest.mark.parametrize('amplitude', [0., 1.], ids=['travelling', 'standing'])
@allow_kernel_compilation
def test_luminal_wave_body_is_independent_of_radial_order(amplitude):
    # For k_z = omega/c, (1 + d_Z^2) P = 0. The radial expansion
    # terminates at its leading term; the hard faces are not part of this limit.
    settings = dict(model='_phase-resolved', length=5 * HALF_WAVE, voltage=3e6,
                    frequency=FREQUENCY, phase=1.2, counter_wave_amplitude=amplitude,
                    num_kicks=128, _rf_edge_entry_active=False, _rf_edge_exit_active=False)
    ends = []
    for order in (2, 4, 6, 8):
        cavity = xt.Cavity(radial_order=order, **settings)
        particles = xt.Particles('electron', gamma0=10.,
                                 **{**LAUNCHES, 'x': [1e-2, -8e-3, 5e-3]},
                                 spin_x=.6, spin_z=.8)
        cavity.track(particles)
        assert np.all(particles.state == 1)
        ends.append(np.array([getattr(particles, name) for name in
                             ('x', 'px', 'y', 'py', 'zeta', 'delta', 'spin_x', 'spin_y', 'spin_z')]))
    for end in ends[1:]:
        np.testing.assert_array_equal(end, ends[0])


@pytest.mark.parametrize('radial_order', [2, 4, 6, 8])
@pytest.mark.parametrize('amplitude', [0., 1.], ids=['travelling', 'standing'])
@pytest.mark.parametrize('species, gamma, gradient', [('proton', 1.3, 3e6),
                                                      ('electron', 20., 10e6)])
@allow_kernel_compilation
def test_cavity_phase_resolved_hard_faces(species, gamma, gradient, amplitude, radial_order):
    """The faces' own effect, the exit through them less the exit with the planes
    open, against the reference's on tilted orbits 1 cm off axis: the slow
    protons' faces carry the r^4 position jump, 4e-7 m, and the electrons' are
    strong enough that a second-order flow of the generator would miss by 1e-8."""
    length = 5 * np.sqrt(1 - 1 / gamma**2) * HALF_WAVE
    launch = dict(x=[1e-2, -8e-3, 5e-3], y=[-5e-3, 1e-2, 0.], px=[2e-3, -1e-3, 0.],
                  py=[-1e-3, 2e-3, 1.5e-3])
    settings = dict(model='_phase-resolved', length=length, voltage=gradient * length,
                    frequency=FREQUENCY, phase=1.2, n_cells=5, num_kicks=640,
                    counter_wave_amplitude=amplitude, radial_order=radial_order)
    hard = xt.Cavity(**settings)
    opened = xt.Cavity(**settings, _rf_edge_entry_active=0, _rf_edge_exit_active=0)
    through_hard = xt.Particles(species, gamma0=gamma, **{**LAUNCHES, **launch})
    p0c = through_hard.p0c[0]
    through_open = through_hard.copy()
    hard.track(through_hard)
    opened.track(through_open)
    truth_hard = reference(hard, species, p0c, **launch)
    truth_open = reference(hard, species, p0c, faces=False, **launch)

    assert np.max(abs(truth_hard.x - truth_open.x)) > 1e-9
    for name in ('x', 'px', 'y', 'py', 'zeta', 'delta'):
        face = getattr(through_hard, name) - getattr(through_open, name)
        face_truth = getattr(truth_hard, name) - getattr(truth_open, name)
        # 1e-9 of the faces' effect, above the round-off of the exits: 1e-15 m,
        # and in delta that of the energy carried through the tracking, 1e-13.
        floor = 1e-13 if name == 'delta' else 1e-15
        xo.assert_allclose(face, face_truth, rtol=0,
                           atol=1e-9 * np.max(abs(face_truth)) + floor)


@for_all_test_contexts
@pytest.mark.parametrize('species, gamma, voltage', [
    ('proton', 1.2, 3e4), ('He4', 1.5, 3e4), ('electron', 3., 3e2), ('positron', 10., 3e3)])
@allow_kernel_compilation
def test_cavity_frozen_synchronous_wave(test_context, species, gamma, voltage):
    """The frozen model's wave moves with the nominal particle: at a gain too
    small to change its speed, it is a travelling wave whose cells keep it
    synchronous with the reference. Its error is the frozen coefficients'
    -delta and the offset's (k r / (beta gamma))^2 / 8."""
    reference_particle = xt.Particles(species, gamma0=gamma)
    p0c = reference_particle.p0c[0]
    length = 5 * reference_particle.beta0[0] * HALF_WAVE
    cavity = xt.Cavity(_context=test_context, model='_phase-resolved-frozen', length=length,
                       voltage=voltage, frequency=FREQUENCY, phase=1.2, counter_wave_amplitude=0.)
    particles = xt.Particles(species, _context=test_context, p0c=p0c, **LAUNCHES)
    cavity.track(particles)
    particles.move(_context=xo.ContextCpu())
    truth = reference(xt.Cavity(model='_phase-resolved', length=length, voltage=voltage,
                                frequency=FREQUENCY, phase=1.2, counter_wave_amplitude=0.,
                                n_cells=5), species, p0c)

    largest_kick = max(np.max(abs(truth.px - LAUNCHES['px'])),
                       np.max(abs(truth.py - LAUNCHES['py'])))
    gain = abs(reference_particle.q0) * voltage
    assert np.all(particles.state == 1)
    xo.assert_allclose(particles.x, truth.x, rtol=0, atol=3e-9)
    xo.assert_allclose(particles.y, truth.y, rtol=0, atol=3e-9)
    xo.assert_allclose(particles.zeta, truth.zeta, rtol=0, atol=3e-8)
    xo.assert_allclose(particles.px, truth.px, rtol=0, atol=5e-3 * largest_kick)
    xo.assert_allclose(particles.py, truth.py, rtol=0, atol=5e-3 * largest_kick)
    xo.assert_allclose(particles.energy, truth.energy, rtol=0, atol=2e-4 * gain)


@pytest.mark.parametrize('gamma', [4000., 40000.])
@pytest.mark.parametrize('half_waves', [2, 15])
@allow_kernel_compilation
def test_cavity_frozen_ultrarelativistic(gamma, half_waves):
    """Where the reference moves at c, the frozen wave is the Cavity's wave at
    c."""
    length = half_waves * HALF_WAVE
    p0c = xt.ELECTRON_MASS_EV * np.sqrt(gamma**2 - 1)
    settings = dict(length=length, voltage=20e6 * length, frequency=FREQUENCY, phase=1.2,
                    counter_wave_amplitude=0.)
    cavity = xt.Cavity(model='_phase-resolved-frozen', **settings)
    particles = xt.Particles('electron', p0c=p0c, **LAUNCHES)
    cavity.track(particles)
    truth = reference(xt.Cavity(model='_phase-resolved', **settings), 'electron', p0c)

    largest_kick = max(np.max(abs(truth.px - LAUNCHES['px'])),
                       np.max(abs(truth.py - LAUNCHES['py'])))
    xo.assert_allclose(particles.x, truth.x, rtol=0, atol=5e-8)
    xo.assert_allclose(particles.y, truth.y, rtol=0, atol=5e-8)
    xo.assert_allclose(particles.zeta, truth.zeta, rtol=0, atol=1e-10)
    xo.assert_allclose(particles.px, truth.px, rtol=0, atol=1e-4 * largest_kick)
    xo.assert_allclose(particles.py, truth.py, rtol=0, atol=1e-4 * largest_kick)
    xo.assert_allclose(particles.energy, truth.energy, rtol=0, atol=1e-6 * 20e6 * length)


@pytest.mark.parametrize('species, gamma, voltage', [('electron', 3., 3e3),
                                                     ('proton', 1.2, 3e5)])
@allow_kernel_compilation
def test_cavity_frozen_outruns_a_constant_speed_wave(species, gamma, voltage):
    """An accelerating reference outruns a wave of constant speed beta0 but not
    the frozen wave: on axis the gains differ by a relative
    cot(phase) k L dE / (6 m c^2 (beta0 gamma0)^3)."""
    reference_particle = xt.Particles(species, gamma0=gamma)
    p0c = reference_particle.p0c[0]
    length = 5 * reference_particle.beta0[0] * HALF_WAVE
    phase = 1.2
    settings = dict(length=length, voltage=voltage, frequency=FREQUENCY, phase=phase,
                    counter_wave_amplitude=0.)
    cavity = xt.Cavity(model='_phase-resolved-frozen', integrator='uniform', num_kicks=200,
                       **settings)
    on_axis = dict(x=[0.], px=[0.], y=[0.], py=[0.], zeta=[0.], delta=[0.])
    particles = xt.Particles(species, p0c=p0c, **on_axis)
    cavity.track(particles)
    truth = reference(xt.Cavity(model='_phase-resolved', n_cells=5, **settings), species, p0c,
                      **on_axis)

    gain = abs(reference_particle.q0) * voltage * np.sin(phase)
    momentum = reference_particle.beta0[0] * reference_particle.gamma0[0]
    outrun = (2 * np.pi * FREQUENCY / clight * length * gain
              / (6 * reference_particle.mass0 * momentum**3 * np.tan(phase)))
    xo.assert_allclose((particles.energy - truth.energy) / gain, outrun, rtol=1e-2, atol=0)


@pytest.mark.parametrize('integrator, num_kicks', [('adaptive', 0), ('uniform', 3),
                                                   ('uniform', 7), ('yoshida-4', 5)])
@pytest.mark.parametrize('voltage', [3e7, -3e7], ids=['accelerating', 'decelerating'])
def test_cavity_frozen_reference_keeps_its_phase(integrator, num_kicks, voltage):
    """On the nominal programme the reference sees the wave's phase at every
    kick, whatever the mesh: it gains V sin(phase) to round-off, and on the
    default mesh it arrives within 1e-4 rad of the exact time,
    zeta = -beta0 L ((p1 - p0) / (E1 - E0) - E0 / p0) in units of m and mc."""
    reference_particle = xt.Particles('proton', gamma0=1.2)
    length = 5 * reference_particle.beta0[0] * HALF_WAVE
    phase = 1.1
    cavity = xt.Cavity(model='_phase-resolved-frozen', length=length, voltage=voltage,
                       frequency=FREQUENCY, phase=phase, counter_wave_amplitude=0.,
                       integrator=integrator, num_kicks=num_kicks)
    particles = reference_particle.copy()
    cavity.track(particles)

    gain = voltage * np.sin(phase)
    xo.assert_allclose(particles.energy - reference_particle.energy0, gain, rtol=2e-13, atol=0)
    if num_kicks == 0:
        e0 = reference_particle.gamma0[0]
        e1 = e0 + gain / reference_particle.mass0
        p0, p1 = np.sqrt(e0**2 - 1), np.sqrt(e1**2 - 1)
        beta0 = reference_particle.beta0[0]
        zeta = -beta0 * length * ((p1 - p0) / (e1 - e0) - e0 / p0)
        k = 2 * np.pi * FREQUENCY / clight
        xo.assert_allclose(particles.zeta, zeta, rtol=0, atol=1e-4 * beta0 / k)
