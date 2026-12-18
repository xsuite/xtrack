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
from scipy.spatial.transform import Rotation

import xtrack as xt
from xobjects.test_helpers import allow_kernel_compilation, for_all_test_contexts
from xtrack._temp.lorentz_reference import HarmonicField, LorentzIntegrator

FREQUENCY = 1.3e9
HALF_WAVE = clight / FREQUENCY / 2
LAUNCHES = dict(x=[1e-3, -2e-3, 5e-4], px=[1e-4, -2e-4, 0.], y=[-1.5e-3, 1e-3, 0.],
                py=[5e-5, 1e-4, 0.], zeta=[1e-3, -2e-3, 0.], delta=[1e-3, -1e-3, 0.])
MODELS = ('_phase-resolved', '_phase-averaged', '_phase-resolved-paraxial')
SPIN_LAUNCH = dict(spin_x=[.6, 0., .8], spin_y=[0., .6, 0.], spin_z=[.8, .8, .6])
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


def assert_orbit_matches_reference(particles, truth, position, kick, energy,
                                   kick_reference=None):
    if kick_reference is None:
        kick_reference = truth
    largest_kick = max(np.max(abs(kick_reference.px - LAUNCHES['px'])),
                       np.max(abs(kick_reference.py - LAUNCHES['py'])))
    assert np.all(particles.state == 1) and np.all(truth.state == 1)
    for name in ('x', 'y', 'zeta'):
        xo.assert_allclose(getattr(particles, name), getattr(truth, name), rtol=0, atol=position)
    for name in ('px', 'py'):
        xo.assert_allclose(getattr(particles, name), getattr(truth, name),
                           rtol=0, atol=kick * largest_kick)
    xo.assert_allclose(particles.energy, truth.energy, rtol=0, atol=energy)


def assert_spin_matches_reference(particles, truth, model, reversed=False):
    assert np.all(particles.state == 1) and np.all(truth.state == 1)
    turn = max(np.max(abs(truth.spin_x - SPIN_LAUNCH['spin_x'])),
               np.max(abs(truth.spin_y - SPIN_LAUNCH['spin_y'])))
    assert turn > 1e-8
    tolerance = {'_phase-resolved': 3e-6, '_phase-averaged': 1e-2,
                 '_phase-resolved-paraxial': 3e-3, '_phase-resolved-frozen': 1e-2}[model] * turn
    # The reduced maps' error is larger for a backward wave alone.
    if reversed and model != '_phase-resolved':
        tolerance *= 3.
    for name in ('spin_x', 'spin_y', 'spin_z'):
        xo.assert_allclose(getattr(particles, name), getattr(truth, name), rtol=0, atol=tolerance)


def test_paraxial_spin_magnus_axial_commutator():
    """Ordered transverse precession gives an axial rotation at second order."""
    gamma = 2.
    ref = xt.Particles('electron', gamma0=gamma)
    beta = ref.beta0[0]
    p = ref.p0c[0] / ref.mass0
    h = np.pi * beta
    k = 2 * np.pi * FREQUENCY / clight
    rf = xt.Cavity(length=h / k, frequency=FREQUENCY, n_cells=1, num_kicks=1,
                   model='_phase-resolved-paraxial', counter_wave_amplitude=0.,
                   _rf_edge_entry_active=False, _rf_edge_exit_active=False)
    line = xt.Line(elements=[rf], particle_ref=ref)
    line.configure_spin(True)
    # Same radius and transverse momentum, with and without angular momentum.
    X = np.repeat([0., .01], 3)
    Y = np.repeat([.01, 0.], 3)
    U = .01
    pz = np.sqrt(p**2 - U**2)
    # At the midpoint the synchronous wave is at the E_z zero crossing.
    zeta = .5 * rf.length * (p / pz - 1.)
    axis = np.tile(np.eye(3), (1, 2))
    strength = .05
    angles = []
    for scale in (1., -1.):
        alpha = scale * strength
        rf.voltage = alpha * ref.mass0 * h
        # Set the body entrance energy to gamma after the open-plane gauge shift.
        phase_in = .5 * np.pi - k * zeta / beta
        phi = -alpha * (X**2 + Y**2) * np.sin(phase_in) / (4 * beta)
        particles = line.build_particles(
            x=X / k, y=Y / k, px=U / p, zeta=zeta,
            ptau=-phi / p, spin_x=axis[0], spin_y=axis[1], spin_z=axis[2])
        line.track(particles)
        assert np.all(particles.state == 1)
        spin = np.array([particles.spin_x, particles.spin_y, particles.spin_z])
        matrices = spin.reshape(3, 2, 3).transpose(1, 0, 2)
        angles.append(Rotation.from_matrix(matrices).as_rotvec()[:, 2])

    # Integrate the cross product of the rates rho (Y, -X - tau U/p)
    # at two ordered points. Averaging the two signs isolates the even term.
    rho = strength * (1 / (gamma + 1) - 1 / gamma) / (2 * beta)
    expected = Y[::3] * U * rho**2 * h**3 / (12 * p)
    np.testing.assert_allclose(.5 * (angles[0] + angles[1]), expected, rtol=0, atol=2e-12)


@for_all_test_contexts
@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('gamma, gradient, half_waves, amplitude, phase, counter_wave_phase, check_spin', [
    pytest.param(4000., 20e6, 5.3, 0., 1.2, 0., True, id='travelling mid-cell'),
    pytest.param(200., 20e6, 15, 1., 1.2, 0., True, id='long standing'),
    pytest.param(20., 5e6, 5, .4, -.3, .7, False, id='strong partly reflected'),
    pytest.param(20., 5e6, 5.3, 1., 1.2, 0., False, id='standing mid-cell')])
@allow_kernel_compilation
def test_cavity_rf_model_orbit_and_spin(test_context, model, gamma, gradient, half_waves, amplitude,
                               phase, counter_wave_phase, check_spin):
    length = half_waves * HALF_WAVE
    p0c = xt.ELECTRON_MASS_EV * np.sqrt(gamma**2 - 1)
    cavity = xt.Cavity(_context=test_context, model=model, length=length,
                       voltage=gradient * length, frequency=FREQUENCY, phase=phase,
                       counter_wave_amplitude=amplitude, counter_wave_phase=counter_wave_phase,
                       num_kicks=int(np.ceil(64 * half_waves)) if model == '_phase-resolved'
                       else 0)
    spin = SPIN_LAUNCH if check_spin else {}
    line = xt.Line(elements={'rf': cavity},
                   particle_ref=xt.Particles('electron', p0c=p0c))
    line.build_tracker(_context=test_context)
    line.configure_spin(bool(spin))
    particles = line.build_particles(**LAUNCHES, **spin)
    line.track(particles)
    particles.move(_context=xo.ContextCpu())
    truth = reference(cavity, 'electron', p0c, spin=bool(spin), **spin)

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
    assert_orbit_matches_reference(particles, truth, position, kick,
                                   energy * gradient * length)
    if spin:
        assert_spin_matches_reference(particles, truth, model)


@pytest.mark.parametrize('model, amplitude, counter_wave_phase', [
    *((model, .4, .7) for model in MODELS),
    ('_phase-resolved', 0., 0.), ('_phase-resolved', 1., 0.)])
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
    assert_orbit_matches_reference(particles, truth, position, kick,
                                   energy * gradient * length)


@pytest.mark.parametrize('model, gamma', [
    *((model, 1.2) for model in MODELS), ('_phase-resolved', 2.)])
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
    assert_orbit_matches_reference(particles, truth, position, kick,
                                   energy * 3e6 * length)


@pytest.mark.parametrize('model, species', [
    ('_phase-resolved', 'positron'), ('_phase-resolved', 'He4'),
    ('_phase-averaged', 'He4'), ('_phase-resolved-paraxial', 'positron')])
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
    assert_orbit_matches_reference(particles, truth, position, kick,
                                   energy * abs(particles.q0) * 10e6 * length)


@pytest.mark.parametrize('model, mass_ratio, charge_ratio', [
    ('_phase-resolved', 2., 1.), ('_phase-resolved', .5, -1.),
    ('_phase-averaged', 2., 1.), ('_phase-resolved-paraxial', .5, -1.)])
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
    assert_orbit_matches_reference(particles, truth, position, kick,
                                   energy * 10e6 * length)


@pytest.mark.parametrize('model, integrator, amplitude, reversed', [
    *((model, 'adaptive', 0., 1) for model in MODELS),
    ('_phase-resolved-frozen', 'adaptive', 0., 0),
    ('_phase-resolved', '_gauss-6', 1., 0),
    ('_phase-resolved', '_gauss-6', 0., 1)])
@allow_kernel_compilation
def test_cavity_rf_model_spin(model, integrator, amplitude, reversed):
    """Electrons at gamma 200 with their own anomaly, the spin against the
    reference's Thomas-BMT spin as a fraction of its turn; reversed, through the
    field read from the exit."""
    length = 15 * HALF_WAVE
    p0c = xt.ELECTRON_MASS_EV * np.sqrt(200.**2 - 1)
    cavity = xt.Cavity(model=model, integrator=integrator, length=length, voltage=20e6 * length, frequency=FREQUENCY,
                       phase=1.2, counter_wave_amplitude=amplitude, _rf_reversed=reversed,
                       num_kicks=960 if model == '_phase-resolved' else 0)
    line = xt.Line(elements={'rf': cavity})
    line.particle_ref = xt.Particles('electron', p0c=p0c)
    line.configure_spin(True)
    particles = xt.Particles('electron', p0c=p0c, **LAUNCHES, **SPIN_LAUNCH)
    line.track(particles)
    truth = reference(cavity, 'electron', p0c, spin=True, **SPIN_LAUNCH)

    assert np.all(particles.state == 1)
    assert_spin_matches_reference(particles, truth, model, reversed=bool(reversed))


@pytest.mark.parametrize('integrator, order, meshes', [
    ('_gauss-4', 4, (16, 32, 64)),
    ('_gauss-6', 6, (16, 32, 64)),
    ('_gauss-8', 8, (8, 16, 32))])
@allow_kernel_compilation
def test_gauss_orbit_and_spin_convergence(integrator, order, meshes):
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
    for cells in meshes:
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
    assert_orbit_matches_reference(particles, truth, position, kick,
                                   energy * 10e6 * length)


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('amplitude', [0., .5], ids=['travelling', 'partly reflected'])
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
    assert_orbit_matches_reference(particles, truth, position, kick,
                                   energy * 20e6 * length, kick_reference=faced)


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
    assert_orbit_matches_reference(particles, truth, position, kick,
                                   energy * voltage)


@pytest.mark.parametrize('model, amplitude, counter_wave_phase', [
    *((model, .5, .7) for model in MODELS), ('_phase-averaged', 1., 0.)])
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


def test_phase_averaged_resolves_the_direct_gain_in_one_cell():
    frequency, voltage, phase = 1e9, 1e6, 1.2
    # The counter wave slips by 33*pi at the calibration speed.
    length = 8.25 * clight / frequency
    cavity = xt.Cavity(model='_phase-averaged', length=length, frequency=frequency,
                       voltage=voltage, phase=phase, num_kicks=1)
    particles = xt.Particles('electron', gamma0=1e6)
    initial_ptau = particles.ptau[0]
    cavity.track(particles)
    gain = (particles.ptau[0] - initial_ptau) * particles.p0c[0]
    np.testing.assert_allclose(gain, voltage * np.sin(phase), rtol=1e-9)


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


@pytest.mark.parametrize('species, gamma, gradient, amplitude, radial_order', [
    ('proton', 1.3, 3e6, 1., 2),
    ('proton', 1.3, 3e6, 1., 4),
    ('proton', 1.3, 3e6, 1., 6),
    ('proton', 1.3, 3e6, 1., 8),
    ('electron', 20., 10e6, 0., 8)])
@allow_kernel_compilation
def test_cavity_phase_resolved_hard_faces(species, gamma, gradient, amplitude, radial_order):
    """The hard-face contribution (hard minus open map) agrees with the
    Lorentz reference for tilted orbits and each radial expansion order."""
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


@pytest.mark.parametrize('gamma, half_waves', [(4000., 15), (40000., 2)])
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


@pytest.mark.parametrize('integrator, num_kicks, voltage', [
    ('adaptive', 0, 3e7), ('adaptive', 0, -3e7),
    ('uniform', 7, 3e7), ('yoshida-4', 5, -3e7)])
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
