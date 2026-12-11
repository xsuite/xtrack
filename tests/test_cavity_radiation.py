# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #
"""The RF models radiate the coherent Lorentz-force power, with the local
synchrotron spectrum for the transverse force and deterministic longitudinal loss."""
import pathlib

import numpy as np
import pytest
import xobjects as xo
from xobjects.test_helpers import for_all_test_contexts, skip_if_forbid_compile
from scipy.constants import alpha, c as clight
from xobjects.test_helpers import allow_kernel_compilation

import xtrack as xt
from xtrack._temp.lorentz_reference import HarmonicField, LorentzIntegrator, StaticField

MODELS = ('longitudinal-kick', '_phase-resolved', '_phase-averaged',
          '_phase-resolved-paraxial', '_phase-resolved-frozen')
P0C, LENGTH, K1, X, Y = 45.6e9, 2., .1, 3e-3, -1e-3
QUADRUPOLE = dict(length=LENGTH, frequency=400e6, knl=[0., K1 * LENGTH], num_kicks=24,
                  counter_wave_amplitude=0., edge_entry_active=0, edge_exit_active=0)
R_E = 2.8179403262e-15
TEST_DATA = pathlib.Path(__file__).parent.joinpath('../test_data').absolute()


def tracked(model, radiation, n=1, slices=0, voltage=0.):
    line = xt.Line(elements={'rf': xt.MagnetOverlappedCavity(model=model, voltage=voltage,
                                                             **QUADRUPOLE)})
    line.particle_ref = xt.Particles(p0c=P0C, mass0=xt.ELECTRON_MASS_EV)
    if slices:
        line.slice_thick_elements([xt.Strategy(xt.Teapot(slices, mode='thick'))])
    line.build_tracker()
    line.configure_radiation(model=radiation)
    particles = xt.Particles(p0c=P0C, mass0=xt.ELECTRON_MASS_EV, x=np.full(n, X),
                             y=np.full(n, Y))
    if radiation != 'mean':
        particles._init_random_number_generator(seeds=np.arange(n) + 7)
    line.track(particles)
    assert np.all(particles.state == 1)
    return particles


@pytest.mark.parametrize('model', MODELS)
def test_mean_radiation_follows_the_quadrupole_orbit(model):
    """dE/E = (2/3) r_e gamma^3 k1^2 int (x^2 + y^2) ds along the focusing orbit."""
    gamma = P0C / xt.ELECTRON_MASS_EV
    root = np.sqrt(K1)
    along = .5 * (LENGTH + np.sin(2 * root * LENGTH) / (2 * root))
    across = .5 * (LENGTH + np.sinh(2 * root * LENGTH) / (2 * root))
    expected = -2 / 3 * R_E * gamma**3 * K1**2 * (X**2 * along + Y**2 * across)
    np.testing.assert_allclose(tracked(model, 'mean').delta[0], expected, rtol=1e-3)


@pytest.mark.parametrize('model', MODELS[2:])
@pytest.mark.parametrize('advance', [np.pi, .8 * np.pi])
@pytest.mark.parametrize('voltage', [0., 1e-3, 1000.])
def test_reduced_radiation_resolves_the_static_phase_advance(model, advance, voltage):
    k1, x, p0c = 100., 1e-3, 10e9
    length = advance / np.sqrt(k1)
    # The normal quadrupole's focusing orbit is x=x0 cos(s sqrt(k1)).
    # Integrate its Lienard power, neglecting the small RF and radiation recoil
    # perturbations of the orbit (V/E < 1e-7, U/E < 3e-5).
    gamma = np.hypot(1., p0c / xt.ELECTRON_MASS_EV)
    beta = p0c / (gamma * xt.ELECTRON_MASS_EV)
    integral = .5 * x * x * (length + np.sin(2 * advance) / (2 * np.sqrt(k1)))
    expected = 2. / 3. * R_E * gamma**4 * beta**3 * k1**2 * integral * xt.ELECTRON_MASS_EV
    line = xt.Line(elements=[xt.MagnetOverlappedCavity(
        length=length, frequency=100e6, voltage=voltage, phase=1.2,
        counter_wave_amplitude=0., model=model, knl=[0., k1 * length])],
        particle_ref=xt.Particles('electron', p0c=p0c))
    line.build_tracker()
    line.configure_radiation(model='mean')
    particle = line.build_particles(x=x)
    line.track(particle, turn_by_turn_monitor='ONE_TURN_EBE')
    assert particle.state[0] == 1
    loss = line.record_last_track.cumulative_radiated_energy[0, -1]
    np.testing.assert_allclose(loss, expected, rtol=1e-3)


@pytest.mark.parametrize('radiation', ['quantum', 'quantum-kick'])
@pytest.mark.parametrize('model', MODELS[1:])
def test_quantum_radiation_matches_the_magnet_body(model, radiation):
    n = 20000
    reference, particles = (tracked(m, radiation, n).delta for m in ('longitudinal-kick', model))
    error = np.hypot(reference.std(), particles.std()) / np.sqrt(n)
    assert abs(particles.mean() - reference.mean()) < 5 * error
    np.testing.assert_allclose(particles.std(), reference.std(), rtol=.05)


@pytest.mark.parametrize('model', MODELS[1:])
def test_slices_radiate_as_the_whole(model):
    whole, sliced = (tracked(model, 'mean', slices=n, voltage=1e6).delta[0] for n in (0, 3))
    np.testing.assert_allclose(sliced, whole, rtol=0, atol=1e-15)


@pytest.mark.parametrize('model', MODELS)
def test_weak_static_fields_lose_their_mean_energy(model):
    """Under 1e-4 T only the photons are cut, as in the magnets: the sextupole's
    field B rho k2 r^2 / 2 is 8e-5 T here."""
    k2l = .2
    line = xt.Line(elements={'rf': xt.MagnetOverlappedCavity(
        model=model, voltage=0., **{**QUADRUPOLE, 'knl': [0., 0., k2l]})})
    line.particle_ref = xt.Particles(p0c=P0C, mass0=xt.ELECTRON_MASS_EV)
    line.build_tracker()
    line.configure_radiation(model='mean')
    particles = line.build_particles(x=X, y=Y)
    line.track(particles)
    gamma = P0C / xt.ELECTRON_MASS_EV
    curvature = k2l / LENGTH / 2 * (X**2 + Y**2)
    expected = -2 / 3 * R_E * gamma**3 * curvature**2 * LENGTH
    np.testing.assert_allclose(particles.delta[0], expected, rtol=1e-2)


@pytest.mark.parametrize('radiation', ['quantum', 'quantum-kick'])
@pytest.mark.parametrize('voltage', [0., 1.])
def test_quantum_radiation_uses_magnet_field_cutoff(radiation, voltage):
    """The photon models use the magnets' weak-field cutoff, not the mean model."""
    length, field, p0c = 2., 8e-5, 20e9
    knl = field * clight / p0c * length
    cavity = xt.MagnetOverlappedCavity(length=length, knl=[knl],
        model='_phase-resolved', voltage=voltage, frequency=1e9, num_kicks=4,
        edge_entry_active=False, edge_exit_active=False)
    line = xt.Line(elements=[cavity], particle_ref=xt.Particles('electron', p0c=p0c))
    line.build_tracker()
    n = 20000
    p = line.build_particles(x=np.zeros(n))
    reference = p.copy()
    line.track(reference)
    p._init_random_number_generator(seeds=np.arange(n) + 17)
    line.configure_radiation(model=radiation)
    line.track(p)
    assert np.all(p.state == 1) and np.all(reference.state == 1)
    np.testing.assert_allclose(p.delta, reference.delta, rtol=0, atol=1e-14)


@pytest.mark.parametrize('model', MODELS[1:])
def test_cutoff_is_applied_to_physical_cells(model):
    # The total field crosses the cutoff during the RF cycle. Negative
    # composition stages must not produce negative photon populations.
    p0c, length, field = 20e9, .05, 1e-4
    rf = xt.MagnetOverlappedCavity(model=model, length=length, voltage=1e4,
        frequency=FREQUENCY, counter_wave_amplitude=0. if model == MODELS[-1] else 1.,
        knl=[field * clight / p0c * length], num_kicks=64, integrator='yoshida-6',
        edge_entry_active=False, edge_exit_active=False)
    rf.radiation_flag = 2
    particles = xt.Particles('electron', p0c=p0c, x=np.full(16, .001),
        zeta=np.arange(16) * clight / (16 * FREQUENCY))
    particles._init_random_number_generator(seeds=np.arange(16) + 11)
    rf.track(particles)
    assert np.all(particles.state == 1)


def test_signed_composition_radiation_near_force_zero():
    # A deliberately coarse signed Gauss composition crosses transverse-force
    # zeros. Its signed integral is not necessarily positive at every phase.
    length, voltage, p0c, x = .155, 1e5, 20e9, .001
    frequency, k = FREQUENCY, K
    zeta = np.arange(32) * clight / (32 * frequency)
    p = xt.Particles('electron', p0c=p0c, x=np.full(len(zeta), x), zeta=zeta)
    beta, gamma = p.beta0[0], p.gamma0[0]
    waves = HarmonicField.from_voltage([k, -k], [.5, .5], frequency,
        length, voltage, 0., 1., charge=p.q0)
    delay = k * length / 2 * (1 / beta - 1)
    waves = HarmonicField(waves.wave_numbers, waves.amplitudes * np.exp(-1j * delay),
                          waves.frequency)
    fields = LorentzIntegrator(length, rf=waves, order=6, faces=False)
    a = 1. / (2. - 2.**.2)
    weights = [a, 1. - 2. * a, a]
    expected = np.zeros(len(zeta))
    left = -length / 2
    for w in weights:
        for node in (.5 - np.sqrt(3)/6, .5 + np.sqrt(3)/6):
            z = left + w * length * node
            electric, magnetic = fields._fields(p.x, p.y, z, (z-zeta)/beta, False)
            # Over this short, weak cavity the change in orbit is negligible.
            force = electric + np.cross([0., 0., beta], magnetic.T).T
            expected += (2/3 * R_E / p.mass0 / beta * .5*w*length
                         * (gamma**2 * np.sum(force[:2]**2, axis=0) + force[2]**2))
        left += w * length
    assert expected.min() < 0. < expected.max()
    line = xt.Line(elements=[xt.Cavity(model='_phase-resolved', length=length,
        voltage=voltage, frequency=frequency, phase=0., counter_wave_amplitude=1.,
        num_kicks=1, integrator='yoshida-6', _rf_edge_entry_active=False,
        _rf_edge_exit_active=False)], particle_ref=xt.Particles('electron', p0c=p0c))
    line.build_tracker()
    for radiation in ('mean', 'quantum', 'quantum-kick'):
        line.configure_radiation(model=radiation)
        q = p.copy()
        q._init_random_number_generator(seeds=np.arange(len(zeta)) + 17)
        line.track(q, turn_by_turn_monitor='ONE_TURN_EBE')
        assert np.all(q.state == 1)
        if radiation == 'mean':
            measured = line.record_last_track.cumulative_radiated_energy[:, -1]
            np.testing.assert_allclose(measured, np.maximum(expected, 0.), rtol=1e-3)


@pytest.mark.parametrize('integrator', ['yoshida-6', 'yoshida-8'])
def test_signed_composition_radiation_in_static_fields(integrator):
    # A purely magnetic force is perpendicular to the velocity. Roundoff in
    # the signed quadrature of its zero longitudinal power is not a loss.
    line = xt.Line(elements=[xt.MagnetOverlappedCavity(
        model='_phase-resolved', length=1., frequency=1e9, knl=[0., 1.],
        num_kicks=64, integrator=integrator, edge_entry_active=False,
        edge_exit_active=False)], particle_ref=xt.Particles('electron', p0c=20e9))
    line.build_tracker()
    for radiation in ('mean', 'quantum', 'quantum-kick'):
        line.configure_radiation(model=radiation)
        p = line.build_particles(x=.0001, px=.0005)
        p._init_random_number_generator(seeds=[7])
        line.track(p)
        assert p.state[0] == 1
        if radiation == 'mean':
            assert p.delta[0] < 0.


@pytest.mark.parametrize('model', MODELS[1:])
def test_sub_ulp_static_radiation_recoil(model):
    # Each kick is below the resolution of gamma, but their sum is not.
    length, curvature, n = .3, 1.5e-6, 4096
    line = xt.Line(elements=[xt.MagnetOverlappedCavity(
        model=model, length=length, voltage=0., frequency=1e9,
        knl=[curvature * length], num_kicks=n, counter_wave_amplitude=0.)])
    line.particle_ref = xt.Particles('electron', p0c=20e9)
    line.build_tracker()
    reference = line.build_particles()
    line.track(reference)
    assert reference.state[0] == 1
    line.configure_radiation(model='mean')
    p = line.build_particles()
    line.track(p, turn_by_turn_monitor='ONE_TURN_EBE')
    assert p.state[0] == 1
    beta, gamma = p.beta0[0], p.gamma0[0]
    expected = 2. / 3. * R_E * beta**3 * gamma**4 * curvature**2 * length * p.mass0
    np.testing.assert_allclose(line.record_last_track.cumulative_radiated_energy[0, -1],
                               expected, rtol=1e-6)
    np.testing.assert_allclose(beta * p.p0c[0] * (reference.delta[0] - p.delta[0]),
                               expected, rtol=.01)


def test_sub_ulp_static_radiation_recoil_through_slices():
    length, curvature, n = .3, 4e-7, 128
    for slices in (0, n):
        line = xt.Line(elements=[xt.MagnetOverlappedCavity(model='_phase-resolved',
            length=length, voltage=0., frequency=1e9, knl=[curvature * length],
            num_kicks=n, counter_wave_amplitude=0.)])
        line.particle_ref = xt.Particles('electron', p0c=20e9)
        if slices:
            line.slice_thick_elements([xt.Strategy(xt.Uniform(slices, mode='thick'))])
        line.build_tracker()
        reference = line.build_particles()
        line.track(reference)
        assert reference.state[0] == 1
        line.configure_radiation(model='mean')
        p = line.build_particles()
        line.track(p)
        assert p.state[0] == 1
        beta, gamma = p.beta0[0], p.gamma0[0]
        expected = 2. / 3. * R_E * beta**3 * gamma**4 * curvature**2 * length * p.mass0
        # Every slice's entire loss is below half an ULP of the absolute energy.
        assert expected / n < .5 * np.spacing(p.energy[0])
        np.testing.assert_allclose(beta * p.p0c[0] * (reference.delta[0] - p.delta[0]),
                                   expected, rtol=.01)
        np.testing.assert_allclose(p.p0c[0] * (reference.ptau[0] - p.ptau[0]),
                                   expected, rtol=.01)


def test_zero_rf_radiation_has_no_recoil():
    for slices in (0, 8):
        line = xt.Line(elements=[xt.Cavity(model='_phase-resolved', length=.3,
            voltage=0., frequency=1e9, num_kicks=64)])
        line.particle_ref = xt.Particles('electron', p0c=20e9)
        if slices:
            line.slice_thick_elements([xt.Strategy(xt.Uniform(slices, mode='thick'))])
        line.build_tracker()
        launch = line.build_particles(x=.001, px=1e-4, delta=[0., 1e-15, -1e-15, .001])
        reference, p = launch.copy(), launch.copy()
        line.track(reference)
        line.configure_radiation(model='mean')
        line.track(p)
        assert np.all(reference.state == 1) and np.all(p.state == 1)
        np.testing.assert_allclose(p.delta, launch.delta, rtol=0., atol=2e-16)
        np.testing.assert_allclose(p.delta, reference.delta, rtol=0., atol=3e-16)
        np.testing.assert_allclose(p.x, reference.x, rtol=0., atol=1e-14)
        np.testing.assert_allclose(p.zeta, reference.zeta, rtol=0., atol=1e-14)


@pytest.mark.parametrize('model', MODELS[1:])
@pytest.mark.parametrize('method', ['kick', 'scale'])
def test_rf_reference_radiation_replays_each_cell(model, method):
    if method == 'scale':
        skip_if_forbid_compile()
    for slices in (0, 2):
        line = xt.Line(elements={'rf': xt.Cavity(length=.3, voltage=1e7,
            phase=np.pi/2, frequency=1e9, model=model, num_kicks=64,
            counter_wave_amplitude=0. if model == '_phase-resolved-frozen' else 1.)},
            particle_ref=xt.Particles('electron', p0c=20e9))
        if slices:
            line.slice_thick_elements([xt.Strategy(xt.Uniform(slices, mode='thick'))])
        line.build_tracker()
        line.configure_radiation(model='mean')
        if method == 'kick':
            line.tracker.track_flags.XS_FLAG_SR_KICK_SAME_AS_FIRST = True
        else:
            line.config.XTRACK_SYNRAD_SCALE_SAME_AS_FIRST = True
        particles = line.build_particles(x=[.002, .002], px=.0001)
        line.track(particles, turn_by_turn_monitor='ONE_TURN_EBE')
        assert np.all(particles.state == 1)
        energy = line.record_last_track.cumulative_radiated_energy
        assert energy[0, -1] > 0.
        assert np.isnan(energy[1, -1])
        np.testing.assert_array_equal(particles.cumulative_radiated_energy, 0.)
        for name in ('x', 'px', 'y', 'py', 'zeta', 'delta', 'ptau', 's'):
            value = getattr(particles, name)
            np.testing.assert_allclose(value[1], value[0], rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize('case', ['reference_lost', 'different_mesh'])
def test_rf_reference_replay_requires_valid_reference_and_common_mesh(case):
    if case == 'reference_lost':
        params = dict(pdg_id_0='electron', p0c=20e9, x=[.002, .002], px=[2., 0.])
        settings = dict(voltage=1e7, num_kicks=64)
    else:
        params = dict(pdg_id_0='proton', p0c=[1e9, 1e7], x=[.002, .002])
        settings = dict(voltage=1000., num_kicks=0)
    line = xt.Line(elements=[xt.Cavity(length=.3, frequency=1e9, phase=.3,
        model='_phase-resolved', **settings)], particle_ref=xt.Particles(
            pdg_id_0=params['pdg_id_0'], p0c=np.atleast_1d(params['p0c'])[0]))
    line.build_tracker()
    line.configure_radiation(model='mean')
    for replay in (False, True):
        line.tracker.track_flags.XS_FLAG_SR_KICK_SAME_AS_FIRST = replay
        particles = xt.Particles(**params)
        line.track(particles)
        states = particles.state[np.argsort(particles.particle_id)]
        assert (states[0] < 0) == (case == 'reference_lost')
        assert states[1] == (-61 if replay else 1)


@for_all_test_contexts
def test_rf_twiss_reference_replay_requires_serial_cpu(test_context):
    if isinstance(test_context, xo.ContextCpu) and not test_context.openmp_enabled:
        pytest.skip('Serial CPU is supported')
    line = xt.Line(elements=[xt.Cavity(length=.3, frequency=1e9, voltage=1e7,
        phase=np.pi/2, model='_phase-resolved', num_kicks=64)],
        particle_ref=xt.Particles('electron', p0c=20e9))
    line.build_tracker(_context=test_context)
    line.configure_radiation(model='mean')
    with pytest.raises(AssertionError, match='Twiss with radiation computation'):
        line.twiss(radiation_method='kick_as_co')


@pytest.mark.parametrize('model', MODELS)
def test_kick_as_first_particle_gives_every_particle_the_first_ones_kick(model):
    """The RF models replay each cell's kick, whatever the other particles' orbits."""
    deltas = {}
    for name in ('longitudinal-kick', model):
        line = xt.Line(elements={'rf': xt.MagnetOverlappedCavity(model=name, **QUADRUPOLE)})
        line.particle_ref = xt.Particles(p0c=P0C, mass0=xt.ELECTRON_MASS_EV)
        line.build_tracker()
        line.configure_radiation(model='mean')
        line.tracker.track_flags.XS_FLAG_SR_KICK_SAME_AS_FIRST = True
        particles = line.build_particles(x=[X, 2 * X, -3 * X])
        line.track(particles)
        deltas[name] = particles.delta.copy()
    assert deltas[model][1] < 0.
    np.testing.assert_allclose(deltas[model][2], deltas[model][1], rtol=1e-12)
    if model != 'longitudinal-kick':
        np.testing.assert_allclose(deltas[model], deltas[model][0], rtol=1e-12)
        np.testing.assert_allclose(deltas[model][0], deltas['longitudinal-kick'][0], rtol=1e-3)


@pytest.mark.parametrize('model', MODELS)
def test_delta_taper_scales_the_multipoles_as_in_the_magnets(model):
    """Under radiation, the multipoles tapered by 1 + delta_taper; the solenoid not."""
    ends = []
    for taper, scale in ((1e-3, 1.), (0., 1. + 1e-3)):
        rf = xt.MagnetOverlappedCavity(model=model, voltage=1e6, delta_taper=taper,
                                       **{**QUADRUPOLE, 'knl': [0., K1 * LENGTH * scale]})
        line = xt.Line(elements={'rf': rf})
        line.particle_ref = xt.Particles(p0c=P0C, mass0=xt.ELECTRON_MASS_EV)
        line.build_tracker()
        line.configure_radiation(model='mean')
        particles = line.build_particles(x=X, y=Y)
        line.track(particles)
        ends.append([particles.x[0], particles.px[0], particles.y[0], particles.py[0],
                     particles.delta[0]])
    np.testing.assert_allclose(ends[0], ends[1], rtol=1e-13, atol=1e-20)


def test_radiation_is_off_until_configured_and_absent_from_the_longitudinal_maps():
    """The longitudinal maps of Cavity radiate nothing, as before."""
    cavity = xt.MagnetOverlappedCavity(model='_phase-resolved', **QUADRUPOLE)
    line = xt.Line(elements={'rf': cavity})
    line.particle_ref = xt.Particles(p0c=P0C, mass0=xt.ELECTRON_MASS_EV)
    particles = line.build_particles(x=X)
    line.track(particles)
    assert particles.delta[0] == 0.
    line.configure_radiation(model='mean')
    assert cavity.radiation_flag == 1
    ends = []
    for radiation in (None, 'mean'):
        line = xt.Line(elements={'rf': xt.Cavity(length=LENGTH, voltage=1e7, frequency=400e6,
                                                 phase=np.pi/6)})
        line.particle_ref = xt.Particles(p0c=P0C, mass0=xt.ELECTRON_MASS_EV)
        line.build_tracker()
        line.configure_radiation(model=radiation)
        particles = line.build_particles(x=X, px=1e-5, zeta=1e-3)
        line.track(particles)
        ends.append([particles.x[0], particles.px[0], particles.zeta[0], particles.delta[0]])
    assert ends[1] == ends[0]


GAMMA, FREQUENCY, GRADIENT = 2e4, 1.3e9, 30e6
CELLS = 9 * clight / FREQUENCY / 2
K = 2 * np.pi * FREQUENCY / clight
STANDING = dict(length=CELLS, voltage=GRADIENT * CELLS, frequency=FREQUENCY, phase=1.2)


@pytest.mark.parametrize('phase', [0., np.pi / 2])
def test_frozen_field_radiates_the_synchronous_wave(phase):
    # The programmed on-axis force is constant along the cavity. A small mass
    # makes its longitudinal Lienard loss resolvable in double precision.
    mass, length, n = 1e-6, 1., 1024
    voltage = .01 * mass
    line = xt.Line(elements=[xt.Cavity(
        model='_phase-resolved-frozen', length=length, voltage=voltage,
        frequency=FREQUENCY, phase=phase, counter_wave_amplitude=0., num_kicks=n)])
    line.particle_ref = xt.Particles(p0c=.75 * mass, mass0=mass)
    line.build_tracker()
    line.configure_radiation(model='mean')
    particles = line.build_particles()
    line.track(particles, turn_by_turn_monitor='ONE_TURN_EBE')
    assert particles.state[0] == 1
    gain = voltage / mass * np.sin(phase)
    r0 = R_E * xt.ELECTRON_MASS_EV / mass
    # Integral of 1/beta along the nominal constant-gradient orbit.
    invbeta = (np.sqrt((1.25 + gain)**2 - 1.) - .75) / gain if gain else 1. / .6
    expected = 2. / 3. * r0 * gain**2 / length * invbeta * mass
    np.testing.assert_allclose(line.record_last_track.cumulative_radiated_energy[0, -1],
                               expected, rtol=2e-5, atol=1e-24)


def test_frozen_field_radiation_along_off_axis_orbit():
    from scipy.integrate import solve_ivp

    mass, length, v, n = 1e-6, .5, .03, 1024
    line = xt.Line(elements=[xt.Cavity(
        model='_phase-resolved-frozen', length=length, voltage=v * mass,
        frequency=FREQUENCY, phase=0., counter_wave_amplitude=0., num_kicks=n)])
    line.particle_ref = xt.Particles(p0c=.75 * mass, mass0=mass)
    line.build_tracker()
    line.configure_radiation(model='mean')
    particles = line.build_particles(x=.01, y=-.005, px=.001, py=.001, zeta=.001)
    line.track(particles, turn_by_turn_monitor='ONE_TURN_EBE')
    assert particles.state[0] == 1

    # At zero reference gain the synchronous wave has a constant carrier 1/beta0.
    # Independently integrate the frozen drift/kick ODE and the Lienard power.
    p0, beta0 = .75, .6
    r0 = R_E * xt.ELECTRON_MASS_EV / mass
    x, y, delay = .01, -.005, -.001 / beta0
    psi = K * delay - np.pi
    face_kick = v * np.sin(psi) / (2 * length * beta0)
    face_energy = -K * v * (x*x + y*y) * np.cos(psi) / (4 * length * beta0)
    start = [x, y, delay, .001*p0 + face_kick*x, .001*p0 + face_kick*y,
             1.25 + face_energy, 0.]

    def flow(s, state):
        x, y, delay, px, py, h, loss = state
        ps = np.sqrt(h*h - 1. - px*px - py*py)
        beta = np.array([px, py, ps]) / h
        direction = np.array([px, py, ps]) / np.sqrt(h*h - 1.)
        psi = K * delay - np.pi
        ez = -v/length * (1. + K*K*(x*x + y*y)/(4*p0*p0)) * np.sin(psi)
        radial = v/length * K * np.cos(psi) / 2
        electric = np.array([-x*radial/beta0, -y*radial/beta0, ez])
        magnetic = np.array([y*radial, -x*radial, 0.])
        force = electric + np.cross(beta, magnetic)
        along = direction @ force
        transverse = force - along * direction
        power = h*h * (transverse @ transverse) + along*along
        return [px/ps, py/ps, h/ps - 1./beta0, -x*radial/p0**2,
                -y*radial/p0**2, ez, 2./3.*r0*power/beta[2]]

    reference = solve_ivp(flow, (0., length), start, method='DOP853',
                          rtol=1e-12, atol=1e-15)
    assert reference.success
    expected = reference.y[-1, -1] * mass
    np.testing.assert_allclose(line.record_last_track.cumulative_radiated_energy[0, -1],
                               expected, rtol=2e-5, atol=0.)


@pytest.mark.parametrize('radiation', ['quantum', 'quantum-kick'])
def test_frozen_on_axis_radiates_deterministically(radiation):
    # A longitudinal force loses energy but emits no transverse photons.
    mass = 1e-6
    line = xt.Line(elements=[xt.Cavity(
        model='_phase-resolved-frozen', length=1., voltage=.01 * mass,
        frequency=FREQUENCY, phase=np.pi / 2, counter_wave_amplitude=0., num_kicks=64)],
        particle_ref=xt.Particles(p0c=.75 * mass, mass0=mass))
    line.build_tracker()
    line.configure_radiation(model='mean')
    reference = line.build_particles()
    line.track(reference, turn_by_turn_monitor='ONE_TURN_EBE')
    assert line.record_last_track.cumulative_radiated_energy[0, -1] > 0.
    line.configure_radiation(model=radiation)
    record = line.start_internal_logging_for_elements_of_type(xt.Cavity, capacity=1024)
    p = line.build_particles()
    p._init_random_number_generator(seeds=[11])
    line.track(p)
    assert p.state[0] == reference.state[0] == 1
    np.testing.assert_array_equal(p.energy, reference.energy)
    assert record._index.num_recorded == 0


def rf_loss(element, radiation, x, n=1):
    """Physical energy radiated [eV] per particle."""
    line = xt.Line(elements={'rf': element})
    line.particle_ref = xt.Particles(p0c=xt.ELECTRON_MASS_EV * np.sqrt(GAMMA**2 - 1),
                                     mass0=xt.ELECTRON_MASS_EV)
    line.build_tracker()
    particles = line.build_particles(x=np.full(n, x), y=np.full(n, -x / 2))
    if radiation != 'mean':
        particles._init_random_number_generator(seeds=np.arange(n) + 11)
    line.configure_radiation(model=radiation)
    line.track(particles, turn_by_turn_monitor='ONE_TURN_EBE')
    assert np.all(particles.state == 1)
    return line.record_last_track.cumulative_radiated_energy[:, -1].copy()


@pytest.mark.parametrize('model, integrator', [
    ('_phase-resolved', 'adaptive'), ('_phase-resolved', '_gauss-6'),
    ('_phase-averaged', 'adaptive'), ('_phase-resolved-paraxial', 'adaptive')])
@allow_kernel_compilation
def test_rf_field_radiates_the_lienard_power_of_the_orbit(model, integrator):
    """Against (2/3) r_e gamma^2 [(E + v x B)^2 - (beta.E)^2] / (m c^2) along the
    Lorentz orbit through the exact field, whose hard faces do not radiate."""
    p0c = xt.ELECTRON_MASS_EV * np.sqrt(GAMMA**2 - 1)
    truth = xt.Particles(p0c=p0c, mass0=xt.ELECTRON_MASS_EV, x=1e-3, y=-5e-4)
    waves = HarmonicField.from_voltage([K, -K], [.5, .5], FREQUENCY, CELLS, STANDING['voltage'],
                                       STANDING['phase'], 1., charge=truth.q0)
    delay = waves.k * CELLS / 2 * (1 / truth.beta0[0] - 1)
    waves = HarmonicField(waves.wave_numbers, waves.amplitudes * np.exp(-1j * delay),
                          waves.frequency)
    reference = LorentzIntegrator(CELLS, rf=waves, order=None, faces=True, radiation=True,
                                  rtol=1e-12, backend='c')
    reference.track(truth)
    cavity = xt.Cavity(model=model, integrator=integrator, counter_wave_amplitude=1., **STANDING)
    np.testing.assert_allclose(rf_loss(cavity, 'mean', 1e-3)[0],
                               reference.radiated_energy[0], rtol=1e-3)


@pytest.mark.parametrize('voltage', [1e5, 1e6])
def test_weak_rf_mean_radiation_is_resolved_under_refinement(voltage):
    # Compare the physical energy loss to the independent Lorentz integral,
    # including cells where the loss is smaller than one ULP of the energy.
    length, frequency, phase = .3, 1e9, np.pi / 2
    k = 2 * np.pi * frequency / clight
    truth = xt.Particles('electron', p0c=20e9, x=.001)
    field = HarmonicField.from_voltage([k, -k], [1., 1.], frequency, length,
                                      voltage, phase, 1., charge=truth.q0)
    delay = k * length / 2 * (1. / truth.beta0[0] - 1.)
    field = HarmonicField(field.wave_numbers, field.amplitudes * np.exp(-1j * delay),
                          field.frequency)
    reference = LorentzIntegrator(length, rf=field, order=6, faces=True, radiation=True,
                                  rtol=1e-12, backend='python')
    reference.track(truth)
    for n in (64, 16384):
        line = xt.Line(elements=[xt.Cavity(model='_phase-resolved', length=length,
            voltage=voltage, frequency=frequency, phase=phase, counter_wave_amplitude=1.,
            num_kicks=n)], particle_ref=xt.Particles('electron', p0c=20e9))
        line.build_tracker()
        no_radiation = line.build_particles(x=.001)
        line.track(no_radiation)
        assert no_radiation.state[0] == 1
        line.configure_radiation(model='mean')
        p = line.build_particles(x=.001)
        line.track(p, turn_by_turn_monitor='ONE_TURN_EBE')
        assert p.state[0] == 1
        np.testing.assert_allclose(line.record_last_track.cumulative_radiated_energy[0, -1],
                                   reference.radiated_energy[0], rtol=1e-4)
        # The absolute particle energy, unlike the cumulative loss, resolves these losses
        # only to a few ULPs at 20 GeV.
        np.testing.assert_allclose(no_radiation.energy[0] - p.energy[0],
                                   reference.radiated_energy[0], rtol=0.,
                                   atol=3 * np.spacing(p.energy[0]))


@pytest.mark.parametrize('element', [
    'backward harmonic', '_phase-resolved', '_phase-averaged', '_phase-resolved-paraxial',
    'reversed _phase-resolved', 'reversed _phase-averaged', 'reversed _phase-resolved-paraxial'])
@for_all_test_contexts
def test_a_backward_wave_radiates_its_closed_form_lienard_power(test_context, element):
    """A TM wave at c against the beam: Maxwell's equations give E_r = k r E_0 sin / 2
    with c B_phi adding to it, so the Lienard power is gamma^2 (k x E_0)^2 / 2 +
    E_0^2 / 2 on the phase average, exact over L = 7 lambda / 4. A wave with the
    beam at c pushes nothing across: the standing wave radiates its backward half, and
    a travelling wave reversed is the backward wave alone.
    At phase 0 the forward wave meets the particle at its zero, so gamma stays."""
    length, x = 7 * np.pi / (2 * K), 1e-3
    amplitude = 30e6
    if element == 'backward harmonic':
        # Crest gain at beta = 1: E_0 |sin(k L) / k| = E_0 / k.
        rf = xt.FieldExpansionCavity(length=length, voltage=amplitude / K, frequency=FREQUENCY,
                                     phase=0., wave_numbers=[-K], amplitudes=[1.])
    elif element.startswith('reversed'):
        # The travelling wave, calibrated at c before it is read from the exit: E_0 L.
        rf = xt.Cavity(model=element.split()[1], length=length, voltage=amplitude * length,
                       frequency=FREQUENCY, phase=0., counter_wave_amplitude=0., _rf_reversed=1)
    else:
        # Both waves: E_0 |L + sin(k L) / k| = E_0 (L - 1 / k).
        rf = xt.Cavity(model=element, length=length, voltage=amplitude * (length - 1 / K),
                       frequency=FREQUENCY, phase=0., counter_wave_amplitude=1.)
    mass = xt.ELECTRON_MASS_EV
    power = (GAMMA**2 * (K * x * amplitude)**2 + amplitude**2) / 2
    expected = 2 / 3 * R_E * power / mass * length
    line = xt.Line(elements={'rf': rf})
    line.particle_ref = xt.Particles(p0c=mass * np.sqrt(GAMMA**2 - 1), mass0=mass)
    line.build_tracker(_context=test_context)
    ends = []
    for radiation in (None, 'mean'):
        line.configure_radiation(model=radiation)
        particles = line.build_particles(x=x)
        line.track(particles)
        ends.append(particles.energy[0])
    # To 5e-6 to 2e-5, the energy's resolution for a loss of 0.2 eV at 10 GeV.
    np.testing.assert_allclose(ends[0] - ends[1], expected, rtol=1e-4)


@pytest.mark.parametrize('field', ['rf', 'static'])
def test_rf_radiation_uses_the_particle_species(field):
    # The same physical particle and fields with two different reference species.
    mass, charge = .5, 2.
    p0c = xt.ELECTRON_MASS_EV * np.sqrt(GAMMA**2 - 1)
    n = 8192 if field == 'rf' else 1024
    results = []
    for direct in (True, False):
        m0 = xt.ELECTRON_MASS_EV * (mass if direct else 1.)
        q0 = -(charge if direct else 1.)
        reference = xt.Particles(mass0=m0, q0=q0, p0c=p0c * (mass if direct else 1.))
        if field == 'rf':
            rf = xt.FieldExpansionCavity(length=21 * np.pi / (2 * K), voltage=7e6 / K,
                                         frequency=FREQUENCY, phase=0., wave_numbers=[-K],
                                         amplitudes=[1.], field_table_points=0, num_kicks=128)
        else:
            k0l = 2e-3 * (charge / mass if direct else 1.)
            rf = xt.MagnetOverlappedCavity(model='_phase-resolved', length=.4, voltage=0.,
                                           frequency=FREQUENCY, knl=[k0l], num_kicks=64,
                                           counter_wave_amplitude=0., edge_entry_active=0,
                                           edge_exit_active=0)
        line = xt.Line(elements=[rf], particle_ref=reference)
        line.build_tracker()
        launch = dict(x=np.full(n, 3e-3))
        if not direct:
            launch.update(mass_ratio=mass, charge_ratio=charge)
        ends, records, losses = {}, {}, {}
        for radiation in (None, 'mean', 'quantum', 'quantum-kick'):
            p = line.build_particles(**launch)
            p._init_random_number_generator(seeds=np.arange(n) + 11)
            line.configure_radiation(model=radiation)
            record = line.start_internal_logging_for_elements_of_type(type(rf), capacity=128*n)
            line.track(p, turn_by_turn_monitor='ONE_TURN_EBE')
            line.stop_internal_logging_for_elements_of_type(type(rf))
            assert np.all(p.state == 1)
            ends[radiation] = p.energy.copy()
            records[radiation] = record.photon_energy[:record._index.num_recorded].copy()
            losses[radiation] = line.record_last_track.cumulative_radiated_energy[:, -1].copy()
        for radiation in ('mean', 'quantum', 'quantum-kick'):
            assert losses[radiation].sum() > 0.
            np.testing.assert_allclose(losses[radiation].sum(),
                                       (ends[None] - ends[radiation]).sum(), rtol=1e-5)
        assert len(records['quantum']) > 0
        assert len(records['mean']) == len(records['quantum-kick']) == 0
        np.testing.assert_allclose(records['quantum'].sum(), losses['quantum'].sum(), rtol=1e-5)
        results.append((ends, records, losses))
    ends, records, losses = results[0]
    other_ends, other_records, other_losses = results[1]
    np.testing.assert_allclose(ends[None], other_ends[None], rtol=0., atol=1e-5)
    for radiation in ('mean', 'quantum', 'quantum-kick'):
        np.testing.assert_allclose(ends[None] - ends[radiation],
                                   other_ends[None] - other_ends[radiation], rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(records[radiation], other_records[radiation], rtol=1e-10)
        np.testing.assert_allclose(losses[radiation], other_losses[radiation], rtol=1e-10)
    # The physical Lienard loss, using the particle's own classical radius.
    if field == 'rf':
        power = (GAMMA**2 * (K * 3e-3 * 7e6)**2 + (7e6)**2) / 2
        expected = 2 / 3 * R_E * charge**4 / mass**2 * power / xt.ELECTRON_MASS_EV * rf.length
    else:
        angle = 2e-3 * charge / mass
        expected = 2 / 3 * R_E * charge**2 * GAMMA**4 * angle**2 / rf.length * xt.ELECTRON_MASS_EV
        # The synchrotron spectrum's photon number includes the particle's charge squared.
        count = n * 2.5 / np.sqrt(3) * alpha * charge**2 * GAMMA * angle
        assert abs(len(records['quantum']) - count) < 5 * np.sqrt(count)
    np.testing.assert_allclose((ends[None] - ends['mean']).mean(), expected, rtol=1e-3)


def test_two_harmonics_radiate_as_the_equivalent_cavity():
    harmonics = xt.FieldExpansionCavity(wave_numbers=[K, -K], amplitudes=[.5, .5], **STANDING)
    cavity = xt.Cavity(model='_phase-resolved', counter_wave_amplitude=1., **STANDING)
    np.testing.assert_allclose(rf_loss(harmonics, 'mean', 1e-3), rf_loss(cavity, 'mean', 1e-3),
                               rtol=1e-5)


@pytest.mark.parametrize('radiation', ['mean', 'quantum', 'quantum-kick'])
@pytest.mark.parametrize('integrator', ['adaptive', '_gauss-6'])
def test_coherent_radiation_is_invariant_under_harmonic_splitting(radiation, integrator):
    settings = dict(length=.2, voltage=10e6, frequency=FREQUENCY, phase=0.,
                    num_kicks=100, field_table_points=0, integrator=integrator)
    single = xt.FieldExpansionCavity(wave_numbers=[-K], amplitudes=[1.], **settings)
    split = xt.FieldExpansionCavity(wave_numbers=[-K, -K], amplitudes=[.5, .5], **settings)
    n = 1 if radiation == 'mean' else 2048
    np.testing.assert_allclose(rf_loss(split, radiation, 1e-3, n),
                               rf_loss(single, radiation, 1e-3, n), rtol=1e-6, atol=0.)


@pytest.mark.parametrize('integrator', ['adaptive', '_gauss-6'])
@allow_kernel_compilation
def test_coherent_mean_radiation_includes_static_cross_term(integrator):
    length, voltage, x, k1 = .9 / K, 1e6, .01, .08
    p0c = xt.ELECTRON_MASS_EV * np.sqrt(GAMMA**2 - 1)
    truth = xt.Particles(p0c=p0c, mass0=xt.ELECTRON_MASS_EV, x=x, y=-x / 2)
    waves = HarmonicField.from_voltage([K, -K], [.5, .5], FREQUENCY, length,
                                       voltage, 0., 1., charge=truth.q0)
    delay = waves.k * length / 2 * (1 / truth.beta0[0] - 1)
    waves = HarmonicField(waves.wave_numbers, waves.amplitudes * np.exp(-1j * delay),
                          waves.frequency)
    static = StaticField(normal=[0., p0c * k1 / (clight * truth.q0)])
    reference = LorentzIntegrator(length, rf=waves, static=static, order=None, faces=False,
                                  radiation=True, rtol=1e-12, backend='c')
    reference.track(truth)
    cavity = xt.MagnetOverlappedCavity(model='_phase-resolved', length=length,
        integrator=integrator,
        voltage=voltage, frequency=FREQUENCY, phase=0., counter_wave_amplitude=1.,
        knl=[0., k1 * length], num_kicks=100, edge_entry_active=0, edge_exit_active=0,
        _rf_edge_entry_active=0, _rf_edge_exit_active=0)
    np.testing.assert_allclose(rf_loss(cavity, 'mean', x)[0], reference.radiated_energy[0],
                               rtol=1e-4)


@pytest.mark.parametrize('phase', [0., np.pi / 2])
@allow_kernel_compilation
def test_short_phase_averaged_cavity_radiates_the_actual_interval(phase):
    length, voltage, x = .9 / K, 1e6, .01
    truth = xt.Particles(p0c=xt.ELECTRON_MASS_EV * np.sqrt(GAMMA**2 - 1),
                         mass0=xt.ELECTRON_MASS_EV, x=x, y=-x / 2)
    waves = HarmonicField.from_voltage([K, -K], [.5, .5], FREQUENCY, length,
                                       voltage, phase, 1., charge=truth.q0)
    delay = waves.k * length / 2 * (1 / truth.beta0[0] - 1)
    waves = HarmonicField(waves.wave_numbers, waves.amplitudes * np.exp(-1j * delay),
                          waves.frequency)
    reference = LorentzIntegrator(length, rf=waves, order=None, faces=True, radiation=True,
                                  rtol=1e-12, backend='c')
    reference.track(truth)
    cavity = xt.Cavity(model='_phase-averaged', length=length, voltage=voltage,
                       frequency=FREQUENCY, phase=phase, counter_wave_amplitude=1.)
    np.testing.assert_allclose(rf_loss(cavity, 'mean', x)[0], reference.radiated_energy[0],
                               rtol=1e-3)


@pytest.mark.parametrize('detuning', [0., 1e-12])
def test_synchronous_rf_radiation(detuning):
    mass, length = 1e-6, .2
    p = xt.Particles(mass0=mass, p0c=.75 * mass)
    beta = p.beta0[0]
    rf = xt.FieldExpansionCavity(length=length, voltage=.001 * mass,
        frequency=FREQUENCY, phase=np.pi / 2, wave_numbers=[K / beta * (1. + detuning)],
        amplitudes=[1.], calibration_beta=beta, num_kicks=64, field_table_points=0)
    line = xt.Line(elements=[rf], particle_ref=p.copy())
    line.build_tracker()
    ends = []
    for radiation in ('mean', 'quantum', 'quantum-kick'):
        line.configure_radiation(model=radiation)
        q = p.copy()
        q._init_random_number_generator(seeds=[11])
        line.track(q)
        assert q.state[0] == 1
        ends.append(q.energy.copy())
    np.testing.assert_array_equal(ends[1], ends[0])
    np.testing.assert_array_equal(ends[2], ends[0])


@pytest.mark.parametrize('radiation', ['quantum', 'quantum-kick'])
def test_rf_photons_follow_the_local_curvature(radiation):
    # A backward vacuum wave, with negligible orbit change. The transverse
    # force amplitude is k r E0 and its local critical energy is proportional
    # to |sin(phase)|. Integrate sin² and |sin|³ over the body's seen cycles.
    n = 40000
    length = 21 * np.pi / (2 * K)
    amplitude, x = 30e6, 2e-3
    cavity = xt.FieldExpansionCavity(length=length, voltage=amplitude / K,
        frequency=FREQUENCY, phase=0., wave_numbers=[-K, -K],
        amplitudes=[.5, .5], num_kicks=128)
    loss = rf_loss(cavity, radiation, x, n)
    mass = xt.ELECTRON_MASS_EV
    radius = np.sqrt(1.25) * x
    force = K * radius * amplitude
    expected = 2 / 3 * R_E * GAMMA**2 * force**2 / mass * length / 2
    critical = 1.5 * 1.973269804593025e-7 * GAMMA**2 * force / mass
    variance = expected * critical * 55 / (24 * np.sqrt(3)) * 8 / (3 * np.pi)
    assert abs(loss.mean() - expected) < 5 * loss.std() / np.sqrt(n)
    variance_error = np.sqrt((np.mean((loss-loss.mean())**4) - loss.var()**2) / n)
    assert abs(loss.var() - variance) < 5 * variance_error


@pytest.mark.parametrize('radiation', ['quantum', 'quantum-kick'])
@pytest.mark.parametrize('integrator', ['adaptive', '_gauss-6'])
def test_combined_fields_radiate_the_local_curvature(radiation, integrator):
    from scipy.integrate import solve_ivp

    # A strong quadrupole overlapping a standing wave: within the local
    # synchrotron domain. Integrate U and the local spectral second moment
    # along an independent mechanical orbit with hard faces disabled.
    mass, p0c, gradient, x, voltage = xt.ELECTRON_MASS_EV, 45.6e9, 20., 1e-3, 17e6
    k1 = gradient * clight / p0c
    truth = xt.Particles('electron', p0c=p0c)
    waves = HarmonicField.from_voltage([K, -K], [.5, .5], FREQUENCY, CELLS,
        voltage, np.pi / 2, 1., charge=truth.q0)
    delay = K * CELLS / 2 * (1 / truth.beta0[0] - 1)
    waves = HarmonicField(waves.wave_numbers, waves.amplitudes * np.exp(-1j * delay),
        waves.frequency)
    fields = LorentzIntegrator(CELLS, rf=waves,
        static=StaticField(normal=[0., gradient / truth.q0]), faces=False, order=6)

    def flow(z, state):
        x, y, ct, px, py, energy, _, _, _ = state
        p = np.sqrt((energy - mass) * (energy + mass))
        pz = np.sqrt(p*p - px*px - py*py)
        direction = np.array([px, py, pz]) / p
        beta = direction * p / energy
        electric, magnetic = fields.fields(np.array([x]), np.array([y]), z, np.array([ct]))
        force = truth.q0 * (electric[:, 0] + np.cross(beta, magnetic[:, 0]))
        along = direction @ force
        perp = np.linalg.norm(force - along * direction)
        gamma = energy / mass
        prefactor = 2 / 3 * R_E / (mass * beta[2])
        u_perp = prefactor * gamma**2 * perp**2
        u_parallel = prefactor * along**2
        critical = 1.5 * 1.973269804593025e-7 * gamma**2 * perp / (mass * (p / energy)**2)
        return [beta[0]/beta[2], beta[1]/beta[2], 1/beta[2], force[0]/beta[2],
                force[1]/beta[2], force @ beta / beta[2], u_perp, u_parallel,
                u_perp * critical * 55 / (24 * np.sqrt(3))]

    solution = solve_ivp(flow, (-CELLS/2, CELLS/2),
        [x, 0., -CELLS/2/truth.beta0[0], 0., 0., truth.energy[0], 0., 0., 0.],
        method='DOP853', rtol=1e-10, atol=1e-10, max_step=CELLS/100)
    assert solution.success
    u_perp, u_parallel, variance = solution.y[-3:, -1]
    cavity = xt.MagnetOverlappedCavity(model='_phase-resolved', length=CELLS,
        integrator=integrator,
        voltage=voltage, frequency=FREQUENCY, phase=np.pi/2, counter_wave_amplitude=1.,
        knl=[0., k1*CELLS], num_kicks=64, edge_entry_active=False, edge_exit_active=False,
        _rf_edge_entry_active=False, _rf_edge_exit_active=False)
    line = xt.Line(elements=[cavity], particle_ref=truth)
    line.build_tracker()
    line.configure_radiation(model='mean')
    p = line.build_particles(x=x)
    line.track(p, turn_by_turn_monitor='ONE_TURN_EBE')
    np.testing.assert_allclose(line.record_last_track.cumulative_radiated_energy[0, -1],
                               u_perp + u_parallel, rtol=2e-4)
    n = 30000
    p = line.build_particles(x=np.full(n, x))
    reference = p.copy()
    line.configure_radiation(model=None)
    line.track(reference)
    p._init_random_number_generator(seeds=np.arange(n) + 17)
    line.configure_radiation(model=radiation)
    line.track(p)
    assert np.all(p.state == 1)
    loss = reference.energy - p.energy
    assert abs(loss.mean() - u_perp - u_parallel) < 5 * loss.std() / np.sqrt(n)
    error = np.sqrt((np.mean((loss-loss.mean())**4) - loss.var()**2) / n)
    assert abs(loss.var() - variance) < 5 * error


@pytest.mark.parametrize('radiation', [1, 2, 3], ids=['mean', 'quantum', 'quantum-kick'])
def test_gauss6_spin_and_radiation(radiation):
    """Without spin-dependent forces, tracking the spin does not change the orbit or radiation."""
    rf = xt.MagnetOverlappedCavity(model='_phase-resolved', integrator='_gauss-6',
                                  voltage=1e6, **QUADRUPOLE)
    rf.radiation_flag = radiation
    start = xt.Particles('electron', p0c=P0C, x=np.full(64, X), y=Y)
    start._init_random_number_generator(seeds=np.arange(64) + 7)
    orbit = start.copy()
    spin = start.copy()
    spin.spin_x[:], spin.spin_z[:] = .6, .8
    rf.track(orbit)
    rf.track(spin)
    assert np.all(orbit.state == 1) and np.all(spin.state == 1)
    assert orbit.cumulative_radiated_energy.sum() > 0.
    for name in ('x', 'px', 'y', 'py', 'zeta', 'delta', 'cumulative_radiated_energy',
                 '_rng_s1', '_rng_s2', '_rng_s3', '_rng_s4'):
        np.testing.assert_array_equal(getattr(spin, name), getattr(orbit, name))
    xo.assert_allclose(spin.spin_x**2 + spin.spin_y**2 + spin.spin_z**2, 1.,
                       rtol=0, atol=1e-13)



@pytest.mark.parametrize('radiation', ['mean', 'quantum', 'quantum-kick'])
@pytest.mark.parametrize('model, integrator', [
    *[(model, 'adaptive') for model in MODELS[1:]], ('_phase-resolved', '_gauss-6')])
@for_all_test_contexts
def test_rf_radiated_energy_accumulation(test_context, model, integrator, radiation):
    """At high gamma the longitudinal loss is negligible, so the photon sum
    in quantum mode also measures the energy loss."""
    n = 2000
    ends = []
    for setting in (None, radiation):
        # A standing wave, or the frozen model's travelling one.
        counter = 0. if model == '_phase-resolved-frozen' else 1.
        voltage = 1e6
        line = xt.Line(elements={'rf': xt.MagnetOverlappedCavity(
            model=model, integrator=integrator, voltage=voltage,
            **{**QUADRUPOLE, 'counter_wave_amplitude': counter})})
        line.particle_ref = xt.Particles(p0c=P0C, mass0=xt.ELECTRON_MASS_EV)
        line.build_tracker(_context=test_context)
        line.configure_radiation(model=setting)
        record = line.start_internal_logging_for_elements_of_type(
            xt.MagnetOverlappedCavity, capacity=1000000)
        particles = line.build_particles(x=np.full(n, X), y=np.full(n, Y))
        if setting in ('quantum', 'quantum-kick'):
            particles._init_random_number_generator(seeds=np.arange(n) + 5)
        line.track(particles, turn_by_turn_monitor='ONE_TURN_EBE')
        ends.append(test_context.nparray_from_context_array(particles.energy).copy())
    loss = test_context.nparray_from_context_array(
        line.record_last_track.cumulative_radiated_energy)[:, -1]
    np.testing.assert_allclose(loss.sum(), (ends[0] - ends[1]).sum(), rtol=1e-6)
    if radiation == 'quantum':
        recorded = test_context.nparray_from_context_array(
            record.photon_energy)[:record._index.num_recorded]
        assert 0 < len(recorded) < 1000000
        np.testing.assert_allclose(recorded.sum(), loss.sum(), rtol=1e-6)
    else:
        assert record._index.num_recorded == 0
    np.testing.assert_array_equal(test_context.nparray_from_context_array(
        particles.cumulative_radiated_energy), 0.)


@pytest.mark.parametrize('model', MODELS)
def test_scale_as_first_particle_scales_every_particle_as_the_first(model):
    """The RF models replay each cell's scaling of the reference momentum."""
    skip_if_forbid_compile()
    deltas = {}
    for name in ('longitudinal-kick', model):
        line = xt.Line(elements={'rf': xt.MagnetOverlappedCavity(model=name, **QUADRUPOLE)})
        line.particle_ref = xt.Particles(p0c=P0C, mass0=xt.ELECTRON_MASS_EV)
        line.build_tracker()
        line.configure_radiation(model='mean')
        line.config.XTRACK_SYNRAD_SCALE_SAME_AS_FIRST = True
        particles = line.build_particles(x=[X, 2 * X, -3 * X])
        line.track(particles)
        deltas[name] = particles.delta.copy()
    assert deltas[model][1] < 0.
    np.testing.assert_allclose(deltas[model][2], deltas[model][1], rtol=1e-12)
    if model != 'longitudinal-kick':
        np.testing.assert_allclose(deltas[model], deltas[model][0], rtol=1e-12)
        np.testing.assert_allclose(deltas[model][0], deltas['longitudinal-kick'][0], rtol=1e-3)


@pytest.mark.parametrize('model, integrator', [
    ('longitudinal-kick', 'adaptive'), ('_phase-resolved', 'adaptive'),
    ('_phase-resolved', '_gauss-6')])
def test_radiation_analysis_counts_the_rf_models_radiation(model, integrator):
    """U0 from cumulative radiated energy is the energy the closed orbit loses in every element
    but the ring's cavities, the static field's radiation in the RF models included."""
    line = xt.load(TEST_DATA / 'clic_dr/line_for_taper.json')
    line.append('moc', xt.MagnetOverlappedCavity(length=.5, knl=[3e-3], ksl=[0.], model=model,
                                                 frequency=1e8, integrator=integrator))
    line.append('back', xt.Multipole(knl=[-3e-3]))
    line.build_tracker()
    line.configure_radiation(model='mean')
    twiss = line.twiss(radiation_analysis=True)
    particles = twiss.particle_on_co.copy()
    line.track(particles, turn_by_turn_monitor='ONE_TURN_EBE')
    lost = -np.diff(line.record_last_track.ptau[0]) * particles.p0c[0]
    accelerating = line.get_table().rows[:-1].element_type == 'Cavity'
    i_moc = line.element_names.index('moc')
    assert lost[i_moc] > 800.
    assert twiss.dl_radiation[i_moc] == line['moc'].length
    assert twiss.n_dot_delta_kick_sq_ave[i_moc] > 0.
    np.testing.assert_allclose(twiss.energy_loss, lost[~accelerating].sum(), rtol=1e-9)


def test_mixed_rf_and_longitudinal_mean_radiated_particle_energy():
    from xtrack.twiss import radiation as twiss_radiation

    elements = [xt.MagnetOverlappedCavity(length=1., model=model, num_kicks=80,
                                          knl=[.01], voltage=0.)
                for model in ('longitudinal-kick', '_phase-resolved')]
    line = xt.Line(elements=elements,
                   particle_ref=xt.Particles('electron', p0c=45e9))
    line.build_tracker()
    line.configure_radiation(model='mean')
    p = xt.Particles('electron', p0c=45e9, charge_ratio=2., chi=1., delta=0.)
    q = p.copy()
    line.track(q, turn_by_turn_monitor='ONE_TURN_EBE')
    assert q.state[0] == 1
    cumulative = line.record_last_track.cumulative_radiated_energy[0]
    losses = np.diff(cumulative)
    assert np.all(losses > 0.)
    physical_loss = (p.energy - q.energy)[0]
    xo.assert_allclose(losses.sum(), physical_loss, rtol=1e-8, atol=0.)
    ptau = line.record_last_track.ptau[0]
    res = twiss_radiation._get_eneloss_and_damping_rates(
        p, .999 * np.eye(6), ptau, cumulative, 1.)
    xo.assert_allclose(res['energy_loss'], physical_loss, rtol=1e-8, atol=0.)
    fraction = np.sum(losses / (p.mass_ratio[0] * p.p0c[0]) / (1 + ptau[:-1]))
    xo.assert_allclose(res['partition_numbers'], -2 * np.log(.999) / fraction,
                       rtol=1e-12, atol=0.)
