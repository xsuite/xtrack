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
ALL_MODELS = (*MODELS, '_phase-resolved-frozen')


@pytest.mark.parametrize('element_class, model', [
    *((element_class, model) for element_class in (xt.Cavity, xt.MagnetOverlappedCavity)
      for model in ALL_MODELS),
    (xt.FieldExpansionCavity, '_phase-resolved')])
def test_disabled_rf_map(element_class, model):
    """Zero voltage leaves the drift or the static map, independent of RF phase."""
    settings = dict(model=model, length=.5, voltage=0., frequency=0., num_kicks=24,
                    phase=.4)
    if element_class is xt.FieldExpansionCavity:
        settings.update(wave_numbers=[0., 20.], amplitudes=[1., .5j])
    else:
        settings['counter_wave_amplitude'] = 0.
    if element_class is xt.MagnetOverlappedCavity:
        settings['ks'] = .5
    cavity = element_class(**settings)
    start = xt.Particles('proton', p0c=1e9, x=1e-3, px=.01, y=1e-3, py=-.002,
                         zeta=1e-3, s=.13, time_s=86400.12345, spin_x=.6, spin_z=.8)
    reference = start.copy()
    if element_class is xt.MagnetOverlappedCavity:
        cavity.track(reference)
    else:
        xt.DriftExact(length=cavity.length).track(reference)
    assert reference.state[0] == 1
    if element_class is not xt.FieldExpansionCavity and model != '_phase-resolved-frozen':
        cavity.n_cells = 5
    if model == '_phase-resolved':
        cavity.radial_order = 2 if element_class is xt.Cavity else 8
    for absolute_time in (False, True):
        cavity.absolute_time = absolute_time
        for frequency in (0., FREQUENCY, 1., 1e-50):
            cavity.frequency = frequency
            particles = start.copy()
            cavity.track(particles)
            assert particles.state[0] == 1
            for name in ('x', 'px', 'y', 'py', 'zeta', 'delta', 's',
                         'spin_x', 'spin_y', 'spin_z'):
                xo.assert_allclose(getattr(particles, name), getattr(reference, name),
                                   rtol=0, atol=1e-14)


@pytest.mark.parametrize('element_class, model', [
    *((xt.Cavity, model) for model in ALL_MODELS),
    (xt.FieldExpansionCavity, '_phase-resolved')])
def test_slow_rf_field_time_of_flight(element_class, model):
    """As k L -> 0, on-axis acceleration approaches a constant electric field."""
    length, voltage, phase, frequency = .5, 1e6, .4, 1e-6
    start = xt.Particles('proton', p0c=1e9, zeta=.001, s=.13, time_s=86400.12345)
    if element_class is xt.FieldExpansionCavity:
        wave = dict(wave_numbers=[2 * np.pi * frequency / clight], amplitudes=[1.])
    else:
        wave = dict(counter_wave_amplitude=0.)
    cavity = element_class(model=model, length=length, voltage=voltage, phase=phase,
                           frequency=frequency, num_kicks=128, **wave)
    for absolute_time in (False, True):
        cavity.absolute_time = absolute_time
        seen_phase = phase
        if absolute_time:
            seen_phase += 2 * np.pi * frequency * (
                start.time_s + start.s[0] / (start.beta0[0] * clight))
        # Integral of 1/beta over the constant-gradient orbit.
        final_energy = start.energy[0] + voltage * np.sin(seen_phase)
        p1 = np.sqrt((final_energy - start.mass0) * (final_energy + start.mass0))
        expected_zeta = start.zeta[0] + length * (
            1 - start.beta0[0] * (final_energy + start.energy[0]) / (p1 + start.p0c[0]))
        p = start.copy()
        cavity.track(p)
        assert p.state[0] == 1
        xo.assert_allclose(p.energy, final_energy, rtol=0, atol=1e-3)
        xo.assert_allclose(p.zeta, expected_zeta, rtol=0, atol=1e-11)


def test_cavity_neutral_reference_drifts():
    start = xt.Particles(q0=0., mass0=939.565e6, p0c=1e9, x=.001, px=.01,
                         y=-.002, py=.02, zeta=.003, delta=.02, spin_x=1.)
    reference = start.copy()
    xt.DriftExact(length=.3).track(reference)
    for voltage, frequency, slices in ((0., 0., 0), (1e6, FREQUENCY, 0),
                                       (1e6, FREQUENCY, 2)):
        cavity = xt.Cavity(length=.3, voltage=voltage, frequency=frequency,
                           model='_phase-resolved', counter_wave_amplitude=0.)
        line = xt.Line(elements={'rf': cavity, 'end': xt.Marker()}, particle_ref=start.copy())
        if slices:
            line.slice_thick_elements([xt.Strategy(xt.Uniform(slices, mode='thick'))],
                                      with_progress=False)
        p = start.copy()
        line.track(p, ele_stop='end')
        assert p.state[0] == 1
        names = ('x', 'px', 'y', 'py', 'zeta', 'delta', 's', 'spin_x', 'spin_y', 'spin_z')
        for name in names:
            xo.assert_allclose(getattr(p, name), getattr(reference, name), rtol=0, atol=1e-15)
        line.track(p, backtrack=True)
        assert p.state[0] == 1
        for name in names:
            xo.assert_allclose(getattr(p, name), getattr(start, name), rtol=0, atol=1e-15)


@pytest.mark.parametrize('magnet', [dict(knl=[0., .5]), dict(ks=.5)])
def test_rf_neutral_reference_and_static_rigidity(magnet):
    settings = dict(length=.3, voltage=1e6, frequency=FREQUENCY, model='_phase-resolved')
    neutral = xt.Particles(q0=0., mass0=939.565e6, p0c=1e9, x=.001, px=.01, delta=.02)
    reference = neutral.copy()
    xt.DriftExact(length=.3).track(reference)
    p = neutral.copy()
    xt.MagnetOverlappedCavity(**settings).track(p)
    assert p.state[0] == 1
    for name in ('x', 'px', 'y', 'py', 'zeta', 'delta', 's'):
        xo.assert_allclose(getattr(p, name), getattr(reference, name), rtol=0, atol=1e-15)

    # Nonzero magnetic strengths cannot be calibrated from a neutral reference.
    cavity = xt.MagnetOverlappedCavity(**magnet, **settings, edge_exit_active=0)
    p = neutral.copy()
    cavity.track(p)
    assert p.state[0] == -61


def test_cavity_rf_models_with_reference_beta_rounded_to_one():
    start = xt.Particles('electron', p0c=1e14)
    assert start.beta0[0] == 1.
    cavity = xt.Cavity(length=.3, voltage=1e6, frequency=FREQUENCY,
                       phase=np.pi / 2, counter_wave_amplitude=0., num_kicks=64)
    for model in ALL_MODELS:
        cavity.model = model
        particles = start.copy()
        cavity.track(particles)
        assert particles.state[0] == 1, model
        xo.assert_allclose(particles.s, cavity.length, rtol=0, atol=1e-15)
        xo.assert_allclose(particles.energy - start.energy, cavity.voltage, rtol=0, atol=10.)


@pytest.mark.parametrize('model', ALL_MODELS)
def test_cavity_rf_model_decelerating_particle_cannot_track(model):
    """1 MeV protons against 5 MV, a field static over their transit."""
    cavity = xt.Cavity(model=model, length=.5, voltage=5e6, frequency=1e5, phase=-np.pi / 2,
                       counter_wave_amplitude=0.)
    particles = xt.Particles('proton', kinetic_energy0=1e6, x=[0., 1e-3])
    cavity.track(particles)
    assert np.all(particles.state == -61)  # no resolved forward trajectory


def test_cavity_phase_averaged_does_not_cross_the_negative_energy_branch():
    # The two voltage kicks would step from gamma = 2 to -2 and back.
    cavity = xt.Cavity(model='_phase-averaged', frequency=FREQUENCY,
                       length=.1070262799722442, voltage=4096670.2746737655,
                       phase=4.59961087822572, counter_wave_amplitude=0., num_kicks=2)
    particles = xt.Particles('positron', gamma0=2.)
    cavity.track(particles)
    assert particles.state[0] == -61


def test_cavity_rf_model_near_turning_particle_not_physically_stopped():
    from scipy.integrate import solve_ivp

    length, frequency, voltage, phase = .3, 1e9, 1e6, .4
    zeta, delta, gamma0 = -.1225, .1, 2.
    k = 2 * np.pi * frequency / clight
    H = k * length / 2
    beta0 = np.sqrt(1 - 1 / gamma0**2)
    p0 = np.sqrt(gamma0**2 - 1)
    # Independent on-axis Lorentz equations for two equal counterpropagating
    # waves, calibrated for unit beta. Z = k*z, T = angular RF phase.
    amplitude = voltage / (2 * xt.ELECTRON_MASS_EV * H * (1 + np.sinc(2 * H / np.pi)))
    clock = phase + np.pi / 2 - np.arctan2(np.sin(H), np.cos(H))

    def rhs(Z, state):
        T, gamma = state
        return [gamma / np.sqrt((gamma - 1) * (gamma + 1)),
                -2 * amplitude * np.cos(Z) * np.cos(T)]

    reference = solve_ivp(rhs, (-H, H), [clock - k * zeta / beta0,
                          np.hypot(1, p0 * (1 + delta))], method='DOP853',
                          rtol=1e-12, atol=1e-13, max_step=.005)
    assert reference.success
    assert reference.y[1].min() > 1
    expected_delta = np.sqrt(reference.y[1, -1]**2 - 1) / p0 - 1
    expected_zeta = (clock + 2 * H / beta0 - reference.y[0, -1]) * beta0 / k

    cavity = xt.Cavity(length=length, frequency=frequency, voltage=voltage, phase=phase,
                       model='_phase-resolved')
    start = xt.Particles('electron', gamma0=gamma0, zeta=zeta, delta=delta)
    for n in (0, 64, 4096):
        cavity.num_kicks = n
        p = start.copy()
        cavity.track(p)
        if n != 4096 and p.state[0] != 1:
            assert p.state[0] == -61  # insufficient resolution, not proven stopped
        else:
            assert p.state[0] == 1
            xo.assert_allclose(p.delta, expected_delta, rtol=0, atol=1e-4)
            xo.assert_allclose(p.zeta, expected_zeta, rtol=0, atol=4e-5)


def test_cavity_frozen_invalid_nominal_programme():
    cavity = xt.Cavity(length=.3, frequency=1e9, voltage=1e5, phase=-np.pi / 2,
                       model='_phase-resolved-frozen', counter_wave_amplitude=0., num_kicks=64)
    start = xt.Particles('electron', gamma0=1.1, delta=10.)
    p = start.copy()
    cavity.track(p)
    assert p.state[0] == -61  # nominal programme, not the actual particle, cannot proceed

    cavity.model = '_phase-resolved'
    p = start.copy()
    cavity.track(p)
    assert p.state[0] == 1


def test_cavity_frozen_invalid_nominal_yoshida_stage():
    # The nominal programme has gamma = 2 and 12 at its endpoints, but the
    # negative Yoshida stage takes it below rest energy. The tracked particle
    # starts at a higher momentum to isolate the nominal programme.
    cavity = xt.Cavity(model='_phase-resolved-frozen', frequency=FREQUENCY, length=.107,
                       voltage=10 * xt.ELECTRON_MASS_EV, phase=np.pi / 2,
                       counter_wave_amplitude=0., num_kicks=1, integrator='yoshida-4')
    line = xt.Line(elements=[cavity], particle_ref=xt.Particles('positron', gamma0=2.))
    for backtrack in (False, True):
        particles = xt.Particles('positron', gamma0=2., delta=5.)
        line.track(particles, backtrack=backtrack)
        assert particles.state[0] == -61


@pytest.mark.parametrize('model, species, gamma, half_waves, voltage, amplitude', [
    ('_phase-resolved', 'electron', 400., 5., 5e6, 1.),
    ('_phase-averaged', 'electron', 400., 5., 5e6, 1.),
    ('_phase-averaged', 'electron', 400., .2, 5e6, 1.),
    ('_phase-resolved-paraxial', 'electron', 400., 5., 5e6, 1.),
    ('_phase-resolved-paraxial', 'electron', 400., 5., 5e6, 0.),
    ('_phase-resolved-paraxial', 'electron', 5.9095, 2., 1.842e6, 1.),
    ('_phase-resolved-frozen', 'electron', 400., 5., 5e6, 0.),
    ('_phase-resolved-frozen', 'electron', 400., 5., 2e8, 0.),
    ('_phase-resolved-frozen', 'proton', 1.2, 5*.5528, 3e7, 0.),
])
def test_cavity_rf_model_default_mesh_accuracy(model, species, gamma, half_waves,
                                               voltage, amplitude):
    """The automatic mesh resolves the orbit of its own model, independently
    of the rule used to choose the number of cells."""
    length = half_waves * HALF_WAVE
    cavity = xt.Cavity(model=model, length=length, voltage=voltage,
                       frequency=FREQUENCY, phase=1.2, counter_wave_amplitude=amplitude)
    start = xt.Particles(species, gamma0=gamma, x=1e-3, px=1e-4, zeta=1e-3)
    coords = ('x', 'px', 'y', 'py', 'zeta', 'delta')
    exits = []
    for steps in (0, 1024, 2048):
        cavity.num_kicks = steps
        particles = start.copy()
        cavity.track(particles)
        assert particles.state[0] == 1
        exits.append(np.array([getattr(particles, name)[0] for name in coords]))
    change = abs(exits[-1] - np.array([getattr(start, name)[0] for name in coords]))
    # A sub-per-mille numerical error on displacement, kick and gain, with
    # a delay scale for fields whose net time slip nearly cancels.
    budget = 3e-4 * change + 1e-13
    budget[4] = 1e-3 * max(change[4], 1e-5 * length)
    assert np.all(abs(exits[1] - exits[2]) < budget / 20)
    assert np.all(abs(exits[0] - exits[2]) < budget)


def test_cavity_rf_model_default_steps_resolve_a_slow_particle():
    """A weak travelling wave, with 64 complete periods of phase slip."""
    slow = xt.Particles('proton', kinetic_energy0=1e5)
    length = 64 * (clight / FREQUENCY) / (1 / slow.beta0[0] - 1)
    cavity = xt.Cavity(model='_phase-resolved', length=length, voltage=100.,
                       frequency=FREQUENCY, phase=np.pi / 2, counter_wave_amplitude=0.)
    for scale in (1., 50.):
        start = xt.Particles('proton', p0c=scale * slow.p0c[0], delta=1 / scale - 1)
        exits = []
        for steps in (0, 8192):
            cavity.num_kicks = steps
            particles = start.copy()
            cavity.track(particles)
            assert particles.state[0] == 1
            # The launch at 1/50 of the reference momentum needs explicit resolution.
            if scale == 50. and steps == 0:
                continue
            exits.append(particles)
        if scale == 1.:
            xo.assert_allclose(exits[0].energy - start.energy, exits[1].energy - start.energy,
                               rtol=0, atol=1e-3)
            xo.assert_allclose(exits[0].zeta, exits[1].zeta, rtol=0, atol=1e-8)
        else:
            xo.assert_allclose(exits[0].energy - start.energy, 0., rtol=0, atol=1e-3)


@pytest.mark.parametrize('model', MODELS)
def test_cavity_rf_model_default_steps_retrace_a_slow_particle(model):
    start = xt.Particles('proton', kinetic_energy0=20e6, x=.001, px=.0001,
                         y=-.0007, py=.0002)
    cavity = xt.Cavity(model=model, length=.3, voltage=10e6, frequency=3e9,
                       phase=.3, counter_wave_amplitude=0.)
    line = xt.Line(elements=[cavity], particle_ref=start.copy())
    p = start.copy()
    line.track(p)
    assert p.state[0] == 1
    line.track(p, backtrack=True)
    assert p.state[0] == 1
    for name in ('x', 'px', 'y', 'py', 'zeta', 'delta'):
        xo.assert_allclose(getattr(p, name), getattr(start, name), rtol=0, atol=1e-13)


@pytest.mark.parametrize('model', MODELS)
def test_cavity_rf_model_default_steps_off_momentum(model):
    cavity = xt.Cavity(model=model, length=.3, voltage=1000., frequency=FREQUENCY,
                       phase=.3, counter_wave_amplitude=0.)
    start = xt.Particles('proton', kinetic_energy0=20e6, delta=[-.01, .01])
    p = start.copy()
    cavity.track(p)
    assert np.all(p.state == 1)
    xo.assert_allclose(p.s, cavity.length, rtol=0, atol=1e-14)
    cavity.num_kicks = 512
    fine = start.copy()
    cavity.track(fine)
    xo.assert_allclose(p.energy, fine.energy, rtol=0, atol=1.)


def test_cavity_rf_model_default_steps_retrace_strong_deceleration():
    cavity = xt.Cavity(model='_phase-resolved', length=.3, voltage=20e6,
                       frequency=FREQUENCY, phase=.3, counter_wave_amplitude=0.)
    start = xt.Particles('proton', kinetic_energy0=20e6, zeta=np.linspace(-.1, .1, 21))
    line = xt.Line(elements=[cavity], particle_ref=xt.Particles('proton', kinetic_energy0=20e6))
    p = start.copy()
    line.track(p)
    assert np.all(p.state == 1)
    exit_energy = p.energy.copy()
    line.track(p, backtrack=True)
    assert np.all(p.state == 1)
    for name in ('x', 'px', 'y', 'py', 'zeta', 'delta'):
        xo.assert_allclose(getattr(p, name), getattr(start, name), rtol=0, atol=1e-12)
    cavity.num_kicks = 4096
    fine = start.copy()
    line.track(fine)
    xo.assert_allclose(exit_energy, fine.energy, rtol=0, atol=.01)


@pytest.mark.parametrize('n_cells, integrator, num_kicks, rule, cells', [
    (1, 'adaptive', 0, '_gauss-6', 48),
    (9, 'adaptive', 0, '_gauss-6', 108),
    (9, 'adaptive', 37, '_gauss-6', 37),
    (9, '_gauss-4', 0, '_gauss-4', 144),
    (9, '_gauss-6', 0, '_gauss-6', 144),
])
def test_cavity_phase_resolved_integrator_and_mesh(n_cells, integrator, num_kicks,
                                                   rule, cells):
    cavity = xt.Cavity(model='_phase-resolved', length=.95 * n_cells * HALF_WAVE,
                       frequency=FREQUENCY, voltage=1e6, phase=.4, n_cells=n_cells,
                       integrator=integrator, num_kicks=num_kicks)
    particles = xt.Particles('electron', gamma0=20., x=[.002, -.003], y=[.001, 0.],
                             delta=[-.03, .04], spin_x=.6, spin_z=.8)
    expected = particles.copy()
    cavity.track(particles)
    cavity.integrator = rule
    cavity.num_kicks = cells
    cavity.track(expected)
    assert np.all(particles.state == 1)
    assert np.all(expected.state == 1)
    for name in ('x', 'px', 'y', 'py', 'zeta', 'delta', 'spin_x', 'spin_y', 'spin_z'):
        np.testing.assert_array_equal(getattr(particles, name), getattr(expected, name))


def test_cavity_phase_resolved_fixed_mesh_backtracking():
    start = xt.Particles('electron', gamma0=1.4, delta=-.15, zeta=.125)
    cavity = xt.Cavity(length=.3, frequency=1e9, voltage=1e5, phase=.4,
                       model='_phase-resolved')
    line = xt.Line(elements=[cavity], particle_ref=start.copy())
    line.build_tracker()
    for cells in (1, 2, 64, 0):
        cavity.num_kicks = cells
        p = start.copy()
        line.track(p)
        if cells == 1 and p.state[0] != 1:
            assert p.state[0] == -61
            continue
        assert p.state[0] == 1
        line.track(p, backtrack=True)
        if cells == 1 and p.state[0] != 1:
            assert p.state[0] == -61
            continue
        assert p.state[0] == 1
        xo.assert_allclose(p.delta, start.delta, rtol=0, atol=1e-12)
        xo.assert_allclose(p.zeta, start.zeta, rtol=0, atol=1e-12)


@pytest.mark.parametrize('periods', [8, 7], ids=['synchronous', 'detuned'])
def test_cavity_slow_wave_secular_focusing(periods):
    """Compare the even-in-field transverse kick over whole seen periods."""
    beta_sync, n_cells = .6, 8
    nu = 1 / beta_sync
    k = 2 * np.pi * FREQUENCY / clight
    length = n_cells * beta_sync * HALF_WAVE
    beta = 1 / (2 * np.pi * periods / (k * length) - nu)
    gamma = 1 / np.sqrt(1 - beta * beta)
    p = beta * gamma
    x = 1e-7 / k
    g = 1e-3  # Peak |d gamma / d(k s)| for the single wave.
    cavity = xt.Cavity(model='_phase-resolved', length=length, frequency=FREQUENCY,
                       phase=.3, n_cells=n_cells, counter_wave_amplitude=0.,
                       num_kicks=512, _rf_reversed=True,
                       _rf_edge_entry_active=False, _rf_edge_exit_active=False)
    # Reverse an open single-wave cavity to get a pure counter wave. Its
    # forward calibration before reversing is synchronous, so V/(mc^2) = g k L.
    m21 = []
    for model in ('_phase-resolved', '_phase-averaged'):
        cavity.model = model
        for sign in (-1, 1):
            cavity.voltage = sign * g * k * length * xt.PROTON_MASS_EV
            particles = xt.Particles('proton', gamma0=gamma, x=[-x, x])
            cavity.track(particles)
            assert np.all(particles.state == 1)
            # Convert Xtrack px to rest-momentum units, and x to X = k x.
            m21.append(p * (particles.px[1] - particles.px[0]) / (2 * k * x))
    resolved, averaged = np.mean(np.reshape(m21, (2, 2)), axis=1)
    # Allow finite-amplitude, mesh and averaging-boundary errors. The
    # luminal coefficient would give residuals above 0.03 in both cases.
    residual = (averaged - resolved) / (g * g * k * length)
    assert abs(residual) < 1e-3


@pytest.mark.parametrize('model, integrator, species, gamma, amplitude', [
    *((model, 'adaptive', 'electron', 20., amplitude) for model in MODELS
      for amplitude in (0., 1.)),
    ('_phase-resolved', '_gauss-6', 'electron', 20., 1.),
    pytest.param('_phase-averaged', 'uniform', 'proton', 1.25, 1., id='averaged-slow-wave'),
    ('_phase-resolved-frozen', 'adaptive', 'electron', 20., 0.),
    ('_phase-resolved-frozen', 'adaptive', 'proton', 1.2, 0.)])
def test_cavity_rf_model_symplectic(model, integrator, species, gamma, amplitude):
    """The Jacobian in canonical coordinates keeps the symplectic form."""
    reference = xt.Particles(species, gamma0=gamma)
    if model == '_phase-resolved-frozen':
        settings = dict(length=5 * reference.beta0[0] * HALF_WAVE,
                        voltage=.03 * reference.energy0[0], counter_wave_amplitude=0.)
    elif model == '_phase-averaged' and gamma == 1.25:
        settings = dict(length=3 * reference.beta0[0] * HALF_WAVE, n_cells=3,
                        voltage=.01 * reference.energy0[0], counter_wave_amplitude=amplitude,
                        num_kicks=64)
    else:
        settings = dict(length=5 * HALF_WAVE, voltage=5e6,
                        n_cells=5, counter_wave_amplitude=amplitude)
    line = xt.Line(elements=[xt.Cavity(model=model, integrator=integrator,
                                      frequency=FREQUENCY, phase=1.2, **settings)],
                   particle_ref=reference)
    canonical = ('x', 'px', 'y', 'py', 'zeta', 'pzeta')
    start = (1e-3, 2e-4, -1e-3, 1e-4, 1e-3, 1e-3)
    step = 1e-6
    shifts = step * np.concatenate([np.eye(6), -np.eye(6)], axis=1)
    particles = line.build_particles(**{name: center + shift for name, center, shift
                                        in zip(canonical, start, shifts)})
    entrance = particles.copy()
    line.track(particles)
    assert np.all(particles.state == 1)
    end = np.array([getattr(particles, name) for name in canonical])
    jacobian = (end[:, :6] - end[:, 6:]) / (2 * step)
    form = np.kron(np.eye(3), [[0., 1.], [-1., 0.]])
    assert np.max(abs(jacobian - np.eye(6))) > 1e-3
    xo.assert_allclose(jacobian.T @ form @ jacobian, form, rtol=0, atol=5e-9)
    line.track(particles, backtrack=True)
    assert np.all(particles.state == 1)
    for name in canonical:
        xo.assert_allclose(getattr(particles, name), getattr(entrance, name),
                           rtol=0, atol=1e-14)


@pytest.mark.parametrize('element_class, model', [
    *((xt.Cavity, model) for model in ALL_MODELS),
    (xt.FieldExpansionCavity, '_phase-resolved')])
def test_cavity_rf_model_taper_pass(element_class, model):
    """The compensation taper flag does not change a cavity's map."""
    wave = (dict(wave_numbers=[0.], amplitudes=[1.]) if element_class is xt.FieldExpansionCavity
            else dict(counter_wave_amplitude=0.))
    cavity = element_class(length=5 * HALF_WAVE, voltage=5e6, frequency=FREQUENCY, phase=1.2,
                           model=model, integrator='yoshida-6', **wave)
    line = xt.Line(elements={'rf': cavity})
    line.particle_ref = xt.Particles('proton', p0c=1e9)
    line.build_tracker()
    exits = []
    for flag in (False, True):
        line.tracker.track_flags.XS_FLAG_SR_TAPER = flag
        particles = xt.Particles('proton', p0c=1e9, x=1e-3, px=1e-4, zeta=1e-3)
        line.track(particles)
        assert particles.state[0] == 1
        exits.append(particles)
    for name in ('x', 'px', 'y', 'py', 'zeta', 'delta'):
        xo.assert_allclose(getattr(exits[1], name), getattr(exits[0], name), rtol=0, atol=0)


@pytest.mark.parametrize('model', ALL_MODELS)
def test_cavity_rf_model_harmonic(model):
    """A harmonic-locked cavity is the same cavity, with the same steps, at the
    frequency it locks to."""
    circumference, harmonic = 100., 300
    reference = xt.Particles('electron', p0c=1e10)
    exits = []
    for clock in (dict(harmonic=harmonic, frequency=0.),
                  dict(frequency=harmonic * reference.beta0[0] * clight / circumference)):
        cavity = xt.Cavity(model=model, length=1., voltage=5e6, phase=1.2,
                           counter_wave_amplitude=0., **clock)
        line = xt.Line(elements={'rf': cavity, 'rest': xt.Drift(length=circumference - 1.)})
        line.particle_ref = reference.copy()
        particles = line.build_particles(x=1e-3, px=1e-4, zeta=1e-3, delta=1e-4)
        line.track(particles, ele_start=0, ele_stop=1)
        exits.append(particles)
    for name in ('x', 'px', 'y', 'py', 'zeta', 'delta'):
        xo.assert_allclose(getattr(exits[0], name), getattr(exits[1], name), rtol=0, atol=1e-13)


@pytest.mark.parametrize('model', REDUCED_MODELS)
def test_cavity_rf_model_frozen_zeta(model):
    reference = xt.Particles('electron', gamma0=400.)
    settings = dict(model=model, length=2 * HALF_WAVE, voltage=1e6,
                    frequency=FREQUENCY, phase=np.pi / 2,
                    counter_wave_amplitude=0., num_kicks=64)
    for cavity in (xt.Cavity(**settings), xt.MagnetOverlappedCavity(ks=.5, **settings)):
        line = xt.Line(elements=[cavity])
        line.particle_ref = reference.copy()
        line.build_tracker()
        line.freeze_vars(['zeta'])
        particles = reference.copy()
        line.track(particles)
        assert particles.state[0] == 1
        xo.assert_allclose(particles.energy - reference.energy, 1e6, rtol=1e-8, atol=0)
        xo.assert_allclose(particles.zeta, reference.zeta, rtol=0, atol=0)


@pytest.mark.parametrize('model', (*REDUCED_MODELS, '_phase-resolved-frozen'))
def test_cavity_rf_model_frozen_coordinate_kills(model):
    """The reduced maps' generators move the transverse coordinates together: a
    line analysis that freezes one kills the particle."""
    cavity = xt.Cavity(model=model, length=5 * HALF_WAVE, voltage=5e6, frequency=FREQUENCY,
                       phase=1.2, counter_wave_amplitude=0.)
    line = xt.Line(elements={'rf': cavity})
    line.particle_ref = xt.Particles('proton', p0c=1e9)
    line.build_tracker()
    line.freeze_vars(['x'])
    particles = xt.Particles('proton', p0c=1e9, x=1e-3)
    line.track(particles)
    assert particles.state[0] == -61  # XT_RF_MODEL_NOT_SUPPORTED



def test_cavity_paraxial_cache_per_species():
    """The paraxial steps are prepared once per call for the particles' field:
    in one bunch, a species of twice the charge tracks as it does alone."""
    cavity = xt.Cavity(model='_phase-resolved-paraxial', length=5 * HALF_WAVE, voltage=5e6,
                       frequency=FREQUENCY, phase=1.2, counter_wave_amplitude=0.)
    launch = dict(p0c=2e9, x=[1e-3, 1e-3], px=[1e-4, 1e-4])
    bunch = xt.Particles('proton', charge_ratio=[1., 2.], mass_ratio=[1., 1.], **launch)
    cavity.track(bunch)
    assert np.all(bunch.state == 1)
    for i, charge_ratio in enumerate((1., 2.)):
        alone = xt.Particles('proton', charge_ratio=charge_ratio, mass_ratio=1., **launch)
        cavity.track(alone)
        assert alone.state[0] == 1
        for name in ('x', 'px', 'y', 'py', 'zeta', 'delta'):
            assert getattr(bunch, name)[i] == getattr(alone, name)[0], name


@pytest.mark.parametrize('species, gamma, ratio', [('proton', 1.2, .1), ('electron', 200., .5)])
def test_cavity_frozen_default_accuracy(species, gamma, ratio):
    """The default count against the converged mesh, within 3e-4 of the kick
    and of the energy change off phase and off energy: slow protons, where the
    RF focusing sets the count, and electrons gaining half their energy."""
    exits = []
    for settings in ({}, dict(integrator='uniform', num_kicks=8000)):
        mass = xt.Particles(species, gamma0=gamma).mass0
        cavity = xt.Cavity(model='_phase-resolved-frozen', length=.5, voltage=ratio * gamma * mass,
                           frequency=FREQUENCY, phase=1.2, counter_wave_amplitude=0., **settings)
        particles = xt.Particles(species, gamma0=gamma, x=[0., 1e-3, 0., 0.],
                                 zeta=[0., 0., 1e-4, 0.], delta=[0., 0., 0., 1e-4])
        cavity.track(particles)
        assert np.all(particles.state == 1)
        exits.append(particles)
    default, converged = exits
    off_phase = converged.delta[2] - converged.delta[0]
    off_energy = converged.delta[3] - converged.delta[0]
    xo.assert_allclose(default.px[1], converged.px[1], rtol=3e-4, atol=0)
    xo.assert_allclose(default.delta[2] - default.delta[0], off_phase, rtol=0,
                       atol=3e-4 * abs(off_phase))
    xo.assert_allclose(default.delta[3] - default.delta[0], off_energy, rtol=0,
                       atol=3e-4 * abs(off_energy))


@pytest.mark.parametrize('integrator, num_kicks, faces', [
    ('uniform', 7, 1), ('yoshida-4', 5, 0)])
def test_cavity_frozen_backtracking(faces, integrator, num_kicks):
    """The inverse also holds for slow accelerating particles on coarse, odd meshes."""
    reference_particle = xt.Particles('proton', gamma0=1.2)
    cavity = xt.Cavity(model='_phase-resolved-frozen',
                       length=5 * reference_particle.beta0[0] * HALF_WAVE, voltage=3e7,
                       frequency=FREQUENCY, phase=1.1, counter_wave_amplitude=0.,
                       integrator=integrator, num_kicks=num_kicks,
                       _rf_edge_entry_active=faces, _rf_edge_exit_active=faces)
    line = xt.Line(elements={'rf': cavity})
    line.particle_ref = reference_particle
    start = xt.Particles('proton', gamma0=1.2, x=[1e-2, -3e-3], px=[1e-3, 0.],
                         y=[2e-3, 5e-3], py=[0., -1e-3], zeta=[1e-3, 0.], delta=[0., 1e-3])
    particles = start.copy()

    line.track(particles)
    assert max(abs(particles.px - start.px)) > 1e-6
    line.track(particles, backtrack=True)
    for name in ('x', 'px', 'y', 'py', 'zeta', 'delta'):
        xo.assert_allclose(getattr(particles, name), getattr(start, name), rtol=0, atol=1e-14)
