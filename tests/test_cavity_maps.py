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
def test_cavity_rf_model_stopped_particle_lost(model):
    """1 MeV protons against 5 MV, a field static over their transit."""
    cavity = xt.Cavity(model=model, length=.5, voltage=5e6, frequency=1e5, phase=-np.pi / 2)
    particles = xt.Particles('proton', kinetic_energy0=1e6, x=[0., 1e-3])
    cavity.track(particles)
    assert np.all(particles.state == -61)  # no resolved forward trajectory


@pytest.mark.parametrize('model, species, gamma, half_waves, voltage, amplitude', [
    ('_phase-resolved', 'electron', 400., 5., 5e6, 1.),
    ('_phase-averaged', 'electron', 400., 5., 5e6, 1.),
    ('_phase-averaged', 'electron', 400., .2, 5e6, 1.),
    ('_phase-resolved-paraxial', 'electron', 400., 5., 5e6, 1.),
    ('_phase-resolved-paraxial', 'electron', 400., 5., 5e6, 0.),
    ('_phase-resolved-paraxial', 'electron', 5.9095, 2., 1.842e6, 1.),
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


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('faces', [1, 0], ids=['hard faces', 'open faces'])
@pytest.mark.parametrize('counter_wave_amplitude', [0., 1.], ids=['travelling', 'standing'])
def test_cavity_rf_model_backtracking(counter_wave_amplitude, faces, model):
    cavity = xt.Cavity(model=model, length=5 * HALF_WAVE, voltage=5e6, frequency=FREQUENCY,
                       phase=1.2, n_cells=5, counter_wave_amplitude=counter_wave_amplitude,
                       _rf_edge_entry_active=faces, _rf_edge_exit_active=faces)
    line = xt.Line(elements={'rf': cavity})
    line.particle_ref = xt.Particles('electron', gamma0=20.)
    start = xt.Particles('electron', gamma0=20., x=[1e-2, -3e-3], px=[1e-3, 0.],
                         y=[2e-3, 5e-3], py=[0., -1e-3], zeta=[1e-3, 0.], delta=[0., 1e-3])
    particles = start.copy()

    line.track(particles)
    assert max(abs(particles.px - start.px)) > 1e-5
    line.track(particles, backtrack=True)
    for name in ('x', 'px', 'y', 'py', 'zeta', 'delta'):
        xo.assert_allclose(getattr(particles, name), getattr(start, name), rtol=0, atol=1e-14)


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('counter_wave_amplitude', [0., 1.], ids=['travelling', 'standing'])
def test_cavity_rf_model_symplectic(counter_wave_amplitude, model):
    """Electrons at gamma 20 off axis: the Jacobian M of the map in the canonical
    coordinates, by central differences, keeps the symplectic form, M^T S M = S."""
    cavity = xt.Cavity(model=model, length=5 * HALF_WAVE, voltage=5e6, frequency=FREQUENCY,
                       phase=1.2, n_cells=5, counter_wave_amplitude=counter_wave_amplitude)
    line = xt.Line(elements={'rf': cavity})
    line.particle_ref = xt.Particles('electron', gamma0=20.)
    canonical = ('x', 'px', 'y', 'py', 'zeta', 'pzeta')
    start = dict(x=1e-3, px=2e-4, y=-1e-3, py=1e-4, zeta=1e-3, pzeta=1e-3)
    step = 1e-6
    columns = []
    for name in canonical:
        ends = []
        for sign in (1, -1):
            particles = line.build_particles(**{**start, name: start[name] + sign * step})
            line.track(particles)
            ends.append(np.array([getattr(particles, n)[0] for n in canonical]))
        columns.append((ends[0] - ends[1]) / (2 * step))
    jacobian = np.array(columns).T
    form = np.kron(np.eye(3), [[0., 1.], [-1., 0.]])
    assert np.max(abs(jacobian - np.eye(6))) > 1e-3
    xo.assert_allclose(jacobian.T @ form @ jacobian, form, rtol=0, atol=5e-9)


@pytest.mark.parametrize('model', MODELS)
def test_cavity_rf_model_taper_pass(model):
    """The compensation taper flag does not change a cavity's map."""
    cavity = xt.Cavity(length=5 * HALF_WAVE, voltage=5e6, frequency=FREQUENCY, phase=1.2,
                       counter_wave_amplitude=0., model=model, integrator='yoshida-6')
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


@pytest.mark.parametrize('model', MODELS)
def test_cavity_rf_model_harmonic(model):
    """A harmonic-locked cavity is the same cavity, with the same steps, at the
    frequency it locks to."""
    circumference, harmonic = 100., 300
    reference = xt.Particles('electron', p0c=1e10)
    exits = []
    for clock in (dict(harmonic=harmonic, frequency=0.),
                  dict(frequency=harmonic * reference.beta0[0] * clight / circumference)):
        cavity = xt.Cavity(model=model, length=1., voltage=5e6, phase=1.2, **clock)
        line = xt.Line(elements={'rf': cavity, 'rest': xt.Drift(length=circumference - 1.)})
        line.particle_ref = reference.copy()
        particles = line.build_particles(x=1e-3, px=1e-4, zeta=1e-3, delta=1e-4)
        line.track(particles, ele_start=0, ele_stop=1)
        exits.append(particles)
    for name in ('x', 'px', 'y', 'py', 'zeta', 'delta'):
        xo.assert_allclose(getattr(exits[0], name), getattr(exits[1], name), rtol=0, atol=1e-13)


@pytest.mark.parametrize('model', REDUCED_MODELS)
def test_cavity_rf_model_frozen_coordinate_kills(model):
    """The reduced maps' generators move the transverse coordinates together: a
    line analysis that freezes one kills the particle."""
    cavity = xt.Cavity(model=model, length=5 * HALF_WAVE, voltage=5e6, frequency=FREQUENCY,
                       phase=1.2)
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
    for i, charge_ratio in enumerate((1., 2.)):
        alone = xt.Particles('proton', charge_ratio=charge_ratio, mass_ratio=1., **launch)
        cavity.track(alone)
        for name in ('x', 'px', 'y', 'py', 'zeta', 'delta'):
            assert getattr(bunch, name)[i] == getattr(alone, name)[0], name
