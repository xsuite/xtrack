# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2021.                 #
# ######################################### #

import pathlib

import numpy as np
from scipy.constants import c as clight
from scipy.constants import e as qe
from scipy.constants import epsilon_0, hbar

import xobjects as xo
import xpart as xp
import xtrack as xt
from xobjects.test_helpers import (
    allow_kernel_compilation, for_all_test_contexts, fix_random_seed)

import pytest

test_data_folder = pathlib.Path(
        __file__).parent.joinpath('../test_data').absolute()


@for_all_test_contexts
@pytest.mark.parametrize('thick', [False, True])
@fix_random_seed(645284)
def test_radiation(test_context, thick):

    print(f"Test {test_context.__class__}")

    ctx2np = test_context.nparray_from_context_array

    L_bend = 1.
    B_T = 2

    delta = 0
    particles_ave = xp.Particles(
            _context=test_context,
            p0c=5e9 / (1 + delta), # 5 GeV
            x=np.zeros(100000),
            px=1e-4,
            py=-1e-4,
            delta=delta,
            mass0=xp.ELECTRON_MASS_EV)
    particles_ave_0 = particles_ave.copy()
    gamma = ctx2np((particles_ave.energy/particles_ave.mass0))[0]
    gamma0 = ctx2np(particles_ave.gamma0)[0]
    particles_rnd = particles_ave.copy()
    particles_rnd_kick = particles_ave.copy()

    P0_J = ctx2np(particles_ave.p0c[0]) / clight * qe
    h_bend = B_T * qe / P0_J
    theta_bend = h_bend * L_bend

    if thick:
        dipole_ave = xt.Bend(length=L_bend, angle=theta_bend, k0_from_h=True,
                             radiation_flag=1, _context=test_context)
        dipole_rnd = xt.Bend(length=L_bend, angle=theta_bend, k0_from_h=True,
                             radiation_flag=2, _context=test_context)
        dipole_rnd_kick = xt.Bend(length=L_bend, angle=theta_bend,
                                  k0_from_h=True, radiation_flag=3,
                                  _context=test_context)
    else:
        dipole_ave = xt.Multipole(knl=[theta_bend], length=L_bend, hxl=theta_bend,
                                radiation_flag=1, _context=test_context)
        dipole_rnd = xt.Multipole(knl=[theta_bend], length=L_bend, hxl=theta_bend,
                                radiation_flag=2, _context=test_context)
        dipole_rnd_kick = xt.Multipole(knl=[theta_bend], length=L_bend,
                                hxl=theta_bend, radiation_flag=3,
                                _context=test_context)

    dct_ave_before = particles_ave.to_dict()
    dct_rng_before = particles_rnd.to_dict()

    particles_ave._init_random_number_generator()
    particles_rnd._init_random_number_generator()
    particles_rnd_kick._init_random_number_generator()

    dipole_ave.track(particles_ave)
    dipole_rnd.track(particles_rnd)
    dipole_rnd_kick.track(particles_rnd_kick)

    dct_ave = particles_ave.to_dict()
    dct_rng = particles_rnd.to_dict()
    dct_rng_kick = particles_rnd_kick.to_dict()

    xo.assert_allclose(dct_ave['delta'], np.mean(dct_rng['delta']),
                    atol=0, rtol=5e-3)
    xo.assert_allclose(dct_ave['delta'], np.mean(dct_rng_kick['delta']),
                    atol=0, rtol=5e-3)

    rho_0 = L_bend/theta_bend
    mass0_kg = (dct_ave['mass0']*qe/clight**2)
    r0 = qe**2/(4*np.pi*epsilon_0*mass0_kg*clight**2)
    Ps = (2 * r0 * clight * mass0_kg * clight**2 * gamma0**2 * gamma**2)/(3*rho_0**2) # W

    Delta_E_eV = -Ps*(L_bend/clight) / qe
    Delta_E_trk = (dct_ave['pzeta']-dct_ave_before['pzeta'])*dct_ave['beta0']*dct_ave['p0c']

    xo.assert_allclose(Delta_E_eV, Delta_E_trk, atol=0, rtol=4e-5)

    # Check photons
    line=xt.Line(elements=[
                xt.Drift(length=1.0),
                xt.Multipole(knl=[theta_bend], length=L_bend, hxl=theta_bend),
                xt.Drift(length=1.0),
                xt.Multipole(knl=[theta_bend], length=L_bend, hxl=theta_bend)
                ])
    line.build_tracker(_context=test_context)
    line.configure_radiation(model='quantum')

    sum_photon_energy = 0
    sum_photon_energy_sq = 0
    tot_n_recorded = 0
    for iter in range(10):
        record_capacity = int(10e6)
        record = line.start_internal_logging_for_elements_of_type(xt.Multipole,
                                                                    capacity=record_capacity)
        particles_test = particles_ave_0.copy()
        particles_test_before = particles_test.copy()
        line.track(particles_test)

        particles_test.move(xo.context_default)
        particles_test_before.move(xo.context_default)
        particles_ave.move(xo.context_default)
        record.move(xo.context_default)

        Delta_E_test = (particles_test.ptau - particles_test_before.ptau
                                                            )*particles_test.p0c
        n_recorded = record._index.num_recorded
        assert n_recorded < record_capacity
        xo.assert_allclose(-np.sum(Delta_E_test),
                        np.sum(record.photon_energy[:n_recorded]),
                        atol=0, rtol=1e-6)

        sum_photon_energy += np.sum(record.photon_energy[:n_recorded])
        sum_photon_energy_sq += np.sum(record.photon_energy[:n_recorded]**2)
        tot_n_recorded += n_recorded

    p0_J = particles_ave.p0c[0] / clight * qe
    B_T = p0_J / qe / rho_0
    mass_0_kg = particles_ave.mass0 * qe / clight**2
    E_crit_J = 3 * qe * hbar * gamma**2 * B_T / (2 * mass_0_kg)

    E_ave_J = 8 * np.sqrt(3) / 45 * E_crit_J
    E_ave_eV = E_ave_J / qe

    E_sq_ave_J = 11 / 27 * E_crit_J**2
    E_sq_ave_eV = E_sq_ave_J / qe**2

    mean_photon_energy = sum_photon_energy / tot_n_recorded
    mean_photon_energy_sq = sum_photon_energy_sq / tot_n_recorded
    std_photon_energy = np.sqrt(mean_photon_energy_sq - mean_photon_energy**2)

    xo.assert_allclose(mean_photon_energy, E_ave_eV, rtol=1e-2, atol=0)
    xo.assert_allclose(std_photon_energy,
                      np.sqrt(E_sq_ave_eV - E_ave_eV**2), rtol=2e-3, atol=0)

    line.configure_radiation(model='quantum-kick')
    record = line.start_internal_logging_for_elements_of_type(
        xt.Multipole, capacity=record_capacity)
    particles_test = particles_ave_0.copy()
    particles_test_before = particles_test.copy()
    line.track(particles_test)

    particles_test.move(xo.context_default)
    particles_test_before.move(xo.context_default)
    record.move(xo.context_default)

    Delta_E_test = (particles_test.ptau - particles_test_before.ptau
                                                        )*particles_test.p0c
    assert -np.sum(Delta_E_test) > 0
    assert record._index.num_recorded == 0


def test_radiation_analysis_with_decelerating_cavity():
    env = xt.load([test_data_folder / 'sps_thick/sps.seq',
                   test_data_folder / 'sps_thick/lhc_q20.str'])
    line = env.sps

    line.particle_ref = xt.Particles(
        mass0=xt.ELECTRON_MASS_EV, q0=-1, p0c=50e9)
    line.cycle('bpv.11706', inplace=True)

    voltage = 250e6
    num_cavities = 6
    env['actcse.31632'].voltage = voltage * 10 / num_cavities
    env['actcse.31632'].frequency = 3e6
    env['actcse.31632'].phase = np.pi

    for index in range(1, num_cavities + 1):
        env.new(f'cav{index}', 'actcse.31632', length=0)

    line.insert([
        env.place('cav1', at='bpv.11706'),
        env.place('cav2', at='bpv.21508'),
        env.place('cav3', at='bpv.31508'),
        env.place('cav4', at='bpv.41508'),
        env.place('cav5', at='bpv.51508'),
        env.place('cav6', at='bpv.61508'),
    ])

    line.configure_radiation(model='mean')
    twiss_accelerating = line.twiss(radiation_analysis=True)

    env['cav4'].phase -= np.pi
    twiss_one_decelerating = line.twiss(radiation_analysis=True)

    xo.assert_allclose(
        twiss_accelerating.energy_loss,
        twiss_one_decelerating.energy_loss,
        rtol=0.01,
    )
    xo.assert_allclose(
        twiss_accelerating.partition_numbers.sum(), 4, rtol=1e-4)
    xo.assert_allclose(
        twiss_one_decelerating.partition_numbers.sum(), 4, rtol=1e-4)


@for_all_test_contexts
@pytest.mark.parametrize('model', ['mean', 'quantum', 'quantum-kick'])
def test_radiated_energy_accumulation(test_context, model):
    line = xt.Line(elements=[
        xt.Multipole(length=1., knl=[.01], hxl=.01),
        xt.Drift(length=.2),
        xt.Multipole(length=1., knl=[.01], hxl=.01),
    ])
    line.particle_ref = xt.Particles('electron', p0c=10e9)
    line.build_tracker(_context=test_context)
    line.configure_radiation(model=model)

    n_part = 128
    p = line.build_particles(x=np.zeros(n_part), delta=.01)
    p.cumulative_radiated_energy = 2.
    p._init_random_number_generator(seeds=np.arange(n_part, dtype=np.uint32) + 1234)
    ctx2np = test_context.nparray_from_context_array
    energy_before = ctx2np(p.energy).copy()

    line.track(p, turn_by_turn_monitor='ONE_TURN_EBE')
    cumulative_energy = line.record_last_track.cumulative_radiated_energy
    radiated_energy = cumulative_energy[:, -1] - cumulative_energy[:, 0]

    assert np.all(cumulative_energy[:, 0] == 2.)
    assert np.any(radiated_energy > 0.)
    assert np.all(np.diff(cumulative_energy, axis=1) >= 0.)
    assert np.array_equal(cumulative_energy[:, 1], cumulative_energy[:, 2])
    xo.assert_allclose(radiated_energy, energy_before - ctx2np(p.energy),
                       rtol=1e-7, atol=1e-4)
    assert np.all(ctx2np(p.cumulative_radiated_energy) == 0.)


@for_all_test_contexts
@pytest.mark.parametrize('strength', [0., 1e-4])
def test_weak_mean_radiated_energy(test_context, strength):
    line = xt.Line(elements=[xt.Quadrupole(
        length=.3, k1=strength, num_multipole_kicks=64)])
    line.particle_ref = xt.Particles('electron', p0c=20e9)
    line.build_tracker(_context=test_context)
    line.configure_radiation(model='mean')
    p = line.build_particles(x=.001, delta=.001)
    ctx2np = test_context.nparray_from_context_array
    gamma = 1.001 * ctx2np(p.gamma0)[0]
    r0 = qe / (4 * np.pi * epsilon_0 * p.mass0)
    expected = (2. / 3. * r0 * p.mass0 * gamma**2
                * (ctx2np(p.p0c)[0] / p.mass0)**2 * (strength * .001)**2 * .3)
    line.track(p, turn_by_turn_monitor='ONE_TURN_EBE')
    radiated_energy = line.record_last_track.cumulative_radiated_energy[0, -1]
    xo.assert_allclose(radiated_energy, expected, rtol=1e-4, atol=0.)


@pytest.mark.parametrize('radiation_method', ['kick_as_co', 'scale_as_co'])
@allow_kernel_compilation
def test_reference_radiation_requires_serial_cpu(radiation_method):
    context = xo.ContextCpu(omp_num_threads=2)
    line = xt.Line(elements=[xt.Quadrupole(length=1., k1=1.)])
    line.build_tracker(_context=context, compile=False)
    line.configure_radiation(model='mean')
    line.config.XTRACK_SYNRAD_SCALE_SAME_AS_FIRST = radiation_method == 'scale_as_co'
    line.tracker.track_flags.XS_FLAG_SR_KICK_SAME_AS_FIRST = radiation_method == 'kick_as_co'
    particles = xt.Particles(_context=context, p0c=45.6e9, x=[1e-3, 1e-3])

    with pytest.raises(ValueError, match='require a serial CPU context'):
        line.track(particles)


@pytest.mark.parametrize('radiation_method', ['kick_as_co', 'scale_as_co'])
@allow_kernel_compilation
def test_reference_radiation_integration_slices(radiation_method):
    line = xt.Line(elements={
        'bend': xt.Bend(length=1., angle=.01, edge_entry_angle=.003),
        'quad': xt.Quadrupole(length=1., k1=1., edge_entry_active=True),
        'sext': xt.Sextupole(length=1., k2=1000., edge_entry_active=True),
        'rbend': xt.RBend(length_straight=1., angle=.01, rbend_model='straight-body'),
        'drift': xt.Quadrupole(length=1., k1=0.),
    })
    line.particle_ref = xt.Particles('positron', p0c=45.6e9)
    line.build_tracker(_context=xo.ContextCpu(), compile=False)
    line.configure_radiation(model='mean')

    for integrator in ['uniform', 'yoshida-4', 'yoshida-6', 'yoshida-8', 'adaptive', 'teapot']:
        for element in line.elements:
            element.integrator = integrator
            element.num_multipole_kicks = 30
        for taper_from_delta in [False, True]:
            line.tracker.track_flags.XS_FLAG_SR_TAPER = taper_from_delta
            for name in line.element_names:
                initial = line.build_particles(
                    x=[1e-3, 1e-3], px=[1e-4, 1e-4], y=[2e-4, 2e-4], delta=[.002, .002])
                expected = initial.copy()
                line.config.XTRACK_SYNRAD_SCALE_SAME_AS_FIRST = False
                line.tracker.track_flags.XS_FLAG_SR_KICK_SAME_AS_FIRST = False
                line.track(expected, ele_start=name, num_elements=1)

                particles = initial.copy()
                line.config.XTRACK_SYNRAD_SCALE_SAME_AS_FIRST = radiation_method == 'scale_as_co'
                line.tracker.track_flags.XS_FLAG_SR_KICK_SAME_AS_FIRST = (
                    radiation_method == 'kick_as_co')
                line.track(particles, ele_start=name, num_elements=1)

                assert np.all(particles.state == 1)
                for coord in ['x', 'px', 'y', 'py', 'zeta', 'delta', 's']:
                    actual = getattr(particles, coord)
                    # Identical particles must stay identical. The reference particle
                    # must also follow the same trajectory as in ordinary radiation.
                    xo.assert_allclose(actual, actual[0], rtol=1e-12, atol=2e-14)
                    xo.assert_allclose(actual[0], getattr(expected, coord)[0],
                                       rtol=1e-12, atol=2e-14)


@pytest.mark.parametrize('radiation_method', ['kick_as_co', 'scale_as_co'])
@allow_kernel_compilation
def test_radiated_energy_as_co(radiation_method):
    # Only the first particle accumulates its physical radiation loss.
    line = xt.Line(elements=[
        xt.Bend(length=1., angle=.01, num_multipole_kicks=8),
        xt.Drift(length=.2),
        xt.Bend(length=.7, angle=-.006, num_multipole_kicks=6),
    ])
    line.particle_ref = xt.Particles('electron', p0c=10e9)
    if radiation_method == 'scale_as_co':
        line.config.XTRACK_SYNRAD_SCALE_SAME_AS_FIRST = True
    line.build_tracker(_context=xo.ContextCpu())
    line.configure_radiation(model='mean')
    line.tracker.track_flags.XS_FLAG_SR_KICK_SAME_AS_FIRST = (
        radiation_method == 'kick_as_co')
    p = line.build_particles(delta=[0., .01, -.02], x=[0., .001, -.002])
    p.cumulative_radiated_energy = 2.
    energy_before = p.energy[0]
    line.track(p, turn_by_turn_monitor='ONE_TURN_EBE')
    cumulative_energy = line.record_last_track.cumulative_radiated_energy
    assert np.all(p.state == 1)
    assert np.all(cumulative_energy[:, 0] == 2.)
    assert cumulative_energy[0, 1] > 2.
    assert cumulative_energy[0, 2] == cumulative_energy[0, 1]
    assert cumulative_energy[0, 3] > cumulative_energy[0, 2]
    radiated_energy = cumulative_energy[0, -1] - 2.
    xo.assert_allclose(radiated_energy, energy_before - p.energy[0],
                       rtol=1e-7, atol=1e-4)
    assert np.all(np.isnan(cumulative_energy[1:, 1:]))
    assert np.all(p.cumulative_radiated_energy == 0.)


@pytest.mark.parametrize('form', ['thick slices', 'thin slices', 'RFMultipole'])
def test_radiation_analysis_counts_only_the_radiated_energy(form):
    result = {}
    for case in ('Cavity', form):
        line = xt.load(test_data_folder / 'clic_dr/line_for_taper.json')
        if case == 'RFMultipole':
            line.append('decelerating', xt.RFMultipole(
                voltage=20e6, frequency=2852 * clight / line.get_length(),
                phase=1.5 * np.pi, knl=[0.], ksl=[0.], pn=[0.], ps=[0.]))
        else:
            line.append('decelerating', xt.Cavity(length=1., voltage=20e6,
                                                  harmonic=2852, phase=1.5 * np.pi))
        if case.endswith('slices'):
            line.slice_thick_elements([xt.Strategy(None), xt.Strategy(
                xt.Teapot(4, mode=case.split()[0]), name='decelerating')])
        line.build_tracker(_context=xo.ContextCpu())
        line.configure_radiation(model='mean')
        tw = line.twiss(radiation_analysis=True)
        xo.assert_allclose(tw.energy_loss, tw.cumulative_radiated_energy[-1],
                           rtol=1e-14, atol=0.)
        result[case] = tw

    assert result[form].energy_loss > 2e8
    xo.assert_allclose(result[form].energy_loss, result['Cavity'].energy_loss,
                       rtol=1e-6, atol=0.)
    xo.assert_allclose(result[form].partition_numbers.sum(), 4, rtol=1e-4, atol=0.)
    xo.assert_allclose(result[form].partition_numbers,
                       result['Cavity'].partition_numbers, rtol=1e-5, atol=0.)


def test_radiation_analysis_preserves_loss_at_line_boundary():
    line = xt.load(test_data_folder / 'clic_dr/line_for_taper.json')
    line.build_tracker(_context=xo.ContextCpu())
    line.configure_radiation(model='mean')
    tw = line.twiss(radiation_analysis=True)
    losses = np.diff(tw.cumulative_radiated_energy)
    radiating = np.flatnonzero(losses > 0.)
    i_start = radiating[len(radiating) // 2] + 1
    start = tw.name[i_start]
    wrapped = line.twiss(start=start, radiation_analysis=True)
    xo.assert_allclose(np.diff(wrapped.cumulative_radiated_energy),
                       np.r_[losses[i_start:], losses[:i_start]],
                       rtol=1e-12, atol=1e-6)

    # Move a radiating element to the end, immediately before the turn reset.
    line.cycle(start, inplace=True)
    cycled = line.twiss(radiation_analysis=True)
    assert np.diff(cycled.cumulative_radiated_energy)[-1] > 0.
    xo.assert_allclose(cycled.energy_loss, tw.energy_loss, rtol=1e-6, atol=0.)


def test_equilibrium_emittance_full_matches_lyapunov(monkeypatch):
    from scipy.linalg import solve_discrete_lyapunov
    import xtrack.twiss.radiation as rad_mod

    def rot2d(phi):
        return np.array([[np.cos(phi), np.sin(phi)],
                         [-np.sin(phi), np.cos(phi)]])

    rng = np.random.default_rng(42)
    n_elem = 20
    n = n_elem + 1

    # Coupled, damped 6x6 element-by-element maps with periodic frame twist.
    RR_ebe = np.zeros((n, 6, 6))
    RR_ebe[0] = np.eye(6)
    A_base = np.eye(6)
    A_base[0, 0] = np.sqrt(20.0)
    A_base[1, 1] = 1.0 / np.sqrt(20.0)
    A_base[1, 0] = -0.3
    A_base[2, 2] = np.sqrt(10.0)
    A_base[3, 3] = 1.0 / np.sqrt(10.0)
    A_base[3, 2] = 0.2
    A_base[4, 4] = np.sqrt(50.0)
    A_base[5, 5] = 1.0 / np.sqrt(50.0)
    A_base[0, 5] = 1.5
    A_base[1, 5] = 0.08
    A_base[4, 0] = -0.08
    A_base[4, 1] = -1.5
    A_base[0, 2] = 0.06
    A_base[1, 3] = 0.06
    A_base_inv = np.linalg.inv(A_base)

    for ii in range(n_elem):
        D_blk = np.zeros((6, 6))
        D_blk[0:2, 0:2] = np.exp(-0.011 / n_elem) * rot2d(2 * np.pi * 0.23 / n_elem)
        D_blk[2:4, 2:4] = np.exp(-0.012 / n_elem) * rot2d(2 * np.pi * 0.37 / n_elem)
        D_blk[4:6, 4:6] = np.exp(-0.022 / n_elem) * rot2d(2 * np.pi * 0.04 / n_elem)
        G = np.eye(6)
        G[0, 5] = 0.4 * np.sin(2 * np.pi * ii / n_elem)
        G[2, 5] = 0.1 * np.cos(2 * np.pi * ii / n_elem)
        G_next = np.eye(6)
        G_next[0, 5] = 0.4 * np.sin(2 * np.pi * (ii + 1) / n_elem)
        G_next[2, 5] = 0.1 * np.cos(2 * np.pi * (ii + 1) / n_elem)
        R_ii = G_next @ A_base @ D_blk @ A_base_inv @ np.linalg.inv(G)
        RR_ebe[ii + 1] = R_ii @ RR_ebe[ii]

    # Periodic non-zero slopes/ptau exercise the TT/TTinv frame transform.
    ang = np.linspace(0.0, 2.0 * np.pi, n)
    kin_px = 0.01 * np.sin(ang) + 0.003
    kin_py = 0.008 * np.cos(ang) - 0.002
    ptau = 0.004 * np.sin(2.0 * ang) - 0.001

    dl = np.full(n_elem, 10.0)
    n_dot = rng.uniform(0.0, 1e-6, size=n_elem)
    n_dot[3] = 0.0

    TT = np.zeros_like(RR_ebe)
    TT[:, 0, 0] = 1.0
    TT[:, 1, 1] = 1.0 - ptau
    TT[:, 1, 5] = -kin_px
    TT[:, 2, 2] = 1.0
    TT[:, 3, 3] = 1.0 - ptau
    TT[:, 3, 5] = -kin_py
    TT[:, 4, 4] = 1.0
    TT[:, 5, 5] = 1.0
    TTinv = np.linalg.inv(TT)
    TTinv0 = np.broadcast_to(TTinv[0:1], TTinv.shape).copy()
    RR_hat = TT @ RR_ebe @ TTinv0
    RR_hat_inv = np.linalg.inv(RR_hat)
    M = RR_hat[-1]
    d_delta_sq = n_dot * dl / clight
    DSigma = np.zeros_like(RR_hat)
    DSigma[:-1, 5, 5] = d_delta_sq

    D_fwd = np.zeros((6, 6))
    for ii in range(n_elem):
        if d_delta_sq[ii] > 0:
            to_end = M @ RR_hat_inv[ii]
            D_fwd += to_end @ DSigma[ii] @ to_end.T

    S_fwd_hat = solve_discrete_lyapunov(M, D_fwd)
    S_fwd = TTinv[0] @ S_fwd_hat @ TTinv[0].T
    _, W_inv, _, _ = xt.linear_normal_form.get_linear_normal_form(M)
    Sn_fwd = W_inv @ S_fwd_hat @ W_inv.T
    ex_fwd, ey_fwd, ez_fwd = (
        0.5 * (Sn_fwd[0, 0] + Sn_fwd[1, 1]),
        0.5 * (Sn_fwd[2, 2] + Sn_fwd[3, 3]),
        0.5 * (Sn_fwd[4, 4] + Sn_fwd[5, 5]),
    )

    class _DummyParticleObj:
        beta0 = np.array([1.0])
        gamma0 = np.array([25e9 / xt.ELECTRON_MASS_EV])

    class _DummyParticle:
        _xobject = _DummyParticleObj()

    class _DummyTwiss(dict):
        particle_on_co = _DummyParticle()

    dummy_tw = _DummyTwiss(
        kin_px=kin_px, kin_py=kin_py, ptau=ptau,
        name=np.array([f'e{ii}' for ii in range(n)]),
    )
    monkeypatch.setattr(
        rad_mod,
        '_extract_sr_distribution_properties',
        lambda tw: {
            'n_dot_delta_kick_sq_ave': np.concatenate([n_dot, [0.0]]),
            'dl_radiation': np.concatenate([dl, [0.0]]),
            'hx': np.zeros(n),
            'hy': np.zeros(n),
            'h0x': np.zeros(n),
            'h0y': np.zeros(n),
        },
    )

    res = rad_mod._get_equilibrium_emittance_full(dummy_tw, RR_ebe, 'full')
    xo.assert_allclose(res['eq_gemitt_x'], ex_fwd, rtol=1e-10, atol=0.0)
    xo.assert_allclose(res['eq_gemitt_y'], ey_fwd, rtol=1e-10, atol=0.0)
    xo.assert_allclose(res['eq_gemitt_zeta'], ez_fwd, rtol=1e-10, atol=0.0)

    Sigma = np.asarray(res['eq_beam_covariance_matrix']['Sigma'])
    S0_hat = TT[0] @ Sigma[0] @ TT[0].T
    xo.assert_allclose(
        S0_hat - M @ S0_hat @ M.T, D_fwd, rtol=1e-10, atol=1e-12 * np.linalg.norm(D_fwd))
    xo.assert_allclose(
        Sigma[0], S_fwd, rtol=1e-10, atol=1e-12 * np.linalg.norm(S_fwd))
    xo.assert_allclose(
        Sigma[-1], Sigma[0], rtol=1e-10, atol=1e-12 * np.linalg.norm(Sigma[0]))

    for ii in range(n_elem):
        S_ii_hat = TT[ii] @ Sigma[ii] @ TT[ii].T
        S_next_hat = TT[ii + 1] @ Sigma[ii + 1] @ TT[ii + 1].T
        R_ii = RR_hat[ii + 1] @ RR_hat_inv[ii]
        pred = R_ii @ (S_ii_hat + DSigma[ii]) @ R_ii.T
        xo.assert_allclose(
            S_next_hat, pred, rtol=1e-12, atol=1e-13 * np.linalg.norm(S_next_hat))


@for_all_test_contexts(excluding=('ContextCupy', 'ContextPyopencl'))
@pytest.mark.parametrize('thick', [False, True])
@fix_random_seed(8438475)
def test_ring_with_radiation(test_context, thick):

    from cpymad.madx import Madx

    # Import thick sequence
    mad = Madx(stdout=False)

    # CLIC-DR
    mad.call(str(test_data_folder.joinpath('clic_dr/sequence.madx')))
    mad.use('ring')

    # Twiss
    twthick = mad.twiss().dframe()

    # Emit
    mad.sequence.ring.beam.radiate = True
    mad.emit()
    mad_emit_table = mad.table.emit.dframe()
    mad_emit_summ = mad.table.emitsumm.dframe()

    # Makethin
    if not thick:
        mad.input(f'''
        select, flag=MAKETHIN, SLICE=4, thick=false;
        select, flag=MAKETHIN, pattern=wig, slice=1;
        select, flag=makethin, class=rfcavity, slice=1;
        MAKETHIN, SEQUENCE=ring, MAKEDIPEDGE=true;
        use, sequence=RING;
        ''')
        mad.use('ring')
    mad.twiss()

    # Build xtrack line
    line = xt.Line.from_madx_sequence(mad.sequence['RING'])
    line.set_particle_ref('electron', gamma0=mad.sequence.ring.beam.gamma)

    # Build tracker
    line.matrix_stability_tol = 1e-2
    line.build_tracker()

    line.configure_radiation(model='mean')

    # Twiss
    tw = line.twiss(radiation_analysis=True)

    # Checks
    met = mad_emit_table

    xo.assert_allclose(tw['energy_loss'], mad_emit_summ.u0.iloc[0]*1e9,
                    rtol=3e-3, atol=0)
    xo.assert_allclose(tw['damping_constants_s'][0],
        met[met.loc[:, 'parameter']=='damping_constant']['mode1'].iloc[0],
        rtol=5e-3, atol=0
        )
    xo.assert_allclose(tw['damping_constants_s'][1],
        met[met.loc[:, 'parameter']=='damping_constant']['mode2'].iloc[0],
        rtol=1e-3, atol=0
        )
    xo.assert_allclose(tw['damping_constants_s'][2],
        met[met.loc[:, 'parameter']=='damping_constant']['mode3'].iloc[0],
        rtol=5e-3, atol=0
        )

    xo.assert_allclose(tw['partition_numbers'][0],
        met[met.loc[:, 'parameter']=='damping_partion']['mode1'].iloc[0],
        rtol=5e-3, atol=0
        )
    xo.assert_allclose(tw['partition_numbers'][1],
        met[met.loc[:, 'parameter']=='damping_partion']['mode2'].iloc[0],
        rtol=1e-3, atol=0
        )
    xo.assert_allclose(tw['partition_numbers'][2],
        met[met.loc[:, 'parameter']=='damping_partion']['mode3'].iloc[0],
        rtol=5e-3, atol=0
        )

    line.configure_radiation(model='mean')
    part_co = line.find_closed_orbit()

    num_turns=1500
    num_parts=50

    par_for_emit = line.build_particles(
                                x_norm=num_parts*[0],
                                zeta=part_co.zeta[0], delta=part_co.delta[0],
                                _context=test_context
                                )

    # quantum radiation model
    line.discard_tracker()
    line.build_tracker(test_context)
    line.configure_radiation(model='quantum')

    par_for_emit_track = par_for_emit.copy()
    line.track(par_for_emit_track, num_turns=num_turns,
                turn_by_turn_monitor=True)
    mon = line.record_last_track

    xo.assert_allclose(np.std(mon.zeta[:, 750:]),
        np.sqrt(met[met.loc[:, 'parameter']=='emittance']['mode3'].iloc[0] * np.abs(tw['bets0'])),
        rtol=0.25, atol=0
        )

    xo.assert_allclose(np.std(mon.x[:, 750:]),
        np.sqrt(met[met.loc[:, 'parameter']=='emittance']['mode1'].iloc[0] * tw['betx'][0]),
        rtol=0.25, atol=0
        )

    assert np.all(mon.y[:] < 1e-15)

    # quantum-kick radiation model
    line.discard_tracker()
    line.build_tracker(test_context)
    line.configure_radiation(model='quantum-kick')

    par_for_emit_track = par_for_emit.copy()
    line.track(par_for_emit_track, num_turns=num_turns,
                turn_by_turn_monitor=True)
    mon = line.record_last_track

    xo.assert_allclose(np.std(mon.zeta[:, 750:]),
        np.sqrt(met[met.loc[:, 'parameter']=='emittance']['mode3'].iloc[0] * np.abs(tw['bets0'])),
        rtol=0.25, atol=0
        )

    xo.assert_allclose(np.std(mon.x[:, 750:]),
        np.sqrt(met[met.loc[:, 'parameter']=='emittance']['mode1'].iloc[0] * tw['betx'][0]),
        rtol=0.25, atol=0
        )

    assert np.all(mon.y[:] < 1e-15)

    # Test particles generation (with electrons)
    bunch_intensity = 1e11
    sigma_z = 5e-3
    n_part = int(5e5)
    nemitt_x = 0.5e-6
    nemitt_y = 0.5e-6

    line.discard_tracker()
    line.build_tracker(_context=xo.context_default)
    line.configure_radiation(model='mean')
    pgen = xp.generate_matched_gaussian_bunch(line=line,
            num_particles=n_part, total_intensity_particles=bunch_intensity,
            nemitt_x=nemitt_x, nemitt_y=nemitt_y, sigma_z=sigma_z,
            _context=test_context)

    assert pgen._buffer.context is test_context
    pgen.move(_context=xo.ContextCpu())

    xo.assert_allclose(np.std(pgen.x),
                    np.sqrt(tw['dx'][0]**2*np.std(pgen.delta)**2
                            + tw['betx'][0]*nemitt_x/mad.sequence.ring.beam.gamma),
                    atol=0, rtol=1e-2)

    xo.assert_allclose(np.std(pgen.y),
                    np.sqrt(tw['dy'][0]**2*np.std(pgen.delta)**2
                            + tw['bety'][0]*nemitt_y/mad.sequence.ring.beam.gamma),
                    atol=0, rtol=1e-2)

    xo.assert_allclose(np.std(pgen.zeta), sigma_z, atol=0, rtol=5e-3)
