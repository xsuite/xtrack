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
from xtrack.twiss import radiation as twiss_radiation
from xobjects.test_helpers import for_all_test_contexts, fix_random_seed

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



@pytest.mark.parametrize('strength', [0., 1e-4])
def test_weak_mean_radiation_record(strength):
    length = .3
    element = xt.Quadrupole(length=length, k1=strength, num_multipole_kicks=64)
    transverse = dict(x=.001)
    h_perp = strength * transverse['x']

    line = xt.Line(elements=[element],
                   particle_ref=xt.Particles('electron', p0c=20e9))
    line.build_tracker()
    line.configure_radiation(model='mean')
    p = line.build_particles(delta=.001, **transverse)
    q = p.copy()
    line.track(q)
    line.tracker.track_flags.XS_FLAG_SR_RECORD_MEAN = True
    record = line.start_internal_logging_for_elements_of_type(type(element), capacity=1024)
    line.track(p)
    assert p.state[0] == 1
    assert record._index.num_recorded > 0
    losses = record.photon_energy[:record._index.num_recorded]
    assert np.all(losses >= 0)
    if strength == 0.:
        assert np.all(losses == 0.)
    else:
        gamma0 = p.gamma0[0]
        gamma = 1.001 * gamma0
        r0 = qe / (4 * np.pi * epsilon_0 * p.mass0)
        expected = (2. / 3. * r0 * p.mass0 * gamma**2
                    * (p.p0c[0] / p.mass0)**2 * h_perp**2 * length)
        # In these weak fields the changes in trajectory and the path-length
        # correction are below 1e-5.
        xo.assert_allclose(losses.sum(), expected, rtol=1e-4, atol=0.)
        res = twiss_radiation._get_eneloss_and_damping_rates(
            line.build_particles(delta=.001, **transverse),
            .999 * np.eye(6), None, None, None, None, 1., line, 'full')
        xo.assert_allclose(res['energy_loss'], expected, rtol=1e-4, atol=0.)
    for key in ('x', 'px', 'y', 'py', 'zeta', 'delta', 'ptau', 'state'):
        assert np.array_equal(getattr(p, key), getattr(q, key))


@pytest.mark.parametrize('mode', ['kick', 'scale'])
def test_mean_radiation_record_replay(mode):
    line = xt.Line(elements=[xt.Multipole(length=.3, knl=[0., .03])],
                   particle_ref=xt.Particles('electron', p0c=20e9))
    if mode == 'scale':
        line.config.XTRACK_SYNRAD_SCALE_SAME_AS_FIRST = True
    line.build_tracker()
    line.configure_radiation(model='mean')
    line.tracker.track_flags.XS_FLAG_SR_KICK_SAME_AS_FIRST = mode == 'kick'
    line.tracker.track_flags.XS_FLAG_SR_RECORD_MEAN = True
    record = line.start_internal_logging_for_elements_of_type(xt.Multipole, capacity=16)
    p = line.build_particles(delta=[.001, .001], x=[.001, 0.])
    ptau_before = p.ptau.copy()
    line.track(p)
    losses = record.photon_energy[:record._index.num_recorded]
    ids = record.particle_id[:record._index.num_recorded]
    assert np.all(p.state == 1)
    assert record._index.num_recorded == 2
    assert losses[ids == 0][0] > 0.
    expected = max(0., (ptau_before[1] - p.ptau[1]) * p.p0c[1])
    assert expected > 0.
    xo.assert_allclose(losses[ids == 1], expected, atol=1.e-9, rtol=0.)


def test_mean_radiation_record_uses_particle_energy():
    element = xt.Multipole(length=.3, knl=[.01])
    launch = dict(x=.003, px=.001)
    line = xt.Line(elements=[element],
                   particle_ref=xt.Particles('electron', p0c=45e9))
    line.build_tracker()
    line.configure_radiation(model='mean')
    line.tracker.track_flags.XS_FLAG_SR_RECORD_MEAN = True
    record = line.start_internal_logging_for_elements_of_type(type(element), capacity=1024)
    for mass_ratio in (1., 2.):
        p = xt.Particles('electron', p0c=45e9, chi=1.,
                         charge_ratio=mass_ratio, delta=0., **launch)
        q = p.copy()
        record._index.num_recorded = 0
        line.track(q)
        assert q.state[0] == 1
        loss = record.photon_energy[:record._index.num_recorded].sum()
        xo.assert_allclose(loss, (p.energy - q.energy)[0], rtol=1e-7, atol=0.)
        res = twiss_radiation._get_eneloss_and_damping_rates(
            p, .999 * np.eye(6), None, None, None, None, 1., line, 'full')
        xo.assert_allclose(res['energy_loss'], loss, rtol=1e-12, atol=0.)
        assert record._index.num_recorded == 1
        fraction = loss / (mass_ratio * p.p0c[0] * (1 + q.ptau[0]))
        xo.assert_allclose(res['partition_numbers'], -2 * np.log(.999) / fraction,
                           rtol=1e-12, atol=0.)


@for_all_test_contexts
def test_radiation_analysis_record_turn_uses_tracker_context(test_context, monkeypatch):
    line = xt.Line(elements=[xt.Multipole(length=.3, knl=[.01])],
                   particle_ref=xt.Particles('electron', p0c=45e9))
    line.build_tracker(_context=test_context)
    line.configure_radiation(model='mean')
    p = xt.Particles('electron', p0c=45e9, _context=xo.ContextCpu())
    track = line.track

    def check_context(particles, *args, **kwargs):
        assert particles._context is line._context
        return track(particles, *args, **kwargs)

    monkeypatch.setattr(line, 'track', check_context)
    res = twiss_radiation._get_eneloss_and_damping_rates(
        p, .999 * np.eye(6), None, None, None, None, 1., line, 'full')
    assert res['energy_loss'] > 0.


@pytest.mark.parametrize('form', ['thick slices', 'thin slices', 'RFMultipole'])
def test_radiation_analysis_counts_only_the_radiated_energy(form):
    """Only radiation enters U0: a decelerating Cavity, its slices and an RFMultipole
    give the same U0 and partition numbers. A user's record stays attached and empty."""
    result = {}
    for case in ('Cavity', form):
        line = xt.load(test_data_folder / 'clic_dr/line_for_taper.json')
        if case == 'RFMultipole':
            line.append('decelerating', xt.RFMultipole(
                voltage=20e6, frequency=2852 * clight / line.get_length(), phase=1.5 * np.pi,
                knl=[0.], ksl=[0.], pn=[0.], ps=[0.]))
        else:
            line.append('decelerating', xt.Cavity(length=1., voltage=20e6, harmonic=2852,
                                                  phase=1.5 * np.pi))
        if case.endswith('slices'):
            line.slice_thick_elements([xt.Strategy(None), xt.Strategy(
                xt.Teapot(4, mode=case.split()[0]), name='decelerating')])
        line.build_tracker()
        line.configure_radiation(model='mean')
        record = line.start_internal_logging_for_elements_of_type(
            xt.Multipole, capacity=1000)
        tw = line.twiss(radiation_analysis=True)
        multipole = next(ee for ee in line.element_dict.values()
                         if isinstance(ee, xt.Multipole))
        assert multipole.record is record
        line.track(tw.particle_on_co.copy())
        assert record._index.num_recorded == 0
        result[case] = tw

    assert result[form].energy_loss > 2e8
    xo.assert_allclose(result[form].energy_loss, result['Cavity'].energy_loss,
                       rtol=1e-6, atol=0)
    xo.assert_allclose(result[form].partition_numbers.sum(), 4, rtol=1e-4, atol=0)
    xo.assert_allclose(result[form].partition_numbers,
                       result['Cavity'].partition_numbers, rtol=1e-5, atol=0)


def test_radiation_analysis_counts_legacy_solenoid():
    with pytest.warns(FutureWarning, match='Solenoid.*deprecated'):
        solenoid = xt.Solenoid(length=2., ks=.1)
    line = xt.Line(elements=[solenoid])
    line.particle_ref = xt.Particles(p0c=45e9, mass0=xt.ELECTRON_MASS_EV)
    line.build_tracker()
    line.configure_radiation(model='mean')

    p = line.build_particles(x=.003, px=.001)
    p_out = p.copy()
    line.track(p_out)
    energy_loss = (p.energy - p_out.energy)[0]
    assert energy_loss > 0

    res = twiss_radiation._get_eneloss_and_damping_rates(
        p, .999 * np.eye(6), None, None, None, None, 1., line, 'full')
    xo.assert_allclose(res['energy_loss'], energy_loss, atol=0, rtol=1e-8)


@pytest.mark.parametrize('slicing', [None, 'thick', 'thin'])
def test_radiation_analysis_excludes_longitudinal_cavity_diffusion(slicing):
    line = xt.load(test_data_folder / 'clic_dr/line_for_taper.json')
    line.append('decelerating', xt.Cavity(length=1., voltage=20e6, harmonic=2852,
                                          phase=1.5 * np.pi, rot_y_rad=.01))
    if slicing is not None:
        line.slice_thick_elements([xt.Strategy(None), xt.Strategy(
            xt.Teapot(4, mode=slicing), name='decelerating')])
    line.build_tracker()
    line.configure_radiation(model='mean')
    tw = line.twiss(radiation_analysis=True)
    mask = np.char.startswith(tw.name[:-1].astype(str), 'decelerating')
    assert np.any(mask)
    assert np.all(tw.dl_radiation[mask] == 0.)


@pytest.mark.parametrize('element, model, slices, radiation_method', [
    (xt.Cavity, '_phase-resolved', 0, 'kick_as_co'),
    (xt.MagnetOverlappedCavity, '_phase-averaged', 2, 'full'),
    (xt.MagnetOverlappedCavity, '_phase-resolved-paraxial', 0, 'kick_as_co'),
    (xt.MagnetOverlappedCavity, '_phase-resolved-frozen', 2, 'full'),
    (xt.FieldExpansionCavity, '_phase-resolved', 2, 'kick_as_co'),
])
def test_equilibrium_emittance_with_rf_radiation(element, model, slices, radiation_method):
    # Isolate RF excitation in a periodic transport map with known damping.
    # A displaced standing wave radiates even if its net deflection is small.
    frequency = 1e9
    settings = dict(length=.3, voltage=50e6, frequency=frequency, phase=.1,
                    model=model, num_kicks=32, shift_x=-.003)
    if element is xt.MagnetOverlappedCavity:
        settings.update(knl=[.0001, .01], ks=.1)
    if model == '_phase-resolved-frozen':
        settings['counter_wave_amplitude'] = 0.
    if element is xt.FieldExpansionCavity:
        k = 2 * np.pi * frequency / clight
        settings.update(wave_numbers=[k, -k], amplitudes=[.5, .5])
    rf = element(**settings)
    ring = xt.LineSegmentMap(length=40., qx=.23, qy=.31, qs=.07,
        betx=10., bety=12., bets=20.,
        damping_rate_x=.001, damping_rate_px=.001, damping_rate_y=.001,
        damping_rate_py=.001, damping_rate_zeta=.002, damping_rate_pzeta=.002)
    line = xt.Line(elements={'rf': rf, 'ring': ring},
                   particle_ref=xt.Particles('electron', p0c=45e9))
    if slices:
        line.slice_thick_elements([xt.Strategy(None),
            xt.Strategy(xt.Teapot(slices, mode='thick'), name='rf')])
    line.build_tracker()
    line.configure_radiation(model='mean')
    tw = line.twiss(radiation_analysis=True, radiation_method=radiation_method,
                    matrix_stability_tol=.1)
    if element is xt.FieldExpansionCavity:
        tw_int = line.twiss(radiation_integrals=True, matrix_stability_tol=.1)
        rf_rows = np.char.startswith(tw_int.name.astype(str), 'rf..')
        assert np.sum(tw_int.rad_int_i2_integrand[rf_rows] * tw_int.length[rf_rows]) > 0.
    expected = np.sum(tw.n_dot_delta_kick_sq_ave * tw.dl_radiation / clight)
    assert expected > 0.
    assert tw.energy_loss > 0.
    assert tw.eq_gemitt_zeta > 0.

    n = 10000
    co = tw.particle_on_co
    p = line.build_particles(**{name: np.full(n, getattr(co, name)[0])
        for name in ('x', 'px', 'y', 'py', 'zeta', 'delta')})
    p._init_random_number_generator(seeds=np.arange(n) + 7)
    line.configure_radiation(model='quantum-kick')
    line.track(p, ele_stop='ring')
    assert np.all(p.state == 1)
    deviation = p.ptau - p.ptau.mean()
    variance = np.mean(deviation**2)
    error = np.sqrt((np.mean(deviation**4) - variance**2) / n)
    assert abs(variance - expected) < 5 * error

    if radiation_method == 'full':
        # Independent one-turn noise covariance, propagated by the damped
        # one-turn map. The cavity is short relative to the optical scales.
        from scipy.linalg import solve_discrete_lyapunov
        line.track(p, ele_start='ring')
        coords = np.array([getattr(p, name) for name in
                           ('x', 'px', 'y', 'py', 'zeta', 'pzeta')])
        # The variance test above checks the absolute stochastic normalisation.
        # Rescale the sampled one-turn covariance to remove its statistical
        # normalisation uncertainty when testing the optical transport.
        sigma = solve_discrete_lyapunov(tw.R_matrix, np.cov(coords) * expected / variance)
        np.testing.assert_allclose(tw.eq_beam_covariance_matrix.Sigma[0, 4:, 4:],
                                   sigma[4:, 4:], rtol=.05, atol=0.)


def test_rf_diffusion_normalisation_at_low_beta():
    # The straight dipole has the same curvature in either element. At low
    # beta the RF model's Lienard loss per unit path has the beta**3 factor
    # absent from the conventional ultrarelativistic magnetic estimate.
    gamma0 = 2.
    beta0 = np.sqrt(1. - gamma0**-2)
    excitation = []
    for element in (
        xt.Magnet(length=.01, knl=[.003], num_multipole_kicks=16,
                  integrator='uniform', edge_entry_active=False, edge_exit_active=False),
        xt.MagnetOverlappedCavity(length=.01, knl=[.003], voltage=0.,
            frequency=1e9, model='_phase-resolved', num_kicks=16,
            edge_entry_active=False, edge_exit_active=False),
    ):
        ring = xt.LineSegmentMap(length=40., qx=.23, qy=.31, qs=.07,
            betx=10., bety=12., bets=20.,
            damping_rate_x=.001, damping_rate_px=.001, damping_rate_y=.001,
            damping_rate_py=.001, damping_rate_zeta=.002, damping_rate_pzeta=.002)
        line = xt.Line(elements={'field': element, 'ring': ring},
                       particle_ref=xt.Particles('electron', gamma0=gamma0))
        line.build_tracker()
        line.configure_radiation(model='mean')
        tw = line.twiss(radiation_analysis=True, matrix_stability_tol=.1)
        excitation.append(tw.n_dot_delta_kick_sq_ave[0] * tw.dl_radiation[0] / clight)
    assert min(excitation) > 0.
    np.testing.assert_allclose(excitation[1], beta0**3 * excitation[0], rtol=2e-5, atol=0.)


def test_radiation_analysis_releases_its_record(monkeypatch):
    """Repeated analyses do not grow the io buffer; an error restores logging and flags."""
    line = xt.load(test_data_folder / 'clic_dr/line_for_taper.json')
    line.build_tracker()
    line.configure_radiation(model='mean')
    record = line.start_internal_logging_for_elements_of_type(xt.Multipole, capacity=1000)
    multipole = next(ee for ee in line.element_dict.values() if isinstance(ee, xt.Multipole))
    io_buffer = line.tracker.io_buffer
    in_use = lambda: io_buffer.capacity - sum(ch.end - ch.start for ch in io_buffer.chunks)

    line.twiss(radiation_analysis=True)
    used = in_use()
    for _ in range(3):
        line.twiss(radiation_analysis=True)
    assert in_use() == used

    start_internal_logging = twiss_radiation.start_internal_logging
    def start_then_fail(*args, **kwargs):
        start_internal_logging(*args, **kwargs)
        raise RuntimeError('record turn failed')
    monkeypatch.setattr(twiss_radiation, 'start_internal_logging', start_then_fail)
    with pytest.raises(RuntimeError, match='record turn failed'):
        line.twiss(radiation_analysis=True)
    assert multipole.record is record
    assert not line.tracker.track_flags.XS_FLAG_SR_RECORD_MEAN
    assert in_use() == used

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
