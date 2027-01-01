import pathlib

import numpy as np
import pytest
import xobjects as xo
import xpart as xp
from numpy.testing import assert_allclose, assert_equal

from xobjects.test_helpers import for_all_test_contexts

import xtrack as xt


test_data_folder = pathlib.Path(
    __file__).parent.joinpath('../test_data').absolute()


def test_beam_stats_monitor_filling_scheme_compatibility_alias():
    legacy = xt.BeamStatsMonitor(
        filling_scheme=[1, 0, 1], bunch_spacing_zeta=5)
    assert np.array_equal(legacy.filled_slots, [0, 2])

    with pytest.raises(ValueError, match='Only one'):
        xt.BeamStatsMonitor(
            filling_pattern=[1, 0, 1], filling_scheme=[1, 0, 1],
            bunch_spacing_zeta=5)

    with pytest.raises(ValueError, match='only zero and one'):
        xt.BeamStatsMonitor(
            filling_pattern=[1, 0, 2], bunch_spacing_zeta=5)

    source_slots = np.array([2, 0], dtype=np.int64)
    monitor = xt.BeamStatsMonitor(
        filled_slots=source_slots, bunch_spacing_zeta=5)
    source_slots[:] = 1
    exposed_slots = monitor.filled_slots
    exposed_slots[:] = 1
    assert np.array_equal(monitor.filled_slots, [0, 2])


def _to_numpy(test_context, array):
    return test_context.nparray_from_context_array(array)


def _to_context_array(test_context, values):
    return test_context.nparray_to_context_array(np.asarray(values))


def _load_pimms_line_for_beam_stats():
    env = xt.load([
        test_data_folder / 'pimms/PIMMS.seq',
        test_data_folder / 'pimms/pimms_optics.str',
    ])
    line = env.pimms
    line.set_particle_ref('proton', kinetic_energy0=100e6)
    return line


def _load_pimms_line_with_cavity(harmonic):
    line = _load_pimms_line_for_beam_stats()
    line.insert(
        'pimms_cavity', xt.Cavity(harmonic=harmonic, voltage=10e3),
        at=0.001)
    return line


@for_all_test_contexts
def test_beam_stats_monitor_example_whole_beam_end_to_end(
        test_context):
    num_turns = 4
    total_intensity = 1e10
    line = _load_pimms_line_with_cavity(harmonic=7)

    monitor = xt.BeamStatsMonitor(
        start_at_turn=0,
        stop_at_turn=num_turns,
        stats=['num_particles', 'mean_x', 'mean_zeta', 'sigma_x'],
    )
    line.insert('beam_stats_monitor', monitor, at=0)
    line.discard_tracker()
    line.build_tracker(_context=test_context)

    np.random.seed(12345)
    particles = line.xpart.generate_matched_gaussian_bunch(
        _context=test_context,
        num_particles=40,
        total_intensity_particles=total_intensity,
        nemitt_x=1e-6,
        nemitt_y=1e-6,
        sigma_z=0.01,
    )

    line.track(particles, num_turns=num_turns)

    assert monitor.stats == (
        'num_particles', 'mean_x', 'mean_zeta', 'sigma_x')
    assert monitor.available_levels == ('beam',)
    assert monitor.default_level == 'beam'
    assert_equal(monitor.turns, np.arange(num_turns))
    assert monitor.mean_x.shape == (num_turns,)
    assert monitor.num_particles.shape == (num_turns,)
    assert_allclose(monitor.num_particles, total_intensity, rtol=1e-14)
    assert_allclose(
        monitor.get('mean_x', turn=1),
        monitor.mean_x[monitor.record_index(1)])
    assert np.all(np.isfinite(monitor.mean_x))
    assert np.all(monitor.sigma_x > 0)


@for_all_test_contexts
def test_beam_stats_monitor_example_bunch_by_bunch_end_to_end(
        test_context):
    num_turns = 3
    num_slots = 3
    bunch_intensity = 1e10
    line = _load_pimms_line_with_cavity(harmonic=num_slots)
    bunch_spacing_zeta = line.get_length() / num_slots
    filling_pattern = np.ones(num_slots, dtype=int)

    monitor = xt.BeamStatsMonitor(
        start_at_turn=0,
        stop_at_turn=num_turns,
        filling_pattern=filling_pattern,
        bunch_spacing_zeta=bunch_spacing_zeta,
        stats=['num_particles', 'mean_x', 'mean_zeta', 'sigma_x'],
    )
    line.insert('beam_stats_monitor', monitor, at=0)
    line.discard_tracker()
    line.build_tracker(_context=test_context)

    np.random.seed(12345)
    particles = line.xpart.generate_matched_gaussian_multibunch_beam(
        _context=test_context,
        filling_pattern=filling_pattern,
        bunch_num_particles=20,
        bunch_intensity_particles=bunch_intensity,
        nemitt_x=1e-8,
        nemitt_y=1e-8,
        sigma_z=0.01,
        bucket_length=bunch_spacing_zeta,
    )
    zeta = _to_numpy(test_context, particles.zeta)
    particles.x = _to_context_array(
        test_context,
        -1e-3 * np.sin(2 * np.pi * zeta
                        / (num_slots * bunch_spacing_zeta)))

    line.track(particles, num_turns=num_turns)

    assert monitor.available_levels == ('beam', 'bunch')
    assert monitor.default_level == 'bunch'
    assert_equal(monitor.selected_slots, np.arange(num_slots))
    assert_equal(monitor.turns, np.arange(num_turns))
    assert monitor.mean_x.shape == (num_turns, num_slots)
    assert_allclose(monitor.num_particles, bunch_intensity, rtol=1e-14)
    assert_allclose(
        monitor.get('num_particles', level='beam'),
        num_slots * bunch_intensity, rtol=1e-14)

    weighted_mean_x = (
        np.sum(monitor.mean_x * monitor.num_particles, axis=1)
        / np.sum(monitor.num_particles, axis=1))
    assert_allclose(
        monitor.get('mean_x', level='beam'), weighted_mean_x, rtol=1e-14)
    assert monitor.get('mean_x', slot=1).shape == (num_turns,)
    assert monitor.get('mean_x', turn=1, slot=[0, 2]).shape == (2,)


@for_all_test_contexts
def test_beam_stats_monitor_example_slice_by_slice_end_to_end(
        test_context):
    num_turns = 2
    num_slots = 2
    num_slices = 12
    bunch_intensity = 1e10
    zeta_range = (-5.0, 5.0)
    line = _load_pimms_line_with_cavity(harmonic=num_slots)
    bunch_spacing_zeta = line.get_length() / num_slots
    filling_pattern = np.ones(num_slots, dtype=int)

    monitor = xt.BeamStatsMonitor(
        start_at_turn=0,
        stop_at_turn=num_turns,
        filling_pattern=filling_pattern,
        selected_slots=[0, 1],
        bunch_spacing_zeta=bunch_spacing_zeta,
        zeta_range=zeta_range,
        num_slices=num_slices,
        stats=['num_particles', 'mean_x', 'mean_zeta', 'sigma_x'],
    )
    line.insert('beam_stats_monitor', monitor, at=0)
    line.discard_tracker()
    line.build_tracker(_context=test_context)

    np.random.seed(12345)
    particles = line.xpart.generate_matched_gaussian_multibunch_beam(
        _context=test_context,
        filling_pattern=filling_pattern,
        bunch_num_particles=80,
        bunch_intensity_particles=bunch_intensity,
        nemitt_x=1e-12,
        nemitt_y=1e-12,
        sigma_z=1.0,
        bucket_length=bunch_spacing_zeta,
    )
    zeta = _to_numpy(test_context, particles.zeta)
    x = _to_numpy(test_context, particles.x)
    particles.x = _to_context_array(
        test_context,
        x + 1e-3 * np.sin(2 * np.pi * zeta
                           / (0.3 * bunch_spacing_zeta)))

    line.track(particles, num_turns=num_turns)

    assert monitor.available_levels == ('beam', 'bunch', 'slice')
    assert monitor.default_level == 'slice'
    assert monitor.mean_x.shape == (num_turns, num_slots, num_slices)
    assert monitor.zeta_centers.shape == (num_slots, num_slices)
    assert monitor.get('mean_x', turn=1, slot=1).shape == (num_slices,)
    assert monitor.get('mean_x', level='bunch').shape == (num_turns, num_slots)
    assert monitor.get('mean_x', level='beam').shape == (num_turns,)
    assert_allclose(
        np.sum(monitor.num_particles, axis=2),
        monitor.get('num_particles', level='bunch'))
    assert_allclose(
        np.sum(monitor.num_particles, axis=(1, 2)),
        monitor.get('num_particles', level='beam'))
    assert np.all(monitor.get('num_particles', level='beam') > 0)


@for_all_test_contexts
def test_beam_stats_monitor_example_profiles_end_to_end(
        test_context):
    num_turns = 4
    num_particles = 120
    total_intensity = 1e10
    line = _load_pimms_line_with_cavity(harmonic=7)

    monitor = xt.BeamStatsMonitor(
        start_at_turn=0,
        stop_at_turn=num_turns,
        stats=['num_particles', 'mean_x', 'sigma_x'],
        profiles={
            'x': {'range': (-1.0, 1.0), 'num_bins': 16},
            'delta': {'range': (-0.1, 0.1), 'num_bins': 12},
        },
    )
    line.insert('beam_stats_monitor', monitor, at=0)
    mass0 = np.asarray(line.particle_ref.mass0).ravel()[0]
    p0c = np.asarray(line.particle_ref.p0c).ravel()[0]
    line.discard_tracker()
    line.build_tracker(_context=test_context)

    rng = np.random.default_rng(12345)
    particles = xt.Particles(
        _context=test_context,
        mass0=mass0,
        p0c=p0c,
        x=rng.normal(loc=4e-3, scale=1.5e-3, size=num_particles),
        px=rng.normal(loc=0.0, scale=0.2e-3, size=num_particles),
        y=rng.normal(loc=0.0, scale=1.0e-3, size=num_particles),
        py=rng.normal(loc=0.0, scale=0.2e-3, size=num_particles),
        zeta=rng.normal(loc=0.0, scale=0.01, size=num_particles),
        delta=rng.normal(loc=0.0, scale=0.8e-3, size=num_particles),
        weight=np.full(num_particles, total_intensity / num_particles),
    )

    line.track(particles, num_turns=num_turns)

    assert monitor.profile_coordinates == ('x', 'delta')
    assert monitor.profile_num_bins == {'x': 16, 'delta': 12}
    assert monitor.profiles['x'].shape == (num_turns, 16)
    assert monitor.profiles['delta'].shape == (num_turns, 12)
    assert monitor.mean_x.shape == (num_turns,)
    assert monitor.sigma_x.shape == (num_turns,)
    assert_allclose(monitor.num_particles, total_intensity, rtol=1e-14)
    assert_allclose(
        np.sum(monitor.profiles['x'], axis=1), monitor.num_particles)
    assert_allclose(
        np.sum(monitor.profiles['delta'], axis=1), monitor.num_particles)


@for_all_test_contexts
def test_beam_stats_monitor_example_coasting_end_to_end(
        test_context):
    num_turns = 3
    num_slices = 16
    num_particles = 160
    total_intensity = 1e10
    amplitude_x = 1e-3
    modulation_phase = 0.3
    line = _load_pimms_line_for_beam_stats()

    tw = line.twiss(method='4d')
    qx = tw.qx
    betx = tw.betx[0]
    alfx = tw.alfx[0]

    monitor = xt.BeamStatsMonitor(
        start_at_turn=0,
        stop_at_turn=num_turns,
        coasting=True,
        num_slices=num_slices,
        stats=['num_particles', 'mean_x', 'mean_zeta'],
    )
    line.insert('beam_stats_monitor', monitor, at=0)

    line_length = line.get_length()
    mass0 = np.asarray(line.particle_ref.mass0).ravel()[0]
    p0c = np.asarray(line.particle_ref.p0c).ravel()[0]
    beta0 = np.asarray(line.particle_ref.beta0).ravel()[0]
    zeta = np.linspace(
        -0.5 * line_length, 0.5 * line_length,
        num_particles, endpoint=False)
    zeta += 0.5 * line_length / num_particles
    theta = -2 * np.pi * qx * zeta / line_length + modulation_phase

    line.discard_tracker()
    line.build_tracker(_context=test_context)

    particles = xt.Particles(
        _context=test_context,
        mass0=mass0,
        p0c=p0c,
        zeta=zeta,
        x=amplitude_x * np.sin(theta),
        px=amplitude_x / betx * (np.cos(theta) - alfx * np.sin(theta)),
        weight=np.full(num_particles, total_intensity / num_particles),
    )

    line.track(particles, num_turns=num_turns)

    assert monitor.coasting
    assert monitor.available_levels == ('beam', 'slice')
    assert monitor.default_level == 'slice'
    assert_equal(monitor.turns, np.arange(num_turns))
    assert monitor.mean_x.shape == (num_turns, num_slices)
    assert monitor.zeta_centers is None
    assert monitor.time_centers(
        line_length=line_length, beta0=beta0).shape == (num_turns, num_slices)
    assert monitor.zeta_centers_unwrapped(
        line_length=line_length).shape == (num_turns, num_slices)
    assert_allclose(
        monitor.get('num_particles', level='beam'),
        total_intensity, rtol=1e-14)
    assert np.all(np.isfinite(monitor.mean_x[monitor.num_particles > 0]))


@for_all_test_contexts
def test_beam_stats_monitor_whole_beam_stats(test_context):
    particles = xt.Particles(
        _context=test_context,
        p0c=7e12,
        x=[1., 3., 10.],
        px=[0.1, 0.3, 1.0],
        y=[2., 4., 20.],
        py=[0.2, 0.4, 2.0],
        zeta=[-0.5, -0.25, 0.5],
        delta=[0.01, 0.03, 0.1],
        weight=[2., 1., 4.],
    )
    monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=3,
        every_n_turns=2,
        stats=['num_particles', 'mean_x', 'sigma_x', 'cov_x_px'],
    )

    for _ in range(3):
        monitor.track(particles)
        particles.at_turn += 1

    assert monitor.available_levels == ('beam',)
    assert monitor.default_level == 'beam'
    assert monitor.zeta_centers is None
    assert_equal(monitor.turns, [0, 2])
    assert monitor.mean_x.shape == (2,)
    assert_allclose(monitor.num_particles, [7., 7.])
    assert_allclose(monitor.mean_x, [45. / 7., 45. / 7.])
    assert_allclose(monitor.sigma_x, [np.sqrt(852. / 49.),
                                      np.sqrt(852. / 49.)])
    assert_allclose(monitor.get('mean_x', turn=2), 45. / 7.)


@for_all_test_contexts
def test_beam_stats_monitor_bunch_stats(test_context):
    particles = xt.Particles(
        _context=test_context,
        p0c=7e12,
        x=[1., 2., 10., 20.],
        px=[0., 0., 0., 0.],
        y=[0., 0., 0., 0.],
        py=[0., 0., 0., 0.],
        zeta=[-0.2, 0.2, -10.2, -9.8],
        delta=[0., 0., 0., 0.],
        weight=[1., 1., 3., 1.],
    )
    monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=1,
        filling_pattern=[1, 1],
        bunch_spacing_zeta=10.,
        stats=['num_particles', 'mean_x'],
    )

    monitor.track(particles)

    assert monitor.available_levels == ('beam', 'bunch')
    assert monitor.default_level == 'bunch'
    assert monitor.mean_x.shape == (1, 2)
    assert_allclose(monitor.num_particles, [[2., 4.]])
    assert_allclose(monitor.mean_x, [[1.5, 12.5]])
    assert_allclose(monitor.get('mean_x', slot=1), [12.5])
    assert_allclose(monitor.get('mean_x', slot=[1, 0]), [[12.5, 1.5]])
    assert_allclose(monitor.get('mean_x', level='beam'), [53. / 6.])
    assert_allclose(monitor.get('mean_x', level='beam', turn=0), 53. / 6.)


@for_all_test_contexts
def test_beam_stats_monitor_charge_and_mass_ratio_stats(test_context):
    particles = xt.Particles(
        _context=test_context,
        p0c=7e12,
        x=[1., 2., 10., 20.],
        px=[0., 0., 0., 0.],
        y=[0., 0., 0., 0.],
        py=[0., 0., 0., 0.],
        zeta=[-0.2, 0.2, -10.2, -9.8],
        delta=[0., 0., 0., 0.],
        weight=[1., 1., 3., 1.],
        charge_ratio=[1., 2., 4., 8.],
        mass_ratio=[1., 4., 2., 6.],
    )
    monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=1,
        filling_pattern=[1, 1],
        bunch_spacing_zeta=10.,
        stats=[
            'num_particles',
            'sum_charge_ratio',
            'mean_charge_ratio',
            'sum_mass_ratio',
            'mean_mass_ratio',
        ],
    )

    monitor.track(particles)

    assert_allclose(monitor.num_particles, [[2., 4.]])
    assert_allclose(monitor.sum_charge_ratio, [[3., 20.]])
    assert_allclose(monitor.mean_charge_ratio, [[1.5, 5.]])
    assert_allclose(monitor.sum_mass_ratio, [[5., 12.]])
    assert_allclose(monitor.mean_mass_ratio, [[2.5, 3.]])
    assert_allclose(
        monitor.get('sum_charge_ratio', level='beam'), [23.])
    assert_allclose(
        monitor.get('mean_charge_ratio', level='beam'), [23. / 6.])
    assert_allclose(
        monitor.get('sum_mass_ratio', level='beam'), [17.])
    assert_allclose(
        monitor.get('mean_mass_ratio', level='beam'), [17. / 6.])


@for_all_test_contexts
def test_beam_stats_monitor_particle_id_range_whole_beam(test_context):
    particles = xt.Particles(
        _context=test_context,
        p0c=7e12,
        x=[10., 20., 30., 40.],
        px=[0., 0., 0., 0.],
        y=[0., 0., 0., 0.],
        py=[0., 0., 0., 0.],
        zeta=[0., 0., 0., 0.],
        delta=[0., 0., 0., 0.],
        weight=[1., 2., 3., 4.],
        particle_id=[5, 6, 7, 8],
    )
    monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=1,
        particle_id_range=(6, 8),
        stats=['num_particles', 'mean_x'],
    )

    monitor.track(particles)

    assert monitor.particle_id_range == (6, 8)
    assert_allclose(monitor.num_particles, [5.])
    assert_allclose(monitor.mean_x, [26.])


@for_all_test_contexts
def test_beam_stats_monitor_particle_id_range_bunched_and_sliced(
        test_context):
    particles = xt.Particles(
        _context=test_context,
        p0c=7e12,
        x=[10., 20., 30., 40., 50.],
        px=[0., 0., 0., 0., 0.],
        y=[0., 0., 0., 0., 0.],
        py=[0., 0., 0., 0., 0.],
        zeta=[-0.25, 0.25, -10.25, -9.75, -0.25],
        delta=[0., 0., 0., 0., 0.],
        weight=[1., 2., 3., 4., 5.],
        particle_id=[1, 2, 3, 4, 5],
    )
    bunch_monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=1,
        filling_pattern=[1, 1],
        bunch_spacing_zeta=10.,
        particle_id_range=(2, 5),
        stats=['num_particles', 'mean_x'],
    )
    slice_monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=1,
        filling_pattern=[1, 1],
        bunch_spacing_zeta=10.,
        zeta_range=(-0.5, 0.5),
        num_slices=2,
        particle_id_range=(2, 5),
        stats=['num_particles', 'mean_x'],
    )

    bunch_monitor.track(particles)
    slice_monitor.track(particles)

    assert_allclose(bunch_monitor.num_particles, [[2., 7.]])
    assert_allclose(bunch_monitor.mean_x, [[20., 250. / 7.]])
    assert_allclose(
        bunch_monitor.get('num_particles', level='beam'), [9.])
    assert_allclose(
        bunch_monitor.get('mean_x', level='beam'), [290. / 9.])

    assert_allclose(
        slice_monitor.num_particles,
        [[[0., 2.],
          [3., 4.]]])
    assert_allclose(
        slice_monitor.mean_x,
        [[[0., 20.],
          [30., 40.]]])
    assert_allclose(
        slice_monitor.get('num_particles', level='bunch'), [[2., 7.]])
    assert_allclose(
        slice_monitor.get('mean_x', level='beam'), [290. / 9.])


@for_all_test_contexts
def test_beam_stats_monitor_particle_id_range_coasting(test_context):
    monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=3,
        coasting=True,
        num_slices=4,
        particle_id_range=(1, 3),
        stats=['num_particles', 'mean_x'],
    )
    line = xt.Line(elements=[monitor, xt.Drift(length=8.)])
    line.build_tracker(_context=test_context)

    particles = xt.Particles(
        _context=test_context,
        p0c=7e12,
        x=[10., 20., 30., 40.],
        px=[0., 0., 0., 0.],
        y=[0., 0., 0., 0.],
        py=[0., 0., 0., 0.],
        zeta=[3., 1., -1., -3.],
        delta=[0., 0., 0., 0.],
        weight=[1., 1., 1., 1.],
        at_turn=[1, 1, 1, 1],
        particle_id=[0, 1, 2, 3],
    )

    # Coasting bins use the particle clock, not at_turn. Setting at_turn
    # does not set time_s, so initialize it to at_turn * C / (beta0*c).
    particles.time_s = 8. / (float(particles._xobject.beta0[0]) * 299792458.)
    line.track(particles, num_turns=1)

    assert_allclose(
        monitor.num_particles,
        [[0., 0., 0., 0.],
         [0., 1., 1., 0.],
         [0., 0., 0., 0.]])
    assert_allclose(
        monitor.mean_x,
        [[0., 0., 0., 0.],
         [0., 20., 30., 0.],
         [0., 0., 0., 0.]])
    assert_allclose(
        monitor.get('num_particles', level='beam'), [0., 2., 0.])


@for_all_test_contexts
def test_beam_stats_monitor_weighted_stats_and_turn_selection(test_context):
    particles = xt.Particles(
        _context=test_context,
        p0c=7e12,
        x=[1., 3., 10.],
        px=[0.1, 0.3, 1.0],
        y=[2., 4., 20.],
        py=[0.2, 0.4, 2.0],
        zeta=[-0.5, -0.25, 0.5],
        delta=[0.01, 0.03, 0.1],
        weight=[2., 1., 4.],
    )
    monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=3,
        every_n_turns=2,
        zeta_range=(-1., 1.),
        num_slices=2,
        stats=[
            'num_particles', 'mean_x', 'sigma_x', 'cov_x_px',
            'gemitt_x_projected', 'nemitt_x_projected'],
    )

    for _ in range(3):
        monitor.track(particles)
        particles.at_turn += 1

    assert_equal(monitor.turns, [0, 2])
    assert monitor.available_levels == ('beam', 'bunch', 'slice')
    assert monitor.default_level == 'slice'
    assert_allclose(monitor.num_particles[:, 0, :], [[3., 4.], [3., 4.]])
    assert_allclose(
        monitor.mean_x[:, 0, :],
        [[5. / 3., 10.], [5. / 3., 10.]])
    assert_allclose(
        monitor.sigma_x[:, 0, :],
        [[np.sqrt(8. / 9.), 0.], [np.sqrt(8. / 9.), 0.]])
    assert_allclose(
        monitor.cov_x_px[:, 0, :],
        [[0.08888888888888888, 0.], [0.08888888888888888, 0.]])
    assert monitor.record_index(2) == 1
    assert monitor.slot_index(0) == 0
    assert monitor.slice_index(0.5) == 1
    assert_allclose(monitor.get('mean_x', turn=2), [[5. / 3., 10.]])
    assert_allclose(monitor.get('mean_x', slot=0), monitor.mean_x[:, 0, :])
    assert_allclose(monitor.get('mean_x', turn=2, slot=0),
                    [5. / 3., 10.])
    assert_allclose(monitor.get('mean_x', turn=2, slot=0, slice_index=1),
                    10.)
    assert monitor.get('mean_x', turn=2, slot=0, slice_index=1,
                       keepdims=True).shape == (1, 1, 1)
    assert_allclose(monitor.get('mean_x', level='bunch'),
                    [[45. / 7.], [45. / 7.]])
    assert_allclose(monitor.get('sigma_x', level='bunch')[:, 0],
                    [np.sqrt(852. / 49.), np.sqrt(852. / 49.)])
    assert_allclose(monitor.get('mean_x', level='beam'),
                    [45. / 7., 45. / 7.])


@for_all_test_contexts
def test_beam_stats_monitor_pzeta_stats_and_projected_emittance(test_context):
    particles = xt.Particles(
        _context=test_context,
        p0c=1e9,
        x=[0., 0., 0.],
        px=[0., 0., 0.],
        y=[0., 0., 0.],
        py=[0., 0., 0.],
        zeta=[-0.5, 0.25, 1.0],
        pzeta=[0.01, -0.02, 0.05],
        weight=[2., 1., 4.],
    )
    monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=1,
        stats=[
            'num_particles',
            'mean_delta', 'mean_pzeta',
            'sigma_pzeta',
            'cov_zeta_pzeta',
            'gemitt_zeta_projected',
            'nemitt_zeta_projected',
        ],
    )

    monitor.track(particles)

    weights = _to_numpy(test_context, particles.weight)
    zeta = _to_numpy(test_context, particles.zeta)
    delta = _to_numpy(test_context, particles.delta)
    pzeta = _to_numpy(test_context, particles.pzeta)
    mean_zeta = np.average(zeta, weights=weights)
    mean_pzeta = np.average(pzeta, weights=weights)
    var_zeta = np.average(zeta * zeta, weights=weights) - mean_zeta**2
    var_pzeta = np.average(pzeta * pzeta, weights=weights) - mean_pzeta**2
    cov_zeta_pzeta = (
        np.average(zeta * pzeta, weights=weights) - mean_zeta * mean_pzeta)
    gemitt_zeta = np.sqrt(var_zeta * var_pzeta - cov_zeta_pzeta**2)
    beta0_gamma0 = np.average(
        _to_numpy(test_context, particles.beta0 * particles.gamma0),
        weights=weights)

    assert_allclose(monitor.mean_delta, [np.average(delta, weights=weights)])
    assert_allclose(monitor.mean_pzeta, [mean_pzeta])
    assert_allclose(monitor.sigma_pzeta, [np.sqrt(var_pzeta)])
    assert_allclose(monitor.cov_zeta_pzeta, [cov_zeta_pzeta])
    assert_allclose(monitor.gemitt_zeta_projected, [gemitt_zeta])
    assert_allclose(monitor.nemitt_zeta_projected,
                    [gemitt_zeta * beta0_gamma0])


@for_all_test_contexts
def test_beam_stats_monitor_coupled_emittance_and_covariance_optics(
        test_context):
    def w_2d(beta, alpha):
        return np.array([
            [np.sqrt(beta), 0.],
            [-alpha / np.sqrt(beta), 1. / np.sqrt(beta)],
        ])

    gemitt_x = 1.0e-6
    gemitt_y = 2.0e-6
    gemitt_zeta = 3.0e-6
    beta0_gamma0 = 7.0
    weight = 11.0

    betx = 3.0
    alfx = 0.7
    bety = 5.0
    alfy = -0.4
    betzeta = 2.5
    alfzeta = 0.2

    w_matrix = np.eye(6)
    w_matrix[0:2, 0:2] = w_2d(betx, alfx)
    w_matrix[2:4, 2:4] = w_2d(bety, alfy)
    w_matrix[4:6, 4:6] = w_2d(betzeta, alfzeta)
    sigma = w_matrix @ np.diag([
        gemitt_x, gemitt_x,
        gemitt_y, gemitt_y,
        gemitt_zeta, gemitt_zeta,
    ]) @ w_matrix.T

    monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=1,
        stats=[
            'normal_mode_emittances',
            'covariance_optics',
            'gemitt_x_projected',
        ],
    )

    assert monitor.stats == (
        'gemitt_x', 'gemitt_y', 'gemitt_zeta',
        'nemitt_x', 'nemitt_y', 'nemitt_zeta',
        'betx', 'alfx', 'bety', 'alfy', 'betzeta', 'alfzeta',
        'dx', 'dpx', 'dy', 'dpy',
        'gemitt_x_projected',
    )

    monitor.data.num_particles[...] = weight
    monitor.data.sum_beta0_gamma0[...] = weight * beta0_gamma0
    coords = ('x', 'px', 'y', 'py', 'zeta', 'pzeta')
    storage_order = ('x', 'px', 'y', 'py', 'zeta', 'delta', 'pzeta')
    for ii, coord1 in enumerate(coords):
        for jj, coord2 in enumerate(coords[ii:], start=ii):
            if storage_order.index(coord1) <= storage_order.index(coord2):
                field_name = f'sum_{coord1}_{coord2}'
            else:
                field_name = f'sum_{coord2}_{coord1}'
            getattr(monitor.data, field_name)[...] = weight * sigma[ii, jj]

    assert_allclose(monitor.gemitt_x, [gemitt_x], rtol=1e-12, atol=0)
    assert_allclose(monitor.gemitt_y, [gemitt_y], rtol=1e-12, atol=0)
    assert_allclose(monitor.gemitt_zeta, [gemitt_zeta], rtol=1e-12, atol=0)
    assert_allclose(monitor.nemitt_x, [gemitt_x * beta0_gamma0],
                    rtol=1e-12, atol=0)
    assert_allclose(monitor.nemitt_y, [gemitt_y * beta0_gamma0],
                    rtol=1e-12, atol=0)
    assert_allclose(monitor.nemitt_zeta, [gemitt_zeta * beta0_gamma0],
                    rtol=1e-12, atol=0)
    assert_allclose(monitor.betx, [betx], rtol=1e-12, atol=0)
    assert_allclose(monitor.alfx, [alfx], rtol=1e-12, atol=0)
    assert_allclose(monitor.bety, [bety], rtol=1e-12, atol=0)
    assert_allclose(monitor.alfy, [alfy], rtol=1e-12, atol=0)
    assert_allclose(monitor.betzeta, [betzeta], rtol=1e-12, atol=0)
    assert_allclose(monitor.alfzeta, [alfzeta], rtol=1e-12, atol=0)
    assert_allclose(monitor.dx, [0.], atol=1e-14)
    assert_allclose(monitor.dpx, [0.], atol=1e-14)
    assert_allclose(monitor.dy, [0.], atol=1e-14)
    assert_allclose(monitor.dpy, [0.], atol=1e-14)

    out = monitor.optics_from_covariance(level='beam', turn=0)
    assert out['status'] == 'ok'
    assert out['covariance_order'] == coords
    assert_allclose(out['covariance_matrix'], sigma, rtol=1e-15, atol=0)
    assert_allclose(out['W_matrix'], w_matrix, rtol=1e-12, atol=1e-14)
    assert_allclose(out['gemitt_x'], gemitt_x, rtol=1e-12, atol=0)
    assert_allclose(out['nemitt_zeta'], gemitt_zeta * beta0_gamma0,
                    rtol=1e-12, atol=0)
    assert_allclose(out['betx'], betx, rtol=1e-12, atol=0)
    assert_allclose(out['alfzeta'], alfzeta, rtol=1e-12, atol=0)


@for_all_test_contexts
def test_beam_stats_monitor_covariance_optics_generated_matched_bunch(
        test_context):
    np.random.seed(12345)

    line = xt.Line(elements=[
        xt.LineSegmentMap(
            length=100.,
            betx=3., alfx=0.7, qx=0.31,
            bety=5., alfy=-0.4, qy=0.32,
            longitudinal_mode='linear_fixed_rf',
            voltage_rf=16e6,
            frequency_rf=400.8e6,
            phase_rf=np.pi,
            slippage_length=100.,
            momentum_compaction_factor=3.225e-4,
        ),
    ])
    line.set_particle_ref('proton', p0c=7e12)
    tw = line.twiss(method='6d')

    nemitt_x = 2.0e-6
    nemitt_y = 1.0e-6
    total_intensity = 1.0e11
    particles = xp.generate_matched_gaussian_bunch(
        num_particles=30_000,
        total_intensity_particles=total_intensity,
        nemitt_x=nemitt_x,
        nemitt_y=nemitt_y,
        sigma_z=0.08,
        line=line,
        engine='linear',
    )
    particles = particles.copy(_context=test_context)

    monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=1,
        stats=[
            'num_particles',
            'normal_mode_emittances',
            'covariance_optics',
            'nemitt_x_projected',
            'nemitt_y_projected',
            'nemitt_zeta_projected',
        ],
    )
    monitor.track(particles)

    out = monitor.optics_from_covariance(level='beam', turn=0)
    assert out['status'] == 'ok'
    assert_allclose(monitor.num_particles, [total_intensity])

    # The generated bunch is uncoupled, so normal-mode and projected transverse
    # emittances should both recover the generation inputs up to finite-sample
    # noise.
    assert_allclose(monitor.nemitt_x, [nemitt_x], rtol=3e-2, atol=0)
    assert_allclose(monitor.nemitt_y, [nemitt_y], rtol=3e-2, atol=0)
    assert_allclose(
        monitor.nemitt_x_projected, [nemitt_x], rtol=3e-2, atol=0)
    assert_allclose(
        monitor.nemitt_y_projected, [nemitt_y], rtol=3e-2, atol=0)
    assert_allclose(
        monitor.nemitt_zeta, monitor.nemitt_zeta_projected,
        rtol=1e-3, atol=0)

    assert_allclose(monitor.betx, [tw.betx[0]], rtol=3e-2, atol=0)
    assert_allclose(monitor.alfx, [tw.alfx[0]], rtol=5e-2, atol=0)
    assert_allclose(monitor.bety, [tw.bety[0]], rtol=3e-2, atol=0)
    assert_allclose(monitor.alfy, [tw.alfy[0]], rtol=5e-2, atol=0)

    w_matrix = tw.W_matrix[0]
    betzeta = w_matrix[4, 4]**2 + w_matrix[4, 5]**2
    alfzeta = -(
        w_matrix[4, 4] * w_matrix[5, 4]
        + w_matrix[4, 5] * w_matrix[5, 5])
    assert_allclose(monitor.betzeta, [betzeta], rtol=3e-2, atol=0)
    assert_allclose(monitor.alfzeta, [alfzeta], atol=5e-2)

    assert_allclose(monitor.dx, [tw.dx[0]], atol=3e-4)
    assert_allclose(monitor.dpx, [tw.dpx[0]], atol=3e-4)
    assert_allclose(monitor.dy, [tw.dy[0]], atol=3e-4)
    assert_allclose(monitor.dpy, [tw.dpy[0]], atol=3e-4)

    assert_allclose(out['nemitt_x'], monitor.nemitt_x[0])
    assert_allclose(out['betx'], monitor.betx[0])


def test_beam_stats_monitor_optics_from_covariance_requires_moments():
    monitor = xt.BeamStatsMonitor(
        start_at_turn=0,
        stop_at_turn=1,
        stats=['num_particles'],
    )

    with pytest.raises(ValueError, match='Full 6D covariance moments'):
        monitor.optics_from_covariance(level='beam', turn=0)


def test_beam_stats_monitor_rejects_invalid_particle_id_range():
    with pytest.raises(ValueError, match='particle_id_range.*two'):
        xt.BeamStatsMonitor(
            start_at_turn=0,
            stop_at_turn=1,
            particle_id_range=3,
            stats=['num_particles'],
        )

    with pytest.raises(ValueError, match='particle_id_range\\[0\\].*non-negative'):
        xt.BeamStatsMonitor(
            start_at_turn=0,
            stop_at_turn=1,
            particle_id_range=(-1, 3),
            stats=['num_particles'],
        )

    with pytest.raises(ValueError, match='particle_id_range\\[1\\].*larger'):
        xt.BeamStatsMonitor(
            start_at_turn=0,
            stop_at_turn=1,
            particle_id_range=(3, 3),
            stats=['num_particles'],
        )


@for_all_test_contexts
def test_beam_stats_monitor_selected_slots(test_context):
    particles = xt.Particles(
        _context=test_context,
        p0c=7e12,
        x=[1., 2., 10., 20.],
        px=[0., 0., 0., 0.],
        y=[0., 0., 0., 0.],
        py=[0., 0., 0., 0.],
        zeta=[-0.2, 0.2, -10.2, -9.8],
        delta=[0., 0., 0., 0.],
        weight=[1., 1., 3., 1.],
    )
    monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=1,
        zeta_range=(-0.5, 0.5),
        num_slices=1,
        filled_slots=[0, 1],
        selected_slots=[1],
        bunch_spacing_zeta=10.,
        stats=['num_particles', 'mean_x'],
    )

    monitor.track(particles)

    assert_equal(monitor.selected_slots, [1])
    assert monitor.zeta_centers.shape == (1, 1)
    assert_allclose(monitor.zeta_centers, [[-10.]])
    assert_allclose(monitor.num_particles, [[[4.]]])
    assert_allclose(monitor.mean_x, [[[12.5]]])
    assert monitor.slot_index(1) == 0
    assert monitor.slice_index(-10., slot=1) == 0
    assert_allclose(monitor.get('mean_x', slot=1), [[12.5]])
    assert_allclose(monitor.get('mean_x', slot=1, slice_index=0), [12.5])


@for_all_test_contexts
def test_beam_stats_monitor_mixed_turns_and_lost_particle_zero(test_context):
    particles = xt.Particles(
        _context=test_context,
        p0c=7e12,
        x=[100., 1., 3., 10.],
        px=[0., 0., 0., 0.],
        y=[0., 0., 0., 0.],
        py=[0., 0., 0., 0.],
        zeta=[0., -0.5, -0.25, 0.5],
        delta=[0., 0., 0., 0.],
        weight=[100., 2., 1., 4.],
        state=[0, 1, 1, 1],
        at_turn=[0, 0, 0, 2],
    )
    monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=3,
        zeta_range=(-1., 1.),
        num_slices=2,
        stats=['num_particles', 'mean_x'],
    )

    monitor.track(particles)

    assert_equal(monitor.turns, [0, 1, 2])
    assert_allclose(monitor.num_particles[:, 0, :],
                    [[3., 0.], [0., 0.], [0., 4.]])
    assert_allclose(monitor.mean_x[:, 0, :],
                    [[5. / 3., 0.], [0., 0.], [0., 10.]])
    assert_allclose(monitor.get('num_particles', level='beam'), [3., 0., 4.])
    assert_allclose(monitor.get('mean_x', level='beam'),
                    [5. / 3., 0., 10.])


@pytest.mark.parametrize('parameter, kwargs', [
    ('start_at_turn', {'start_at_turn': .5}),
    ('stop_at_turn', {'stop_at_turn': 1.5}),
    ('every_n_turns', {'every_n_turns': 1.5}),
    ('num_bunches', {'num_bunches': 1.5}),
    ('num_slices', {'zeta_range': (-1., 1.), 'num_slices': 1.5}),
    ('num_slices', {'zeta_range': (-1., 1.), 'num_slices': 0}),
    ('bunch_spacing_zeta', {'num_bunches': 1, 'bunch_spacing_zeta': np.nan}),
    ('zeta_range', {'zeta_range': (-1e308, 1e308), 'num_slices': 2}),
])
def test_beam_stats_monitor_rejects_invalid_grid(parameter, kwargs):
    with pytest.raises(ValueError, match=parameter):
        xt.BeamStatsMonitor(**kwargs)


@pytest.mark.parametrize('slots', [[.5], [2., 0.]])
def test_beam_stats_monitor_requires_integer_selected_slots(slots):
    with pytest.raises(ValueError, match='selected_slots.*integers'):
        xt.BeamStatsMonitor(filled_slots=[0, 2], selected_slots=slots,
                            bunch_spacing_zeta=4.)


def test_beam_stats_monitor_requires_spacing_for_non_default_slots():
    with pytest.raises(ValueError, match='bunch_spacing_zeta'):
        xt.BeamStatsMonitor(
            start_at_turn=0,
            stop_at_turn=1,
            filled_slots=[1],
            selected_slots=[1],
            stats=['num_particles'],
        )

    with pytest.raises(ValueError, match='bunch_spacing_zeta'):
        xt.BeamStatsMonitor(
            start_at_turn=0,
            stop_at_turn=1,
            filled_slots=[0, 1],
            selected_slots=[0],
            stats=['num_particles'],
        )


def test_beam_stats_monitor_rejects_duplicate_slots():
    with pytest.raises(ValueError, match='filled_slots.*duplicates'):
        xt.BeamStatsMonitor(
            start_at_turn=0,
            stop_at_turn=1,
            filled_slots=[0, 0],
            selected_slots=[0],
            bunch_spacing_zeta=10.,
            stats=['num_particles'],
        )

    with pytest.raises(ValueError, match='selected_slots.*duplicates'):
        xt.BeamStatsMonitor(
            start_at_turn=0,
            stop_at_turn=1,
            filled_slots=[0, 1],
            selected_slots=[1, 1],
            bunch_spacing_zeta=10.,
            stats=['num_particles'],
        )


def test_beam_stats_monitor_rejects_multiple_slot_definitions():
    with pytest.raises(ValueError, match='Only one of `num_bunches`'):
        xt.BeamStatsMonitor(
            start_at_turn=0,
            stop_at_turn=1,
            num_bunches=2,
            filled_slots=[0, 1],
            stats=['num_particles'],
        )

    with pytest.raises(ValueError, match='Only one of `num_bunches`'):
        xt.BeamStatsMonitor(
            start_at_turn=0,
            stop_at_turn=1,
            num_bunches=2,
            filling_pattern=[1, 1],
            stats=['num_particles'],
        )

    with pytest.raises(ValueError, match='Only one of `num_bunches`'):
        xt.BeamStatsMonitor(
            start_at_turn=0,
            stop_at_turn=1,
            filled_slots=[0, 1],
            filling_pattern=[1, 1],
            stats=['num_particles'],
        )


def test_beam_stats_monitor_num_bunches_one_selects_bunch_mode():
    monitor = xt.BeamStatsMonitor(
        start_at_turn=0,
        stop_at_turn=1,
        num_bunches=1,
        stats=['num_particles'],
    )

    assert monitor.available_levels == ('beam', 'bunch')
    assert monitor.default_level == 'bunch'
    assert_equal(monitor.filled_slots, [0])
    assert_equal(monitor.selected_slots, [0])
    assert monitor.num_particles.shape == (1, 1)


@for_all_test_contexts
def test_beam_stats_monitor_coasting_slice_stats(test_context):
    monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=3,
        coasting=True,
        num_slices=4,
        stats=['num_particles', 'mean_x', 'mean_zeta'],
    )
    line = xt.Line(elements=[monitor, xt.Drift(length=8.)])
    line.build_tracker(_context=test_context)

    particles = xt.Particles(
        _context=test_context,
        p0c=7e12,
        x=[1., 2., 3., 4., 5., 6.],
        px=[0., 0., 0., 0., 0., 0.],
        y=[0., 0., 0., 0., 0., 0.],
        py=[0., 0., 0., 0., 0., 0.],
        zeta=[3., 1., -1., -3., 9., -9.],
        delta=[0., 0., 0., 0., 0., 0.],
        weight=[1., 1., 1., 1., 1., 1.],
        at_turn=[1, 1, 1, 1, 1, 1],
    )

    # Coasting bins use the particle clock, not at_turn. Setting at_turn
    # does not set time_s, so initialize it to at_turn * C / (beta0*c).
    particles.time_s = 8. / (float(particles._xobject.beta0[0]) * 299792458.)
    line.track(particles, num_turns=1)

    assert monitor.coasting
    assert monitor.available_levels == ('beam', 'slice')
    assert monitor.default_level == 'slice'
    assert_equal(monitor.selected_slots, [0])
    assert_equal(monitor.filled_slots, [0])
    assert monitor.zeta_centers is None
    assert monitor.num_particles.shape == (3, 4)
    assert monitor.data.num_particles.shape == (12,)

    assert_allclose(
        monitor.num_particles,
        [[0., 1., 0., 0.],
         [1., 1., 1., 1.],
         [0., 0., 1., 0.]])
    assert_allclose(
        monitor.mean_x,
        [[0., 5., 0., 0.],
         [1., 2., 3., 4.],
         [0., 0., 6., 0.]])
    assert_allclose(
        monitor.mean_zeta,
        [[0., 1., 0., 0.],
         [3., 1., -1., -3.],
         [0., 0., -1., 0.]])
    assert_allclose(
        monitor.get('num_particles', level='beam'),
        [1., 4., 1.])
    assert_allclose(
        monitor.get('mean_x', level='beam'),
        [5., 2.5, 6.])
    assert monitor.slice_index(9., line_length=8.) == 1
    assert monitor.slice_index(-9., line_length=8.) == 2

    assert_allclose(
        monitor.zeta_centers_unwrapped(line_length=8.),
        [[3., 1., -1., -3.],
         [-5., -7., -9., -11.],
         [-13., -15., -17., -19.]])
    assert_allclose(
        monitor.time_centers(line_length=8., beta0=1.) * 299792458.,
        [[-3., -1., 1., 3.],
         [5., 7., 9., 11.],
         [13., 15., 17., 19.]])
    assert_allclose(monitor.get('mean_x', turn=1), [1., 2., 3., 4.])
    assert_allclose(monitor.get('mean_x', turn=1, slice_index=2), 3.)
    assert monitor.get('mean_x', turn=1, slice_index=2,
                       keepdims=True).shape == (1, 1)
    with pytest.raises(ValueError, match='level.*beam.*slice'):
        monitor.get('mean_x', level='bunch')
    with pytest.raises(ValueError, match='slot.*coasting'):
        monitor.get('mean_x', slot=0)
    with pytest.raises(ValueError, match='slot.*coasting'):
        monitor.slice_index(9., slot=0, line_length=8.)


@for_all_test_contexts
def test_beam_stats_monitor_coasting_folds_particles_to_effective_turn(
        test_context):
    line_length = 8.
    eps = 1e-12
    monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=3,
        coasting=True,
        num_slices=4,
        stats=['num_particles', 'mean_x'],
    )
    line = xt.Line(elements=[monitor, xt.Drift(length=line_length)])
    line.build_tracker(_context=test_context)

    particles = xt.Particles(
        _context=test_context,
        p0c=7e12,
        x=[10., 20., 30., 40., 50., 60.],
        px=[0., 0., 0., 0., 0., 0.],
        y=[0., 0., 0., 0., 0., 0.],
        py=[0., 0., 0., 0., 0., 0.],
        zeta=[
            line_length + 1.,
            0.5 * line_length,
            -0.5 * line_length + eps,
            -0.5 * line_length,
            -0.5 * line_length - eps,
            -line_length - 1.,
        ],
        delta=[0., 0., 0., 0., 0., 0.],
        weight=[1., 1., 1., 1., 1., 1.],
        at_turn=[1, 1, 1, 1, 1, 1],
    )

    # Coasting bins use the particle clock, not at_turn. Setting at_turn
    # does not set time_s, so initialize it to at_turn * C / (beta0*c).
    particles.time_s = 8. / (float(particles._xobject.beta0[0]) * 299792458.)
    line.track(particles, num_turns=1)

    assert_allclose(
        monitor.num_particles,
        [[0., 1., 0., 0.],
         [1., 0., 0., 1.],
         [2., 0., 1., 0.]])
    assert_allclose(
        monitor.mean_x,
        [[0., 10., 0., 0.],
         [20., 0., 0., 30.],
         [45., 0., 60., 0.]])
    assert_allclose(
        monitor.get('num_particles', level='beam'),
        [1., 2., 3.])


@pytest.mark.parametrize('initial_p0c, start_at_turn', [(0., 1), (1e8, 0)])
def test_beam_stats_monitor_time_centers_match_reference_turns(
        initial_p0c, start_at_turn):
    line = xt.Line(elements=[xt.Drift(length=8.)])
    line.particle_ref = xt.Particles(p0c=1e8)
    program = xt.EnergyProgram(t_s=[0., 1., 2.], p0c=[initial_p0c, 1e8, 1e8])
    program.complete_init(line)
    monitor = xt.BeamStatsMonitor(
        start_at_turn=start_at_turn, stop_at_turn=start_at_turn+1,
        coasting=True, num_slices=4)
    with np.errstate(divide='raise', invalid='raise'):
        times = monitor.time_centers(line_length=8., energy_program=program)
    expected_turns = start_at_turn + np.array([[-.375, -.125, .125, .375]])
    assert_allclose(program.get_turn_at_t_s(times), expected_turns,
                    rtol=1e-13, atol=1e-13)


@for_all_test_contexts
def test_beam_stats_monitor_coasting_hdf5_public_shape(test_context, tmp_path):
    h5py = pytest.importorskip('h5py')

    output_file = tmp_path / 'beam_stats_monitor_coasting.h5'
    monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=3,
        coasting=True,
        num_slices=4,
        stats=['num_particles', 'mean_x'],
        output_file=output_file,
    )
    line = xt.Line(elements=[monitor, xt.Drift(length=8.)])
    line.build_tracker(_context=test_context)

    particles = xt.Particles(
        _context=test_context,
        p0c=7e12,
        x=[1., 2., 3., 4., 5., 6.],
        zeta=[3., 1., -1., -3., 9., -9.],
        weight=[1., 1., 1., 1., 1., 1.],
        at_turn=[1, 1, 1, 1, 1, 1],
    )

    # Coasting bins use the particle clock, not at_turn. Setting at_turn
    # does not set time_s, so initialize it to at_turn * C / (beta0*c).
    particles.time_s = 8. / (float(particles._xobject.beta0[0]) * 299792458.)
    line.track(particles, num_turns=1)
    monitor.save_to_file()

    with h5py.File(output_file, 'r') as h5file:
        assert bool(h5file.attrs['coasting'])
        assert_equal(h5file.attrs['available_levels'].astype(str),
                     ['beam', 'slice'])
        assert h5file.attrs['default_level'] == 'slice'
        assert 'bunch' not in h5file['stats']
        assert 'filled_slots' not in h5file
        assert 'selected_slots' not in h5file
        assert_allclose(h5file['stats/slice/num_particles'][...],
                        monitor.num_particles)
        assert h5file['stats/slice/num_particles'].shape == (3, 4)
        assert_allclose(h5file['stats/beam/num_particles'][...],
                        [1., 4., 1.])


def test_beam_stats_monitor_coasting_rejects_bunched_inputs():
    with pytest.raises(ValueError, match='zeta_range'):
        xt.BeamStatsMonitor(
            start_at_turn=0,
            stop_at_turn=1,
            coasting=True,
            zeta_range=(-1., 1.),
            num_slices=4,
            stats=['num_particles'],
        )

    with pytest.raises(ValueError, match='Bunched-beam filling inputs'):
        xt.BeamStatsMonitor(
            start_at_turn=0,
            stop_at_turn=1,
            coasting=True,
            num_slices=4,
            selected_slots=[0],
            stats=['num_particles'],
        )

    with pytest.raises(ValueError, match='num_slices'):
        xt.BeamStatsMonitor(
            start_at_turn=0,
            stop_at_turn=1,
            coasting=True,
            stats=['num_particles'],
        )


def test_beam_stats_monitor_coasting_to_dict_stores_configuration_only():
    monitor = xt.BeamStatsMonitor(
        start_at_turn=3,
        stop_at_turn=7,
        every_n_turns=2,
        coasting=True,
        num_slices=5,
        particle_id_range=(2, 8),
        stats=['num_particles', 'mean_x'],
    )

    assert monitor.to_dict() == {
        '__class__': 'BeamStatsMonitor',
        'start_at_turn': 3,
        'stop_at_turn': 7,
        'every_n_turns': 2,
        'stats': ['num_particles', 'mean_x'],
        'particle_id_range': (2, 8),
        'coasting': True,
        'num_slices': 5,
    }

    line = xt.Line(elements=[monitor])
    line_from_dict = xt.Line.from_dict(line.to_dict())
    monitor_from_dict = line_from_dict['e0']
    assert monitor_from_dict.coasting
    assert monitor_from_dict.particle_id_range == (2, 8)
    assert monitor_from_dict.available_levels == ('beam', 'slice')
    assert monitor_from_dict.num_particles.shape == (2, 5)
    assert_equal(monitor_from_dict.selected_slots, [0])
    assert monitor_from_dict.zeta_centers is None


def test_beam_stats_monitor_coasting_rejects_start_new_frame():
    monitor = xt.BeamStatsMonitor(
        start_at_turn=3,
        stop_at_turn=7,
        every_n_turns=2,
        coasting=True,
        num_slices=5,
        stats=['num_particles'],
    )

    with pytest.raises(ValueError, match='start_new_frame.*coasting'):
        monitor.start_new_frame(start_at_turn=9)

    assert_equal(monitor.turns, [3, 5])


@for_all_test_contexts
def test_beam_stats_monitor_profiles_whole_beam(test_context):
    particles = xt.Particles(
        _context=test_context,
        p0c=7e12,
        x=[-0.75, -0.25, 0.25, 0.75, 1.25],
        y=[0., 0., 0., 0., 0.],
        weight=[1., 2., 3., 4., 5.],
    )
    monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=2,
        stats=['num_particles'],
        profiles={
            'x': {'range': (-1., 1.), 'num_bins': 4},
            'y': {'range': (-1., 1.), 'num_bins': 2},
        },
    )

    monitor.track(particles)
    particles.at_turn += 1
    particles.x = _to_context_array(
        test_context, [-0.75, -0.25, 0.25, 0.75, 1.25])
    particles.weight = _to_context_array(test_context, [5., 4., 3., 2., 1.])
    monitor.track(particles)

    assert monitor.profile_coordinates == ('x', 'y')
    assert monitor.profile_num_bins == {'x': 4, 'y': 2}
    assert_allclose(monitor.profile_bin_edges['x'],
                    [-1., -0.5, 0., 0.5, 1.])
    assert_allclose(monitor.profile_bin_centers['x'],
                    [-0.75, -0.25, 0.25, 0.75])
    assert_allclose(monitor.profiles['x'],
                    [[1., 2., 3., 4.],
                     [5., 4., 3., 2.]])
    assert_allclose(monitor.profiles['y'],
                    [[0., 15.],
                     [0., 15.]])
    assert_allclose(monitor.num_particles, [15., 15.])


@for_all_test_contexts
def test_beam_stats_monitor_profiles_slice_and_coasting_shapes(test_context):
    slice_particles = xt.Particles(
        _context=test_context,
        p0c=7e12,
        x=[-0.75, -0.25, 0.25, 0.75],
        zeta=[-0.75, -0.25, 0.25, 0.75],
        weight=[1., 2., 3., 4.],
    )
    slice_monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=1,
        zeta_range=(-1., 1.),
        num_slices=2,
        stats=['num_particles'],
        profiles={'x': {'range': (-1., 1.), 'num_bins': 4}},
    )

    slice_monitor.track(slice_particles)

    assert slice_monitor.profiles['x'].shape == (1, 1, 2, 4)
    assert_allclose(slice_monitor.profiles['x'][0, 0],
                    [[1., 2., 0., 0.],
                     [0., 0., 3., 4.]])

    coasting_monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=3,
        coasting=True,
        num_slices=4,
        stats=['num_particles'],
        profiles={
            'x': {'range': (0., 8.), 'num_bins': 4},
            'zeta': {'range': (-4., 4.), 'num_bins': 4},
        },
    )
    line = xt.Line(elements=[coasting_monitor, xt.Drift(length=8.)])
    line.build_tracker(_context=test_context)
    coasting_particles = xt.Particles(
        _context=test_context,
        p0c=7e12,
        x=[1., 3., 5., 7.],
        zeta=[3., 1., -1., -3.],
        weight=[1., 2., 3., 4.],
        at_turn=[1, 1, 1, 1],
    )

    # Coasting bins use the particle clock, not at_turn. Setting at_turn
    # does not set time_s, so initialize it to at_turn * C / (beta0*c).
    coasting_particles.time_s = 8. / (float(coasting_particles._xobject.beta0[0]) * 299792458.)
    line.track(coasting_particles, num_turns=1)

    assert coasting_monitor.profiles['x'].shape == (3, 4, 4)
    assert_allclose(
        coasting_monitor.profiles['x'],
        np.array([
            [[0., 0., 0., 0.],
             [0., 0., 0., 0.],
             [0., 0., 0., 0.],
             [0., 0., 0., 0.]],
            [[1., 0., 0., 0.],
             [0., 2., 0., 0.],
             [0., 0., 3., 0.],
             [0., 0., 0., 4.]],
            [[0., 0., 0., 0.],
             [0., 0., 0., 0.],
             [0., 0., 0., 0.],
             [0., 0., 0., 0.]],
        ]))
    assert_allclose(
        coasting_monitor.profiles['zeta'][1],
        [[0., 0., 0., 1.],
         [0., 0., 2., 0.],
         [0., 3., 0., 0.],
         [4., 0., 0., 0.]])


def test_beam_stats_monitor_profiles_validation():
    with pytest.raises(ValueError, match='Unknown coordinate'):
        xt.BeamStatsMonitor(
            start_at_turn=0,
            stop_at_turn=1,
            profiles={'not_a_coord': {'range': (-1., 1.), 'num_bins': 4}},
        )

    with pytest.raises(ValueError, match='missing `range`'):
        xt.BeamStatsMonitor(
            start_at_turn=0,
            stop_at_turn=1,
            profiles={'x': {'num_bins': 4}},
        )

    with pytest.raises(ValueError, match='num_bins.*positive'):
        xt.BeamStatsMonitor(
            start_at_turn=0,
            stop_at_turn=1,
            profiles={'x': {'range': (-1., 1.), 'num_bins': 0}},
        )

    with pytest.raises(ValueError, match='range.*increasing'):
        xt.BeamStatsMonitor(
            start_at_turn=0,
            stop_at_turn=1,
            profiles={'x': {'range': (1., -1.), 'num_bins': 4}},
        )

    with pytest.raises(ValueError, match='range.*finite'):
        xt.BeamStatsMonitor(
            profiles={'x': {'range': (-1e308, 1e308), 'num_bins': 4}},
        )

    with pytest.raises(ValueError, match='unsupported keys'):
        xt.BeamStatsMonitor(
            start_at_turn=0,
            stop_at_turn=1,
            profiles={
                'x': {
                    'coordinate': 'x',
                    'range': (-1., 1.),
                    'num_bins': 4,
                },
            },
        )


@for_all_test_contexts
def test_beam_stats_monitor_reset_data(test_context):
    particles = xt.Particles(
        _context=test_context,
        p0c=7e12,
        x=[1., 3.],
        px=[0., 0.],
        y=[0., 0.],
        py=[0., 0.],
        zeta=[0., 0.],
        delta=[0., 0.],
        weight=[2., 1.],
    )
    monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=1,
        stats=['num_particles', 'mean_x', 'sigma_x'],
        profiles={'x': {'range': (0., 4.), 'num_bins': 2}},
    )

    monitor.track(particles)

    assert_allclose(monitor.num_particles, [3.])
    assert_allclose(monitor.mean_x, [5. / 3.])
    assert_allclose(monitor.profiles['x'], [[2., 1.]])
    if isinstance(test_context, xo.ContextCpu):
        assert isinstance(monitor.data.num_particles, np.ndarray)

    monitor._reset_data()

    assert_allclose(monitor.num_particles, [0.])
    assert_allclose(monitor.mean_x, [0.])
    assert_allclose(monitor.profiles['x'], [[0., 0.]])
    for field in monitor._RAW_FIELDS:
        assert_allclose(_to_numpy(test_context, getattr(monitor.data, field)),
                        0.)


@for_all_test_contexts
@pytest.mark.parametrize('mode', ['beam', 'bunch', 'slice', 'coasting'])
@pytest.mark.parametrize('with_profiles', [False, True])
def test_beam_stats_monitor_clear(test_context, mode, with_profiles):
    mode_kwargs = {}
    if mode in ('bunch', 'slice'):
        mode_kwargs.update(filled_slots=[0, 1], selected_slots=[1, 0],
                           bunch_spacing_zeta=10.)
    if mode == 'slice':
        mode_kwargs.update(zeta_range=(-1., 1.), num_slices=2)
    elif mode == 'coasting':
        mode_kwargs.update(coasting=True, num_slices=4)

    monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=3, stop_at_turn=8, every_n_turns=2,
        particle_id_range=(0, 2),
        stats=['num_particles', 'mean_x', 'sigma_x'],
        profiles=({'x': {'range': (0., 4.), 'num_bins': 2}}
                  if with_profiles else None),
        **mode_kwargs,
    )
    line = xt.Line(elements=[monitor, xt.Drift(length=100.)])
    line.build_tracker(_context=test_context)
    particles = xt.Particles(
        _context=test_context, p0c=7e12,
        x=[1., 3.], zeta=[-0.5, -10.5], weight=[2., 1.], at_turn=3,
    )
    # Coasting bins use the particle clock, not at_turn. Setting at_turn
    # does not set time_s, so initialize it to at_turn * C / (beta0*c).
    particles.time_s = 3 * 100. / (float(particles._xobject.beta0[0]) * 299792458.)
    configuration = monitor.to_dict()
    xobject = monitor._xobject
    buffer = monitor._buffer
    tracker = line.tracker

    line.track(particles.copy(), num_turns=5)
    counts = monitor.num_particles.copy()
    means = monitor.mean_x.copy()
    profiles = {coord: values.copy()
                for coord, values in monitor.profiles.items()}
    assert np.sum(counts) > 0
    assert monitor._num_touched_records() == 3

    # Clearing twice is harmless, and the existing tracker can record again.
    for _ in range(2):
        monitor.clear()
        assert_equal(monitor.to_dict(), configuration)
        assert monitor._xobject is xobject
        assert monitor._buffer is buffer
        assert line.tracker is tracker
        assert_equal(monitor.turns, [3, 5, 7])
        for field in monitor._RAW_FIELDS:
            assert_allclose(
                _to_numpy(test_context, getattr(monitor.data, field)), 0.)
        assert_allclose(_to_numpy(test_context, monitor._profile_data.counts), 0.)
        assert_equal(_to_numpy(test_context, monitor.touched_records.value), 0)
        assert monitor._num_touched_records() == 0
        assert_allclose(monitor.num_particles, 0.)
        assert_allclose(monitor.mean_x, 0.)

    line.track(particles.copy(), num_turns=5)
    assert_allclose(monitor.num_particles, counts)
    assert_allclose(monitor.mean_x, means)
    for coord, values in profiles.items():
        assert_allclose(monitor.profiles[coord], values)


@for_all_test_contexts
def test_beam_stats_monitor_clear_hdf5(test_context, tmp_path):
    h5py = pytest.importorskip('h5py')
    output_file = tmp_path / 'beam_stats_monitor_clear.h5'
    monitor = xt.BeamStatsMonitor(
        _context=test_context, stop_at_turn=3,
        stats=['num_particles', 'mean_x'], output_file=output_file,
    )
    particles = xt.Particles(_context=test_context, p0c=7e12, x=[1., 3.])
    monitor.track(particles)
    monitor.save_to_file()

    # Discard an unsaved record. Saving after clear must not append it.
    particles.at_turn += 1
    monitor.track(particles)
    monitor.clear()
    monitor.save_to_file()
    assert monitor._output_file == output_file
    with h5py.File(output_file, 'r') as h5file:
        assert_equal(h5file['turns'][...], [0])
        assert_allclose(h5file['stats/beam/num_particles'][...], [2.])
        assert_allclose(h5file['stats/beam/mean_x'][...], [2.])

    particles.x *= 2
    monitor.track(particles)
    monitor.save_to_file()
    with h5py.File(output_file, 'r') as h5file:
        assert_equal(h5file['turns'][...], [0, 1])
        assert_allclose(h5file['stats/beam/num_particles'][...], [2., 2.])
        assert_allclose(h5file['stats/beam/mean_x'][...], [2., 4.])


@for_all_test_contexts
def test_beam_stats_monitor_save_to_file_hdf5(test_context, tmp_path):
    h5py = pytest.importorskip('h5py')

    particles = xt.Particles(
        _context=test_context,
        p0c=7e12,
        x=[1., 3., 10.],
        px=[0.1, 0.3, 1.0],
        y=[2., 4., 20.],
        py=[0.2, 0.4, 2.0],
        zeta=[-0.5, -0.25, 0.5],
        delta=[0.01, 0.03, 0.1],
        weight=[2., 1., 4.],
    )
    output_file = tmp_path / 'beam_stats_monitor.h5'
    monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=1,
        zeta_range=(-1., 1.),
        num_slices=2,
        stats=['num_particles', 'mean_x', 'sigma_x'],
        profiles={'x': {'range': (0., 12.), 'num_bins': 3}},
        output_file=output_file,
    )

    monitor.track(particles)
    monitor.save_to_file()
    monitor.save_to_file()

    with h5py.File(output_file, 'r') as h5file:
        assert h5file.attrs['schema_version'] == 1
        assert h5file.attrs['class'] == 'BeamStatsMonitor'
        assert h5file.attrs['default_level'] == 'slice'
        assert h5file.attrs['n_records_per_frame'] == 1
        assert_equal(h5file.attrs['particle_id_range'], [-1, -1])
        assert_equal(h5file.attrs['stats'].astype(str),
                     ['num_particles', 'mean_x', 'sigma_x'])
        assert_equal(h5file.attrs['available_levels'].astype(str),
                     ['beam', 'bunch', 'slice'])
        assert_equal(h5file['turns'][...], [0])
        assert 'frames' not in h5file
        assert_equal(h5file['selected_slots'][...], [0])
        assert_allclose(h5file['zeta_centers'][...], [[-0.5, 0.5]])
        assert 'moments' not in h5file
        assert_allclose(h5file['stats/slice/mean_x'][...],
                        monitor.get('mean_x', level='slice'))
        assert_allclose(h5file['stats/bunch/sigma_x'][...],
                        monitor.get('sigma_x', level='bunch'))
        assert_allclose(h5file['stats/beam/num_particles'][...],
                        monitor.get('num_particles', level='beam'))
        assert_equal(h5file.attrs['profile_coordinates'].astype(str), ['x'])
        assert_allclose(h5file['profiles/x/bin_edges'][...],
                        [0., 4., 8., 12.])
        assert_allclose(h5file['profiles/x/bin_centers'][...],
                        [2., 6., 10.])
        assert_allclose(h5file['profiles/x/counts'][...],
                        monitor.profiles['x'])


def test_beam_stats_monitor_output_file_is_initialized_on_creation(tmp_path):
    h5py = pytest.importorskip('h5py')

    output_file = tmp_path / 'beam_stats_monitor_existing.h5'
    with h5py.File(output_file, 'w') as h5file:
        h5file.create_dataset('old_data', data=[1, 2, 3])

    xt.BeamStatsMonitor(
        start_at_turn=0,
        stop_at_turn=2,
        stats=['num_particles', 'mean_x'],
        particle_id_range=(3, 5),
        output_file=output_file,
    )

    with h5py.File(output_file, 'r') as h5file:
        assert 'old_data' not in h5file
        assert h5file.attrs['class'] == 'BeamStatsMonitor'
        assert_equal(h5file.attrs['particle_id_range'], [3, 5])
        assert_equal(h5file.attrs['stats'].astype(str),
                     ['num_particles', 'mean_x'])
        assert_equal(h5file['filled_slots'][...], [])
        assert_equal(h5file['selected_slots'][...], [])
        assert 'turns' not in h5file
        assert 'stats' not in h5file


@for_all_test_contexts
def test_beam_stats_monitor_save_to_file_creates_filename(
        test_context, tmp_path):
    h5py = pytest.importorskip('h5py')

    output_file = tmp_path / 'beam_stats_monitor_save_later.h5'

    particles = xt.Particles(
        _context=test_context,
        p0c=7e12,
        x=[1., 3.],
        px=[0., 0.],
        y=[0., 0.],
        py=[0., 0.],
        zeta=[0., 0.],
        delta=[0., 0.],
        weight=[1., 1.],
    )
    monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=2,
        stats=['num_particles', 'mean_x'],
    )
    monitor.track(particles)

    monitor.save_to_file(output_file)
    monitor.save_to_file(output_file)

    with h5py.File(output_file, 'r') as h5file:
        assert_equal(h5file['turns'][...], [0])
        assert_allclose(h5file['stats/beam/num_particles'][...], [2.])
        assert_allclose(h5file['stats/beam/mean_x'][...], [2.])


@for_all_test_contexts
def test_beam_stats_monitor_save_to_file_appends_existing_filename(
        test_context, tmp_path):
    h5py = pytest.importorskip('h5py')

    output_file = tmp_path / 'beam_stats_monitor_append_later.h5'
    particles = xt.Particles(
        _context=test_context,
        p0c=7e12,
        x=[1., 3.],
        px=[0., 0.],
        y=[0., 0.],
        py=[0., 0.],
        zeta=[0., 0.],
        delta=[0., 0.],
        weight=[1., 1.],
    )

    first_monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=2,
        stats=['num_particles', 'mean_x'],
        output_file=output_file,
    )
    first_monitor.track(particles)
    first_monitor.save_to_file()

    second_monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=2,
        stats=['num_particles', 'mean_x'],
    )
    particles.at_turn = 0
    second_monitor.track(particles)
    particles.at_turn += 1
    particles.x += 2
    second_monitor.track(particles)

    second_monitor.save_to_file(output_file)
    second_monitor.save_to_file(output_file)

    with h5py.File(output_file, 'r') as h5file:
        assert_equal(h5file['turns'][...], [0, 1])
        assert_allclose(h5file['stats/beam/num_particles'][...], [2., 2.])
        assert_allclose(h5file['stats/beam/mean_x'][...], [2., 4.])


@for_all_test_contexts
def test_beam_stats_monitor_save_to_file_rejects_invalid_existing_file(
        test_context, tmp_path):
    h5py = pytest.importorskip('h5py')

    output_file = tmp_path / 'beam_stats_monitor_invalid.h5'
    with h5py.File(output_file, 'w') as h5file:
        h5file.create_dataset('old_data', data=[1, 2, 3])

    particles = xt.Particles(
        _context=test_context,
        p0c=7e12,
        x=[1., 3.],
        px=[0., 0.],
        y=[0., 0.],
        py=[0., 0.],
        zeta=[0., 0.],
        delta=[0., 0.],
        weight=[1., 1.],
    )
    monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=2,
        stats=['num_particles', 'mean_x'],
    )
    monitor.track(particles)

    with pytest.raises(ValueError, match='not empty'):
        monitor.save_to_file(output_file)

    with h5py.File(output_file, 'r') as h5file:
        assert 'old_data' in h5file


@for_all_test_contexts
def test_beam_stats_monitor_hdf5_progressive_save_to_file(
        test_context, tmp_path):
    h5py = pytest.importorskip('h5py')

    output_file = tmp_path / 'beam_stats_monitor_progress.h5'
    monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=3,
        stats=['num_particles', 'mean_x'],
        output_file=output_file,
    )

    particles = xt.Particles(
        _context=test_context,
        p0c=7e12,
        x=[1., 3.],
        px=[0., 0.],
        y=[0., 0.],
        py=[0., 0.],
        zeta=[0., 0.],
        delta=[0., 0.],
        weight=[1., 1.],
    )

    monitor.track(particles)
    monitor.save_to_file()

    with h5py.File(output_file, 'r') as h5file:
        assert_equal(h5file['turns'][...], [0])
        assert_allclose(h5file['stats/beam/num_particles'][...], [2.])
        assert_allclose(h5file['stats/beam/mean_x'][...], [2.])

    particles.x = _to_context_array(test_context, [10., 20.])
    particles.at_turn += 1
    monitor.track(particles)
    monitor.save_to_file()
    monitor.save_to_file()

    with h5py.File(output_file, 'r') as h5file:
        assert_equal(h5file['turns'][...], [0, 1])
        assert_allclose(h5file['stats/beam/num_particles'][...], [2., 2.])
        assert_allclose(h5file['stats/beam/mean_x'][...], [2., 15.])
        assert 'frames' not in h5file
        assert 'moments' not in h5file


@for_all_test_contexts
def test_beam_stats_monitor_hdf5_start_new_frame(test_context, tmp_path):
    h5py = pytest.importorskip('h5py')

    output_file = tmp_path / 'beam_stats_monitor_new_frame.h5'
    monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=1,
        stats=['num_particles', 'mean_x'],
        output_file=output_file,
    )

    particles = xt.Particles(
        _context=test_context,
        p0c=7e12,
        x=[1., 3.],
        px=[0., 0.],
        y=[0., 0.],
        py=[0., 0.],
        zeta=[0., 0.],
        delta=[0., 0.],
        weight=[1., 1.],
    )
    monitor.track(particles)
    monitor.save_to_file()

    monitor.start_new_frame(start_at_turn=1)
    assert_equal(monitor.turns, [1])
    assert_allclose(monitor.num_particles, [0.])

    particles = xt.Particles(
        _context=test_context,
        p0c=7e12,
        x=[10., 20.],
        px=[0., 0.],
        y=[0., 0.],
        py=[0., 0.],
        zeta=[0., 0.],
        delta=[0., 0.],
        weight=[1., 1.],
        at_turn=[1, 1],
    )
    monitor.track(particles)
    monitor.save_to_file()

    with h5py.File(output_file, 'r') as h5file:
        assert_equal(h5file['turns'][...], [0, 1])
        assert_allclose(h5file['stats/beam/num_particles'][...], [2., 2.])
        assert_allclose(h5file['stats/beam/mean_x'][...], [2., 15.])
        assert 'frames' not in h5file


@for_all_test_contexts
def test_beam_stats_monitor_to_dict_stores_configuration_only(test_context):
    particles = xt.Particles(
        _context=test_context,
        p0c=7e12,
        x=[1., 2.],
        px=[0., 0.],
        y=[0., 0.],
        py=[0., 0.],
        zeta=[-0.2, -10.2],
        delta=[0., 0.],
        weight=[1., 1.],
    )
    monitor = xt.BeamStatsMonitor(
        _context=test_context,
        start_at_turn=0,
        stop_at_turn=2,
        every_n_turns=1,
        zeta_range=(-0.5, 0.5),
        num_slices=2,
        filled_slots=[0, 1],
        selected_slots=[1],
        bunch_spacing_zeta=10.,
        particle_id_range=(1, 3),
        stats=['num_particles', 'mean_x'],
        profiles={'x': {'range': (-1., 1.), 'num_bins': 4}},
    )
    line = xt.Line(elements=[monitor])
    line.build_tracker(_context=test_context)

    line.track(particles, num_turns=1)
    assert_allclose(monitor.num_particles, [[[1., 0.]], [[0., 0.]]])

    monitor_dict = monitor.to_dict()
    assert 'data' not in monitor_dict
    assert monitor_dict == {
        '__class__': 'BeamStatsMonitor',
        'start_at_turn': 0,
        'stop_at_turn': 2,
        'every_n_turns': 1,
        'stats': ['num_particles', 'mean_x'],
        'zeta_range': (-0.5, 0.5),
        'num_slices': 2,
        'filled_slots': [0, 1],
        'selected_slots': [1],
        'bunch_spacing_zeta': 10.0,
        'particle_id_range': (1, 3),
        'profiles': {'x': {'range': (-1.0, 1.0), 'num_bins': 4}},
    }
    assert 'data' not in line.to_dict()['elements']['e0']

    line_from_dict = xt.Line.from_dict(line.to_dict())
    monitor_from_dict = line_from_dict['e0']
    assert monitor_from_dict.stats == ('num_particles', 'mean_x')
    assert monitor_from_dict.particle_id_range == (1, 3)
    assert monitor_from_dict.available_levels == ('beam', 'bunch', 'slice')
    assert_equal(monitor_from_dict.selected_slots, [1])
    assert_allclose(monitor_from_dict.zeta_centers, [[-10.25, -9.75]])
    assert_allclose(monitor_from_dict.num_particles,
                    np.zeros((2, 1, 2)))
    assert monitor_from_dict.profile_coordinates == ('x',)
    assert_allclose(monitor_from_dict.profiles['x'],
                    np.zeros((2, 1, 2, 4)))


@for_all_test_contexts
def test_beam_stats_monitor_physical_selectors(test_context):
    monitor = xt.BeamStatsMonitor(
        _context=test_context, start_at_turn=10, stop_at_turn=20,
        every_n_turns=2, filled_slots=[0, 7], selected_slots=[7, 0],
        bunch_spacing_zeta=4., stats=['num_particles'])
    monitor.data.num_particles[:] = _to_context_array(test_context, np.arange(10.))

    assert monitor.record_index(18) == 4
    assert monitor.slot_index(0) == 1
    assert_equal(monitor.get('num_particles', turn=[18, 10, 18], slot=[0, 7]),
                 [[9., 8.], [1., 0.], [9., 8.]])
    with pytest.raises(ValueError):
        monitor.record_index(11)
    with pytest.raises(ValueError):
        monitor.slot_index(2)

    monitor.start_new_frame(21)
    assert monitor.record_index(21) == 0
    assert_equal(monitor.get('num_particles', turn=21), [0., 0.])
    with pytest.raises(ValueError):
        monitor.record_index(18)
