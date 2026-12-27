# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2021.                 #
# ######################################### #

import json
import pathlib

import numpy as np
import pytest
from numpy.testing import assert_equal, assert_allclose

import xobjects as xo
import xpart as xp
import xtrack as xt
from xobjects.test_helpers import for_all_test_contexts

test_data_folder = pathlib.Path(
        __file__).parent.joinpath('../test_data').absolute()


@pytest.fixture(scope='module')
def line0(temp_context_default_mod):
    # The fixture `temp_context_default_mod` is defined in conftest.py and is
    # needed here as the non-empty context after the tests that invoke
    # this fixture would trigger an error (due to the empty context check).
    # See `conftest.py` for more details.
    with open(test_data_folder.joinpath(
            'hllhc15_noerrors_nobb/line_and_particle.json')) as f:
        dct = json.load(f)

    line0 = xt.Line.from_dict(dct['line'])
    line0.particle_ref = xp.Particles.from_dict(dct['particle'])
    line0.build_tracker()
    return line0


@pytest.fixture(scope='module')
def particles0(line0, temp_context_default_mod):
    # See the comment in `line0` fixture.
    particles0 = xp.generate_matched_gaussian_bunch(line=line0,
                                                    num_particles=50,
                                                    nemitt_x=2.5e-6,
                                                    nemitt_y=2.5e-6,
                                                    sigma_z=9e-2)
    return particles0


@for_all_test_contexts
def test_constructor(test_context):
    with pytest.warns(DeprecationWarning, match='BeamPositionMonitor is deprecated'):
        elements = [
            #xt.ParticlesMonitor(_context=test_context, start_at_turn=0, stop_at_turn=10, num_particles=42),
            #xt.LastTurnsMonitor(_context=test_context, n_last_turns=5, num_particles=42),
            xt.BeamPositionMonitor(_context=test_context, stop_at_turn=10),
        ]

    # test to_dict / from_dict
    for ee in elements:
        dd = ee.to_dict()
        with pytest.warns(DeprecationWarning, match='BeamPositionMonitor is deprecated'):
            nee = ee.__class__.from_dict(dd, _context=test_context)
        # Check that the two objects are bitwise identical
        if not isinstance(test_context, xo.ContextCpu):
            ee.move(_context=xo.ContextCpu())
            nee.move(_context=xo.ContextCpu())
        assert (ee._xobject._buffer.buffer[ee._xobject._offset:ee._xobject._size]
                - nee._xobject._buffer.buffer[
                    nee._xobject._offset:nee._xobject._size]).sum() == 0


@for_all_test_contexts
def test_monitor(test_context, line0, particles0):
    num_particles = len(particles0.x)
    line = line0.copy(_context=test_context)
    line.build_tracker(_context=test_context)
    particles = particles0.copy(_context=test_context)

    # Test implicit monitor
    num_turns = 30
    line.track(particles, num_turns=num_turns, turn_by_turn_monitor=True)
    mon = line.record_last_track
    assert np.all(mon.x.shape == np.array([50, 30]))
    assert np.all(mon.at_turn[3, :] == np.arange(0, num_turns))
    assert np.all(mon.particle_id[:, 3] == np.arange(0, num_particles))
    assert np.all(mon.at_element[:, :] == 0)
    assert np.all(mon.pzeta[:, 0] == particles0.pzeta)

    # Test explicit monitor passed to track
    monitor = xt.ParticlesMonitor(_context=test_context,
                                  start_at_turn=5, stop_at_turn=15,
                                  num_particles=num_particles)
    particles = particles0.copy(_context=test_context)
    num_turns = 30
    line.track(particles, num_turns=num_turns, turn_by_turn_monitor=monitor)
    assert np.all(monitor.x.shape == np.array([50, 10]))
    assert np.all(monitor.at_turn[3, :] == np.arange(5, 15))
    assert np.all(monitor.particle_id[:, 3] == np.arange(0, num_particles))
    assert np.all(monitor.at_element[:, :] == 0)
    assert np.all(monitor.pzeta[:, 0] == mon.pzeta[:, 5]) #5 in mon because the 0th entry of monitor is the 5th turn (5th entry in mon)

    # Test to_dict/from_dict round trip
    dct = monitor.to_dict()
    assert 'data' not in dct
    assert dct['auto_to_numpy'] is True
    monitor2 = xt.ParticlesMonitor.from_dict(dct, _context=test_context)
    assert bool(monitor2.auto_to_numpy) is True
    assert np.all(monitor2.x.shape == np.array([50, 10]))
    assert np.all(monitor2.x == 0)
    assert np.all(monitor2.at_turn == 0)
    assert np.all(monitor2.particle_id == 0)

    particles = particles0.copy(_context=test_context)
    line.track(particles, num_turns=num_turns, turn_by_turn_monitor=monitor2)
    assert np.all(monitor2.at_turn[3, :] == np.arange(5, 15))
    assert np.all(monitor2.particle_id[:, 3] == np.arange(0, num_particles))
    assert np.all(monitor2.at_element[:, :] == 0)
    assert np.all(monitor2.pzeta[:, 0] == mon.pzeta[:, 5]) #5 in mon because the 0th entry of monitor is the 5th turn (5th entry in mon)

    monitor.auto_to_numpy = False
    dct = monitor.to_dict()
    assert dct['auto_to_numpy'] is False
    monitor2 = xt.ParticlesMonitor.from_dict(dct, _context=test_context)
    assert bool(monitor2.auto_to_numpy) is False
    monitor.auto_to_numpy = True

    # Test explicit monitor used in in stand-alone mode
    mon2 = xt.ParticlesMonitor(_context=test_context,
                               start_at_turn=5, stop_at_turn=15,
                               num_particles=num_particles)
    particles = particles0.copy(_context=test_context)
    num_turns = 30
    for ii in range(num_turns):
        mon2.track(particles)
        line.track(particles)
    assert np.all(mon2.x.shape == np.array([50, 10]))
    assert np.all(mon2.at_turn[3, :] == np.arange(5, 15))
    assert np.all(mon2.particle_id[:, 3] == np.arange(0, num_particles))
    assert np.all(mon2.at_element[:, :] == 0)
    assert np.all(mon2.pzeta[:, 0] == mon.pzeta[:, 5]) #5 in mon because the 0th entry of monitor is the 5th turn (5th entry in mon)

    # Test monitors with multiple frames
    monitor_multiframe = xt.ParticlesMonitor(_context=test_context,
                                             start_at_turn=5, stop_at_turn=10,
                                             n_repetitions=3,
                                             repetition_period=20,
                                             num_particles=num_particles)
    particles = particles0.copy(_context=test_context)
    num_turns = 100
    line.track(particles,
                  num_turns=num_turns,
                  turn_by_turn_monitor=monitor_multiframe)
    assert np.all(monitor_multiframe.x.shape == np.array([3, 50, 5]))
    assert np.all(monitor_multiframe.at_turn[1, 3, :] == np.arange(25, 30))
    assert np.all(monitor_multiframe.particle_id[2, :, 3] == np.arange(0,
                                                             num_particles))
    assert np.all(monitor_multiframe.at_element[:, :, :] == 0)
    assert np.all(monitor_multiframe.pzeta[0, :, 0] == mon.pzeta[:, 5]) #5 in mon because the 0th entry of monitor is the 5th turn (5th entry in mon)

    # Test monitors installed in a line
    monitor_ip5 = xt.ParticlesMonitor(start_at_turn=5, stop_at_turn=15,
                                      num_particles=num_particles)
    monitor_ip8 = xt.ParticlesMonitor(start_at_turn=5, stop_at_turn=15,
                                      num_particles=num_particles)
    line_w_monitor = line0.copy()
    line_w_monitor.insert('mymon5', at=0, from_='ip5', obj=monitor_ip5)
    line_w_monitor.insert('mymon8', at=0, from_='ip8', obj=monitor_ip8)

    line_w_monitor.build_tracker(_context=test_context)

    particles = particles0.copy(_context=test_context)
    num_turns = 50
    line_w_monitor.track(particles, num_turns=num_turns)

    assert np.all(monitor_ip5.x.shape == np.array([50, 10]))
    assert np.all(monitor_ip5.at_turn[3, :] == np.arange(5, 15))
    assert np.all(monitor_ip5.particle_id[:, 3] == np.arange(0, num_particles))
    assert np.all(monitor_ip5.at_element[:, :]
                        == line_w_monitor.element_names.index('ip5') - 1)

    assert np.all(monitor_ip8.x.shape == np.array([50, 10]))
    assert np.all(monitor_ip8.at_turn[3, :] == np.arange(5, 15))
    assert np.all(monitor_ip8.particle_id[:, 3] == np.arange(0, num_particles))
    assert np.all(monitor_ip8.at_element[:, :]
                        == line_w_monitor.element_names.index('ip8') - 1)

    line_w_monitor_dct = line_w_monitor.to_dict()
    assert 'data' not in line_w_monitor_dct['elements']['mymon5']
    assert 'data' not in line_w_monitor_dct['elements']['mymon8']
    line_w_monitor_reloaded = xt.Line.from_dict(line_w_monitor_dct)
    reloaded_monitor_ip5 = line_w_monitor_reloaded['mymon5']
    assert np.all(reloaded_monitor_ip5.x.shape == np.array([50, 10]))
    assert np.all(reloaded_monitor_ip5.x == 0)


@for_all_test_contexts
def test_last_turns_monitor(test_context):
    particles = xp.Particles(p0c=6.5e12, x=[1,2,3,4,5,6], _context=test_context)

    monitor = xt.LastTurnsMonitor(n_last_turns=5, particle_id_range=(1, 5), _context=test_context)

    line = xt.Line([monitor])
    line.build_tracker(_context=test_context)

    for turn in range(10):

        line.track(particles, num_turns=1)

        # Note that indices are re-ordered upon particle loss on CPU contexts,
        # so sort before manipulation
        if isinstance(test_context, xo.ContextCpu):
            particles.sort(interleave_lost_particles=True)

        particles.x[0] += 1
        particles.x[1] -= 1
        particles.x[2] += 2
        particles.x[3] -= 2
        particles.x[4] += 3
        particles.x[5] -= 3
        if turn == 2:
            particles.state[1] = 0
        if turn == 4:
            particles.state[2] = 0
        if turn == 6:
            particles.state[3] = 0

        if isinstance(test_context, xo.ContextCpu):
            particles.reorganize()


    assert np.all(monitor.particle_id == np.array([[0,0,1,1,1],[2]*5,[3]*5,[4]*5]))
    assert np.all(monitor.at_turn == np.array([np.clip(n-np.arange(4,-1,-1),0,None) for n in (2,4,6,9)]))
    assert np.all(monitor.x == np.array([[0,0,2,1,0],[3,5,7,9,11],[0,-2,-4,-6,-8],[20,23,26,29,32]]))


@for_all_test_contexts
def test_beam_profile_monitor(test_context):
    gen = np.random.default_rng(seed=38715345)

    npart = 512 # must be even and >= 512
    x = gen.normal(size=npart+4) # generate a few more to test "num_particles"
    y = gen.normal(size=npart+4)

    particles = xp.Particles(
        p0c=6.5e12,
        x=x,
        y=y,
        zeta=-2.99792458e8*np.tile([0.0, 0.5], x.size//2),
        _context=test_context,
    )

    nbins = 100

    with pytest.warns(DeprecationWarning, match='BeamProfileMonitor is deprecated'):
        monitor = xt.BeamProfileMonitor(
            num_particles=npart,
            start_at_turn=0,
            stop_at_turn=10,
            frev=1,
            sampling_frequency=2,
            n=nbins,
            x_range=5,
            y_range=(-4,2),
            _context=test_context,
        )

    line = xt.Line([monitor])
    line.build_tracker(_context=test_context)

    for turn in range(11): # track a few more than we record to test "stop_at_turn"
        # Note that indices are re-ordered upon particle loss on CPU contexts,
        # so sort before manipulation
        if isinstance(test_context, xo.ContextCpu):
            particles.sort(interleave_lost_particles=True)

        # manipulate particles for testing
        particles.x[0] += 0.1
        particles.y[0] -= 0.1
        if turn == 8:
            particles.state[256:] = 0
        if turn == 9:
            particles.state[:] = 0

        if isinstance(test_context, xo.ContextCpu):
            particles.reorganize()

        # track and monitor
        line.track(particles, num_turns=1)


    # Check against expected values
    expected_x_intensity = np.zeros((20, nbins))
    expected_y_intensity = np.zeros((20, nbins))
    for turn in range(10):
        for sub in range(2):
            lim = {8:256, 9:0}.get(turn, npart) # consider dead particles in last turns
            x_sub = np.copy(x[:lim][sub::2])
            y_sub = np.copy(y[:lim][sub::2])
            if sub == 0 and lim > 0:
                x_sub[0] += 0.1 * (turn+1)
                y_sub[0] -= 0.1 * (turn+1)
            # benchmark against numpy's histogram function
            hist_x, edges_x = np.histogram(x_sub, bins=nbins, range=(-2.5, 2.5))
            hist_y, edges_y = np.histogram(y_sub, bins=nbins, range=(-4, 2))
            expected_x_intensity[2*turn+sub, :] = hist_x
            expected_y_intensity[2*turn+sub, :] = hist_y

    assert_allclose(monitor.x_edges, edges_x, err_msg="Monitor x_edges does not match expected values")
    assert_allclose(monitor.y_edges, edges_y, err_msg="Monitor y_edges does not match expected values")    
    assert_allclose(monitor.x_grid, (edges_x[1:]+edges_x[:-1])/2, err_msg="Monitor x_grid does not match expected values")
    assert_allclose(monitor.y_grid, (edges_y[1:]+edges_y[:-1])/2, err_msg="Monitor y_grid does not match expected values")
    assert_allclose(monitor.x_intensity, expected_x_intensity, err_msg="Monitor x_intensity does not match expected values")
    assert_allclose(monitor.y_intensity, expected_y_intensity, err_msg="Monitor y_intensity does not match expected values")


@for_all_test_contexts
def test_collective_ebe_monitor(test_context, line0, particles0):
    num_turns = 30

    # Turn-by-turn mode
    monitor_mode = True
    # Line without collective elements
    line = line0.copy()
    line.build_tracker(_context=test_context)
    particles = particles0.copy(_context=test_context)

    line.track(particles, num_turns=num_turns, turn_by_turn_monitor=monitor_mode)
    recoded_track_x = line.record_last_track.x

    # Line with collective elements
    line_collective = line0.copy()
    line_collective.elements[2].iscollective = True # Thick element (Drift)
    line_collective.elements[2].move(_context=test_context)
    line_collective.elements[12000].iscollective = True
    line_collective.elements[12000].move(_context=test_context)
    line_collective.build_tracker(_context=test_context)
    particles_collective = particles0.copy(_context=test_context)

    line_collective.track(
        particles_collective,
        num_turns=num_turns,
        turn_by_turn_monitor=monitor_mode,
    )
    recoded_track_x_collective = line_collective.record_last_track.x

    xo.assert_allclose(recoded_track_x, recoded_track_x_collective)

    # Element by element mode
    monitor_mode = 'ONE_TURN_EBE'
    # Line without collective elements
    line = line0.copy()
    line.build_tracker(_context=test_context)
    particles = particles0.copy(_context=test_context)

    line.track(particles, num_turns=num_turns, turn_by_turn_monitor=monitor_mode)
    recoded_track_x = line.record_last_track.x

    # Line with collective elements
    line_collective = line0.copy()
    line_collective.elements[2].iscollective = True # Thick element (Drift)
    line_collective.elements[2].move(_context=test_context)
    line_collective.elements[12000].iscollective = True
    line_collective.elements[12000].move(_context=test_context)
    line_collective.build_tracker(_context=test_context)
    particles_collective = particles0.copy(_context=test_context)

    line_collective.track(
        particles_collective,
        num_turns=num_turns,
        turn_by_turn_monitor=monitor_mode,
    )
    recoded_track_x_collective = line_collective.record_last_track.x
    xo.assert_allclose(recoded_track_x, recoded_track_x_collective)


@for_all_test_contexts
def test_beam_size_monitor(test_context):

    npart = 512 # must be even and >= 512
    x = np.linspace(-0.1, 0.1, npart+4)**2 # generate a few more than we record to test "num_particles"

    particles = xp.Particles(
        p0c=6.5e12,
        x=x,
        y=10*x,
        zeta=-2.99792458e8*np.tile([0.0, 0.5], (npart+4)//2),
        _context=test_context,
    )

    with pytest.warns(DeprecationWarning, match='BeamSizeMonitor is deprecated'):
        monitor = xt.BeamSizeMonitor(
            num_particles=npart,
            start_at_turn=0,
            stop_at_turn=10,
            frev=1,
            sampling_frequency=2,
            _context=test_context,
        )

    line = xt.Line([monitor])
    line.build_tracker(_context=test_context)

    for turn in range(11): # track a few more than we record to test "stop_at_turn"
        # Note that indices are re-ordered upon particle loss on CPU contexts,
        # so sort before manipulation
        if isinstance(test_context, xo.ContextCpu):
            particles.sort(interleave_lost_particles=True)

        # manipulate particles for testing
        particles.x[0] += 0.005
        particles.y[0] += 0.05
        if turn == 8:
            particles.state[256:] = 0
        if turn == 9:
            particles.state[:] = 0

        if isinstance(test_context, xo.ContextCpu):
            particles.reorganize()

        # track and monitor
        line.track(particles, num_turns=1)

    # Check against expected values
    expected_count = np.tile([npart//2, npart//2], 10)
    expected_count[16:18] = 128
    expected_count[18:20] = 0
    assert_equal(monitor.count, expected_count, err_msg="Monitor count does not match expected particle count")

    x = x[:npart].reshape((-1, 2))
    expected_x_sum = np.tile(np.sum(x, axis=0), 10)
    expected_x_sum[0::2] += 0.005*np.arange(1, 11)
    expected_x_sum[16:18] -= np.sum(x[128:, :], axis=0)
    expected_x_sum[18:20] = 0
    assert_allclose(monitor.x_sum, expected_x_sum, err_msg="Monitor x sum does not match expected values")
    assert_allclose(monitor.y_sum, 10*expected_x_sum, err_msg="Monitor y sum does not match expected values")

    expected_x_mean = np.zeros(20)
    expected_x_mean[:18] = expected_x_sum[:18]/expected_count[:18]
    expected_x_mean[18:20] = np.nan
    assert_allclose(monitor.x_mean, expected_x_mean, err_msg="Monitor x mean does not match expected values")
    assert_allclose(monitor.y_mean, 10*expected_x_mean, err_msg="Monitor y mean does not match expected values")

    expected_x2_sum = np.tile(np.sum(x**2, axis=0), 10)
    expected_x2_sum[0::2] += 2*x[0,0]*0.005*np.arange(1, 11) + (0.005*np.arange(1, 11))**2
    expected_x2_sum[16:18] -= np.sum(x[128:, :]**2, axis=0)
    expected_x2_sum[18:20] = 0
    assert_allclose(monitor.x2_sum, expected_x2_sum, err_msg="Monitor x^2 sum does not match expected values")
    assert_allclose(monitor.y2_sum, 100*expected_x2_sum, err_msg="Monitor y^2 sum does not match expected values")

    expected_x2_mean = np.zeros(20)
    expected_x2_mean[:18] = expected_x2_sum[:18]/expected_count[:18]
    expected_x2_mean[18:20] = np.nan
    expected_x_var = expected_x2_mean - expected_x_mean**2  # Var(x) = mean(x**2) - mean(x)**2
    assert_allclose(monitor.x_var, expected_x_var, err_msg="Monitor x variance does not match expected values")
    assert_allclose(monitor.y_var, 100*expected_x_var, err_msg="Monitor y variance does not match expected values")

    expected_x_std = expected_x_var**0.5
    assert_allclose(monitor.x_std, expected_x_std, err_msg="Monitor x standard deviation does not match expected values")
    assert_allclose(monitor.y_std, 10*expected_x_std, err_msg="Monitor y standard deviation does not match expected values")


@for_all_test_contexts
def test_beam_position_monitor(test_context):

    npart = 512 # must be even and >= 512
    particles = xp.Particles(
        p0c=6.5e12,
        x=0.1*np.arange(npart+4), # generate a few more than we record to test "num_particles"
        y=-0.1*np.arange(npart+4),
        zeta=-2.99792458e8*np.tile([0.0, 0.5], (npart+4)//2),
        _context=test_context,
    )

    with pytest.warns(DeprecationWarning, match='BeamPositionMonitor is deprecated'):
        monitor = xt.BeamPositionMonitor(
            num_particles=npart,
            start_at_turn=0,
            stop_at_turn=10,
            frev=1,
            sampling_frequency=2,
            _context=test_context,
        )

    line = xt.Line([monitor])
    line.build_tracker(_context=test_context)

    for turn in range(11): # track a few more than we record to test "stop_at_turn"
        # Note that indices are re-ordered upon particle loss on CPU contexts,
        # so sort before manipulation
        if isinstance(test_context, xo.ContextCpu):
            particles.sort(interleave_lost_particles=True)

        # manipulate particles for testing
        particles.x[0] += 0.5
        particles.y[0] -= 0.5
        if turn == 8:
            particles.state[256:] = 0
        if turn == 9:
            particles.state[:] = 0

        if isinstance(test_context, xo.ContextCpu):
            particles.reorganize()

        # track and monitor
        line.track(particles, num_turns=1)

    expected_count = np.tile([npart//2, npart//2], 10)
    expected_count[16:18] = 128
    expected_count[18:20] = 0
    assert_equal(monitor.count, expected_count, err_msg="Monitor count does not match expected particle count")

    expected_x_sum = np.tile([0.1*(npart-2)*npart/4, 0.1*npart*npart/4], 10)
    expected_x_sum[0::2] += 0.5*np.arange(1, 11)
    expected_x_sum[16:18] = [1625.6 + 4.5, 1638.4]
    expected_x_sum[18:20] = 0
    assert_allclose(monitor.x_sum, expected_x_sum, err_msg="Monitor x sum does not match expected values")
    assert_allclose(monitor.y_sum, -expected_x_sum, err_msg="Monitor y sum does not match expected values")

    expected_x_centroid = np.zeros(20)
    expected_x_centroid[:18] = expected_x_sum[:18]/expected_count[:18]
    expected_x_centroid[18:20] = np.nan
    assert_allclose(monitor.x_cen, expected_x_centroid, err_msg="Monitor x centroid does not match expected values")
    assert_allclose(monitor.y_cen, -expected_x_centroid, err_msg="Monitor y centroid does not match expected values")

def test_multi_element_monitor_mapping_reuse(temp_context_default_func):
    line = xt.Line(elements={
        'start': xt.Marker(), 'kick': xt.Multipole(knl=[-1e-4]),
        'd1': xt.Drift(length=1.), 'bpm1': xt.Marker(),
        'd2': xt.Drift(length=2.), 'bpm2': xt.Marker()})
    launch = xt.Particles(p0c=1e9)
    names = ['bpm2', 'bpm1']
    line.track(launch.copy(), multi_element_monitor_at=names)
    first = line.record_multi_element_last_track
    expected = first.get('x').copy()
    np.testing.assert_allclose(expected[0, 0], [3e-4, 1e-4], rtol=1e-6)
    cached = line.tracker._multi_element_monitor_mapping_cache

    # The cache accepts an equivalent tuple, and does not share mutable names
    # or recording data with an earlier monitor.
    first.obs_names[0] = 'edited'
    line.track(launch.copy(), multi_element_monitor_at=tuple(names))
    second = line.record_multi_element_last_track
    assert line.tracker._multi_element_monitor_mapping_cache is cached
    assert second.obs_names.tolist() == names
    np.testing.assert_array_equal(second.get('x'), expected)
    second.data[:] = 0.
    np.testing.assert_array_equal(first.get('x'), expected)

    # In-place selection changes must miss the cache, preserving output order.
    names.reverse()
    line.track(launch.copy(), multi_element_monitor_at=names)
    assert line.tracker._multi_element_monitor_mapping_cache is not cached
    np.testing.assert_array_equal(line.record_multi_element_last_track.get('x'),
                                  expected[:, :, ::-1])

    # Cycling changes element indices and rebuilds the tracker.
    line.cycle('bpm1')
    line.track(launch.copy(), multi_element_monitor_at=names)
    np.testing.assert_array_equal(line.record_multi_element_last_track.get('x'), 0.)
    line.track(launch.copy(), multi_element_monitor_at='_all_')
    assert line.record_multi_element_last_track.obs_names.tolist() == list(line.element_names)


@pytest.mark.parametrize("with_progress_bar", [False, True])
@pytest.mark.parametrize("iscollective", [False, True])
def test_multi_element_monitor(with_progress_bar, iscollective):

    line = xt.load(test_data_folder / 'hllhc15_thick/lhc_thick_with_knobs.json')

    if iscollective:
        line['mqwa.a4r7.b1'].iscollective = True
        line['mcbwh.4l7.b1'].iscollective = True
        line['bpm.23l5.b1'].iscollective = True
        line.discard_tracker()
        line.build_tracker()
        assert line.tracker.iscollective
    else:
        line.build_tracker()
        assert not line.tracker.iscollective

    # Get names of all BPMs in the line
    tt = line.get_table()
    tt_obs = tt.rows.match(name='bpm.*')
    tt_obs.name # is ['bpmw.4r7.b1', 'bpmwe.4r7.b1', 'bpmw.5r7.b1', ...,

    # Generate some particle
    p0 = xt.Particles(p0c=7e12, x=1e-6*np.arange(20),
                            y=2e-6*np.arange(20),
                            delta=1e-5*np.arange(20)
    )

    # Track particles for 10 turns, monitoring at all BPMs
    num_turns = 10
    p = p0.copy()
    line.track(p, num_turns=num_turns, multi_element_monitor_at=tt_obs.name,
               with_progress=(1 if with_progress_bar else None))

    # Get the recorded data
    mon = line.record_multi_element_last_track

    line_with_monitors = line.copy(shallow=True)

    nn_check_1 = 'bpm.17r3.b1'
    nn_check_2 = 'bpm.23l5.b1'

    mon_1 = xt.ParticlesMonitor(
        start_at_turn=0,
        stop_at_turn=num_turns,
        num_particles=len(p0.x))
    mon_2 = xt.ParticlesMonitor(
        start_at_turn=0,
        stop_at_turn=num_turns,
        num_particles=len(p0.x))

    line_with_monitors.insert('mon_1', mon_1, at=nn_check_1+'@start')
    line_with_monitors.insert('mon_2', mon_2, at=nn_check_2+'@start')
    p_ref = p0.copy()
    line_with_monitors.track(p_ref, num_turns=num_turns)
    xo.assert_allclose(mon.get('x', obs_name=nn_check_1), mon_1.x.T, atol=1e-14)
    xo.assert_allclose(mon.get('px', obs_name=nn_check_1), mon_1.px.T, atol=1e-14)
    xo.assert_allclose(mon.get('y', obs_name=nn_check_1), mon_1.y.T, atol=1e-14)
    xo.assert_allclose(mon.get('py', obs_name=nn_check_1), mon_1.py.T, atol=1e-14)
    xo.assert_allclose(mon.get('zeta', obs_name=nn_check_1), mon_1.zeta.T, atol=1e-14)
    xo.assert_allclose(mon.get('delta', obs_name=nn_check_1), mon_1.delta.T, atol=1e-14)
    xo.assert_allclose(mon.get('pzeta', obs_name=nn_check_1), mon_1.ptau.T / p0.beta0[0], atol=1e-14)

    xo.assert_allclose(mon.get('x', obs_name=nn_check_2), mon_2.x.T, atol=1e-14)
    xo.assert_allclose(mon.get('px', obs_name=nn_check_2), mon_2.px.T, atol=1e-14)
    xo.assert_allclose(mon.get('y', obs_name=nn_check_2), mon_2.y.T, atol=1e-14)
    xo.assert_allclose(mon.get('py', obs_name=nn_check_2), mon_2.py.T, atol=1e-14)
    xo.assert_allclose(mon.get('zeta', obs_name=nn_check_2), mon_2.zeta.T, atol=1e-14)
    xo.assert_allclose(mon.get('delta', obs_name=nn_check_2), mon_2.delta.T, atol=1e-14)

    # Access all data for a given coordinate
    assert mon.data.shape == (num_turns, len(p0.x), 8, len(tt_obs))
    xo.assert_allclose(mon.get('x'), mon.data[:,:,0,:], atol=1e-14)
    xo.assert_allclose(mon.get('px'), mon.data[:,:,1,:], atol=1e-14)
    xo.assert_allclose(mon.get('y'), mon.data[:,:,2,:], atol=1e-14)
    xo.assert_allclose(mon.get('py'), mon.data[:,:,3,:], atol=1e-14)
    xo.assert_allclose(mon.get('zeta'), mon.data[:,:,4,:], atol=1e-14)
    xo.assert_allclose(mon.get('delta'), mon.data[:,:,5,:], atol=1e-14)

    idx = tt_obs.rows.indices['bpm.17r3.b1'][0]

    # # Access data for a given coordinate and observation point
    # mon.get('x', obs_name='bpmw.4r7.b1') # shape ddddis (nom_turns, n_particles)
    xo.assert_allclose(mon.get('x', obs_name=nn_check_1), mon.data[:,:,0,idx], atol=1e-14)
    xo.assert_allclose(mon.get('px', obs_name=nn_check_1), mon.data[:,:,1,idx], atol=1e-14)
    xo.assert_allclose(mon.get('y', obs_name=nn_check_1), mon.data[:,:,2,idx], atol=1e-14)
    xo.assert_allclose(mon.get('py', obs_name=nn_check_1), mon.data[:,:,3,idx], atol=1e-14)
    xo.assert_allclose(mon.get('delta', obs_name=nn_check_1), mon.data[:,:,5,idx], atol=1e-14)


    # # Access data for a given coordinate, observation point and particle_id
    # mon.get('x', obs_name='bpmw.4r7.b1', particle_id=10) # shape is (nom_turns,)
    particle_id = 10
    xo.assert_allclose(mon.get('x', obs_name=nn_check_1, particle_id=particle_id),
                    mon.data[:,particle_id - mon.part_id_start,0,idx], atol=1e-14)
    xo.assert_allclose(mon.get('px', obs_name=nn_check_1, particle_id=particle_id),
                    mon.data[:,particle_id - mon.part_id_start,1,idx], atol=1e-14)
    xo.assert_allclose(mon.get('y', obs_name=nn_check_1, particle_id=particle_id),
                    mon.data[:,particle_id - mon.part_id_start,2,idx], atol=1e-14)
    xo.assert_allclose(mon.get('py', obs_name=nn_check_1, particle_id=particle_id),
                    mon.data[:,particle_id - mon.part_id_start,3,idx], atol=1e-14)
    xo.assert_allclose(mon.get('zeta', obs_name=nn_check_1, particle_id=particle_id),
                    mon.data[:,particle_id - mon.part_id_start,4,idx], atol=1e-14)
    xo.assert_allclose(mon.get('delta', obs_name=nn_check_1, particle_id=particle_id),
                    mon.data[:,particle_id - mon.part_id_start,5,idx], atol=1e-14)

    # # Access data for a given coordinate, observation point, particle_id and turn
    # mon.get('x', obs_name='bpmw.4r7.b1', particle_id=10, turn=5) # is a scalar
    turn = 5
    xo.assert_allclose(mon.get('x', obs_name=nn_check_1, particle_id=particle_id, turn=turn),
                        mon.data[turn,particle_id - mon.part_id_start,0,idx], atol=1e-14)
    xo.assert_allclose(mon.get('px', obs_name=nn_check_1, particle_id=particle_id, turn=turn),
                        mon.data[turn,particle_id - mon.part_id_start,1,idx], atol=1e-14)
    xo.assert_allclose(mon.get('y', obs_name=nn_check_1, particle_id=particle_id, turn=turn),
                        mon.data[turn,particle_id - mon.part_id_start,2,idx], atol=1e-14)
    xo.assert_allclose(mon.get('py', obs_name=nn_check_1, particle_id=particle_id, turn=turn),
                        mon.data[turn,particle_id - mon.part_id_start,3,idx], atol=1e-14)
    xo.assert_allclose(mon.get('zeta', obs_name=nn_check_1, particle_id=particle_id, turn=turn),
                    mon.data[turn,particle_id - mon.part_id_start,4,idx], atol=1e-14)
    xo.assert_allclose(mon.get('delta', obs_name=nn_check_1, particle_id=particle_id, turn=turn),
                        mon.data[turn,particle_id - mon.part_id_start,5,idx], atol=1e-14)

    # # Get all BPMs for a given particles and turn
    # mon.get('x', particle_id=10, turn=5) # shape is (n_obs_points,)
    xo.assert_allclose(mon.get('x', particle_id=particle_id, turn=turn),
                    mon.data[turn,particle_id - mon.part_id_start,0,:], atol=1e-14)
    xo.assert_allclose(mon.get('px', particle_id=particle_id, turn=turn),
                    mon.data[turn,particle_id - mon.part_id_start,1,:], atol=1e-14)
    xo.assert_allclose(mon.get('y', particle_id=particle_id, turn=turn),
                    mon.data[turn,particle_id - mon.part_id_start,2,:], atol=1e-14)
    xo.assert_allclose(mon.get('py', particle_id=particle_id, turn=turn),
                    mon.data[turn,particle_id - mon.part_id_start,3,:], atol=1e-14)
    xo.assert_allclose(mon.get('zeta', particle_id=particle_id, turn=turn),
                    mon.data[turn,particle_id - mon.part_id_start,4,:], atol=1e-14)
    xo.assert_allclose(mon.get('delta', particle_id=particle_id, turn=turn),
                    mon.data[turn,particle_id - mon.part_id_start,5,:], atol=1e-14)


@for_all_test_contexts
@pytest.mark.parametrize('with_progress', [None, 2])
def test_automatic_monitors_continued_tracking(test_context, with_progress):
    line = xt.Line(
        elements=[xt.Drift(length=1.), xt.Marker()],
        element_names=['drift', 'pickup'])
    line.particle_ref = xt.Particles(p0c=7e9)
    line.build_tracker(_context=test_context)
    particles = line.build_particles(
        _context=test_context, x=[1e-3, 2e-3], px=[1e-4, 2e-4])

    num_turns = 3
    for first_turn in [0, 3, 6]:
        line.track(particles, num_turns=num_turns, turn_by_turn_monitor=True,
                   multi_element_monitor_at=['pickup'],
                   with_progress=with_progress)
        turns = np.arange(first_turn, first_turn + num_turns)

        mon = line.record_last_track
        assert mon.start_at_turn == first_turn
        assert mon.stop_at_turn == first_turn + num_turns
        xo.assert_allclose(mon.at_turn, [turns, turns], atol=0)
        xo.assert_allclose(
            mon.x, [1e-3 + 1e-4 * turns, 2e-3 + 2e-4 * turns], atol=1e-14)

        multi = line.record_multi_element_last_track
        assert multi.start_at_turn == first_turn
        assert multi.stop_at_turn == first_turn + num_turns
        xo.assert_allclose(
            multi.get('x', obs_name='pickup', particle_id=1),
            2e-3 + 2e-4 * (turns + 1), atol=1e-14)

    # The element-by-element monitor is indexed by element
    line.track(particles, turn_by_turn_monitor='ONE_TURN_EBE')
    mon = line.record_last_track
    xo.assert_allclose(mon.at_element, [[0, 1, 2], [0, 1, 2]], atol=0)
    xo.assert_allclose(mon.x[1], 2e-3 + 2e-4 * np.array([9, 10, 10]), atol=1e-14)


def test_particles_monitor_subclass_clear():
    class PostprocessMonitor(xt.ParticlesMonitor):
        def __init__(self):
            super().__init__(start_at_turn=0, stop_at_turn=1, num_particles=1)
            self.cache = []

        def clear(self):
            self.cache.clear()
            super().clear()

    monitor = PostprocessMonitor()
    monitor.cache.append(1)
    monitor.clear()
    assert not monitor.cache


@for_all_test_contexts
def test_particles_monitor_clear(test_context):
    monitor = xt.ParticlesMonitor(
        _context=test_context, start_at_turn=0, stop_at_turn=2,
        num_particles=1, n_repetitions=2, repetition_period=3,
    )
    line = xt.Line(elements=[monitor, xt.Drift(length=1.)])
    tracker = line.build_tracker(_context=test_context)
    particles = xt.Particles(_context=test_context, p0c=7e9, at_turn=3, y=1e-3)
    line.track(particles.copy())
    assert monitor.y[1, 0, 0] == 1e-3
    assert monitor.state[1, 0, 0] == 1

    monitor.clear()
    assert not monitor.y.any()
    assert not monitor.state.any()

    particles.y[:] = 2e-3
    line.track(particles)
    assert monitor.y[1, 0, 0] == 2e-3
    assert monitor.state[1, 0, 0] == 1
    assert line.tracker is tracker
