import pathlib
import json

import numpy as np
from cpymad.madx import Madx
import pytest

import xpart as xp
import xtrack as xt
import xobjects as xo
from xobjects.test_helpers import for_all_test_contexts

test_data_folder = pathlib.Path(
    __file__).parent.joinpath('../test_data').absolute()


def _ring_with_eight_monitors():

    env = xt.Environment()
    env.particle_ref = xt.Particles(p0c=450e9, mass0=xt.PROTON_MASS_EV, q0=1)
    env.vars.default_to_zero = True

    env.new('mq', 'Quadrupole', length=0.8)
    env.new('bpm', 'Marker')
    env.new('corrector', 'Multipole', knl=[0])

    line = env.new_line(components=[

        env.new('line.start', 'Marker'),
        env.new('line.end', 'Marker', at=12.),

        env.new('mq1', 'mq', k1=0.2, at=3.),
        env.new('mq2', 'mq', k1=-0.2, at=5.),
        env.new('mq3', 'mq', k1=0.2, at=7.),
        env.new('mq4', 'mq', k1=-0.2, at=9.),

        env.new('bpm.s.1', 'bpm', at=0.1),
        env.new('bpm.s.2', 'bpm', at=0.5),
        env.new('bpm.q.1', 'bpm', at='mq1@start'),
        env.new('bpm.q.2', 'bpm', at='mq2@start'),
        env.new('bpm.q.3', 'bpm', at='mq3@start'),
        env.new('bpm.q.4', 'bpm', at='mq4@start'),
        env.new('bpm.e.1', 'bpm', at=11.5),
        env.new('bpm.e.2', 'bpm', at=11.9),

        env.new('corr1', 'corrector', at=1., knl=['k0l_corr1'], ksl=['k0sl_corr1']),
        env.new('corr2', 'corrector', at=2., knl=['k0l_corr2'], ksl=['k0sl_corr2']),
        env.new('corr3', 'corrector', at=10., knl=['k0l_corr3'], ksl=['k0sl_corr3']),
        env.new('corr4', 'corrector', at=11., knl=['k0l_corr4'], ksl=['k0sl_corr4']),
    ])

    line.steering_monitors_x = ['bpm.s.1', 'bpm.s.2',
                                'bpm.q.1', 'bpm.q.2', 'bpm.q.3', 'bpm.q.4',
                                'bpm.e.1', 'bpm.e.2']
    line.steering_correctors_x = ['corr1', 'corr2', 'corr3', 'corr4']
    line.steering_monitors_y = line.steering_monitors_x
    line.steering_correctors_y = line.steering_correctors_x

    return env, line


@for_all_test_contexts
def test_orbit_correction_basics(test_context):

    line = xt.load(test_data_folder
                             / 'hllhc15_thick/lhc_thick_with_knobs.json')
    line.build_tracker(_context=test_context)
    tt = line.get_table()

    # Define elements to be used as monitors for orbit correction
    # (for LHC all element names starting by "bpm" and not ending by "_entry" or "_exit")
    #tt_monitors = tt.rows['bpm.*'].rows['.*(?<!_entry)$'].rows['.*(?<!_exit)$']
    tt_monitors = tt.rows['bpm.*','.*(?<!_entry)$','.*(?<!_exit)$']
    line.steering_monitors_x = tt_monitors.name
    line.steering_monitors_y = tt_monitors.name

    # Define elements to be used as correctors for orbit correction
    # (for LHC all element namesstarting by "mcb.", containing "h." or "v.")
    tt_h_correctors = tt.rows['mcb.*'].rows[r'.*h\..*']
    line.steering_correctors_x = tt_h_correctors.name
    tt_v_correctors = tt.rows['mcb.*'].rows[r'.*v\..*']
    line.steering_correctors_y = tt_v_correctors.name

    # Reference twiss (no misalignments)
    tw_ref = line.twiss4d()

    # Introduce misalignments on all quadrupoles
    tt = line.get_table()
    tt_quad = tt.rows[tt.element_type == 'Quadrupole']
    rgen = np.random.RandomState(1) # fix seed for random number generator
                                    # (to have reproducible results)
    shift_x = rgen.randn(len(tt_quad)) * 0.01e-3 # 0.01 mm rms shift on all quads
    shift_y = rgen.randn(len(tt_quad)) * 0.01e-3 # 0.01 mm rms shift on all quads
    for nn_quad, sx, sy in zip(tt_quad.name, shift_x, shift_y):
        line[nn_quad].shift_x = sx
        line[nn_quad].shift_y = sy

    # Twiss before correction
    tw_before = line.twiss4d()

    # Correct orbit
    orbit_correction = line.correct_trajectory(twiss_table=tw_ref)

    # Twiss after correction
    tw_after = line.twiss4d()

    # Extract correction strength
    kicks_x = orbit_correction.x_correction.get_kick_values()
    kicks_y = orbit_correction.y_correction.get_kick_values()

    assert tw_before.x.std() > 1e-3
    assert tw_before.y.std() > 1e-3
    assert tw_after.y.std() < 5e-6
    assert tw_after.x.std() < 5e-6

    assert kicks_x.std() < 5e-6
    assert kicks_y.std() < 5e-6

    xo.assert_allclose(np.abs(kicks_x).max(), 17e-6, atol=2e-6)
    xo.assert_allclose(np.abs(kicks_y).max(), 5e-6, atol=1e-6)

@for_all_test_contexts
def test_orbit_correction_micado(test_context):

    line = xt.load(test_data_folder
        / 'hllhc15_thick/lhc_thick_with_knobs.json')
    line.build_tracker(_context=test_context)
    tt = line.get_table()

    # Define elements to be used as monitors for orbit correction
    # (for LHC all element names starting by "bpm" and not ending by "_entry" or "_exit")
    tt_monitors = tt.rows['bpm.*'].rows['.*(?<!_entry)$'].rows['.*(?<!_exit)$']
    line.steering_monitors_x = tt_monitors.name
    line.steering_monitors_y = tt_monitors.name

    # Define elements to be used as correctors for orbit correction
    # (for LHC all element namesstarting by "mcb.", containing "h." or "v.")
    tt_h_correctors = tt.rows['mcb.*'].rows[r'.*h\..*']
    line.steering_correctors_x = tt_h_correctors.name
    tt_v_correctors = tt.rows['mcb.*'].rows[r'.*v\..*']
    line.steering_correctors_y = tt_v_correctors.name

    # Reference twiss (no misalignments)
    tw_ref = line.twiss4d()

    # Introduce misalignments on all quadrupoles
    tt = line.get_table()
    tt_quad = tt.rows[tt.element_type == 'Quadrupole']
    rgen = np.random.RandomState(1) # fix seed for random number generator
    shift_x = rgen.randn(len(tt_quad)) * 0.01e-3 # 0.01 mm rms shift on all quads
    shift_y = rgen.randn(len(tt_quad)) * 0.01e-3 # 0.01 mm rms shift on all quads
    for nn_quad, sx, sy in zip(tt_quad.name, shift_x, shift_y):
        line[nn_quad].shift_x = sx
        line[nn_quad].shift_y = sy

    # Twiss before correction
    tw_before = line.twiss4d()

    # Correct orbit using 5 correctors in each plane
    orbit_correction = line.correct_trajectory(twiss_table=tw_ref, n_micado=5,
                                               n_iter=1)

    # Twiss after correction
    tw_after = line.twiss4d()

    # Extract correction strength
    s_x_correctors = orbit_correction.x_correction.s_correctors
    s_y_correctors = orbit_correction.y_correction.s_correctors
    kicks_x = orbit_correction.x_correction.get_kick_values()
    kicks_y = orbit_correction.y_correction.get_kick_values()

    assert tw_before.x.std() > 1e-3
    assert tw_before.y.std() > 1e-3
    assert tw_after.y.std() < 2e-4
    assert tw_after.x.std() < 2e-4

    assert np.sum(np.abs(kicks_x)>0) == 5
    assert np.sum(np.abs(kicks_y)>0) == 5

@for_all_test_contexts
def test_orbit_correction_customize(test_context):

    line = xt.load(test_data_folder
         / 'hllhc15_thick/lhc_thick_with_knobs.json')
    line.build_tracker(_context=test_context)
    tt = line.get_table()

    # Define elements to be used as monitors for orbit correction
    # (for LHC all element names starting by "bpm" and not ending by "_entry" or "_exit")
    tt_monitors = tt.rows['bpm.*'].rows['.*(?<!_entry)$'].rows['.*(?<!_exit)$']
    line.steering_monitors_x = tt_monitors.name
    line.steering_monitors_y = tt_monitors.name

    # Define elements to be used as correctors for orbit correction
    # (for LHC all element namesstarting by "mcb.", containing "h." or "v.")
    tt_h_correctors = tt.rows['mcb.*'].rows[r'.*h\..*']
    line.steering_correctors_x = tt_h_correctors.name
    tt_v_correctors = tt.rows['mcb.*'].rows[r'.*v\..*']
    line.steering_correctors_y = tt_v_correctors.name

    # Reference twiss (no misalignments)
    tw_ref = line.twiss4d()

    # Introduce misalignments on all quadrupoles
    tt = line.get_table()
    tt_quad = tt.rows[tt.element_type == 'Quadrupole']
    rgen = np.random.RandomState(1) # fix seed for random number generator
    shift_x = rgen.randn(len(tt_quad)) * 0.01e-3 # 0.01 mm rms shift on all quads
    shift_y = rgen.randn(len(tt_quad)) * 0.01e-3 # 0.01 mm rms shift on all quads
    for nn_quad, sx, sy in zip(tt_quad.name, shift_x, shift_y):
        line[nn_quad].shift_x = sx
        line[nn_quad].shift_y = sy

    # Create orbit correction object without running the correction
    orbit_correction = line.correct_trajectory(twiss_table=tw_ref, run=False)

    # Twiss before correction
    tw_before = line.twiss4d()

    # Correct
    orbit_correction.correct()

    # Remove applied correction
    orbit_correction.clear_correction_knobs()

    # Correct with a customized number of singular values
    orbit_correction.correct(n_singular_values=(200, 210))

    # Twiss after correction
    tw_after = line.twiss4d()

    # Extract correction strength
    s_x_correctors = orbit_correction.x_correction.s_correctors
    s_y_correctors = orbit_correction.y_correction.s_correctors
    kicks_x = orbit_correction.x_correction.get_kick_values()
    kicks_y = orbit_correction.y_correction.get_kick_values()

    assert tw_before.x.std() > 1e-3
    assert tw_before.y.std() > 1e-3
    assert tw_after.y.std() < 10e-6
    assert tw_after.x.std() < 10e-6

    assert kicks_x.std() < 5e-7
    assert kicks_y.std() < 5e-7

    xo.assert_allclose(np.abs(kicks_x).max(), 2e-6, atol=2e-6)
    xo.assert_allclose(np.abs(kicks_y).max(), 2e-6, atol=1e-6)

@for_all_test_contexts
def test_orbit_correction_thread(test_context):

    line = xt.load(test_data_folder
        / 'hllhc15_thick/lhc_thick_with_knobs.json')
    line.build_tracker(_context=test_context)
    tt = line.get_table()

    # Define elements to be used as monitors for orbit correction
    # (for LHC all element names starting by "bpm" and not ending by "_entry" or "_exit")
    tt_monitors = tt.rows['bpm.*'].rows['.*(?<!_entry)$'].rows['.*(?<!_exit)$']
    line.steering_monitors_x = tt_monitors.name
    line.steering_monitors_y = tt_monitors.name

    # Define elements to be used as correctors for orbit correction
    # (for LHC all element namesstarting by "mcb.", containing "h." or "v.")
    tt_h_correctors = tt.rows['mcb.*'].rows[r'.*h\..*']
    line.steering_correctors_x = tt_h_correctors.name
    tt_v_correctors = tt.rows['mcb.*'].rows[r'.*v\..*']
    line.steering_correctors_y = tt_v_correctors.name

    # Reference twiss (no misalignments)
    tw_ref = line.twiss4d()

    # Introduce misalignments on all quadrupoles
    tt = line.get_table()
    tt_quad = tt.rows[tt.element_type == 'Quadrupole']
    rgen = np.random.RandomState(2) # fix seed for random number generator
    shift_x = rgen.randn(len(tt_quad)) * 1e-3 # 1. mm rms shift on all quads
    shift_y = rgen.randn(len(tt_quad)) * 1e-3 # 1. mm rms shift on all quads
    for nn_quad, sx, sy in zip(tt_quad.name, shift_x, shift_y):
        line[nn_quad].shift_x = sx
        line[nn_quad].shift_y = sy

    # Closed twiss fails (closed orbit is not found)
    # line.twiss4d()

    # Create orbit correction object without running the correction
    orbit_correction = line.correct_trajectory(twiss_table=tw_ref, run=False)

    # Thread
    threader = orbit_correction.thread(ds_thread=500., # correct in sections of 500 m
                                    rcond_short=1e-3, rcond_long=1e-3)

    kicks_x_thread = orbit_correction.x_correction.get_kick_values()
    kicks_x_thread = orbit_correction.x_correction.get_kick_values()

    # Closed twiss after threading (closed orbit is found)
    tw_after_thread = line.twiss4d()

    # Correct (with custom number of singular values)
    orbit_correction.correct(n_singular_values=200)

    # Twiss after closed orbit correction
    tw_after = line.twiss4d()

    # Extract correction strength
    s_x_correctors = orbit_correction.x_correction.s_correctors
    s_y_correctors = orbit_correction.y_correction.s_correctors
    kicks_x = orbit_correction.x_correction.get_kick_values()
    kicks_y = orbit_correction.y_correction.get_kick_values()

    assert tw_after_thread.x.std() < 2e-3
    assert tw_after_thread.y.std() < 2e-3

    assert tw_after.x.std() < 5e-4
    assert tw_after.y.std() < 5e-4

    assert kicks_x.std() < 5e-5
    assert kicks_y.std() < 5e-5

@pytest.mark.filterwarnings('ignore::xtrack.mad_parser.loader.MADLoaderWarning')
@for_all_test_contexts
def test_correct_trajectory_transfer_line(test_context):

    env = xt.load([test_data_folder / 'sps_to_lhc_ti2/ti2.seq',
                   test_data_folder / 'sps_to_lhc_ti2/ti2_liu.str'])
    line = env['ti2']
    line.set_particle_ref('proton', p0c=450e9)
    line.build_tracker(_context=test_context)
    tt = line.get_table()

    line.insert('start_ti2', xt.Marker(), at=0.)
    line.append('end_ti2', xt.Marker())

    # Define elements to be used as monitors for orbit correction
    # (in this case all element names starting by "bpm" and not ending by "_entry" or "_exit")
    tt_monitors = tt.rows['bpm.*'].rows['.*(?<!_entry)$'].rows['.*(?<!_exit)$']
    line.steering_monitors_x = tt_monitors.name
    line.steering_monitors_y = tt_monitors.name

    # Define elements to be used as correctors for orbit correction
    # (in this case all element names starting by "mci.", containing "h." or "v.")
    tt_h_correctors = tt.rows['mci.*'].rows[r'.*h\..*']
    line.steering_correctors_x = tt_h_correctors.name
    tt_v_correctors = tt.rows['mci.*'].rows[r'.*v\..*']
    line.steering_correctors_y = tt_v_correctors.name

    # Initial conditions from upstream ring
    init = xt.TwissInit(betx=27.77906807, bety=120.39920690,
                        alfx=0.63611880, alfy=-2.70621900,
                        dx=-0.59866300, dpx=0.01603536)

    # Reference twiss (no misalignments)
    tw_ref = line.twiss4d(start=xt.START, end=xt.END, init=init)

    # Introduce misalignments on all quadrupoles
    tt = line.get_table()
    tt_quad = tt.rows['mqi.*']
    rgen = np.random.RandomState(2) # fix seed for random number generator
    shift_x = rgen.randn(len(tt_quad)) * 0.1e-3 # 0.1 mm rms shift on all quads
    shift_y = rgen.randn(len(tt_quad)) * 0.1e-3 # 0.1 mm rms shift on all quads
    for nn_quad, sx, sy in zip(tt_quad.name, shift_x, shift_y):
        line[nn_quad].shift_x = sx
        line[nn_quad].shift_y = sy

    # Twiss before correction
    tw_before = line.twiss4d(start=xt.START, end=xt.END, init=init)

    # Correct trajectory
    correction = line.correct_trajectory(twiss_table=tw_ref,
                                         start='start_ti2', end='end_ti2')

    # Twiss after correction
    tw_after = line.twiss4d(start=xt.START, end=xt.END, init=init)

    # Extract correction strength
    kicks_x = correction.x_correction.get_kick_values()
    kicks_y = correction.y_correction.get_kick_values()

    assert tw_before.x.std() > 1.5e-3
    assert tw_before.y.std() > 0.5e-3

    assert tw_after.x.std() < 0.3e-3
    assert tw_after.y.std() < 0.3e-3

    assert kicks_x.std() < 2e-5
    assert kicks_y.std() < 2e-5

def test_orbit_correction_and_threading_shift_monitors():

    env = xt.Environment()
    env.particle_ref = xt.Particles(p0c=450e9, mass0=xt.PROTON_MASS_EV, q0=1)
    env.vars.default_to_zero = True

    env.new('mq', 'Quadrupole', length=0.8)
    env.new('bpm', 'Marker')
    env.new('corrector', 'Multipole', knl=[0])

    line = env.new_line(components=[

        env.new('line.start', 'Marker'),
        env.new('line.end', 'Marker', at=12.),

        env.new('mq1', 'mq', k1=0.2, at=3.),
        env.new('mq2', 'mq', k1=-0.2, at=5.),
        env.new('mq3', 'mq', k1=0.2, at=7.),
        env.new('mq4', 'mq', k1=-0.2, at=9.),

        env.new('bpm.s.1', 'bpm', at=0.1),
        env.new('bpm.s.2', 'bpm', at=0.5),
        env.new('bpm.q.1', 'bpm', at='mq1@start'),
        env.new('bpm.q.2', 'bpm', at='mq2@start'),
        env.new('bpm.q.3', 'bpm', at='mq3@start'),
        env.new('bpm.q.4', 'bpm', at='mq4@start'),
        env.new('bpm.e.1', 'bpm', at=11.5),
        env.new('bpm.e.2', 'bpm', at=11.9),

        env.new('corr1', 'corrector', at=1., knl=['k0l_corr1'], ksl=['k0sl_corr1']),
        env.new('corr2', 'corrector', at=2., knl=['k0l_corr2'], ksl=['k0sl_corr2']),
        env.new('corr3', 'corrector', at=10., knl=['k0l_corr3'], ksl=['k0sl_corr3']),
        env.new('corr4', 'corrector', at=11., knl=['k0l_corr4'], ksl=['k0sl_corr4']),
    ])

    # Define monitors and correctors for orbit steering
    line.steering_monitors_x = ['bpm.s.1', 'bpm.s.2',
                                'bpm.q.1', 'bpm.q.2', 'bpm.q.3', 'bpm.q.4',
                                'bpm.e.1', 'bpm.e.2']
    line.steering_correctors_x = ['corr1', 'corr2', 'corr3', 'corr4']
    line.steering_monitors_y = line.steering_monitors_x
    line.steering_correctors_y = line.steering_correctors_x

    # Twiss without misalignments
    tw0 = line.twiss4d()

    # Misalign all quadrupoles
    env.set(['mq1', 'mq2', 'mq3', 'mq4'], shift_x=1e-3, shift_y=2e-3, rot_s_rad=0.1)

    # Define BPM alignment
    bpm_alignment ={
        'bpm.q.1': {'shift_x': 1e-3, 'shift_y': 2e-3, 'rot_s_rad': 0.1},
        'bpm.q.2': {'shift_x': 1e-3, 'shift_y': 2e-3, 'rot_s_rad': 0.1},
        'bpm.q.3': {'shift_x': 1e-3, 'shift_y': 2e-3, 'rot_s_rad': 0.1},
        'bpm.q.4': {'shift_x': 1e-3, 'shift_y': 2e-3, 'rot_s_rad': 0.1},
    }

    # Correct orbit taking into account BPM alignment (centers the beam in all quadrupoles)
    correction = line.correct_trajectory(twiss_table=tw0,
                                        monitor_alignment=bpm_alignment, # <--BPM alignment
                                        run=False)
    correction.correct(delta0=0)

    #!end-doc-part

    tw_corr = line.twiss4d()

    xo.assert_allclose(correction.x_correction.shift_x_monitors,
                    [0., 0., 0.001, 0.001, 0.001, 0.001, 0., 0.], rtol=0, atol=1e-14)
    xo.assert_allclose(correction.x_correction.shift_y_monitors,
                    [0., 0., 0.002, 0.002, 0.002, 0.002, 0., 0.], rtol=0, atol=1e-14)
    xo.assert_allclose(correction.y_correction.shift_x_monitors,
                    [0., 0., 0.001, 0.001, 0.001, 0.001, 0., 0.], rtol=0, atol=1e-14)
    xo.assert_allclose(correction.y_correction.shift_y_monitors,
                    [0., 0., 0.002, 0.002, 0.002, 0.002, 0., 0.], rtol=0, atol=1e-14)

    # Data from previous step can be found in:
    correction.correct(delta0=0) # Some more steps to log the position
    xo.assert_allclose(correction.x_correction._position_before,0, rtol=0, atol=5e-10)
    xo.assert_allclose(correction.y_correction._position_before,0, rtol=0, atol=5e-10)

    correction.clear_correction_knobs()

    for nn in ['corr1', 'corr2', 'corr3', 'corr4']:
        assert line[nn].knl[0] == 0

    correction.thread(ds_thread = 10)
    tw_thread = line.twiss4d()

    xo.assert_allclose(correction.x_correction.shift_x_monitors,
                    [0., 0., 0.001, 0.001, 0.001, 0.001, 0., 0.], rtol=0, atol=1e-14)
    xo.assert_allclose(correction.x_correction.shift_y_monitors,
                    [0., 0., 0.002, 0.002, 0.002, 0.002, 0., 0.], rtol=0, atol=1e-14)
    xo.assert_allclose(correction.y_correction.shift_x_monitors,
                    [0., 0., 0.001, 0.001, 0.001, 0.001, 0., 0.], rtol=0, atol=1e-14)
    xo.assert_allclose(correction.y_correction.shift_y_monitors,
                    [0., 0., 0.002, 0.002, 0.002, 0.002, 0., 0.], rtol=0, atol=1e-14)

    # Data from previous step can be found in:
    correction.correct() # Some more steps to log the position
    xo.assert_allclose(correction.x_correction._position_before,0, rtol=0, atol=1e-9)
    xo.assert_allclose(correction.y_correction._position_before,0, rtol=0, atol=1e-9)

    xo.assert_allclose(tw_corr.rows['mq1':'corr3'].x, 1e-3, rtol=0, atol=1e-9)
    xo.assert_allclose(tw_corr.rows['mq1':'corr3'].y, 2e-3, rtol=0, atol=1e-9)
    xo.assert_allclose(tw_thread.rows['mq1':'corr3'].x, 1e-3, rtol=0, atol=1e-4)
    xo.assert_allclose(tw_thread.rows['mq1':'corr3'].y, 2e-3, rtol=0, atol=1e-4)

    xo.assert_allclose(tw_corr.x[0], 0, rtol=0, atol=1e-9)
    xo.assert_allclose(tw_corr.y[0], 0, rtol=0, atol=1e-9)
    xo.assert_allclose(tw_thread.x[0], 0, rtol=0, atol=1e-4)
    xo.assert_allclose(tw_thread.y[0], 0, rtol=0, atol=1e-4)

def test_orbit_correction_tilt_monitors():

    env = xt.Environment()
    env.particle_ref = xt.Particles(p0c=450e9, mass0=xt.PROTON_MASS_EV, q0=1)
    env.vars.default_to_zero = True

    env.new('mq', 'Quadrupole', length=0.8)
    env.new('bpm', 'Marker')
    env.new('corrector', 'Multipole', knl=[0])

    line = env.new_line(components=[

        env.new('line.start', 'Marker'),
        env.new('line.end', 'Marker', at=12.),

        env.new('mq1', 'mq', k1='kq1', at=3.),
        env.new('mq2', 'mq', k1='kq2', at=5.),
        env.new('mq3', 'mq', k1='kq3', at=7.),
        env.new('mq4', 'mq', k1='kq4', at=9.),

        env.new('bpm1', 'bpm', at='mq1@start'),
        env.new('bpm2', 'bpm', at='mq2@start'),
        env.new('bpm3', 'bpm', at='mq3@start'),
        env.new('bpm4', 'bpm', at='mq4@start'),

        env.new('corrector1', 'corrector', at='mq1@start'),
        env.new('corrector2', 'corrector', at='mq2@start'),
        env.new('corrector3', 'corrector', at='mq3@start'),
        env.new('corrector4', 'corrector', at='mq4@start'),

        env.new('bumper1', 'corrector', at=1., knl=['k0l_bumper1'], ksl=['k0sl_bumper1']),
        env.new('bumper2', 'corrector', at=2., knl=['k0l_bumper2'], ksl=['k0sl_bumper2']),
    ])

    env.set(['mq1', 'mq2', 'mq3', 'mq4'], shift_x=1e-3, shift_y=1.5e-3,
            rot_s_rad=np.deg2rad(30.))

    # Steer to enter at the center of the first quad
    line.match(
        betx=1., bety=1.,
        vary=xt.VaryList(['k0l_bumper1', 'k0l_bumper2', 'k0sl_bumper1', 'k0sl_bumper2'],
                        step=1e-6),
        targets=xt.TargetSet(x=1e-3, px=0, y=1.5e-3, py=0, at='bpm1'),
    )

    tt = line.get_table()
    tt_quad = tt.rows['mq.*']

    env['kq1'] = 0.02
    env['kq2'] = -0.02
    env['kq3'] = 0.02
    env['kq4'] = -0.02

    dx = 2e-3

    bpm_alignment ={
        'bpm1': {'shift_x': 1e-3, 'shift_y': 1.5e-3, 'rot_s_rad': np.deg2rad(30.)},
        'bpm2': {'shift_x': 1e-3, 'shift_y': 1.5e-3, 'rot_s_rad': np.deg2rad(30.)},
        'bpm3': {'shift_x': 1e-3, 'shift_y': 1.5e-3, 'rot_s_rad': np.deg2rad(30.)},
        'bpm4': {'shift_x': 1e-3, 'shift_y': 1.5e-3, 'rot_s_rad': np.deg2rad(30.)},
    }

    tw0 = line.twiss(betx=100, bety=80)

    line.steering_monitors_x = ['bpm1', 'bpm2', 'bpm3', 'bpm4']
    line.steering_monitors_y = ['bpm1', 'bpm2', 'bpm3', 'bpm4']
    line.steering_correctors_x = ['corrector1', 'corrector3', ]
    line.steering_correctors_y = ['corrector2', 'corrector4']

    tw = line.twiss(betx=1, bety=1, x=1e-3+dx*np.cos(np.deg2rad(30)), y=1.5e-3+dx*np.sin(np.deg2rad(30)))


    correction = line.correct_trajectory(twiss_table=tw0,
                                        start='line.start', end='line.end',
                                        monitor_alignment=bpm_alignment,
                                        run=False)

    correction.correct(n_iter=1)

    # Check that there is no vertical reading in the tilted bpm BPMs
    xo.assert_allclose(correction.y_correction._position_before, 0, atol=1e-15, rtol=0)

def test_orbit_correction_with_limits():

    line = xt.load(test_data_folder
                             / 'hllhc15_thick/lhc_thick_with_knobs.json')
    line.build_tracker()
    tt = line.get_table()

    # Define elements to be used as monitors for orbit correction
    tt_monitors = tt.rows['bpm.*','.*(?<!_entry)$','.*(?<!_exit)$']
    line.steering_monitors_x = tt_monitors.name
    line.steering_monitors_y = tt_monitors.name

    # Define elements to be used as correctors for orbit correction
    tt_h_correctors = tt.rows['mcb.*'].rows[r'.*h\..*']
    line.steering_correctors_x = tt_h_correctors.name
    tt_v_correctors = tt.rows['mcb.*'].rows[r'.*v\..*']
    line.steering_correctors_y = tt_v_correctors.name

    # Reference twiss (no misalignments)
    tw_ref = line.twiss4d()

    # Introduce misalignments on all quadrupoles
    tt = line.get_table()
    tt_quad = tt.rows[tt.element_type == 'Quadrupole']
    rgen = np.random.RandomState(1) # fix seed for random number generator
    shift_x = rgen.randn(len(tt_quad)) * 0.01e-3 # 0.01 mm rms shift on all quads
    shift_y = rgen.randn(len(tt_quad)) * 0.01e-3 # 0.01 mm rms shift on all quads
    for nn_quad, sx, sy in zip(tt_quad.name, shift_x, shift_y):
        line[nn_quad].shift_x = sx
        line[nn_quad].shift_y = sy

    # Twiss before correction
    tw_before = line.twiss4d()

    # Define limits for correctors (in radians)
    limits_x = (-1e-6, 1e-6)  # 1 urad
    limits_y = (-1e-6, 1e-6)  # 1 urad

    # Orbit correction without limits as reference
    orbit_correction_basic_no_limits = line.correct_trajectory(twiss_table=tw_ref)

    #print(np.max(np.abs(orbit_correction_basic_no_limits.x_correction.get_kick_values())))
    #print(np.max(np.abs(orbit_correction_basic_no_limits.y_correction.get_kick_values())))

    #Assert that at least one corrector is beyond each of the limits
    assert np.any(np.abs(orbit_correction_basic_no_limits.x_correction.get_kick_values()) > limits_x[1])
    assert np.any(np.abs(orbit_correction_basic_no_limits.y_correction.get_kick_values()) > limits_y[1])
    orbit_correction_basic_no_limits.clear_correction_knobs()

    # Set limits on the line
    line.corrector_limits_x = limits_x
    line.corrector_limits_y = limits_y

    # First test: Basic method with limits
    orbit_correction_basic = line.correct_trajectory(twiss_table=tw_ref)

    # Twiss after basic correction
    tw_after_basic = line.twiss4d()

    # Extract correction strength from basic method
    kicks_x_basic = orbit_correction_basic.x_correction.get_kick_values()
    kicks_y_basic = orbit_correction_basic.y_correction.get_kick_values()

    # Verify that the basic correction stays within limits
    assert np.all(kicks_x_basic >= limits_x[0])
    assert np.all(kicks_x_basic <= limits_x[1])
    assert np.all(kicks_y_basic >= limits_y[0])
    assert np.all(kicks_y_basic <= limits_y[1])

    # Verify that the orbit is corrected in the correct direction with basic method
    assert tw_before.x.std() > tw_after_basic.x.std()
    assert tw_before.y.std() > tw_after_basic.y.std()

    # Clear correction
    orbit_correction_basic.clear_correction_knobs()

    # Second test: Micado method with limits
    n_micado = 5
    orbit_correction_micado = line.correct_trajectory(twiss_table=tw_ref, n_micado=n_micado, n_iter=1)

    # Twiss after micado correction
    tw_after_micado = line.twiss4d()

    # Extract correction strength from micado method
    kicks_x_micado = orbit_correction_micado.x_correction.get_kick_values()
    kicks_y_micado = orbit_correction_micado.y_correction.get_kick_values()

    # Verify that the micado correction stays within limits
    assert np.all(kicks_x_micado >= limits_x[0])
    assert np.all(kicks_x_micado <= limits_x[1])
    assert np.all(kicks_y_micado >= limits_y[0])
    assert np.all(kicks_y_micado <= limits_y[1])

    # Verify that the orbit is corrected with micado method
    assert tw_after_micado.y.std() < tw_before.y.std()
    assert tw_after_micado.x.std() < tw_before.x.std()

    # Verify that micado uses at most the specified number of correctors
    assert np.sum(np.abs(kicks_x_micado) > 1e-10) <= n_micado
    assert np.sum(np.abs(kicks_y_micado) > 1e-10) <= n_micado

    # Compare the two methods
    # Basic method should use more correctors
    assert np.sum(np.abs(kicks_x_basic) > 1e-10) > n_micado
    assert np.sum(np.abs(kicks_y_basic) > 1e-10) > n_micado


@pytest.mark.parametrize('n_iter', [1, 3, 'auto'])
@pytest.mark.parametrize('misalignment', [1e-3, 2e-4])
def test_orbit_correction_limits_repeated_calls(n_iter, misalignment):

    env = xt.Environment()
    components = []
    for ii in range(40):
        components += [
            env.new(f'qf{ii}', xt.Quadrupole, length=0.5, k1=0.0802),
            env.new(f'bpm{ii}', xt.Marker),
            env.new(f'corr{ii}', xt.Multipole, knl=[0], ksl=[0]),
            env.new(f'bf{ii}', xt.Bend, length=4., angle=np.pi/40,
                    k0_from_h=True),
            env.new(f'qd{ii}', xt.Quadrupole, length=0.5, k1=-0.0811),
            env.new(f'bd{ii}', xt.Bend, length=4., angle=np.pi/40,
                    k0_from_h=True),
        ]
    line = env.new_line(components=components)
    line.set_particle_ref('electron', p0c=45.6e9)
    tw_ref = line.twiss4d()

    rng = np.random.default_rng(1)
    for ii in range(40):
        line[f'qf{ii}'].shift_x = rng.normal(0, misalignment)
        line[f'qd{ii}'].shift_y = rng.normal(0, misalignment)

    limit = 2e-5
    limits_x = (-limit, limit)
    limits_y = (-limit * np.linspace(0.5, 1., 40),
                 limit * np.linspace(1., 1.5, 40))
    correction = line.correct_trajectory(
        run=False, twiss_table=tw_ref,
        monitor_names_x=[f'bpm{ii}' for ii in range(40)],
        monitor_names_y=[f'bpm{ii}' for ii in range(40)],
        corrector_names_x=[f'corr{ii}' for ii in range(40)],
        corrector_names_y=[f'corr{ii}' for ii in range(40)],
        corrector_limits_x=limits_x, corrector_limits_y=limits_y)

    results = []
    for verbose in (False, True):
        correction.clear_correction_knobs()
        kicks_per_call = []
        for _ in range(3):
            correction.correct(n_iter=n_iter, verbose=verbose)
            kicks_x = correction.x_correction.get_kick_values()
            kicks_y = correction.y_correction.get_kick_values()
            for kicks, limits in [(kicks_x, limits_x), (kicks_y, limits_y)]:
                assert np.all(kicks >= limits[0] - 1e-15)
                assert np.all(kicks <= limits[1] + 1e-15)
            kicks_per_call.append([kicks_x, kicks_y])
        results.append(kicks_per_call)

    xo.assert_allclose(results[0], results[1], rtol=0, atol=1e-15)


def test_orbit_correction_with_delta_zero():

    line = xt.load(test_data_folder
                             / 'hllhc15_thick/lhc_thick_with_knobs.json')
    tt = line.get_table()

    # Define elements to be used as monitors for orbit correction
    # (for LHC all element names starting by "bpm" and not ending by "_entry" or "_exit")
    tt_monitors = tt.rows['bpm.*'].rows['.*(?<!_entry)$'].rows['.*(?<!_exit)$']
    line.steering_monitors_x = tt_monitors.name
    line.steering_monitors_y = tt_monitors.name

    # Define elements to be used as correctors for orbit correction
    # (for LHC all element namesstarting by "mcb.", containing "h." or "v.")
    tt_h_correctors = tt.rows['mcb.*'].rows[r'.*h\..*']
    line.steering_correctors_x = tt_h_correctors.name
    tt_v_correctors = tt.rows['mcb.*'].rows[r'.*v\..*']
    line.steering_correctors_y = tt_v_correctors.name

    # Reference twiss (no misalignments)
    tw_ref = line.twiss4d()

    # Create orbit correction object without running the correction
    orbit_correction = line.correct_trajectory(twiss_table=tw_ref, run=False,
                                            n_singular_values=250)

    delta0 = 1e-4

    # Twiss before correction
    tw_before = line.twiss4d(delta0=delta0)
    assert tw_before.x.std() > 7e-5
    assert tw_before.y.std() < 1e-10

    # Correct
    orbit_correction.correct(delta0=delta0)

    # Twiss after correction
    tw_after = line.twiss4d(delta0=delta0)
    assert tw_after.x.std() < 2e-5
    assert tw_after.y.std() < 1e-10

    # Extract correction strength
    kicks_x = orbit_correction.x_correction.get_kick_values()
    kicks_y = orbit_correction.y_correction.get_kick_values()

    assert np.abs(kicks_x).max() < 2.5e-6
    assert np.abs(kicks_y).max() < 1e-15


def test_monitor_alignment_rejects_unknown_monitors():

    _, line = _ring_with_eight_monitors()
    tw0 = line.twiss4d()

    # A name that is not in the line (e.g. a typo) is an error
    with pytest.raises(ValueError, match='bpm.x'):
        line.correct_trajectory(twiss_table=tw0, run=False,
                                monitor_alignment={'bpm.x': {'shift_x': 1e-3}})

    # An element of the line not used by this correction is accepted
    correction = line.correct_trajectory(twiss_table=tw0, run=False,
                                         monitor_names_x=['bpm.s.1'],
                                         monitor_names_y=['bpm.s.1'],
                                         monitor_alignment={'bpm.s.2': {'shift_x': 1e-3}})
    assert correction.x_correction.shift_x_monitors.tolist() == [0.]


def test_orbit_correction_stops_on_rms_including_common_offset():

    env = xt.Environment()
    env.particle_ref = xt.Particles(p0c=450e9, mass0=xt.PROTON_MASS_EV, q0=1)
    env.vars.default_to_zero = True

    line = env.new_line(components=[
        env.new('corr1', 'Multipole', knl=['k0l_corr1'], ksl=['k0sl_corr1'], at=1.),
        env.new('bpm.1', 'Marker', at=2.),
        env.new('mq1', 'Quadrupole', length=0.8, k1=0.2, at=3.),
        env.new('corr2', 'Multipole', knl=['k0l_corr2'], ksl=['k0sl_corr2'], at=7.),
        env.new('bpm.2', 'Marker', at=8.),
        env.new('mq2', 'Quadrupole', length=0.8, k1=-0.2, at=9.),
        env.new('line.end', 'Marker', at=12.),
    ])
    line.steering_monitors_x = ['bpm.1', 'bpm.2']
    line.steering_monitors_y = ['bpm.1', 'bpm.2']
    line.steering_correctors_x = ['corr1', 'corr2']
    line.steering_correctors_y = ['corr1', 'corr2']
    tw0 = line.twiss4d()
    env.set(['mq1', 'mq2'], shift_x=1e-3, shift_y=2e-3)

    # Equal quadrupole shifts give the same offset at both monitors: zero
    # standard deviation, but a large rms to correct
    correction = line.correct_trajectory(twiss_table=tw0)

    x_position = correction.x_correction._measure_position()
    y_position = correction.y_correction._measure_position()
    xo.assert_allclose(x_position, 0, rtol=0, atol=1e-10)
    xo.assert_allclose(y_position, 0, rtol=0, atol=1e-10)

    with pytest.warns(FutureWarning, match='use `tol_position_rms`'):
        correction.correct(tol_position_std=1e-10)


@for_all_test_contexts
def test_orbit_correction_from_readings(test_context, monkeypatch):

    env, line = _ring_with_eight_monitors()
    line.build_tracker(_context=test_context)
    monitors = line.steering_monitors_x

    tw0 = line.twiss4d()
    env.set(['mq1', 'mq2', 'mq3', 'mq4'], shift_x=1e-3, shift_y=2e-3)

    # One correction step computed with Twiss
    correction = line.correct_trajectory(twiss_table=tw0, run=False)
    correction.correct(n_iter=1)
    x_kicks = correction.x_correction.get_kick_values()
    y_kicks = correction.y_correction.get_kick_values()
    readings = {nn: {'x': xx, 'y': yy} for nn, xx, yy in zip(monitors,
        correction.x_correction._position_before,
        correction.y_correction._position_before)}
    correction.clear_correction_knobs()

    # The same positions given as readings give the same step, without Twiss
    def twiss_forbidden(*args, **kwargs):
        raise AssertionError('Correction from readings must not compute Twiss')
    with monkeypatch.context() as mp:
        mp.setattr(xt.Line, 'twiss', twiss_forbidden)
        mp.setattr(xt.Line, 'twiss4d', twiss_forbidden)
        correction.correct(readings=readings)

    xo.assert_allclose(correction.x_correction.get_kick_values(), x_kicks,
                       rtol=1e-10, atol=0)
    xo.assert_allclose(correction.y_correction.get_kick_values(), y_kicks,
                       rtol=1e-10, atol=0)

    with pytest.raises(ValueError):  # out of date after one step
        correction.correct(readings=readings, n_iter=3)
    with pytest.raises(ValueError):  # readings include the momentum offset
        correction.correct(readings=readings, delta0=1e-4)
    with pytest.raises(ValueError, match='bpm.e.2'):  # a reading per monitor and plane
        correction.correct(readings={**readings, 'bpm.e.2': {'x': 0.}})

    # Iterating on closed-orbit readings from tracking, averaged over turns,
    # converges to the correction computed with Twiss
    correction.clear_correction_knobs()
    correction.correct()
    x_kicks = correction.x_correction.get_kick_values()
    y_kicks = correction.y_correction.get_kick_values()
    correction.clear_correction_knobs()

    i_bpms = [line.element_names.index(nn) for nn in monitors]
    for i_step in range(3):
        particles = line.build_particles(x=0, y=0)
        x_sum, y_sum = 0, 0
        for i_turn in range(200):
            line.track(particles, turn_by_turn_monitor='ONE_TURN_EBE')
            record = line.record_last_track
            x_sum = x_sum + test_context.nparray_from_context_array(record.x)[0, i_bpms]
            y_sum = y_sum + test_context.nparray_from_context_array(record.y)[0, i_bpms]
        correction.correct(readings=xt.Table(
            {'name': np.array(monitors), 'x': x_sum / 200, 'y': y_sum / 200}))

    # Turn averaging leaves a small betatron residual in the readings
    xo.assert_allclose(correction.x_correction.get_kick_values(), x_kicks,
                       rtol=0, atol=1e-7)
    xo.assert_allclose(correction.y_correction.get_kick_values(), y_kicks,
                       rtol=0, atol=1e-7)


def test_orbit_correction_and_threading_to_target_trajectory():

    env, line = _ring_with_eight_monitors()

    tw0 = line.twiss4d()
    env.set(['mq1', 'mq2', 'mq3', 'mq4'], shift_x=1e-3, shift_y=2e-3)

    # Reading +1 mm at a monitor is the same as declaring that monitor shifted
    # by +1 mm and reading zero: both centre the beam in the quadrupoles.
    quad_bpms = ['bpm.q.1', 'bpm.q.2', 'bpm.q.3', 'bpm.q.4']
    shifted = line.correct_trajectory(twiss_table=tw0, monitor_alignment={
        nn: {'shift_x': 1e-3, 'shift_y': 2e-3} for nn in quad_bpms})
    x_kicks = shifted.x_correction.get_kick_values()
    y_kicks = shifted.y_correction.get_kick_values()
    shifted.clear_correction_knobs()

    target = {nn: {'x': 1e-3, 'y': 2e-3} for nn in quad_bpms}
    correction = line.correct_trajectory(twiss_table=tw0, target_trajectory=target)

    xo.assert_allclose(correction.x_correction.get_kick_values(), x_kicks,
                       rtol=0, atol=1e-12)
    xo.assert_allclose(correction.y_correction.get_kick_values(), y_kicks,
                       rtol=0, atol=1e-12)
    tw = line.twiss4d()
    xo.assert_allclose(tw.rows[quad_bpms].x, 1e-3, rtol=0, atol=1e-9)
    xo.assert_allclose(tw.rows[quad_bpms].y, 2e-3, rtol=0, atol=1e-9)

    # Threading also steers to the target trajectory
    correction.clear_correction_knobs()
    shifted.thread(ds_thread=10)
    tw_shifted = line.twiss4d()
    shifted.clear_correction_knobs()

    correction.thread(ds_thread=10)
    tw_target = line.twiss4d()

    xo.assert_allclose(tw_target.x, tw_shifted.x, rtol=0, atol=1e-12)
    xo.assert_allclose(tw_target.y, tw_shifted.y, rtol=0, atol=1e-12)

    # The same target as a table, set later, steers readings in the same way
    correction.clear_correction_knobs()
    correction.correct(n_iter=1)
    x_kicks = correction.x_correction.get_kick_values()
    y_kicks = correction.y_correction.get_kick_values()
    correction.clear_correction_knobs()

    later = line.correct_trajectory(twiss_table=tw0, run=False)
    later.set_target_trajectory(xt.Table({'name': np.array(quad_bpms),
                                          'x': np.full(4, 1e-3),
                                          'y': np.full(4, 2e-3)}))
    later.correct(readings=line.twiss4d())

    # Readings from a separate Twiss: the closed-orbit searches agree to ~1e-8
    xo.assert_allclose(later.x_correction.get_kick_values(), x_kicks,
                       rtol=1e-6, atol=1e-12)
    xo.assert_allclose(later.y_correction.get_kick_values(), y_kicks,
                       rtol=1e-6, atol=1e-12)

    with pytest.raises(ValueError, match='bpm.x'):
        later.set_target_trajectory({'bpm.x': {'x': 1e-4}})
