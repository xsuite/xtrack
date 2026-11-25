import pathlib
import numpy as np
import pytest

import xobjects as xo
import xtrack as xt
from xobjects.test_helpers import for_all_test_contexts

from scipy.constants import c as clight

test_data_folder = pathlib.Path(
    __file__).parent.joinpath('../test_data').absolute()

@pytest.mark.parametrize('model', ('_phase-resolved', '_phase-averaged',
                                   '_phase-resolved-paraxial', '_phase-resolved-frozen'))
def test_cavity_rf_model_absolute_time_clock(model):
    cavity = xt.Cavity(model=model, length=1., frequency=1.3e9, voltage=0.,
                       absolute_time=True, counter_wave_amplitude=0., num_kicks=16)
    reference = xt.Particles(p0c=1e9, x=1e-3, px=1e-4, zeta=1e-3, s=.13)
    drift = reference.copy()
    xt.Drift(length=1.).track(drift)
    gains = []
    for voltage, time_s in ((0., 0.), (1e6, 2.**-18),
                            (1e6, 2.**-18 + 2.**-31)):
        cavity.voltage = voltage
        # Both time offsets are binary fractions and the frequency is an
        # integer, so reducing the number of periods is exact here.
        phase = 2 * np.pi * ((cavity.frequency * time_s) % 1.
                            + cavity.frequency * reference.s[0]
                            / (reference.beta0[0] * clight))
        relative = cavity.copy()
        relative.absolute_time = False
        relative.phase += phase
        expected = reference.copy()
        relative.track(expected)
        assert expected.state[0] == 1
        exits = []
        for t in (time_s, time_s + 1e6):
            particles = reference.copy()
            particles.time_s = t
            cavity.track(particles)
            assert particles.state[0] == 1
            exits.append(particles)
        for particles in exits:
            for name in ('x', 'px', 'y', 'py', 'zeta', 'delta'):
                xo.assert_allclose(getattr(particles, name), getattr(expected, name),
                                   rtol=0, atol=1e-13)
        if voltage == 0.:
            xo.assert_allclose(exits[1].zeta, drift.zeta, rtol=0, atol=1e-13)
        else:
            gains.append(exits[0].delta[0])
    assert abs(gains[0] - gains[1]) > 1e-5


@for_all_test_contexts
def test_cavity_absolute_time(test_context):
    line = xt.load(test_data_folder /
                            'hllhc15_thick/lhc_thick_with_knobs.json')
    line.build_tracker(_context=test_context)
    line['vrf400'] = 16

    for vv in line.vars.get_table().rows[
        'on_x.*|on_sep.*|on_crab.*|on_alice|on_lhcb|corr_.*'].name:
        line.vars[vv] = 0

    tw = line.twiss()

    df_hz = -50
    h_rf = 35640
    f_rev = 1/tw.t_rev0
    df_rev = df_hz / h_rf
    eta = tw.slip_factor

    f_rf0 = 1/tw.t_rev0 * h_rf

    f_rf = f_rf0 + df_hz
    line.vars['f_rf'] = f_rf
    tt = line.get_table()
    for nn in tt.rows[tt.element_type=='Cavity'].name:
        line[nn].absolute_time = 1 # Need property
        line[nn].harmonic = 0
        line[nn].frequency = line.vars['f_rf']
        # absolute_time uses one laboratory origin for every cavity. Preserve
        # the synchronous phase at the kick in the center of each thick cavity.
        s_kick = tt['s', nn] + line[nn].length / 2
        line[nn].phase -= 2 * np.pi * f_rf * s_kick / (tw.beta0 * clight)

    tw1 = line.twiss(search_for_t_rev=True)

    f_rev_expected = f_rf / h_rf

    xo.assert_allclose(f_rev_expected, 1/tw1.t_rev, atol=1e-5, rtol=0)
    xo.assert_allclose(tw1.delta, tw1.delta[0], atol=1e-5, rtol=0) # Check that it is flat
    delta_expected = -df_rev / f_rev / eta
    xo.assert_allclose(tw1.delta, delta_expected, atol=2e-6, rtol=0)
    tw_off_mom = line.twiss(method='4d', delta0=tw1.delta[0])
    xo.assert_allclose(tw1.x, tw_off_mom.x, atol=1e-5, rtol=0)
