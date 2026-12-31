import numpy as np
import pytest
import xobjects as xo
from xobjects.test_helpers import for_all_test_contexts

import xtrack as xt


def test_boris_configuration():
    curved = xt.BFieldExpansion(length=1., h=-0.1)
    with pytest.raises(ValueError, match='straight'):
        curved.integrator = 'boris'
    assert curved.integrator == 'rk4'
    with pytest.raises(ValueError, match='straight'):
        xt.BFieldExpansion(length=1., h=0.1, integrator='boris')
    with pytest.raises(TypeError, match='scale_polynomial'):
        xt.BFieldExpansion(length=1., kscale=0.5)
    for rigidity in (0., np.inf, np.nan):
        with pytest.raises(ValueError, match='rigidity0'):
            xt.BFieldExpansion.from_splines(length=1., rigidity0=rigidity)

    env = xt.Environment()
    env.new('e', 'BFieldExpansion', length=0.4, integrator='boris', k0=0.5,
            num_integration_steps=1)
    element = env.get('e')
    assert element.integrator == 'boris'
    assert xt.BFieldExpansion.from_dict(element.to_dict()).integrator == 'boris'
    particle = xt.Particles(p0c=1e9)
    element.track(particle)
    # One transverse kick between two half drifts in a uniform dipole.
    assert particle.x[0] == pytest.approx(-0.04 / np.sqrt(1 - 0.2**2))
    env.set('e', integrator='rk4')
    assert element.integrator == 'rk4'
    rk = xt.Particles(p0c=1e9)
    element.track(rk)
    assert abs(rk.x[0] - particle.x[0]) > 1e-4


@pytest.mark.parametrize('species', ['electron', 'positron'])
def test_boris_spline_conversion(species):
    initial = xt.Particles(species, p0c=2e9, x=[.003, -.001], px=.002,
                           y=.004, py=.004, delta=[-.01, .01])
    rigidity = initial.rigidity0[0]
    profile = xt.Spline4(.1, .2, .01, .04, .13)
    profiles = dict(length=.4, bx=(profile, None, profile), by=profile,
                    bs=xt.Spline4(.2, .01, .12, -.02, .16))
    boris = xt.BFieldExpansion.from_splines(
        **profiles, rigidity0=rigidity, integrator='boris', num_integration_steps=12)
    original = xt.SplineBoris(**profiles, n_steps=12)
    assert boris.pkin_const
    # Check off-axis reconstruction and the specified longitudinal mean.
    grid = dict(x=[.003, -.01, .02], y=[.005, -.006, .004], s_local=[0., .12, .4])
    field = boris.get_field(**grid)
    xo.assert_allclose([field[key] * rigidity for key in ('Bx', 'By', 'Bs')],
                       original.get_field(**grid), rtol=0, atol=2e-14)
    assert boris.ksoll[0] * rigidity == pytest.approx(.4 * .16)
    assert boris.get_total_knl_ksl()[0][0] * rigidity == pytest.approx(.4 * .13)

    # Include independent correctors, offsets and a non-unit profile scale.
    options = dict(knl=[.01, .002], ksl=[.003, .001], shift_x=.001, shift_y=-.002)
    boris = xt.BFieldExpansion.from_splines(
        **profiles, **options, rigidity0=rigidity, integrator='boris',
        num_integration_steps=12, scale_polynomial=-.8)
    original = xt.SplineBoris(**profiles, **options, n_steps=12, scale_b=-.8)
    for radiation in (0, 1):
        boris.radiation_flag = original.radiation_flag = radiation
        actual, expected = initial.copy(), initial.copy()
        original.track(expected)
        boris.track(actual)
        assert np.all(actual.state == 1)
        if radiation:
            assert np.all(actual.delta < initial.delta)
        # Same spatial scheme, differing only by SI conversions and roundoff.
        for name in ('x', 'px', 'y', 'py', 'zeta', 'delta', 's'):
            xo.assert_allclose(getattr(actual, name), getattr(expected, name),
                               rtol=0, atol=2e-14)


@for_all_test_contexts
def test_boris_orbit_and_spin_convergence(test_context):
    element = xt.BFieldExpansion(
        _context=test_context, length=1., knc=[[0.1, 0.05]], ksc=[[0., 0.1]],
        ksolc=[.12, -.05], pkin_const=True, num_integration_steps=256)

    def track():
        p = xt.Particles('positron', _context=test_context, p0c=5e9, spin_z=1.)
        element.track(p)
        p.move(_context=xo.ContextCpu())
        assert p.state[0] == 1
        spin = np.array([p.spin_x[0], p.spin_y[0], p.spin_z[0]])
        assert np.linalg.norm(spin) == pytest.approx(1., abs=5e-14)
        return np.array([p.x[0], p.px[0], p.y[0], p.py[0], p.zeta[0]]), spin

    reference = track()
    element.integrator = 'boris'
    errors = []
    for steps in (16, 32, 64):
        element.num_integration_steps = steps
        errors.append([np.linalg.norm(a - b) for a, b in zip(track(), reference)])
    # Global second-order errors should fall by four on halving the step.
    xo.assert_allclose(np.array(errors[:-1]) / errors[1:], 4., rtol=.03, atol=0)


@pytest.mark.parametrize('pkin_const', [False, True])
def test_boris_slicing_and_backtracking(pkin_const):
    element = xt.BFieldExpansion(
        length=.8, s_start=.15, knc=[[.03, .1]], ksc=[[.01, .03]],
        ksolc=[.2, -.05], k1=.1, integrator='boris', pkin_const=pkin_const,
        num_integration_steps=16)
    line = xt.Line(elements={'e': element})
    line.slice_thick_elements([xt.Strategy(xt.Uniform(4, mode='thick'))])
    line.configure_spin(True)
    initial = xt.Particles('positron', p0c=1e9, x=.002, y=.003, px=.001, py=-.002,
                           chi=[1., -.7], mass_ratio=[1., 2.], delta=[0., .02], spin_z=1.)
    if not pkin_const:
        initial.ax = initial.chi * element.get_field(initial.x, initial.y, 0.)['Ax']
        initial.px += initial.ax
    actual, expected = initial.copy(), initial.copy()
    element.track(expected)
    # With the same step boundaries, slicing and reversing the symmetric
    # magnetic step should introduce only roundoff, even with nonzero Ax.
    for reverse, target in [(False, expected), (True, initial)]:
        line.track(actual, backtrack=reverse, _force_no_end_turn_actions=True)
        assert np.all(actual.state == 1)
        for name in ('x', 'px', 'y', 'py', 'zeta', 'delta', 's', 'ax', 'ay',
                     'spin_x', 'spin_y', 'spin_z'):
            xo.assert_allclose(getattr(actual, name), getattr(target, name),
                               rtol=0, atol=3e-14)


def test_boris_invalid_step():
    element = xt.BFieldExpansion(length=1., k0=2., integrator='boris',
                                num_integration_steps=1)
    p = xt.Particles(p0c=1e9, px=[0., .5, 1.1])
    element.track(p)
    # Zero or imaginary longitudinal momentum at the midpoint, exit or entry.
    assert np.all(p.state == -44)
    assert np.all(p.s == 0.)


@for_all_test_contexts
def test_boris_loss_after_first_step(test_context):
    # The dipole changes px by -0.25 per step. Particle 0 reaches |px| = 1
    # on step two, while particle 1 can complete all four steps.
    element = xt.BFieldExpansion(
        _context=test_context, length=1., k0=1., integrator='boris',
        num_integration_steps=4, pkin_const=True)
    p = xt.Particles(_context=test_context, p0c=1e9, px=[-.5, .5])
    element.track(p)
    p.move(_context=xo.ContextCpu())
    order = np.argsort(p.particle_id)
    np.testing.assert_array_equal(p.state[order], [-44, 1])
    np.testing.assert_array_equal(p.s[order], [.25, 1.])
    np.testing.assert_array_equal(p.px[order], [-.75, -.5])


@for_all_test_contexts
def test_boris_momentum_conventions(test_context):
    element = xt.BFieldExpansion(
        _context=test_context, length=.6, ksolc=[.4, -.2], knc=[[.08, .01]],
        integrator='boris', num_integration_steps=20, radiation_flag=1)
    # Enter the same physical trajectory in two different gauges.
    initial = xt.Particles('positron', p0c=5e9, x=.002, y=[.003, -.004],
                           px=.001, py=-.002, delta=[.01, -.02])
    canonical = initial.copy()
    canonical.ax = element.get_field(initial.x, initial.y, 0.)['Ax']
    canonical.px += canonical.ax
    kinetic = initial.copy()
    kinetic.ax = .0004
    kinetic.ay = -.0003
    kinetic.px += kinetic.ax
    kinetic.py += kinetic.ay
    for p, mode in ((canonical, False), (kinetic, True)):
        p.move(_context=test_context)
        element.pkin_const = mode
        element.track(p)
        p.move(_context=xo.ContextCpu())
        assert np.all(p.state == 1)
        assert np.all(p.delta < initial.delta)
    assert np.all(kinetic.ax == 0.) and np.all(kinetic.ay == 0.)
    exit_field = element.get_field(canonical.x, canonical.y, element.length)
    xo.assert_allclose(canonical.ax, exit_field['Ax'], atol=1e-15, rtol=0)
    # Only the floating-point gauge conversions differ.
    for name in ('x', 'kin_px', 'y', 'kin_py', 'zeta', 'delta'):
        xo.assert_allclose(getattr(canonical, name), getattr(kinetic, name),
                           atol=1e-14, rtol=0)
