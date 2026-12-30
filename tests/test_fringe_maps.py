import numpy as np
import pytest
import xobjects as xo
from _symplectic import assert_symplectic, fd_jacobian
from xobjects.test_helpers import for_all_test_contexts

import xtrack as xt

COORDS = ['x', 'px', 'y', 'py', 'zeta', 'pzeta']


def _bend_full(**kw):
    return xt.Bend(
        length=1.5,
        angle=0.1,
        k1=0.05,
        knl=[0, 0, 0.2],
        edge_entry_model='full',
        edge_exit_model='full',
        edge_entry_fint=0.5,
        edge_exit_fint=0.5,
        edge_entry_hgap=0.04,
        edge_exit_hgap=0.04,
        edge_entry_angle=0.03,
        edge_exit_angle=-0.02,
        **kw,
    )


def _quad_lw(**kw):
    return xt.Quadrupole(
        length=0.8,
        k1=1.2,
        k1s=0.3,
        knl=[0, 0, 0.5],
        edge_entry_active=True,
        edge_exit_active=True,
        edge_entry_qint1=0.2,
        edge_entry_qint2=0.1,
        edge_exit_qint1=0.2,
        edge_exit_qint2=-0.05,
        **kw,
    )


def _solenoid_quad_lw(**kw):
    # The Lee-Whiting fringe inside the solenoid field: on the kinetic momenta
    return xt.UniformSolenoid(
        length=0.8,
        ks=0.6,
        knl=[0, 0.9, 0.4],
        ksl=[0, 0.2],
        edge_entry_model='full',
        edge_exit_model='full',
        edge_entry_qint1=0.2,
        edge_entry_qint2=0.1,
        edge_exit_qint1=-0.15,
        edge_exit_qint2=0.05,
        **kw,
    )


ELEMENTS = {'bend': _bend_full, 'quad': _quad_lw, 'solenoid_quad': _solenoid_quad_lw}


def _line(element, context=None):
    line = xt.Line(elements=[element])
    line.set_particle_ref('proton', p0c=1e9)
    line.build_tracker(_context=context)
    return line


def _particles(line, **coords):
    defaults = {'x': 2e-3, 'px': -1e-4, 'y': -1.5e-3, 'py': 2e-4, 'zeta': 1e-3, 'delta': 5e-4}
    defaults.update(coords)
    num = max(np.size(vv) for vv in defaults.values())
    return line.build_particles(
        **{kk: np.broadcast_to(vv, num).copy() for kk, vv in defaults.items()}
    )


def _coords(p):
    p.move(_context=xo.ContextCpu())
    return np.array([getattr(p, cc) for cc in COORDS])


@for_all_test_contexts
@pytest.mark.parametrize('name', ELEMENTS)
def test_new_fringe_maps_round_trip(test_context, name):
    line = _line(ELEMENTS[name](), test_context)
    x = np.linspace(-3e-3, 3e-3, 5)
    p0 = _particles(
        line,
        x=x,
        px=np.linspace(2e-4, -3e-4, 5),
        y=-x,
        py=np.linspace(-1e-4, 2e-4, 5),
        delta=np.linspace(-2e-3, 1e-3, 5),
    )
    p = p0.copy()
    line.track(p)
    assert np.max(np.abs(_coords(p.copy()) - _coords(p0.copy()))) > 1e-5
    line.track(p, backtrack=True)
    assert np.all(p._context.nparray_from_context_array(p.state) == 1)
    np.testing.assert_allclose(_coords(p), _coords(p0), rtol=0, atol=1e-14)


@pytest.mark.parametrize('name', ELEMENTS)
def test_new_fringe_maps_are_symplectic(name):
    line = _line(ELEMENTS[name]())
    centre = _coords(_particles(line))[:, 0]
    assert_symplectic(fd_jacobian(line, centre))


def _track_once(element):
    line = _line(element)
    p = _particles(line)
    line.track(p)
    return _coords(p)


def _quad(model, active=True, **kw):
    return xt.Quadrupole(
        length=0.8,
        k1=1.2,
        edge_entry_model=model,
        edge_exit_model=model,
        edge_entry_active=active,
        edge_exit_active=active,
        **kw,
    )


QINT = {
    'edge_entry_qint1': 0.2, 'edge_entry_qint2': 0.1, 'edge_exit_qint1': 0.2, 'edge_exit_qint2': 0.1
}


def test_quadrupole_soft_fringe_models():
    hard = _track_once(_quad('full'))
    none = _track_once(_quad('full', active=False))
    assert np.max(np.abs(hard - none)) > 1e-10

    # qint = 0 is the hard edge; suppressed has no fringe
    np.testing.assert_array_equal(_track_once(_quad('suppressed', **QINT)), none)
    np.testing.assert_array_equal(
        _track_once(_quad('full', active=False, **QINT)), none)

    # The soft fringe adds to the hard one
    full = _track_once(_quad('full', **QINT))
    assert np.max(np.abs(full - hard)) > 1e-10


@pytest.mark.parametrize('fringe', [False, True])
def test_mult_fringe_includes_knl_rel(fringe):
    # knl_rel is relative to k1 * length: both magnets have the same field
    common = {'length': 0.8, 'k1': 1.2, 'edge_entry_active': fringe, 'edge_exit_active': fringe}
    rel = _track_once(
        xt.Quadrupole(knl_rel=[0, 0, 0.5], ksl_rel=[0, 0, -0.2], **common)
    )
    absolute = _track_once(
        xt.Quadrupole(knl=[0, 0, 0.5 * 0.96], ksl=[0, 0, -0.2 * 0.96], **common)
    )
    np.testing.assert_allclose(rel, absolute, rtol=1e-14, atol=1e-16)


@for_all_test_contexts
def test_lee_whiting_fringe_scales_solenoid_strength_with_species(test_context):
    solenoid = _solenoid_quad_lw(x0=1e-3, y0=-4e-4)
    line = _line(solenoid, test_context)
    magnet = line[0]
    ks = float(magnet.ks)
    ctx2np = test_context.nparray_from_context_array
    knl = ctx2np(magnet.knl).copy()
    ksl = ctx2np(magnet.ksl).copy()
    launch = dict(x=3e-3, px=1.3e-3, y=-2e-3, py=-8e-4, delta=0.031)
    for charge_ratio, mass_ratio in [(1., 2.), (-1., 1.)]:
        chi = charge_ratio / mass_ratio
        actual = line.build_particles(
            **launch, charge_ratio=charge_ratio, mass_ratio=mass_ratio)
        reference = line.build_particles(**launch)
        # These two cases resolve to the same normalized magnetic field.
        magnet.ks = ks
        magnet.knl[:] = test_context.nparray_to_context_array(knl)
        magnet.ksl[:] = test_context.nparray_to_context_array(ksl)
        line.track(actual)
        magnet.ks = chi * ks
        magnet.knl[:] = test_context.nparray_to_context_array(chi * knl)
        magnet.ksl[:] = test_context.nparray_to_context_array(chi * ksl)
        line.track(reference)
        assert np.all(ctx2np(actual.state) == 1)
        assert np.all(ctx2np(reference.state) == 1)
        xo.assert_allclose(_coords(actual), _coords(reference), rtol=0, atol=2e-14)


def test_lee_whiting_fringe_continuous_in_solenoid_strength():
    # Inside a solenoid field the Lee-Whiting fringe acts on the kinetic
    # momenta (another code path): its limit at ks -> 0 is the map without
    # the field, and the field changes it
    def track(ks, qint=1):
        return _track_once(xt.UniformSolenoid(
            length=0.8, ks=ks, knl=[0, 0.9], edge_entry_model='full',
            edge_exit_model='full',
            edge_entry_qint1=0.2 * qint, edge_entry_qint2=0.1 * qint,
            edge_exit_qint1=-0.15 * qint, edge_exit_qint2=0.05 * qint))

    np.testing.assert_allclose(track(1e-12), track(0.), rtol=0, atol=1e-14)
    effect = {ks: track(ks) - track(ks, qint=0) for ks in (0., 0.6)}
    assert np.max(np.abs(effect[0.6] - effect[0.])) > 1e-8



@pytest.mark.parametrize('knl1, ksl1', [
    (-1., 0.), (1., 0.), (0., -1.), (0., 1.),
    (-1., -1e-9), (-1., 1e-9), (1., -1e-9), (1., 1e-9),
    (-1., -1.), (-1., 1.), (1., -1.), (1., 1.),
    (-1e-12, -1.), (-1e-12, 1.), (1e-12, -1.), (1e-12, 1.),
])
def test_solenoid_quadrupole_fringe_matches_physical_roll(knl1, ksl1):
    # Reference with a positive upright strength and a physical element roll.
    roll = -0.5 * np.arctan2(ksl1, knl1)
    common = dict(
        length=0.8, ks=0.6,
        edge_entry_model='full', edge_exit_model='full', **QINT,
    )
    rolled = xt.UniformSolenoid(
        knl=[0, np.hypot(knl1, ksl1)], rot_s_rad=roll, **common,
    )
    explicit = xt.UniformSolenoid(knl=[0, knl1], ksl=[0, ksl1], **common)
    xo.assert_allclose(_track_once(explicit), _track_once(rolled), rtol=0, atol=1e-15)
