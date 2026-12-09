import numpy as np
import pytest
import xobjects as xo
import xtrack as xt
import xpart as xp
from xobjects.test_helpers import for_all_test_contexts


@pytest.mark.parametrize('element_type', [xt.Bend, xt.Quadrupole, xt.Sextupole,
                                         xt.Octupole, xt.Multipole])
@pytest.mark.parametrize('active', [False, True])
def test_optimize_keeps_active_kick_slices_and_marks_inactive(element_type, active):
    kwargs = dict(length=1, knl=[0, 0, 0.2 if active else 0])
    if element_type is xt.Multipole:
        kwargs['isthick'] = True
    line = xt.Line(elements={'e': element_type(**kwargs)})
    line.slice_thick_elements(slicing_strategies=[xt.Strategy(xt.Teapot(1))])
    line.build_tracker()
    original = line.get('e..0')

    line.optimize_for_tracking(compile=False, verbose=False, keep_markers=True)

    if active:
        assert line.get('e..0') is original
    else:
        assert isinstance(line.get('e..0'), xt.Marker)


@pytest.mark.parametrize('element_type,strength', [
    (xt.Bend, 'k0'), (xt.Quadrupole, 'k1'), (xt.UniformSolenoid, 'ks'),
])
@pytest.mark.parametrize('active,edge_on', [(False, False), (False, True),
                                          (True, False), (True, True)])
@pytest.mark.parametrize('parent_length', [0, 1])
def test_optimize_edge_slices_require_parent_field_and_edge_switch(
        element_type, strength, active, edge_on, parent_length):
    element = element_type(length=1, **{strength: 0.2 if active else 0},
                           edge_entry_active=edge_on, edge_exit_active=edge_on)
    line = xt.Line(elements={'e': element})
    line.slice_thick_elements(slicing_strategies=[xt.Strategy(xt.Teapot(1, mode='thick'))])
    element.length = parent_length
    line.build_tracker()
    originals = {side: line.get(f'e..{side}_map') for side in ('entry', 'exit')}

    line.optimize_for_tracking(compile=False, verbose=False, keep_markers=True)

    for side, original in originals.items():
        edge = line.get(f'e..{side}_map')
        if active and edge_on:
            assert edge is original
        else:
            assert isinstance(edge, xt.Marker)


@pytest.mark.parametrize('sliced', [False, True])
def test_optimize_replaces_all_replicas(sliced):
    source = xt.Line(elements={
        'marker': xt.Marker(),
        'drift': xt.Drift(length=1),
        'inactive': xt.Multipole(knl=[0]),
        'quad': xt.Quadrupole(length=0.5, k1=0.2),
    })
    if sliced:
        source.slice_thick_elements(slicing_strategies=[
            xt.Strategy(xt.Teapot(2))])
    line = source.replicate(suffix='replica')
    line.build_tracker()
    particles = xt.Particles(p0c=1e10, x=1e-3, px=2e-4, y=-1e-3)
    expected = particles.copy()
    line.track(expected)

    line.optimize_for_tracking(compile=False, verbose=False)

    assert not any(isinstance(ee, xt.Replica) for ee in line.elements)
    assert 'marker.replica' not in line.element_names
    assert 'inactive.replica' not in line.element_names
    line.track(particles)
    for coord in ('x', 'px', 'y', 'py', 'zeta', 'delta'):
        xo.assert_allclose(
            getattr(particles, coord), getattr(expected, coord),
            atol=5e-14, rtol=0)


def test_optimize_raw_multipoles_use_total_knl_ksl():
    line = xt.Line(
        elements=[
            xt.Multipole(knl=[1], knl_rel=[-1]),
            xt.Multipole(knl=[0, 2], knl_rel=[0, 0.1], main_order=1),
            xt.Multipole(knl=[0, 3], knl_rel=[0, 0.2], main_order=1),
        ],
        element_names=['inactive', 'm1', 'm2'])

    line.build_tracker()
    line.optimize_for_tracking(compile=False, verbose=False)

    assert 'inactive' not in line.element_names
    assert list(line.element_names) == ['m1', 'm2']
    for name, strength in [('m1', 2.2), ('m2', 3.6)]:
        assert isinstance(line[name], xt.SimpleThinQuadrupole)
        np.testing.assert_allclose(line[name].knl, [0, strength])


@pytest.mark.parametrize('strength', [0, 2])
def test_optimize_rotated_raw_multipoles(strength):
    line = xt.Line(
        elements=[
            xt.Multipole(knl=[0, strength], rot_x_rad=1e-6),
            xt.Multipole(knl=[0, 3]),
        ],
        element_names=['rotated', 'plain'])

    line.build_tracker()
    line.optimize_for_tracking(compile=False, verbose=False)

    if strength:
        assert isinstance(line['rotated'], xt.Multipole)
        assert list(line.element_names) == ['rotated', 'plain']
    else:
        assert list(line.element_names) == ['plain']
    assert isinstance(line['plain'], xt.SimpleThinQuadrupole)


def test_optimize_retains_sliced_parent_transverse_rotation():
    quad = xt.Quadrupole(length=1, k1=0.2, rot_y_rad=1e-6)
    line = xt.Line(elements=[quad], element_names=['q'])
    line.slice_thick_elements(
        slicing_strategies=[xt.Strategy(slicing=xt.Teapot(1, mode='thin'))])
    line.build_tracker()

    particles = xt.Particles(p0c=1e10, x=1e-3, px=2e-4, y=-1e-3)
    expected = particles.copy()
    line.track(expected)
    line.optimize_for_tracking(compile=False, verbose=False)
    assert isinstance(line['q..0'], xt.ThinSliceQuadrupole)
    line.track(particles)
    for coord in ('x', 'px', 'y', 'py', 'zeta', 'delta'):
        xo.assert_allclose(
            getattr(particles, coord), getattr(expected, coord), atol=5e-14, rtol=0)


@for_all_test_contexts
@pytest.mark.parametrize('element_type', [xt.Bend, xt.RBend, xt.Quadrupole, xt.Multipole])
def test_optimize_converts_slices_directly(test_context, element_type):
    if element_type in (xt.Bend, xt.RBend):
        kwargs = dict(length=2, angle=0.2, knl_rel=[0.2])
        if element_type is xt.RBend:
            kwargs['length_straight'] = kwargs.pop('length')
            kwargs['rbend_model'] = 'curved-body'
        expected_type = xt.SimpleThinBend
    elif element_type is xt.Quadrupole:
        kwargs = dict(length=2, k1=0.3, knl_rel=[0, 0.1])
        expected_type = xt.SimpleThinQuadrupole
    else:
        kwargs = dict(length=2, isthick=True, knl=[0.6], hxl=0.2,
                      knl_rel=[0.1], main_order=0)
        expected_type = xt.SimpleThinBend
    element = element_type(_context=test_context, **kwargs)
    line = xt.Line(elements={'e': element})
    line.slice_thick_elements(slicing_strategies=[xt.Strategy(xt.Teapot(3))])
    line.build_tracker(_context=test_context)
    particles = xt.Particles(_context=test_context, p0c=1e10,
                            x=1e-3, px=2e-4, y=-1e-3, delta=1e-3)
    expected = particles.copy()
    line.track(expected)

    line.optimize_for_tracking(compile=False, verbose=False)
    knl, _ = element.get_total_knl_ksl()
    for index in range(3):
        kick = line[f'e..{index}']
        assert isinstance(kick, expected_type)
        np.testing.assert_allclose(kick.knl, knl[:len(kick.knl)] / 3, rtol=0, atol=1e-16)
    line.track(particles)
    line.track(particles, backtrack=True)
    line.track(particles)
    for coord in ('x', 'px', 'y', 'py', 'zeta', 'delta'):
        xo.assert_allclose(
            getattr(particles, coord), getattr(expected, coord), atol=5e-14, rtol=0)


@pytest.mark.parametrize('parent_radiation,slice_radiation,taper,converted', [
    (1, 10, 0, False), (0, 1, 0, False), (1, 0, 0, True), (0, 10, 0.1, False),
])
def test_optimize_respects_slice_radiation_and_taper(
        parent_radiation, slice_radiation, taper, converted):
    element = xt.Quadrupole(length=2, k1=0.3, radiation_flag=parent_radiation)
    line = xt.Line(elements={'q': element})
    line.slice_thick_elements(slicing_strategies=[xt.Strategy(xt.Teapot(1))])
    line['q..0'].radiation_flag = slice_radiation
    line['q..0'].delta_taper = taper
    line.build_tracker()
    line.optimize_for_tracking(compile=False, verbose=False)
    expected_type = xt.SimpleThinQuadrupole if converted else xt.ThinSliceQuadrupole
    assert isinstance(line['q..0'], expected_type)


def test_optimize_preserves_straight_rbend_drift_correction():
    element = xt.RBend(length_straight=2, angle=0.2, rbend_model='straight-body',
                       edge_entry_active=False, edge_exit_active=False)
    line = xt.Line(elements={'e': element})
    line.slice_thick_elements(slicing_strategies=[xt.Strategy(xt.Teapot(1))])
    line.build_tracker()
    particles = xt.Particles(p0c=1e10, x=1e-3, px=2e-4, y=-1e-3, delta=1e-3)
    expected = particles.copy()
    line.track(expected)

    line.optimize_for_tracking(compile=False, verbose=False, keep_markers=True)

    assert isinstance(line['e..0'], xt.ThinSliceRBend)
    assert isinstance(line['e..entry_map'], xt.Marker)
    assert isinstance(line['e..exit_map'], xt.Marker)
    assert sum(isinstance(ee, xt.DriftSliceRBend) for ee in line.elements) == 2
    line.track(particles)
    np.testing.assert_allclose(particles.zeta, expected.zeta, atol=5e-14, rtol=0)


@pytest.mark.parametrize('models', [('exact', 'exact'), ('expanded', 'exact')])
def test_merge_drift_slices_aware_of_models(models):
    line = xt.Line(elements={
        'a': xt.Drift(length=1, model=models[0]),
        'b': xt.Drift(length=2, model=models[1]),
    })
    line.slice_thick_elements(slicing_strategies=[xt.Strategy(xt.Uniform(2))])
    line.build_tracker()
    particles = xt.Particles(p0c=1e10, px=0.1, py=0.2, delta=0.01)
    expected = particles.copy()
    line.track(expected)
    line.optimize_for_tracking(compile=False, verbose=False)
    assert len(line.element_names) == len(set(models))
    line.track(particles)
    for coord in ('x', 'px', 'y', 'py', 'zeta', 'delta'):
        xo.assert_allclose(
            getattr(particles, coord), getattr(expected, coord), atol=5e-14, rtol=0)


def test_optimize_with_radiation():

    env = xt.Environment()

    env.new('mb', xt.Bend, length=1, k0=1, angle=1)
    env.new('mq', xt.Quadrupole, length=1, k1=1)
    env.new('ms', xt.Sextupole, length=1, k2=1)
    env.new('mo', xt.Octupole, length=1, k3=1)

    element_list = ['mb', 'mq', 'ms', 'mo']

    for element in element_list:
        line = env.new_line(components=[element])

        line.slice_thick_elements(
            slicing_strategies=[xt.Strategy(slicing=xt.Teapot(1))])

        line.build_tracker()
        line.configure_radiation('mean')

        part = xp.Particles(p0c=1e15, x=0.11)
        line.track(part)

        line.optimize_for_tracking()
        part_opt = xp.Particles(p0c=1e15, x=0.11)
        line.track(part_opt)

        assert part.x == part_opt.x
        assert part.y == part_opt.y
        assert part.px == part_opt.px
        assert part.py == part_opt.py
        assert part.zeta == part_opt.zeta
        assert part.pzeta == part_opt.pzeta

def test_optimize_with_delta_taper():

    env = xt.Environment()

    env.new('mb', xt.Bend, length=1, k0=1, angle=1)
    env.new('mq', xt.Quadrupole, length=1, k1=1)
    env.new('ms', xt.Sextupole, length=1, k2=1)
    env.new('mo', xt.Octupole, length=1, k3=1)

    thin_classes = [xt.ThinSliceBendEntry, xt.ThinSliceBendExit, xt.ThinSliceBend,
                    xt.ThinSliceQuadrupole, xt.ThinSliceSextupole, xt.ThinSliceOctupole]

    element_list = ['mb', 'mq', 'ms', 'mo']

    for element in element_list:
        line = env.new_line(components=[element])

        line.slice_thick_elements(
            slicing_strategies=[xt.Strategy(slicing=xt.Teapot(1))])

        for el in line.elements:
            if type(el) in thin_classes:
                el.delta_taper = 0.1
                print(el)

        line.build_tracker()
        line.configure_radiation('mean')

        part = xp.Particles(p0c=1e15, x=0.11)
        line.track(part)

        line.optimize_for_tracking()
        part_opt = xp.Particles(p0c=1e15, x=0.11)
        line.track(part_opt)

        assert part.x == part_opt.x
        assert part.y == part_opt.y
        assert part.px == part_opt.px
        assert part.py == part_opt.py
        assert part.zeta == part_opt.zeta
        assert part.pzeta == part_opt.pzeta
