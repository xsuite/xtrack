import numpy as np
from numpy.polynomial import Polynomial
import pytest
import xobjects as xo
import xtrack as xt
from xtrack.prebuilt_kernel_definitions import ONLY_XTRACK_ELEMENTS


def make_element(h=0.3, pkin_const=False):
    return xt.BFieldExpansion(
        length=0.8, h=h, s_start=0.17, num_integration_steps=160, num_phi=5,
        pkin_const=pkin_const, scale_polynomial=0.7,
        knc=[[0.1, 0.08, -0.03], [0.04, -0.02, 0.01]],
        ksc=[[0.02, -0.01, 0.02]], ksolc=[0.15, 0.03, 0.02],
        knl=[0.01, 0.002, 0.003], ksl=[0.003, 0.004])


def slice_names(line):
    return [name for name in line.element_names
            if isinstance(line[name], xt.ThickSliceBFieldExpansion)]


def check_strengths(line):
    parent = line.get('e')
    table = line.get_table(attr=True)
    for name in slice_names(line):
        element = line.get(name)
        length = parent.length * element.weight
        assert table['length', name] == pytest.approx(length)
        assert table['angle', name] == pytest.approx(length * parent.h)
        normal, skew = element.get_total_knl_ksl()
        for source, integrated_name in [('knc', 'knl'), ('ksc', 'ksl'), ('ksolc', 'ksoll')]:
            coefficients = np.asarray(getattr(parent, source))
            if source == 'ksolc':
                coefficients = coefficients.reshape(1, -1)
            total = {'knc': normal, 'ksc': skew, 'ksolc': element.ksoll}[source]
            expected = np.zeros(len(total))
            for order, row in enumerate(coefficients):
                if not len(row):
                    continue
                integral = Polynomial(row).integ()
                expected[order] = integral(element.s_start + length) - integral(element.s_start)
            expected *= parent.scale_polynomial
            if source != 'ksolc':
                hard_edge = np.asarray(getattr(parent, integrated_name))
                expected[:len(hard_edge)] += hard_edge * element.weight
            for order, strength in enumerate(expected):
                column = ('ksoll' if source == 'ksolc' else
                          f'k{order}{"s" if source == "ksc" else ""}l')
                assert table[column, name] == pytest.approx(strength, abs=1e-14)
            xo.assert_allclose(total, expected, atol=1e-14, rtol=0)
        with pytest.raises(ValueError):
            element.ksoll[0] = 0.
    normal, skew = parent.get_total_knl_ksl()
    for column, expected in [('k0l', normal[0]), ('k1l', normal[1]),
                             ('k0sl', skew[0]), ('ksoll', parent.ksoll[0])]:
        assert np.sum(table[column]) == pytest.approx(expected, abs=1e-14)


@pytest.mark.parametrize('h', [0., 0.3])
@pytest.mark.parametrize('pkin_const', [False, True])
@pytest.mark.parametrize('custom', [False, True])
def test_bfieldexpansion_slicing_tracking_and_backtracking(h, pkin_const, custom):
    parent = make_element(h, pkin_const)
    reference_line = xt.Line(elements={'e': parent.copy()})
    line = xt.Line(elements={'e': parent})
    scheme = xt.slicing.Custom([0.2, 0.5]) if custom else xt.Uniform(4, mode='thick')
    line.slice_thick_elements([xt.Strategy(scheme)])
    names = slice_names(line)
    assert len(names) == (3 if custom else 4)
    assert xt.ThickSliceBFieldExpansion in ONLY_XTRACK_ELEMENTS

    offset = 0.
    for name in names:
        element = line.get(name)
        assert element.parent_name == 'e'
        assert element._parent._xobject._offset == parent._xobject._offset
        assert not {'knc', 'ksc', 'ksolc', '_c', '_V', '_D1', '_D2', '_Q'} & element._xofields.keys()
        assert element._xobject._size < parent._xobject._size
        assert element.slice_offset == pytest.approx(offset)
        assert element.s_start == pytest.approx(parent.s_start + offset)
        field = element.get_field(x=0.01, y=0.007, s_local=0.05)
        expected = parent.get_field(x=0.01, y=0.007, s_local=element.slice_offset + 0.05)
        np.testing.assert_array_equal(field, expected)
        offset += element.weight * parent.length
    check_strengths(line)

    initial = xt.Particles(p0c=1e9, x=[0.01, -0.005], y=[0.007, 0.01], px=0.002)
    particles = initial.copy()
    reference = initial.copy()
    parent.track(reference)
    line.track(particles, _force_no_end_turn_actions=True)
    for coord in ('x', 'px', 'y', 'py', 'zeta', 'delta', 's', 'ax', 'ay'):
        xo.assert_allclose(getattr(particles, coord), getattr(reference, coord), rtol=0, atol=2e-13)

    line.track(particles, backtrack=True, _force_no_end_turn_actions=True)
    for coord in ('x', 'px', 'y', 'py', 'zeta', 'delta', 's'):
        xo.assert_allclose(getattr(particles, coord), getattr(initial, coord), rtol=0, atol=2e-12)

    survey = line.survey()
    expected_survey = reference_line.survey()
    for column in ('s', 'X', 'Y', 'Z', 'theta', 'phi', 'psi', 'E_matrix'):
        xo.assert_allclose(survey[column][-1], expected_survey[column][-1], rtol=0, atol=1e-14)


@pytest.mark.parametrize('h', [0., 0.3])
def test_bfieldexpansion_slice_parent_updates_and_serialization(h):
    env = xt.Environment()
    env.elements['e'] = make_element(h)
    line = env.new_line(components=['e'])
    line.slice_thick_elements([xt.Strategy(xt.Uniform(4, mode='thick'))])
    # Populate the attribute readers before changing the shared parent.
    check_strengths(line)
    env['scale'] = 0.7
    env.set('e', scale_polynomial='scale')
    for scale in (0., -0.6, 1.4):
        env['scale'] = scale
        check_strengths(line)
    env['strength'] = 0.1
    env['e'].knc[0, 1] = 'strength'
    env['strength'] = 0.2
    env.set('e', length=1.2, s_start=-0.1, num_integration_steps=200,
            ksc=[[0.01, 0.05, -0.02]], ksolc=[0.2, 0.04, 0.],
            knl=[0.002, '0.1*strength', 0.001], ksl=[0.001, -0.001])
    if h:
        env.set('e', h=0.4)
    for i, name in enumerate(slice_names(line)):
        assert line[name].s_start == pytest.approx(-0.1 + i * 0.3)
        assert line[name].num_integration_steps == 50
    check_strengths(line)

    restored = xt.Line.from_dict(line.to_dict())
    restored.build_tracker(compile=False)
    copied = restored.copy()
    copied.build_tracker(compile=False)
    for candidate in (line, restored, copied):
        check_strengths(candidate)
        particles = xt.Particles(p0c=1e9, x=0.01, y=0.007)
        reference = particles.copy()
        candidate.get('e').track(reference)
        candidate.track(particles, _force_no_end_turn_actions=True)
        for coord in ('x', 'px', 'y', 'py', 'zeta', 'delta', 's'):
            xo.assert_allclose(getattr(particles, coord), getattr(reference, coord), rtol=0, atol=2e-13)

    line.particle_ref = xt.Particles(p0c=1e9)
    twiss = line.twiss4d(betx=1., bety=1., strengths=True)
    table = line.get_table(attr=True)
    for column in ('k0l', 'k1l', 'k0sl', 'ksoll'):
        xo.assert_allclose(twiss[column], table[column], rtol=0, atol=1e-14)


def test_bfieldexpansion_slice_again_and_insert():
    line = xt.Line(elements={'e': make_element()})
    line.slice_thick_elements([xt.Strategy(xt.Uniform(4, mode='thick'))])
    line.slice_thick_elements([
        xt.Strategy(xt.Uniform(2, mode='thick'), element_type=xt.ThickSliceBFieldExpansion)])
    names = slice_names(line)
    assert len(names) == 8
    for i, name in enumerate(names):
        assert line[name].parent_name == 'e'
        assert line[name].slice_offset == pytest.approx(i * 0.1)
        assert line[name].weight == pytest.approx(0.125)
    check_strengths(line)
    line.insert('marker', xt.Marker(), at=0.35)
    names = slice_names(line)
    assert len(names) == 9
    table = line.get_table()
    assert table['s', 'marker'] == pytest.approx(0.35)
    for name in names:
        assert line[name].slice_offset == pytest.approx(table['s', name])
    check_strengths(line)


def test_bfieldexpansion_rejects_thin_slicing():
    line = xt.Line(elements={'e': make_element()})
    with pytest.raises(NotImplementedError, match="mode='thick'"):
        line.slice_thick_elements([xt.Strategy(xt.Teapot(4))])
    assert line.element_names == ['e']


def test_bfieldexpansion_slice_has_at_least_one_step():
    parent = make_element()
    parent.num_integration_steps = 1
    line = xt.Line(elements={'e': parent})
    line.slice_thick_elements([xt.Strategy(xt.Uniform(4, mode='thick'))])
    for name in slice_names(line):
        assert line[name].num_integration_steps == 1
    particles = xt.Particles(p0c=1e9, x=0.01, y=0.007)
    line.track(particles, _force_no_end_turn_actions=True)
    assert particles.s[0] == pytest.approx(parent.length)
    assert np.all(np.isfinite(particles.x))


def test_bfieldexpansion_sliced_spin_and_radiation():
    parent = make_element(h=-0.3, pkin_const=True)
    line = xt.Line(elements={'e': parent})
    line.slice_thick_elements([xt.Strategy(xt.Uniform(4, mode='thick'))])
    line.configure_spin(True)
    line.configure_radiation(model='mean')
    initial = xt.Particles('positron', p0c=5e9, x=[1e-3, -1e-3], y=2e-3,
                           spin_z=1., delta=[0., 0.01])
    reference = initial.copy()
    whole = parent.copy()
    whole.radiation_flag = 1
    whole.track(reference)
    sliced = initial.copy()
    line.track(sliced, _force_no_end_turn_actions=True)
    assert np.all(sliced.state == 1)
    assert np.all(sliced.delta < initial.delta)
    assert np.all(np.abs(sliced.spin_x) > 0.)
    for coord in ('x', 'px', 'y', 'py', 'zeta', 'delta', 's',
                  'ax', 'ay', 'spin_x', 'spin_y', 'spin_z'):
        xo.assert_allclose(getattr(sliced, coord), getattr(reference, coord),
                           rtol=0, atol=2e-13)
