import pathlib

import numpy as np
import pytest
from cpymad.madx import Madx

import xobjects as xo
import xtrack as xt
from xtrack.mad_writer import MadType, expr_to_mad_str, mad_assignment

test_data_folder = pathlib.Path(
            __file__).parent.joinpath('../test_data').absolute()


def test_compact_strength_expressions():
    env = xt.Environment()
    env['kd_0'] = 0.01
    env['dkd_x'] = 0.2
    env['dkd_y'] = -0.4
    env['qx_leq'] = 0
    env['qy_leq'] = 0
    expressions = {
        'kd': 'kd_0 + dkd_x * qx_leq + dkd_y * qy_leq',
        'kda': 'kd * 9.0 / 11.0',
        'kdb': 'kd_0 - (dkd_x - dkd_y)',
    }
    for name, source in expressions.items():
        env[name] = source
    table = env.vars.get_table()
    for name, expected in expressions.items():
        assert table['expr', name] == expected
        assert expr_to_mad_str(env.vars.get_expr(name)) == expected


@pytest.mark.parametrize('name', ['x', 'px', 'k.expr', 'expr', 'k_expr'])
def test_mad_assignment_preserves_variable_names(name):
    env = xt.Environment()
    env[name] = 2.
    assert mad_assignment('result', env.ref[name]) == f'result := {name}'
    assert mad_assignment('result', 2 * env.ref[name]) == f'result := 2 * {name}'


@pytest.mark.parametrize('source', ['a ** (b ** c)', '(a ** b) ** c', 'a * -b'])
def test_compact_variable_table_roundtrip(source):
    env = xt.Environment()
    env.vars.update({'a': 2., 'b': 3., 'c': 2.})
    env.ref['result'] = eval(source, {}, {name: env.ref[name] for name in 'abc'})
    restored = xt.Environment()
    restored.vars.update(env.vars.get_table().to_dict())
    assert restored['result'] == env['result']
    for current in (env, restored):
        current['a'] = 4.
    assert restored['result'] == env['result']


@pytest.mark.parametrize('source,expected', [
    ('a - (b - c)', 'a - (b - c)'),
    ('a / (b / c)', 'a / (b / c)'),
    ('a * (b + c)', 'a * (b + c)'),
    ('-(-a)', '-(-a)'),
    ('a * -b', 'a * (-b)'),
    ('a + -b', 'a + (-b)'),
    ('a / -b', 'a / (-b)'),
    ('a - -2.0', 'a - (-2.0)'),
    ('a + (b + c)', 'a + (b + c)'),
    ('a * (b / c)', 'a * (b / c)'),
    ('(-a) ** b', '(-a) ^ b'),
    ('-a ** b', '-a ^ b'),
    ('(-2.0) ** b', '(-2.0) ^ b'),
    ('(a ** b) ** c', '(a ^ b) ^ c'),
    ('a ** (b ** c)', 'a ^ (b ^ c)'),
    ('a ** (-b)', 'a ^ (-b)'),
    ('a ** (-b ** c)', 'a ^ (-b ^ c)'),
    ('f.sin(a + b) * c', 'sin(a + b) * c'),
    ("f['sin'](a) ** 2", 'sin(a) ^ 2'),
    ("v['k.q'] * a", 'k.q * a'),
    ("f.sin(1.0) ** 2", 'sin(1.0) ^ 2'),
])
def test_mad_expression_precedence(source, expected):
    env = xt.Environment()
    values = {'a': 2., 'b': 3., 'c': 2., 'k.q': 0.1}
    for name, value in values.items():
        env[name] = value
    namespace = {name: env.ref[name] for name in values}
    namespace.update(f=env._xdeps_fref, v=env._xdeps_vref)
    expr = eval(source, {}, namespace)
    formatted = expr_to_mad_str(expr)
    assert formatted == expected
    assert env.new_expr(formatted)._value == pytest.approx(expr._value)
    with Madx(stdout=False) as mad:
        for name, value in values.items():
            mad.globals[name] = value
        mad.input(f'result := {formatted};')
        assert mad.globals['result'] == pytest.approx(expr._value)
        # Ensure the exported expression remains deferred.
        env['a'] = 4.
        mad.globals['a'] = 4.
        assert mad.globals['result'] == pytest.approx(expr._value)


@pytest.mark.parametrize('source', [
    '(a + b) / 2.0 + 0.192',
    '(a ** b) ** c',
    'a - (b - c)',
    '-a * b + c',
    'f.sin(a + b) * c',
    'a',
])
@pytest.mark.parametrize('as_string', [False, True])
def test_madng_deferred_expression_scope(source, as_string):
    MAD = pytest.importorskip('pymadng').MAD
    env = xt.Environment()
    env.vars.update({'a': 2., 'b': 3., 'c': 2.})
    namespace = {name: env.ref[name] for name in 'abc'}
    namespace['f'] = env._xdeps_fref
    expression = eval(source, {}, namespace)
    rhs = expr_to_mad_str(expression) if as_string else expression
    assignment = mad_assignment('result', rhs, mad_type=MadType.MADNG,
                                substituted_vars=[])

    with MAD() as mad:
        mad.send('MADX:open_env(); a = 2.; b = 3.; c = 2.; '
                 + assignment + '; MADX:close_env()')
        assert mad.MADX.result == pytest.approx(expression._value)
        env['a'] = 4.
        mad.send('MADX.a = 4.0')
        assert mad.MADX.result == pytest.approx(expression._value)


@pytest.mark.parametrize('case', ['thin', 'thick'])
def test_mad_writer(case):

    if case == 'thick':
        line = xt.load(
            test_data_folder / 'hllhc15_thick/lhc_thick_with_knobs.json')
    else:
        line = xt.load(
            test_data_folder / 'hllhc15_collider/collider_00_from_mad.json').lhcb1
        # Rotations not supported in thin
        for nn in list(line.element_names):
            if (nn.startswith('mb') and
            (nn.endswith('_tilt_entry') or nn.endswith('_tilt_exit'))):
                line.element_names.remove(nn)

    line.build_tracker()
    mad_seq = line.to_madx_sequence(sequence_name='myseq')

    mad = Madx(stdout=True)
    mad.input(mad_seq)
    mad.beam(particle='proton', energy=7000e9)
    mad.use('myseq')

    line2 = xt.Line.from_madx_sequence(mad.sequence.myseq, deferred_expressions=True)
    line2.particle_ref = line.particle_ref

    for ll in [line, line2]:
        ll.vars['vrf400'] = 16 # Check voltage expressions
        ll.vars['lagrf400.b1'] = 0.52 # Check lag expressions
        ll.vars['on_x1'] = 100 # Check kicker expressions
        ll.vars['on_sep2'] = 2 # Check kicker expressions
        ll.vars['on_x5'] = 123 # Check kicker expressions
        ll['kqtf.b1'] += 1e-5 # Check quad expressions
        ll['ksf.b1'] += 1e-3  # Check sext expressions
        ll['kqs.l4b1'] += 1e-4 # Check skew expressions
        ll['kof.a34b1'] = 3 # Check oct expressions
        ll.vars['on_crab1'] = -190 # Check cavity expressions
        ll.vars['on_crab5'] = -130 # Check cavity expressions

    tw = line.twiss()
    tw2 = line2.twiss()

    assert np.all(tw2.rows['ip.*'].name == tw.rows['ip.*'].name)

    xo.assert_allclose(tw2.rows['ip.*'].s, tw.rows['ip.*'].s, rtol=0, atol=2e-5)
    xo.assert_allclose(tw2.rows['ip.*'].x, tw.rows['ip.*'].x, rtol=0, atol=1e-9)
    xo.assert_allclose(tw2.rows['ip.*'].y, tw.rows['ip.*'].y, rtol=0, atol=1e-9)
    xo.assert_allclose(tw2.rows['ip.*'].px, tw.rows['ip.*'].px, rtol=0, atol=1e-9)
    xo.assert_allclose(tw2.rows['ip.*'].py, tw.rows['ip.*'].py, rtol=0, atol=1e-9)
    xo.assert_allclose(tw2.rows['ip.*'].mux, tw.rows['ip.*'].mux, rtol=0, atol=1e-8)
    xo.assert_allclose(tw2.rows['ip.*'].muy, tw.rows['ip.*'].muy, rtol=0, atol=1e-8)
    xo.assert_allclose(tw2.rows['ip.*'].betx, tw.rows['ip.*'].betx, rtol=1e-7, atol=0)
    xo.assert_allclose(tw2.rows['ip.*'].bety, tw.rows['ip.*'].bety, rtol=1e-7, atol=0)
    xo.assert_allclose(tw2.rows['ip.*'].ax_chrom, tw.rows['ip.*'].ax_chrom, rtol=1e-5, atol=0)
    xo.assert_allclose(tw2.rows['ip.*'].dx_zeta, tw.rows['ip.*'].dx_zeta, rtol=2e-4, atol=1e-6)
    xo.assert_allclose(tw2.rows['ip.*'].dy_zeta, tw.rows['ip.*'].dy_zeta, rtol=2e-4, atol=1e-6)

    xo.assert_allclose(tw2.qs, tw.qs, rtol=1e-4, atol=0)
    xo.assert_allclose(tw2.ddqx, tw.ddqx, rtol=1e-3, atol=0)

@pytest.mark.parametrize('name, expected_name', [
    ('quad', 'quad'),
    ('quad:1', 'quad__1'),
    ('quad/1', 'quad__1'),
    ('quad:1/a', 'quad__1__a'),
])
def test_mad_writer_sequence_element_names(name, expected_name):
    line = xt.Line(elements={name: xt.Quadrupole(length=1., k1=0.2)})
    source = line.to_madx_sequence('seq')
    assert f'{expected_name}: quadrupole,' in source

    with Madx(stdout=False) as mad:
        mad.input(source)
        mad.beam(particle='proton', energy=7.)
        mad.use('seq')
        element = mad.sequence.seq.elements[expected_name]
        xo.assert_allclose(element.l, 1., rtol=0, atol=0)
        xo.assert_allclose(element.k1, 0.2, rtol=0, atol=0)


def test_mad_writer_bend():
    env = xt.Environment()
    line = env.new_line(components=[
        env.new('b0', 'Bend', length=1.0, angle=0.1,),
        env.new('b1', 'Bend', length=1.0, angle=0.1, k0=0.01),
        env.new('b2', 'RBend', length_straight=1.0, angle=0.1,),
        env.new('b3', 'RBend', length_straight=1.0, angle=0.1, k0=0.01),
        ])

    mad_src = line.to_madx_sequence('seq')

    env2 = xt.load(string=mad_src, format='madx')
    line2 = env2.lines['seq']

    for nn in ['b0', 'b1', 'b2', 'b3']:
        el1 = line[nn]
        el2 = line2[nn]
        assert el1.length == el2.length
        assert el1.angle == el2.angle
        assert el1.k0 == el2.k0


def test_mad_writer_rfmultipole_not_supported():
    line = xt.Line(elements={'rfm': xt.RFMultipole(knl=[1])},
                   element_names=['rfm'])

    with pytest.raises(NotImplementedError,
                       match='Conversion of xtrack RFMultipole to mad-x not supported'):
        line.to_madx_sequence('seq')


@pytest.mark.parametrize('sliced', [False, True])
def test_mad_writer_cavity_field_model_not_supported(sliced):
    line = xt.Line(elements={'rf': xt.Cavity(length=.3, frequency=1e9, voltage=1e6,
                    model='_phase-resolved', n_cells=2, counter_wave_amplitude=.4)})
    if sliced:
        line.slice_thick_elements([xt.Strategy(xt.Uniform(2, mode='thick'))])
    with pytest.raises(NotImplementedError, match='Conversion of Cavity model'):
        line.to_madx_sequence('seq')
