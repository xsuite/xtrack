import math
import numpy as np
from collections import OrderedDict
from pathlib import Path

import pytest
import xobjects as xo
from cpymad.madx import Madx

from xdeps.refs import CompactFormatter
import xtrack as xt
from xtrack import Strategy, Uniform
from xtrack.mad_parser.loader import CONSTANTS, MadxLoader, MADLoaderWarning
from xtrack.mad_parser.parse import MadxParser

test_data_folder = (Path(__file__).parent / '../test_data').absolute()


@pytest.mark.parametrize('prefix', [
    'const', 'const real', 'const int', 'real const', 'int const',
])
@pytest.mark.parametrize('uppercase', [False, True])
def test_const_declarations(prefix, uppercase):
    source = f"""
    base = 2;
    {prefix} fixed = base;
    {prefix} deferred := base;
    base = 3;
    q: quadrupole, l=1, k1:=fixed + deferred;
    seq: sequence, l=1;
        q, at=0.5;
    endsequence;
    """
    if uppercase:
        source = source.upper()
    env = xt.load(string=source, format='madx')

    assert env['fixed'] == 2
    assert env['deferred'] == 3
    assert env.seq['q'].k1 == 5
    env['base'] = 4
    assert env['fixed'] == 2
    assert env['deferred'] == 4
    assert env.seq['q'].k1 == 6
    # Qualifiers do not introduce immutable variables in Xsuite.
    env['fixed'] = 10
    assert env.seq['q'].k1 == 14


@pytest.mark.parametrize('prefix', [
    'const', 'const real', 'const int', 'real const', 'int const',
])
def test_const_deferred_literal(prefix):
    env = xt.load(string=f'{prefix} var := 1.0;', format='madx')
    assert env['var'] == 1.0


def test_const_type_names_and_comments():
    env = xt.load(string='''
        const real = 2;
        const int := real + 1;
        const real /* numeric type */ value := int + real;
        real /* numeric type */ const other := int + real;
    ''', format='madx')
    assert env['real'] == 2
    assert env['int'] == 3
    assert env['value'] == 5
    assert env['other'] == 5


@pytest.mark.parametrize('prefix', ['const nonsense', 'nonsense const'])
def test_const_unsupported_type(prefix):
    with pytest.raises(ValueError, match='Unsupported MAD-X scalar type'):
        xt.load(string=f'{prefix} var = 1;', format='madx')


def test_madx_constants_match_cpymad():
    mad_src = """
    dummy: marker;
    seq: sequence, l=1;
        dummy, at=0.5;
    endsequence;
    """

    native_env = xt.load(string=mad_src, format='madx')

    mad = Madx(stdout=False)
    mad.input(mad_src)
    mad.beam()
    mad.use('seq')
    cpymad_line = xt.Line.from_madx_sequence(
        mad.sequence.seq,
        deferred_expressions=True,
    )

    for name in CONSTANTS:
        xo.assert_allclose(
            native_env[name], cpymad_line.vars[name]._value, rtol=0, atol=0
        )


def test_simple_parser():
    sequence = """
    if (version>=50401){option,-rbarc;};  ! to be ignored

    third = 1 / 3;
    power = 3^4;
    hello := third * twopi;
    mb.l = 1;
    qd.l = 0.5;
    offset := 0.1;

    mb: sbend, l := mb.l, angle := hello;
    qf: quadrupole, l := 1, k1 := 1;
    qd: quadrupole, l := 1, k1 := -1;

    line: sequence, l = 12;
        ip1: marker, at = 0;
        qf1: qf, at := 1 + offset, from = ip1, slot_id = 1;
        mb1: mb, at := 2 + offset, from = ip1, slot_id = 2;
        qd1: qd, at := 3 + offset, from = ip1, slot_id = 3;
    endsequence;

    mb1, k0 := hello, polarity = +1;
    qf1, knl := {0, 0, 0, 0.01, 0};
    qd1, knl := {0, 0, 0, -0.01, 0};

    BEAM, PARTICLE = PROTON, ENERGY = 7.0;
    BEAM, SEQUENCE = LINE, PARTICLE = ELECTRON, GAMMA = 2.0;

    return;  ! should also be ignored
    """

    env = xt.Environment()
    env['twopi'] = 2 * math.pi
    parser = MadxParser(vars=env.vars, functions=env.functions)
    result = parser.parse_string(sequence)

    expected = {
        'elements': {
            'mb': {
                'angle': env.vars['hello'],
                'l': env.vars['mb.l'],
                'parent': 'sbend',
            },
            'qf': {
                'k1': 1.0,
                'l': 1.0,
                'parent': 'quadrupole',
            },
            'qd': {
                'k1': -1.0,
                'l': 1.0,
                'parent': 'quadrupole',
            },
        },
        'lines': {
            'line': {
                'l': 12.0,
                'parent': 'sequence',
                'elements': {
                    'ip1': {
                        'at': 0.0,
                        'parent': 'marker',
                    },
                    'qf1': {
                        'at': 1.0 + env.vars['offset'],
                        'from': 'ip1',
                        'parent': 'qf',
                        'slot_id': 1.0,
                    },
                    'mb1': {
                        'at': 2.0 + env.vars['offset'],
                        'from': 'ip1',
                        'parent': 'mb',
                        'slot_id': 2.0,
                    },
                    'qd1': {
                        'at': 3.0 + env.vars['offset'],
                        'from': 'ip1',
                        'parent': 'qd',
                        'slot_id': 3.0,
                    },
                },
            },
        },
        'parameters': {
            'mb1': {
                'k0': env.vars['hello'],
                'polarity': 1.0,
            },
            'qf1': {
                'knl': [0.0, 0.0, 0.0, 0.01, 0.0],
            },
            'qd1': {
                'knl': [0.0, 0.0, 0.0, -0.01, 0.0],
            },
        },
        'beams': [
            {
                'particle': 'proton',
                'energy': 7.0,
            },
            {
                'sequence': 'line',
                'particle': 'electron',
                'gamma': 2.0,
            },
        ],
    }

    def _order_madx_output(item):
        item['elements'] = OrderedDict(item['elements'])
        item['lines'] = OrderedDict(item['lines'])
        for line in item['lines'].values():
            line['elements'] = OrderedDict(line['elements'])
        item['beams'] = list(item['beams'])
        item['parameters'] = OrderedDict(item['parameters'])

    _order_madx_output(expected)
    _order_madx_output(result)

    assert expected == result


@pytest.mark.parametrize('option', [
    'option;',
    'option, -echo, -warn, info;',
    'OPTION, ECHO=0, WARN=0;',
    'option, -echo,\n        -warn;',
    'option, -echo, &\n        -warn;',
])
def test_ignore_option(option, tmp_path, capsys):
    path = tmp_path / 'options.madx'
    path.write_text(f'''
        before = 1;
        {option} after = 2;
        d: drift, l=before + after;
        seq: line=(d);
    ''')
    env = xt.load(path, format='madx')

    assert env['before'] == 1
    assert env['after'] == 2
    assert env.seq['d'].length == 3
    assert 'Ignoring statement:' in capsys.readouterr().out


def test_parse_linac4_beta0_sequence(capsys):
    sequence = """
    ! Minimal reproduction of the LINAC4 BETA0 initial-Twiss block pattern.

    LINAC.BETX0 = 0.451;
    LINAC.ALFX0 = -3.599;
    LINAC.BETY0 = 2.236;
    LINAC.ALFY0 = -10.419;

    LINAC.INITBETA0: BETA0,
      BETX := LINAC.BETX0,
      ALFX := LINAC.ALFX0,
      BETY := LINAC.BETY0,
      ALFY := LINAC.ALFY0;

    D1: DRIFT, L = 1.0;
    QF: QUADRUPOLE, L = 0.2, K1 = 0.1;
    D2: DRIFT, L = 1.0;

    LINAC4_MWE: SEQUENCE, REFER = ENTRY, L = 2.2;
      D1, AT = 0.0;
      QF, AT = 1.0;
      D2, AT = 1.2;
    ENDSEQUENCE;
    """

    env = xt.load(string=sequence, format='madx')
    line = env['linac4_mwe']
    assert line.element_names == ['d1', 'qf', 'd2']
    assert line.get_length() == 2.2
    tt = line.get_table()
    assert list(tt['name']) == ['d1', 'qf', 'd2', '_end_point']
    assert list(tt['s']) == [0.0, 1.0, 1.2, 2.2]
    assert 'Ignoring beta0 statement' in capsys.readouterr().out


@pytest.mark.filterwarnings('ignore::xtrack.mad_parser.loader.MADLoaderWarning')
def test_parse_beam_sets_particle_ref():
    sequence = """
    D1: DRIFT, L = 1.0;

    TESTSEQ: SEQUENCE, REFER = ENTRY, L = 1.0;
      D1, AT = 0.0;
    ENDSEQUENCE;

    BEAM, SEQUENCE = TESTSEQ, PARTICLE = PROTON, ENERGY = 7.0,
        BV = -1, BUNCHED = 1, NPART = 3, RADIATE = 1, SIGT = 0.1;
    """

    env = xt.load(string=sequence, format='madx')
    line = env['testseq']

    assert line.particle_ref.name == 'madx_beam_for_testseq'
    xo.assert_allclose(line.particle_ref.mass0, xt.PROTON_MASS_EV, rtol=0, atol=1e-12)
    xo.assert_allclose(line.particle_ref.q0, 1.0, rtol=0, atol=1e-12)
    xo.assert_allclose(line.particle_ref.energy0, 7.0e9, rtol=0, atol=1e-12)
    assert line.twiss_default.get('reverse', False) is False


@pytest.mark.parametrize(
    'beam_option,value,expected_p0c,expected_energy0,expected_beta0',
    [
        (
            'PC',
            7.0,
            7.0e9,
            (7.0e9**2 + xt.PROTON_MASS_EV**2) ** 0.5,
            7.0e9 / ((7.0e9**2 + xt.PROTON_MASS_EV**2) ** 0.5),
        ),
        (
            'GAMMA',
            2.0,
            xt.PROTON_MASS_EV * (2.0**2 - 1.0) ** 0.5,
            2.0 * xt.PROTON_MASS_EV,
            (1.0 - 1.0 / 2.0**2) ** 0.5,
        ),
        (
            'BETA',
            0.8,
            xt.PROTON_MASS_EV * 0.8 / (1.0 - 0.8**2) ** 0.5,
            xt.PROTON_MASS_EV / (1.0 - 0.8**2) ** 0.5,
            0.8,
        ),
    ],
)
def test_parse_beam_reference_kinematics(beam_option, value, expected_p0c, expected_energy0, expected_beta0):
    sequence = f"""
    D1: DRIFT, L = 1.0;

    TESTSEQ: SEQUENCE, REFER = ENTRY, L = 1.0;
      D1, AT = 0.0;
    ENDSEQUENCE;

    BEAM, SEQUENCE = TESTSEQ, PARTICLE = PROTON, {beam_option} = {value};
    """

    env = xt.load(string=sequence, format='madx')
    line = env['testseq']

    xo.assert_allclose(line.particle_ref.mass0, xt.PROTON_MASS_EV, rtol=0, atol=1e-12)
    xo.assert_allclose(line.particle_ref.q0, 1.0, rtol=0, atol=1e-12)
    xo.assert_allclose(float(line.particle_ref.p0c[0]), expected_p0c, rtol=0, atol=1e-6)
    xo.assert_allclose(float(line.particle_ref.energy0[0]), expected_energy0, rtol=0, atol=1e-6)
    xo.assert_allclose(float(line.particle_ref.beta0[0]), expected_beta0, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    'beam_option,var_name,var_value,expected_p0c,expected_energy0,expected_beta0',
    [
        (
            'ENERGY',
            'e0',
            7.0,
            (7.0e9**2 - xt.PROTON_MASS_EV**2) ** 0.5,
            7.0e9,
            ( (7.0e9**2 - xt.PROTON_MASS_EV**2) ** 0.5 ) / 7.0e9,
        ),
        (
            'PC',
            'p0',
            7.0,
            7.0e9,
            (7.0e9**2 + xt.PROTON_MASS_EV**2) ** 0.5,
            7.0e9 / ((7.0e9**2 + xt.PROTON_MASS_EV**2) ** 0.5),
        ),
        (
            'GAMMA',
            'g0',
            2.0,
            xt.PROTON_MASS_EV * (2.0**2 - 1.0) ** 0.5,
            2.0 * xt.PROTON_MASS_EV,
            (1.0 - 1.0 / 2.0**2) ** 0.5,
        ),
        (
            'BETA',
            'b0',
            0.8,
            xt.PROTON_MASS_EV * 0.8 / (1.0 - 0.8**2) ** 0.5,
            xt.PROTON_MASS_EV / (1.0 - 0.8**2) ** 0.5,
            0.8,
        ),
    ],
)
def test_parse_beam_variable_kinematics(beam_option, var_name, var_value,
                                        expected_p0c, expected_energy0, expected_beta0):
    sequence = f"""
    {var_name} := {var_value};

    D1: DRIFT, L = 1.0;

    TESTSEQ: SEQUENCE, REFER = ENTRY, L = 1.0;
      D1, AT = 0.0;
    ENDSEQUENCE;

    BEAM, SEQUENCE = TESTSEQ, PARTICLE = PROTON, {beam_option} = {var_name};
    """

    env = xt.load(string=sequence, format='madx')
    line = env['testseq']

    assert line.particle_ref.name == 'madx_beam_for_testseq'
    xo.assert_allclose(line.particle_ref.mass0, xt.PROTON_MASS_EV, rtol=0, atol=1e-12)
    xo.assert_allclose(line.particle_ref.q0, 1.0, rtol=0, atol=1e-12)
    xo.assert_allclose(float(line.particle_ref.p0c[0]), expected_p0c, rtol=0, atol=1e-6)
    xo.assert_allclose(float(line.particle_ref.energy0[0]), expected_energy0, rtol=0, atol=1e-6)
    xo.assert_allclose(float(line.particle_ref.beta0[0]), expected_beta0, rtol=0, atol=1e-12)


def test_parse_beam_energy_variable_is_live():
    sequence = """
    e0 := 7.0;

    D1: DRIFT, L = 1.0;

    TESTSEQ: SEQUENCE, REFER = ENTRY, L = 1.0;
      D1, AT = 0.0;
    ENDSEQUENCE;

    BEAM, SEQUENCE = TESTSEQ, PARTICLE = PROTON, ENERGY = e0;
    """

    env = xt.load(string=sequence, format='madx')
    line = env['testseq']

    expected_p0c = (7.0e9**2 - xt.PROTON_MASS_EV**2) ** 0.5
    xo.assert_allclose(float(line.particle_ref.energy0[0]), 7.0e9, rtol=0, atol=1e-6)
    xo.assert_allclose(float(line.particle_ref.p0c[0]), expected_p0c, rtol=0, atol=1e-6)

    env['e0'] = 8.0
    expected_p0c = (8.0e9**2 - xt.PROTON_MASS_EV**2) ** 0.5
    xo.assert_allclose(float(line.particle_ref.energy0[0]), 8.0e9, rtol=0, atol=1e-6)
    xo.assert_allclose(float(line.particle_ref.p0c[0]), expected_p0c, rtol=0, atol=1e-6)


def test_parse_multiple_beams_for_different_lines():
    sequence = """
    D1: DRIFT, L = 1.0;

    LINEA: SEQUENCE, REFER = ENTRY, L = 1.0;
      D1, AT = 0.0;
    ENDSEQUENCE;

    LINEB: SEQUENCE, REFER = ENTRY, L = 1.0;
      D1, AT = 0.0;
    ENDSEQUENCE;

    BEAM, SEQUENCE = LINEA, PARTICLE = PROTON, ENERGY = 7.0;
    BEAM, SEQUENCE = LINEB, PARTICLE = ELECTRON, ENERGY = 1.0;
    """

    env = xt.load(string=sequence, format='madx')
    line_a = env['linea']
    line_b = env['lineb']

    assert line_a.particle_ref.name == 'madx_beam_for_linea'
    assert line_b.particle_ref.name == 'madx_beam_for_lineb'
    xo.assert_allclose(line_a.particle_ref.mass0, xt.PROTON_MASS_EV, rtol=0, atol=1e-12)
    xo.assert_allclose(line_a.particle_ref.q0, 1.0, rtol=0, atol=1e-12)
    xo.assert_allclose(line_b.particle_ref.mass0, xt.ELECTRON_MASS_EV, rtol=0, atol=1e-12)
    xo.assert_allclose(line_b.particle_ref.q0, -1.0, rtol=0, atol=1e-12)


def test_parse_beam_without_sequence_uses_global_name():
    sequence = """
    BEAM, PARTICLE = PROTON, ENERGY = 7.0;
    """

    env = xt.load(string=sequence, format='madx')

    assert env._particle_ref == 'madx_beam'
    xo.assert_allclose(env.particles['madx_beam'].mass0, xt.PROTON_MASS_EV, rtol=0, atol=1e-12)
    xo.assert_allclose(env.particles['madx_beam'].q0, 1.0, rtol=0, atol=1e-12)
    xo.assert_allclose(float(env.particles['madx_beam'].energy0[0]), 7.0e9, rtol=0, atol=1e-6)


def test_parse_beam_brho_variable():
    sequence = """
    br0 := 3.0;

    D1: DRIFT, L = 1.0;

    TESTSEQ: SEQUENCE, REFER = ENTRY, L = 1.0;
      D1, AT = 0.0;
    ENDSEQUENCE;

    BEAM, SEQUENCE = TESTSEQ, PARTICLE = PROTON, BRHO = br0;
    """

    env = xt.load(string=sequence, format='madx')
    line = env['testseq']

    expected_p0c = 3.0 * 299792458.0
    expected_energy0 = (expected_p0c**2 + xt.PROTON_MASS_EV**2) ** 0.5
    expected_beta0 = expected_p0c / expected_energy0

    assert line.particle_ref.name == 'madx_beam_for_testseq'
    xo.assert_allclose(line.particle_ref.mass0, xt.PROTON_MASS_EV, rtol=0, atol=1e-12)
    xo.assert_allclose(line.particle_ref.q0, 1.0, rtol=0, atol=1e-12)
    xo.assert_allclose(float(line.particle_ref.p0c[0]), expected_p0c, rtol=0, atol=1e-6)
    xo.assert_allclose(float(line.particle_ref.energy0[0]), expected_energy0, rtol=0, atol=1e-6)
    xo.assert_allclose(float(line.particle_ref.beta0[0]), expected_beta0, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    'particle_name,expected_q0,expected_mass0,extra',
    [
        ('POSITRON', 1.0, xt.ELECTRON_MASS_EV, ''),
        ('electron', -1.0, xt.ELECTRON_MASS_EV, ''),
        ('Proton', 1.0, xt.PROTON_MASS_EV, ''),
        ('antiproton', -1.0, xt.PROTON_MASS_EV, ''),
        ('POSMUON', 1.0, xt.particles.masses.MUON_MASS_EV, ''),
        ('negmuon', -1.0, xt.particles.masses.MUON_MASS_EV, ''),
        ('Ion', 2.0, 1.0e9, ', MASS = 1.0, CHARGE = 2'),
    ],
)
def test_parse_beam_particle_aliases(particle_name, expected_q0, expected_mass0, extra):
    sequence = f"""
    D1: DRIFT, L = 1.0;

    TESTSEQ: SEQUENCE, REFER = ENTRY, L = 1.0;
      D1, AT = 0.0;
    ENDSEQUENCE;

    BEAM, SEQUENCE = TESTSEQ, PARTICLE = {particle_name}, ENERGY = 7.0{extra};
    """

    env = xt.load(string=sequence, format='madx')
    line = env['testseq']

    xo.assert_allclose(line.particle_ref.q0, expected_q0, rtol=0, atol=1e-12)
    xo.assert_allclose(line.particle_ref.mass0, expected_mass0, rtol=0, atol=1e-12)
    xo.assert_allclose(float(line.particle_ref.energy0[0]), 7.0e9, rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    'input,value,expr',
    [
        ('a := 42;', 42, None),
        ('c := 3; d := 4; a := c^d;', 81, 'c ** d'),
        ('c := 3; d := 4; a = c^d;', 81, None),
    ]
)
def test_parse_simple_expression(input, value, expr):
    env = xt.load(string=input, format='madx')
    assert env['a'] == value

    if expr is not None:
        formatter = CompactFormatter(None)
        assert env.get_expr('a')._formatted(formatter) == expr
    else:
        assert env.get_expr('a') is None
        env['c'] = 8
        assert env['a'] == value


@pytest.fixture(scope='module')
def example_sequence(temp_context_default_mod):
    sequence = """
    ll = 36;

    vk: vkicker, l=2, kick=3, tilt=-1;
    hk: hkicker, l=1, kick=6, tilt=-2;
    ki: kicker, l=2, vkick=3, hkick=4, tilt=1;
    tk: tkicker, l=1, vkick=3, hkick=4, tilt=2;
    in: instrument, l=2;
    mo: monitor, l=1;
    pl: placeholder, l=1;
    sb: sbend, l=2, angle=2, tilt=-2, k0=3, k1=1, k2=2, e1=2, e2=1, fint=3, fintx=2, hgap=1, h1=3, h2=2;
    rb: rbend, l=1.5, angle=2, tilt=-2, k0=3, k1=1, k2=2, e1=2, e2=1, fint=3, fintx=2, hgap=1, h1=3, h2=2;
    qu: quadrupole, l=2, k1=3, k1s=4, tilt=2;  ! ignore thick and ktap
    se: sextupole, L=1, K2=2, K2S=3, TILT=2;  ! ignore ktap
    oc: octupole, L=2, K3=3, K3S=2, TILT=2;
    ma: marker;
    rf: rfcavity, L=2, VOLT=1, LAG=2, FREQ=3, NO_CAVITY_TOTALPATH;  ! ignore N_BESSEL
    mu: multipole, LRAD=1, TILT=2, KNL={3, 4, 5, 6}, KSL={1, 2, 3, 4};
    so: solenoid, l=2, ks=3;  ! ignore ksi

    rb_stage1: rbend, l=1;
    rb_stage2: rb_stage1, angle=2;

    ! Not yet implemented
    ! co: collimator, l=2, apertype=ellipse, aperture={0.01,0.005}, aper_offset={x,y}, aper_tol={corner_r,inner_x,inner_y};

    line: sequence, l = ll;
        vk1: vk, at = 1;
        hk1: hk, at = 3;
        ki1: ki, at = 5;
        tk1: tk, at = 7;
        in1: in, at = 9;
        mo1: mo, at = 11;
        pl1: pl, at = 13;
        sb1: sb, at = 15;
        rb1: rb, at = 17;
        qu1: qu, at = 19;
        se1: se, at = 21;
        oc1: oc, at = 23;
        ma1: ma, at = 25;
        rf1: rf, at = 27;
        mu1: mu, at = 29;
        so1: so, at = 31;

        rx1: rb_stage2, at = 33;
        rx2: rb_stage2, at = 35;
    endsequence;
    
    ! exactly the same as above, but to be parsed in reverse order
    line_reversed: sequence, l = ll;
        vk1: vk, at = 1;
        hk1: hk, at = 3;
        ki1: ki, at = 5;
        tk1: tk, at = 7;
        in1: in, at = 9;
        mo1: mo, at = 11;
        pl1: pl, at = 13;
        sb1: sb, at = 15;
        rb1: rb, at = 17;
        qu1: qu, at = 19;
        se1: se, at = 21;
        oc1: oc, at = 23;
        ma1: ma, at = 25;
        rf1: rf, at = 27;
        mu1: mu, at = 29;
        so1: so, at = 31;

        rx1: rb_stage2, at = 33;

    endsequence;

    rx2, angle = 1.5;
    """

    env = xt.load(string=sequence, reverse_lines=['line_reversed'], format='madx')

    def make_positions(line):
        tt = line.get_table()
        diffs = np.diff(tt['s'], append=tt['s', '_end_point'])
        s_centre = tt['s'] + 0.5 * diffs
        return dict(zip(tt['name'], s_centre))

    positions = make_positions(env['line'])
    positions_reversed = make_positions(env['line_reversed'])

    return env, positions, positions_reversed


def test_parsed_lines(example_sequence):
    env, _, _ = example_sequence
    assert env['line'].name == 'line'
    assert env['line_reversed'].name == 'line_reversed'


def test_vkick(example_sequence):
    env, positions, _ = example_sequence
    vk1 = env['vk1/line']
    xo.assert_allclose(positions['vk1/line'], 1, atol=1e-14)
    assert isinstance(vk1, xt.Multipole)
    assert vk1.length == 2
    assert vk1.knl[0] == 0
    assert vk1.ksl[0] == 3
    xo.assert_allclose(vk1.rot_s_rad, -1, atol=1e-14)


def test_hkick(example_sequence):
    env, positions, _ = example_sequence
    hk1 = env['hk1/line']
    xo.assert_allclose(positions['hk1/line'], 3, atol=1e-14)
    assert isinstance(hk1, xt.Multipole)
    assert hk1.length == 1
    assert hk1.knl[0] == -6
    assert hk1.ksl[0] == 0
    assert hk1.rot_s_rad == -2


def test_kick(example_sequence):
    env, positions, _ = example_sequence
    ki1 = env['ki1/line']
    xo.assert_allclose(positions['ki1/line'], 5, atol=1e-14)
    assert isinstance(ki1, xt.Multipole)
    assert ki1.length == 2
    assert ki1.knl[0] == -4
    assert ki1.ksl[0] == 3
    xo.assert_allclose(ki1.rot_s_rad, 1, atol=1e-14)


def test_tkick(example_sequence):
    env, positions, _ = example_sequence
    tk1 = env['tk1/line']
    xo.assert_allclose(positions['tk1/line'], 7, atol=1e-14)
    assert isinstance(tk1, xt.Multipole)
    assert tk1.length == 1
    assert tk1.knl[0] == -4
    assert tk1.ksl[0] == 3
    assert tk1.rot_s_rad == 2


def test_instrument(example_sequence):
    env, positions, _ = example_sequence
    in1 = env['in1/line']
    xo.assert_allclose(positions['in1/line'], 9, atol=1e-14)
    assert isinstance(in1, xt.Device)
    assert in1.length == 2


def test_monitor(example_sequence):
    env, positions, _ = example_sequence
    mo1 = env['mo1/line']
    xo.assert_allclose(positions['mo1/line'], 11, atol=1e-14)
    assert isinstance(mo1, xt.Device)
    assert mo1.length == 1


def test_placeholder(example_sequence):
    env, positions, _ = example_sequence
    pl1 = env['pl1/line']
    xo.assert_allclose(positions['pl1/line'], 13, atol=1e-14)
    assert isinstance(pl1, xt.Device)
    assert pl1.length == 1


def test_dipedge_fint():
    env = xt.load(string="""
        fringe = 0.4;
        de: dipedge, h=0.1, e1=0.05, hgap=0.03, fint=0.6;
        de_var: de, fint:=fringe;
        de_zero: de, fint=0;
    """, format='madx')

    assert env['de'].fint == 0.6
    assert env['de_zero'].fint == 0
    assert env['de_var'].fint == 0.4
    env['fringe'] = 0.2
    assert env['de_var'].fint == 0.2


def test_sbend(example_sequence):
    env, positions, _ = example_sequence
    # sb: sbend, l=2, angle=2, tilt=-2, k0=3, k1=1, k2=2, e1=2, e2=1,
    #   fint=3, fintx=2, hgap=1;  ! thick, ktap, h1, h2 we ignore
    sb1 = env['sb1/line']
    xo.assert_allclose(positions['sb1/line'], 15, atol=1e-14)
    assert isinstance(sb1, xt.Bend)
    assert sb1.length == 2
    assert sb1.k0 == 3
    assert sb1.h == 2 / 2  # angle / l
    assert sb1.k1 == 1
    assert sb1.k2 == 2.
    assert sb1.knl[0] == 0
    assert sb1.knl[1] == 0
    assert sb1.knl[2] == 0
    assert sb1.ksl[0] == 0
    assert sb1.ksl[1] == 0
    assert sb1.edge_entry_angle == 2
    assert sb1.edge_exit_angle == 1
    assert sb1.edge_entry_fint == 3
    assert sb1.edge_exit_fint == 2
    assert sb1.edge_entry_hgap == 1
    assert sb1.edge_exit_hgap == 1


def test_rbend(example_sequence):
    env, positions, _ = example_sequence
    # rb: rbend, l=2, angle=1.5, tilt=-2, k0=3, k1=1, k2=2 e1=2, e2=1,
    #   fint=3, fintx=2, hgap=1, h1=3, h2=2;  ! ditto
    rb1 = env['rb1/line']
    xo.assert_allclose(positions['rb1/line'], 17, atol=1e-14)
    assert isinstance(rb1, xt.RBend)

    angle = 2
    l = 1.5
    R = 0.5 * l / math.sin(0.5 * angle)
    l_curv = R * angle
    h = 1 / R

    assert rb1.length == l_curv
    assert rb1.k0 == 3
    assert rb1.h == h
    assert rb1.k1 == 1
    assert rb1.k2 == 2.
    assert rb1.knl[0] == 0
    assert rb1.knl[1] == 0
    assert rb1.knl[2] == 0
    assert rb1.ksl[0] == 0
    assert rb1.ksl[1] == 0
    assert rb1.edge_entry_angle == 2
    assert rb1.edge_exit_angle == 1
    assert rb1.edge_entry_fint == 3
    assert rb1.edge_exit_fint == 2
    assert rb1.edge_entry_hgap == 1
    assert rb1.edge_exit_hgap == 1

def test_rbend_two_step(example_sequence):
    env, positions, _ = example_sequence
    rb1 = env['rx1/line']
    xo.assert_allclose(positions['rx1/line'], 33, atol=1e-14)
    assert isinstance(rb1, xt.RBend)

    angle = 2
    l = 1
    R = 0.5 * l / math.sin(0.5 * angle)
    l_curv = R * angle
    h = 1 / R

    assert rb1.length == l_curv
    assert rb1.h == h
    assert rb1.edge_entry_angle == 0
    assert rb1.edge_exit_angle == 0
    assert rb1._k0 == h

def test_rbend_set_params_after_lattice(example_sequence):
    env, positions, _ = example_sequence
    rb1 = env['rx2']
    # When changing the angle the position of the center does not move
    xo.assert_allclose(positions['rx2'], 35, atol=1e-12)
    assert isinstance(rb1, xt.RBend)

    angle = 1.5
    l = 1
    R = 0.5 * l / math.sin(0.5 * angle)
    l_curv = R * angle
    h = 1 / R

    assert rb1.length == l_curv
    assert rb1.h == h
    assert rb1.edge_entry_angle == 0
    assert rb1.edge_exit_angle == 0
    assert rb1._k0 == h


def test_quadrupole(example_sequence):
    env, positions, _ = example_sequence
    # qu: quadrupole, l=2, k1=3, k1s=4, tilt=2;  ! ignore thick and ktap
    qu1 = env['qu1/line']
    xo.assert_allclose(positions['qu1/line'], 19, atol=1e-14)
    assert isinstance(qu1, xt.Quadrupole)
    assert qu1.length == 2
    assert qu1.k1 == 3
    assert qu1.k1s == 4
    assert qu1.rot_s_rad == 2


def test_sextupole(example_sequence):
    env, positions, _ = example_sequence
    # se: sextupole, L=1, K2=2, K2S=3, TILT=2;  ! ignore ktap
    se1 = env['se1/line']
    xo.assert_allclose(positions['se1/line'], 21, atol=1e-14)
    assert isinstance(se1, xt.Sextupole)
    assert se1.length == 1
    assert se1.k2 == 2
    assert se1.k2s == 3
    assert se1.rot_s_rad == 2


def test_octupole(example_sequence):
    env, positions, _ = example_sequence
    # oc: octupole, L=2, K3=3, K3S=2, TILT=2;
    oc1 = env['oc1/line']
    xo.assert_allclose(positions['oc1/line'], 23, atol=1e-14)
    assert isinstance(oc1, xt.Octupole)
    assert oc1.length == 2
    assert oc1.k3 == 3
    assert oc1.k3s == 2
    assert oc1.rot_s_rad == 2


def test_marker(example_sequence):
    env, positions, _ = example_sequence
    # ma: marker;
    ma1 = env['ma1']
    xo.assert_allclose(positions['ma1'], 25, atol=1e-14)
    assert isinstance(ma1, xt.Marker)


def test_rfcavity(example_sequence):
    env, positions, _ = example_sequence
    # rf: rfcavity, L=2, VOLT=1, LAG=2, FREQ=3;  ! ignore N_BESSEL, NO_CAVITY_TOTALPATH
    rf1 = env['rf1/line']
    xo.assert_allclose(positions['rf1/line'], 27, atol=1e-14)
    assert isinstance(rf1, xt.Cavity)
    assert rf1.voltage == 1e6
    assert rf1.lag == 0
    xo.assert_allclose(rf1.phase, 4 * math.pi, rtol=0, atol=1e-12)
    assert rf1.frequency == 3e6


def test_multipole(example_sequence):
    env, positions, _ = example_sequence
    # mu: multipole, LRAD=1, TILT=2, KNL={3, 4, 5}, KSL={1, 2, 3};
    mu1 = env['mu1/line']
    xo.assert_allclose(positions['mu1/line'], 29, atol=1e-14)
    assert isinstance(mu1, xt.Multipole)
    assert mu1.length == 1
    assert mu1.knl[0] == 3
    assert mu1.knl[1] == 4
    assert mu1.knl[2] == 5
    assert mu1.knl[3] == 6
    assert mu1.ksl[0] == 1
    assert mu1.ksl[1] == 2
    assert mu1.ksl[2] == 3
    assert mu1.ksl[3] == 4
    assert mu1.rot_s_rad == 2


def test_solenoid(example_sequence):
    env, positions, _ = example_sequence
    # so: solenoid, l=2, ks=3;  ! ignore ksi
    so1 = env['so1/line']
    xo.assert_allclose(positions['so1/line'], 31, atol=1e-14)
    assert isinstance(so1, xt.UniformSolenoid)
    assert so1.length == 2
    assert so1.ks == 3


def test_reversed_vkick(example_sequence):
    env, _, positions_reversed = example_sequence
    ivk1 = env['vk1/line_reversed']
    xo.assert_allclose(positions_reversed['vk1/line_reversed'], 36 - 1, atol=1e-14)
    assert isinstance(ivk1, xt.Multipole)
    assert ivk1.length == 2
    assert ivk1.knl[0] == 0
    assert ivk1.ksl[0] == -3
    xo.assert_allclose(ivk1.rot_s_rad,  1, atol=1e-14)


def test_reversed_hkick(example_sequence):
    env, _, positions_reversed = example_sequence
    hk1 = env['hk1/line_reversed']
    xo.assert_allclose(positions_reversed['hk1/line_reversed'], 36 - 3, atol=1e-14)
    assert isinstance(hk1, xt.Multipole)
    assert hk1.length == 1
    assert hk1.knl[0] == -6
    assert hk1.ksl[0] == 0
    assert hk1.rot_s_rad == 2


def test_reversed_kick(example_sequence):
    env, _, positions_reversed = example_sequence
    ki1 = env['ki1/line_reversed']
    xo.assert_allclose(positions_reversed['ki1/line_reversed'], 36 - 5, atol=1e-14)
    assert isinstance(ki1, xt.Multipole)
    assert ki1.length == 2
    assert ki1.knl[0] == -4
    assert ki1.ksl[0] == -3
    xo.assert_allclose(ki1.rot_s_rad, -1, atol=1e-14)


def test_reversed_tkick(example_sequence):
    env, _, positions_reversed = example_sequence
    tk1 = env['tk1/line_reversed']
    xo.assert_allclose(positions_reversed['tk1/line_reversed'], 36 - 7, atol=1e-14)
    assert isinstance(tk1, xt.Multipole)
    assert tk1.length == 1
    assert tk1.knl[0] == -4
    assert tk1.ksl[0] == -3
    assert tk1.rot_s_rad == -2


def test_reversed_instrument(example_sequence):
    env, _, positions_reversed = example_sequence
    in1 = env['in1/line_reversed']
    xo.assert_allclose(positions_reversed['in1/line_reversed'], 36 - 9, atol=1e-14)
    assert isinstance(in1, xt.Device)
    assert in1.length == 2


def test_reversed_monitor(example_sequence):
    env, _, positions_reversed = example_sequence
    mo1 = env['mo1/line_reversed']
    xo.assert_allclose(positions_reversed['mo1/line_reversed'], 36 - 11, atol=1e-14)
    assert isinstance(mo1, xt.Device)
    assert mo1.length == 1


def test_reversed_placeholder(example_sequence):
    env, _, positions_reversed = example_sequence
    pl1 = env['pl1/line_reversed']
    xo.assert_allclose(positions_reversed['pl1/line_reversed'], 36 - 13, atol=1e-14)
    assert isinstance(pl1, xt.Device)
    assert pl1.length == 1


def test_reversed_sbend(example_sequence):
    env, _, positions_reversed = example_sequence
    # sb: sbend, l=2, angle=2, tilt=-2, k0=3, k1=1, k2=2, k1s=3, e1=2, e2=1,
    #   fint=3, fintx=2, hgap=1;  ! thick, ktap, h1, h2 we ignore
    sb1 = env['sb1/line_reversed']
    xo.assert_allclose(positions_reversed['sb1/line_reversed'], 36 - 15, atol=1e-14)
    assert isinstance(sb1, xt.Bend)
    assert sb1.length == 2
    assert sb1.k0 == 3
    assert sb1.h == 2 / 2  # angle / l
    assert sb1.k1 == -1
    assert sb1.k2 == 2.
    assert sb1.knl[0] == 0
    assert sb1.knl[1] == 0
    assert sb1.knl[2] == 0
    assert sb1.ksl[0] == 0
    assert sb1.ksl[1] == 0
    assert sb1.edge_entry_angle == 1
    assert sb1.edge_exit_angle == 2
    assert sb1.edge_entry_fint == 2
    assert sb1.edge_exit_fint == 3
    assert sb1.edge_entry_hgap == 1
    assert sb1.edge_exit_hgap == 1


def test_reversed_rbend(example_sequence):
    env, _, positions_reversed = example_sequence    # rb: rbend, l=2, angle=1.5, tilt=-2, k0=3, k1=1, k2=2, e1=2, e2=1,
    #   fint=3, fintx=2, hgap=1, h1=3, h2=2;  ! ditto
    rb1 = env['rb1/line_reversed']
    xo.assert_allclose(positions_reversed['rb1/line_reversed'], 36 - 17, atol=1e-14)
    assert isinstance(rb1, xt.RBend)

    angle = 2
    l = 1.5
    R = 0.5 * l / math.sin(0.5 * angle)
    l_curv = R * angle
    h = 1 / R

    assert rb1.length == l_curv
    assert rb1.k0 == 3
    assert rb1.h == h
    assert rb1.k1 == -1
    assert rb1.k2 == 2.
    assert rb1.knl[0] == 0
    assert rb1.knl[1] == 0
    assert rb1.knl[2] == 0
    assert rb1.ksl[0] == 0
    assert rb1.ksl[1] == 0
    assert rb1.edge_entry_angle == 1
    assert rb1.edge_exit_angle == 2
    assert rb1.edge_entry_fint == 2
    assert rb1.edge_exit_fint == 3
    assert rb1.edge_entry_hgap == 1
    assert rb1.edge_exit_hgap == 1


def test_reversed_quadrupole(example_sequence):
    env, _, positions_reversed = example_sequence
    # qu: quadrupole, l=2, k1=3, k1s=4, tilt=2;  ! ignore thick and ktap
    qu1 = env['qu1/line_reversed']
    xo.assert_allclose(positions_reversed['qu1/line_reversed'], 36 - 19, atol=1e-14)
    assert isinstance(qu1, xt.Quadrupole)
    assert qu1.length == 2
    assert qu1.k1 == -3
    assert qu1.k1s == 4
    assert qu1.rot_s_rad == -2


def test_reversed_sextupole(example_sequence):
    env, _, positions_reversed = example_sequence
    # se: sextupole, L=1, K2=2, K2S=3, TILT=2;  ! ignore ktap
    se1 = env['se1/line_reversed']
    xo.assert_allclose(positions_reversed['se1/line_reversed'], 36 - 21, atol=1e-14)
    assert isinstance(se1, xt.Sextupole)
    assert se1.length == 1
    assert se1.k2 == 2
    assert se1.k2s == -3
    assert se1.rot_s_rad == -2


def test_reversed_octupole(example_sequence):
    env, _, positions_reversed = example_sequence
    # oc: octupole, L=2, K3=3, K3S=2, TILT=2;
    oc1 = env['oc1/line_reversed']
    xo.assert_allclose(positions_reversed['oc1/line_reversed'], 36 - 23, atol=1e-14)
    assert isinstance(oc1, xt.Octupole)
    assert oc1.length == 2
    assert oc1.k3 == -3
    assert oc1.k3s == 2
    assert oc1.rot_s_rad == -2


def test_reversed_marker(example_sequence):
    env, _, positions_reversed = example_sequence    # ma: marker;
    ma1 = env['ma1']
    xo.assert_allclose(positions_reversed['ma1'], 36 - 25, atol=1e-14)
    assert isinstance(ma1, xt.Marker)


def test_reversed_rfcavity(example_sequence):
    env, _, positions_reversed = example_sequence    # ma: marker;    # rf: rfcavity, L=2, VOLT=1, LAG=2, FREQ=3;  ! ignore N_BESSEL, NO_CAVITY_TOTALPATH
    rf1 = env['rf1/line_reversed']
    xo.assert_allclose(positions_reversed['rf1/line_reversed'], 36 - 27, atol=1e-14)
    assert isinstance(rf1, xt.Cavity)
    assert rf1.voltage == 1e6
    assert rf1.lag == 0
    xo.assert_allclose(rf1.phase, math.pi - 4 * math.pi, rtol=0, atol=1e-12)
    assert rf1.frequency == 3e6


def test_reversed_multipole(example_sequence):
    env, _, positions_reversed = example_sequence
    # mu: multipole, LRAD=1, TILT=2, KNL={3, 4, 5}, KSL={1, 2, 3};
    mu1 = env['mu1/line_reversed']
    xo.assert_allclose(positions_reversed['mu1/line_reversed'], 36 - 29, atol=1e-14)
    assert isinstance(mu1, xt.Multipole)
    assert mu1.length == 1
    assert mu1.knl[0] == 3
    assert mu1.knl[1] == -4
    assert mu1.knl[2] == 5
    assert mu1.knl[3] == -6
    assert mu1.ksl[0] == -1
    assert mu1.ksl[1] == 2
    assert mu1.ksl[2] == -3
    assert mu1.ksl[3] == 4
    assert mu1.rot_s_rad == -2


def test_reversed_solenoid(example_sequence):
    env, _, positions_reversed = example_sequence
    # so: solenoid, l=2, ks=3;  ! ignore ksi
    so1 = env['so1/line_reversed']
    xo.assert_allclose(positions_reversed['so1/line_reversed'], 36 - 31, atol=1e-14)
    assert isinstance(so1, xt.UniformSolenoid)
    assert so1.length == 2
    assert so1.ks == -3


def test_load_b2_with_bv_minus_one(sandbox_cwd):
    test_data_folder_str = str(test_data_folder)

    mad = Madx(stdout=False)
    mad.call(test_data_folder_str + '/hllhc15_thick/lhc.seq')
    mad.call(test_data_folder_str + '/hllhc15_thick/hllhc_sequence.madx')
    mad.input('beam, sequence=lhcb1, particle=proton, energy=7000;')
    mad.use('lhcb1')
    mad.input('beam, sequence=lhcb2, particle=proton, energy=7000, bv=-1;')
    mad.use('lhcb2')
    mad.call(test_data_folder_str + '/hllhc15_thick/opt_round_150_1500.madx')
    mad.twiss()

    mad.globals['vrf400'] = 16  # Check voltage expressions
    mad.globals['lagrf400.b2'] = 0.02  # Check lag expressions
    mad.globals['on_x1'] = 100  # Check kicker expressions
    mad.globals['on_sep2'] = 2  # Check kicker expressions
    mad.globals['on_x5'] = 123  # Check kicker expressions
    mad.globals['kqtf.b2'] = 1e-5  # Check quad expressions
    mad.globals['ksf.b2'] = 1e-3  # Check sext expressions
    mad.globals['kqs.l3b2'] = 1e-4  # Check skew expressions
    mad.globals['kss.a45b2'] = 1e-4  # Check skew sext expressions
    mad.globals['kof.a34b2'] = 3  # Check oct expressions
    mad.globals['on_crab1'] = -190  # Check cavity expressions
    mad.globals['on_crab5'] = -130  # Check cavity expressions
    mad.globals['on_sol_atlas'] = 1  # Check solenoid expressions
    mad.globals['kcdx3.r1'] = 1e-4  # Check thin decapole expressions
    mad.globals['kcdsx3.r1'] = 1e-4  # Check thin skew decapole expressions
    mad.globals['kctx3.l1'] = 1e-5  # Check thin dodecapole expressions
    mad.globals['kctsx3.r1'] = 1e-5  # Check thin skew dodecapole expressions

    tmp_seq_path = str(sandbox_cwd / 'sequence.seq')
    mad.input('set, format=".20g";')
    mad.save(file=tmp_seq_path)

    line2_ref = xt.Line.from_madx_sequence(
        sequence=mad.sequence.lhcb2,
        allow_thick=True,
        deferred_expressions=True,
        replace_in_expr={'bv_aux': 'bvaux_b2'},
    )
    line2_ref.particle_ref = xt.Particles(mass0=xt.PROTON_MASS_EV, p0c=7000e9)

    env = xt.load(tmp_seq_path, reverse_lines=['lhcb2'])
    line2 = env['lhcb2']

    # Remove apertures, they are not supported in the cpymadloader
    line2.element_names = [
        name for name in line2.element_names
        if not isinstance(line2[name], xt.LimitRectEllipse)
    ]

    # Bend done

    # Quadrupole
    xo.assert_allclose(line2_ref['mq.27l2.b2'].k1, line2['mq.27l2.b2'].k1, rtol=0, atol=1e-12)
    xo.assert_allclose(line2_ref['mqs.27l3.b2'].k1s, line2['mqs.27l3.b2'].k1s, rtol=0, atol=1e-12)

    tt2 = line2_ref.get_table()
    tt4 = line2.get_table()

    tt2nodr = tt2.rows[tt2.element_type != 'Drift']
    tt4nodr = tt4.rows[tt4.element_type != 'Drift']

    # Check s
    l2names = list(tt2nodr.name)
    l4names = list(tt4nodr.name)

    l2names.remove('lhcb2$start')
    l2names.remove('lhcb2$end')

    assert l2names == [nn[:-len('/lhcb2')] if nn.endswith('/lhcb2') else nn for nn in l4names]

    # The tolerance is higher than usual, due to the difference in handling
    # rbend lengths between MAD-X and Xtrack (RBends' straight length is
    # the invariant in Xtrack when changing the angle, which is not the case
    # for MAD-X with `rbarc` == False).
    xo.assert_allclose(tt2nodr.rows[l2names].s, tt4nodr.rows[l4names].s, rtol=0, atol=1.5e-6)

    for nn in l4names:
        if nn == '_end_point':
            continue
        nn_straight = nn[:-len('/lhcb2')] if nn.endswith('/lhcb2') else nn
        e2 = line2_ref[nn_straight]
        e4 = line2[nn]
        d2 = e2.to_dict()
        d4 = e4.to_dict()
        is_rbend = isinstance(e4, xt.RBend)

        for kk in d2.keys():

            if kk == 'prototype':
                continue  # is always None from cpymad

            if kk in ('__class__', 'model', 'side'):
                assert d2[kk] == d4[kk]
                continue

            if kk in ('isthick', '_isthick') and e2.length == 0:
                continue  # Skip the check for zero-length elements

            if kk in {
                'order',  # Always assumed to be 5, not always the same
                'frequency',  # If not specified, depends on the beam,
                              # so for now we ignore it
            }:
                continue

            if kk in {'knl', 'ksl'}:
                maxlen = max(len(d2[kk]), len(d4[kk]))
                lhs = np.pad(d2[kk], (0, maxlen - len(d2[kk])), mode='constant')
                rhs = np.pad(d4[kk], (0, maxlen - len(d4[kk])), mode='constant')
                xo.assert_allclose(lhs, rhs, rtol=1e-10, atol=1e-16)
                continue

            if is_rbend and kk in ('length', 'length_straight'):
                xo.assert_allclose(d2[kk], d4[kk], rtol=1e-7, atol=1e-6)
                continue

            if is_rbend and kk in ('h', 'k0'):
                xo.assert_allclose(d2[kk], d4[kk], rtol=1e-7, atol=5e-10)
                continue

            xo.assert_allclose(d2[kk], d4[kk], rtol=1e-10, atol=1e-16)


def test_line_syntax():
    sequence = """
    el1: drift, l=1;
    el2: drift, l=2;
    el3: drift, l=3;

    l1: line = (el1, el2, el3);
    l2: line = (-l1);
    l3: line = (3 * el1, 2 * el2);
    l4: line = (-l3, l3, el3);
    l5: line = (-2 * l4);
    l6: line = (3 * (el1, el2), -(el2, el1));
    """

    loader = MadxLoader()
    loader.load_string(sequence)
    env = loader.env

    env['l1'].end_compose()
    env['l2'].end_compose()
    env['l3'].end_compose()
    env['l4'].end_compose()
    env['l5'].end_compose()
    env['l6'].end_compose()

    l1 = env['l1']
    assert l1.name == 'l1'
    assert l1.element_names == ['el1', 'el2', 'el3']

    l2 = env['l2']
    assert l2.name == 'l2'
    assert l2.element_names == ['el3', 'el2', 'el1']

    l3 = env['l3']
    assert l3.name == 'l3'
    assert l3.element_names == 3 * ['el1'] + 2 * ['el2']

    l4 = env['l4']
    assert l4.name == 'l4'
    assert l4.element_names == 2 * ['el2'] + 6 * ['el1'] + 2 * ['el2'] + ['el3']

    l5 = env['l5']
    assert l5.name == 'l5'
    assert l5.element_names == 2 * (['el3'] + 2 * ['el2'] + 6 * ['el1'] + 2 * ['el2'])

    l6 = env['l6']
    assert l6.name == 'l6'
    assert l6.element_names == 4 * ['el1', 'el2']


def test_line_syntax_inserts_apertures():
    sequence = """
    m1: marker, apertype="circle", aperture={.2};
    d1: drift, l=1;

    l1: line = (m1, 3 * m1, d1);
    """

    loader = MadxLoader()
    loader.load_string(sequence)
    env = loader.env

    env['l1'].end_compose()

    l1 = env['l1']
    assert l1.name == 'l1'
    assert l1.element_names == 4 * ['m1_aper', 'm1'] + ['d1']
    assert l1['m1'].name_associated_aperture == 'm1_aper'
    assert isinstance(l1['m1_aper'], xt.LimitEllipse)


@pytest.mark.parametrize('refer, positions', [
    ('', (5, 7)),  # Default centre reference: the reproducer from issue #902.
    (', refer=entry', (4, 6)),
    (', refer=exit', (6, 8)),
])
@pytest.mark.parametrize('install_limits', [True, False])
def test_sequence_repeated_element_apertures(refer, positions, install_limits):
    sequence = f"""
    b: sbend, l=2.0, angle=0.01, aperture={{0.01}};
    m: marker;

    seq: sequence, l=10{refer};
        b, at={positions[0]};
        m, at=6.0;
        b, at={positions[1]};
    endsequence;
    """
    env = xt.load(string=sequence, format='madx', install_limits=install_limits)
    line = env.seq
    table = line.get_table()
    bend_indices = [ii for ii, name in enumerate(line.element_names) if name == 'b']

    assert len(bend_indices) == 2
    np.testing.assert_allclose(table.s[bend_indices], [4., 6.], atol=1e-14, rtol=0)
    assert table['s', 'm'] == 6
    assert line.get_length() == 10
    assert line['b'].name_associated_aperture == 'b_aper'
    assert isinstance(line['b_aper'], xt.LimitEllipse)
    assert line['b_aper'].a == line['b_aper'].b == 0.01

    if install_limits:
        assert line.element_names.count('b_aper') == 2
        for ii in bend_indices:
            assert line.element_names[ii - 1] == 'b_aper'
            assert table.s[ii - 1] == table.s[ii]
    else:
        assert 'b_aper' not in line.element_names


def test_refer_and_thin_elements():
    sequence = """
    mb: sbend, l = 3;
    cav: rfcavity, l = 4;
    seq1: sequence, l = 10;
        mb1: mb, at = 1.5;
        cav1: cav, at = 5;
        mb2: mb, at = 8.5;
    endsequence;

    seq2: sequence, l = 10, refer = ENTRY;
        mb1: mb, at = 0;
        cav1: cav, at = 3;
        mb2: mb, at = 7;
    endsequence;
    """

    env = xt.load(string=sequence, format='madx')

    seq1 = env['seq1']
    seq1.merge_consecutive_drifts()
    tt1 = seq1.get_table()

    seq2 = env['seq2']
    seq2.merge_consecutive_drifts()
    tt2 = seq2.get_table()

    assert np.all(tt1['element_type'] == tt2['element_type'])
    assert np.all(tt1['s'] == tt2['s'])


def test_import_seq_length():
    sequence = """
    qu: quadrupole, l=2, k1=3, k1s=4, tilt=2;  ! ignore thick and ktap

    ll := 3 * a;
    a = 10;

    line: sequence, l = ll;
        qu1: qu, at = 19;
    endsequence;
    """

    env = xt.load(string=sequence, format='madx')

    tt = env.line.get_table()
    assert np.all(tt.name == np.array(['||drift_1', 'qu1', '||drift_2', '_end_point']))
    xo.assert_allclose(tt['s'], np.array([ 0., 18., 20., 30.]), rtol=0, atol=1e-15)
    assert env.line.composer.length == 30


def test_repeated_element_mad_behaviour():
    sequence = """
    mar: marker;
    ben: sbend, l=1;

    seq1: sequence, l=10;
      ee: mar, at=5;
    endsequence;

    seq2: sequence, l=10;
      ee: ben, at=5;  ! in MAD-X this definition will be ignored
    endsequence;
    """

    env = xt.load(string=sequence, format='madx')

    element = env['ee']
    assert env.seq1['ee'] == element
    assert env.seq2['ee'] == element


def test_apertures_on_markers():

    sequence = """
        ! Attached to a marker
        m_circle: marker, apertype="circle", aperture={.2};
        m_ellipse: marker, apertype="ellipse", aperture={.2, .1};
        m_rectangle: marker, apertype="rectangle", aperture={.07, .05};
        m_rectellipse: marker, apertype="rectellipse", aperture={.2, .4, .25, .45};
        m_racetrack: marker, apertype="racetrack", aperture={.6,.4,.2,.1};
        m_octagon: marker, apertype="octagon", aperture={.4, .5, 0.5, 1.};
        m_polygon: marker, apertype="circle", aper_vx={+5.800e-2,+5.800e-2,-8.800e-2}, aper_vy={+3.500e-2,-3.500e-2,+0.000e+0};

        line: sequence, l=1;
            m_circle, at=0;
            m_ellipse, at=0.01;
            m_rectangle, at=0.02;
            m_rectellipse, at=0.03;
            m_racetrack, at=0.04;
            m_octagon, at=0.05;
            m_polygon, at=0.06;
        endsequence;
        """

    env = xt.load(string=sequence, format='madx')
    line = env.line

    apertures = [ee for ee in line.elements if ee.__class__.__name__.startswith('Limit')]

    assert isinstance(line[line['m_circle'].name_associated_aperture], xt.LimitEllipse)
    circ = apertures[0]
    assert circ.__class__.__name__ == 'LimitEllipse'
    xo.assert_allclose(circ.a_squ, .2**2, atol=1e-13, rtol=0)
    xo.assert_allclose(circ.b_squ, .2**2, atol=1e-13, rtol=0)

    assert isinstance(line[line['m_ellipse'].name_associated_aperture], xt.LimitEllipse)
    ellip = apertures[1]
    assert ellip.__class__.__name__ == 'LimitEllipse'
    xo.assert_allclose(ellip.a_squ, .2**2, atol=1e-13, rtol=0)
    xo.assert_allclose(ellip.b_squ, .1**2, atol=1e-13, rtol=0)

    assert isinstance(line[line['m_rectangle'].name_associated_aperture], xt.LimitRect)
    rect = apertures[2]
    assert rect.__class__.__name__ == 'LimitRect'
    assert rect.min_x == -.07
    assert rect.max_x == +.07
    assert rect.min_y == -.05
    assert rect.max_y == +.05

    assert isinstance(line[line['m_rectellipse'].name_associated_aperture], xt.LimitRectEllipse)
    rectellip = apertures[3]
    assert rectellip.max_x == .2
    assert rectellip.max_y == .4
    xo.assert_allclose(rectellip.a_squ, .25**2, atol=1e-13, rtol=0)
    xo.assert_allclose(rectellip.b_squ, .45**2, atol=1e-13, rtol=0)

    assert isinstance(line[line['m_racetrack'].name_associated_aperture], xt.LimitRacetrack)
    racetr = apertures[4]
    assert racetr.__class__.__name__ == 'LimitRacetrack'
    assert racetr.min_x == -.6
    assert racetr.max_x == +.6
    assert racetr.min_y == -.4
    assert racetr.max_y == +.4
    assert racetr.a == .2
    assert racetr.b == .1

    assert isinstance(line[line['m_octagon'].name_associated_aperture], xt.LimitPolygon)
    octag = apertures[5]
    assert octag.__class__.__name__ == 'LimitPolygon'
    assert octag._xobject.x_vertices[0] == 0.4
    xo.assert_allclose(octag._xobject.y_vertices[0], 0.4*np.tan(0.5), atol=1e-14, rtol=0)
    assert octag._xobject.y_vertices[1] == 0.5
    xo.assert_allclose(octag._xobject.x_vertices[1], 0.5/np.tan(1.), atol=1e-14, rtol=0)

    assert octag._xobject.y_vertices[2] == 0.5
    xo.assert_allclose(octag._xobject.x_vertices[2], -0.5/np.tan(1.), atol=1e-14, rtol=0)
    assert octag._xobject.x_vertices[3] == -0.4
    xo.assert_allclose(octag._xobject.y_vertices[3], 0.4*np.tan(0.5), atol=1e-14, rtol=0)


    assert octag._xobject.x_vertices[4] == -0.4
    xo.assert_allclose(octag._xobject.y_vertices[4], -0.4*np.tan(0.5), atol=1e-14, rtol=0)
    assert octag._xobject.y_vertices[5] == -0.5
    xo.assert_allclose(octag._xobject.x_vertices[5], -0.5/np.tan(1.), atol=1e-14, rtol=0)


    assert octag._xobject.y_vertices[6] == -0.5
    xo.assert_allclose(octag._xobject.x_vertices[6], 0.5/np.tan(1.), atol=1e-14, rtol=0)
    assert octag._xobject.x_vertices[7] == 0.4
    xo.assert_allclose(octag._xobject.y_vertices[7], -0.4*np.tan(0.5), atol=1e-14, rtol=0)

    assert isinstance(line[line['m_polygon'].name_associated_aperture], xt.LimitPolygon)
    polyg = apertures[6]
    assert polyg.__class__.__name__ == 'LimitPolygon'
    assert len(polyg._xobject.x_vertices) == 3
    assert len(polyg._xobject.y_vertices) == 3
    # The below assertions don't match test_apertures.py::test_mad_import
    # TODO: Figure out what mad_loader.py:971 is doing? It seems wrong
    assert np.all(polyg.x_vertices == [5.8e-2, 5.8e-2, -8.8e-2])
    assert np.all(polyg.y_vertices == [3.5e-2, -3.5e-2, 0.0])


def test_aperture_setting():
    sequence = """
    m_ellipse: marker, apertype="ellipse", aperture={.2, .1};
    m_aper: marker, apertype="rectangle", aperture={.3, .4};
    m_inferred: marker, aperture=.5;  ! no apertype, should infer circle

    line: sequence, l=1;
        m_ellipse, at=0;
        m_aper, at=0.1;
        m_inferred, at=0.2;
    endsequence;

    m_ellipse, aperture={.3, .2};  ! no apertype
    m_aper, apertype="ellipse", aperture={.5, .6};  ! change apertype
    m_inferred, aperture={.8};
    """

    env = xt.load(string=sequence, format='madx')
    line = env.line

    assert line['m_ellipse_aper'].a == .3
    assert line['m_ellipse_aper'].b == .2

    assert line['m_aper_aper'].a == .5
    assert line['m_aper_aper'].b == .6

    assert line['m_inferred_aper'].a == .8


def test_import_thick_with_apertures_and_slice():
    sequence = """
    k1=0.2;
    tilt=0.1;

    elm: sbend,
        k1:=k1,
        l=1,
        angle=0.1,
        tilt=0.2,
        apertype="rectellipse",
        aperture={0.1,0.2,0.11,0.22},
        aper_tol={0.1,0.2,0.3},
        aper_tilt:=tilt,
        aper_offset={0.2, 0.3};

    seq: sequence, l=1;
    elm: elm, at=0.5;
    endsequence;
    """

    env = xt.load(string=sequence, format='madx')
    line = env.seq

    def _assert_eq(a, b):
        xo.assert_allclose(a, b, atol=1e-16)

    _assert_eq(line[f'elm_aper'].rot_s_rad, 0.1)
    _assert_eq(line[f'elm_aper'].shift_x, 0.2)
    _assert_eq(line[f'elm_aper'].shift_y, 0.3)
    _assert_eq(line[f'elm_aper'].max_x, 0.1)
    _assert_eq(line[f'elm_aper'].max_y, 0.2)
    _assert_eq(line[f'elm_aper'].a_squ, 0.11 ** 2)
    _assert_eq(line[f'elm_aper'].b_squ, 0.22 ** 2)

    _assert_eq(line[f'elm'].rot_s_rad, 0.2)

    line.slice_thick_elements(slicing_strategies=[Strategy(Uniform(2))])

    assert np.all(line.get_table().rows['elm_entry':'elm_exit'].name == [
        'elm_entry',                    # entry marker
        'elm_aper..0',                  # entry edge aperture
        'elm..entry_map',               # entry edge (+transform)
        'drift_elm..0',                 # drift 0
        'elm_aper..1',                  # slice 1 aperture
        'elm..0',                       # slice 0 (+transform)
        'drift_elm..1',                 # drift 1
        'elm_aper..2',                  # slice 2 aperture
        'elm..1',                       # slice 2 (+transform)
        'drift_elm..2',                 # drift 2
        'elm_aper..3',                  # exit edge aperture
        'elm..exit_map',                # exit edge (+transform)
        'elm_aper..4',                  # downstream closing aperture
        'elm_exit',                     # exit marker
    ])

    line.build_tracker(compile=False) # To resolve parents

    for i in range(5):
        _assert_eq(line[f'elm_aper..{i}'].resolve(line).rot_s_rad, 0.1)
        _assert_eq(line[f'elm_aper..{i}'].resolve(line).shift_x, 0.2)
        _assert_eq(line[f'elm_aper..{i}'].resolve(line).shift_y, 0.3)
        _assert_eq(line[f'elm_aper..{i}'].resolve(line).max_x, 0.1)
        _assert_eq(line[f'elm_aper..{i}'].resolve(line).max_y, 0.2)
        _assert_eq(line[f'elm_aper..{i}'].resolve(line).a_squ, 0.11 ** 2)
        _assert_eq(line[f'elm_aper..{i}'].resolve(line).b_squ, 0.22 ** 2)

    for i in range(2):
        _assert_eq(line[f'elm..{i}']._parent.rot_s_rad, 0.2)


def test_solenoid_zero_length():

    mad_str = """
        sol1: solenoid, l=1.0, ks=0.5;
        sol2: sol1, lrad=0.2;
        sol3: sol2;

        sol4: solenoid, l=0, ks=1.0;
        sol5: sol4, lrad=0.1;
        sol6: sol5;
    """

    env = xt.load(string=mad_str, format='madx')

    assert isinstance(env['sol1'], xt.UniformSolenoid)
    assert isinstance(env['sol2'], xt.UniformSolenoid)
    assert isinstance(env['sol3'], xt.UniformSolenoid)
    assert isinstance(env['sol4'], xt.UniformSolenoid)
    assert isinstance(env['sol5'], xt.UniformSolenoid)
    assert isinstance(env['sol6'], xt.UniformSolenoid)

    xo.assert_allclose(env['sol1'].length, 1.0, rtol=0, atol=1e-12)
    xo.assert_allclose(env['sol2'].length, 1.0, rtol=0, atol=1e-12)
    xo.assert_allclose(env['sol3'].length, 1.0, rtol=0, atol=1e-12)
    xo.assert_allclose(env['sol4'].length, 0.0, rtol=0, atol=1e-12)
    xo.assert_allclose(env['sol5'].length, 0.0, rtol=0, atol=1e-12)
    xo.assert_allclose(env['sol6'].length, 0.0, rtol=0, atol=1e-12)


def test_bend_k0_neq_h():

    mad_src = """
        a = 0.1;
        b1: sbend, l=2.0, angle:=a, k0:=0.2*a, e1=0.02, e2=0.03, fint=1.5, hgap=0.04;
        seq: sequence, l=2.0;
        b1: b1, at=1;
        endsequence;
    """

    mad = Madx()
    mad.input(mad_src)
    mad.beam()
    mad.use('seq')

    lmad = xt.Line.from_madx_sequence(mad.sequence.seq, deferred_expressions=True)
    env = xt.load(string=mad_src, format='madx')
    lenv = env['seq']

    xo.assert_allclose(lenv['b1'].length,
                    lmad['b1'].length, rtol=0, atol=1e-12)
    xo.assert_allclose(lenv['b1'].angle,
                    lmad['b1'].angle, rtol=0, atol=1e-12)
    xo.assert_allclose(lenv['b1'].k0,
                    lmad['b1'].k0, rtol=0, atol=1e-12)
    xo.assert_allclose(lenv['b1'].h,
                    lmad['b1'].h, rtol=0, atol=1e-12)
    xo.assert_allclose(lenv['b1'].edge_entry_angle,
                    lmad['b1'].edge_entry_angle, rtol=0, atol=1e-12)
    xo.assert_allclose(lenv['b1'].edge_exit_angle,
                    lmad['b1'].edge_exit_angle, rtol=0, atol=1e-12)
    xo.assert_allclose(lenv['b1'].edge_entry_fint,
                    lmad['b1'].edge_entry_fint, rtol=0, atol=1e-12)
    xo.assert_allclose(lenv['b1'].edge_exit_fint,
                        lmad['b1'].edge_exit_fint, rtol=0, atol=1e-12)
    xo.assert_allclose(lenv['b1'].edge_entry_hgap,
                        lmad['b1'].edge_entry_hgap, rtol=0, atol=1e-12)
    xo.assert_allclose(lenv['b1'].edge_exit_hgap,
                        lmad['b1'].edge_exit_hgap, rtol=0, atol=1e-12)
    xo.assert_allclose(lenv['b1'].edge_entry_angle_fdown,
                    lmad['b1'].edge_entry_angle_fdown, rtol=0, atol=1e-12)
    xo.assert_allclose(lenv['b1'].edge_exit_angle_fdown,
                    lmad['b1'].edge_exit_angle_fdown, rtol=0, atol=1e-12)


def test_redefined_apertures():
    """Check that the following MAD-X behaviour is supported, and note that in both cases MAD-X complains.

    In both cases it ignores the new settings. With "ip1: omk, at = ..." we get:

        ++++++ warning: implicit element re-definition ignored: ip1

    With "ip, at = ..." we get:

        ++++++ warning: Not possible to update attribute for element in sequence definition:  ip1
        ++++++ warning: Not possible to update attribute for element in sequence definition:  ip1
        ++++++ warning: Not possible to update attribute for element in sequence definition:  ip1

    In both cases:

        >>> m.sequence.line1.elements['ip1'].aperture
        [0.029]
        >>> m.sequence.line2.elements['ip1'].aperture
        [0.029]
    """

    mad_src_clone = """
        l.omk = 0;
        omk: marker, l := l.omk;
        ip1: omk, apertype = "circle", aperture := {0.029}, aper_tol := {0.011};
        
        line1: sequence, l = 1;
            ip1: omk, at = 0, apertype = "circle", aperture := {42}, aper_tol := {0.87};
        endsequence;
    """

    mad_src_place = """
        l.omk = 0;
        omk: marker, l := l.omk;
        ip1: omk, apertype = "circle", aperture := {0.029}, aper_tol := {0.011};

        line2: sequence, l = 1;
            ip1: omk, at = 0, apertype = "circle", aperture := {42}, aper_tol := {0.87};
        endsequence;
    """

    with pytest.warns(MADLoaderWarning, match='redefinition ignored'):
        env1 = xt.load(string=mad_src_clone, format='madx')
    aper1 = env1.line1['ip1_aper']
    assert isinstance(aper1, xt.LimitEllipse)
    assert np.allclose([aper1.a, aper1.b], 0.029, atol=1e-12, rtol=0)

    with pytest.warns(MADLoaderWarning, match='redefinition ignored'):
        env2 = xt.load(string=mad_src_place, format='madx')
    aper2 = env2.line2['ip1_aper']
    assert isinstance(aper2, xt.LimitEllipse)
    assert np.allclose([aper2.a, aper2.b], 0.029, atol=1e-12, rtol=0)

def test_native_loader_srotation():

    mad_src = """
    angle=0.2;
    rot: srotation,angle:=angle;

    ss: sequence, l=1; rot: rot, at=0; endsequence;

    """

    env = xt.load(string=mad_src, format='madx')
    line = env.ss

    assert isinstance(line[0], xt.Rotation)
    line.vars['angle'] = 2.0
    assert line[0].rot_s_rad == line.vars['angle']._value


def test_native_loader_xrotation():

    mad_src = """
    angle=0.2;
    rot: xrotation,angle:=angle;

    ss: sequence, l=1; rot: rot, at=0; endsequence;

    """

    env = xt.load(string=mad_src, format='madx')
    line = env.ss

    assert isinstance(line[0], xt.Rotation)
    line.vars['angle'] = 2.0
    assert line[0].rot_x_rad == line.vars['angle']._value

def test_native_loader_yrotation():

    mad_src = """
    angle=0.2;
    rot: yrotation,angle:=angle;

    ss: sequence, l=1; rot: rot, at=0; endsequence;

    """

    env = xt.load(string=mad_src, format='madx')
    line = env.ss

    assert isinstance(line[0], xt.Rotation)
    line.vars['angle'] = 2.0
    assert line[0].rot_y_rad == line.vars['angle']._value


def test_native_loader_translation_shift_s():
    mad_src = """
    longitudinal_shift = 0.2;
    tr: translation, dx=0.01, dy=-0.02, ds:=longitudinal_shift;

    ss: sequence, l=1; tr: tr, at=0; endsequence;
    """

    env = xt.load(string=mad_src, format='madx')
    line = env.ss

    assert isinstance(line['tr'], xt.Translation)
    assert line['tr'].shift_x == 0.01
    assert line['tr'].shift_y == -0.02
    assert line['tr'].shift_s == line.vars['longitudinal_shift']._value

    line.vars['longitudinal_shift'] = -0.4
    assert line['tr'].shift_s == -0.4
