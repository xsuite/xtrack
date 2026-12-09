import numpy as np
from scipy.constants import c as clight
from scipy.constants import e as qe
from scipy.constants import epsilon_0, hbar
import pytest
import xobjects as xo
from xobjects.test_helpers import fix_random_seed, for_all_test_contexts
import pandas as pd
from pathlib import Path

import xtrack as xt
from xtrack._temp.boris_and_solenoid_map.solenoid_field import SolenoidField
from xtrack._temp.splineboris.field_fitter import FieldFitter
from xtrack._temp.splineboris.splineboris_sequence import SplineBorisSequence
from xtrack.beam_elements.splineboris_src.spline_B_field_eval_python import evaluate_B

FIT_PARS_INDEX_COLS = [
    "field_component",
    "derivative_x",
    "region_name",
    "s_start",
    "s_end",
    "idx_start",
    "idx_end",
    "param_index",
]

SOLENOID_MODEL_PARAMS = {
    "L": 4.0,
    "a": 0.3,
    "B0": 1.5,
    "z0": 20.0,
}
SOLENOID_INTERVAL = 30.0
SOLENOID_DX = 0.001
SOLENOID_DY = 0.001
SOLENOID_MULTIPOLE_ORDER = 2
SOLENOID_N_STEPS = 5000
SOLENOID_Z_POINT_COUNT = SOLENOID_N_STEPS + 1




@pytest.fixture(scope="module")
def test_data_dir():
    return Path(__file__).parent.parent / "test_data"

@pytest.fixture
def make_uniform_splineboris():
    def _make(Bx=0, By=0, Bs=0, s_start=0, s_end=1, n_steps=100,
                multipole_order=1, radiation_flag=0, scale_b=1.0, kn=None, ks=None):
        # Uniform field: Hermite params (val_start, der_start, val_end, der_end, mean)
        # For a constant field B, all boundary values = B, derivatives = 0, mean = B
        Bx_h = [Bx, 0, Bx, 0, Bx]
        By_h = [By, 0, By, 0, By]
        Bs_h = [Bs, 0, Bs, 0, Bs]

        # Verify the polynomials evaluate to constants (polynomial is in local s = s - s_start)
        s_test = np.linspace(s_start, s_end, 100)
        s_local = s_test - s_start
        from xtrack.beam_elements.splineboris_src.spline_B_field_eval_python import hermite_to_polynomial
        xo.assert_allclose(hermite_to_polynomial(s_start, s_end, Bx_h)(s_local), Bx, rtol=1e-12, atol=1e-12)
        xo.assert_allclose(hermite_to_polynomial(s_start, s_end, By_h)(s_local), By, rtol=1e-12, atol=1e-12)
        xo.assert_allclose(hermite_to_polynomial(s_start, s_end, Bs_h)(s_local), Bs, rtol=1e-12, atol=1e-12)

        splineboris = xt.SplineBoris(
            bs=xt.Spline4(*Bs_h),
            by=(xt.Spline4(*By_h),),
            bx=(xt.Spline4(*Bx_h),),
            length=s_end - s_start,
            n_steps=n_steps,
            scale_b=scale_b,
            radiation_flag=radiation_flag,
        )
        return splineboris
    return _make

@pytest.fixture(scope="module")
def make_segment_field():
    def _make(bs, by, bx, L, multipole_order_local, s_start=0.0):
        # ensure we have simple lists/arrays
        bs_arr = np.asarray(bs, dtype=float).tolist()
        B_norm_list = [np.asarray(b, dtype=float).tolist() for b in by]
        B_skew_list = [np.asarray(b, dtype=float).tolist() for b in bx]
        def field(x, y, z):
            s_loc = z - s_start
            Bx, By, Bs = evaluate_B(x, y, s_loc,
                                    bs_arr,
                                    B_norm_list,
                                    B_skew_list,
                                    L,
                                    multipole_order_local)
            return Bx, By, Bs
        return field
    return _make

@pytest.fixture(scope="module")
def solenoid_field():
    return SolenoidField(**SOLENOID_MODEL_PARAMS)

@pytest.fixture(scope="module")
def solenoid_field_fitter(solenoid_field):
    sf = solenoid_field

    x_axis = np.linspace(
        -SOLENOID_MULTIPOLE_ORDER * SOLENOID_DX / 2,
        SOLENOID_MULTIPOLE_ORDER * SOLENOID_DX / 2,
        SOLENOID_MULTIPOLE_ORDER + 1,
    )
    y_axis = np.linspace(
        -SOLENOID_MULTIPOLE_ORDER * SOLENOID_DY / 2,
        SOLENOID_MULTIPOLE_ORDER * SOLENOID_DY / 2,
        SOLENOID_MULTIPOLE_ORDER + 1,
    )
    z_axis = np.linspace(0, SOLENOID_INTERVAL, SOLENOID_Z_POINT_COUNT)
    x_grid, y_grid, z_grid = np.meshgrid(x_axis, y_axis, z_axis, indexing="ij")
    bx, by, bz = sf.get_field(x_grid.ravel(), y_grid.ravel(), z_grid.ravel())

    df_raw_data = pd.DataFrame(
        np.column_stack(
            [x_grid.ravel(), y_grid.ravel(), z_grid.ravel(), bx.ravel(), by.ravel(), bz.ravel()]
        ),
        columns=["X", "Y", "Z", "Bskew", "Bnorm", "Bs"],
    ).set_index(["X", "Y", "Z"])

    fitter = FieldFitter(
        raw_data=df_raw_data,
        xy_point=(0, 0),
        distance_unit=1,
        min_region_size=10,
        deg=SOLENOID_MULTIPOLE_ORDER - 1,
        field_tol=1e-4,
    )
    df_fit_pars = fitter.df_fit_pars

    assert df_fit_pars is not None
    assert not df_fit_pars.empty, "FieldFitter produced an empty fit-parameter table"

    df_fit_pars_reset = df_fit_pars.reset_index()
    required_cols = {
        "field_component",
        "derivative_x",
        "s_start",
        "s_end",
        "idx_start",
        "idx_end",
        "param_name",
        "param_value",
    }
    missing_cols = required_cols.difference(df_fit_pars_reset.columns)
    assert not missing_cols, f"Missing required fit-parameter columns: {sorted(missing_cols)}"
    assert {"Bskew", "Bnorm", "Bs"}.issubset(set(df_fit_pars_reset["field_component"])), (
        "FieldFitter output is missing one or more field components (Bskew, Bnorm, Bs)"
    )

    s_start_min = float(df_fit_pars_reset["s_start"].min())
    s_end_max = float(df_fit_pars_reset["s_end"].max())
    idx_start_min = int(df_fit_pars_reset["idx_start"].min())
    idx_end_max = int(df_fit_pars_reset["idx_end"].max())
    point_count = idx_end_max - idx_start_min + 1

    assert np.isclose(s_start_min, 0.0), f"Unexpected s_start min: {s_start_min}"
    assert np.isclose(s_end_max, SOLENOID_INTERVAL), f"Unexpected s_end max: {s_end_max}"
    assert idx_start_min == 0, f"Unexpected idx_start min: {idx_start_min}"
    assert idx_end_max == SOLENOID_N_STEPS, f"Unexpected idx_end max: {idx_end_max}"
    assert point_count == SOLENOID_Z_POINT_COUNT, f"Unexpected point_count: {point_count}"

    return fitter


@pytest.fixture(scope="module")
def solenoid_vs_varsol_fit_pars_df(solenoid_field_fitter):
    return solenoid_field_fitter.df_fit_pars

@pytest.fixture(scope="module")
def undulator_fit_pars_df(test_data_dir):
    return pd.read_csv(test_data_dir / "sls" / "undulator_fit_pars.csv", index_col=FIT_PARS_INDEX_COLS)

@pytest.fixture(scope="module")
def undulator_rotated_fit_pars_df(test_data_dir):
    return pd.read_csv(
        test_data_dir / "sls" / "undulator_fit_pars_rotated.csv",
        index_col=FIT_PARS_INDEX_COLS,
    )


def test_field_fitter_get_spline_data_matches_sequence(solenoid_field_fitter):
    spline_data = solenoid_field_fitter.get_spline_data()
    sequence = SplineBorisSequence(
        df_fit_pars=solenoid_field_fitter.df_fit_pars,
        multipole_order=SOLENOID_MULTIPOLE_ORDER,
    )

    assert len(spline_data) == len(sequence.elements)
    for piece, element, s_start, s_end in zip(
        spline_data,
        sequence.elements,
        sequence.s_starts,
        sequence.s_ends,
    ):
        assert set(piece) == {
            "s_start", "s_end", "idx_start", "idx_end", "bs", "bx", "by"
        }
        assert isinstance(piece["bs"], xt.Spline4)
        assert all(isinstance(spline, xt.Spline4) for spline in piece["bx"])
        assert all(isinstance(spline, xt.Spline4) for spline in piece["by"])
        assert len(piece["bx"]) == SOLENOID_MULTIPOLE_ORDER
        assert len(piece["by"]) == SOLENOID_MULTIPOLE_ORDER
        assert piece["s_start"] == s_start
        assert piece["s_end"] == s_end
        xo.assert_allclose(piece["bs"].as_list(), element.bs, rtol=0, atol=1e-14)
        xo.assert_allclose(
            [spline.as_list() for spline in piece["bx"]],
            element.bx,
            rtol=0,
            atol=1e-14,
        )
        xo.assert_allclose(
            [spline.as_list() for spline in piece["by"]],
            element.by,
            rtol=0,
            atol=1e-14,
        )

    elements = [
        xt.SplineBoris(
            length=piece["s_end"] - piece["s_start"],
            n_steps=max(1, piece["idx_end"] - piece["idx_start"]),
            bs=piece["bs"],
            bx=piece["bx"],
            by=piece["by"],
        )
        for piece in spline_data
    ]
    line = xt.Line(elements=elements)
    xo.assert_allclose(line.get_length(), sequence.length, rtol=0, atol=1e-14)



@for_all_test_contexts(excluding=('ContextCupy', 'ContextPyopencl'))
def test_splineboris_to_dict_from_dict_roundtrip(test_context):
    element = xt.SplineBoris(
        length=1.2,
        n_steps=4,
        shift_x=1e-3,
        shift_y=-2e-3,
        scale_b=1.7,
        radiation_flag=1,
        bs=xt.Spline4(0.1, 0.2, 0.3, 0.4, 0.5),
        by=(
            xt.Spline4(1.0, 1.1, 1.2, 1.3, 1.4),
            None,
            xt.Spline4(3.0, 3.1, 3.2, 3.3, 3.4),
        ),
        bx=(
            None,
            xt.Spline4(-2.0, -2.1, -2.2, -2.3, -2.4),
        ),
        knl=[0.01, -0.02, 0.03],
        ksl=[-0.04, 0.05],
        _context=test_context,
    )

    element_dict = element.to_dict()

    assert 'bs' in element_dict
    assert 'by' in element_dict
    assert 'bx' in element_dict
    assert isinstance(element_dict['bs'], dict)
    assert isinstance(element_dict['by'], list)
    assert isinstance(element_dict['bx'], list)
    assert element_dict['bs']['mean'] == 0.5
    assert 'integral' not in element_dict['bs']
    assert 'multipole_order' not in element_dict

    legacy_ctor_dict = element_dict.copy()
    legacy_ctor_dict.pop('__class__', None)
    legacy_ctor_dict['bs'] = legacy_ctor_dict['bs'].copy()
    legacy_ctor_dict['bs']['integral'] = legacy_ctor_dict['bs'].pop('mean')
    with pytest.raises(ValueError, match='mean'):
        xt.SplineBoris(_context=test_context, **legacy_ctor_dict)

    roundtrip = xt.SplineBoris.from_dict(element_dict, _context=test_context)

    ctor_dict = element_dict.copy()
    ctor_dict.pop('__class__', None)
    ctor_roundtrip = xt.SplineBoris(_context=test_context, **ctor_dict)

    element_cpu = element.copy(_context=xo.ContextCpu())
    roundtrip_cpu = roundtrip.copy(_context=xo.ContextCpu())
    ctor_roundtrip_cpu = ctor_roundtrip.copy(_context=xo.ContextCpu())

    for candidate in (roundtrip_cpu, ctor_roundtrip_cpu):
        xo.assert_allclose(candidate.length, element_cpu.length, atol=0, rtol=0)
        xo.assert_allclose(candidate.n_steps, element_cpu.n_steps, atol=0, rtol=0)
        xo.assert_allclose(candidate.shift_x, element_cpu.shift_x, atol=0, rtol=0)
        xo.assert_allclose(candidate.shift_y, element_cpu.shift_y, atol=0, rtol=0)
        xo.assert_allclose(candidate.scale_b, element_cpu.scale_b, atol=0, rtol=0)
        xo.assert_allclose(candidate.radiation_flag, element_cpu.radiation_flag, atol=0, rtol=0)
        xo.assert_allclose(candidate.bs, element_cpu.bs, atol=0, rtol=0)
        xo.assert_allclose(candidate.by, element_cpu.by, atol=0, rtol=0)
        xo.assert_allclose(candidate.bx, element_cpu.bx, atol=0, rtol=0)
        xo.assert_allclose(candidate.knl, element_cpu.knl, atol=0, rtol=0)
        xo.assert_allclose(candidate.ksl, element_cpu.ksl, atol=0, rtol=0)


def test_splineboris_multipole_kick_matches_stepwise_thin_multipoles():
    length = 1.7
    n_steps = 17
    knl = np.array([1.2e-5, -3.4e-4, 1.5e-3])
    ksl = np.array([-4e-6, 2.1e-5, -7e-4])

    splineboris = xt.SplineBoris(
        length=length,
        n_steps=n_steps,
        knl=knl,
        ksl=ksl,
    )

    reference_elements = []
    for _ in range(n_steps):
        reference_elements.append(xt.Drift(length=0.5 * length / n_steps))
        reference_elements.append(xt.Multipole(
            knl=knl / n_steps,
            ksl=ksl / n_steps,
        ))
        reference_elements.append(xt.Drift(length=0.5 * length / n_steps))
    reference = xt.Line(elements=reference_elements)

    p0 = xt.Particles(
        p0c=7e9,
        x=1.3e-3,
        px=2.1e-4,
        y=-0.7e-3,
        py=-1.2e-4,
        delta=3e-4,
    )

    p_splineboris = p0.copy()
    p_splineboris_line = p0.copy()
    p_ref = p0.copy()

    splineboris.track(p_splineboris)
    line_splineboris = xt.Line(elements=[splineboris.copy()])
    line_splineboris.build_tracker()
    line_splineboris.track(p_splineboris_line)
    reference.track(p_ref)

    xo.assert_allclose(p_splineboris_line.x, p_splineboris.x, rtol=0, atol=5e-14)
    xo.assert_allclose(p_splineboris_line.px, p_splineboris.px, rtol=0, atol=5e-14)
    xo.assert_allclose(p_splineboris_line.y, p_splineboris.y, rtol=0, atol=5e-14)
    xo.assert_allclose(p_splineboris_line.py, p_splineboris.py, rtol=0, atol=5e-14)

    xo.assert_allclose(p_splineboris.x, p_ref.x, rtol=0, atol=5e-11)
    xo.assert_allclose(p_splineboris.px, p_ref.px, rtol=0, atol=5e-11)
    xo.assert_allclose(p_splineboris.y, p_ref.y, rtol=0, atol=5e-11)
    xo.assert_allclose(p_splineboris.py, p_ref.py, rtol=0, atol=5e-11)
    xo.assert_allclose(p_splineboris.zeta, p_ref.zeta, rtol=0, atol=5e-11)


def test_splineboris_multipole_field_contributes_to_mean_radiation():
    length = 1.0
    n_steps = 100
    B_T = 2.0
    p0c = 5e9
    brho = p0c / clight
    knl0 = B_T * length / brho

    particles = xt.Particles(
        p0c=p0c,
        px=1e-4,
        py=-1e-4,
        delta=0,
        mass0=xt.ELECTRON_MASS_EV,
    )
    particles_before = particles.copy()

    splineboris = xt.SplineBoris(
        length=length,
        n_steps=n_steps,
        knl=[knl0],
        radiation_flag=1,
    )
    splineboris.track(particles)

    gamma = (particles_before.energy / particles_before.mass0)[0]
    gamma0 = particles_before.gamma0[0]
    rho_0 = brho / B_T
    mass0_kg = particles_before.mass0 * qe / clight**2
    r0 = qe**2 / (4 * np.pi * epsilon_0 * mass0_kg * clight**2)
    ps = (2 * r0 * clight * mass0_kg * clight**2 * gamma0**2 * gamma**2) / (3 * rho_0**2)
    expected_delta_e_ev = -ps * (length / clight) / qe
    tracked_delta_e_ev = ((particles.ptau - particles_before.ptau) * particles.p0c)[0]

    xo.assert_allclose(tracked_delta_e_ev, expected_delta_e_ev, rtol=5e-3, atol=0)


def test_splineboris_scale_b_does_not_scale_multipole_components():
    length = 1.2
    n_steps = 30
    knl = [2.0e-3, -1.0e-2]
    ksl = [-1.5e-3, 4.0e-3]

    el_scale_1 = xt.SplineBoris(
        length=length,
        n_steps=n_steps,
        knl=knl,
        ksl=ksl,
        scale_b=1.0,
    )
    el_scale_7 = xt.SplineBoris(
        length=length,
        n_steps=n_steps,
        knl=knl,
        ksl=ksl,
        scale_b=7.0,
    )

    p_scale_1 = xt.Particles(
        p0c=7e9,
        x=1.3e-3,
        px=2.1e-4,
        y=-0.7e-3,
        py=-1.2e-4,
        delta=3e-4,
    )
    p_scale_7 = p_scale_1.copy()

    xt.Line(elements=[el_scale_1]).track(p_scale_1)
    xt.Line(elements=[el_scale_7]).track(p_scale_7)

    xo.assert_allclose(p_scale_7.x, p_scale_1.x, rtol=0, atol=1e-15)
    xo.assert_allclose(p_scale_7.px, p_scale_1.px, rtol=0, atol=1e-15)
    xo.assert_allclose(p_scale_7.y, p_scale_1.y, rtol=0, atol=1e-15)
    xo.assert_allclose(p_scale_7.py, p_scale_1.py, rtol=0, atol=1e-15)
    xo.assert_allclose(p_scale_7.zeta, p_scale_1.zeta, rtol=0, atol=1e-15)


def test_splineboris_spline_and_multipole_fields_add_for_mean_radiation():
    length = 1.0
    n_steps = 100
    B_spline_T = 1.25
    B_multipole_T = 0.75
    B_total_T = B_spline_T + B_multipole_T
    p0c = 5e9
    brho = p0c / clight
    knl0 = B_multipole_T * length / brho

    by_h = [B_spline_T, 0, B_spline_T, 0, B_spline_T]

    particles = xt.Particles(
        p0c=p0c,
        px=1e-4,
        py=-1e-4,
        delta=0,
        mass0=xt.ELECTRON_MASS_EV,
    )
    particles_before = particles.copy()

    splineboris = xt.SplineBoris(
        length=length,
        n_steps=n_steps,
        by=(xt.Spline4(*by_h),),
        knl=[knl0],
        radiation_flag=1,
    )
    splineboris.track(particles)

    gamma = (particles_before.energy / particles_before.mass0)[0]
    gamma0 = particles_before.gamma0[0]
    rho_0 = brho / B_total_T
    mass0_kg = particles_before.mass0 * qe / clight**2
    r0 = qe**2 / (4 * np.pi * epsilon_0 * mass0_kg * clight**2)
    ps = (2 * r0 * clight * mass0_kg * clight**2 * gamma0**2 * gamma**2) / (3 * rho_0**2)
    expected_delta_e_ev = -ps * (length / clight) / qe
    tracked_delta_e_ev = ((particles.ptau - particles_before.ptau) * particles.p0c)[0]

    xo.assert_allclose(tracked_delta_e_ev, expected_delta_e_ev, rtol=5e-3, atol=0)


def test_splineboris_scale_b_scales_field_and_tracking(make_uniform_splineboris):
    scale_b = 2.5
    Bx = 0.03
    By = -0.07
    Bs = 0.01

    scaled = make_uniform_splineboris(
        Bx=Bx, By=By, Bs=Bs, n_steps=20, scale_b=scale_b)
    reference = make_uniform_splineboris(
        Bx=scale_b * Bx, By=scale_b * By, Bs=scale_b * Bs, n_steps=20)

    xo.assert_allclose(scaled.scale_b, scale_b, atol=0, rtol=0)
    xo.assert_allclose(
        scaled.get_field(1e-3, -2e-3, 0.4),
        reference.get_field(1e-3, -2e-3, 0.4),
        atol=1e-14,
        rtol=0,
    )

    particle_ref = xt.Particles(
        mass0=xt.ELECTRON_MASS_EV,
        q0=1.0,
        energy0=1e9,
    )

    p_scaled = particle_ref.copy()
    p_reference = particle_ref.copy()
    for pp in (p_scaled, p_reference):
        pp.x = 1e-3
        pp.y = -2e-3
        pp.px = 3e-4
        pp.py = -4e-4

    line_scaled = xt.Line(elements=[scaled])
    line_reference = xt.Line(elements=[reference])
    line_scaled.particle_ref = particle_ref.copy()
    line_reference.particle_ref = particle_ref.copy()

    line_scaled.track(p_scaled)
    line_reference.track(p_reference)

    xo.assert_allclose(p_scaled.x, p_reference.x, atol=1e-15, rtol=0)
    xo.assert_allclose(p_scaled.y, p_reference.y, atol=1e-15, rtol=0)
    xo.assert_allclose(p_scaled.px, p_reference.px, atol=1e-15, rtol=0)
    xo.assert_allclose(p_scaled.py, p_reference.py, atol=1e-15, rtol=0)
    xo.assert_allclose(p_scaled.zeta, p_reference.zeta, atol=1e-15, rtol=0)


def test_splineboris_backtrack_twiss_checks_s():
    def make_splineboris(length, scale=1.0):
        return xt.SplineBoris(
            bs=xt.Spline4(
                scale * 0.020, scale * 0.003, scale * 0.017,
                scale * -0.002, scale * 0.018),
            by=(xt.Spline4(
                scale * -0.010, scale * 0.004, scale * -0.012,
                scale * 0.001, scale * -0.011),),
            bx=(xt.Spline4(
                scale * 0.006, scale * -0.002, scale * 0.009,
                scale * 0.003, scale * 0.007),),
            length=length,
            n_steps=8,
        )

    splineboris_0 = make_splineboris(length=1.3, scale=1.0)
    splineboris_1 = make_splineboris(length=0.7, scale=-0.6)

    assert splineboris_0.has_backtrack
    assert splineboris_1.has_backtrack

    line = xt.Line(elements={
        'sb0': splineboris_0,
        'sb1': splineboris_1,
        'end': xt.Marker(),
    })
    line.particle_ref = xt.Particles(
        mass0=xt.ELECTRON_MASS_EV,
        q0=1.0,
        energy0=1e9,
    )
    line.build_tracker()

    tw_forward = line.twiss(
        method='4d',
        start='sb0',
        end='end',
        init_at='sb0',
        x=1.2e-3,
        px=2.0e-4,
        y=-0.8e-3,
        py=-3.0e-4,
        betx=1.0,
        bety=1.0,
    )
    tw_backtrack = line.twiss(
        method='4d',
        start='sb0',
        end='end',
        init=tw_forward,
        init_at='end',
    )

    xo.assert_allclose(
        tw_forward.s,
        [0.0, splineboris_0.length,
         splineboris_0.length + splineboris_1.length,
         splineboris_0.length + splineboris_1.length],
        atol=1e-14,
        rtol=0,
    )
    xo.assert_allclose(tw_backtrack.s, tw_forward.s, atol=1e-14, rtol=0)

    for name in ('sb0', 'sb1', 'end', '_end_point'):
        assert name in tw_forward.name
        assert name in tw_backtrack.name

    for column in ('x', 'px', 'y', 'py', 'delta'):
        xo.assert_allclose(
            tw_backtrack[column],
            tw_forward[column],
            atol=1e-12,
            rtol=0,
        )

    for column in ('betx', 'bety', 'alfx', 'alfy'):
        xo.assert_allclose(
            tw_backtrack[column],
            tw_forward[column],
            atol=1e-9,
            rtol=0,
        )


# Test some common field angles, as well as some unusual ones
@pytest.mark.parametrize('field_angle', [0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi, 4*np.pi/9, np.pi/7])
def test_splineboris_homogeneous_analytic(field_angle, make_uniform_splineboris):
    """
    Test the SplineBoris element with a homogeneous field, which has an analytic solution.
    Knowing the angle of the field, we can rotate our coordinates such that the field points in the y-direction.
    We then use helix geometry to calculate the end-point/angle of the particle.
    We then rotate back to the original coordinates and check this solution against the SplineBoris.
    """

    s_start = 0
    s_end = 1
    n_steps = 100

    # Field strength and orientation in the transverse plane
    B_0 = 0.1
    B_x = B_0 * np.cos(field_angle)
    B_y = B_0 * np.sin(field_angle)

    splineboris = make_uniform_splineboris(Bx=B_x, By=B_y, Bs=0, s_start=s_start, s_end=s_end, n_steps=n_steps)

    # Reference and test particle
    line = xt.Line(elements=[splineboris])
    line.particle_ref = xt.Particles(
        mass0=xt.ELECTRON_MASS_EV,
        q0=1.0,
        energy0=1e9,
    )

    p = line.particle_ref.copy()
    p.x = 1e-3  # 1 mm offset
    p.px = 1e-3  # small transverse momentum to create a visible helix

    # Analytic solution for the helix angle
    kin_xp = p.kin_xp[0]
    kin_yp = p.kin_yp[0]
    x = p.x[0]
    y = p.y[0]

    # Transform the coordinates to a frame where the field points in the y-direction:
    # In this frame, x' = dx/dz (where z is along the field direction)
    R = np.array([[np.sin(field_angle), -np.cos(field_angle)],
                  [np.cos(field_angle), np.sin(field_angle)]])
    x_rot, y_rot = R @ np.array([x, y])
    xp_rot, yp_rot = R @ np.array([kin_xp, kin_yp])
    
    q_C = abs(p.q0) * qe  # Coulomb
    p0_SI = p.p0c[0] * qe / clight  # (eV/c) -> kg m/s
    px_SI = p.kin_px[0] * p0_SI
    ps_SI = p.kin_ps[0] * p0_SI

    # In the rotated frame where B || y, p_perp is in (x,s)
    p_perp_SI = np.sqrt(px_SI**2 + ps_SI**2)
    rho = p_perp_SI / (q_C * B_0)

    assert rho > (s_end - s_start) * 2 / np.pi


    sqrt_term = np.sqrt(1.0 + xp_rot**2)

    # Two candidate centers (from helix geometry):
    # x_c = x0 ∓ rho/sqrt(1+xp0^2)
    # s_c = s0 ± rho*xp0/sqrt(1+xp0^2)
    x_c_plus  = x_rot - rho / sqrt_term
    s_c_plus  = s_start + rho * xp_rot / sqrt_term

    x_c_minus = x_rot + rho / sqrt_term
    s_c_minus = s_start - rho * xp_rot / sqrt_term

    def xp_from_center(xc, sc, x0, s0):
        # x' = dx/ds = -(s - s_c)/(x - x_c)
        return -(s0 - sc) / (x0 - xc)

    # Pick the center whose implied slope matches xp_rot best
    xp_pred_plus  = xp_from_center(x_c_plus,  s_c_plus,  x_rot, s_start)
    xp_pred_minus = xp_from_center(x_c_minus, s_c_minus, x_rot, s_start)

    if abs(xp_pred_plus - xp_rot) <= abs(xp_pred_minus - xp_rot):
        x_c, s_c = x_c_plus, s_c_plus
    else:
        x_c, s_c = x_c_minus, s_c_minus

    # Determine the correct branch for x(s) from the initial point (NOT from the center sign)
    x0_diff = x_rot - x_c
    s0_diff = s_start - s_c

    # Guard numerical noise
    rad0 = rho**2 - s0_diff**2
    if rad0 < -1e-15 * rho**2:
        raise ValueError(f"Initial point not on circle: rho^2-(s0-s_c)^2 = {rad0}")
    rad0 = max(0.0, rad0)
    sqrt0 = np.sqrt(rad0)

    sigma_branch = np.sign(x0_diff)
    if sigma_branch == 0:
        sigma_branch = 1.0

    # Sanity: reconstruct x0
    x0_recon = x_c + sigma_branch * sqrt0
    if abs(x0_recon - x_rot) > 1e-12:
        raise ValueError(
            f"Branch selection failed: x0_recon={x0_recon}, x0={x_rot}, "
            f"diff={x0_recon - x_rot}"
        )

    # Now compute end-point x(s_end), x'(s_end) consistently on the same branch
    s_diff = s_end - s_c
    rad_end = rho**2 - s_diff**2
    if rad_end < -1e-15 * rho**2:
        raise ValueError(f"s_end outside circle: rho^2-(s_end-s_c)^2 = {rad_end}")
    rad_end = max(0.0, rad_end)
    sqrt_end = np.sqrt(rad_end)

    x_end_rot = x_c + sigma_branch * sqrt_end
    x_diff = x_end_rot - x_c

    # x' = -(s-s_c)/(x-x_c)
    xp_end_rot = -s_diff / x_diff

    # --- Optional: robust phase change (wrapped to [-pi, pi]) ---
    initial_phase = np.arctan2(s0_diff, x0_diff)
    final_phase   = np.arctan2(s_diff,  x_diff)
    phase_change  = np.arctan2(np.sin(final_phase - initial_phase),
                            np.cos(final_phase - initial_phase))

    # y_end_rot and yp_end_rot (your existing formulas)
    y_end_rot  = y_rot + yp_rot * x0_diff * phase_change
    yp_end_rot = yp_rot * x0_diff / x_diff

    
    # Transform back to original (x, y) coordinates
    R_inv = np.linalg.inv(R)  # Inverse rotation (transpose of orthogonal matrix)
    x_final, y_final = R_inv @ np.array([x_end_rot, y_end_rot])
    xp_final, yp_final = R_inv @ np.array([xp_end_rot, yp_end_rot])
    
    # Track the particle with SplineBoris
    line.track(p)
    x_end_splineboris = p.x[0]
    y_end_splineboris = p.y[0]
    xp_final_splineboris = p.kin_xp[0]
    yp_final_splineboris = p.kin_yp[0]

    xo.assert_allclose(x_final, x_end_splineboris, atol=1e-12, rtol=1e-5)
    xo.assert_allclose(y_final, y_end_splineboris, atol=1e-12, rtol=1e-5)
    xo.assert_allclose(xp_final, xp_final_splineboris, atol=1e-12, rtol=1e-5)
    xo.assert_allclose(yp_final, yp_final_splineboris, atol=1e-12, rtol=1e-5)



# Test some common field angles, as well as some unusual ones
@pytest.mark.parametrize('field_angle', [0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi, 4*np.pi/9, np.pi/7])
def test_splineboris_homogeneous_rbend(field_angle, make_uniform_splineboris):
    """
    Test the SplineBoris element with a homogeneous field against the RBend.
    """

    s_start = 0
    s_end = 1
    length = s_end - s_start
    n_steps = 100

    # Field strength and orientation in the transverse plane
    B_0 = 0.1
    B_x = B_0 * np.cos(field_angle)
    B_y = B_0 * np.sin(field_angle)

    splineboris = make_uniform_splineboris(Bx=B_x, By=B_y, Bs=0, s_start=s_start, s_end=s_end, n_steps=n_steps)

    # Reference and test particle
    line_splineboris = xt.Line(elements=[splineboris])
    line_splineboris.particle_ref = xt.Particles(
        mass0=xt.ELECTRON_MASS_EV,
        q0=1.0,
        energy0=1e9,
    )

    p_splineboris = line_splineboris.particle_ref.copy()
    p_splineboris.x = 1e-3
    p_splineboris.px = 1e-3

    p_rbend = p_splineboris.copy()
    p_rbend.x = 1e-3
    p_rbend.px = 1e-3

    k0 =  B_0 * clight / p_rbend.p0c[0]

    edge_model = 'suppressed'       # Ignore the edge effects
    rot_s_rad = field_angle-np.pi/2 # For field_angle = 0, the field is in the x-direction. To have the bend reflect this, we need to rotate the coordinate system in the opposite direction.
    b_rbend = xt.RBend(k0=k0, k0_from_h=False, length_straight=length, angle=0, edge_entry_angle=0, edge_exit_angle=0, rot_s_rad=rot_s_rad)
    b_rbend.edge_entry_model = edge_model
    b_rbend.edge_exit_model = edge_model
    b_rbend.model = 'bend-kick-bend'

    line_rbend = xt.Line(elements=[b_rbend])
    line_rbend.particle_ref = p_rbend

    line_rbend.track(p_rbend)
    x_end_rbend = p_rbend.x[0]
    y_end_rbend = p_rbend.y[0]
    px_end_rbend = p_rbend.kin_px[0]
    py_end_rbend = p_rbend.kin_py[0]

    # Track the particle with SplineBoris
    line_splineboris.track(p_splineboris)
    x_end_splineboris = p_splineboris.x[0]
    y_end_splineboris = p_splineboris.y[0]
    px_final_splineboris = p_splineboris.kin_px[0]
    py_final_splineboris = p_splineboris.kin_py[0]

    xo.assert_allclose(x_end_rbend, x_end_splineboris, atol=1e-12, rtol=1e-5)
    xo.assert_allclose(y_end_rbend, y_end_splineboris, atol=1e-12, rtol=1e-5)
    xo.assert_allclose(px_end_rbend, px_final_splineboris, atol=1e-12, rtol=1e-5)
    xo.assert_allclose(py_end_rbend, py_final_splineboris, atol=1e-12, rtol=1e-5)


def test_splineboris_homogeneous_rbend_radiation( make_uniform_splineboris):
    """
    Test the SplineBoris element with a homogeneous field against the RBend.
    """
    field_angle=0
    s_start = 0
    s_end = 2
    length = s_end - s_start
    n_steps = 100

    # Field strength and orientation in the transverse plane
    B_0 = 2.0  #(0.1 passes, energy loss too low)
    B_x = B_0 * np.cos(field_angle)
    B_y = B_0 * np.sin(field_angle)

    splineboris = make_uniform_splineboris(Bx=B_x, By=B_y, Bs=0, s_start=s_start, s_end=s_end, n_steps=n_steps,radiation_flag=1)

    # Reference and test particle
    line_splineboris = xt.Line(elements=[splineboris])
    line_splineboris.particle_ref = xt.Particles(
        mass0=xt.ELECTRON_MASS_EV,
        q0=1.0,
        energy0=20e9,
    )

    p_splineboris = line_splineboris.particle_ref.copy()
    p_splineboris.x = 1e-3
    p_splineboris.px = 1e-3

    p_rbend = p_splineboris.copy()
    p_rbend.x = 1e-3
    p_rbend.px = 1e-3

    k0 =  B_0 * clight / p_rbend.p0c[0]

    edge_model = 'suppressed'       # Ignore the edge effects
    rot_s_rad = field_angle-np.pi/2 # For field_angle = 0, the field is in the x-direction. To have the bend reflect this, we need to rotate the coordinate system in the opposite direction.
    b_rbend = xt.RBend(k0=k0, k0_from_h=False, length_straight=length, angle=0, edge_entry_angle=0, edge_exit_angle=0, rot_s_rad=rot_s_rad,radiation_flag=1)
    b_rbend.edge_entry_model = edge_model
    b_rbend.edge_exit_model = edge_model
    b_rbend.model = 'bend-kick-bend'
    b_rbend.num_multipole_kicks = 1000   ## Convergence

    line_rbend = xt.Line(elements=[b_rbend])

    line_splineboris.configure_radiation(model='mean')
    line_rbend.configure_radiation(model='mean')

    line_rbend.particle_ref = p_rbend
    line_rbend.track(p_rbend)
    x_end_rbend = p_rbend.x[0]
    y_end_rbend = p_rbend.y[0]
    px_end_rbend = p_rbend.kin_px[0]
    py_end_rbend = p_rbend.kin_py[0]

    # Track the particle with SplineBoris
    line_splineboris.track(p_splineboris)
    x_end_splineboris = p_splineboris.x[0]
    y_end_splineboris = p_splineboris.y[0]
    px_final_splineboris = p_splineboris.kin_px[0]
    py_final_splineboris = p_splineboris.kin_py[0]

    xo.assert_allclose(x_end_rbend, x_end_splineboris, atol=1e-12, rtol=1e-5)
    xo.assert_allclose(y_end_rbend, y_end_splineboris, atol=1e-12, rtol=1e-5)
    xo.assert_allclose(px_end_rbend, px_final_splineboris, atol=1e-12, rtol=1e-5)
    xo.assert_allclose(py_end_rbend, py_final_splineboris, atol=1e-12, rtol=1e-5)


def test_splineboris_solenoid_vs_variable_solenoid(solenoid_field, solenoid_vs_varsol_fit_pars_df):
    """
    Test SplineBoris element against VariableSolenoid for a solenoid field.

    This test creates a solenoid field, fits it with polynomial splines, tracks particles
    through both SplineBoris and VariableSolenoid, and compares the trajectories.
    """
    # Set basic parameters
    interval = SOLENOID_INTERVAL
    multipole_order = SOLENOID_MULTIPOLE_ORDER
    n_steps = SOLENOID_N_STEPS

    # Make initial particles
    delta = np.array([0, 4])
    p0 = xt.Particles(mass0=xt.ELECTRON_MASS_EV, q0=1,
                    energy0=45.6e6,  # 45.6 MeV
                    x=1e-3,  # Start slightly off-axis
                    px=-1e-3*(1+delta),
                    y=1e-3,
                    delta=delta)

    # Make solenoid field instance
    sf = solenoid_field

    # Build solenoid using SplineBorisSequence - automatically creates one SplineBoris
    # element per polynomial piece with n_steps based on the data point count
    df_fit_pars = solenoid_vs_varsol_fit_pars_df
    seq = SplineBorisSequence(
        df_fit_pars=df_fit_pars,
        multipole_order=multipole_order,
        steps_per_point=1,  # one integration step per data point
    )

    # Get the Line of SplineBoris elements and track
    line_splineboris = seq.to_line()
    line_splineboris.build_tracker()
    p_splineboris = p0.copy()
    line_splineboris.track(p_splineboris, turn_by_turn_monitor='ONE_TURN_EBE')
    mon_splineboris = line_splineboris.record_last_track

    # --- VariableSolenoid reference (paraxial approximation, on-axis Bz only) ---
    z_axis_ref = np.linspace(0, interval, n_steps)
    # Get on-axis Bz
    Bz_axis = sf.get_field(0 * z_axis_ref, 0 * z_axis_ref, z_axis_ref)[2]
    P0_J = p0.p0c[0] * qe / clight
    brho = P0_J / qe / p0.q0
    ks = Bz_axis / brho
    ks_entry = ks[:-1]
    ks_exit = ks[1:]
    dz = z_axis_ref[1] - z_axis_ref[0]
    line_varsol = xt.Line(elements=[
        xt.VariableSolenoid(length=dz, ks_profile=[ks_entry[ii], ks_exit[ii]])
        for ii in range(len(z_axis_ref) - 1)
    ])
    line_varsol.build_tracker()
    p_varsol = p0.copy()
    line_varsol.track(p_varsol, turn_by_turn_monitor='ONE_TURN_EBE')
    mon_varsol = line_varsol.record_last_track

    # Define check points in the solenoid region
    z_check = sf.z0 + sf.L * np.linspace(-2, 2, 1001)

    # Compare trajectories for each particle
    n_part = mon_splineboris.x.shape[0]
    for i_part in range(n_part):

        # VariableSolenoid trajectory derivatives
        s_varsol = 0.5 * (mon_varsol.s[i_part, :-1] + mon_varsol.s[i_part, 1:])
        dx_ds_varsol = np.diff(mon_varsol.x[i_part, :]) / np.diff(mon_varsol.s[i_part, :])
        dy_ds_varsol = np.diff(mon_varsol.y[i_part, :]) / np.diff(mon_varsol.s[i_part, :])

        # SplineBoris trajectory derivatives
        s_splineboris = 0.5 * (mon_splineboris.s[i_part, :-1] + mon_splineboris.s[i_part, 1:])
        dx_ds_splineboris = np.diff(mon_splineboris.x[i_part, :]) / np.diff(mon_splineboris.s[i_part, :])
        dy_ds_splineboris = np.diff(mon_splineboris.y[i_part, :]) / np.diff(mon_splineboris.s[i_part, :])

        # Interpolate at check points
        dx_ds_splineboris_check = np.interp(z_check, s_splineboris, dx_ds_splineboris)
        dy_ds_splineboris_check = np.interp(z_check, s_splineboris, dy_ds_splineboris)

        dx_ds_varsol_check = np.interp(z_check, s_varsol, dx_ds_varsol)
        dy_ds_varsol_check = np.interp(z_check, s_varsol, dy_ds_varsol)

        # Assert that SplineBoris matches the VariableSolenoid reference
        xo.assert_allclose(dx_ds_splineboris_check, dx_ds_varsol_check, rtol=0,
                atol=2.8e-2 * (np.max(dx_ds_varsol_check) - np.min(dx_ds_varsol_check)))
        xo.assert_allclose(dy_ds_splineboris_check, dy_ds_varsol_check, rtol=0,
                atol=2.8e-2 * (np.max(dy_ds_varsol_check) - np.min(dy_ds_varsol_check)))



def test_splineboris_undulator_vs_boris_spatial(undulator_fit_pars_df, make_segment_field):
    """
    Build a lightweight undulator from spline-fit parameters using SplineBorisSequence
    and check that tracking with SplineBoris and BorisSpatialIntegrator gives consistent
    end coordinates.
    """

    # ------------------------------------------------------------------
    # Load fit parameters and build undulator using SplineBorisSequence
    # ------------------------------------------------------------------
    multipole_order = 3

    df = undulator_fit_pars_df

    # Build undulator using SplineBorisSequence
    seq = SplineBorisSequence(
        df_fit_pars=df,
        multipole_order=multipole_order,
        steps_per_point=1,
    )

    line_spline = seq.to_line()

    # This undulator is part of the SLS, so we use the nominal energy of the SLS.
    p_ref = xt.Particles(mass0=xt.ELECTRON_MASS_EV, q0=1, p0c=2.7e9)
    line_spline.particle_ref = p_ref.copy()

    p_spline = line_spline.particle_ref.copy()
    p_spline.x = 1e-3
    p_spline.px = 1e-4
    p_spline.y = 0.5e-3
    p_spline.py = -0.5e-4

    line_spline.track(p_spline)

    # ------------------------------------------------------------------
    # Build a parallel undulator line using BorisSpatialIntegrator
    # Extract Hermite parameters from SplineBorisSequence elements
    # ------------------------------------------------------------------
    boris_elems = []
    for elem, s_start, s_end in zip(seq.elements, seq.s_starts, seq.s_ends):
        bs = [elem.bs[i] for i in range(5)]
        by = [
            [elem.by[i, j] for j in range(5)]
            for i in range(multipole_order)
        ]
        bx = [
            [elem.bx[i, j] for j in range(5)]
            for i in range(multipole_order)
        ]
        L = float(elem.length)
        field_i = make_segment_field(
            bs,
            by,
            bx,
            L,
            multipole_order,
            s_start=float(s_start),
        )

        boris_elems.append(
            xt.BorisSpatialIntegrator(
                fieldmap_callable=field_i,
                s_start=float(s_start),
                s_end=float(s_end),
                n_steps=int(elem.n_steps),
            )
        )

    line_boris = xt.Line(elements=boris_elems)
    line_boris.particle_ref = p_ref.copy()

    p_boris = line_boris.particle_ref.copy()
    p_boris.x = 1e-3
    p_boris.px = 1e-4
    p_boris.y = 0.5e-3
    p_boris.py = -0.5e-4

    line_boris.track(p_boris)

    # ------------------------------------------------------------------
    # Compare end coordinates
    # ------------------------------------------------------------------
    xo.assert_allclose(p_spline.x, p_boris.x, rtol=1e-12, atol=5e-11)
    xo.assert_allclose(p_spline.px, p_boris.px, rtol=1e-12, atol=5e-11)
    xo.assert_allclose(p_spline.y, p_boris.y, rtol=1e-12, atol=5e-11)
    xo.assert_allclose(p_spline.py, p_boris.py, rtol=1e-12, atol=5e-11)
    xo.assert_allclose(p_spline.zeta, p_boris.zeta, rtol=1e-12, atol=5e-11)
    xo.assert_allclose(p_spline.delta, p_boris.delta, rtol=1e-12, atol=5e-11)



def test_splineboris_rotated_undulator_vs_boris_spatial(undulator_rotated_fit_pars_df, undulator_fit_pars_df, make_segment_field):
    '''
    Rotate the field map by 90 degrees and check that the fit parameters obey the rotation rule:
    Bx_rotated == By_original,
    By_rotated == -Bx_original,
    Bs_rotated == Bs_original
    '''

    # ------------------------------------------------------------------
    # Load fit parameters and build undulator using SplineBorisSequence
    # ------------------------------------------------------------------
    multipole_order = 3

    df = undulator_rotated_fit_pars_df

    # ------------------------------------------------------------------
    # Check that the fit parameters obey the rotation rule:
    #   Bx_rotated == By_original,  By_rotated == -Bx_original,
    #   Bs_rotated == Bs_original
    # ------------------------------------------------------------------
    df_orig = undulator_fit_pars_df

    # Bx_rotated coefficients should equal By_original coefficients
    for der in range(multipole_order):
        rot_vals = np.array(df.loc[('Bx', der), 'param_value'].values, dtype=float)
        orig_vals = np.array(df_orig.loc[('By', der), 'param_value'].values, dtype=float)
        assert len(rot_vals) == len(orig_vals), (
            f"Bx_rot vs By_orig length mismatch for der={der}")
        xo.assert_allclose(rot_vals, orig_vals, atol=1e-15, rtol=0)

    # By_rotated coefficients should equal -Bx_original coefficients
    for der in range(multipole_order):
        rot_vals = np.array(df.loc[('By', der), 'param_value'].values, dtype=float)
        orig_vals = np.array(df_orig.loc[('Bx', der), 'param_value'].values, dtype=float)
        assert len(rot_vals) == len(orig_vals), (
            f"By_rot vs Bx_orig length mismatch for der={der}")
        xo.assert_allclose(rot_vals, -orig_vals, atol=1e-15, rtol=0)

    # Bs_rotated coefficients should equal Bs_original coefficients
    rot_vals = np.array(df.loc[('Bs', 0), 'param_value'].values, dtype=float)
    orig_vals = np.array(df_orig.loc[('Bs', 0), 'param_value'].values, dtype=float)
    xo.assert_allclose(rot_vals, orig_vals, atol=1e-15, rtol=0)

    # Build undulator using SplineBorisSequence
    seq = SplineBorisSequence(
        df_fit_pars=df,
        multipole_order=multipole_order,
        steps_per_point=1,
    )

    line_splineboris = seq.to_line()

    # This undulator is part of the SLS, so we use the nominal energy of the SLS.
    p_ref = xt.Particles(mass0=xt.ELECTRON_MASS_EV, q0=1, p0c=2.7e9)
    line_splineboris.particle_ref = p_ref.copy()

    p_splineboris = line_splineboris.particle_ref.copy()
    p_splineboris.x = 1e-3
    p_splineboris.px = 1e-4
    p_splineboris.y = 0.5e-3
    p_splineboris.py = -0.5e-4

    line_splineboris.track(p_splineboris)

    # ------------------------------------------------------------------
    # Build a parallel undulator line using BorisSpatialIntegrator
    # Extract parameters from SplineBorisSequence elements
    # ------------------------------------------------------------------
    boris_elems = []
    for elem, s_start, s_end in zip(seq.elements, seq.s_starts, seq.s_ends):
        bs = [elem.bs[i] for i in range(5)]
        by = [
            [elem.by[i, j] for j in range(5)]
            for i in range(multipole_order)
        ]
        bx = [
            [elem.bx[i, j] for j in range(5)]
            for i in range(multipole_order)
        ]
        L = float(elem.length)
        field_i = make_segment_field(
            bs,
            by,
            bx,
            L,
            multipole_order,
            s_start=float(s_start),
        )

        boris_elems.append(
            xt.BorisSpatialIntegrator(
                fieldmap_callable=field_i,
                s_start=float(s_start),
                s_end=float(s_end),
                n_steps=int(elem.n_steps),
            )
        )

    line_boris = xt.Line(elements=boris_elems)
    line_boris.particle_ref = p_ref.copy()

    p_boris = line_boris.particle_ref.copy()
    p_boris.x = 1e-3
    p_boris.px = 1e-4
    p_boris.y = 0.5e-3
    p_boris.py = -0.5e-4

    line_boris.track(p_boris)

    # ------------------------------------------------------------------
    # Compare end coordinates
    # ------------------------------------------------------------------
    xo.assert_allclose(p_splineboris.x, p_boris.x, rtol=1e-12, atol=5e-11)
    xo.assert_allclose(p_splineboris.px, p_boris.px, rtol=1e-12, atol=5e-11)
    xo.assert_allclose(p_splineboris.y, p_boris.y, rtol=1e-12, atol=5e-11)
    xo.assert_allclose(p_splineboris.py, p_boris.py, rtol=1e-12, atol=5e-11)
    xo.assert_allclose(p_splineboris.zeta, p_boris.zeta, rtol=1e-12, atol=5e-11)
    xo.assert_allclose(p_splineboris.delta, p_boris.delta, rtol=1e-12, atol=5e-11)



@fix_random_seed(645284)
def test_splineboris_bend_radiation(make_uniform_splineboris):
    """
    Test synchrotron radiation in SplineBoris element.

    This test creates a SplineBoris element with a uniform dipole field (constant By),
    tracks particles with both average and quantum radiation models, and compares
    the energy loss against theoretical predictions from the Larmor formula.
    """
    # Dipole parameters
    L_bend = 1.0  # [m]
    B_T = 2.0     # [T] - dipole field strength

    # Create test particles (5 GeV electrons)
    n_particles = 100000
    particles_mean = xt.Particles(
        p0c=5e9,  # 5 GeV
        x=np.zeros(n_particles),
        px=1e-4,
        py=-1e-4,
        delta=0,
        mass0=xt.ELECTRON_MASS_EV,
    )

    particles_mean_0 = particles_mean.copy()
    gamma = (particles_mean.energy / particles_mean.mass0)[0]
    gamma0 = particles_mean.gamma0[0]
    particles_qntm_0 = particles_mean.copy()
    particles_qntm_kick_0 = particles_mean.copy()

    # Calculate bend angle from field
    P0_J = particles_mean.p0c[0] / clight * qe
    h_bend = B_T * qe / P0_J
    theta_bend = h_bend * L_bend
    rho_0 = L_bend / theta_bend  # bending radius

    # Create SplineBoris element with uniform By field (dipole)
    # For a dipole, we need constant By = B_T
    s_start = 0.0
    s_end = L_bend
    n_steps = 100

    # Create SplineBoris elements with radiation
    splineboris_mean = make_uniform_splineboris(Bx=0, By=B_T, Bs=0, s_start=s_start, s_end=s_end, n_steps=n_steps, radiation_flag=1)
    splineboris_qntm = make_uniform_splineboris(Bx=0, By=B_T, Bs=0, s_start=s_start, s_end=s_end, n_steps=n_steps, radiation_flag=2)
    splineboris_qntm_kick = make_uniform_splineboris(Bx=0, By=B_T, Bs=0, s_start=s_start, s_end=s_end, n_steps=n_steps, radiation_flag=3)

    # Initialize random number generators
    particles_mean_0._init_random_number_generator()
    particles_qntm_0._init_random_number_generator()
    particles_qntm_kick_0._init_random_number_generator()

    dct_mean_before = particles_mean_0.to_dict()

    # Track particles
    splineboris_mean.track(particles_mean_0)
    splineboris_qntm.track(particles_qntm_0)
    splineboris_qntm_kick.track(particles_qntm_kick_0)

    dct_mean = particles_mean_0.to_dict()
    dct_qntm = particles_qntm_0.to_dict()
    dct_qntm_kick = particles_qntm_kick_0.to_dict()

    # Test 1: Average and stochastic models should give same mean energy loss
    xo.assert_allclose(dct_mean['delta'], np.mean(dct_qntm['delta']),
                       atol=0, rtol=5e-3)
    xo.assert_allclose(dct_mean['delta'], np.mean(dct_qntm_kick['delta']),
                       atol=0, rtol=5e-3)

    # Test 2: Compare energy loss against Larmor formula
    mass0_kg = dct_mean['mass0'] * qe / clight**2
    r0 = qe**2 / (4 * np.pi * epsilon_0 * mass0_kg * clight**2)
    Ps = (2 * r0 * clight * mass0_kg * clight**2 * gamma0**2 * gamma**2) / (3 * rho_0**2)  # [W]

    Delta_E_eV = -Ps * (L_bend / clight) / qe  # Theoretical energy loss
    Delta_E_qntm = (dct_mean['pzeta'] - dct_mean_before['pzeta']) * dct_mean['beta0'] * dct_mean['p0c']  # Tracked energy loss

    # Allow ~0.5% tolerance due to integration steps
    xo.assert_allclose(Delta_E_eV, np.mean(Delta_E_qntm), atol=0, rtol=5e-3)

    # Test 3: Check photon statistics using internal logging
    line = xt.Line(elements=[
        xt.Drift(length=1.0),
        make_uniform_splineboris(Bx=0.0, By=B_T, Bs=0.0, s_start=s_start, s_end=s_end, n_steps=n_steps),
        xt.Drift(length=1.0),
        make_uniform_splineboris(Bx=0.0, By=B_T, Bs=0.0, s_start=s_start, s_end=s_end, n_steps=n_steps),
    ])
    
    line.build_tracker()
    line.configure_radiation(model='quantum')

    sum_photon_energy = 0
    sum_photon_energy_sq = 0
    tot_n_recorded = 0

    for _ in range(10):
        record_capacity = int(10e6)
        record = line.start_internal_logging_for_elements_of_type(
            xt.SplineBoris, capacity=record_capacity
        )
        particles_test = particles_mean_0.copy()
        particles_test_before = particles_test.copy()
        line.track(particles_test)

        Delta_E_test = (particles_test.ptau - particles_test_before.ptau) * particles_test.p0c
        n_recorded = record._index.num_recorded
        assert n_recorded < record_capacity

        # Verify energy conservation: particle energy loss = photon energy
        xo.assert_allclose(
            -np.sum(Delta_E_test),
            np.sum(record.photon_energy[:n_recorded]),
            atol=0, rtol=1e-6,
        )

        sum_photon_energy += np.sum(record.photon_energy[:n_recorded])
        sum_photon_energy_sq += np.sum(record.photon_energy[:n_recorded]**2)
        tot_n_recorded += n_recorded

    # Compute theoretical photon statistics
    p0_J = particles_mean_0.p0c[0] / clight * qe
    B_T_actual = p0_J / qe / rho_0
    mass_0_kg = particles_mean_0.mass0 * qe / clight**2
    E_crit_J = 3 * qe * hbar * gamma**2 * B_T_actual / (2 * mass_0_kg)

    E_ave_J = 8 * np.sqrt(3) / 45 * E_crit_J
    E_ave_eV = E_ave_J / qe

    E_sq_ave_J = 11 / 27 * E_crit_J**2
    E_sq_ave_eV = E_sq_ave_J / qe**2

    mean_photon_energy = sum_photon_energy / tot_n_recorded
    mean_photon_energy_sq = sum_photon_energy_sq / tot_n_recorded
    std_photon_energy = np.sqrt(mean_photon_energy_sq - mean_photon_energy**2)

    xo.assert_allclose(mean_photon_energy, E_ave_eV, rtol=1e-2, atol=0)
    xo.assert_allclose(std_photon_energy, np.sqrt(E_sq_ave_eV - E_ave_eV**2), rtol=2e-3, atol=0)

    line.configure_radiation(model='quantum-kick')
    record = line.start_internal_logging_for_elements_of_type(
        xt.SplineBoris, capacity=record_capacity
    )
    particles_test = particles_mean_0.copy()
    particles_test_before = particles_test.copy()
    line.track(particles_test)

    Delta_E_test = (particles_test.ptau - particles_test_before.ptau) * particles_test.p0c
    assert -np.sum(Delta_E_test) > 0
    assert record._index.num_recorded == 0



def test_splineboris_variable_solenoid_radiation(solenoid_field, solenoid_vs_varsol_fit_pars_df):

    delta=np.array([0, 4])
    p0 = xt.Particles(mass0=xt.ELECTRON_MASS_EV, q0=1,
                    energy0=45.6e9,
                    x=[-5e-3, -5e-3], px=-1e-3*(1+delta), y=5e-3,
                    delta=delta)

    sf = solenoid_field

    # --- SplineBoris tracking ---
    df_fit_pars = solenoid_vs_varsol_fit_pars_df

    seq = SplineBorisSequence(
        df_fit_pars=df_fit_pars,
        multipole_order=SOLENOID_MULTIPOLE_ORDER,
        steps_per_point=1,
    )

    line_boris = seq.to_line()
    line_boris.build_tracker()
    line_boris.configure_radiation(model='mean')

    p_boris = p0.copy()
    line_boris.track(p_boris, turn_by_turn_monitor='ONE_TURN_EBE')
    mon_boris = line_boris.record_last_track

    # Compute dE/ds from SplineBoris ptau (central differences)
    dE_ds_boris = 0 * mon_boris.ptau
    dE_ds_boris[:, 1:-1] = -((mon_boris.ptau[:, 2:] - mon_boris.ptau[:, :-2])
                              / (mon_boris.s[:, 2:] - mon_boris.s[:, :-2])
                              * p_boris.energy0[0])

    # --- VariableSolenoid reference ---
    z_axis = np.linspace(0, SOLENOID_INTERVAL, SOLENOID_Z_POINT_COUNT)
    Bz_axis = sf.get_field(0 * z_axis, 0 * z_axis, z_axis)[2]

    P0_J = p0.p0c[0] * qe / clight
    brho = P0_J / qe / p0.q0

    ks = Bz_axis / brho
    ks_entry = ks[:-1]
    ks_exit = ks[1:]

    dz = z_axis[1]-z_axis[0]

    line_varsol = xt.Line(elements=[xt.VariableSolenoid(length=dz,
                                        ks_profile=[ks_entry[ii], ks_exit[ii]])
                                for ii in range(len(z_axis)-1)])
    line_varsol.build_tracker()
    line_varsol.configure_radiation(model='mean')

    p_xt = p0.copy()
    line_varsol.track(p_xt, turn_by_turn_monitor='ONE_TURN_EBE')
    mon = line_varsol.record_last_track

    p_xt = p0.copy()
    line_varsol.configure_radiation(model=None)
    line_varsol.track(p_xt, turn_by_turn_monitor='ONE_TURN_EBE')
    mon_no_rad = line_varsol.record_last_track

    Bz_mid = 0.5 * (Bz_axis[:-1] + Bz_axis[1:])
    Bz_mon = 0 * Bz_axis
    Bz_mon[1:] = Bz_mid

    # Wolsky Eq. 3.114
    Ax = -0.5 * Bz_mon * mon.y
    Ay =  0.5 * Bz_mon * mon.x

    # Wolsky Eq. 2.74
    ax_ref = Ax * p0.q0 * qe / P0_J
    ay_ref = Ay * p0.q0 * qe / P0_J

    dx_ds = np.diff(mon.x, axis=1) / np.diff(mon.s, axis=1)
    dy_ds = np.diff(mon.y, axis=1) / np.diff(mon.s, axis=1)

    dE_ds = 0*mon.ptau
    # Central differences
    dE_ds[:, 1:-1] = -((mon.ptau[:, 2:] - mon.ptau[:, :-2]) / (mon.s[:, 2:] - mon.s[:, :-2])
                            * p_xt.energy0[0])

    emitted_dpx = -(np.diff(mon.kin_px, axis=1) - np.diff(mon_no_rad.kin_px, axis=1))
    emitted_dpy = -(np.diff(mon.kin_py, axis=1) - np.diff(mon_no_rad.kin_py, axis=1))

    # --- Comparisons ---
    z_check = sf.z0 + sf.L * np.linspace(-2, 2, 1001)

    for i_part in range(len(delta)):

        # SplineBoris data
        s_boris_mid = 0.5 * (mon_boris.s[i_part, :-1] + mon_boris.s[i_part, 1:])
        dx_ds_boris = np.diff(mon_boris.x[i_part, :]) / np.diff(mon_boris.s[i_part, :])
        dy_ds_boris = np.diff(mon_boris.y[i_part, :]) / np.diff(mon_boris.s[i_part, :])

        # VariableSolenoid data
        s_xsuite = 0.5 * (mon.s[i_part, :-1] + mon.s[i_part, 1:])
        dx_ds_xsuite = np.diff(mon.x[i_part, :]) / np.diff(mon.s[i_part, :])
        dy_ds_xsuite = np.diff(mon.y[i_part, :]) / np.diff(mon.s[i_part, :])
        dE_ds_xsuite = dE_ds[i_part, :]

        dx_ds_xsuite_check = np.interp(z_check, s_xsuite, dx_ds_xsuite)
        dy_ds_xsuite_check = np.interp(z_check, s_xsuite, dy_ds_xsuite)
        dE_ds_xsuite_check = np.interp(z_check, mon.s[i_part, :], dE_ds_xsuite)

        dx_ds_boris_check = np.interp(z_check, s_boris_mid, dx_ds_boris)
        dy_ds_boris_check = np.interp(z_check, s_boris_mid, dy_ds_boris)
        dE_ds_boris_check = np.interp(z_check, mon_boris.s[i_part, :],
                                      dE_ds_boris[i_part, :])

        this_emitted_dpx = emitted_dpx[i_part, :]
        this_emitted_dpy = emitted_dpy[i_part, :]
        this_dE_ds = dE_ds[i_part, :]
        this_dx_ds = dx_ds[i_part, :]
        this_dy_ds = dy_ds[i_part, :]

        xo.assert_allclose(dx_ds_xsuite_check, dx_ds_boris_check, rtol=0,
                atol=2.8e-2 * (np.max(dx_ds_boris_check) - np.min(dx_ds_boris_check)))
        xo.assert_allclose(dy_ds_xsuite_check, dy_ds_boris_check, rtol=0,
                atol=2.8e-2 * (np.max(dy_ds_boris_check) - np.min(dy_ds_boris_check)))
        xo.assert_allclose(dE_ds_xsuite_check, dE_ds_boris_check, rtol=0,
                atol=2.5e-2 * (np.max(dE_ds_boris_check) - np.min(dE_ds_boris_check)))

        xo.assert_allclose(ax_ref[i_part, :], mon.ax[i_part, :],
                        rtol=0, atol=np.max(np.abs(ax_ref)*3e-2))
        xo.assert_allclose(ay_ref[i_part, :], mon.ay[i_part, :],
                        rtol=0, atol=np.max(np.abs(ay_ref)*3e-2))

        xo.assert_allclose(this_emitted_dpx,
                0.5 * (this_dE_ds[:-1] + this_dE_ds[1:]) * this_dx_ds * np.diff(mon.s[i_part, :])/p0.p0c[0],
                rtol=0, atol=2e-2 * (np.max(this_emitted_dpx) - np.min(this_emitted_dpx)))
        xo.assert_allclose(this_emitted_dpy,
                0.5 * (this_dE_ds[:-1] + this_dE_ds[1:]) * this_dy_ds * np.diff(mon.s[i_part, :])/p0.p0c[0],
                rtol=0, atol=5e-2 * (np.max(this_emitted_dpy) - np.min(this_emitted_dpy)))



# Use the same test cases as in test_spin.py
COMMON_TEST_CASES = [
    {
        'case': {
            'x': 0.001,
            'px': 1e-05,
            'y': 0.002,
            'py': 2e-05,
            'delta': 0.001,
            'spin_x': 0.1,
            'spin_z': 0.2,
        },
        'id': 'base'
    },
    {
        'case': {
            'x': 0.001,
            'px': 1e-05,
            'y': 0.002,
            'py': 2e-05,
            'delta': -0.01,
            'spin_x': 0.1,
            'spin_z': 0.2,
        },
        'id': 'delta=-0.01'
    },
    {
        'case': {
            'x': 0.001,
            'px': 1e-05,
            'y': 0.002,
            'py': 2e-05,
            'delta': -0.005,
            'spin_x': 0.1,
            'spin_z': 0.2,
        },
        'id': 'delta=-0.005'
    },
    {
        'case': {
            'x': 0.001,
            'px': 1e-05,
            'y': 0.002,
            'py': 2e-05,
            'delta': 0,
            'spin_x': 0.1,
            'spin_z': 0.2,
        },
        'id': 'delta=0'
    },
    {
        'case': {
            'x': 0.001,
            'px': 1e-05,
            'y': 0.002,
            'py': 2e-05,
            'delta': 0.005,
            'spin_x': 0.1,
            'spin_z': 0.2,
        },
        'id': 'delta=0.005'
    },
    {
        'case': {
            'x': 0.001,
            'px': 1e-05,
            'y': 0.002,
            'py': 2e-05,
            'delta': 0.01,
            'spin_x': 0.1,
            'spin_z': 0.2,
        },
        'id': 'delta=0.01'
    },
    {
        'case': {
            'x': 0.001,
            'px': -0.03,
            'y': 0.002,
            'py': -0.02,
            'delta': 0.001,
            'spin_x': 0.1,
            'spin_z': 0.2,
        },
        'id': 'px=-0.03, py=-0.02'
    },
    {
        'case': {
            'x': 0.001,
            'px': -0.015,
            'y': 0.002,
            'py': -0.01,
            'delta': 0.001,
            'spin_x': 0.1,
            'spin_z': 0.2,
        },
        'id': 'px=-0.015, py=-0.01'
    },
    {
        'case': {
            'x': 0.001,
            'px': 0,
            'y': 0.002,
            'py': 0,
            'delta': 0.001,
            'spin_x': 0.1,
            'spin_z': 0.2,
        },
        'id': 'px=0, py=0'
    },
    {
        'case': {
            'x': 0.001,
            'px': 0.015,
            'y': 0.002,
            'py': 0.01,
            'delta': 0.001,
            'spin_x': 0.1,
            'spin_z': 0.2,
        },
        'id': 'px=0.015, py=0.01'
    },
    {
        'case': {
            'x': 0.001,
            'px': 0.03,
            'y': 0.002,
            'py': 0.02,
            'delta': 0.001,
            'spin_x': 0.1,
            'spin_z': 0.2,
        },
        'id': 'px=0.03, py=0.02'
    }
]
@pytest.mark.parametrize(
    'case,atol',
    list(zip(
        [case['case'].copy() for case in COMMON_TEST_CASES],
        [3e-8, 3e-8, 3e-8, 3e-8, 3e-8, 3e-8, 2e-5, 1e-5, 2e-8, 1e-5, 2e-5],
    )),
    ids=[case['id'] for case in COMMON_TEST_CASES],
)
def test_splineboris_spin_uniform_solenoid(case, atol, make_uniform_splineboris):
    case['spin_y'] = np.sqrt(1 - case['spin_x']**2 - case['spin_z']**2)

    p = xt.Particles(
        p0c=700e9, mass0=xt.ELECTRON_MASS_EV,
        anomalous_magnetic_moment=0.00115965218128,
        **case,
    )
    p_ref = p.copy()

    Bz_T = 0.05
    ks = Bz_T / (p.p0c[0] / clight / p.q0)

    length = 0.02
    s_start = 0
    s_end = length
    n_steps = 1000

    # --- xsuite UniformSolenoid reference ---
    env = xt.Environment()
    line_ref = env.new_line(
        components=[
            env.new('mysolenoid', xt.UniformSolenoid, length=length, ks=ks),
            env.new('mymarker', xt.Marker),
        ]
    )
    line_ref.configure_spin(spin_model='auto')
    line_ref.track(p_ref)

    splineboris = make_uniform_splineboris(Bx=0, By=0, Bs=Bz_T, s_start=s_start, s_end=s_end, n_steps=n_steps)

    line_splineboris = xt.Line(elements=[splineboris])
    line_splineboris.particle_ref = p.copy()

    line_splineboris.configure_spin(spin_model='auto')

    line_splineboris.track(p)

    xo.assert_allclose(p.spin_x[0], p_ref.spin_x[0], atol=atol, rtol=0)
    xo.assert_allclose(p.spin_y[0], p_ref.spin_y[0], atol=atol, rtol=0)
    xo.assert_allclose(p.spin_z[0], p_ref.spin_z[0], atol=atol, rtol=0)


def test_splineboris_spin_multipole_dipole_component():
    spin_x = 0.1
    spin_z = 0.2
    spin_y = np.sqrt(1 - spin_x**2 - spin_z**2)

    p = xt.Particles(
        p0c=700e9,
        mass0=xt.ELECTRON_MASS_EV,
        anomalous_magnetic_moment=0.00115965218128,
        x=1e-3,
        px=1e-5,
        y=2e-3,
        py=2e-5,
        delta=1e-3,
        spin_x=spin_x,
        spin_y=spin_y,
        spin_z=spin_z,
    )
    p_ref = p.copy()

    length = 0.02
    k0 = 0.01
    n_steps = 100

    line_ref = xt.Line(elements=[
        xt.Bend(length=length, angle=0.0, k0=k0),
        xt.Marker(),
    ])
    line_ref.configure_spin(spin_model='auto')
    line_ref.track(p_ref)

    line_splineboris = xt.Line(elements=[
        xt.SplineBoris(
            length=length,
            n_steps=n_steps,
            knl=[k0 * length],
        )
    ])
    line_splineboris.particle_ref = p.copy()
    line_splineboris.configure_spin(spin_model='auto')
    line_splineboris.track(p)

    xo.assert_allclose(p.spin_x[0], p_ref.spin_x[0], atol=3e-8, rtol=0)
    xo.assert_allclose(p.spin_y[0], p_ref.spin_y[0], atol=3e-8, rtol=0)
    xo.assert_allclose(p.spin_z[0], p_ref.spin_z[0], atol=3e-8, rtol=0)



@pytest.mark.parametrize(
    'case,atol',
    list(zip(
        [case['case'].copy() for case in COMMON_TEST_CASES],
        [6e-8, 6e-8, 6e-8, 6e-8, 6e-8, 6e-8, 6e-5, 3e-5, 2e-7, 3e-5, 6e-5],
    )),
    ids=[case['id'] for case in COMMON_TEST_CASES],
)
def test_splineboris_spin_quadrupole(case, atol):
    case['spin_y'] = np.sqrt(1 - case['spin_x']**2 - case['spin_z']**2)

    p = xt.Particles(
        p0c=700e9, mass0=xt.ELECTRON_MASS_EV,
        anomalous_magnetic_moment=0.00115965218128,
        **case,
    )
    p_ref = p.copy()

    k1 = 0.01
    quad_gradient = k1 * p.p0c[0] / clight / p.q0

    length = 0.02
    s_start = 0
    s_end = length
    n_steps = 100

    # --- xsuite Quadrupole reference ---
    env = xt.Environment()
    line_ref = env.new_line(
        components=[
            env.new('myquad', xt.Quadrupole, k1=k1, length=length),
            env.new('mymarker', xt.Marker),
        ]
    )
    line_ref.configure_spin(spin_model='auto')
    line_ref.track(p_ref)

    # --- SplineBoris ---
    # Uniform quadrupole: Hermite params (f_left, df_left, f_right, df_right, average)
    kn_1_hermite = [quad_gradient, 0, quad_gradient, 0, quad_gradient]
    bs = [0, 0, 0, 0, 0]

    # Verify the polynomial evaluates to a constant gradient.
    # hermite_to_polynomial returns a poly in local coordinate s_local = s - s_start.
    from xtrack.beam_elements.splineboris_src.spline_B_field_eval_python import hermite_to_polynomial
    kn_1_poly = hermite_to_polynomial(s_start, s_end, kn_1_hermite)
    s_test = np.linspace(s_start, s_end, 100)
    xo.assert_allclose(kn_1_poly(s_test - s_start), quad_gradient, rtol=1e-12, atol=1e-12)

    splineboris = xt.SplineBoris(
        bs=xt.Spline4(*bs),
        by=(None, xt.Spline4(*kn_1_hermite)),
        length=s_end - s_start,
        n_steps=n_steps,
    )

    # Reference and test particle
    line_splineboris = xt.Line(elements=[splineboris])
    line_splineboris.particle_ref = p.copy()

    line_splineboris.configure_spin(spin_model='auto')

    line_splineboris.track(p)

    xo.assert_allclose(p.spin_x[0], p_ref.spin_x[0], atol=atol, rtol=0)
    xo.assert_allclose(p.spin_y[0], p_ref.spin_y[0], atol=atol, rtol=0)
    xo.assert_allclose(p.spin_z[0], p_ref.spin_z[0], atol=atol, rtol=0)


@pytest.mark.parametrize('n_steps', [1, 30])
@pytest.mark.parametrize('ramp', [False, True])
@pytest.mark.parametrize('radiation_method', ['kick_as_co', 'scale_as_co'])
def test_splineboris_reference_radiation(n_steps, ramp, radiation_method):
    if radiation_method == 'scale_as_co' and (xo.settings.cffi_forbid_compile
            or not (xo.settings.force_kernel_compilation
                    or xo.settings.allow_kernel_compilation)):
        pytest.skip('scale_as_co requires a non-prebuilt kernel')

    length = .3
    by = (xt.Spline4(0., 2. / length, 2., 2. / length, 1.) if ramp
          else xt.Spline4(2., 0., 2., 0., 2.))
    line = xt.Line(elements=[
        xt.SplineBoris(length=length, n_steps=n_steps, by=(by,)),
        xt.Marker(),
    ])
    line.particle_ref = xt.Particles('positron', p0c=4e9)
    line.build_tracker(_context=xo.ContextCpu())
    line.configure_radiation(model='mean')

    initial = line.build_particles(x=[0., 0., 0.], px=1e-4, py=-1e-4)
    full = initial.copy()
    line.track(full, ele_stop=1)
    assert np.all(full.state == 1)
    assert full.delta[0] < initial.delta[0]
    xo.assert_allclose(full.s, length, rtol=0, atol=1e-14)

    line.tracker.track_flags.XS_FLAG_SR_KICK_SAME_AS_FIRST = (
        radiation_method == 'kick_as_co')
    line.config.XTRACK_SYNRAD_SCALE_SAME_AS_FIRST = (
        radiation_method == 'scale_as_co')

    same = initial.copy()
    line.track(same, ele_stop=1)
    assert np.all(same.state == 1)
    for coordinate in ('x', 'px', 'y', 'py', 'zeta', 'delta', 's'):
        xo.assert_allclose(getattr(same, coordinate), getattr(full, coordinate),
                           rtol=0, atol=1e-14)

    # Particles with different energies receive the reference kick or scale.
    delta0 = np.array([0., 1e-3, -1e-3])
    p = line.build_particles(x=[0., 1e-6, -1e-6], delta=delta0)
    line.track(p, ele_stop=1)
    assert np.all(p.state == 1)
    if radiation_method == 'kick_as_co':
        change = p.delta - delta0
    else:
        change = (1. + p.delta) / (1. + delta0)
    xo.assert_allclose(change, change[0], rtol=0, atol=1e-14)


@for_all_test_contexts(excluding=('ContextCupy', 'ContextPyopencl'))
def test_splineboris_does_not_resume_invalid_step(test_context):
    line = xt.Line(elements=[
        xt.SplineBoris(length=.3, n_steps=2,
                       by=(xt.Spline4(-2., 0., 2., 0., 0.),)),
        xt.Marker(),
    ])
    line.particle_ref = xt.Particles('positron', p0c=4e9)
    line.build_tracker(_context=test_context)
    p = line.build_particles(x=[0., 0.], px=[0., .995])

    # The first half-kick is invalid for the second particle. The field
    # changes sign in the next step, but the particle must not resume.
    line.track(p, ele_stop=1)

    ctx2np = test_context.nparray_from_context_array
    order = np.argsort(ctx2np(p.particle_id))
    state = ctx2np(p.state)[order]
    x = ctx2np(p.x)[order]
    assert state[0] == 1
    assert state[1] < 0
    assert x[1] == 0.


@pytest.mark.parametrize('radiation', [None, 'mean'])
def test_splineboris_thick_slices_match_whole(radiation):
    by = (xt.Spline4(0.3, 0.2, -0.1, 0.4, 0.15), xt.Spline4(1.5, -0.5, 0.8, 0.3, 1.1))
    lines = []
    for n_slices in (1, 4):
        env = xt.Environment()
        env.elements['sb'] = xt.SplineBoris(length=0.8, n_steps=24, by=by,
                                            bs=xt.Spline4(0.05, 0.1, -0.05, 0., 0.02))
        line = env.new_line(components=['sb'])
        line.particle_ref = xt.Particles('positron', p0c=2e9)
        if n_slices > 1:
            line.slice_thick_elements([xt.Strategy(
                xt.Uniform(n_slices, mode='thick'), element_type=xt.SplineBoris)])
        line.build_tracker()
        if radiation:
            line.configure_radiation(model=radiation)
        lines.append(line)
    assert all(isinstance(lines[1][nn], xt.ThickSliceSplineBoris)
               for nn in lines[1].element_names[1:-1])

    p0 = lines[0].build_particles(x=[0, 1e-3], px=[0, 2e-4], y=[0, 5e-4],
                                  delta=[0, 1e-3])
    p_whole, p_sliced = p0.copy(), p0.copy()
    lines[0].track(p_whole)
    lines[1].track(p_sliced)
    for kk in ('x', 'px', 'y', 'py', 'zeta', 'delta', 's'):
        xo.assert_allclose(getattr(p_sliced, kk), getattr(p_whole, kk), rtol=0, atol=1e-15)

    lines[1].track(p_sliced, backtrack=True)
    if radiation is None:
        for kk in ('x', 'px', 'y', 'py', 'zeta', 'delta', 's'):
            xo.assert_allclose(getattr(p_sliced, kk), getattr(p0, kk), rtol=0, atol=1e-15)


def test_splineboris_loss_location_refinement_inside():
    by = (xt.Spline4(0.5, 0.2, 1.5, -0.3, 1.0), xt.Spline4(3., 0., 3., 0., 3.))
    lost_s = []
    for reference in (True, False):
        env = xt.Environment()
        env.elements['sb'] = xt.SplineBoris(length=1.0, n_steps=100, by=by)
        env.elements['ap'] = xt.LimitEllipse(a=0.02, b=0.015)
        line = env.new_line(components=[
            env.new('d0', xt.Drift, length=0.5), env.new('ap0', 'ap'), 'sb',
            env.new('ap1', 'ap'), env.new('d1', xt.Drift, length=1.0),
            env.new('ap2', 'ap')])
        line.particle_ref = xt.Particles('proton', p0c=0.5e9)
        if reference:
            # An aperture every centimetre inside the field map
            line.slice_thick_elements([xt.Strategy(
                xt.Uniform(100, mode='thick'), element_type=xt.SplineBoris)])
            for nn in [nn for nn in line.element_names
                       if isinstance(line[nn], xt.ThickSliceSplineBoris)]:
                line.insert(env.new(f'{nn}_ap', 'ap'), at=0., from_=nn + '@end')
        line.build_tracker()
        rng = np.random.default_rng(1)
        particles = line.build_particles(
            x=rng.uniform(-4e-3, 4e-3, 100), y=rng.uniform(-4e-3, 4e-3, 100),
            px=rng.uniform(-2e-2, 2e-2, 100), py=rng.uniform(-1.5e-2, 1.5e-2, 100))
        line.track(particles)
        if not reference:
            xt.LossLocationRefinement(line, n_theta=360, r_max=0.5, dr=20e-6,
                                      ds=0.05).refine_loss_location(particles)
        particles.sort(by='particle_id', interleave_lost_particles=True)
        assert np.all(particles.state == 0)
        lost_s.append(particles.s.copy())

    s_reference, s_refined = lost_s
    assert np.all((s_reference > 0.5) & (s_reference < 1.5))
    assert np.all(s_refined >= s_reference - 0.01)
    assert np.all(s_refined <= s_reference + 0.05 + 0.01)


def test_splineboris_thick_slice_photon_record():
    """The photons the slices emit are recorded, and their energy is the energy
    the particles lose."""
    line = xt.Line(elements={
        'sb': xt.SplineBoris(length=1.0, n_steps=20, by=(xt.Spline4(1., 0., 1., 0., 1.),)),
        'end': xt.Marker()})
    line.slice_thick_elements([xt.Strategy(xt.Uniform(4, mode='thick'),
                                           element_type=xt.SplineBoris)])
    line.particle_ref = xt.Particles(p0c=45.6e9, mass0=xt.ELECTRON_MASS_EV)
    line.build_tracker()
    line.configure_radiation(model='quantum')
    record = line.start_internal_logging_for_elements_of_type(
        xt.ThickSliceSplineBoris, capacity=100000)

    particles = line.build_particles(x=np.zeros(1000))
    ptau_before = particles.ptau.copy()
    line.track(particles)

    num_recorded = record._index.num_recorded
    assert 0 < num_recorded < 100000
    xo.assert_allclose(np.sum(record.photon_energy[:num_recorded]),
                       -np.sum(particles.ptau - ptau_before) * particles.p0c[0],
                       rtol=1e-6, atol=0)
