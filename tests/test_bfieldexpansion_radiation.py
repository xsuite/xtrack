# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

import numpy as np
import pytest
import xobjects as xo
import xtrack as xt
from xobjects.test_helpers import fix_random_seed, skip_if_forbid_compile

p0c = 5e9


def _make_particles(n_particles):
    return xt.Particles(
        p0c=p0c,
        mass0=xt.ELECTRON_MASS_EV,
        x=np.linspace(-1e-3, 1e-3, n_particles),
        px=np.linspace(-1e-4, 1e-4, n_particles),
        y=np.linspace(1e-3, -1e-3, n_particles),
        py=np.linspace(-1e-4, 1e-4, n_particles),
        delta=0.0,
        zeta=0.0,
    )


def _hermite_from_poly(coeffs, length):
    coefficients = np.asarray(coeffs, dtype=float)
    a0 = coefficients[0]
    a1 = coefficients[1] if len(coefficients) > 1 else 0.0
    a2 = coefficients[2] if len(coefficients) > 2 else 0.0
    a3 = coefficients[3] if len(coefficients) > 3 else 0.0
    return xt.Spline4(
        val_start=a0,
        der_start=a1,
        val_end=a0 + a1 * length + a2 * length**2 + a3 * length**3,
        der_end=a1 + 2 * a2 * length + 3 * a3 * length**2,
        mean=a0 + a1 * length / 2 + a2 * length**2 / 3
            + a3 * length**3 / 4,
    )


def _energy_loss_vs_no_radiation(element, radiation_flag, n_particles):
    with_radiation = _make_particles(n_particles)
    without_radiation = _make_particles(n_particles)

    if radiation_flag in (2, 3):
        with_radiation._init_random_number_generator()

    element.radiation_flag = radiation_flag
    element.track(with_radiation)

    element.radiation_flag = 0
    element.track(without_radiation)

    active = (with_radiation.state > 0) & (without_radiation.state > 0)
    assert np.count_nonzero(active) > 0.99 * n_particles

    delta_ptau = (with_radiation.ptau - without_radiation.ptau)[active]
    return -delta_ptau * p0c, with_radiation, without_radiation


@pytest.mark.parametrize('n_particles, rtol', [
    (10, 1e-5),
])
def test_bfieldexpansion_radiation_matches_bend(n_particles, rtol):
    # Compare constant dipole field, given both as k0 and as knc component
    radiation_flag = 1
    length = 1
    h = 0.2
    k0 = 0.1

    bend = xt.Bend(
        length=length,
        angle=h * length,
        k0=k0,
        k0_from_h=False,
    )
    bfe = xt.BFieldExpansion(
        length=length,
        h=h,
        k0=k0,
        num_integration_steps=100,
    )
    bfe2 = xt.BFieldExpansion(
        length=length,
        h=h,
        knc=[[k0]],
        num_integration_steps=100,
    )

    loss_bend, with_radiation_bend, without_radiation_bend = _energy_loss_vs_no_radiation(bend, radiation_flag, n_particles)
    loss_bfe, with_radiation_bfe, without_radiation_bfe = _energy_loss_vs_no_radiation(bfe, radiation_flag, n_particles)
    loss_bfe2, with_radiation_bfe2, without_radiation_bfe2 = _energy_loss_vs_no_radiation(bfe2, radiation_flag, n_particles)

    assert np.all(loss_bfe > 0)
    assert np.all(loss_bend > 0)
    assert np.all(loss_bfe2 > 0)
    xo.assert_allclose(loss_bfe, loss_bend, rtol=rtol, atol=0)
    xo.assert_allclose(loss_bfe2, loss_bend, rtol=rtol, atol=0)
    xo.assert_allclose(with_radiation_bfe.x, with_radiation_bend.x, rtol=rtol, atol=0)
    xo.assert_allclose(with_radiation_bfe2.x, with_radiation_bend.x, rtol=rtol, atol=0)
    xo.assert_allclose(without_radiation_bfe.px, without_radiation_bend.px, rtol=rtol, atol=0)
    xo.assert_allclose(without_radiation_bfe2.px, without_radiation_bend.px, rtol=rtol, atol=0)


@pytest.mark.parametrize('knc, ksc, n_particles, rtol', [
    ([np.array([0.2, 0.01, -0.005])], [np.array([0.0])], 10, 1e-5),
])
def test_bfieldexpansion_radiation_b1_s_dependent_matches_splineboris(knc, ksc, n_particles, rtol):
    radiation_flag = 1
    length = 1

    particles_ref = _make_particles(n_particles)
    brho = particles_ref.rigidity0[0]

    bfe = xt.BFieldExpansion(
        length=length,
        h=0.0,
        knc=knc,
        ksc=ksc,
        num_integration_steps=100,
    )
    sb = xt.SplineBoris(
        length=length,
        n_steps=1000,
        by=(_hermite_from_poly(knc[0] * brho, length),),
        bx=(_hermite_from_poly(ksc[0], length),),
    )

    loss_bfe, with_radiation_bfe, without_radiation_bfe = _energy_loss_vs_no_radiation(bfe, radiation_flag, n_particles)
    loss_sb, with_radiation_sb, without_radiation_sb = _energy_loss_vs_no_radiation(sb, radiation_flag, n_particles)

    assert np.all(loss_bfe > 0)
    assert np.all(loss_sb > 0)
    xo.assert_allclose(loss_bfe, loss_sb, rtol=rtol, atol=0)
    xo.assert_allclose(with_radiation_bfe.x, with_radiation_sb.x, rtol=rtol, atol=0)
    xo.assert_allclose(without_radiation_bfe.px, without_radiation_sb.px, rtol=rtol, atol=0)

@pytest.mark.parametrize('knc, ksc, h, n_particles, rtol', [
    ([[0.1]], [[0]], 0.2, 10000, 5e-3),
    ([[0.1, 0.01], [0.1, 0]], [[0, 0.1], [0.05, 0]], 0.2, 10000, 5e-3),
    ([[0.1, 0.01, -0.005], [0.1, 0, 0]], [[0, 0.1, 0], [0.05, 0, 0]], 0, 10000, 5e-3),
])
# Average and stochastic models should give same mean energy loss
@fix_random_seed(12345)
def test_bfieldexpansion_radiation_stochastic_models(knc, ksc, h, n_particles, rtol):
    # Track particles
    length = 1

    # Create test particles
    pp = xt.Particles(
        p0c=5e9,  # 5 GeV
        x=np.zeros(n_particles),
        px=1e-4,
        py=-1e-4,
        delta=0,
        mass0=xt.ELECTRON_MASS_EV,
    )

    particles_mean = pp.copy()
    particles_qntm = pp.copy()
    particles_qntm_kick = pp.copy()
    particles_qntm._init_random_number_generator()
    particles_qntm_kick._init_random_number_generator()

    bfe_mean = xt.BFieldExpansion(
        length=length,
        h=h,
        knc=knc,
        ksc=ksc,
        num_integration_steps=100,
        radiation_flag=1,
    )
    bfe_qntm = xt.BFieldExpansion(
        length=length,
        h=h,
        knc=knc,
        ksc=ksc,
        num_integration_steps=100,
        radiation_flag=2,
    )
    bfe_qntm_kick = xt.BFieldExpansion(
        length=length,
        h=h,
        knc=knc,
        ksc=ksc,
        num_integration_steps=100,
        radiation_flag=3,
    )

    bfe_mean.track(particles_mean)
    bfe_qntm.track(particles_qntm)
    bfe_qntm_kick.track(particles_qntm_kick)

    dct_mean = particles_mean.to_dict()
    dct_qntm = particles_qntm.to_dict()
    dct_qntm_kick = particles_qntm_kick.to_dict()

    xo.assert_allclose(dct_mean['delta'], np.mean(dct_qntm['delta']),
                       atol=0, rtol=rtol)
    xo.assert_allclose(dct_mean['delta'], np.mean(dct_qntm_kick['delta']),
                       atol=0, rtol=rtol)


@pytest.fixture
def reference_radiation_kernel(method):
    if method == 'scale_as_co':
        # XTRACK_SYNRAD_SCALE_SAME_AS_FIRST is not in the prebuilt kernels.
        skip_if_forbid_compile()
        with xo.settings.override(allow_kernel_compilation=True):
            yield
    else:
        yield


@pytest.mark.parametrize('method', ['kick_as_co', 'scale_as_co'])
@pytest.mark.parametrize('integrator', ['rk4', 'boris'])
@pytest.mark.usefixtures('reference_radiation_kernel')
def test_bfieldexpansion_reference_radiation(method, integrator):
    # A ramp makes the last kick very different from the first.
    line = xt.Line(elements=[
        xt.BFieldExpansion(length=1., knc=[[0., 0.1]], num_integration_steps=10,
                           integrator=integrator),
        xt.Marker(),
    ])
    line.configure_radiation(model='mean')
    initial = xt.Particles('positron', p0c=5e9, x=[0., 0.])
    full = initial.copy()
    line.track(full, ele_stop=1)
    assert full.delta[0] < 0.

    line.tracker.track_flags.XS_FLAG_SR_KICK_SAME_AS_FIRST = method == 'kick_as_co'
    line.config.XTRACK_SYNRAD_SCALE_SAME_AS_FIRST = method == 'scale_as_co'
    same = initial.copy()
    line.track(same, ele_stop=1)
    assert np.all(same.state == 1)
    for coord in ('x', 'px', 'y', 'py', 'zeta', 'delta', 's'):
        xo.assert_allclose(getattr(same, coord), getattr(full, coord),
                           rtol=0, atol=1e-14)

    # Non-identical particles must also get the same kick or scale.
    delta0 = np.array([0., 1e-3, -1e-3])
    p = xt.Particles('positron', p0c=5e9, delta=delta0)
    line.track(p, ele_stop=1)
    if method == 'kick_as_co':
        change = p.delta - delta0
    else:
        change = (1. + p.delta) / (1. + delta0)
    xo.assert_allclose(change, change[0], rtol=0, atol=1e-14)

    if integrator == 'boris':
        # The ramp drives the reference particle to |px| >= 1 on step 3.
        # Later steps must not repeat the last successful kick or scale.
        p = xt.Particles('positron', p0c=5e9, px=[-.997, 0.])
        line.track(p, ele_stop=1)
        order = np.argsort(p.particle_id)
        np.testing.assert_array_equal(p.state[order], [-44, 1])
        xo.assert_allclose(p.s[order], [.2, 1.], rtol=0, atol=1e-15)
        assert p.delta[0] < 0.
        xo.assert_allclose(p.delta[0], p.delta[1], rtol=0, atol=1e-14)


@pytest.mark.parametrize('sliced', [False, True])
@pytest.mark.parametrize('integrator,h', [('rk4', 0.01), ('boris', 0.)])
@fix_random_seed(939)
def test_bfieldexpansion_photon_record(sliced, integrator, h):
    line = xt.Line(elements={
        'e': xt.BFieldExpansion(length=1., h=h, k0=0.01, num_integration_steps=12,
                                integrator=integrator),
        'end': xt.Marker(),
    })
    if sliced:
        line.slice_thick_elements([xt.Strategy(xt.Uniform(4, mode='thick'),
                                               element_type=xt.BFieldExpansion)])
    line.build_tracker()
    line.configure_radiation(model='quantum')
    cls = xt.ThickSliceBFieldExpansion if sliced else xt.BFieldExpansion
    record = line.start_internal_logging_for_elements_of_type(cls, capacity=10000)
    particles = xt.Particles('positron', p0c=45.6e9, x=np.zeros(128))
    # Stop before end-of-turn actions reset cumulative_radiated_energy.
    line.track(particles, ele_stop='end')

    assert np.all(particles.state == 1)
    count = record._index.num_recorded
    assert 0 < count < 10000
    assert len(np.unique(record.at_element[:count])) == (4 if sliced else 1)
    # Compare the individual photon log with the per-particle energy totals.
    logged = np.bincount(record.particle_id[:count], record.photon_energy[:count],
                         minlength=len(particles.particle_id))
    xo.assert_allclose(logged[particles.particle_id], particles.cumulative_radiated_energy,
                       rtol=1e-13, atol=0)
    xo.assert_allclose(np.sum(logged), -np.sum(particles.ptau * particles.p0c),
                       rtol=1e-6, atol=0)
