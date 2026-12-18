# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #
"""
The standalone Lorentz reference: its fields, its ends and its integrator.

The fields are checked against Maxwell's equations and their closed forms; the
hard ends against the true fringe field they are the limit of, at first order
in the field, and for symplecticity beyond it; the integrator against orbits,
spin precession and radiated energy known in closed form, and the C engine
against the Python one.
"""
import re
from pathlib import Path

import numpy as np
import pytest
import xobjects as xo
from xobjects.test_helpers import allow_kernel_compilation
from scipy.constants import c as clight, e as qe, epsilon_0
from scipy.integrate._ivp import dop853_coefficients as dop853
from scipy.integrate import solve_ivp
from scipy.special import erfc, i0, i1, iv, j0

import xtrack as xt
from xtrack._temp.lorentz_reference import HarmonicField, LorentzIntegrator, StaticField

FREQUENCY = 801.58e6
K = 2 * np.pi * FREQUENCY / clight
PROTON, ELECTRON = xt.PROTON_MASS_EV, xt.ELECTRON_MASS_EV
COORDINATES = ('x', 'px', 'y', 'py', 'zeta', 'ptau')
BACKENDS = ['python', pytest.param('c', marks=pytest.mark.skipif(
    xo.settings.cffi_forbid_compile, reason='CFFI compilation is forbidden'))]
TWO_PARTICLES = dict(x=[1e-3, -2e-3], px=[2e-3, -1e-3], y=[-1e-3, 3e-3],
                     py=[-1e-3, 4e-3], zeta=[1e-2, -3e-2], delta=[1e-3, -2e-3])


def first_order(track, scales=(4e-2, 2e-2, 1e-2)):
    """The part of track(scale), an array, linear in the field's scale: its odd
    parts at the halving scales, extrapolated to zero."""
    return towards_zero([(track(scale) - track(-scale)) / (2 * scale) for scale in scales])


def towards_zero(values):
    """Richardson extrapolation to zero of values at halving steps, coarsest
    first, whose error is even in the step."""
    for level in range(1, len(values)):
        values = [(4**level * fine - coarse) / (4**level - 1)
                  for coarse, fine in zip(values, values[1:])]
    return values[0]


# Fields

@pytest.mark.parametrize('wave_number', [.6 * K, 1.4 * K, K], ids=['fast', 'slow', 'synchronous'])
def test_radial_series_converge_onto_the_bessel_factors(wave_number):
    """Each two orders of the near-axis series gain a factor (kappa r / 2)^2 / n^2
    on the exact factors; a synchronous harmonic is exactly (1, -1/2)."""
    field = HarmonicField([wave_number], [1.], FREQUENCY)
    kappa = np.sqrt(abs(K**2 - wave_number**2))
    r = np.array([.1, .3]) / max(kappa, 1.)
    exact = field.radial_factors(r)
    errors = [max(np.max(abs(series - truth))
                  for series, truth in zip(field.radial_factors(r, order), exact))
              for order in (2, 4, 6, 8)]

    if wave_number == K:
        assert np.all(exact[0] == 1.) and np.all(exact[1] == -.5) and max(errors) == 0.
    else:
        assert errors[0] < 1e-2
        assert all(fine < 1e-2 * coarse for coarse, fine in zip(errors, errors[1:]))


@pytest.mark.parametrize('fringe_width', [None, 2e-2], ids=['body', 'fringe'])
def test_rf_field_satisfies_maxwell(fringe_width):
    """Gauss's law for E and B, Faraday's law and the displacement-current law, by
    central differences at an off-axis point of fast, slow and synchronous
    harmonics: in the body, and in a fringe, where every derivative of the
    envelope contributes, at the exact radial order. The differences are good
    to (k h)^2, about 1e-7, and to (h / w)^2 in the fringe."""
    rng = np.random.default_rng(3)
    wave_numbers = K * np.array([.4, -1., 1., 1.7, -2.3])
    field = HarmonicField(wave_numbers, rng.normal(size=5) + 1j * rng.normal(size=5), FREQUENCY)
    length = .5
    integrator = LorentzIntegrator(length, rf=field, fringe_width=fringe_width)
    # In the fringe the field varies on the scale w as well: finer differences.
    x, y, ct, h = 1.5e-2, -2e-2, .41, 1e-5 if fringe_width is None else 1e-6
    z = .13 if fringe_width is None else -length / 2 + .3 * fringe_width

    def fields_at(dx=0., dy=0., dz=0., dct=0.):
        E, cB = integrator.fields(np.array([x + dx]), np.array([y + dy]), z + dz,
                                  np.array([ct + dct]))
        return np.concatenate([E[:, 0], cB[:2, 0]])

    # Ex, Ey, Ez, cBx, cBy differentiated along x, y, z and c t.
    d = {name: (fields_at(**{name: h}) - fields_at(**{name: -h})) / (2 * h)
         for name in ('dx', 'dy', 'dz', 'dct')}
    (Ex_x, Ey_x, Ez_x, cBx_x, cBy_x), (Ex_y, Ey_y, Ez_y, cBx_y, cBy_y) = d['dx'], d['dy']
    (Ex_z, Ey_z, Ez_z, cBx_z, cBy_z), (Ex_t, Ey_t, Ez_t, cBx_t, cBy_t) = d['dz'], d['dct']

    laws = [Ex_x + Ey_y + Ez_z,                              # div E = 0
            cBx_x + cBy_y,                                   # div B = 0, with c B_z = 0
            cBx_t + (Ez_y - Ey_z), cBy_t + (Ex_z - Ez_x),    # d(cB)/d(ct) = -curl E
            Ey_x - Ex_y,                                     # its z part, as c B_z = 0
            Ex_t + cBy_z, Ey_t - cBx_z,                      # dE/d(ct) = curl cB
            Ez_t - (cBy_x - cBx_y)]
    scale = np.max(abs(field.amplitudes)) * max(abs(wave_numbers))
    assert abs(Ex_x) > 1e-3 * scale and abs(cBy_t) > 1e-3 * scale
    assert max(abs(law) for law in laws) < 1e-7 * scale


@pytest.mark.parametrize('fringe_width', [None, 3e-2], ids=['body', 'fringe'])
def test_static_field_satisfies_maxwell(fringe_width):
    """div B = 0 and curl B = 0 by central differences, for a solenoid and
    normal and skew multipoles with profiles of several harmonics along z, in
    the body and in a fringe."""
    k = np.array([0., 3., -5., 11.])
    field = StaticField(wave_numbers=k, solenoid=[.7, .2j, -.1, .05],
                        normal=[[2e-3, 1e-3, 0., 4e-4], [.5, -.2j, .1, 0.], [-3., 1., 2j, .5]],
                        skew=[[0., 1e-3j, 0., 0.], [.1, 0., .3, -.2], [0., 0., 0., 0.],
                              [5., 2., 0., 1j]])
    length = .5
    integrator = LorentzIntegrator(length, static=field, fringe_width=fringe_width)
    x, y, step = 1.5e-2, -2e-2, 1e-6
    z = .13 if fringe_width is None else length / 2 - .4 * fringe_width

    def fields_at(dx=0., dy=0., dz=0.):
        _, cB = integrator.fields(np.array([x + dx]), np.array([y + dy]), z + dz, np.zeros(1))
        return cB[:, 0]

    (Bx_x, By_x, Bz_x), (Bx_y, By_y, Bz_y), (Bx_z, By_z, Bz_z) = (
        (fields_at(**{name: step}) - fields_at(**{name: -step})) / (2 * step)
        for name in ('dx', 'dy', 'dz'))
    laws = [Bx_x + By_y + Bz_z, Bz_y - By_z, Bx_z - Bz_x, By_x - Bx_y]
    scale = max(abs(Bx_x), abs(By_x), abs(Bz_z))
    # The profiles make the field vary along z, as the laws need to test.
    assert abs(Bz_z) > .1 * scale and abs(Bx_z) > 1e-3 * scale
    assert max(abs(law) for law in laws) < 1e-8 * scale


@pytest.mark.parametrize('beta', [.55, .9, 1.])
def test_rating_is_the_constant_speed_gain_and_from_voltage_calibrates_it(beta):
    """rating(beta) = int G(z) exp(-i k z / beta) dz over the length, the gain
    phasor of a particle at constant speed crossing z = 0 at t = 0. As in Xtrack,
    a calibrated field gives either sign of charge the same gain."""
    wave_numbers = K * np.array([1.8, -1.8, .7, 0.])
    field = HarmonicField(wave_numbers, [1., .4 - .3j, .2j, -.1], FREQUENCY)
    length = .9
    z = np.linspace(-length / 2, length / 2, 200001)
    integrand = ((field.amplitudes @ np.exp(1j * np.outer(wave_numbers, z)))
                 * np.exp(-1j * K * z / beta))
    trapezoid = np.trapezoid(integrand.real, z) + 1j * np.trapezoid(integrand.imag, z)
    scale = np.sum(abs(field.amplitudes)) * length
    assert abs(field.rating(beta, length) - trapezoid) < 1e-9 * scale

    for phase in (np.pi / 2, 1.2, -.4, 2.8):
        for charge in (1., -1.):
            calibrated = HarmonicField.from_voltage(wave_numbers, field.amplitudes, FREQUENCY,
                                                    length, 2e6, phase, beta, charge)
            gain = charge * calibrated.rating(beta, length).real
            assert abs(gain - 2e6 * np.sin(phase)) < 1e-8


def test_c_engine_uses_scipys_dop853_tableau():
    """The C engine's coefficients are SciPy's, digit for digit, so both engines
    integrate with one method."""
    source = (Path(xt.__file__).parent / '_temp' / 'lorentz_reference_src'
              / 'lorentz_reference.h').read_text()
    stages = dop853.N_STAGES
    assert f'#define LORENTZ_DOP853_STAGES {stages}' in source
    for name, expected in (('A', dop853.A[:stages, :stages]), ('B', dop853.B),
                           ('C', dop853.C[:stages]), ('E3', dop853.E3), ('E5', dop853.E5)):
        table = re.search(rf'LORENTZ_DOP853_{name}\[[^=]*= \{{(.*?)\}};', source, re.S).group(1)
        values = np.array([float(v) for v in re.findall(r'[-+0-9.eE]+', table)])
        np.testing.assert_array_equal(values, np.ravel(expected))


# Ends

@pytest.mark.parametrize('rf, order, static, r, tilt, widths', [
    pytest.param(True, 4, None, 1e-2, 2e-2, (4e-3, 2e-3, 1e-3), id='rf r^4, tilted'),
    pytest.param(True, 6, None, 1e-2, 1e-3, (1.6e-2, 8e-3, 4e-3, 2e-3), id='rf r^6'),
    pytest.param(True, None, None, 1e-3, 1e-3, (4e-3, 2e-3, 1e-3), id='rf exact'),
    pytest.param(False, None, 'solenoid', 2e-3, 2e-3, (8e-3, 4e-3, 2e-3), id='solenoid'),
    pytest.param(False, None, 'solenoid profile', 2e-3, 2e-3, (8e-3, 4e-3, 2e-3),
                 id='solenoid profile'),
    pytest.param(False, None, 'multipoles', 2e-3, 2e-3, (8e-3, 4e-3, 2e-3), id='multipoles'),
    pytest.param(True, None, 'every field', 2e-4, 3e-4, (2e-3, 1e-3, 5e-4, 2.5e-4),
                 id='every field, with spin')])
@allow_kernel_compilation
def test_hard_ends_are_the_first_order_limit_of_the_fringe_field(rf, order, static, r, tilt,
                                                                 widths):
    """A hard end is defined as the exact flow of its first-order generator. Its
    first-order part must be the true fringe field's as the fringe width w
    goes to 0: here the exit's part linear in the field, through the faces,
    against the true field's, extrapolated in w (its error is even in w).
    The cases reach the r^4 position jump of the RF faces (r^3 E_r carrying
    h''), the solenoid's and the multipoles' fringes, and the spin's turn.
    They agree to 1e-8 of the faces' own effect, or to the integrators' floor:
    1e-9 of the exit's first-order part, and for zeta and the spin 1e-11 of
    the length and of the unit spin, their tolerance over the field scale."""
    gamma, cells = 1.3, 4
    beta = np.sqrt(1 - 1 / gamma**2)
    if rf:
        length, p0c = cells * beta * np.pi / K, PROTON * np.sqrt(gamma**2 - 1)
    else:
        length, p0c = .5, 2e9
    k = 2 * np.pi / length
    statics = {
        None: lambda scale: None,
        'solenoid': lambda scale: StaticField(solenoid=2. * scale),
        'solenoid profile': lambda scale: StaticField(
            wave_numbers=[0., k, -k], solenoid=np.array([1., .3 + .2j, .3 - .2j]) * scale),
        'multipoles': lambda scale: StaticField(
            wave_numbers=[0., k], normal=np.array([[0., 0.], [5., 1j], [40., 10j]]) * scale,
            skew=np.array([[0., 0.], [0., 0.], [-20., 5.]]) * scale),
        'every field': lambda scale: StaticField(
            wave_numbers=[0., k, -k], solenoid=np.array([.1, .03 + .02j, .03 - .02j]) * scale,
            normal=np.array([[0., 0., 0.], [.3, .1j, -.1j], [2., 0., 0.]]) * scale)}
    spin = static == 'every field'
    launch = dict(x=[r, -.8 * r], y=[-.5 * r, r], px=[tilt, -tilt / 2], py=[-tilt / 2, tilt])
    names = COORDINATES
    if spin:
        launch.update(spin_x=[.6, 0.], spin_y=[0., .6], spin_z=[.8, .8])
        names = COORDINATES + ('spin_x', 'spin_y', 'spin_z')

    def response(**options):
        def track(scale):
            field = None
            if rf:
                field = HarmonicField.from_voltage(
                    [cells * np.pi / length, -cells * np.pi / length, .7 * K], [1., .4, .2j],
                    FREQUENCY, length, scale * 3e6 * length, 1.2, beta)
            particles = xt.Particles(mass0=PROTON, p0c=p0c, anomalous_magnetic_moment=1.79,
                                     **launch)
            LorentzIntegrator(length, rf=field, static=statics[static](scale), order=order,
                              spin=spin, rtol=1e-13, backend='c', **options).track(particles)
            return np.array([getattr(particles, name) for name in names])
        return first_order(track)

    hard = response()
    faces = hard - response(faces=False)
    limit = towards_zero([response(fringe_width=w) for w in widths])
    assert np.max(abs(faces[:4])) > 1e-6 * np.max(abs(hard[:4]))     # the faces count
    for i, name in enumerate(names):
        # The integrators' floor: 1e-13 of the coordinate over the field scale 1e-2.
        floor = 1e-11 * (length if name == 'zeta' else 1. if name.startswith('spin') else 0.)
        error = abs(limit[i] - hard[i]).max()
        assert error <= 1e-8 * abs(faces[i]).max() + 1e-9 * abs(hard[i]).max() + floor + 1e-16, name


@pytest.mark.parametrize('backend', BACKENDS)
def test_face_energy_on_a_parallel_orbit_is_the_closed_form_at_every_radial_order(backend):
    """Along an orbit parallel to the axis at r, a hard face's first-order energy
    is q Re[c e^(i (k_m z0 - k c t0)) (J0(kappa_t r) - J0(kappa r)) / s] per
    harmonic, s = -i (k_m - k / beta) and kappa_t^2 = k^2 (1 - 1 / beta^2), the
    transverse wave number at the particle's speed (J0 -> I0 for kappa^2 < 0):
    the sum of the edge series over every radial order. The faces are the
    difference between hard ends and the field continuing past the planes.
    They agree to 1e-8, the floor of double precision on a 1.2 GeV energy
    over the field scale; radial order 4 misses by more than 1e-5."""
    gamma, length = 1.25, .4
    p0c = PROTON * np.sqrt(gamma**2 - 1)
    beta = p0c / (PROTON * gamma)
    rng = np.random.default_rng(13)
    wave_numbers = K * np.array([1.02 / beta, -1 / beta, .8, 1., 2.2])
    amplitudes = 2e6 * (rng.normal(size=5) + 1j * rng.normal(size=5))
    launch = dict(x=[2e-2, 0., -1.2e-2], y=[0., 1.5e-2, 1e-2], zeta=[0., 3e-2, -.1])

    def faces(order):
        def track(scale):
            ends = []
            for faces_on in (True, False):
                particles = xt.Particles(mass0=PROTON, p0c=p0c, **launch)
                field = HarmonicField(wave_numbers, scale * amplitudes, FREQUENCY)
                LorentzIntegrator(length, rf=field, order=order, faces=faces_on, rtol=1e-14,
                                  backend=backend).track(particles)
                ends.append(particles.energy)
            return ends[0] - ends[1]
        return first_order(track, scales=(3.2e-1, 1.6e-1, 8e-2))

    r = np.hypot(launch['x'], launch['y'])
    ct_in = (-length / 2 - np.array(launch['zeta'])) / beta
    kappa2 = K**2 - wave_numbers**2
    kappa_t = K * np.sqrt(1 / beta**2 - 1)

    def J0(squared):
        return np.where(squared >= 0, j0(np.sqrt(abs(squared)) * r[:, None]),
                        i0(np.sqrt(abs(squared)) * r[:, None]))

    s = -1j * (wave_numbers - K / beta)
    edge = (i0(kappa_t * r)[:, None] - J0(kappa2)) / s
    expected = 0.
    for z0, sign, ct in ((-length / 2, 1., ct_in), (length / 2, -1., ct_in + length / beta)):
        phase = amplitudes * np.exp(1j * (wave_numbers * z0 - K * ct[:, None]))
        expected = expected + np.real(np.sum(sign * phase * edge, axis=1))

    np.testing.assert_allclose(faces(None), expected, rtol=1e-8)
    assert np.max(abs(faces(4) - expected)) > 1e-5 * np.max(abs(expected))


@pytest.mark.parametrize('backend', BACKENDS)
def test_hard_quadrupole_ends_give_the_classic_hard_edge_fringe(backend):
    """The leading term of a uniform quadrupole's face, B_y + i B_x = g w, is the
    classic hard-edge fringe: with k1 = q c g / P, entering the field the
    orbit jumps by dx = k1 (x^3 + 3 x y^2) / 12, dy = -k1 (y^3 + 3 x^2 y) / 12
    and is kicked by dP_x / P = -k1 [x' (x^2 + y^2) - 2 x y y'] / 4,
    dP_y / P = k1 [y' (x^2 + y^2) - 2 x y x'] / 4, and leaving it undoes the
    same at its exit. Here the faces' first-order effect at the exit, the
    entry's carried by a drift: the higher terms are smaller by x'^2."""
    length, gradient, p0c = .5, 4., 2e9
    launch = dict(x=[5e-3, -3e-3], y=[-2e-3, 4e-3], px=[1e-3, -2e-3], py=[-1.5e-3, 1e-3])

    def track(scale):
        ends = []
        for faces_on in (True, False):
            particles = xt.Particles(mass0=PROTON, p0c=p0c, **launch)
            LorentzIntegrator(length, static=StaticField(normal=[0., scale * gradient]),
                              faces=faces_on, rtol=1e-13, backend=backend).track(particles)
            ends.append(particles)
        return np.array([getattr(ends[0], name) - getattr(ends[1], name)
                         for name in ('x', 'y', 'px', 'py')])

    dx, dy, dpx, dpy = first_order(track)

    k1 = clight * gradient / p0c
    x, y, xp, yp = (np.array(launch[n]) for n in ('x', 'y', 'px', 'py'))

    def face(x, y, xp, yp, sign):
        return (sign * k1 * (x**3 + 3 * x * y**2) / 12, -sign * k1 * (y**3 + 3 * x**2 * y) / 12,
                -sign * k1 * (xp * (x**2 + y**2) - 2 * x * y * yp) / 4,
                sign * k1 * (yp * (x**2 + y**2) - 2 * x * y * xp) / 4)

    jx, jy, kx, ky = face(x, y, xp, yp, 1.)
    exit_x, exit_y, ex, ey = face(x + length * xp, y + length * yp, xp, yp, -1.)
    expected = (jx + length * kx + exit_x, jy + length * ky + exit_y, kx + ex, ky + ey)
    for value, truth in zip((dx, dy, dpx, dpy), expected):
        np.testing.assert_allclose(value, truth, rtol=2e-5)


@pytest.mark.parametrize('scale', [1., 5.])
@allow_kernel_compilation
def test_hard_ends_are_symplectic(scale):
    """Beyond first order a hard end is a definition; this one, the exact flow of
    the first-order generator, is symplectic. The Jacobian in (x, px, y, py,
    zeta, pzeta), by central differences refined by Richardson, through RF,
    solenoid and multipole fields together; at scale 5 the RF gradient is
    100 MV/m and the solenoid 2 T. The floor of the differences is about 1e-8."""
    length, gamma = .3, 20.
    p0c = ELECTRON * np.sqrt(gamma**2 - 1)
    beta0 = p0c / np.hypot(p0c, ELECTRON)
    k = 2 * np.pi / length
    rf = HarmonicField.from_voltage(K * np.array([1.4, -1.4, .7]), [1., .5, .2j], FREQUENCY, length,
                                    scale * 20e6 * length, 1.1)
    static = StaticField(wave_numbers=[0., k, -k], solenoid=np.array([.4, .1, .1]) * scale,
                         normal=np.array([[0., 0., 0.], [3., 1j, -1j], [20., 0., 0.]]) * scale)
    integrator = LorentzIntegrator(length, rf=rf, static=static, rtol=1e-13, backend='c')
    base = np.array([2e-3, 2e-4, -1.5e-3, 1e-4, 1e-3, 0.])
    steps = np.array([1e-5, 1e-6, 1e-5, 1e-6, 1e-5, 1e-6])

    jacobians = []
    for fraction in (1., .5):
        shifts = np.diag(fraction * steps)
        v = base[:, None] + np.concatenate([shifts, -shifts], axis=1)
        particles = xt.Particles(mass0=ELECTRON, p0c=p0c, x=v[0], px=v[1],
                                 y=v[2], py=v[3], zeta=v[4])
        particles.update_ptau(v[5] * beta0)
        integrator.track(particles)
        assert np.all(particles.state == 1)
        end = np.array([particles.x, particles.px, particles.y, particles.py,
                        particles.zeta, particles.ptau / beta0])
        jacobians.append((end[:, :6] - end[:, 6:]) / (2 * fraction * steps))
    J = (4 * jacobians[1] - jacobians[0]) / 3
    S = np.kron(np.eye(3), [[0., 1.], [-1., 0.]])
    assert np.max(abs(J - np.eye(6))) > 1e-2
    assert np.max(abs(J.T @ S @ J - S)) < 5e-8


@pytest.mark.parametrize('ends', ['hard', 'fringe', 'open'])
@allow_kernel_compilation
def test_busch_theorem_holds_through_the_ends(ends):
    """In a static axisymmetric field x P_y - y P_x + q r A_phi is conserved, and
    outside the field A_phi = 0: through hard faces, as through the true
    fringe, the kinetic angular momentum leaves as it entered. With the field
    continuing past the planes it changes by q [r A_phi] between them, with
    r A_phi = int B_z r dr = (B / 2)(r^2 / 2 - r I1(k r) / k) for the profile
    (1 + cos(2 pi z / L)) / 2, which vanishes on axis at the planes but not
    off axis."""
    length, field_t, p0c = .8, 2., 2e9
    k = 2 * np.pi / length
    # With ends, a uniform part that does not vanish at the planes.
    uniform = field_t / 2 if ends == 'open' else field_t
    static = StaticField(wave_numbers=[0., k, -k], solenoid=[uniform, field_t / 4, field_t / 4])
    options = dict(hard={}, fringe=dict(fringe_width=1e-2), open=dict(faces=False))[ends]
    particles = xt.Particles(mass0=PROTON, p0c=p0c, **TWO_PARTICLES)
    before = particles.copy()
    LorentzIntegrator(length, static=static, backend='c', **options).track(particles)

    angular = [(p.x * p.py - p.y * p.px) * p0c for p in (before, particles)]
    if ends == 'open':
        def flux(p):
            r = np.hypot(p.x, p.y)
            return clight * field_t / 2 * (r**2 / 2 - r * i1(k * r) / k)
        np.testing.assert_allclose(angular[1] - angular[0], flux(before) - flux(particles),
                                   rtol=1e-9)
    else:
        np.testing.assert_allclose(angular[1], angular[0], rtol=0,
                                   atol=1e-10 * np.max(abs(angular[0])))
    np.testing.assert_allclose(particles.ptau, before.ptau, rtol=0, atol=1e-15)
    assert np.all(abs(particles.px - before.px) > 1e-5)


@pytest.mark.parametrize('backend', BACKENDS)
def test_parallel_orbits_enter_a_hard_solenoid_by_the_canonical_step(backend):
    """At a hard face of a uniform solenoid the canonical momentum P + q A, with
    A = (B / 2)(-y, x), is continuous. For an orbit parallel to the axis that
    is the whole face: every higher term of the fringe needs two factors of
    the orbit's slope. Inside, the transverse kinetic momentum turns at
    q c B / P_z per unit z and the orbit is a helix; the exit is left open, the
    field continuing past it, to see the kinetic momentum inside."""
    field_t, length, p0c = 2., .8, 2e9
    particles = xt.Particles(mass0=PROTON, p0c=p0c, x=[1e-3, -2e-3], y=[-1e-3, 3e-3],
                             zeta=[1e-2, -3e-2], delta=[1e-3, -2e-3])
    before = particles.copy()
    LorentzIntegrator(length, static=StaticField(solenoid=field_t), faces=(True, False),
                      backend=backend).track(particles)

    # Kinetic momenta inside, as complex numbers P_x + i P_y, and the helix.
    cB = clight * field_t
    inside = cB * before.y / 2 - 1j * cB * before.x / 2
    momentum_z = np.sqrt(before.energy**2 - PROTON**2 - abs(inside)**2)
    wave_number = cB / momentum_z
    turn = np.exp(-1j * wave_number * length)
    position = before.x + 1j * before.y + inside / momentum_z * (1 - turn) / (1j * wave_number)
    exit_inside = inside * turn

    expected = dict(x=position.real, y=position.imag, px=exit_inside.real / p0c,
                    py=exit_inside.imag / p0c,
                    zeta=before.zeta + length - before.beta0 * length * before.energy / momentum_z,
                    ptau=before.ptau)
    for name in COORDINATES:
        np.testing.assert_allclose(getattr(particles, name), expected[name], rtol=0, atol=1e-12)


@pytest.mark.parametrize('backend', BACKENDS)
def test_a_fringe_has_the_length_as_its_equivalent_hard_length(backend):
    """On axis, a uniform E_z = W with fringes is W h(z): the energy gain is
    W int h dz = W L, whatever the fringe width. A 1 Hz field is uniform to
    (omega t)^2 ~ 1e-16 over the transit."""
    gradient, length = 5e6, .5
    p0c = PROTON * np.sqrt(1.2**2 - 1)
    for width in (2e-2, 1e-3):
        particles = xt.Particles(mass0=PROTON, p0c=p0c, zeta=[0., 1e-2], delta=[0., 1e-3])
        energy = particles.energy.copy()
        LorentzIntegrator(length, rf=HarmonicField([0.], [gradient], 1.), fringe_width=width,
                          rtol=1e-14, backend=backend).track(particles)
        # To the integrators' tolerance, summed over their steps, on the energy itself.
        assert np.all(abs(particles.energy - energy - gradient * length) < 1e-12 * energy)
        assert np.all(particles.x == 0.) and np.all(particles.px == 0.)

        # The fringe reaches 6.5 w past the plane, and the field vanishes beyond.
        fields = LorentzIntegrator(length, rf=HarmonicField([0.], [gradient], 1.),
                                   fringe_width=width).fields
        at = [fields(np.zeros(1), np.zeros(1), z, np.zeros(1))[0][2, 0]
              for z in (length / 2 + 3 * width, length / 2 + 6.6 * width, length)]
        # 1 - erf(3) keeps 11 digits of erfc(3).
        np.testing.assert_allclose(at[0], gradient * erfc(3.) / 2, rtol=1e-10)
        assert at[1] == at[2] == 0.


@allow_kernel_compilation
def test_fringes_have_both_ends_and_series_that_cannot_be_summed_are_refused():
    """A fringe field has both its ends. At the exact radial order the fringe's
    series in the envelope's derivatives converges only within about a fringe
    width of the axis in double precision, and the static field's likewise;
    beyond, the integrator refuses rather than truncate, saying what to
    change. So do the hard faces' series far off axis."""
    with pytest.raises(ValueError, match='both its ends'):
        LorentzIntegrator(1., fringe_width=1e-2, faces=(True, False))
    rf = HarmonicField([1.4 * K, -1.4 * K], [1e6, 5e5], FREQUENCY)
    for backend, error in (('python', 'give a radial order'), ('c', 'failed to cross')):
        particles = xt.Particles(mass0=PROTON, p0c=2e9, x=2e-2)
        with pytest.raises(RuntimeError, match=error):
            LorentzIntegrator(.5, rf=rf, fringe_width=1e-3, backend=backend).track(particles)
    particles = xt.Particles(mass0=PROTON, p0c=2e9, x=2e-2)
    LorentzIntegrator(.5, rf=rf, order=4, fringe_width=1e-3, backend='c').track(particles)
    assert particles.state[0] == 1

    octupole = StaticField(normal=[0., 0., 0., 50.])
    with pytest.raises(RuntimeError, match='too narrow for this distance from the axis$'):
        LorentzIntegrator(.5, static=octupole, fringe_width=1e-3).track(
            xt.Particles(mass0=PROTON, p0c=2e9, x=5e-2))
    with pytest.raises(RuntimeError, match='too far from the axis for the exact face'):
        LorentzIntegrator(.5, rf=HarmonicField([80., -80.], [1e7, 1e7], FREQUENCY)).track(
            xt.Particles(mass0=PROTON, p0c=2e9, x=.3))


# Orbits in closed form

@pytest.mark.parametrize('backend', BACKENDS)
def test_without_field_the_crossing_is_the_exact_drift(backend):
    """Straight lines at constant momentum; the transit time is L E / (P_z c^2).
    A particle that is not alive is left as it is, and has no radiated energy."""
    length, p0c = .7, 2e9
    particles = xt.Particles(mass0=PROTON, p0c=p0c,
                             **{name: values + [0.] for name, values in TWO_PARTICLES.items()})
    particles.state[2] = 0
    before = particles.copy()
    integrator = LorentzIntegrator(length, rf=HarmonicField([0.], [0.], FREQUENCY),
                                   radiation=True, backend=backend)
    integrator.track(particles)

    momentum_x, momentum_y = before.px[:2] * p0c, before.py[:2] * p0c
    momentum_z = np.sqrt(before.energy[:2]**2 - PROTON**2 - momentum_x**2 - momentum_y**2)
    expected = dict(x=before.x[:2] + length * momentum_x / momentum_z, px=before.px[:2],
                    y=before.y[:2] + length * momentum_y / momentum_z, py=before.py[:2],
                    zeta=before.zeta[:2] + length
                         - before.beta0[:2] * length * before.energy[:2] / momentum_z,
                    ptau=before.ptau[:2])
    for name in COORDINATES:
        np.testing.assert_allclose(getattr(particles, name)[:2], expected[name],
                                   rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(particles.s[:2], length, rtol=1e-15)

    for name in COORDINATES + ('s',):
        assert getattr(particles, name)[2] == getattr(before, name)[2]
    assert np.all(integrator.radiated_energy[:2] == 0.)
    assert np.isnan(integrator.radiated_energy[2])


@pytest.mark.parametrize('backend', BACKENDS)
def test_uniform_longitudinal_field_gives_the_closed_form_orbit(backend):
    """In a uniform E_z continuing past the planes the energy grows linearly along
    z and P_perp is conserved, so with m_T^2 = m^2 + P_perp^2: x gains
    P_x [acosh(E / m_T)] / (q E_z) and c t gains [P_z] / (q E_z). A 1 Hz field
    is uniform to (omega t)^2 ~ 1e-16 over the transit."""
    gradient, length = 5e6, .5
    p0c = PROTON * np.sqrt(1.2**2 - 1)
    particles = xt.Particles(mass0=PROTON, p0c=p0c, **TWO_PARTICLES)
    before = particles.copy()
    LorentzIntegrator(length, rf=HarmonicField([0.], [gradient], 1.), faces=False,
                      backend=backend).track(particles)

    momentum_x, momentum_y = before.px * p0c, before.py * p0c
    transverse_mass = np.sqrt(PROTON**2 + momentum_x**2 + momentum_y**2)
    energy_in = before.energy
    energy_out = energy_in + gradient * length
    momentum_z_in = np.sqrt(energy_in**2 - transverse_mass**2)
    momentum_z_out = np.sqrt(energy_out**2 - transverse_mass**2)
    path = (np.arccosh(energy_out / transverse_mass)
            - np.arccosh(energy_in / transverse_mass)) / gradient

    expected = dict(x=before.x + momentum_x * path, px=before.px,
                    y=before.y + momentum_y * path, py=before.py,
                    zeta=before.zeta + length
                         - before.beta0 * (momentum_z_out - momentum_z_in) / gradient,
                    ptau=(energy_out - before.energy0) / p0c)
    for name in COORDINATES:
        np.testing.assert_allclose(getattr(particles, name), expected[name], rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize('backend', BACKENDS)
def test_uniform_longitudinal_radiation_at_high_gamma(backend):
    gradient, length = 1e6, 1e-3
    particles = xt.Particles('electron', gamma0=1e9)
    wave = HarmonicField([K], [gradient], FREQUENCY)
    motion = LorentzIntegrator(length, rf=wave, faces=False, radiation=True,
                               backend=backend, rtol=1e-12)
    motion.track(particles)

    # With longitudinal acceleration, gamma^2 (1 - beta^2) = 1.
    radius = qe / (4 * np.pi * epsilon_0) / ELECTRON
    expected = (2 / 3) * radius / ELECTRON * gradient**2 * length / particles.beta0[0]
    np.testing.assert_allclose(motion.radiated_energy[0], expected, rtol=1e-12)


@pytest.mark.parametrize('backend', BACKENDS)
def test_uniform_dipole_gives_the_circle_its_spin_turn_and_synchrotron_loss(backend):
    """In a uniform B_y continuing past the planes the orbit is a circle of radius
    rho = P / (q B); the spin turns (1 + a gamma) times as far as the momentum
    (Thomas-BMT with v perpendicular to B); the Lienard power radiates (2/3) r
    m c^2 beta^3 gamma^4 / rho^2 per unit path."""
    field_t, length, gamma, anomaly = .05, 1., 100., 1.16e-3
    p0c = ELECTRON * np.sqrt(gamma**2 - 1)
    particles = xt.Particles(mass0=ELECTRON, p0c=p0c, spin_z=1., anomalous_magnetic_moment=anomaly)
    integrator = LorentzIntegrator(length, static=StaticField(normal=[field_t]), faces=False,
                                   spin=True, radiation=True, backend=backend)
    integrator.track(particles)

    # A positive charge in B_y > 0 moving along +z bends towards -x.
    rho = p0c / (clight * field_t)
    angle = np.arcsin(length / rho)
    np.testing.assert_allclose(particles.x[0], -rho * (1 - np.cos(angle)), rtol=1e-11)
    np.testing.assert_allclose(particles.px[0], -np.sin(angle), rtol=1e-11)
    # On the reference energy, zeta = L - beta0 c t = L minus the arc length.
    np.testing.assert_allclose(particles.zeta[0], length - rho * angle, rtol=1e-9)

    turn = (1 + anomaly * gamma) * angle
    np.testing.assert_allclose([particles.spin_x[0], particles.spin_z[0]],
                               [-np.sin(turn), np.cos(turn)], rtol=0, atol=1e-13)

    beta = np.sqrt(1 - 1 / gamma**2)
    radius = qe / (4 * np.pi * epsilon_0) / ELECTRON
    loss_per_metre = 2 / 3 * radius * ELECTRON * beta**3 * gamma**4 / rho**2
    np.testing.assert_allclose(integrator.radiated_energy[0], loss_per_metre * rho * angle,
                               rtol=1e-10)


@pytest.mark.parametrize('backend', BACKENDS)
def test_spin_and_radiation_follow_their_covariant_laws(backend):
    """Integrated independently with SciPy, in covariant form (c = 1, eV and m):
    the Lorentz force; the Thomas-BMT equation for the four-spin,
    dS/dtau = (q/m) [(1 + a) F S + a u (S F u)], with the rest-frame spin
    s = S - gamma S^0 beta / (gamma + 1); and the Larmor power
    -(2/3) r m (a . a), with a = (q/m) F u. An RF field off axis and a solenoid
    profile, continuing past the planes, make every term of the engine's
    three-vector forms count."""
    length, p0c, anomaly, charge = .6, ELECTRON * np.sqrt(30.**2 - 1), 1.16e-3, -1.
    rf = HarmonicField.from_voltage(K * np.array([1., -1., 1.6]), [1., .6, .3j], FREQUENCY,
                                    length, 20e6, 1.1, charge=charge)
    k = 2 * np.pi / length
    static = StaticField(wave_numbers=[0., k, -k], solenoid=[.3, .15, .15])
    particles = xt.Particles(mass0=ELECTRON, q0=charge, p0c=p0c, x=[4e-3, -6e-3],
                             px=[1e-3, -2e-3], y=[-5e-3, 2e-3], py=[5e-4, 1e-3], zeta=[1e-2, -2e-2],
                             delta=[1e-3, -2e-3], spin_x=[.6, 0.], spin_y=[0., .8], spin_z=[.8, .6],
                             anomalous_magnetic_moment=anomaly)
    before = particles.copy()
    integrator = LorentzIntegrator(length, rf=rf, static=static, faces=False, spin=True,
                                   radiation=True, backend=backend)
    integrator.track(particles)

    m, radius = ELECTRON, qe / (4 * np.pi * epsilon_0) / ELECTRON

    def rates(z, state):
        x, y, ct, P = state[0], state[1], state[2], state[3:6]
        S = state[6:10]
        energy = np.sqrt(m**2 + P @ P)
        Ex, Ey, Ez, cBx, cBy = (v[0] for v in rf.fields(np.array([x]), np.array([y]), z,
                                                        np.array([ct])))
        sx, sy, sz = (v[0] for v in static.fields(np.array([x]), np.array([y]), z))
        E, B = np.array([Ex, Ey, Ez]), np.array([cBx + sx, cBy + sy, sz])
        u = np.concatenate([[energy], P]) / m
        dz_dtau = u[3]

        def F_times(v):   # F^{mu nu} v_nu, metric (+, -, -, -)
            return np.concatenate([[E @ v[1:]], E * v[0] + np.cross(v[1:], B)])

        def dot(a, b):
            return a[0] * b[0] - a[1:] @ b[1:]

        force = charge / m * F_times(u)                       # du/dtau
        dS = charge / m * ((1 + anomaly) * F_times(S) + anomaly * u * dot(S, F_times(u)))
        power = -2 / 3 * charge**2 * radius * m * dot(force, force)   # dE/d(ct)
        return np.concatenate([u[1:3] / dz_dtau, [u[0] / dz_dtau], m * force[1:] / dz_dtau,
                               dS / dz_dtau, [power * u[0] / dz_dtau]])

    for i in range(2):
        P = np.array([before.px[i], before.py[i], 0.]) * p0c
        P[2] = np.sqrt(before.energy[i]**2 - m**2 - P[0]**2 - P[1]**2)
        gamma, beta = before.energy[i] / m, P / before.energy[i]
        s = np.array([before.spin_x[i], before.spin_y[i], before.spin_z[i]])
        S = np.concatenate([[gamma * beta @ s], s + gamma**2 / (gamma + 1) * (beta @ s) * beta])
        ct = (-length / 2 - before.zeta[i]) / before.beta0[i]
        start = np.concatenate([[before.x[i], before.y[i], ct], P, S, [0.]])
        end = solve_ivp(rates, (-length / 2, length / 2), start, method='DOP853',
                        rtol=1e-12, atol=1e-15, max_step=np.pi / K / 40).y[:, -1]

        P, S = end[3:6], end[6:10]
        energy = np.sqrt(m**2 + P @ P)
        gamma, beta = energy / m, P / energy
        spin = S[1:] - gamma * S[0] / (gamma + 1) * beta
        expected = dict(x=end[0], y=end[1], px=P[0] / p0c, py=P[1] / p0c,
                        zeta=length / 2 - before.beta0[i] * end[2],
                        ptau=(energy - before.energy0[i]) / p0c,
                        spin_x=spin[0], spin_y=spin[1], spin_z=spin[2])
        for name, value in expected.items():
            np.testing.assert_allclose(getattr(particles, name)[i], value, rtol=1e-9, atol=1e-13)
        np.testing.assert_allclose(integrator.radiated_energy[i], end[10], rtol=1e-8)
        assert end[10] > 0.


@pytest.mark.parametrize('backend', BACKENDS)
def test_a_quadrupole_profile_follows_its_exact_field_in_the_plane(backend):
    """On y = 0 a normal quadrupole of any profile has exactly B_x = B_z = 0 and
    B_y = x G(z, |x|), G = Re sum_m p_m S_2(k_m x) exp(i k_m z), with
    S_2(x) = 2 (2 / x)^2 I_2(x): with the field continuing past the planes the
    orbit stays in the plane and is a 1D problem, integrated here
    independently with SciPy's I_2."""
    length, gradient, p0c = 1., 2., 2e9
    k = 2 * np.pi / length * np.array([0., 1., -1., 3.])
    profile = gradient * np.array([.5, .25, .25, .1j])
    static = StaticField(wave_numbers=k, normal=[np.zeros(4), profile])
    particles = xt.Particles(mass0=PROTON, p0c=p0c, x=[1e-2, -4e-3], px=[1e-3, 2e-3])
    before = particles.copy()
    LorentzIntegrator(length, static=static, faces=False, backend=backend).track(particles)

    energy = before.energy[0]

    def rates(z, state):
        x, momentum_x, ct = state
        momentum_z = np.sqrt(energy**2 - PROTON**2 - momentum_x**2)
        argument = np.where(k == 0., 1., abs(k * x))
        S_2 = np.where(k == 0., 1., 8 / argument**2 * iv(2, argument))
        cB_y = clight * x * np.real(np.sum(profile * S_2 * np.exp(1j * k * z)))
        return [momentum_x / momentum_z, -cB_y, energy / momentum_z]

    for i in range(2):
        start = [before.x[i], before.px[i] * p0c, (-length / 2 - before.zeta[i]) / before.beta0[i]]
        x, momentum_x, ct = solve_ivp(rates, (-length / 2, length / 2), start, method='DOP853',
                                      rtol=1e-13, atol=1e-16).y[:, -1]
        np.testing.assert_allclose(particles.x[i], x, rtol=1e-11)
        np.testing.assert_allclose(particles.px[i], momentum_x / p0c, rtol=1e-11)
        np.testing.assert_allclose(particles.zeta[i], length / 2 - before.beta0[i] * ct,
                                   rtol=0, atol=1e-13)
        assert particles.y[i] == 0. and particles.py[i] == 0.


# Integration

@pytest.mark.parametrize('backend', BACKENDS)
def test_species_of_one_charge_to_mass_ratio_follow_one_orbit(backend):
    """Xtrack scales another species' momenta and energy by its mass ratio, so
    from the same coordinates particles of the same charge over mass move alike:
    through an RF field and a quadrupole, a species of twice the mass and
    charge exits where the reference's does."""
    length, p0c = .6, 2e9
    rf = HarmonicField.from_voltage(K * np.array([1., -1.]), [1., .5], FREQUENCY, length, 5e6,
                                    1.2)
    static = StaticField(normal=[0., 2.])
    exits = []
    for ratio in (1., 2.):
        particles = xt.Particles(mass0=PROTON, p0c=p0c, mass_ratio=ratio, charge_ratio=ratio,
                                 **TWO_PARTICLES)
        LorentzIntegrator(length, rf=rf, static=static, backend=backend).track(particles)
        exits.append(np.array([getattr(particles, name) for name in COORDINATES]))
    assert np.max(abs(exits[0][1] - TWO_PARTICLES['px'])) > 1e-4
    np.testing.assert_allclose(exits[1], exits[0], rtol=0, atol=1e-14)


@pytest.mark.parametrize('backend', BACKENDS)
def test_a_bunch_takes_the_steps_of_its_worst_particle(backend):
    """Both engines hold every particle of a bunch to the tolerance, in the
    body and at the faces. In a quadrupole profile, particles on axis feel no
    force and integrate without error, so an off-axis particle among them
    takes exactly the steps it takes alone and ends identically to round-off;
    an RMS error norm would let the particles on axis dilute its error and
    lengthen its steps. Also on an RF field: a bunch agrees with its particles
    tracked alone to the tolerance."""
    k = 2 * np.pi * np.array([0., 1., -1.])
    static = StaticField(wave_numbers=k, normal=[np.zeros(3), [3., 1.5, 1.5]])
    # No step cap: the error control alone sets the steps.
    integrator = LorentzIntegrator(1., static=static, rtol=1e-8, max_step=1., backend=backend)
    p0c = 2e9
    bunch = xt.Particles(mass0=PROTON, p0c=p0c, x=[2e-2] + [0.] * 99, px=[1e-3] + [0.] * 99)
    alone = xt.Particles(mass0=PROTON, p0c=p0c, x=2e-2, px=1e-3)
    integrator.track(bunch)
    integrator.track(alone)
    # Equal to round-off (4e-15); an RMS norm differs by 2e-9 here.
    for name in ('x', 'px'):
        np.testing.assert_allclose(getattr(bunch, name)[0], getattr(alone, name)[0], rtol=1e-12)

    rng = np.random.default_rng(7)
    gamma = 1.5
    p0c = PROTON * np.sqrt(gamma**2 - 1)
    beta0 = np.sqrt(1 - 1 / gamma**2)
    length = 5 * beta0 * np.pi / K
    field = HarmonicField.from_voltage([np.pi * 5 / length, -np.pi * 5 / length],
                                       [1., .5 * np.exp(-.7j)], FREQUENCY, length, 4e6, 1.2, beta0)
    integrator = LorentzIntegrator(length, rf=field, backend=backend)
    launch = dict(x=rng.uniform(-1e-2, 1e-2, 4), px=rng.uniform(-1e-3, 1e-3, 4),
                  y=rng.uniform(-1e-2, 1e-2, 4), py=rng.uniform(-1e-3, 1e-3, 4),
                  zeta=rng.uniform(-2e-2, 2e-2, 4), delta=rng.uniform(-3e-3, 3e-3, 4))
    start = xt.Particles(mass0=PROTON, p0c=p0c, **launch)
    bunch = start.copy()
    integrator.track(bunch)
    for i in range(4):
        alone = xt.Particles(mass0=PROTON, p0c=p0c, **{name: v[i] for name, v in launch.items()})
        integrator.track(alone)
        for name in COORDINATES:
            change = abs(getattr(alone, name)[0] - getattr(start, name)[i])
            # The floor is the integrator's absolute scale, 1e-15 per step.
            assert abs(getattr(bunch, name)[i] - getattr(alone, name)[0]) <= 1e-10 * change + 1e-14


@pytest.mark.parametrize('backend', BACKENDS)
def test_a_kick_near_the_axis_is_resolved_to_rtol(backend):
    """1 um off axis the kick nears the absolute tolerance; the default steps still
    give it to the relative tolerance, as ten times finer steps confirm."""
    rng = np.random.default_rng(5)
    count = 40
    field = HarmonicField(K * rng.uniform(-9., 9., count),
                          rng.normal(size=count) + 1j * rng.normal(size=count), FREQUENCY)
    p0c = ELECTRON * np.sqrt(10.**2 - 1)
    default = LorentzIntegrator(2., rf=field, backend=backend)
    finer = LorentzIntegrator(2., rf=field, max_step=default.max_step / 10, backend=backend)
    kicks = []
    for integrator in (default, finer):
        particles = xt.Particles(mass0=ELECTRON, p0c=p0c, x=1e-6)
        integrator.track(particles)
        kicks.append(particles.px[0])
    assert abs(kicks[0] - kicks[1]) < 1e-10 * abs(kicks[1])


@pytest.mark.parametrize('field_kind', ['rf', 'static'])
@allow_kernel_compilation
def test_c_reference_accepts_strided_wave_numbers(field_kind):
    wave_numbers = np.array([0., 85., 11., 74.])[::2]
    start = xt.Particles('proton', p0c=1e9)
    ends = []
    for waves in (wave_numbers, wave_numbers.copy()):
        if field_kind == 'rf':
            fields = dict(rf=HarmonicField(waves, [2e6, 1e6], FREQUENCY))
        else:
            fields = dict(static=StaticField(wave_numbers=waves, normal=[[.01, .02]]))
        particles = start.copy()
        LorentzIntegrator(.2, faces=False, backend='c', **fields).track(particles)
        ends.append([getattr(particles, name)[0] for name in COORDINATES])
    np.testing.assert_array_equal(ends[0], ends[1])


@pytest.mark.parametrize('order, fringe_width', [(None, None), (6, None),
                                                (6, 5e-3), (None, 3e-2)])
@allow_kernel_compilation
def test_c_engine_follows_the_python_engine(order, fringe_width):
    """Every field and option at once: RF and static fields with profiles, hard
    ends or fringes, spin and radiation, for a negative charge. Both engines
    take the same steps, so they agree to round-off accumulated over the
    steps: a few ulps with hard ends, and to 1e-12 in fringes, where each
    evaluation of the series is good to some 50 ulps."""
    rng = np.random.default_rng(11)
    count = 3
    gamma, length = 1.25, .45
    p0c = PROTON * np.sqrt(gamma**2 - 1)
    field = HarmonicField.from_voltage(K * np.array([2., -2., .7, 3.1]), [1., .4, .2j, .05],
                                       FREQUENCY, length, 5e6, 1.2, .5, charge=-1.)
    static = StaticField(wave_numbers=[0., 4., -7.], solenoid=[.8, .1, -.05j],
                         normal=[[1e-3, 0., 2e-4], [.4, .1j, 0.], [-2., 0., .5]],
                         skew=[[0., 0., 0.], [.1, 0., -.05], [0., 0., 0.], [30., 5., 0.]])
    start = xt.Particles(mass0=PROTON, q0=-1., p0c=p0c,
                         x=rng.uniform(-1e-2, 1e-2, count), px=rng.normal(0, 1e-4, count),
                         y=rng.uniform(-1e-2, 1e-2, count), py=rng.normal(0, 1e-4, count),
                         zeta=rng.normal(0, 1e-2, count), delta=rng.normal(0, 1e-3, count),
                         spin_x=.6, spin_z=.8, anomalous_magnetic_moment=1.79)

    ends, radiated = [], []
    for backend in ('python', 'c'):
        integrator = LorentzIntegrator(length, rf=field, static=static, order=order,
                                       fringe_width=fringe_width, spin=True, radiation=True,
                                       backend=backend)
        particles = start.copy()
        integrator.track(particles)
        assert np.all(particles.state == 1)
        ends.append(particles)
        radiated.append(integrator.radiated_energy)

    tolerance = 1e-14 if fringe_width is None else 1e-12
    for name in ('x', 'px', 'y', 'py', 'energy', 'spin_x', 'spin_y', 'spin_z'):
        values = [getattr(particles, name) for particles in ends]
        assert np.max(abs(values[1] - values[0])) <= tolerance * np.max(abs(values[0])), name
    # zeta = L / 2 - beta0 c t carries the round-off of c t, of the length's size.
    assert np.max(abs(ends[1].zeta - ends[0].zeta)) <= tolerance * length
    assert np.all(radiated[0] > 0.)
    assert np.max(abs(radiated[1] - radiated[0])) <= tolerance * np.max(radiated[0])
