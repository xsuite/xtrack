# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #
"""
Reference orbits through RF and static fields.

The Lorentz force, the Thomas-BMT spin precession and the Lienard radiated
energy are integrated along z by an adaptive eighth-order Runge-Kutta method
(DOP853), in fields written directly from Maxwell's equations. Nothing here
uses an Xtrack element, map, gauge or calibration, so it can check them.

Fields
------
Every field is the exact solution of Maxwell's equations for an on-axis
profile g(z). The RF field is a sum of space harmonics,

    E_z(0, z, t) = Re[g(z) exp(-i omega t)],    g(z) = h(z) sum_m c_m exp(i k_m z),

and off axis, with L = d_z^2 + k^2 and k = omega / c,

    E_z     = Re sum_n (-r^2 / 4)^n / n!^2           L^n g
    E_r     = Re -(r / 2) sum_n (-r^2 / 4)^n / (n! (n+1)!) d_z L^n g
    c B_phi = Re -(i k r / 2) sum_n (-r^2 / 4)^n / (n! (n+1)!) L^n g,

each times exp(-i omega t). Where h = 1, L^n g = kappa_m^2n g for each
harmonic, kappa_m^2 = k^2 - k_m^2, and the sums are J0(kappa r) and
J1(kappa r) / (kappa r) (I0, I1 for slow harmonics). The static field is a
solenoid and normal and skew multipoles, each with its own profile; off axis
they are the corresponding series in the profile's even and odd derivatives.

Ends
----
The fields fill a region of length L. How they end is one of two explicit
models.

With ``fringe_width`` w, every profile carries the envelope

    h(z) = [erf((z + L / 2) / w) - erf((z - L / 2) / w)] / 2,

whose equivalent hard length is L, and the field is the series above with
every derivative of h it brings, to all radial orders: a true Maxwell field
with smooth fringes. Nothing is approximated at the ends. At the exact radial
order double precision sums the series within about a fringe width of the
axis; beyond, the integrator refuses rather than truncate, and asks for an
order.

Without, the ends are hard, h a step. A hard end is a limit, and only part
of it exists: as w -> 0 the true fringe's effect converges at first order in
the field, at every radial order, but its higher orders grow without bound
(as 1 / w at second order). A hard end therefore needs a definition beyond
first order, and here it is the exact flow of the end's first-order
generator. In canonical coordinates, continuous across the plane,

    G = -q int A_edge . dx

along the orbit's tangent at the plane, A_edge the part of the true vector
potential that the step leaves out, in the temporal gauge for the RF field
(phi = 0, A = E / (i omega)) and in the axial gauge for the static field
(A_z = 0, A vanishing outside that end). The face is the canonical map
exp(:G:): its first-order part is the true fringe's limit, it is symplectic,
and nothing is extrapolated. G is summed to convergence over the radial
orders, or to the RF field's ``order``. Inside, the kinetic momentum is the
canonical one less q A at the plane. The spin turns with the face by the
Thomas-BMT rotation of the end's fields integrated along the same tangent;
a face does not radiate. test_lorentz_reference checks the first-order part
of every face against the fringe field as w -> 0, and the faces'
symplecticity.

`LorentzIntegrator` tracks `xtrack.Particles` through the region, as an
element does.
"""
from functools import lru_cache, reduce
from itertools import islice
from math import factorial, lgamma
from pathlib import Path

import numpy as np
import xobjects as xo
from scipy.constants import c as CLIGHT, e as QELEM, epsilon_0
from scipy.integrate import solve_ivp
from scipy.integrate._ivp.rk import DOP853
from scipy.special import erf, i0, i1, j0, j1

# e / (4 pi epsilon_0) [V m]: divided by a rest energy in eV, the classical
# radius of a unit charge of that mass.
_COULOMB = QELEM / (4 * np.pi * epsilon_0)

# Largest number of terms of a radial series summed to convergence.
_MAX_TERMS = 60

# A fringe of width w reaches 6.5 w past each end plane: erfc(6.5) = 4e-20.
_FRINGE_REACH = 6.5


class HarmonicField:
    """
    Axisymmetric RF field, a sum of space harmonics.

    Parameters
    ----------
    wave_numbers : array_like
        Longitudinal wave numbers k_m [1/m] of the harmonics.
    amplitudes : array_like of complex
        On-axis amplitudes c_m [V/m].
    frequency : float
        RF frequency [Hz].
    """

    def __init__(self, wave_numbers, amplitudes, frequency):
        self.wave_numbers = np.atleast_1d(np.asarray(wave_numbers, float))
        self.amplitudes = np.atleast_1d(np.asarray(amplitudes, complex))
        if (self.wave_numbers.shape != self.amplitudes.shape
                or self.wave_numbers.ndim != 1):
            raise ValueError('wave_numbers and amplitudes must be equal-length 1D arrays')

        self.frequency = float(frequency)
        if not self.frequency > 0.:
            raise ValueError('frequency must be positive')

    @property
    def k(self):
        """Free-space wave number omega / c [1/m]."""
        return 2 * np.pi * self.frequency / CLIGHT

    def rating(self, beta, length):
        """
        Energy-gain phasor of a particle crossing the field at constant speed.

        Parameters
        ----------
        beta : float
            Speed of the particle over c. It crosses z = 0 at t = 0.
        length : float
            Length [m] of the field region, centred on z = 0, with hard ends.

        Returns
        -------
        complex
            Phasor [eV per unit charge] whose real part is the energy gain.
        """
        half = length / 2
        detuning = self.wave_numbers - self.k / beta
        return self.amplitudes @ (2 * half * np.sinc(detuning * half / np.pi))

    @classmethod
    def from_voltage(cls, wave_numbers, amplitudes, frequency, length, voltage, phase,
                     calibration_beta=1., charge=1.):
        """
        Field scaled to a voltage, as Xtrack's cavities are.

        A particle of `charge` at `calibration_beta` crossing z = 0 at t = 0
        gains ``|charge| * voltage * sin(phase)``, on crest at ``phase = pi / 2``,
        whatever the sign of its charge, as in Xtrack. As in Xtrack too, the
        phase grows with arrival time: crossing at c t, it gains
        ``|charge| * voltage * sin(phase + k c t)``.

        Parameters
        ----------
        wave_numbers, amplitudes, frequency
            As for `HarmonicField`; only the ratios of the amplitudes matter.
        length : float
            Length [m] of the field region.
        voltage : float
            Energy gain on crest [V].
        phase : float
            RF phase [rad].
        calibration_beta : float, optional
            Speed over c of the particle that sets the scale.
        charge : float, optional
            Charge [e] of the particles; a negative charge reverses the field.

        Returns
        -------
        HarmonicField
        """
        field = cls(wave_numbers, amplitudes, frequency)
        scale = (np.sign(charge) * voltage * np.exp(-1j * (phase - np.pi / 2))
                 / field.rating(calibration_beta, length))
        return cls(wave_numbers, field.amplitudes * scale, frequency)

    def radial_factors(self, r, order=None):
        """
        Radial dependence of each harmonic where h = 1.

        Parameters
        ----------
        r : ndarray, shape (N,)
            Distances from the axis [m].
        order : int, optional
            None for the exact Bessel factors, or an even integer n for their
            series in -kappa^2 r^2 / 4, with E_z to r^n and E_r, c B_phi to
            r^(n - 1).

        Returns
        -------
        A, B : ndarray, shape (N, harmonics)
            ``A = J0(kappa r)`` and ``B = -J1(kappa r) / (kappa r)``, or their
            series (I0, I1 for slow harmonics).
        """
        kappa2 = self.k**2 - self.wave_numbers**2

        if order is not None:
            u = -np.outer(r * r, kappa2) / 4
            A = sum(u**n / factorial(n)**2 for n in range(order // 2 + 1))
            B = -sum(u**n / (factorial(n) * factorial(n + 1))
                     for n in range(order // 2)) / 2
            return A, B

        argument = np.outer(r, np.sqrt(np.abs(kappa2)))
        A = np.empty_like(argument)
        B = np.empty_like(argument)
        for selected, zero, one in ((kappa2 > 0, j0, j1), (kappa2 < 0, i0, i1)):
            if not selected.any():
                continue
            x = argument[:, selected]
            on_axis = x == 0.
            A[:, selected] = zero(x)
            B[:, selected] = np.where(on_axis, -.5, -one(x) / np.where(on_axis, 1., x))

        # A harmonic at the speed of light is uniform across the aperture.
        synchronous = kappa2 == 0
        A[:, synchronous], B[:, synchronous] = 1., -.5
        return A, B

    def fields(self, x, y, z, ct, order=None, envelope=None):
        """
        Electric and magnetic fields at the particles.

        Parameters
        ----------
        x, y, ct : ndarray, shape (N,)
            Transverse positions [m] and times c t [m] of the particles.
        z : float
            Longitudinal position [m].
        order : int, optional
            None for the exact field, or an even integer: E_z to r^order and
            E_r, c B_phi to r^(order - 1).
        envelope : ndarray, optional
            The envelope h and its derivatives along z at z, for a fringe; by
            default h = 1.

        Returns
        -------
        Ex, Ey, Ez, cBx, cBy : ndarray, shape (N,)
            Fields [V/m]; c B_z is zero.
        """
        wave = np.outer(np.exp(-1j * self.k * ct),
                        self.amplitudes * np.exp(1j * self.wave_numbers * z))
        if envelope is None:
            A, B = self.radial_factors(np.hypot(x, y), order)
            Ez = np.real(np.sum(wave * A, axis=1))
            radial = np.real(np.sum(1j * self.wave_numbers * wave * B, axis=1))
            azimuthal = np.real(np.sum(1j * self.k * wave * B, axis=1))
            return radial * x, radial * y, Ez, -azimuthal * y, azimuthal * x

        r = np.maximum(np.hypot(x, y), 1e-300)
        fields = np.zeros((5, len(x)))
        remedy = ('the fringe is too narrow for this distance from the axis; give a radial '
                  'order or a wider fringe' if order is None else 'the fringe is too narrow '
                  'for this radial order; give a lower order or a wider fringe')
        for m, alpha in enumerate(self.wave_numbers):
            transverse, azimuthal = (abs(alpha) + self.k) * r, self.k * r

            def size(c):
                # E_z, E_r and c B_phi in the field's scale where h = 1.
                return reduce(np.maximum, [abs(c[2]), np.hypot(abs(c[0]), abs(c[1])) / transverse,
                                           np.hypot(abs(c[3]), abs(c[4])) / azimuthal])

            terms = (_at(term, envelope, remedy)
                     for term in _rf_terms(alpha, self.k, order, [x], [y]))
            fields += [np.real(wave[:, m] * c)
                       for c in _summed(terms, None if order else size, remedy)]
        return tuple(fields)


class StaticField:
    """
    Static magnetic field: a solenoid and normal and skew multipoles.

    Each component has an on-axis profile along z of space harmonics,
    ``g(z) = Re[sum_m p_m exp(i k_m z)]`` on wave numbers k_m shared by all
    components; k_m = 0 is a uniform field. Off axis the field is the exact
    solution of Maxwell's equations for that profile. The solenoid's is

        B_z = Re sum_n (-r^2 / 4)^n / n!^2 g^(2n),
        B_r = Re -(r / 2) sum_n (-r^2 / 4)^n / (n! (n+1)!) g^(2n+1),

    and the multipole of order n, azimuthal order j = n + 1, is B = grad(U G)
    with U = Im(w^j) / j (normal) or Re(w^j) / j (skew), w = x + i y, and

        G = Re sum_l (-r^2 / 4)^l j! / (l! (j + l)!) g^(2l),

    to leading order ``B_y + i B_x = (normal_n + i skew_n)(z) w^n``. Where the
    profile is h = 1 times its harmonics, the harmonics of azimuthal order j
    carry ``S_j(k r) = j! (2 / (k r))^j I_j(k r)``.

    Parameters
    ----------
    wave_numbers : array_like, optional
        Wave numbers k_m [1/m] of the profiles; by default one, 0: uniform.
    solenoid : array_like of complex, optional
        Harmonics p_m [T] of the solenoid's B_z.
    normal, skew : array_like of complex, optional
        Harmonics [T/m^n] of each multipole, shape (orders, harmonics): row n
        is the multipole of order n, 0 a dipole and 1 a quadrupole gradient.
        With one wave number a 1D array gives one value per order.
    """

    def __init__(self, wave_numbers=(0.,), solenoid=0., normal=(), skew=()):
        self.wave_numbers = np.atleast_1d(np.asarray(wave_numbers, float))
        harmonics = len(self.wave_numbers)

        self.solenoid = np.broadcast_to(np.asarray(solenoid, complex), (harmonics,)).copy()
        orders = max(len(normal), len(skew))
        multipoles = []
        for values in (normal, skew):
            values = np.asarray(values, complex)
            if values.ndim == 1:
                values = values[:, None] * np.ones(harmonics)
            table = np.zeros((orders, harmonics), complex)
            table[:len(values)] = values
            multipoles.append(table)
        self.normal, self.skew = multipoles

    def _components(self):
        """(azimuthal order j, skew, wave number, c p) of every nonzero harmonic;
        j = 0 is the solenoid."""
        for k, p in zip(self.wave_numbers, self.solenoid):
            if p != 0:
                yield 0, False, k, CLIGHT * p
        for skew, table in ((False, self.normal), (True, self.skew)):
            for n, row in enumerate(table):
                for k, p in zip(self.wave_numbers, row):
                    if p != 0:
                        yield n + 1, skew, k, CLIGHT * p

    def fields(self, x, y, z, envelope=None):
        """
        Magnetic field at the particles.

        Parameters
        ----------
        x, y : ndarray, shape (N,)
            Transverse positions [m].
        z : float
            Longitudinal position [m].
        envelope : ndarray, optional
            The envelope h and its derivatives along z at z, for a fringe; by
            default h = 1.

        Returns
        -------
        cBx, cBy, cBz : ndarray, shape (N,)
            c times the field [V/m].
        """
        if envelope is not None:
            cB = np.zeros((3, len(x)))
            for j, skew, k, cp in self._components():
                # The components in the field's scale, r^(j - 1) for a multipole.
                weight = 1. if j == 0 else 1 / np.maximum(np.hypot(x, y)**(j - 1), 1e-300)
                remedy = 'the fringe is too narrow for this distance from the axis'
                terms = (_at(term, envelope, remedy)
                         for term in _static_terms(j, skew, k, [x], [y]))
                phase = cp * np.exp(1j * k * z)
                cB += [np.real(phase * c)
                       for c in _summed(terms, lambda c: weight * _largest(c), remedy)]
            return tuple(cB)

        k = self.wave_numbers
        phasors = np.exp(1j * k * z)
        u = np.outer(x * x + y * y, k * k / 4)
        w = x + 1j * y

        # Solenoid: B_z = Re sum p S_0, B_r = r Re sum (-i k p / 2) S_1.
        solenoid = self.solenoid * phasors
        Bz = np.real(_radial_series(0, u) @ solenoid)
        radial = np.real(_radial_series(1, u) @ (-.5j * k * solenoid))
        Bx, By = x * radial, y * radial

        # Multipole of azimuthal order j: B = grad(U G), U harmonic in the
        # transverse plane and G = Re sum p S_j(k r) e^(i k z).
        for n, (normal, skew) in enumerate(zip(self.normal, self.skew)):
            j = n + 1
            S_j, S_next = _radial_series(j, u), _radial_series(j + 1, u)
            lower = w**n
            for coefficients, U, U_x, U_y in (
                    (normal, (w**j).imag / j, lower.imag, lower.real),
                    (skew, (w**j).real / j, lower.real, -lower.imag)):
                if not np.any(coefficients):
                    continue
                terms = coefficients * phasors
                G = np.real(S_j @ terms)
                G_r = np.real(S_next @ (k * k / (2 * (j + 1)) * terms))   # (dG/dx) / x
                G_z = np.real(S_j @ (1j * k * terms))
                Bx = Bx + U_x * G + U * x * G_r
                By = By + U_y * G + U * y * G_r
                Bz = Bz + U * G_z

        return CLIGHT * Bx, CLIGHT * By, CLIGHT * Bz


def _radial_series(order, u):
    """
    S_j = j! sum_l u^l / (l! (j + l)!), u = (k r / 2)^2: the radial factor
    j! (2 / (k r))^j I_j(k r) of a static harmonic, equal to 1 on axis.
    """
    term = np.ones_like(u)
    total = term.copy()
    index = 0
    while np.any(term > 1e-17 * total):
        index += 1
        term = term * u / (index * (order + index))
        total = total + term
    return total


# Series of the fields in the derivatives of the profile.
#
# Term n of a harmonic's field is a list of components, each a polynomial in u
# along a line (x + x' u, y + y' u), coefficients ascending, times an operator
# on h(z) e^(i k z) held as its symbol: d_z -> sigma + i k, coefficients
# ascending in sigma. A line without slopes is the point (x, y). The
# coefficients are arrays over the particles or, at a face, _Jet. On a
# fringe's envelope a symbol weighs the envelope's derivatives (_at); across a
# unit step of h along the line it is the step rule (_across). The same terms
# give the fringe fields, the faces' generators and spin turns, and the steps
# of the faces' potentials.

def _polymul(a, b):
    out = [0.] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            out[i + j] = out[i + j] + ai * bj
    return out


def _rf_terms(alpha, k, order, X, Y):
    """
    Terms n = 0, 1, ... of an RF harmonic's E_x, E_y, E_z, c B_x, c B_y, per
    unit c_m e^(i (alpha z - k c t)), along the line (X, Y): to n = order / 2
    for E_z and before it for the others, or without end for the exact field.
    """
    kappa2 = k * k - alpha * alpha
    r2 = [a + b for a, b in zip(_polymul(X, X), _polymul(Y, Y))]
    Q = [1.]                                        # (r^2)^n
    S = np.array([1. + 0j])                         # (d_z^2 + k^2)^n
    along = across = 1.                             # (-1/4)^n / n!^2, / (n! (n+1)!)
    n = 0
    while order is None or n <= order // 2:
        if order is not None and n == order // 2:
            across = 0.
        radial = np.convolve(S, [1j * alpha, 1.])   # d_z (d_z^2 + k^2)^n
        XQ, YQ = _polymul(X, Q), _polymul(Y, Q)
        yield [([-across / 2 * v for v in XQ], radial), ([-across / 2 * v for v in YQ], radial),
               ([along * v for v in Q], S),
               ([.5j * k * across * v for v in YQ], S), ([-.5j * k * across * v for v in XQ], S)]
        n += 1
        S = np.convolve(S, [kappa2, 2j * alpha, 1.])
        Q = _polymul(Q, r2)
        along *= -.25 / (n * n)
        across *= -.25 / (n * (n + 1))


def _static_terms(j, skew, k, X, Y):
    """
    Terms n = 0, 1, ... of a static harmonic's c B_x, c B_y, c B_z, per unit
    c p e^(i k z), along the line (X, Y): the solenoid for j = 0, else the
    multipole of azimuthal order j, B = grad(U G) with U = Im(w^j) / j or
    Re(w^j) / j and G = sum_n (-1/4)^n j! / (n! (j + n)!) r^2n g^(2n).
    """
    r2 = [a + b for a, b in zip(_polymul(X, X), _polymul(Y, Y))]
    Q = [1.]                                        # (r^2)^n
    even = np.array([1. + 0j])                      # d_z^2n
    n = 0
    if j == 0:
        along = across = 1.                         # (-1/4)^n / n!^2, / (n! (n+1)!)
        while True:
            odd = np.convolve(even, [1j * k, 1.])
            XQ, YQ = _polymul(X, Q), _polymul(Y, Q)
            yield [([-across / 2 * v for v in XQ], odd), ([-across / 2 * v for v in YQ], odd),
                   ([along * v for v in Q], even)]
            n += 1
            even = np.convolve(odd, [1j * k, 1.])
            Q = _polymul(Q, r2)
            along *= -.25 / (n * n)
            across *= -.25 / (n * (n + 1))
    else:
        w = [x + 1j * y for x, y in zip(X, Y)]
        lower = [1.]
        for _ in range(j - 1):
            lower = _polymul(lower, w)
        U = [(v.real if skew else v.imag) / j for v in _polymul(lower, w)]
        U_x = [v.real if skew else v.imag for v in lower]
        U_y = [-v.imag if skew else v.real for v in lower]
        XU, YU = _polymul(X, U), _polymul(Y, U)
        a, previous = 1., None                          # (-1/4)^n j! / (n! (j+n)!), (r^2)^(n-1)
        while True:
            Bx, By = _polymul(U_x, Q), _polymul(U_y, Q)
            if n:
                gradient = [2 * n * v for v in previous]    # d(r^2n) / d(r^2)
                Bx = [b + v for b, v in zip(Bx, _polymul(XU, gradient))]
                By = [b + v for b, v in zip(By, _polymul(YU, gradient))]
            odd = np.convolve(even, [1j * k, 1.])
            yield [([a * v for v in Bx], even), ([a * v for v in By], even),
                   ([a * v for v in _polymul(U, Q)], odd)]
            n += 1
            even = np.convolve(odd, [1j * k, 1.])
            previous, Q = Q, _polymul(Q, r2)
            a *= -.25 / (n * (j + n))


def _at(term, envelope, remedy):
    """A term's components at the line's point, on the envelope h and its
    derivatives; `remedy` says what to change when they run out."""
    if max(len(symbol) for _, symbol in term) > len(envelope):
        raise RuntimeError('the fringe series needs derivatives of the envelope beyond '
                           f'double precision: {remedy}')
    return [P[0] * (symbol @ envelope[:len(symbol)]) for P, symbol in term]


def _step_rule(P, T, s):
    """
    sum_j P_j (-1)^j T^(j)(s): along a line z = z0 + u, for h a unit step at
    z0, int P(u) e^(-s u) Phi(d_u) h du with T = (Phi - Phi(0)) / sigma. Here
    e^(-s u) is the field's phase along the orbit and s, a _Jet, is -i times
    its rate; the gradient of T^(j)(s) is T^(j+1)(s) times that of s.
    """
    T, derivatives = np.asarray(T), []
    for _ in range(min(len(P), len(T)) + 1):
        derivatives.append(np.polyval(T[::-1], s.v) if len(T) else 0.)
        T = T[1:] * np.arange(1, len(T))
    total = 0.
    for j in range(len(derivatives) - 1):
        total = total + (-1)**j * P[j] * _Jet(derivatives[j], derivatives[j + 1] * s.d)
    return total


def _across(term, s):
    """A term's components integrated along the line across a unit step of h."""
    return [_step_rule(P, symbol[1:], s) for P, symbol in term]


def _axial(symbol, k):
    """
    A static component e^(i k z) Phi(d_z) h, Phi = symbol less its value on
    h = 1, has the antiderivative along z C e^(i k z0) h + e^(i k z) Psi(d_z) h:
    a step C = (Phi / sigma)(-i k) and a part at the face, Psi = sigma Q with
    Q = (Phi / sigma - C) / (sigma + i k). Returns C and Q.
    """
    over = np.array(symbol[1:])
    if not np.any(over):
        return 0., np.zeros(0, complex)
    C = np.polyval(over[::-1], -1j * k)
    over[0] -= C
    # Synthetic division by (sigma + i k), from the top coefficient down.
    quotient = np.zeros(len(over) - 1, complex)
    carry = over[-1]
    for i in range(len(over) - 1, 0, -1):
        quotient[i - 1] = carry
        carry = over[i - 1] - 1j * k * carry
    return C, quotient


def _largest(components):
    """The largest magnitude among the components, per particle."""
    return reduce(np.maximum, [abs(v) for v in components])


def _summed(terms, size=None, remedy=''):
    """
    The sum of a series, each term a list of components. A finite series,
    without `size`, is summed whole; otherwise to convergence, each particle's
    terms measured by size(components) in the field's scale. The sum stops
    once two successive terms are below 1e-17 of the sum or of 1, and fails,
    saying `remedy`, if a term grew beyond 1e6 of them: the cancellation would
    cost the precision.
    """
    terms = iter(terms)
    total = next(terms)
    if size is None:
        for term in terms:
            total = [t + v for t, v in zip(total, term)]
        return total

    largest, small = size(total), 0
    for term in islice(terms, _MAX_TERMS - 1):
        total = [t + v for t, v in zip(total, term)]
        current, reference = size(term), np.maximum(size(total), 1.)
        largest = np.maximum(largest, current)
        small = small + 1 if np.all(current <= 1e-17 * reference) else 0
        if small == 2:
            if np.any(largest > 1e6 * reference):
                raise RuntimeError(f'radial series lost its precision: {remedy}')
            return total
    raise RuntimeError(f'radial series did not converge: {remedy}')


def _envelope(z, half, width, count):
    """
    h(z) = [erf((z + half) / w) - erf((z - half) / w)] / 2 and its first
    count - 1 derivatives. Each end adds e_m = h^(m) of erf(a) / 2, a = (z -+
    half) / w, from d^n/da^n exp(-a^2) = (-1)^n H_n(a) exp(-a^2) in the form
    e_(m+1) = -(2 a / w) e_m - (2 (m - 1) / w^2) e_(m-1), which never holds a
    value larger than the derivatives themselves.
    """
    out = np.zeros(count)
    out[0] = (erf((z + half) / width) - erf((z - half) / width)) / 2
    for end, sign in ((z + half, 1.), (z - half, -1.)):
        a = end / width
        previous, current = 0., sign * np.exp(-a * a) / (width * np.sqrt(np.pi))
        for m in range(1, count):
            out[m] += current
            previous, current = (current,
                                 -2 * a / width * current - 2 * (m - 1) / width**2 * previous)
    return out


class _Jet:
    """
    A value v, shape (N,), and its exact gradient d, shape (6, N), along the
    six coordinates of the state: the faces' generators need their gradients
    to round-off, which finite differences would not give.
    """

    __slots__ = ('v', 'd')

    def __init__(self, v, d):
        self.v, self.d = v, d

    def __add__(self, other):
        if isinstance(other, _Jet):
            return _Jet(self.v + other.v, self.d + other.d)
        return _Jet(self.v + other, self.d)

    __radd__ = __add__

    def __neg__(self):
        return _Jet(-self.v, -self.d)

    def __sub__(self, other):
        return self + -other

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        if isinstance(other, _Jet):
            return _Jet(self.v * other.v, self.d * other.v + other.d * self.v)
        return _Jet(self.v * other, self.d * other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, _Jet):
            v = self.v / other.v
            return _Jet(v, (self.d - v * other.d) / other.v)
        return _Jet(self.v / other, self.d / other)

    def __abs__(self):
        return np.maximum(np.abs(self.v), np.max(np.abs(self.d), axis=0))

    def exp(self):
        value = np.exp(self.v)
        return _Jet(value, value * self.d)

    def sqrt(self):
        root = np.sqrt(self.v)
        return _Jet(root, self.d / (2 * root))

    @property
    def real(self):
        return _Jet(np.real(self.v), np.real(self.d))

    @property
    def imag(self):
        return _Jet(np.imag(self.v), np.imag(self.d))


class _WorstParticleDOP853(DOP853):
    """
    SciPy's DOP853 holding every particle of a bunch to the tolerance.

    The Python engine integrates a bunch as one ODE system. SciPy measures the
    error of a step as the RMS over the whole state, which lets one badly
    resolved particle hide among well-resolved ones. This subclass measures it
    per particle and accepts a step only if the worst particle meets the
    tolerance. It overrides SciPy's private `_estimate_error_norm`, keeping
    SciPy's formula per particle; the guard below the class catches a SciPy
    that drops the hook.

    Parameters
    ----------
    components : int
        Number of blocks in the state, each of one value per particle.
    """

    def __init__(self, *args, components, **options):
        super().__init__(*args, **options)
        self.components = components

    def _estimate_error_norm(self, K, h, scale):
        # SciPy's fifth- and third-order error estimates, per component.
        err5 = (np.dot(K.T, self.E5) / scale).reshape(self.components, -1)
        err3 = (np.dot(K.T, self.E3) / scale).reshape(self.components, -1)

        # SciPy's DOP853 norm, summed over each particle's components only.
        err5_norm_2 = np.sum(err5**2, axis=0)
        err3_norm_2 = np.sum(err3**2, axis=0)
        denom = err5_norm_2 + 0.01 * err3_norm_2
        safe = np.where(denom > 0., denom, 1.)
        norms = np.where(denom > 0.,
                         np.abs(h) * err5_norm_2 / np.sqrt(safe * self.components), 0.)
        return np.max(norms)


if not hasattr(DOP853, '_estimate_error_norm'):  # pragma: no cover
    raise ImportError('scipy DOP853 no longer exposes _estimate_error_norm')


@lru_cache(maxsize=1)
def _c_context():
    """CPU context holding the C engine, lorentz_reference_src/lorentz_reference.h."""
    pointer = dict(pointer=True, const=True)
    kernel = xo.Kernel(c_name='lorentz_track', args=[
        xo.Arg(xo.Int64, name='count'),
        xo.Arg(xo.Float64, name='state', pointer=True),
        xo.Arg(xo.Int64, name='status', pointer=True),
        xo.Arg(xo.Float64, name='work', pointer=True),
        # RF field
        xo.Arg(xo.Int64, name='harmonics'),
        xo.Arg(xo.Float64, name='wave_number', **pointer),
        xo.Arg(xo.Float64, name='re', **pointer),
        xo.Arg(xo.Float64, name='im', **pointer),
        xo.Arg(xo.Float64, name='k'),
        xo.Arg(xo.Int64, name='order'),
        # Static field
        xo.Arg(xo.Int64, name='static_harmonics'),
        xo.Arg(xo.Float64, name='static_wave_number', **pointer),
        xo.Arg(xo.Float64, name='solenoid_re', **pointer),
        xo.Arg(xo.Float64, name='solenoid_im', **pointer),
        xo.Arg(xo.Int64, name='multipoles'),
        xo.Arg(xo.Float64, name='normal_re', **pointer),
        xo.Arg(xo.Float64, name='normal_im', **pointer),
        xo.Arg(xo.Float64, name='skew_re', **pointer),
        xo.Arg(xo.Float64, name='skew_im', **pointer),
        # Region and segments
        xo.Arg(xo.Float64, name='half'),
        xo.Arg(xo.Float64, name='width'),
        xo.Arg(xo.Int64, name='derivatives'),
        xo.Arg(xo.Int64, name='segments'),
        xo.Arg(xo.Float64, name='planes', **pointer),
        xo.Arg(xo.Int64, name='fringes', **pointer),
        xo.Arg(xo.Float64, name='steps', **pointer),
        # Particle and integration
        xo.Arg(xo.Float64, name='charge'),
        xo.Arg(xo.Float64, name='mass'),
        xo.Arg(xo.Float64, name='anomaly'),
        xo.Arg(xo.Float64, name='radius'),
        xo.Arg(xo.Int64, name='spin'),
        xo.Arg(xo.Int64, name='radiation'),
        xo.Arg(xo.Float64, name='rtol'),
        xo.Arg(xo.Float64, name='atol', **pointer),
    ])
    context = xo.ContextCpu()
    source = Path(__file__).parent / 'lorentz_reference_src' / 'lorentz_reference.h'
    context.add_kernels(kernels={'lorentz_track': kernel}, sources=[source])
    return context


class LorentzIntegrator:
    """
    Track particles through RF and static fields by the Lorentz force.

    The fields fill a region of the given length, centred on the particles'
    current position, and end as the module docstring describes: hard, by
    default, or in fringes of `fringe_width`. Inside, the state is mechanical,
    (x, y, c t) [m] and (P_x c, P_y c, E) [eV], with the spin and the radiated
    energy after it. The clock is centred: the reference particle crosses
    z = 0 at t = 0.

    Parameters
    ----------
    length : float
        Length of the field region [m]: between the hard faces, or the
        equivalent hard length of the fringes.
    rf : HarmonicField, optional
        The RF field.
    static : StaticField, optional
        The static magnetic field.
    order : int, optional
        Radial order of the RF field, in the body, the faces and the fringes:
        None for the exact field, or an even integer (see
        `HarmonicField.fields`). The static field is always exact.
    fringe_width : float, optional
        Width w [m] of the erf fringes: the fields are the true Maxwell field
        of the enveloped profiles. By default the ends are hard faces.
        Particles enter and leave at the end planes, z = -+length / 2, along
        their straight lines through the field-free regions 6.5 w beyond.
    faces : bool or (bool, bool), optional
        With hard ends, whether the entry and the exit have their face.
        Without a face the field continues past that plane, and the particle
        crosses it with no impulse, as between two slices of one field.
    spin : bool, optional
        Track the spin by the Thomas-BMT equation.
    radiation : bool, optional
        Record the energy each particle radiates, from the Lienard power, in
        `radiated_energy`; the faces do not radiate. The radiation reaction is
        not applied.
    rtol : float, optional
        Relative tolerance of each step.
    atol_position, atol_momentum : float, optional
        Absolute tolerances: [m] for positions, in units of p0c for momenta,
        energy and radiated energy, and for the spin.
    max_step : float, optional
        Largest step [m]: by default 1/160 of the shortest wavelength of the RF
        field in time or along z, or 1/64 of the length without RF, and an
        eighth of the fringe width in the fringes. Near the axis the kicks
        approach the absolute tolerance, where the error control alone would
        not hold `rtol`.
    backend : {'python', 'c'}, optional
        'python' integrates the bunch as one SciPy system, held to the error
        of its worst particle; 'c' takes the same steps in C. The faces are
        the same in both.

    Attributes
    ----------
    radiated_energy : ndarray
        With `radiation`, the energy [eV] each particle radiated in the last
        call to `track`; NaN for particles not tracked.
    """

    isthick = True

    def __init__(self, length, rf=None, static=None, order=None, fringe_width=None,
                 faces=True, spin=False, radiation=False, rtol=1e-12, atol_position=1e-15,
                 atol_momentum=1e-15, max_step=None, backend='python'):
        if backend not in ('python', 'c'):
            raise ValueError('backend must be "python" or "c"')
        if order is not None and (order < 2 or order % 2):
            raise ValueError('order must be an even integer of at least 2')
        if fringe_width is not None and not fringe_width > 0.:
            raise ValueError('fringe_width must be positive')
        faces = (faces, faces) if np.ndim(faces) == 0 else tuple(faces)
        if fringe_width is not None and not all(faces):
            raise ValueError('a fringe field has both its ends')

        self.length = float(length)
        self.rf = rf
        self.static = static
        self.order = order
        self.fringe_width = fringe_width
        self.faces = faces
        self.spin = spin
        self.radiation = radiation
        self.rtol = rtol
        self.atol_position = atol_position
        self.atol_momentum = atol_momentum
        if max_step is None:
            if rf is None:
                max_step = self.length / 64
            else:
                max_step = np.pi / max(rf.k, np.max(np.abs(rf.wave_numbers))) / 80
        self.max_step = max_step
        self.backend = backend
        self._components = 6 + 3 * spin + radiation

        # Derivatives of the envelope the fringe series may use: those within
        # double precision, up to the first m whose bound sqrt(2^m m!) w^-m
        # passes 1e300.
        self._derivatives = 0
        if fringe_width is not None:
            m = 1
            while (m < 2 * _MAX_TERMS + 2 and (m * np.log(2) + lgamma(m + 1)) / 2
                   - m * np.log(fringe_width) <= 300 * np.log(10)):
                m += 1
            self._derivatives = m

    def track(self, particles):
        """
        Track particles through the field region, in place.

        Particles that are not alive are left unchanged. All tracked particles
        must share their reference momentum, species and, with spin, their
        anomalous magnetic moment.

        Parameters
        ----------
        particles : xtrack.Particles
            Particles at the entry plane, on a CPU context.
        """
        alive = np.asarray(particles.state) > 0
        if self.radiation:
            self.radiated_energy = np.full(len(alive), np.nan)
        if not alive.any():
            return

        def common(name):
            values = np.asarray(getattr(particles, name))[alive]
            if not np.all(values == values[0]):
                raise ValueError(f'tracked particles must share their {name}')
            return float(values[0])

        # Xtrack scales another species' momenta and energy by its mass ratio.
        mass_ratio = common('mass_ratio')
        p0c, energy0 = common('p0c') * mass_ratio, common('energy0') * mass_ratio
        beta0 = p0c / energy0
        charge, mass = common('charge'), common('mass')
        anomaly = common('anomalous_magnetic_moment') if self.spin else np.nan

        # Mechanical state at the entry plane z = -length / 2.
        half = self.length / 2
        names = ('x', 'px', 'y', 'py', 'zeta', 'energy', 'spin_x', 'spin_y', 'spin_z')
        start = {name: np.asarray(getattr(particles, name))[alive].astype(float)
                 for name in names}
        blocks = [start['x'], start['y'], (-half - start['zeta']) / beta0,
                  start['px'] * p0c, start['py'] * p0c, start['energy']]
        if self.spin:
            blocks += [start['spin_x'], start['spin_y'], start['spin_z']]
        if self.radiation:
            blocks += [np.zeros(alive.sum())]
        state = np.concatenate(blocks)

        tolerances = [self.atol_position] * 3 + [self.atol_momentum * p0c] * 3
        tolerances += [self.atol_momentum] * 3 * self.spin
        tolerances += [self.atol_momentum * p0c] * self.radiation
        physics = (tolerances, charge, mass, anomaly)

        if self.fringe_width is None:
            if self.faces[0]:
                state = self._face(state, -half, 1., *physics)
            state = self._integrate(state, [(-half, half, False)], *physics)
            if self.faces[1]:
                state = self._face(state, half, -1., *physics)
        else:
            reach = _FRINGE_REACH * self.fringe_width
            state = self._drift(state, -reach, mass)
            if half > reach:
                segments = [(-half - reach, -half + reach, True),
                            (-half + reach, half - reach, False),
                            (half - reach, half + reach, True)]
            else:
                segments = [(-half - reach, half + reach, True)]
            state = self._integrate(state, segments, *physics)
            state = self._drift(state, -reach, mass)

        x, y, ct, Px, Py, E, *rest = state.reshape(self._components, -1)
        particles.x[alive] = x
        particles.y[alive] = y
        particles.px[alive] = Px / p0c
        particles.py[alive] = Py / p0c
        particles.zeta[alive] = half - beta0 * ct
        ptau = np.full(len(alive), np.nan)
        ptau[alive] = (E - energy0) / p0c
        particles.update_ptau(ptau)
        particles.s[alive] += self.length
        if self.spin:
            particles.spin_x[alive], particles.spin_y[alive], particles.spin_z[alive] = rest[:3]
        if self.radiation:
            self.radiated_energy[alive] = rest[-1]

    def fields(self, x, y, z, ct):
        """
        The fields the integrator follows, at the particles.

        Between hard ends these are the fields of the body, zero beyond the end
        planes; the faces act on the planes themselves. With fringes they are
        the true Maxwell fields of the enveloped profiles, zero beyond the
        fringes' reach of 6.5 w, where the envelope is below 1e-19.

        Parameters
        ----------
        x, y, ct : ndarray, shape (N,)
            Transverse positions [m] and times c t [m].
        z : float
            Longitudinal position [m], the region's centre at 0.

        Returns
        -------
        E, cB : ndarray, shape (3, N)
            Electric field and c times the magnetic field [V/m].
        """
        half = self.length / 2
        reach = 0. if self.fringe_width is None else _FRINGE_REACH * self.fringe_width
        if abs(z) > half + reach:
            return np.zeros((3, len(x))), np.zeros((3, len(x)))
        fringe = self.fringe_width is not None and abs(abs(z) - half) <= reach
        return self._fields(x, y, z, ct, fringe)

    def _fields(self, x, y, z, ct, fringe):
        """The fields at the particles, in a fringe or in the body."""
        E, cB = np.zeros((3, len(x))), np.zeros((3, len(x)))
        envelope = None
        if fringe:
            envelope = _envelope(z, self.length / 2, self.fringe_width, self._derivatives)
        if self.rf is not None:
            Ex, Ey, Ez, cBx, cBy = self.rf.fields(x, y, z, ct, self.order, envelope)
            E += [Ex, Ey, Ez]
            cB[:2] += [cBx, cBy]
        if self.static is not None:
            cB += self.static.fields(x, y, z, envelope)
        return E, cB

    def _drift(self, state, distance, mass):
        """Straight lines over `distance` along z, outside the fields."""
        blocks = state.reshape(self._components, -1).copy()
        x, y, ct, Px, Py, E = blocks[:6]
        Pz = np.sqrt(E**2 - mass**2 - Px**2 - Py**2)
        blocks[0] += Px / Pz * distance
        blocks[1] += Py / Pz * distance
        blocks[2] += E / Pz * distance
        return blocks.ravel()

    def _face(self, state, z0, sign, tolerances, charge, mass, anomaly):
        """
        A hard face at z0, sign +1 where the fields start and -1 where they
        end: the flow of its generator in canonical coordinates, between the
        kinetic momenta outside and inside.
        """
        blocks = state.reshape(self._components, -1).copy()
        count = blocks.shape[1]
        if sign < 0:
            blocks[3:5] += charge * self._face_potential(z0, *blocks[:3])
        seeds = np.eye(6)[:, :, None] * np.ones(count)

        def rates(_, flat):
            s = flat.reshape(self._components, count)
            x, y, ct, Px, Py, E = (_Jet(s[i], seeds[i]) for i in range(6))
            square = E * E - mass**2 - Px * Px - Py * Py
            if np.any(square.v <= 0.):
                raise RuntimeError('a particle cannot cross the face')
            Pz = square.sqrt()
            G, line_E, line_cB = self._generator(z0, sign, charge, [x, Px / Pz], [y, Py / Pz],
                                                 ct, E / Pz)
            # Hamilton's equations for G in the pairs (x, P_x), (y, P_y), (c t, -E).
            g = G.d
            out = [g[3], g[4], -g[5], -g[0], -g[1], g[2]]
            if self.spin:
                turn = _precession(line_E, line_cB, s[3:6], Pz.v, charge, mass, anomaly)
                out.extend(np.cross(turn, s[6:9], axis=0) * s[5] / Pz.v)
            if self.radiation:
                out.append(np.zeros(count))
            return np.concatenate(out)

        solution = solve_ivp(rates, (0., 1.), blocks.ravel(), method=_WorstParticleDOP853,
                             components=self._components, rtol=self.rtol,
                             atol=np.repeat(tolerances, count))
        if not solution.success:
            raise RuntimeError(solution.message)
        blocks = solution.y[:, -1].reshape(self._components, count)
        if sign > 0:
            blocks[3:5] -= charge * self._face_potential(z0, *blocks[:3])
        return blocks.ravel()

    def _generator(self, z0, sign, charge, X, Y, ct, slope_t):
        """
        The generator G [eV m] of the hard face at z0 along the orbit's tangent
        (X, Y) at c t, with c dt/dz = slope_t, all _Jet; and the line integrals
        of the end's fields, E and c B [V] of shape (3, N), for the spin.
        """
        G = 0. * X[0]
        E, cB = np.zeros((2, 3, len(X[0].v)))

        if self.rf is not None:
            k = self.rf.k
            for alpha, amplitude in zip(self.rf.wave_numbers, self.rf.amplitudes):
                s = -1j * (alpha - k * slope_t)
                phase = sign * amplitude * np.exp(1j * alpha * z0) * (-1j * k * ct).exp()
                terms = (_across(term, s) for term in _rf_terms(alpha, k, self.order, X, Y))
                Ex, Ey, Ez, cBx, cBy = _summed(
                    terms, None if self.order else _largest,
                    'the particle is too far from the axis for the exact face; give a radial order')
                # Temporal gauge: G = -q int A . dx with A = E / (i omega).
                G = G + (1j * charge / k * phase * (X[1] * Ex + Y[1] * Ey + Ez)).real
                E += np.real(phase.v * np.array([Ex.v, Ey.v, Ez.v]))
                cB[:2] += np.real(phase.v * np.array([cBx.v, cBy.v]))

        if self.static is not None:
            for j, skew, k, cp in self.static._components():
                s = _Jet(-1j * k, 0.)

                def faced(term):
                    (Bx, transverse), (By, _), _ = term
                    quotient = _axial(transverse, k)[1]
                    # Axial gauge: A_x = int B_y and A_y = -int B_x, their parts at the face.
                    return _across(term, s) + [_step_rule(By, quotient, s),
                                               -_step_rule(Bx, quotient, s)]

                Bx, By, Bz, Ax, Ay = _summed(map(faced, _static_terms(j, skew, k, X, Y)), _largest,
                                             'the particle is too far from the axis for the face')
                phase = sign * cp * np.exp(1j * k * z0)
                G = G - charge * (phase * (X[1] * Ax + Y[1] * Ay)).real
                cB += np.real(phase * np.array([Bx.v, By.v, Bz.v]))

        return G, E, cB

    def _face_potential(self, z0, x, y, ct):
        """
        The vector potential (c A_x, c A_y) [V] a hard end leaves at its plane,
        inside: the RF field's temporal-gauge A_perp = E_perp / (i omega), and
        the static field's axial-gauge step C.
        """
        A = np.zeros((2, len(x)))
        if self.rf is not None:
            _, B = self.rf.radial_factors(np.hypot(x, y), self.order)
            wave = np.outer(np.exp(-1j * self.rf.k * ct),
                            self.rf.amplitudes * np.exp(1j * self.rf.wave_numbers * z0))
            radial = np.real(np.sum(self.rf.wave_numbers / self.rf.k * wave * B, axis=1))
            A += radial * np.array([x, y])
        if self.static is not None:
            for j, skew, k, cp in self.static._components():
                def steps(term):
                    (Bx, transverse), (By, _), _ = term
                    C = _axial(transverse, k)[0]
                    return [C * By[0], -C * Bx[0]]

                terms = map(steps, _static_terms(j, skew, k, [x], [y]))
                A += np.real(cp * np.exp(1j * k * z0) * np.array(_summed(
                    terms, _largest, 'the particle is too far from the axis for the face')))
        return A

    def _rates(self, z, state, fringe, charge, mass, anomaly):
        """Rates d(state)/dz of every particle, the state stacked by blocks, in a
        fringe or in the body."""
        blocks = state.reshape(self._components, -1)
        x, y, ct, Px, Py, E = blocks[:6]
        Pz = np.sqrt(E**2 - mass**2 - Px**2 - Py**2)
        field, cB = self._fields(x, y, z, ct, fringe)
        (Ex, Ey, Ez), (cBx, cBy, cBz) = field, cB

        # Lorentz force, per unit z.
        rates = [Px / Pz, Py / Pz, E / Pz,
                 charge * (Ex * E + Py * cBz - Pz * cBy) / Pz,
                 charge * (Ey * E + Pz * cBx - Px * cBz) / Pz,
                 charge * (Ex * Px + Ey * Py + Ez * Pz) / Pz]

        if self.spin:
            # Thomas-BMT: dS/dz = Omega x S E / (P_z c).
            Omega = _precession(field, cB, (Px, Py, E), Pz, charge, mass, anomaly)
            rates.extend(np.cross(Omega, blocks[6:9], axis=0) * E / Pz)

        if self.radiation:
            # Lienard power (2/3) r q^2 gamma^2 [(E + v x B)^2 - (beta . E)^2] / (m c),
            # per unit z, with r the classical radius of a unit charge of mass m.
            beta = np.array([Px, Py, Pz]) / E
            force = field + np.cross(beta, cB, axis=0)
            along = np.sum(beta * field, axis=0)
            power = (2 / 3 * _COULOMB / mass * charge**2 * (E / mass)**2
                     * (np.sum(force * force, axis=0) - along**2) / mass)
            rates.append(power * E / Pz)

        return np.concatenate(rates)

    def _integrate(self, state, segments, tolerances, charge, mass, anomaly):
        """
        Integrate through the segments (start, end, in a fringe). Both engines
        take the same steps: the bunch is one system held to its worst
        particle's error, each segment starting from its largest step.
        """
        steps = [min(self.max_step, self.fringe_width / 8) if fringe else self.max_step
                 for *_, fringe in segments]
        if self.backend == 'c':
            return self._integrate_c(state, segments, steps, tolerances, charge, mass, anomaly)
        count = len(state) // self._components
        for (a, b, fringe), step in zip(segments, steps):
            solution = solve_ivp(
                self._rates, (a, b), state, method=_WorstParticleDOP853,
                args=(fringe, charge, mass, anomaly),
                components=self._components, rtol=self.rtol,
                atol=np.repeat(tolerances, count), max_step=step, first_step=min(step, b - a))
            if not solution.success:
                raise RuntimeError(solution.message)
            state = solution.y[:, -1]
        return state

    def _integrate_c(self, state, segments, steps, tolerances, charge, mass, anomaly):
        """Integrate the bunch in C, by the Python engine's steps."""
        rf = self.rf
        static = self.static if self.static is not None else StaticField()

        def parts(values):
            values = np.ravel(np.asarray(values, complex))
            if values.size == 0:
                values = np.zeros(1, complex)
            return np.ascontiguousarray(values.real), np.ascontiguousarray(values.imag)

        rf_re, rf_im = parts(rf.amplitudes if rf is not None else ())
        solenoid_re, solenoid_im = parts(CLIGHT * static.solenoid)
        normal_re, normal_im = parts(CLIGHT * static.normal)
        skew_re, skew_im = parts(CLIGHT * static.skew)

        state = np.array(state)
        count = len(state) // self._components
        status = np.zeros(1, np.int64)
        _c_context().kernels.lorentz_track(
            count=count, state=state, status=status,
            work=np.empty(14 * len(state)),    # the trial state and DOP853's 13 stages
            harmonics=0 if rf is None else len(rf.wave_numbers),
            wave_number=np.zeros(1) if rf is None else rf.wave_numbers,
            re=rf_re, im=rf_im, k=0. if rf is None else rf.k,
            order=0 if self.order is None else self.order,
            static_harmonics=len(static.wave_numbers),
            static_wave_number=static.wave_numbers,
            solenoid_re=solenoid_re, solenoid_im=solenoid_im,
            multipoles=len(static.normal),
            normal_re=normal_re, normal_im=normal_im, skew_re=skew_re, skew_im=skew_im,
            half=self.length / 2, width=self.fringe_width or 0., derivatives=self._derivatives,
            segments=len(segments), planes=np.array([segments[0][0]] + [b for _, b, _ in segments]),
            fringes=np.array([fringe for *_, fringe in segments], np.int64),
            steps=np.array(steps), charge=charge, mass=mass, anomaly=anomaly,
            radius=_COULOMB / mass, spin=int(self.spin), radiation=int(self.radiation),
            rtol=self.rtol, atol=np.array(tolerances, float))
        if not status[0]:
            raise RuntimeError('the particles failed to cross the field: one cannot move '
                               'along z, a fringe series failed, or the step control did')
        return state


def _precession(E, cB, momentum, Pz, charge, mass, anomaly):
    """Thomas-BMT Omega [1/m] in fields E, c B [V/m], at (P_x c, P_y c, E)."""
    Px, Py, energy = momentum
    beta = np.array([Px, Py, Pz]) / energy
    gamma = energy / mass
    return -charge / mass * (
        (anomaly + 1 / gamma) * cB
        - anomaly * gamma / (gamma + 1) * np.sum(beta * cB, axis=0) * beta
        - (anomaly + 1 / (gamma + 1)) * np.cross(beta, E, axis=0))
