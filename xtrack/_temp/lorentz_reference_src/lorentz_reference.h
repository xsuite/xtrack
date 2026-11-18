// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2026.                 //
// ######################################### //

// C engine of xtrack/_temp/lorentz_reference.py: the same fields, Lorentz
// force, Thomas-BMT spin and Lienard radiated energy, integrated along z by
// the same DOP853 steps, the bunch as one system held to its worst
// particle's error. The hard faces are the Python module's, for both engines.
//
// State of a particle: x, y, c t [m], P_x c, P_y c, E [eV], then spin_x,
// spin_y, spin_z with spin, then the radiated energy [eV] with radiation.
// The state of all particles is stored by blocks: component i of particle p
// at state[i * count + p].

#ifndef XTRACK_LORENTZ_REFERENCE_H
#define XTRACK_LORENTZ_REFERENCE_H

#include <complex.h>
#include <math.h>
#include <stdint.h>

#define LORENTZ_MAX_COMPONENTS 10

// Terms of a radial series summed to convergence, and the envelope's
// derivatives they use.
#define LORENTZ_MAX_TERMS 60
#define LORENTZ_MAX_DERIVATIVES (2 * LORENTZ_MAX_TERMS + 2)

// The Dormand-Prince DOP853 tableau, as in SciPy (scipy.integrate._ivp.
// dop853_coefficients), so both engines integrate with one method;
// test_lorentz_reference checks these values against SciPy's.
#define LORENTZ_DOP853_STAGES 12
static const double LORENTZ_DOP853_A[12][12] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0.05260015195876773, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0.0197250569845379, 0.059175170953613701, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0.029587585476806851, 0, 0.088762756430420545, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0.24136513415926669, 0, -0.88454947932828609, 0.92483400326179199, 0, 0, 0, 0, 0, 0, 0, 0},
    {0.037037037037037035, 0, 0, 0.17082860872947386, 0.12546768756682242, 0, 0, 0, 0, 0, 0, 0},
    {0.037109375, 0, 0, 0.17025221101954405, 0.060216538980455959, -0.017578125, 0, 0, 0, 0, 0, 0},
    {0.037092000118504789, 0, 0, 0.17038392571223998, 0.10726203044637328, -0.015319437748624402, 0.0082737891638140233, 0, 0, 0, 0, 0},
    {0.62411095871607569, 0, 0, -3.3608926294469414, -0.86821934684172597, 27.59209969944671, 20.154067550477894, -43.489884181069961, 0, 0, 0, 0},
    {0.47766253643826434, 0, 0, -2.4881146199716677, -0.59029082683684297, 21.230051448181193, 15.279233632882423, -33.288210968984863, -0.020331201708508627, 0, 0, 0},
    {-0.9371424300859873, 0, 0, 5.1863724288440638, 1.0914373489967295, -8.1497870107469268, -18.520065659996959, 22.739487099350505, 2.4936055526796523, -3.0467644718982196, 0, 0},
    {2.273310147516538, 0, 0, -10.534495466737249, -2.0008720582248625, -17.958931863118799, 27.94888452941996, -2.8589982771350235, -8.8728569335306293, 12.360567175794303, 0.64339274601576357, 0}};
static const double LORENTZ_DOP853_B[12] = {0.054293734116568765, 0, 0, 0, 0, 4.4503128927524092, 1.8915178993145003, -5.8012039600105849, 0.3111643669578199, -0.15216094966251609, 0.20136540080403034, 0.044710615727772587};
static const double LORENTZ_DOP853_C[12] = {0, 0.05260015195876773, 0.078900227938151601, 0.1183503419072274, 0.28164965809277259, 0.33333333333333331, 0.25, 0.30769230769230771, 0.6512820512820513, 0.59999999999999998, 0.8571428571428571, 1};
static const double LORENTZ_DOP853_E3[13] = {-0.18980075407240762, 0, 0, 0, 0, 4.4503128927524092, 1.8915178993145003, -5.8012039600105849, -0.42268232132379191, -0.15216094966251609, 0.20136540080403034, 0.022651792198360821, 0};
static const double LORENTZ_DOP853_E5[13] = {0.01312004499419488, 0, 0, 0, 0, -1.2251564463762044, -0.4957589496572502, 1.6643771824549864, -0.35032884874997366, 0.33417911871301748, 0.08192320648511571, -0.022355307863886294, 0};

typedef struct {
    // RF field: harmonics c_m = re + i im [V/m] at wave numbers k_m [1/m].
    int64_t harmonics;
    const double *wave_number, *re, *im;
    double k;       // free-space wave number omega / c [1/m]
    int64_t order;  // radial order, 0 for the exact field

    // Static field: profiles c g(z) = Re sum_m (re_m + i im_m) exp(i k_m z) [V/m
    // per m^n] on `static_harmonics` wave numbers; the solenoid's c B_z, then
    // the normal and skew multipoles, order n at [n * static_harmonics + m].
    int64_t static_harmonics;
    const double *static_wave_number, *solenoid_re, *solenoid_im;
    int64_t multipoles;
    const double *normal_re, *normal_im, *skew_re, *skew_im;

    // Field region of equivalent hard length 2 half, with erf fringes of
    // `width` (0: hard ends) and the envelope derivatives the series may use.
    double half, width;
    int64_t derivatives;

    // Particle: charge [e], rest energy [eV], anomalous magnetic moment, and
    // the classical radius [m] of a unit charge of that rest energy.
    double charge, mass, anomaly, radius;
    int spin, radiation;
} LorentzSetup;

// S_j = j! sum_l u^l / (l! (j + l)!), u = (x / 2)^2, all terms positive: the
// factor j! (2 / x)^j I_j(x), equal to 1 at x = 0. I0 = S_0, I1(x) / x = S_1 / 2.
static double lorentz_radial_series(int64_t j, double u) {
    double term = 1., total = 1.;
    for (int64_t l = 1; l < 400 && term > 1e-17 * total; ++l) {
        term *= u / ((double)l * (double)(j + l));
        total += term;
    }
    return total;
}

// Radial factors A = J0(kappa r), B = -J1(kappa r) / (kappa r) of one
// harmonic, or their series to `order` (I0, I1 for slow harmonics).
static void lorentz_radial_factors(const LorentzSetup *f, double kappa2, double r2,
                                   double *A, double *B) {
    if (f->order > 0) {
        const double u = -kappa2 * r2 / 4.;
        double power = 1., a = 1., b = -.5;
        *A = 0.;
        *B = 0.;
        for (int64_t n = 0; n <= f->order / 2; ++n) {
            *A += a * power;
            if (n < f->order / 2) *B += b * power;
            power *= u;
            a /= (n + 1.) * (n + 1.);
            b /= (n + 1.) * (n + 2.);
        }
        return;
    }
    const double argument = sqrt(fabs(kappa2) * r2);
    if (kappa2 == 0. || argument == 0.) {
        *A = 1.;
        *B = -.5;
    }
    else if (kappa2 > 0.) {
        *A = j0(argument);
        *B = -j1(argument) / argument;
    }
    else {
        const double u = argument * argument / 4.;
        *A = lorentz_radial_series(0, u);
        *B = -lorentz_radial_series(1, u) / 2.;
    }
}

// h(z) = [erf((z + half) / w) - erf((z - half) / w)] / 2 and its first
// count - 1 derivatives. Each end adds e_m = h^(m) of erf(a) / 2, a = (z -+
// half) / w, by e_(m+1) = -(2 a / w) e_m - (2 (m - 1) / w^2) e_(m-1), from the
// Hermite recurrence, which never holds a value larger than the derivatives.
static void lorentz_envelope(double z, double half, double width, int64_t count, double *h) {
    h[0] = (erf((z + half) / width) - erf((z - half) / width)) / 2.;
    for (int64_t m = 1; m < count; ++m) h[m] = 0.;
    for (int end = 0; end < 2; ++end) {
        const double a = (end ? z - half : z + half) / width;
        double previous = 0., current = (end ? -1. : 1.) * exp(-a * a) / (width * sqrt(M_PI));
        for (int64_t m = 1; m < count; ++m) {
            h[m] += current;
            const double next = -2. * a / width * current
                                - 2. * (double)(m - 1) / (width * width) * previous;
            previous = current;
            current = next;
        }
    }
}

// Series state: the sum stops once two successive terms are below 1e-17 of
// the sum or of the field's natural scale (1, the terms being measured in it),
// and fails if a term grew beyond 1e6 of them.
typedef struct {
    double largest;
    int small;
} LorentzSeries;

// Returns 1 to continue, 0 when converged, -1 on failure.
static int lorentz_series_step(LorentzSeries *series, double term, double total, int64_t n) {
    const double reference = fmax(total, 1.);
    if (term > series->largest) series->largest = term;
    series->small = term <= 1e-17 * reference ? series->small + 1 : 0;
    if (series->small == 2) return series->largest > 1e6 * reference ? -1 : 0;
    return n + 1 < LORENTZ_MAX_TERMS ? 1 : -1;
}

// (sigma + i k)^m applied to h: d^m/dz^m of h e^(i k z), per e^(i k z).
static double complex lorentz_profile_derivative(double k, int64_t m, const double *h) {
    double complex sum = 0., power = 1.;
    double binomial = 1.;
    for (int64_t i = m; i >= 0; --i) {
        sum += binomial * power * h[i];
        binomial *= (double)i / (double)(m - i + 1);
        power *= I * k;
    }
    return sum;
}

// RF field of one harmonic in a fringe, per unit e^(i (k_m z - k c t)) c_m:
// E_z, E_r / r and c B_phi / r. Returns 0 if the series fails.
static int lorentz_rf_fringe(const LorentzSetup *f, double alpha, double r2, const double *h,
                             double complex out[3]) {
    const double kappa2 = f->k * f->k - alpha * alpha;
    const int64_t terms = f->order > 0 ? f->order / 2 : LORENTZ_MAX_TERMS - 1;
    double complex S[LORENTZ_MAX_DERIVATIVES], next[LORENTZ_MAX_DERIVATIVES];
    S[0] = 1.;
    out[0] = out[1] = out[2] = 0.;
    LorentzSeries series = {0., 0};
    double power = 1., along = 1., across = 1.;   // (-r^2/4)^n, / n!^2, / (n! (n+1)!)
    for (int64_t n = 0; n <= terms; ++n) {
        if (2 * n + 2 > f->derivatives) return 0;
        // S = (sigma^2 + 2 i alpha sigma + kappa^2)^n on h, and (sigma + i alpha) S.
        double complex applied = 0., shifted = 0.;
        for (int64_t i = 0; i <= 2 * n; ++i) {
            applied += S[i] * h[i];
            shifted += S[i] * h[i + 1];
        }
        shifted += I * alpha * applied;
        double complex term[3] = {0., 0., 0.};
        if (f->order == 0 || n <= f->order / 2) term[0] = power * along * applied;
        if (f->order == 0 || n < f->order / 2) {
            term[1] = -power * across / 2. * shifted;
            term[2] = -I * f->k * power * across / 2. * applied;
        }
        const double weight[3] = {1., 1. / (fabs(alpha) + f->k), 1. / f->k};
        double size = 0., total = 0.;
        for (int c = 0; c < 3; ++c) {
            out[c] += term[c];
            size = fmax(size, weight[c] * cabs(term[c]));
            total = fmax(total, weight[c] * cabs(out[c]));
        }
        if (f->order == 0) {
            const int step = lorentz_series_step(&series, size, total, n);
            if (step < 0) return 0;
            if (step == 0) break;
        }
        for (int64_t i = 0; i <= 2 * n + 2; ++i) {
            next[i] = (i < 2 * n + 1 ? kappa2 * S[i] : 0.)
                      + (i >= 1 && i - 1 <= 2 * n ? 2. * I * alpha * S[i - 1] : 0.)
                      + (i >= 2 && i - 2 <= 2 * n ? S[i - 2] : 0.);
        }
        for (int64_t i = 0; i <= 2 * n + 2; ++i) S[i] = next[i];
        power *= -r2 / 4.;
        along /= (n + 1.) * (n + 1.);
        across /= (n + 1.) * (n + 2.);
    }
    return 1;
}

// The solenoid's c B_z and c B_r / r of one harmonic in a fringe, per unit
// p e^(i k z): the series in the derivatives of h e^(i k z), measured by the
// field components at (x, y). Returns 0 if the series fails.
static int lorentz_solenoid_fringe(const LorentzSetup *f, double k, double x, double y,
                                   const double *h, double complex out[2]) {
    const double r2 = x * x + y * y;
    out[0] = out[1] = 0.;
    LorentzSeries series = {0., 0};
    double power = 1., along = 1., across = 1.;   // (-r^2/4)^n, / n!^2, / (n! (n+1)!)
    for (int64_t n = 0;; ++n) {
        if (2 * n + 2 > f->derivatives) return 0;
        const double complex term[2] = {
            power * along * lorentz_profile_derivative(k, 2 * n, h),
            -power * across / 2. * lorentz_profile_derivative(k, 2 * n + 1, h)};
        out[0] += term[0];
        out[1] += term[1];
        const double size = fmax(cabs(term[0]), fmax(fabs(x), fabs(y)) * cabs(term[1]));
        const double total = fmax(cabs(out[0]), fmax(fabs(x), fabs(y)) * cabs(out[1]));
        const int step = lorentz_series_step(&series, size, total, n);
        if (step < 0) return 0;
        if (step == 0) return 1;
        power *= -r2 / 4.;
        along /= (n + 1.) * (n + 1.);
        across /= (n + 1.) * (n + 2.);
    }
}

// A multipole harmonic of azimuthal order j in a fringe, per unit q e^(i k z):
// G = sum_l (-r^2/4)^l j! / (l! (j+l)!) d^2l, (dG/dx) / x and dG/dz, on
// h e^(i k z), measured by the field B = grad(U G) they give at (x, y) with
// U and its gradient (U_x, U_y), in units of r^(j - 1). Returns 0 if the
// series fails.
static int lorentz_multipole_fringe(const LorentzSetup *f, double k, int64_t j, double x,
                                    double y, double U, double U_x, double U_y,
                                    const double *h, double complex out[3]) {
    const double r2 = x * x + y * y;
    const double weight = 1. / fmax(pow(sqrt(r2), (double)(j - 1)), 1e-300);
    out[0] = out[1] = out[2] = 0.;
    LorentzSeries series = {0., 0};
    double a = 1.;                      // (-1/4)^l j! / (l! (j+l)!)
    double power = 1., gradient = 0.;   // r2^l and 2 l r2^(l-1)
    for (int64_t l = 0;; ++l) {
        if (2 * l + 2 > f->derivatives) return 0;
        const double complex even = lorentz_profile_derivative(k, 2 * l, h);
        const double complex term[3] = {a * power * even, a * gradient * even,
                                        a * power * lorentz_profile_derivative(k, 2 * l + 1, h)};
        for (int c = 0; c < 3; ++c) out[c] += term[c];
        const double size = weight * fmax(fmax(cabs(U_x * term[0] + U * x * term[1]),
                                               cabs(U_y * term[0] + U * y * term[1])),
                                          cabs(U * term[2]));
        const double total = weight * fmax(fmax(cabs(U_x * out[0] + U * x * out[1]),
                                                cabs(U_y * out[0] + U * y * out[1])),
                                           cabs(U * out[2]));
        const int step = lorentz_series_step(&series, size, total, l);
        if (step < 0) return 0;
        if (step == 0) return 1;
        gradient = 2. * (l + 1.) * power;
        power *= r2;
        a *= -.25 / ((l + 1.) * (j + l + 1.));
    }
}

// RF field at (x, y, z, c t): E and c B, in the body or, given the envelope h,
// in a fringe. Returns 0 if a fringe's series fails.
static int lorentz_rf_field(const LorentzSetup *f, double x, double y, double z, double ct,
                            const double *h, double E[3], double cB[3]) {
    const double r2 = x * x + y * y;
    double Ez = 0., radial = 0., azimuthal = 0.;   // E_z, E_r / r, c B_phi / r
    for (int64_t m = 0; m < f->harmonics; ++m) {
        const double kz = f->wave_number[m];
        double complex harmonic[3];
        if (h) {
            if (!lorentz_rf_fringe(f, kz, r2, h, harmonic)) return 0;
        }
        else {
            double A, B;
            lorentz_radial_factors(f, f->k * f->k - kz * kz, r2, &A, &B);
            harmonic[0] = A;
            harmonic[1] = I * kz * B;
            harmonic[2] = I * f->k * B;
        }
        const double complex wave = (f->re[m] + I * f->im[m]) * cexp(I * (kz * z - f->k * ct));
        Ez += creal(wave * harmonic[0]);
        radial += creal(wave * harmonic[1]);
        azimuthal += creal(wave * harmonic[2]);
    }
    E[0] = radial * x;
    E[1] = radial * y;
    E[2] = Ez;
    cB[0] = -azimuthal * y;
    cB[1] = azimuthal * x;
    cB[2] = 0.;
    return 1;
}

// Static field at (x, y, z), added to c B: the solenoid and the multipoles, in
// the body or, given the envelope h, in a fringe. Returns 0 if a fringe's
// series fails.
static int lorentz_static_field(const LorentzSetup *f, double x, double y, double z,
                                const double *h, double cB[3]) {
    const double r2 = x * x + y * y;

    // Solenoid: c B_z and c B_r / r of each harmonic, times its profile.
    for (int64_t m = 0; m < f->static_harmonics; ++m) {
        const double k = f->static_wave_number[m];
        const double complex p = (f->solenoid_re[m] + I * f->solenoid_im[m]) * cexp(I * k * z);
        if (p == 0.) continue;
        double complex solenoid[2];
        if (h) {
            if (!lorentz_solenoid_fringe(f, k, x, y, h, solenoid)) return 0;
        }
        else {
            const double u = k * k * r2 / 4.;
            solenoid[0] = lorentz_radial_series(0, u);
            solenoid[1] = -.5 * I * k * lorentz_radial_series(1, u);
        }
        const double radial = creal(p * solenoid[1]);
        cB[0] += x * radial;
        cB[1] += y * radial;
        cB[2] += creal(p * solenoid[0]);
    }

    // Multipole of azimuthal order j = n + 1: B = grad(U G), with U = Im(w^j) / j
    // (normal) or Re(w^j) / j (skew), harmonic in the transverse plane, and G,
    // (dG/dx) / x and dG/dz summed over the harmonics' profiles. lower = w^n.
    double lower_re = 1., lower_im = 0.;
    for (int64_t n = 0; n < f->multipoles; ++n) {
        const int64_t j = n + 1;
        const double upper_re = lower_re * x - lower_im * y;
        const double upper_im = lower_re * y + lower_im * x;
        for (int skew = 0; skew < 2; ++skew) {
            const double *re = (skew ? f->skew_re : f->normal_re) + n * f->static_harmonics;
            const double *im = (skew ? f->skew_im : f->normal_im) + n * f->static_harmonics;
            const double U = skew ? upper_re / j : upper_im / j;
            const double U_x = skew ? lower_re : lower_im;
            const double U_y = skew ? -lower_im : lower_re;
            double G[3] = {0., 0., 0.};
            for (int64_t m = 0; m < f->static_harmonics; ++m) {
                const double k = f->static_wave_number[m];
                const double complex q = (re[m] + I * im[m]) * cexp(I * k * z);
                if (q == 0.) continue;
                double complex profile[3];
                if (h) {
                    if (!lorentz_multipole_fringe(f, k, j, x, y, U, U_x, U_y, h, profile))
                        return 0;
                }
                else {
                    const double u = k * k * r2 / 4., S_j = lorentz_radial_series(j, u);
                    profile[0] = S_j;
                    profile[1] = k * k / (2. * (j + 1)) * lorentz_radial_series(j + 1, u);
                    profile[2] = I * k * S_j;
                }
                for (int c = 0; c < 3; ++c) G[c] += creal(q * profile[c]);
            }
            cB[0] += U_x * G[0] + U * x * G[1];
            cB[1] += U_y * G[0] + U * y * G[1];
            cB[2] += U * G[2];
        }
        lower_re = upper_re;
        lower_im = upper_im;
    }
    return 1;
}

// Rates d(state)/dz of one particle at z, in a fringe or between the ends.
// Returns 0 where the particle cannot move along z or a series fails.
static int lorentz_rates(const LorentzSetup *f, double z, const double *s, int fringe,
                         double *rate) {
    const double x = s[0], y = s[1], ct = s[2], px = s[3], py = s[4], E = s[5];
    const double square = E * E - f->mass * f->mass - px * px - py * py;
    if (!(square > 0.)) return 0;
    const double pz = sqrt(square);

    double h[LORENTZ_MAX_DERIVATIVES];
    if (fringe) lorentz_envelope(z, f->half, f->width, f->derivatives, h);
    double field[3], cB[3];
    if (!lorentz_rf_field(f, x, y, z, ct, fringe ? h : NULL, field, cB)) return 0;
    if (!lorentz_static_field(f, x, y, z, fringe ? h : NULL, cB)) return 0;

    // Lorentz force, per unit z.
    const double q = f->charge;
    rate[0] = px / pz;
    rate[1] = py / pz;
    rate[2] = E / pz;
    rate[3] = q * (field[0] * E + py * cB[2] - pz * cB[1]) / pz;
    rate[4] = q * (field[1] * E + pz * cB[0] - px * cB[2]) / pz;
    rate[5] = q * (field[0] * px + field[1] * py + field[2] * pz) / pz;

    const double gamma = E / f->mass;
    const double beta[3] = {px / E, py / E, pz / E};
    int next = 6;

    if (f->spin) {
        // Thomas-BMT: dS/dz = Omega x S E / (P_z c).
        const double a = f->anomaly;
        const double along = beta[0] * cB[0] + beta[1] * cB[1] + beta[2] * cB[2];
        const double cross[3] = {beta[1] * field[2] - beta[2] * field[1],
                                 beta[2] * field[0] - beta[0] * field[2],
                                 beta[0] * field[1] - beta[1] * field[0]};
        double omega[3];
        for (int i = 0; i < 3; ++i)
            omega[i] = -q / f->mass * ((a + 1. / gamma) * cB[i]
                                       - a * gamma / (gamma + 1.) * along * beta[i]
                                       - (a + 1. / (gamma + 1.)) * cross[i]);
        const double *S = s + 6;
        rate[6] = (omega[1] * S[2] - omega[2] * S[1]) * E / pz;
        rate[7] = (omega[2] * S[0] - omega[0] * S[2]) * E / pz;
        rate[8] = (omega[0] * S[1] - omega[1] * S[0]) * E / pz;
        next = 9;
    }

    if (f->radiation) {
        // Lienard power (2/3) r q^2 gamma^2 [(E + v x B)^2 - (beta . E)^2] / (m c),
        // per unit z.
        const double force[3] = {field[0] + beta[1] * cB[2] - beta[2] * cB[1],
                                 field[1] + beta[2] * cB[0] - beta[0] * cB[2],
                                 field[2] + beta[0] * cB[1] - beta[1] * cB[0]};
        const double along = beta[0] * field[0] + beta[1] * field[1] + beta[2] * field[2];
        rate[next] = 2. / 3. * f->radius * q * q * gamma * gamma
                     * (force[0] * force[0] + force[1] * force[1] + force[2] * force[2]
                        - along * along) / f->mass * E / pz;
    }
    return 1;
}

// Rates of every particle of the bunch at z, the states stored by blocks.
// Returns 0 if any particle fails.
static int lorentz_bunch_rates(const LorentzSetup *f, double z, const double *y, int64_t count,
                               int n, int fringe, double *rate) {
    for (int64_t p = 0; p < count; ++p) {
        double s[LORENTZ_MAX_COMPONENTS], r[LORENTZ_MAX_COMPONENTS];
        for (int i = 0; i < n; ++i) s[i] = y[i * count + p];
        if (!lorentz_rates(f, z, s, fringe, r)) return 0;
        for (int i = 0; i < n; ++i) rate[i * count + p] = r[i];
    }
    return 1;
}

// The bunch from z = a to b by DOP853 as one system, as the Python engine
// integrates it: SciPy's step control, starting from max_step, with the
// error norm of the worst particle. `work` holds 14 count n doubles. Returns
// 1, or 0 if the step control fails or a particle cannot move along z.
static int lorentz_dop853(const LorentzSetup *f, double a, double b, int64_t count, int n,
                          double *s, double *work, int fringe, double rtol, const double *atol,
                          double max_step) {
    const int64_t size = count * n;
    double *y = work, *K = work + size;   // stage j at K + j * size
    if (!lorentz_bunch_rates(f, a, s, count, n, fringe, K)) return 0;

    double z = a, h = fmin(max_step, b - a);
    while (z < b) {
        const double min_step = 10. * fabs(nextafter(z, INFINITY) - z);
        h = fmax(fmin(h, max_step), min_step);
        int rejected = 0;
        for (;;) {
            if (h < min_step) return 0;
            // The last step ends exactly on b, as in SciPy.
            const double next = z + h > b ? b : z + h;
            h = next - z;

            // Stages.
            for (int stage = 1; stage < LORENTZ_DOP853_STAGES; ++stage) {
                for (int64_t i = 0; i < size; ++i) {
                    double sum = 0.;
                    for (int j = 0; j < stage; ++j) sum += K[j * size + i] * LORENTZ_DOP853_A[stage][j];
                    y[i] = s[i] + sum * h;
                }
                if (!lorentz_bunch_rates(f, z + LORENTZ_DOP853_C[stage] * h, y, count, n, fringe,
                                         K + stage * size))
                    return 0;
            }

            // Eighth-order solution, and the rates at its end.
            for (int64_t i = 0; i < size; ++i) {
                double sum = 0.;
                for (int j = 0; j < LORENTZ_DOP853_STAGES; ++j) sum += K[j * size + i] * LORENTZ_DOP853_B[j];
                y[i] = s[i] + h * sum;
            }
            if (!lorentz_bunch_rates(f, z + h, y, count, n, fringe,
                                     K + LORENTZ_DOP853_STAGES * size))
                return 0;

            // SciPy's DOP853 error norm from the fifth- and third-order
            // estimates, per particle; the worst particle's sets the step.
            double norm = 0.;
            for (int64_t p = 0; p < count; ++p) {
                double err5 = 0., err3 = 0.;
                for (int i = 0; i < n; ++i) {
                    const int64_t at = i * count + p;
                    const double scale = atol[i] + fmax(fabs(s[at]), fabs(y[at])) * rtol;
                    double e5 = 0., e3 = 0.;
                    for (int j = 0; j <= LORENTZ_DOP853_STAGES; ++j) {
                        e5 += K[j * size + at] * LORENTZ_DOP853_E5[j];
                        e3 += K[j * size + at] * LORENTZ_DOP853_E3[j];
                    }
                    err5 += (e5 / scale) * (e5 / scale);
                    err3 += (e3 / scale) * (e3 / scale);
                }
                const double denom = err5 + .01 * err3;
                if (denom > 0.) norm = fmax(norm, h * err5 / sqrt(denom * n));
            }

            // Accept and grow the step, or shrink it and retry, as SciPy does.
            if (norm < 1.) {
                double factor = norm == 0. ? 10. : fmin(10., .9 * pow(norm, -1. / 8.));
                if (rejected) factor = fmin(1., factor);
                z = next;
                for (int64_t i = 0; i < size; ++i) {
                    s[i] = y[i];
                    K[i] = K[LORENTZ_DOP853_STAGES * size + i];
                }
                h *= factor;
                break;
            }
            h *= fmax(.2, .9 * pow(norm, -1. / 8.));
            rejected = 1;
        }
    }
    return 1;
}

// The bunch through the segments, from planes[i] to planes[i + 1] with steps
// of at most steps[i], in a fringe where fringes[i], in place, the states
// stored by blocks. `work` holds 14 count n doubles. status[0] is 1, or 0 if
// the bunch failed.
void lorentz_track(int64_t count, double *state, int64_t *status, double *work,
                   int64_t harmonics, const double *wave_number, const double *re,
                   const double *im, double k, int64_t order,
                   int64_t static_harmonics, const double *static_wave_number,
                   const double *solenoid_re, const double *solenoid_im,
                   int64_t multipoles, const double *normal_re, const double *normal_im,
                   const double *skew_re, const double *skew_im,
                   double half, double width, int64_t derivatives,
                   int64_t segments, const double *planes, const int64_t *fringes,
                   const double *steps, double charge, double mass, double anomaly,
                   double radius, int64_t spin, int64_t radiation, double rtol,
                   const double *atol) {
    const LorentzSetup f = {harmonics, wave_number, re, im, k, order,
                            static_harmonics, static_wave_number, solenoid_re, solenoid_im,
                            multipoles, normal_re, normal_im, skew_re, skew_im,
                            half, width, derivatives, charge, mass, anomaly, radius, (int)spin,
                            (int)radiation};
    const int n = 6 + 3 * (int)spin + (int)radiation;
    status[0] = 1;
    for (int64_t segment = 0; segment < segments && status[0]; ++segment)
        status[0] = lorentz_dop853(&f, planes[segment], planes[segment + 1], count, n, state, work,
                                   (int)fringes[segment], rtol, atol, steps[segment]);
}

#endif
