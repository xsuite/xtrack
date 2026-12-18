// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2026.                 //
// ######################################### //
#ifndef XTRACK_TRACK_RF_FIELD_H
#define XTRACK_TRACK_RF_FIELD_H

// Scaled coordinates q = (X, Y, T, Px, Py, E), with (X,Y,Z) = k (x,y,z)
// and k = omega/c. Z is centred on the parent. Momenta are in m c and E in m c^2.
// T is the flight time relative to the reference at the parent entrance, in
// units of 1/omega. The canonical pair is (-T, E), and the RF phase is
// Theta = T + clock_origin.
#ifndef XO_CONTEXT_CL
#include <math.h>
#include <stdint.h>
#endif
#include "xtrack/headers/track.h"
#include "xtrack/headers/constants.h"

enum RFStatus {
    RF_MODEL_OK = 1,
    // No forward longitudinal momentum at the state or trial iterate.
    RF_MODEL_DOMAIN = -1,
    RF_MODEL_ITERATIONS = -2,
    RF_MODEL_NONFINITE = -3,
    RF_MODEL_ARGUMENT = -4,
    // The particle radiated all its energy; its state is set.
    RF_MODEL_LOST = -5
};

enum RFModel {
    // Unsupported thin slice.
    RF_MODEL_THIN_SLICE = -10,
    RF_MODEL_PHASE_RESOLVED = 10,
    RF_MODEL_PHASE_AVERAGED = 11,
    RF_MODEL_PARAXIAL = 12,
    RF_MODEL_FROZEN = 13
};

// Integrators, as indexed in beam_elements/_common.py.
#define RF_INTEGRATOR_ADAPTIVE 0
#define RF_INTEGRATOR_YOSHIDA6 2
#define RF_INTEGRATOR_UNIFORM 3
#define RF_INTEGRATOR_YOSHIDA4 4
#define RF_INTEGRATOR_YOSHIDA8 5

// E_z through r^(2M), M = radial_order/2, using profile jets through 2M.
#define RF_MODEL_MAX_RADIAL_ORDER 8
#define RF_MODEL_JETS (RF_MODEL_MAX_RADIAL_ORDER + 2)
// Quintic table interpolation uses two additional derivative orders.
#define RF_MODEL_TABLE_JETS (RF_MODEL_JETS + 2)
#define RF_MODEL_TABLE_ROW (2 * RF_MODEL_TABLE_JETS)

typedef struct {
    // Parent Z = k z runs from -half_span to half_span. For RF off, k = 1/m sets units.
    xt_float_or_tpsa k, omega, half_span, length;
    // The two-wave profile uses the dimensionless carrier = k_z/k.
    xt_float_or_tpsa forward, backward, carrier, counter_phase, clock_origin;
    // num_harmonics = 0 for the two-wave field. Otherwise c_m =
    // (re_m + i im_m)/harmonic_scale, with wave numbers in 1/m.
    // The optional table contains normalized jets at metre positions.
    int64_t num_harmonics, table_points;
    GPUGLMEM const double *harmonic_wave_number, *harmonic_re, *harmonic_im, *table;
    double harmonic_scale, table_z0, table_dz;
    // mirror = -1 reads P(-Z), including the table coordinate.
    double mirror;
    int64_t radial_order;
    // Constrain the frozen coordinates in every implicit stage.
    int freeze_energy, freeze_zeta, freeze_x, freeze_px, freeze_y, freeze_py;
    double reference_beta;
    // magnetic_scale = p0/(q0 m c); ks [1/m], integrated knl, ksl [m^-n].
    // order = -1 without multipoles.
    xt_float_or_tpsa magnetic_scale, ks;
    int64_t order;
    GPUGLMEM const double *knl, *ksl;
    // Multipole taper factor 1 + delta_taper under radiation; otherwise 1.
    double multipole_scale;
} RFSource;

GPUFUN
double track_rf_magnet_coefficient(const RFSource* source, int64_t index, int skew) {
    GPUGLMEM const double* values = skew ? source->ksl : source->knl;
    return values ? source->multipole_scale * values[index] : 0.;
}

typedef struct {
    // Vector potential in m0 c/e, scalar potential in m0 c^2/e.
    // Q = q0 chi converts these to charge-weighted particle units.
    xt_float_or_tpsa a[4];     // A_x, A_y, A_z, phi.
    xt_float_or_tpsa d[4][3];  // Potential component, derivative in (X, Y, T).
} RFPotential;

GPUFUN
double track_rf_scalar_norm(xt_float_or_tpsa_arg value) {
#ifdef XTRACK_TPSA_TRACK
    return mad_tpsa_nrm(value.ptr());
#else
    return fabs(value);
#endif
}

GPUFUN
int track_rf_scalar_finite(xt_float_or_tpsa_arg value) {
    return isfinite(track_rf_scalar_norm(value));
}

GPUFUN
int track_rf_scalar_constant(xt_float_or_tpsa_arg value) {
#ifdef XTRACK_TPSA_TRACK
    // Test Taylor dependence without subtracting an infinite constant part (inf-inf).
    return mad_tpsa_isval(value.ptr());
#else
    return 1;
#endif
}

// Scale each Taylor coefficient independently in the convergence test.
GPUFUN
double track_rf_residual(xt_float_or_tpsa_arg residual, xt_float_or_tpsa_arg reference,
                         double scale) {
    const double value = xt_float_or_tpsa_const_part(residual);
    if (!isfinite(value)) return INFINITY;
    double norm = fabs(value) / scale;
#ifdef XTRACK_TPSA_TRACK
    const int64_t count = mad_tpsa_len(residual.ptr(), 0);
    for (int64_t i = 1; i < count; ++i) {
        const double coefficient = mad_tpsa_geti(residual.ptr(), i);
        const double ref = mad_tpsa_geti(reference.ptr(), i);
        if (!isfinite(coefficient) || !isfinite(ref)) return INFINITY;
        norm = fmax(norm, fabs(coefficient) / (1. + fabs(ref)));
    }
#endif
    return norm;
}

// TPSA has exp/log; replace their constant parts by expm1/log1p to avoid cancellation.
GPUFUN
xt_float_or_tpsa track_rf_expm1(xt_float_or_tpsa_arg x) {
    xt_float_or_tpsa value = exp(x);
    return value - xt_float_or_tpsa_const_part(value) + expm1(xt_float_or_tpsa_const_part(x));
}

GPUFUN
xt_float_or_tpsa track_rf_log1p(xt_float_or_tpsa_arg x) {
    xt_float_or_tpsa value = log(1. + x);
    return value - xt_float_or_tpsa_const_part(value) + log1p(xt_float_or_tpsa_const_part(x));
}

GPUFUN
int track_rf_vector_finite(const xt_float_or_tpsa* value, int count) {
    for (int i = 0; i < count; ++i)
        if (!track_rf_scalar_finite(value[i])) return 0;
    return 1;
}

GPUFUN
xt_float_or_tpsa track_rf_sinc(xt_float_or_tpsa_arg angle) {
#ifdef XTRACK_TPSA_TRACK
    return mad::sinc(angle);
#else
    if (angle == 0.) return 1.;
    return sin(angle) / angle;
#endif
}

// Calibrate at fixed calibration_beta. A constant-speed particle with
// reference charge q0 gains |q0| voltage on crest, for either charge sign.
GPUFUN
int track_rf_field_prepare(
    xt_float_or_tpsa_arg frequency,
    xt_float_or_tpsa_arg voltage,
    double length,
    xt_float_or_tpsa_arg phase,
    xt_float_or_tpsa_arg counter_amplitude,
    xt_float_or_tpsa_arg counter_phase,
    xt_float_or_tpsa_arg calibration_beta,
    xt_float_or_tpsa_arg wave_number,
    double mass0,
    double q0,
    RFSource* source
) {
    const double f = xt_float_or_tpsa_const_part(frequency);
    const double beta = xt_float_or_tpsa_const_part(calibration_beta);
    const double mixture = xt_float_or_tpsa_const_part(counter_amplitude);
    if (!isfinite(f) || f < 0. || !isfinite(length) || length <= 0. || !isfinite(mass0)
        || mass0 <= 0. || !isfinite(q0) || q0 == 0. || !track_rf_scalar_finite(voltage)
        || !track_rf_scalar_finite(phase) || !track_rf_scalar_finite(counter_phase)
        || !track_rf_scalar_finite(wave_number) || !isfinite(beta) || beta <= 0.
        || beta > 1. || !isfinite(mixture) || mixture < 0.)
        return RF_MODEL_ARGUMENT;

    source->k = 1.;
    if (f > 0.) source->k = 2. * PI * frequency / C_LIGHT;
    source->omega = C_LIGHT * source->k;
    source->length = length;
    source->half_span = source->k * length * .5;
    source->carrier = wave_number / source->k;
    source->counter_phase = counter_phase;
    source->clock_origin = phase - copysign(PI * .5, q0);
    source->num_harmonics = source->table_points = 0;
    source->harmonic_wave_number = source->harmonic_re = source->harmonic_im = NULL;
    source->table = NULL;
    source->harmonic_scale = 1.;
    source->table_z0 = source->table_dz = 0.;
    source->mirror = 1.;
    source->radial_order = 6;
    source->freeze_energy = source->freeze_zeta = 0;
    source->freeze_x = source->freeze_px = source->freeze_y = source->freeze_py = 0;
    source->reference_beta = 1.;
    source->magnetic_scale = source->ks = 0.;
    source->order = -1;
    source->knl = source->ksl = NULL;
    source->multipole_scale = 1.;
    source->forward = source->backward = 0.;
    if (xt_float_or_tpsa_is_zero(voltage)) return RF_MODEL_OK;
    if (f <= 0.) return RF_MODEL_ARGUMENT;

    // Gain phasor of each unit wave at calibration_beta: 2H sinc((1/beta -+ carrier) H).
    const xt_float_or_tpsa forward_weight = 1. / (1. + counter_amplitude);
    const xt_float_or_tpsa backward_weight = counter_amplitude / (1. + counter_amplitude);
    const xt_float_or_tpsa H = source->half_span;
    const xt_float_or_tpsa slow = forward_weight * 2. * H
        * track_rf_sinc((1. / calibration_beta - source->carrier) * H);
    xt_float_or_tpsa fast = 0.;
    if (!xt_float_or_tpsa_is_zero(backward_weight))
        fast = backward_weight * 2. * H
               * track_rf_sinc((1. / calibration_beta + source->carrier) * H);
    const xt_float_or_tpsa real = slow + fast * cos(counter_phase);
    const xt_float_or_tpsa imag = fast * sin(counter_phase);
    const xt_float_or_tpsa magnitude_square = real * real + imag * imag;

    // A crest gain cancelled to rounding cannot be calibrated.
    const double threshold = 64. * DBL_EPSILON
        * (fabs(xt_float_or_tpsa_const_part(slow)) + fabs(xt_float_or_tpsa_const_part(fast)));
    if (!track_rf_scalar_finite(magnitude_square)
        || xt_float_or_tpsa_const_part(magnitude_square) <= threshold * threshold)
        return RF_MODEL_ARGUMENT;
    const xt_float_or_tpsa amplitude = voltage / (mass0 * sqrt(magnitude_square));
    source->forward = amplitude * forward_weight;
    source->backward = amplitude * backward_weight;

    // The crest gain's phase sets the origin of `phase`.
    const xt_float_or_tpsa angle = H / calibration_beta;
    source->clock_origin -= atan2(real * sin(angle) + imag * cos(angle),
                                  real * cos(angle) - imag * sin(angle));
    return RF_MODEL_OK;
}

// Crest phasor at calibration_beta: sum_m conj(c_m) 2H sinc((1/beta - kappa_m) H).
GPUFUN
int track_rf_field_prepare_harmonics(
    xt_float_or_tpsa_arg frequency,
    xt_float_or_tpsa_arg voltage,
    double length,
    xt_float_or_tpsa_arg phase,
    xt_float_or_tpsa_arg calibration_beta,
    double mass0,
    double q0,
    int64_t num_harmonics,
    GPUGLMEM const double* wave_number,
    GPUGLMEM const double* re,
    GPUGLMEM const double* im,
    RFSource* source
) {
    int status = track_rf_field_prepare(frequency, 0., length, phase, 0., 0., calibration_beta,
                                        (2. * PI / C_LIGHT) * frequency, mass0, q0, source);
    if (status != RF_MODEL_OK) return status;
    if (num_harmonics <= 0 || !wave_number || !re || !im) return RF_MODEL_ARGUMENT;
    double scale = 0.;
    for (int64_t m = 0; m < num_harmonics; ++m) {
        if (!isfinite(wave_number[m]) || !isfinite(re[m]) || !isfinite(im[m]))
            return RF_MODEL_ARGUMENT;
        scale = fmax(scale, fmax(fabs(re[m]), fabs(im[m])));
    }
    source->harmonic_scale = scale > 0. ? scale : 1.;
    source->num_harmonics = num_harmonics;
    source->harmonic_wave_number = wave_number;
    source->harmonic_re = re;
    source->harmonic_im = im;
    if (xt_float_or_tpsa_is_zero(voltage)) return RF_MODEL_OK;
    if (xt_float_or_tpsa_const_part(frequency) <= 0. || !(scale > 0.)) return RF_MODEL_ARGUMENT;
    const xt_float_or_tpsa H = source->half_span;
    xt_float_or_tpsa real = 0., imag = 0.;
    double norm = 0.;
    for (int64_t m = 0; m < num_harmonics; ++m) {
        const double real_m = re[m], imag_m = im[m];
        if (real_m == 0. && imag_m == 0.) continue;
        const double re_m = real_m / scale, im_m = imag_m / scale;
        const xt_float_or_tpsa integral =
            2. * H * track_rf_sinc((1. / calibration_beta - wave_number[m] / source->k) * H);
        real += re_m * integral;
        imag -= im_m * integral;
        norm += hypot(re_m, im_m);
    }
    const xt_float_or_tpsa square = real * real + imag * imag;
    // A crest gain cancelled to rounding cannot be calibrated.
    const double threshold = 64. * DBL_EPSILON * 2. * xt_float_or_tpsa_const_part(H) * norm;
    if (!track_rf_scalar_finite(square)
        || xt_float_or_tpsa_const_part(square) <= threshold * threshold)
        return RF_MODEL_ARGUMENT;
    source->forward = voltage / (mass0 * sqrt(square));
    const xt_float_or_tpsa angle = H / calibration_beta;
    source->clock_origin -= atan2(real * sin(angle) + imag * cos(angle),
                                  real * cos(angle) - imag * sin(angle));
    return track_rf_scalar_finite(source->forward) && track_rf_scalar_finite(source->clock_origin)
               ? RF_MODEL_OK
               : RF_MODEL_NONFINITE;
}

// Return jets d_Z^j P by quintic interpolation using the next two derivatives.
// Table rows store real jets followed by imaginary jets, differentiated
// with respect to physical z [m]. Return 0 when the table does not apply.
GPUFUN
int track_rf_field_table(
    xt_float_or_tpsa_arg z,
    const RFSource* source,
    xt_float_or_tpsa real[],
    xt_float_or_tpsa imag[],
    int orders
) {
    if (!source->table) return 0;
    const xt_float_or_tpsa t =
        (source->mirror * z / source->k - source->table_z0) / source->table_dz;
    const double t0 = xt_float_or_tpsa_const_part(t);
    if (!(t0 >= 0.) || t0 > (double)(source->table_points - 1)) return 0;
    int64_t n = (int64_t)floor(t0);
    if (n > source->table_points - 2) n = source->table_points - 2;
    const xt_float_or_tpsa u = t - (double)n, u2 = u * u, u3 = u2 * u, u4 = u3 * u, u5 = u4 * u;
    const double h = source->table_dz, hh = h * h;
    const xt_float_or_tpsa w0 = 1. - 10. * u3 + 15. * u4 - 6. * u5,
                           w1 = h * (u - 6. * u3 + 8. * u4 - 3. * u5),
                           w2 = hh * (.5 * u2 - 1.5 * u3 + 1.5 * u4 - .5 * u5),
                           w3 = 10. * u3 - 15. * u4 + 6. * u5,
                           w4 = h * (-4. * u3 + 7. * u4 - 3. * u5),
                           w5 = hh * (.5 * u3 - u4 + .5 * u5);
    GPUGLMEM const double* a = source->table + RF_MODEL_TABLE_ROW * n;
    GPUGLMEM const double* b = a + RF_MODEL_TABLE_ROW;
    GPUGLMEM const double *c = a + RF_MODEL_TABLE_JETS, *d = b + RF_MODEL_TABLE_JETS;
    xt_float_or_tpsa scale = source->forward;
    for (int j = 0; j < orders; ++j) {
        real[j] = scale * (w0 * a[j] + w1 * a[j + 1] + w2 * a[j + 2] + w3 * b[j]
                           + w4 * b[j + 1] + w5 * b[j + 2]);
        imag[j] = scale * (w0 * c[j] + w1 * c[j + 1] + w2 * c[j + 2] + w3 * d[j]
                           + w4 * d[j + 1] + w5 * d[j + 2]);
        scale = source->mirror * scale / source->k;
    }
    return 1;
}

// Axial profile E_z = Re[P(Z) exp(-i Theta)], in m0 c^2 k/e.
// P is the sum of two carriers or calibrated space harmonics.
// Each Z derivative multiplies harmonic m by i kappa_m, with kappa_m = k_m/k.
GPUFUN
void track_rf_field_profile_direct(
    xt_float_or_tpsa_arg z,
    const RFSource* source,
    xt_float_or_tpsa* real,
    xt_float_or_tpsa* imag,
    int orders
) {
    if (source->num_harmonics > 0) {
        // Harmonic profile P = forward sum_m c_m exp(i kappa_m Z).
        for (int j = 0; j < orders; ++j) real[j] = imag[j] = 0.;
        for (int64_t m = 0; m < source->num_harmonics; ++m) {
            const double real_m = source->harmonic_re[m], imag_m = source->harmonic_im[m];
            if (real_m == 0. && imag_m == 0.) continue;
            const xt_float_or_tpsa kappa =
                source->mirror * source->harmonic_wave_number[m] / source->k;
            const xt_float_or_tpsa c = cos(kappa * z), s = sin(kappa * z);
            const double re = real_m / source->harmonic_scale;
            const double im = imag_m / source->harmonic_scale;
            xt_float_or_tpsa term_re = source->forward * (re * c - im * s);
            xt_float_or_tpsa term_im = source->forward * (re * s + im * c);
            for (int j = 0; j < orders; ++j) {
                real[j] += term_re;
                imag[j] += term_im;
                const xt_float_or_tpsa turned = term_re;
                term_re = -kappa * term_im;
                term_im = kappa * turned;
            }
        }
        return;
    }
    // Forward and backward phases are carrier Z and -carrier Z - counter_phase.
    const xt_float_or_tpsa phases[2] = {source->carrier * z,
                                        -source->carrier * z - source->counter_phase};
    const xt_float_or_tpsa strengths[2] = {source->forward, source->backward};
    for (int j = 0; j < orders; ++j) real[j] = imag[j] = 0.;
    for (int wave = 0; wave < 2; ++wave) {
        if (xt_float_or_tpsa_is_zero(strengths[wave])) continue;
        const xt_float_or_tpsa nu = (wave ? -1. : 1.) * source->carrier;
        xt_float_or_tpsa term_re = strengths[wave] * cos(phases[wave]);
        xt_float_or_tpsa term_im = strengths[wave] * sin(phases[wave]);
        for (int j = 0; j < orders; ++j) {
            real[j] += term_re;
            imag[j] += term_im;
            const xt_float_or_tpsa turned = term_re;
            term_re = -nu * term_im;
            term_im = nu * turned;
        }
    }
}

GPUFUN
void track_rf_field_profile(
    xt_float_or_tpsa_arg z,
    const RFSource* source,
    xt_float_or_tpsa real[],
    xt_float_or_tpsa imag[],
    int orders
) {
    if (source->num_harmonics > 0 &&
        track_rf_field_table(z, source, real, imag, orders)) return;
    track_rf_field_profile_direct(z, source, real, imag, orders);
}

// Spatial coefficients of the axisymmetric Helmholtz expansion.
// With P_n = (1 + d_Z^2)^n P, a_n = (-1/4)^n P_n/n!^2 and
// b_n = P_n' (-1/4)^n/[2 n! (n+1)!], with prime = d/dZ.
typedef struct {
    xt_float_or_tpsa axial[2][RF_MODEL_MAX_RADIAL_ORDER / 2 + 1];
    xt_float_or_tpsa radial[2][RF_MODEL_MAX_RADIAL_ORDER / 2];
} RFFieldPolynomials;

GPUFUN
void track_rf_field_polynomials(
    xt_float_or_tpsa_arg z,
    const RFSource* source,
    RFFieldPolynomials* polynomials
) {
    const int M = (int)(source->radial_order / 2), jets = 2 * M + 1;
    if (xt_float_or_tpsa_is_zero(source->forward) && xt_float_or_tpsa_is_zero(source->backward)) {
        for (int part = 0; part < 2; ++part) {
            for (int n = 0; n <= M; ++n) polynomials->axial[part][n] = 0.;
            for (int n = 0; n < M; ++n) polynomials->radial[part][n] = 0.;
        }
        return;
    }
    if (source->num_harmonics == 0) {
        // Both waves are eigenfunctions of 1 + d_Z^2, with the same eigenvalue.
        // Form it directly to preserve the small higher terms near |k_z| = k.
        xt_float_or_tpsa profile[2][2];
        track_rf_field_profile_direct(z, source, profile[0], profile[1], 2);
        const xt_float_or_tpsa eigenvalue = (1. - source->carrier) * (1. + source->carrier);
        for (int part = 0; part < 2; ++part) {
            xt_float_or_tpsa axial = profile[part][0], radial = .5 * profile[part][1];
            for (int n = 0; n <= M; ++n) {
                polynomials->axial[part][n] = axial;
                if (n < M) polynomials->radial[part][n] = radial;
                axial *= -.25 * eigenvalue / ((n + 1.) * (n + 1.));
                radial *= -.25 * eigenvalue / ((n + 1.) * (n + 2.));
            }
        }
        return;
    }
    xt_float_or_tpsa profile[2][RF_MODEL_JETS];
    track_rf_field_profile(z, source, profile[0], profile[1], jets);
    double axial = 1., radial = .5;
    for (int n = 0; n <= M; ++n) {
        for (int part = 0; part < 2; ++part) {
            polynomials->axial[part][n] = axial * profile[part][0];
            if (n < M) polynomials->radial[part][n] = radial * profile[part][1];
            for (int j = 0; j + 2 < jets - 2 * n; ++j)
                profile[part][j] += profile[part][j + 2];
        }
        axial *= -.25 / ((n + 1.) * (n + 1.));
        radial *= -.25 / ((n + 1.) * (n + 2.));
    }
}

// Temporal gauge: A_z = Im[exp(-i Theta) a], A_perp = -r_perp Im[exp(-i Theta) b].
// Sum a_n r^(2n) through n = M and b_n r^(2n) through n = M-1.
// The spatial coefficients depend only on Z and are reused across stage iterations.
GPUFUN
void track_rf_field_potential_from_polynomials(
    const xt_float_or_tpsa* q,
    const RFSource* source,
    const RFFieldPolynomials* polynomials,
    RFPotential* potential
) {
    const int M = (int)(source->radial_order / 2);
    const xt_float_or_tpsa x = q[0], y = q[1], r2 = x * x + y * y;
    const xt_float_or_tpsa T = q[2] + source->clock_origin;
    const xt_float_or_tpsa sine = sin(T), cosine = cos(T);
    xt_float_or_tpsa a[2], da[2], b[2], db[2];
    for (int part = 0; part < 2; ++part) {
        a[part] = polynomials->axial[part][M];
        da[part] = 0.;
        b[part] = db[part] = 0.;
        for (int n = M - 1; n >= 0; --n) {
            da[part] = da[part] * r2 + a[part];
            a[part] = a[part] * r2 + polynomials->axial[part][n];
            db[part] = db[part] * r2 + b[part];
            b[part] = b[part] * r2 + polynomials->radial[part][n];
        }
    }
    const xt_float_or_tpsa axial = a[0] * sine - a[1] * cosine;
    const xt_float_or_tpsa axial_d_time = a[0] * cosine + a[1] * sine;
    const xt_float_or_tpsa axial_d_r2 = da[0] * sine - da[1] * cosine;
    const xt_float_or_tpsa radial = b[0] * sine - b[1] * cosine;
    const xt_float_or_tpsa radial_d_time = b[0] * cosine + b[1] * sine;
    const xt_float_or_tpsa radial_d_r2 = db[0] * sine - db[1] * cosine;

    for (int i = 0; i < 4; ++i) {
        potential->a[i] = 0.;
        for (int j = 0; j < 3; ++j) potential->d[i][j] = 0.;
    }
    potential->a[0] = x * radial;
    potential->a[1] = y * radial;
    potential->a[2] = -axial;
    potential->d[0][0] = radial + 2. * x * x * radial_d_r2;
    potential->d[0][1] = 2. * x * y * radial_d_r2;
    potential->d[0][2] = x * radial_d_time;
    potential->d[1][0] = potential->d[0][1];
    potential->d[1][1] = radial + 2. * y * y * radial_d_r2;
    potential->d[1][2] = y * radial_d_time;
    potential->d[2][0] = -2. * x * axial_d_r2;
    potential->d[2][1] = -2. * y * axial_d_r2;
    potential->d[2][2] = -axial_d_time;
}

// Solenoid A_perp = B_z (-y, x)/2; multipoles in A_z.
// Positive knl[1] focuses x for the reference charge.
GPUFUN
void track_rf_magnet_potential(
    const xt_float_or_tpsa* q,
    const RFSource* source,
    RFPotential* potential
) {
    if (source->order < 0 && xt_float_or_tpsa_is_zero(source->ks)) return;
    const xt_float_or_tpsa x = q[0] / source->k, y = q[1] / source->k;
    const xt_float_or_tpsa solenoid = .5 * source->magnetic_scale * source->ks;
    potential->a[0] -= solenoid * y;
    potential->a[1] += solenoid * x;
    potential->d[0][1] -= solenoid / source->k;
    potential->d[1][0] += solenoid / source->k;
    xt_float_or_tpsa real = 1., imag = 0.;
    const xt_float_or_tpsa factor = source->magnetic_scale / source->length;
    for (int64_t n = 0; n <= source->order; ++n) {
        const xt_float_or_tpsa normal = track_rf_magnet_coefficient(source, n, 0);
        const xt_float_or_tpsa skew = track_rf_magnet_coefficient(source, n, 1);
        potential->d[2][0] -= factor * (normal * real - skew * imag) / source->k;
        potential->d[2][1] += factor * (normal * imag + skew * real) / source->k;
        const xt_float_or_tpsa next_real = (real * x - imag * y) / (n + 1.);
        imag = (real * y + imag * x) / (n + 1.);
        real = next_real;
        potential->a[2] -= factor * (normal * real - skew * imag);
    }
}

// Serial reference radiation: one physical kick per outer integration cell.
typedef struct {
    double* kicks;
    int64_t cells, cell_index;
    int ready;
} RFReferenceReplay;

// Optional effects: spin == NULL disables spin, radiation_flag == 0
// disables radiation, and record == NULL disables photon recording.
typedef struct {
    double* spin;
    double anomaly;
    LocalParticle* part;
    int64_t radiation_flag;
    // The corresponding cell's kick or momentum scaling of the first particle.
    RFReferenceReplay* reference_replay;
    double* recoil_residual;
    SynchrotronRadiationRecordData record;
} RFEffects;

// Rotation of the spin by the vector (ax, ay, az), its length the angle.
GPUFUN
void track_rf_spin_rotate(double* spin, double ax, double ay, double az) {
    const double angle = sqrt(ax * ax + ay * ay + az * az);
    if (angle == 0.) return;
    const double n[3] = {ax / angle, ay / angle, az / angle};
    const double c = cos(angle), s = sin(angle);
    const double dot = n[0] * spin[0] + n[1] * spin[1] + n[2] * spin[2];
    const double cross[3] = {n[1] * spin[2] - n[2] * spin[1],
                             n[2] * spin[0] - n[0] * spin[2],
                             n[0] * spin[1] - n[1] * spin[0]};
    for (int i = 0; i < 3; ++i)
        spin[i] = spin[i] * c + cross[i] * s + n[i] * dot * (1. - c);
}

// Thomas-BMT rotation from the constant part of a reduced orbit kick at energy E.
// Kinds 0, 1 and 2 are the electric face, ponderomotive and static magnetic kicks.
GPUFUN
void track_rf_spin_kick(const RFEffects* effects, double dpx, double dpy, double energy,
                        int kind) {
    if (!effects || !effects->spin) return;
    const double a = effects->anomaly, gamma = energy, beta = sqrt(1. - 1. / (gamma * gamma));
    const double p = beta * gamma;
    double factor;
    if (kind == 2)
        factor = 1. + a * gamma;
    else if (kind == 1) {
        const double radial =
            ((a + 1. / gamma) + beta * (a + 1. / (gamma + 1.))) / (1. + beta);
        factor = beta * gamma * (radial - 2. * (a + 1. / (gamma + 1.))) + 2.;
    }
    else
        factor = gamma * beta * beta * (a + 1. / (gamma + 1.));
    track_rf_spin_rotate(effects->spin, -factor * dpy / p, factor * dpx / p, 0.);
}

// A uniform solenoid body of strength S = Q B_z / (m c) over `length`, from the
// kinetic momenta before and after: (1 + a gamma) across the field and (1 + a)
// along it, at the mean velocity.
GPUFUN
void track_rf_spin_solenoid(const RFEffects* effects, double strength, double length,
                            double px0, double py0, double px1, double py1, double energy) {
    if (!effects || !effects->spin) return;
    const double a = effects->anomaly, gamma = energy, p = sqrt(gamma * gamma - 1.);
    const double vx = .5 * (px0 + px1) / p, vy = .5 * (py0 + py1) / p;
    const double vz = sqrt(fmax(1. - vx * vx - vy * vy, 0.));
    const double angle = strength * length / (p * vz);
    const double across = 1. + a * gamma, along = 1. + a;
    track_rf_spin_rotate(effects->spin, -angle * (along - across) * vz * vx,
                         -angle * (along - across) * vz * vy,
                         -angle * (across * (1. - vz * vz) + along * vz * vz));
}

// Rotation from the longitudinal field of an energy kick d_energy, at
// its mean energy, added to the transverse-field rotation vector.
GPUFUN
void track_rf_spin_energy(const RFEffects* effects, double px, double py, double energy,
                          double d_energy, double ax, double ay, double az) {
    if (!effects || !effects->spin) return;
    const double E = energy + .5 * d_energy;
    const double pz = sqrt(E * E - 1. - px * px - py * py);
    const double factor = (effects->anomaly + 1. / (E + 1.)) * d_energy / (pz / E);
    track_rf_spin_rotate(effects->spin, ax + factor * py / E, ay - factor * px / E, az);
}

// Precession in the forward wave's radial and longitudinal fields at their
// common midpoint. Add their BMT rotation vectors before exponentiating.
GPUFUN
void track_rf_spin_carrier(const RFEffects* effects, double strength, double nu,
                           double energy, double x, double y, double px, double py,
                           double d_energy) {
    if (!effects || !effects->spin) return;
    const double E = energy + .5 * d_energy;
    const double a = effects->anomaly, beta = sqrt(1. - 1. / (E * E));
    const double factor = strength / (2. * beta)
                          * ((a + 1. / E) - nu * beta * (a + 1. / (E + 1.)));
    track_rf_spin_energy(effects, px, py, energy, d_energy, -factor * y, factor * x, 0.);
}

#ifndef XTRACK_TPSA_TRACK
// Fields shared by spin and radiation, in m0 c^2 k/e.
typedef struct {
    double E[3], cB[3];
} RFFields;

GPUFUN
void track_rf_cross(const double a[3], const double* b, double c[3]) {
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}

// E_z = Re[e^(-i Theta) sum a_n r^(2n)],
// E_perp = -r_perp Re[e^(-i Theta) sum b_n r^(2n)],
// c B_phi = r Im[e^(-i Theta) sum_{n<M} a_n r^(2n)/(2(n+1))].
GPUFUN
int track_rf_fields_from_polynomials(
    const double q[6],
    const RFSource* source,
    const RFFieldPolynomials* polynomials,
    RFFields* field
) {
    const int M = (int)(source->radial_order / 2);
    const double x = q[0], y = q[1], r2 = x * x + y * y;
    const double T = q[2] + source->clock_origin;
    const double sine = sin(T), cosine = cos(T);
    // Evaluate -E_r/r and -cB_phi/r by Horner's rule.
    double Ez = 0., radial_coefficient = 0., azimuthal_coefficient = 0.;
    for (int n = M; n >= 0; --n) {
        const double re = polynomials->axial[0][n], im = polynomials->axial[1][n];
        Ez = Ez * r2 + re * cosine + im * sine;
        if (n < M) {
            radial_coefficient = radial_coefficient * r2 + polynomials->radial[0][n] * cosine
                                + polynomials->radial[1][n] * sine;
            azimuthal_coefficient = azimuthal_coefficient * r2
                                  + (re * sine - im * cosine) / (2. * (n + 1.));
        }
    }
    field->E[0] = -x * radial_coefficient;
    field->E[1] = -y * radial_coefficient;
    field->E[2] = Ez;
    field->cB[0] = y * azimuthal_coefficient;
    field->cB[1] = -x * azimuthal_coefficient;
    field->cB[2] = 0.;
    // The static potential gives a solenoid cB_z and
    // cB_y + i cB_x = scale sum (kn + i sn) w^n/n!, with w = (X + iY)/k.
    field->cB[2] += source->magnetic_scale * source->ks / source->k;
    if (source->order >= 0) {
        const double k = source->k, scale = source->magnetic_scale / (source->length * k);
        const double wx = x / k, wy = y / k;
        double re = 1., im = 0., by = 0., bx = 0.;
        for (int64_t n = 0; n <= source->order; ++n) {
            const double kn = track_rf_magnet_coefficient(source, n, 0);
            const double sn = track_rf_magnet_coefficient(source, n, 1);
            by += scale * (kn * re - sn * im);
            bx += scale * (kn * im + sn * re);
            const double next = (re * wx - im * wy) / (n + 1.);
            im = (re * wy + im * wx) / (n + 1.);
            re = next;
        }
        field->cB[0] += bx;
        field->cB[1] += by;
    }
    for (int j = 0; j < 3; ++j)
        if (!isfinite(field->E[j]) || !isfinite(field->cB[j])) return RF_MODEL_NONFINITE;
    return RF_MODEL_OK;
}

GPUFUN
int track_rf_fields(
    const double q[6],
    double z,
    const RFSource* source,
    RFFields* field
) {
    RFFieldPolynomials polynomials;
    track_rf_field_polynomials(z, source, &polynomials);
    return track_rf_fields_from_polynomials(q, source, &polynomials, field);
}

// Thomas-BMT: dS/dT = Omega x S at kinetic momentum u, with a the anomaly.
// Omega = -Q [(a+1/gamma) cB - a gamma/(gamma+1) (beta.cB) beta
//             - (a+1/(gamma+1)) beta x E], using the scaled E and cB.
GPUFUN
int track_rf_spin_precession(
    const double u[3],
    double Q,
    double anomaly,
    const RFFields* field,
    double omega[3]
) {
    const double gamma = sqrt(1. + u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    if (!(u[2] > 0.) || !isfinite(gamma)) return RF_MODEL_DOMAIN;
    double beta[3], beta_x_E[3], beta_dot_cB = 0.;
    for (int j = 0; j < 3; ++j) {
        beta[j] = u[j] / gamma;
        beta_dot_cB += beta[j] * field->cB[j];
    }
    track_rf_cross(beta, field->E, beta_x_E);
    for (int j = 0; j < 3; ++j) {
        omega[j] = -Q * ((anomaly + 1. / gamma) * field->cB[j]
                         - anomaly * gamma / (gamma + 1.) * beta_dot_cB * beta[j]
                         - (anomaly + 1. / (gamma + 1.)) * beta_x_E[j]);
        if (!isfinite(omega[j])) return RF_MODEL_NONFINITE;
    }
    return RF_MODEL_OK;
}
#endif  // !XTRACK_TPSA_TRACK

#endif
