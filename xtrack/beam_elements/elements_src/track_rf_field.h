// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2026.                 //
// ######################################### //
#ifndef XTRACK_TRACK_RF_FIELD_H
#define XTRACK_TRACK_RF_FIELD_H

// The RF field of the RF cavity models, as a potential, and what every
// model shares: its calibration, the scalar operations of ordinary and TPSA
// tracking, and the fields and rotation that turn the spin.
//
// Coordinates are q = (X, Y, T, Px, Py, E): lengths scaled by k = omega / c,
// momenta by m c and the energy by m c^2. T and E are a conjugate pair with a
// negative sign. Z = k z runs along the element, from -half_span to half_span.
//
// The field is two waves over the element, travelling forward and backward at
// the cells' wave number k_z = carrier k: on axis, in the temporal gauge,
//     E_z = forward cos(T - carrier Z) + backward cos(T + carrier Z + counter_phase)
// in units of m c^2 k per unit charge, with T the phase. Or it is a sum of space
// harmonics, E_z = Re[forward sum_m c_m e^(i (kappa_m Z - T))], kappa_m = k_m / k.
#include <math.h>
#include <stdint.h>
#include "xtrack/headers/track.h"
#include "xtrack/headers/constants.h"

enum RFStatus {
    RF_MODEL_OK = 1,
    // The state (possibly a trial iterate) cannot support forward longitudinal momentum.
    RF_MODEL_DOMAIN = -1,
    RF_MODEL_ITERATIONS = -2,
    RF_MODEL_NONFINITE = -3,
    RF_MODEL_ARGUMENT = -4,
    // The particle radiated all its energy; its state is set.
    RF_MODEL_LOST = -5
};

enum RFModel {
    // A thin slice of an RF model, which has none: its particles are lost.
    RF_MODEL_THIN_SLICE = -10,
    RF_MODEL_PHASE_RESOLVED = 10,
    RF_MODEL_PHASE_AVERAGED = 11,
    RF_MODEL_PARAXIAL = 12,
    RF_MODEL_FROZEN = 13
};

// Integrators, as indexed in beam_elements/_common.py.
#define RF_INTEGRATOR_YOSHIDA6 2
#define RF_INTEGRATOR_YOSHIDA4 4
#define RF_INTEGRATOR_YOSHIDA8 5

// The radial series keep E_z to r^radial_order: M = radial_order / 2 terms in
// r^2, from the profile's jets 0 to 2M, and 2M + 1 for the fields.
#define RF_MODEL_MAX_RADIAL_ORDER 8
#define RF_MODEL_JETS (RF_MODEL_MAX_RADIAL_ORDER + 2)
// A field table holds jets 0 to TABLE_JETS - 1: each interpolated jet takes the
// next two as its derivatives.
#define RF_MODEL_TABLE_JETS (RF_MODEL_JETS + 2)
#define RF_MODEL_TABLE_ROW (2 * RF_MODEL_TABLE_JETS)

typedef struct {
    // omega = c k is the clock's scale. Without RF, k = 1/m is only a unit.
    xt_float_or_tpsa k, omega, half_span, length;
    xt_float_or_tpsa forward, backward, carrier, counter_phase, clock_origin;
    // Space harmonics, 0 for the two waves: wave numbers k_m [1/m] and amplitudes
    // c_m = (re_m + i im_m) / harmonic_scale, and optionally their table, rows
    // of the normalized jets in metres from table_z0 [m] in steps table_dz.
    int64_t num_harmonics, table_points;
    GPUGLMEM const double *harmonic_wave_number, *harmonic_re, *harmonic_im, *table;
    double harmonic_scale, table_z0, table_dz;
    // -1 for an element traversed from its exit, its calibrated profile read as
    // P(-Z): each harmonic's wave number and the table's Z are multiplied by it.
    double mirror;
    int64_t radial_order;
    // Coordinates frozen by a Line analysis, frozen in every stage so that the
    // implicit solves see the constrained flow.
    int freeze_energy, freeze_zeta, freeze_x, freeze_px, freeze_y, freeze_py;
    double reference_beta;
    // Static fields: magnetic_scale = p0 / (q0 m c) turns the reference's solenoid
    // strength ks [1/m] and integrated multipoles knl, ksl [m^-n], to `order` (-1
    // without), into fields.
    xt_float_or_tpsa magnetic_scale, ks;
    int64_t order;
    GPUGLMEM const double *knl, *ksl;
    // 1 + delta_taper on the multipoles under radiation, as in the magnets; else 1.
    double multipole_scale;
} RFSource;

GPUFUN
double track_rf_magnet_coefficient(const RFSource* source, int64_t index, int skew) {
    GPUGLMEM const double* values = skew ? source->ksl : source->knl;
    return values ? source->multipole_scale * values[index] : 0.;
}

typedef struct {
    // Potential (A_x, A_y, A_z, phi) and its derivatives along (X, Y, T).
    xt_float_or_tpsa a[4];
    xt_float_or_tpsa d[4][3];
} RFPotential;

// Scalar operations shared by ordinary and TPSA tracking.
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
    // Well defined for a constant infinity too: subtracting the constant part
    // would turn it into NaN instead of testing for a Taylor dependence.
    return mad_tpsa_isval(value.ptr());
#else
    return 1;
#endif
}

// The constant part keeps the scalar solver's scale; each Taylor coefficient
// uses its own scale so a large high-order coefficient cannot mask a small one.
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

// TPSA has exp and log but not expm1 and log1p: their derivatives, with the
// accurate constant part.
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

// The source of a cavity, scaled so that `voltage` is the crest energy gain at
// the fixed speed calibration_beta, as hardware is rated: the amplitude does not
// follow each particle's speed. `wave_number` is the cells' spatial wave number
// [1/m]; `q0` the reference charge, whose sign sets the crest's phase so that
// either sign gains `voltage` on crest, as in track_rf.h.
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

// The source of space harmonics, calibrated as track_rf_field_prepare: the crest
// gain phasor at calibration_beta is sum_m conj(c_m) 2H sinc((1/beta - kappa_m) H).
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
        const double re_m = re[m] / scale, im_m = im[m] / scale;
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

// Jets 0 to orders - 1 of the harmonics' profile in Z from the table, by quintic
// Hermite interpolation of each jet with the next two as its derivatives: each
// row holds the real, then the imaginary, parts of jets 0 to TABLE_JETS - 1 of
// the unit-amplitude field in metres. Returns 0 where the table does not apply.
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

// Jets 0 to orders - 1 of the on-axis profile in Z, as real and imaginary parts
// of P(Z) e^{-iT}'s amplitude: forward e^{i carrier Z} + backward
// e^{-i (carrier Z + counter_phase)}, or the harmonics' forward sum_m c_m
// e^{i kappa_m Z}; each derivative turns a wave by i times its wave number.
GPUFUN
void track_rf_field_profile_direct(
    xt_float_or_tpsa_arg z,
    const RFSource* source,
    xt_float_or_tpsa* real,
    xt_float_or_tpsa* imag,
    int orders
) {
    if (source->num_harmonics > 0) {
        for (int j = 0; j < orders; ++j) real[j] = imag[j] = 0.;
        for (int64_t m = 0; m < source->num_harmonics; ++m) {
            const xt_float_or_tpsa kappa =
                source->mirror * source->harmonic_wave_number[m] / source->k;
            const xt_float_or_tpsa c = cos(kappa * z), s = sin(kappa * z);
            const double re = source->harmonic_re[m] / source->harmonic_scale;
            const double im = source->harmonic_im[m] / source->harmonic_scale;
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
    const xt_float_or_tpsa phases[2] = {source->carrier * z,
                                        -source->carrier * z - source->counter_phase};
    const xt_float_or_tpsa strengths[2] = {source->forward, source->backward};
    for (int j = 0; j < orders; ++j) real[j] = imag[j] = 0.;
    for (int wave = 0; wave < 2; ++wave) {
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

// The RF potential in the temporal gauge, to radial_order / 2 terms in r^2, and
// its first derivatives. From Maxwell's equations, with P_n = (1 + d_Z^2)^n of
// the on-axis profile: A_z = -sum_{n<=M} (-1/4)^n / n!^2 r^2n P_n and
// A_perp = r_perp sum_{n<M} (-1/4)^n / (2 n! (n+1)!) r^2n P_n'.
GPUFUN
void track_rf_field_potential(
    const xt_float_or_tpsa q[6],
    xt_float_or_tpsa_arg z,
    const RFSource* source,
    RFPotential* potential
) {
    const int num_terms = (int)(source->radial_order / 2);
    const int num_jets = 2 * num_terms + 1;
    xt_float_or_tpsa real[RF_MODEL_JETS], imag[RF_MODEL_JETS];
    xt_float_or_tpsa profile_sin[RF_MODEL_JETS], profile_cos[RF_MODEL_JETS];
    track_rf_field_profile(z, source, real, imag, num_jets);
    const xt_float_or_tpsa sine = sin(q[2]), cosine = cos(q[2]);
    for (int j = 0; j < num_jets; ++j) {
        profile_sin[j] = real[j] * sine - imag[j] * cosine;
        profile_cos[j] = real[j] * cosine + imag[j] * sine;
    }

    const xt_float_or_tpsa x = q[0], y = q[1], r2 = x * x + y * y;
    xt_float_or_tpsa axial = 0., axial_d_time = 0., axial_d_r2 = 0.;
    xt_float_or_tpsa radial = 0., radial_d_time = 0., radial_d_r2 = 0.;
    xt_float_or_tpsa r2_power = 1., r2_power_d_r2 = 0.;   // r2^n and n r2^(n-1)
    double axial_coefficient = 1.;                       // (-1/4)^n / n!^2
    double radial_coefficient = .5;                      // (-1/4)^n / (2 n! (n+1)!)
    for (int n = 0; n <= num_terms; ++n) {
        axial += axial_coefficient * r2_power * profile_sin[0];
        axial_d_time += axial_coefficient * r2_power * profile_cos[0];
        axial_d_r2 += axial_coefficient * r2_power_d_r2 * profile_sin[0];
        if (n < num_terms) {
            radial += radial_coefficient * r2_power * profile_sin[1];
            radial_d_time += radial_coefficient * r2_power * profile_cos[1];
            radial_d_r2 += radial_coefficient * r2_power_d_r2 * profile_sin[1];
        }
        // The jets become those of P_(n+1), in place.
        for (int j = 0; j + 2 < num_jets - 2 * n; ++j) {
            profile_sin[j] += profile_sin[j + 2];
            profile_cos[j] += profile_cos[j + 2];
        }
        r2_power_d_r2 = (double)(n + 1) * r2_power;
        r2_power = r2_power * r2;
        axial_coefficient *= -.25 / ((n + 1.) * (n + 1.));
        radial_coefficient *= -.25 / ((n + 1.) * (n + 2.));
    }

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

// The uniform solenoid, in the symmetric gauge A = B_z (-y, x) / 2, and multipoles,
// as A_z, added to the potential in the scaled units. knl[1] > 0 focuses in x for
// the reference charge; the particle's charge multiplies the whole potential in
// the Hamiltonian.
GPUFUN
void track_rf_magnet_potential(
    const xt_float_or_tpsa q[6],
    const RFSource* source,
    RFPotential* potential
) {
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

// What a particle carries through the models besides its orbit: its spin, NULL
// when it is not tracked, and its anomalous magnetic moment; its radiation
// (track_rf_radiation.h), radiation_flag 0 when it does not radiate, and the
// element's record of photons, NULL without.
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
void track_rf_spin_rotate(double spin[3], double ax, double ay, double az) {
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

// The Thomas-BMT rotations of the compact factors of the reduced models, from
// the constant parts of their kicks. A transverse kick (dpx, dpy) at energy E:
// kind 0 an edge (radial electric field), kind 1 the ponderomotive kick, kind 2
// a static magnetic field across the motion.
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
// The fields that turn the spin, per unit charge in the scaled units, with their
// derivatives along T, X, Y and Z (rows).
typedef struct {
    double E[3], B[3], dE[4][3], dB[4][3];
} RFSpinField;

GPUFUN
void track_rf_cross(const double a[3], const double b[3], double c[3]) {
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}

// Jets of the on-axis field e^{iT} conj(P^(n)) as C + i S.
// The field continues past the faces as the orbit's profile does: a
// composition's substeps reach beyond them, and the faces act at the planes.
GPUFUN
int track_rf_spin_profile(
    double T,
    double z,
    const RFSource* source,
    int jets,
    double S[],
    double C[]
) {
    if (source->num_harmonics > 0) {
        double re[RF_MODEL_JETS], im[RF_MODEL_JETS];
        track_rf_field_profile(z, source, re, im, jets);
        for (int n = 0; n < jets; ++n) {
            C[n] = cos(T) * re[n] + sin(T) * im[n];
            S[n] = sin(T) * re[n] - cos(T) * im[n];
            if (!isfinite(S[n]) || !isfinite(C[n])) return RF_MODEL_NONFINITE;
        }
        return RF_MODEL_OK;
    }
    const double nu = xt_float_or_tpsa_const_part(source->carrier);
    const double amplitude[2] = {xt_float_or_tpsa_const_part(source->forward),
                                 xt_float_or_tpsa_const_part(source->backward)};
    const double counter_phase = xt_float_or_tpsa_const_part(source->counter_phase);
    double sine[2], cosine[2];
    for (int wave = 0; wave < 2; ++wave) {
        const double w = wave ? nu : -nu, spatial = w * z + (wave ? counter_phase : 0.);
        sine[wave] = sin(T + spatial);
        cosine[wave] = cos(T + spatial);
    }
    for (int n = 0; n < jets; ++n) {
        S[n] = C[n] = 0.;
        // d^n/dZ^n of each wave turns it by (i w)^n: a power and a quarter turn.
        for (int wave = 0; wave < 2; ++wave) {
            const double w = wave ? nu : -nu, factor = amplitude[wave] * pow(w, n);
            const int quadrant = n % 4;
            const double s = quadrant == 0 ? sine[wave] : quadrant == 1 ? cosine[wave]
                           : quadrant == 2 ? -sine[wave] : -cosine[wave];
            const double c = quadrant == 0 ? cosine[wave] : quadrant == 1 ? -sine[wave]
                           : quadrant == 2 ? -cosine[wave] : sine[wave];
            S[n] += factor * s;
            C[n] += factor * c;
        }
        if (!isfinite(S[n]) || !isfinite(C[n])) return RF_MODEL_NONFINITE;
    }
    return RF_MODEL_OK;
}

// The radial sums of the fields from jets 0 to 2M of a profile F, with
// P_n = (1 + d_Z^2)^n F: E_z's sum_{n<=M} (-1/4)^n / n!^2 r^2n P_n, then
// sum_{n<M} (-1/4)^n / (2 n! (n+1)!) r^2n of P_n and of P_n', each followed by
// its derivative along r^2.
GPUFUN
void track_rf_spin_series(const double F[], int M, double r2, double sums[6]) {
    double P[RF_MODEL_JETS];
    for (int j = 0; j <= 2 * M; ++j) P[j] = F[j];
    for (int i = 0; i < 6; ++i) sums[i] = 0.;
    double r2_power = 1., r2_power_d_r2 = 0.;
    double axial_coefficient = 1., radial_coefficient = .5;
    for (int n = 0; n <= M; ++n) {
        sums[0] += axial_coefficient * r2_power * P[0];
        sums[1] += axial_coefficient * r2_power_d_r2 * P[0];
        if (n < M) {
            sums[2] += radial_coefficient * r2_power * P[0];
            sums[3] += radial_coefficient * r2_power_d_r2 * P[0];
            sums[4] += radial_coefficient * r2_power * P[1];
            sums[5] += radial_coefficient * r2_power_d_r2 * P[1];
        }
        for (int j = 0; j + 2 <= 2 * (M - n); ++j) P[j] += P[j + 2];
        r2_power_d_r2 = (double)(n + 1) * r2_power;
        r2_power *= r2;
        axial_coefficient *= -.25 / ((n + 1.) * (n + 1.));
        radial_coefficient *= -.25 / ((n + 1.) * (n + 2.));
    }
}

// The RF fields and their derivatives at q, to the source's radial order.
GPUFUN
int track_rf_spin_fields(
    const double q[6],
    double z,
    const RFSource* source,
    RFSpinField* field
) {
    const int M = (int)(source->radial_order / 2);
    double S[RF_MODEL_JETS], C[RF_MODEL_JETS];
    const int status = track_rf_spin_profile(q[2], z, source, 2 * M + 2, S, C);
    if (status != RF_MODEL_OK) return status;
    const double x = q[0], y = q[1], r2 = x * x + y * y;
    double sine[6], cosine[6];
    track_rf_spin_series(S, M, r2, sine);
    track_rf_spin_series(C, M, r2, cosine);
    const double K = cosine[4], L = sine[2];
    field->E[0] = -x * K;
    field->E[1] = -y * K;
    field->E[2] = cosine[0];
    field->B[0] = y * L;
    field->B[1] = -x * L;
    field->B[2] = 0.;
    for (int axis = 0; axis < 4; ++axis) {
        const double dx = axis == 1, dy = axis == 2, dr = 2. * (x * dx + y * dy);
        double ds[RF_MODEL_JETS] = {0.}, dc[RF_MODEL_JETS] = {0.};
        for (int j = 0; j <= 2 * M; ++j) {
            if (axis == 0) {   // along T
                ds[j] = C[j];
                dc[j] = -S[j];
            }
            if (axis == 3) {   // along Z
                ds[j] = S[j + 1];
                dc[j] = C[j + 1];
            }
        }
        double dsine[6], dcosine[6];
        track_rf_spin_series(ds, M, r2, dsine);
        track_rf_spin_series(dc, M, r2, dcosine);
        const double dK = dr * cosine[5] + dcosine[4], dL = dr * sine[3] + dsine[2];
        field->dE[axis][0] = -dx * K - x * dK;
        field->dE[axis][1] = -dy * K - y * dK;
        field->dE[axis][2] = dr * cosine[1] + dcosine[0];
        field->dB[axis][0] = dy * L + y * dL;
        field->dB[axis][1] = -dx * L - x * dL;
        field->dB[axis][2] = 0.;
    }
    // The static fields, the curl of the orbit's static potential: the solenoid's
    // B_z, and B_y + i B_x = c sum (kn + i sn) w^n / n! with w = (X + iY) / k, whose X
    // and Y derivatives are F'/k and i F'/k.
    field->B[2] += source->magnetic_scale * source->ks / source->k;
    if (source->order >= 0) {
        const double k = source->k, c = source->magnetic_scale / (source->length * k);
        const double wx = x / k, wy = y / k;
        double re = 1., im = 0., by = 0., bx = 0., dby = 0., dbx = 0.;
        for (int64_t n = 0; n <= source->order; ++n) {
            const double kn = track_rf_magnet_coefficient(source, n, 0);
            const double sn = track_rf_magnet_coefficient(source, n, 1);
            by += c * (kn * re - sn * im);
            bx += c * (kn * im + sn * re);
            if (n < source->order) {
                const double kn1 = track_rf_magnet_coefficient(source, n + 1, 0);
                const double sn1 = track_rf_magnet_coefficient(source, n + 1, 1);
                dby += c * (kn1 * re - sn1 * im) / k;
                dbx += c * (kn1 * im + sn1 * re) / k;
            }
            const double next = (re * wx - im * wy) / (n + 1.);
            im = (re * wy + im * wx) / (n + 1.);
            re = next;
        }
        field->B[0] += bx;
        field->B[1] += by;
        field->dB[1][0] += dbx;
        field->dB[1][1] += dby;
        field->dB[2][0] += dby;
        field->dB[2][1] -= dbx;
    }
    for (int j = 0; j < 3; ++j) {
        if (!isfinite(field->E[j]) || !isfinite(field->B[j])) return RF_MODEL_NONFINITE;
        for (int axis = 0; axis < 4; ++axis)
            if (!isfinite(field->dE[axis][j]) || !isfinite(field->dB[axis][j]))
                return RF_MODEL_NONFINITE;
    }
    return RF_MODEL_OK;
}

// Thomas-BMT precession rate at kinetic momentum u, per unit time in the scaled
// units: omega = -Q [(a + 1/gamma) B - a gamma / (gamma + 1) (beta.B) beta
// - (a + 1 / (gamma + 1)) beta x E].
GPUFUN
int track_rf_spin_precession(
    const double u[3],
    double Q,
    double anomaly,
    const RFSpinField* field,
    double omega[3]
) {
    const double gamma = sqrt(1. + u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    if (!(u[2] > 0.) || !isfinite(gamma)) return RF_MODEL_DOMAIN;
    double beta[3], beta_x_E[3], beta_B = 0.;
    for (int j = 0; j < 3; ++j) {
        beta[j] = u[j] / gamma;
        beta_B += beta[j] * field->B[j];
    }
    track_rf_cross(beta, field->E, beta_x_E);
    for (int j = 0; j < 3; ++j) {
        omega[j] = -Q * ((anomaly + 1. / gamma) * field->B[j]
                         - anomaly * gamma / (gamma + 1.) * beta_B * beta[j]
                         - (anomaly + 1. / (gamma + 1.)) * beta_x_E[j]);
        if (!isfinite(omega[j])) return RF_MODEL_NONFINITE;
    }
    return RF_MODEL_OK;
}
#endif  // !XTRACK_TPSA_TRACK

#endif
