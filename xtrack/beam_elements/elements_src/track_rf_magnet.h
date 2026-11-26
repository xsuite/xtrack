// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2026.                 //
// ######################################### //
#ifndef XTRACK_TRACK_RF_MAGNET_H
#define XTRACK_TRACK_RF_MAGNET_H

// The overlapped magnet's fields in the reduced models: an exact solenoid
// helix, or else the normal quadrupole's split quadratic flow and kinematic
// remainder, and the other multipoles as thin kicks.
// State: (x [m], y [m], d = c t - s / beta0 [m], Px / (m c), Py / (m c), E / (m c^2)),
// the momenta canonical in the solenoid's symmetric gauge.
#include "xtrack/beam_elements/elements_src/track_rf_field.h"

// C(u) = cos(sqrt(u)) and S(u) = sin(sqrt(u)) / sqrt(u), entire in u: a negative u
// gives the hyperbolic functions, and a zero gradient needs no special case.
GPUFUN
void track_rf_magnet_cs(xt_float_or_tpsa_arg u, xt_float_or_tpsa* cosine,
                        xt_float_or_tpsa* sinc) {
#ifdef XTRACK_TPSA_TRACK
    const auto pair = mad::sincosq(u);
    *sinc = pair.first;
    *cosine = pair.second;
#else
    if (u > 0.) {
        const double root = sqrt(u);
        *cosine = cos(root);
        *sinc = sin(root) / root;
    }
    else if (u < 0.) {
        const double root = sqrt(-u);
        *cosine = cosh(root);
        *sinc = sinh(root) / root;
    }
    else {
        *cosine = 1.;
        *sinc = 1.;
    }
#endif
}

// The momentum and its longitudinal part.
GPUFUN
int track_rf_magnet_shell(const xt_float_or_tpsa state[6], xt_float_or_tpsa_arg solenoid,
                          xt_float_or_tpsa* momentum, xt_float_or_tpsa* longitudinal) {
    if (!track_rf_vector_finite(state, 6)) return RF_MODEL_NONFINITE;
    const xt_float_or_tpsa p2 = (state[5] - 1.) * (state[5] + 1.);
    const xt_float_or_tpsa px = state[3] + .5 * solenoid * state[1];
    const xt_float_or_tpsa py = state[4] - .5 * solenoid * state[0];
    const xt_float_or_tpsa square = p2 - px * px - py * py;
    if (!track_rf_scalar_finite(square)) return RF_MODEL_NONFINITE;
    if (xt_float_or_tpsa_const_part(state[5]) <= 1. || xt_float_or_tpsa_const_part(square) <= 0.)
        return RF_MODEL_DOMAIN;
    *momentum = sqrt(p2);
    *longitudinal = sqrt(square);
    return RF_MODEL_OK;
}

GPUFUN
int track_rf_magnet_drift(xt_float_or_tpsa state[6], xt_float_or_tpsa_arg distance,
                          xt_float_or_tpsa_arg beta0, int freeze_zeta) {
    xt_float_or_tpsa p, ps;
    const int status = track_rf_magnet_shell(state, 0., &p, &ps);
    if (status != RF_MODEL_OK) return status;
    state[0] += distance * state[3] / ps;
    state[1] += distance * state[4] / ps;
    if (!freeze_zeta) state[2] += distance * (state[5] / ps - 1. / beta0);
    return RF_MODEL_OK;
}

// The exact helix in A = S (-y, x) / 2, S = Q B_z / (m c) [1/m], between two
// planes inside the uniform field.
GPUFUN
int track_rf_magnet_solenoid(xt_float_or_tpsa state[6], xt_float_or_tpsa_arg distance,
                             xt_float_or_tpsa_arg beta0, xt_float_or_tpsa_arg solenoid,
                             int freeze_zeta) {
    const xt_float_or_tpsa px = state[3] + .5 * solenoid * state[1];
    const xt_float_or_tpsa py = state[4] - .5 * solenoid * state[0];
    xt_float_or_tpsa p, ps;
    const int status = track_rf_magnet_shell(state, solenoid, &p, &ps);
    if (status != RF_MODEL_OK) return status;
    const xt_float_or_tpsa angle = solenoid * distance / ps;
    const xt_float_or_tpsa sine = sin(angle), cosine = cos(angle), sinc = track_rf_sinc(angle);
    const xt_float_or_tpsa half_sinc = track_rf_sinc(.5 * angle);
    const xt_float_or_tpsa half = .5 * angle * half_sinc * half_sinc;
    const xt_float_or_tpsa linear = distance / ps;
    state[0] += linear * (sinc * px + half * py);
    state[1] += linear * (-half * px + sinc * py);
    state[3] = cosine * px + sine * py - .5 * solenoid * state[1];
    state[4] = -sine * px + cosine * py + .5 * solenoid * state[0];
    if (!freeze_zeta) state[2] += distance * (state[5] / ps - 1. / beta0);
    return track_rf_vector_finite(state, 6) ? RF_MODEL_OK : RF_MODEL_NONFINITE;
}

// The exact flow of -p + P_perp^2 / (2 p) + g (x^2 - y^2) / 2, with its energy
// derivative: the path-length terms integrate P_x(s)^2 and P_y(s)^2.
GPUFUN
int track_rf_magnet_quadratic(xt_float_or_tpsa state[6], xt_float_or_tpsa_arg distance,
                              xt_float_or_tpsa_arg beta0, xt_float_or_tpsa_arg gradient,
                              int freeze_zeta) {
    xt_float_or_tpsa p, ps;
    const int status = track_rf_magnet_shell(state, 0., &p, &ps);
    if (status != RF_MODEL_OK) return status;
    const xt_float_or_tpsa u = gradient * distance * distance / p;
    xt_float_or_tpsa Cx, Sx, Cy, Sy, C4x, S4x, C4y, S4y;
    track_rf_magnet_cs(u, &Cx, &Sx);
    track_rf_magnet_cs(-u, &Cy, &Sy);
    track_rf_magnet_cs(4. * u, &C4x, &S4x);
    track_rf_magnet_cs(-4. * u, &C4y, &S4y);
    const xt_float_or_tpsa x = state[0], y = state[1], px = state[3], py = state[4];
    const xt_float_or_tpsa integral_x =
        distance * .5 * (px * px * (1. + S4x) + p * gradient * x * x * (1. - S4x))
        - p * x * px * u * Sx * Sx;
    const xt_float_or_tpsa integral_y =
        distance * .5 * (py * py * (1. + S4y) - p * gradient * y * y * (1. - S4y))
        + p * y * py * u * Sy * Sy;
    state[0] = Cx * x + distance / p * Sx * px;
    state[1] = Cy * y + distance / p * Sy * py;
    state[3] = -gradient * distance * Sx * x + Cx * px;
    state[4] = gradient * distance * Sy * y + Cy * py;
    if (!freeze_zeta)
        state[2] += distance * (state[5] / p - 1. / beta0)
                    + state[5] * (integral_x + integral_y) / (2. * p * p * p);
    return track_rf_magnet_shell(state, 0., &p, &ps);
}

// The exact shear of -sqrt(p^2 - P_perp^2) + p - P_perp^2 / (2 p), the drift's
// remainder beyond the paraxial term.
GPUFUN
int track_rf_magnet_remainder(xt_float_or_tpsa state[6], xt_float_or_tpsa_arg distance,
                              int freeze_zeta) {
    xt_float_or_tpsa p, ps;
    const int status = track_rf_magnet_shell(state, 0., &p, &ps);
    if (status != RF_MODEL_OK) return status;
    const xt_float_or_tpsa angle2 = (state[3] * state[3] + state[4] * state[4]) / (p * p);
    const xt_float_or_tpsa root = ps / p;
    const xt_float_or_tpsa defect = angle2 / (root * (1. + root));
    state[0] += distance * state[3] * defect / p;
    state[1] += distance * state[4] * defect / p;
    if (!freeze_zeta) state[2] += distance * state[5] / p * (defect - angle2 * .5);
    return RF_MODEL_OK;
}

// The normal quadrupole's body, split as R/2, Q, R, ..., Q, R/2: the remainder
// shear R and the quadratic flow Q, one step per 0.2 of g s^2 / p. The spin
// turns from the momentum's change.
GPUFUN
int track_rf_magnet_quadrupole(xt_float_or_tpsa state[6], xt_float_or_tpsa_arg distance,
                               xt_float_or_tpsa_arg beta0, xt_float_or_tpsa_arg gradient,
                               xt_float_or_tpsa_arg reference_momentum, int freeze_zeta,
                               const RFEffects* effects) {
    const double px0 = xt_float_or_tpsa_const_part(state[3]);
    const double py0 = xt_float_or_tpsa_const_part(state[4]);
    const int64_t count = 1 + (int64_t)(fabs(xt_float_or_tpsa_const_part(
                                            gradient * distance * distance / reference_momentum))
                                        / .2);
    const xt_float_or_tpsa step = distance / count;
    int status = track_rf_magnet_remainder(state, step * .5, freeze_zeta);
    for (int64_t i = 0; i < count && status == RF_MODEL_OK; ++i) {
        status = track_rf_magnet_quadratic(state, step, beta0, gradient, freeze_zeta);
        xt_float_or_tpsa remainder = step;
        if (i == count - 1) remainder = step * .5;
        if (status == RF_MODEL_OK)
            status = track_rf_magnet_remainder(state, remainder, freeze_zeta);
    }
    if (status == RF_MODEL_OK)
        track_rf_spin_kick(effects, xt_float_or_tpsa_const_part(state[3]) - px0,
                           xt_float_or_tpsa_const_part(state[4]) - py0,
                           xt_float_or_tpsa_const_part(state[5]), 2);
    return status;
}

// The body of the static fields: the exact solenoid helix (`solenoid` [1/m]),
// or else the split normal quadrupole (`gradient` [1/m^2]), or else a drift.
// The solenoid turns the spin from the kinetic momenta before and after.
GPUFUN
int track_rf_magnet_body(xt_float_or_tpsa state[6], xt_float_or_tpsa_arg distance,
                         xt_float_or_tpsa_arg beta0, xt_float_or_tpsa_arg solenoid,
                         xt_float_or_tpsa_arg gradient, xt_float_or_tpsa_arg reference_momentum,
                         int freeze_zeta, const RFEffects* effects) {
    if (!xt_float_or_tpsa_is_zero(solenoid)) {
        const double px0 = xt_float_or_tpsa_const_part(state[3] + .5 * solenoid * state[1]);
        const double py0 = xt_float_or_tpsa_const_part(state[4] - .5 * solenoid * state[0]);
        const int status = track_rf_magnet_solenoid(state, distance, beta0, solenoid,
                                                    freeze_zeta);
        if (status == RF_MODEL_OK)
            track_rf_spin_solenoid(
                effects, xt_float_or_tpsa_const_part(solenoid),
                xt_float_or_tpsa_const_part(distance), px0, py0,
                xt_float_or_tpsa_const_part(state[3] + .5 * solenoid * state[1]),
                xt_float_or_tpsa_const_part(state[4] - .5 * solenoid * state[0]),
                xt_float_or_tpsa_const_part(state[5]));
        return status;
    }
    if (xt_float_or_tpsa_is_zero(gradient))
        return track_rf_magnet_drift(state, distance, beta0, freeze_zeta);
    return track_rf_magnet_quadrupole(state, distance, beta0, gradient, reference_momentum,
                                      freeze_zeta, effects);
}

// The thin kick of the static multipoles over `length` metres at (x, y) in metres,
// with its spin turn; the normal quadrupole is left out when tracked in the body.
GPUFUN
void track_rf_magnet_multipole_kick(xt_float_or_tpsa_arg x, xt_float_or_tpsa_arg y,
                                    xt_float_or_tpsa* px, xt_float_or_tpsa* py,
                                    const RFSource* source, xt_float_or_tpsa_arg Q,
                                    xt_float_or_tpsa_arg length, int quadrupole_body,
                                    const RFEffects* effects, double energy) {
    xt_float_or_tpsa real = 1., imag = 0., dx = 0., dy = 0.;
    const xt_float_or_tpsa factor = source->magnetic_scale / source->length;
    int present = 0;
    for (int64_t n = 0; n <= source->order; ++n) {
        xt_float_or_tpsa normal = 0.;
        if (n != 1 || !quadrupole_body) normal = track_rf_magnet_coefficient(source, n, 0);
        const xt_float_or_tpsa skew = track_rf_magnet_coefficient(source, n, 1);
        present |= !xt_float_or_tpsa_is_zero(normal) || !xt_float_or_tpsa_is_zero(skew);
        dx -= factor * (normal * real - skew * imag);
        dy += factor * (normal * imag + skew * real);
        const xt_float_or_tpsa next_real = (real * x - imag * y) / (n + 1.);
        imag = (real * y + imag * x) / (n + 1.);
        real = next_real;
    }
    if (!present) return;
    *px += Q * length * dx;
    *py += Q * length * dy;
    track_rf_spin_kick(effects, xt_float_or_tpsa_const_part(Q * length * dx),
                       xt_float_or_tpsa_const_part(Q * length * dy), energy, 2);
}

#endif  // XTRACK_TRACK_RF_MAGNET_H
