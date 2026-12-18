// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2026.                 //
// ######################################### //
#ifndef XTRACK_TRACK_RF_PHASE_AVERAGED_H
#define XTRACK_TRACK_RF_PHASE_AVERAGED_H

// Average the fast counter-wave quiver to obtain secular radial focusing.
// The reduction assumes weak quiver and little transverse evolution per seen
// counter-wave period. The forward radial term and both gains retain their phase.
#include "xtrack/beam_elements/elements_src/track_rf_field.h"
#include "xtrack/beam_elements/elements_src/track_rf_magnet.h"
#include "xtrack/beam_elements/elements_src/track_rf_radiation.h"

#define RF_PHASE_AVERAGED_MIDPOINT_ITERATIONS 60
#define RF_PHASE_AVERAGED_MIDPOINT_TOLERANCE 1e-15

GPUFUN
int track_rf_phase_averaged_drift(xt_float_or_tpsa q[6], xt_float_or_tpsa_arg length,
                                  int freeze_zeta) {
    const xt_float_or_tpsa square = q[5] * q[5] - 1. - q[3] * q[3] - q[4] * q[4];
    if (xt_float_or_tpsa_const_part(square) <= 0.) return RF_MODEL_DOMAIN;
    const xt_float_or_tpsa pz = sqrt(square);
    q[0] += length * q[3] / pz;
    q[1] += length * q[4] / pz;
    if (!freeze_zeta) q[2] += length * q[5] / pz;
    return RF_MODEL_OK;
}

// Static body in metres with a clock relative to the reference.
typedef struct {
    xt_float_or_tpsa solenoid, gradient, reference_momentum;
} RFAveragedMagnet;

GPUFUN
int track_rf_phase_averaged_magnet_body(xt_float_or_tpsa q[6], xt_float_or_tpsa_arg length,
                                        const RFSource* source, const RFAveragedMagnet* field,
                                        const RFEffects* effects) {
    if (source->freeze_zeta) q[2] += length / source->reference_beta;
    if (xt_float_or_tpsa_is_zero(field->solenoid) && xt_float_or_tpsa_is_zero(field->gradient))
        return track_rf_phase_averaged_drift(q, length, source->freeze_zeta);
    const xt_float_or_tpsa k = source->k;
    xt_float_or_tpsa state[6] = {q[0] / k, q[1] / k, 0., q[3], q[4], q[5]};
    const int status = track_rf_magnet_body(state, length / k, source->reference_beta,
                                            field->solenoid, field->gradient,
                                            field->reference_momentum, source->freeze_zeta,
                                            effects);
    if (status != RF_MODEL_OK) return status;
    q[0] = k * state[0];
    q[1] = k * state[1];
    if (!source->freeze_zeta) q[2] += k * state[2] + length / source->reference_beta;
    q[3] = state[3];
    q[4] = state[4];
    q[5] = state[5];
    return RF_MODEL_OK;
}

// Averaged counter-wave Hamiltonian H_p = g_b^2 F(E, nu) R^2 / (16 p),
// with charge-weighted amplitude g_b, R^2 = X^2 + Y^2 and p = sqrt(E^2 - 1).
// For signed step h in Z, G = (h/2) H_p gives
// Delta P_perp = -grad_perp G and Delta T = -dG/dE.
GPUFUN
int track_rf_phase_averaged_ponderomotive(xt_float_or_tpsa q[6],
                                          xt_float_or_tpsa_arg coefficient, const RFSource* source,
                                          const RFEffects* effects) {
    const double px0 = xt_float_or_tpsa_const_part(q[3]);
    const double py0 = xt_float_or_tpsa_const_part(q[4]);
    const xt_float_or_tpsa square = (q[5] - 1.) * (q[5] + 1.);
    if (xt_float_or_tpsa_const_part(square) <= 0.) return RF_MODEL_DOMAIN;
    const xt_float_or_tpsa p = sqrt(square);
    const xt_float_or_tpsa r2 = q[0] * q[0] + q[1] * q[1];
    if (!source->freeze_zeta) q[2] += coefficient * q[5] * r2 / (p * p * p);
    q[3] -= 2. * coefficient * q[0] / p;
    q[4] -= 2. * coefficient * q[1] / p;
    track_rf_spin_kick(effects, xt_float_or_tpsa_const_part(q[3]) - px0,
                       xt_float_or_tpsa_const_part(q[4]) - py0,
                       xt_float_or_tpsa_const_part(q[5]), 1);

    // The spin impulse uses the luminal kick. The orbital correction assumes
    // longitudinal quiver, so also keep the original kick if either variable is frozen.
    const xt_float_or_tpsa nu = source->carrier;
    const xt_float_or_tpsa nu_minus_one = nu - 1.;
    if (source->freeze_zeta || source->freeze_energy || xt_float_or_tpsa_is_zero(nu_minus_one)
        || xt_float_or_tpsa_is_zero(coefficient)) return RF_MODEL_OK;

    // The slow-wave quiver gives F - 1 = 3 (nu^2 - 1)/(E + nu p)^2.
    // The clock derivative holds the structure's wavenumber ratio nu = k_z/k fixed.
    const xt_float_or_tpsa inv_p = 1. / p;
    const xt_float_or_tpsa u = q[5] * inv_p;
    const xt_float_or_tpsa inv_d = 1. / (q[5] + nu * p);
    const xt_float_or_tpsa extra = 3. * coefficient * (nu_minus_one * inv_d)
                                             * ((nu + 1.) * inv_d) * inv_p;
    q[2] += extra * (u * inv_p + 2. * (1. + nu * u) * inv_d) * r2;
    q[3] -= 2. * extra * q[0];
    q[4] -= 2. * extra * q[1];
    return RF_MODEL_OK;
}

// Implicit midpoint for a w(E) trig(T - phase):
// kind 0: edge, cos, w = E/p; kind 1: radial term, sin, w = nu E/p - 1;
// kind 2: averaging boundary, cos, w = (nu E/p + 1)/(E/p + nu).
// Positions are invariant; the transverse momenta change by c (X,Y).
GPUFUN
int track_rf_phase_averaged_midpoint(xt_float_or_tpsa q[6], xt_float_or_tpsa_arg a,
                                     xt_float_or_tpsa_arg momentum_factor,
                                     xt_float_or_tpsa_arg phase, int kind,
                                     xt_float_or_tpsa_arg nu, int freeze_energy,
                                     int freeze_zeta) {
    xt_float_or_tpsa T1 = q[2], E1 = q[5], c = 0.;
    int converged = 0;
    for (int iteration = 0; iteration < RF_PHASE_AVERAGED_MIDPOINT_ITERATIONS; ++iteration) {
        const xt_float_or_tpsa Tm = (q[2] + T1) * .5, Em = (q[5] + E1) * .5;
        const xt_float_or_tpsa square = (Em - 1.) * (Em + 1.);
        if (xt_float_or_tpsa_const_part(square) <= 0.) return RF_MODEL_DOMAIN;
        const xt_float_or_tpsa p = sqrt(square);
        const xt_float_or_tpsa theta = Tm - phase;
        xt_float_or_tpsa dw = -1. / (p * p * p), w = Em / p, dT, dE;
        if (kind == 2) {
            dw *= (nu * nu - 1.) / ((w + nu) * (w + nu));
            w = (nu * w + 1.) / (w + nu);
        }
        if (kind != 1) {
            dT = -a * dw * cos(theta);
            dE = -a * w * sin(theta);
            c = -momentum_factor * w * cos(theta);
        }
        else {
            w = nu * w - 1.;
            dw *= nu;
            dT = -a * dw * sin(theta);
            dE = a * w * cos(theta);
            c = -momentum_factor * w * sin(theta);
        }
        if (freeze_zeta) dT = 0.;
        if (freeze_energy) dE = 0.;
        const xt_float_or_tpsa next_T = q[2] + dT, next_E = q[5] + dE;
        const double change = fmax(
            track_rf_residual(next_T - T1, next_T, 1. + fabs(xt_float_or_tpsa_const_part(q[2]))),
            track_rf_residual(next_E - E1, next_E, xt_float_or_tpsa_const_part(q[5])));
        T1 = next_T;
        E1 = next_E;
        if (change <= RF_PHASE_AVERAGED_MIDPOINT_TOLERANCE) {
            converged = 1;
            break;
        }
    }
    if (!converged) return RF_MODEL_ITERATIONS;
    q[2] = T1;
    q[5] = E1;
    q[3] += c * q[0];
    q[4] += c * q[1];
    return RF_MODEL_OK;
}

// Wave edge impulse (kind 0) or averaging boundary (kind 2).
GPUFUN
int track_rf_phase_averaged_edge(xt_float_or_tpsa q[6], xt_float_or_tpsa_arg jump,
                                 xt_float_or_tpsa_arg phase, int kind, const RFSource* source,
                                 const RFEffects* effects) {
    if (xt_float_or_tpsa_is_zero(jump)) return RF_MODEL_OK;
    const double px0 = xt_float_or_tpsa_const_part(q[3]);
    const double py0 = xt_float_or_tpsa_const_part(q[4]);
    const double energy = xt_float_or_tpsa_const_part(q[5]);
    const xt_float_or_tpsa r2 = q[0] * q[0] + q[1] * q[1];
    const int status = track_rf_phase_averaged_midpoint(
        q, jump * r2 / 4., jump / 2., phase - source->clock_origin, kind, source->carrier,
        source->freeze_energy, source->freeze_zeta);
    if (status == RF_MODEL_OK)
        track_rf_spin_kick(effects, xt_float_or_tpsa_const_part(q[3]) - px0,
                           xt_float_or_tpsa_const_part(q[4]) - py0,
                           .5 * (energy + xt_float_or_tpsa_const_part(q[5])), 0);
    return status;
}

// Open plane: E_can = E_kin + Q phi, phi = (r^2/4) d_Z e.
GPUFUN
void track_rf_reduced_open_energy(xt_float_or_tpsa q[6], xt_float_or_tpsa_arg z,
                                  xt_float_or_tpsa_arg Q, const RFSource* source, int inward) {
    if (source->freeze_energy) return;
    const xt_float_or_tpsa T = q[2] + source->clock_origin;
    const xt_float_or_tpsa forward = T - source->carrier * z;
    const xt_float_or_tpsa backward = T + source->carrier * z + source->counter_phase;
    const xt_float_or_tpsa potential =
        .25 * (q[0] * q[0] + q[1] * q[1]) * source->carrier
        * (source->forward * sin(forward) - source->backward * sin(backward));
    q[5] += (inward ? 1. : -1.) * Q * potential;
}

// Averaging boundary generator: kappa(E) (X Px + Y Py) sin(Theta - phase),
// with kappa = -jump (nu E/p + 1)/[2 p (E/p + nu)^2].
// Advance (T,E) by implicit midpoint at fixed X Px + Y Py.
GPUFUN
int track_rf_phase_averaged_tangent(xt_float_or_tpsa q[6], xt_float_or_tpsa_arg jump,
                                    xt_float_or_tpsa_arg phase, const RFSource* source) {
    if (xt_float_or_tpsa_is_zero(jump)) return RF_MODEL_OK;
    const xt_float_or_tpsa nu = source->carrier;
    const xt_float_or_tpsa P = q[0] * q[3] + q[1] * q[4];
    xt_float_or_tpsa T1 = q[2], E1 = q[5], scale = 0.;
    int converged = 0;
    for (int iteration = 0; iteration < RF_PHASE_AVERAGED_MIDPOINT_ITERATIONS; ++iteration) {
        const xt_float_or_tpsa Tm = (q[2] + T1) * .5, Em = (q[5] + E1) * .5;
        const xt_float_or_tpsa square = (Em - 1.) * (Em + 1.);
        if (xt_float_or_tpsa_const_part(square) <= 0.) return RF_MODEL_DOMAIN;
        const xt_float_or_tpsa p = sqrt(square), u = Em / p, d = u + nu;
        const xt_float_or_tpsa f = (nu * u + 1.) / (d * d);
        const xt_float_or_tpsa df = (nu * nu - nu * u - 2.) / (d * d * d);
        const xt_float_or_tpsa kappa = -.5 * jump * f / p;
        const xt_float_or_tpsa dkappa = .5 * jump * (df / (p * p * p * p) + f * u / (p * p));
        const xt_float_or_tpsa theta = Tm + source->clock_origin - phase;
        scale = kappa * sin(theta);
        xt_float_or_tpsa dT = -dkappa * sin(theta) * P, dE = kappa * cos(theta) * P;
        if (source->freeze_zeta) dT = 0.;
        if (source->freeze_energy) dE = 0.;
        const xt_float_or_tpsa next_T = q[2] + dT, next_E = q[5] + dE;
        const double change = fmax(
            track_rf_residual(next_T - T1, next_T, 1. + fabs(xt_float_or_tpsa_const_part(q[2]))),
            track_rf_residual(next_E - E1, next_E, xt_float_or_tpsa_const_part(q[5])));
        T1 = next_T;
        E1 = next_E;
        if (change <= RF_PHASE_AVERAGED_MIDPOINT_TOLERANCE) {
            converged = 1;
            break;
        }
    }
    if (!converged) return RF_MODEL_ITERATIONS;
    // Reciprocal scalings at the same midpoint preserve X Px + Y Py.
    const xt_float_or_tpsa grow = exp(scale);
    q[0] *= grow;
    q[1] *= grow;
    q[3] /= grow;
    q[4] /= grow;
    q[2] = T1;
    q[5] = E1;
    return RF_MODEL_OK;
}

// The removed counter-wave quiver supplies the averaging boundary factors.
// Apply the RF face or open-plane gauge change before entering the averaged
// chart. On exit, reverse the order and signs of these transformations.
GPUFUN
int track_rf_phase_averaged_plane(xt_float_or_tpsa q[6], xt_float_or_tpsa_arg z, int face,
                                  xt_float_or_tpsa_arg gradient, xt_float_or_tpsa_arg counter,
                                  xt_float_or_tpsa_arg Q, const RFSource* source,
                                  const RFEffects* effects, int inward) {
    const double sign = inward ? 1. : -1.;
    const xt_float_or_tpsa forward = source->carrier * z;
    const xt_float_or_tpsa backward = -(source->carrier * z + source->counter_phase);
    int status = RF_MODEL_OK;
    if (!inward) status = track_rf_phase_averaged_tangent(q, counter, backward, source);
    if (status == RF_MODEL_OK && !inward)
        status = track_rf_phase_averaged_edge(q, counter, backward, 2, source, effects);
    if (status == RF_MODEL_OK && face && inward)
        status = track_rf_phase_averaged_edge(q, gradient, forward, 0, source, effects);
    if (status == RF_MODEL_OK && face)
        status = track_rf_phase_averaged_edge(q, sign * counter, backward, 0, source, effects);
    if (status == RF_MODEL_OK && face && !inward)
        status = track_rf_phase_averaged_edge(q, -gradient, forward, 0, source, effects);
    if (status == RF_MODEL_OK && !face) track_rf_reduced_open_energy(q, z, Q, source, inward);
    // At a hard face the physical and averaging weights for the backward
    // wave differ by 1/[p (E + nu p)].
    if (status == RF_MODEL_OK && inward)
        status = track_rf_phase_averaged_edge(q, -counter, backward, 2, source, effects);
    if (status == RF_MODEL_OK && inward)
        status = track_rf_phase_averaged_tangent(q, -counter, backward, source);
    return status;
}

// Eight-point Gauss-Legendre integral of exp(i detuning Z) over the step.
// Retain the counter-wave gain even in a phase-averaged map.
GPUFUN
void track_rf_phase_averaged_wave_gain(xt_float_or_tpsa_arg h, xt_float_or_tpsa_arg z_mid,
                                       xt_float_or_tpsa_arg detuning,
                                       xt_float_or_tpsa_arg amplitude, xt_float_or_tpsa out[2]) {
    const double nodes[4] = {.1834346424956498, .5255324099163290, .7966664774136267,
                             .9602898564975363};
    const double weights[4] = {.3626837833783620, .3137066458778873, .2223810344533745,
                               .1012285362903763};
    out[0] = 0.;
    out[1] = 0.;
    for (int i = 0; i < 4; ++i) {
        for (int side = -1; side <= 1; side += 2) {
            const xt_float_or_tpsa z = z_mid + side * nodes[i] * h * .5;
            const xt_float_or_tpsa w = weights[i] * h * .5;
            out[0] += w * cos(detuning * z);
            out[1] += w * sin(detuning * z);
        }
    }
    out[0] *= amplitude;
    out[1] *= amplitude;
}

// Apply the static body, ponderomotive and forward radial half steps around
// the RF energy gain, reversing their order after it for symmetry.
// The remaining static multipole kick sits next to the gain.
GPUFUN
int track_rf_phase_averaged_step(xt_float_or_tpsa q[6], xt_float_or_tpsa_arg h,
                                 xt_float_or_tpsa_arg z_mid, xt_float_or_tpsa_arg gradient,
                                 xt_float_or_tpsa_arg counter_gradient, xt_float_or_tpsa_arg Q,
                                 const RFSource* source, const RFAveragedMagnet* field,
                                 const RFEffects* effects, double* mean_loss) {
    const int freeze_energy = source->freeze_energy, freeze_zeta = source->freeze_zeta;
    const xt_float_or_tpsa coefficient = h * counter_gradient * counter_gradient / 32.;
    const xt_float_or_tpsa phase = source->carrier * z_mid;
    const int inverse = xt_float_or_tpsa_const_part(h) < 0.;
    int status = track_rf_phase_averaged_magnet_body(q, .5 * h, source, field, effects);
    if (status == RF_MODEL_OK)
        status = track_rf_phase_averaged_ponderomotive(q, coefficient, source, effects);
    // Centre the radial kick on the energy gain to preserve symmetry.
    for (int side = 0; side < 2 && status == RF_MODEL_OK; ++side) {
        const xt_float_or_tpsa r2 = q[0] * q[0] + q[1] * q[1];
        status = track_rf_phase_averaged_midpoint(q, gradient * h * r2 / 8., gradient * h / 4.,
                                                  phase - source->clock_origin, 1, source->carrier, freeze_energy,
                                                  freeze_zeta);
        // The RF and static spin rotations do not commute: reverse their order
        // on a negative step.
        if (side == 0 && status == RF_MODEL_OK) {
            if (inverse)
                track_rf_magnet_multipole_kick(q[0] / source->k, q[1] / source->k, &q[3], &q[4],
                                               source, Q, h / source->k,
                                               !xt_float_or_tpsa_is_zero(field->gradient), effects,
                                               xt_float_or_tpsa_const_part(q[5]));
            const double px =
                xt_float_or_tpsa_const_part(q[3] + .5 * field->solenoid * q[1] / source->k);
            const double py =
                xt_float_or_tpsa_const_part(q[4] - .5 * field->solenoid * q[0] / source->k);
            const double E0 = xt_float_or_tpsa_const_part(q[5]);
            const xt_float_or_tpsa carrier_phase = q[2] + source->clock_origin - phase;
            if (!freeze_energy) {
                // Integrate both waves along T(Z) = T_mid + (Z - z_mid)/beta0.
                const xt_float_or_tpsa slip = q[2] + source->clock_origin - z_mid / source->reference_beta;
                xt_float_or_tpsa co_gain[2], counter_gain[2];
                track_rf_phase_averaged_wave_gain(h, z_mid,
                                                  1. / source->reference_beta - source->carrier,
                                                  Q * source->forward, co_gain);
                track_rf_phase_averaged_wave_gain(h, z_mid,
                                                  1. / source->reference_beta + source->carrier,
                                                  Q * source->backward, counter_gain);
                const xt_float_or_tpsa counter_phase = slip + source->counter_phase;
                q[5] += co_gain[0] * cos(slip) - co_gain[1] * sin(slip)
                        + counter_gain[0] * cos(counter_phase)
                        - counter_gain[1] * sin(counter_phase);
            }
            const double d_energy = xt_float_or_tpsa_const_part(q[5]) - E0;
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
            if (mean_loss) {
                double mid[6] = {q[0], q[1], q[2], q[3], q[4], E0 + .5 * d_energy};
                status = track_rf_radiation_interval(effects, source, Q, mid, z_mid,
                    field->solenoid, h / source->k, mean_loss);
                if (status != RF_MODEL_OK) return status;
            }
#endif
            track_rf_spin_carrier(effects,
                                  xt_float_or_tpsa_const_part(gradient * h * sin(carrier_phase)),
                                  xt_float_or_tpsa_const_part(source->carrier), E0,
                                  xt_float_or_tpsa_const_part(q[0]),
                                  xt_float_or_tpsa_const_part(q[1]), px, py, d_energy);
        }
        if (side == 0 && status == RF_MODEL_OK && !inverse)
            track_rf_magnet_multipole_kick(q[0] / source->k, q[1] / source->k, &q[3], &q[4],
                                           source, Q, h / source->k,
                                           !xt_float_or_tpsa_is_zero(field->gradient), effects,
                                           xt_float_or_tpsa_const_part(q[5]));
    }
    if (status == RF_MODEL_OK)
        status = track_rf_phase_averaged_ponderomotive(q, coefficient, source, effects);
    if (status == RF_MODEL_OK)
        status = track_rf_phase_averaged_magnet_body(q, .5 * h, source, field, effects);
    return status;
}

// Locate cells by index so the inverse crosses the same intervals.
GPUFUN
void track_rf_cell_ends(int64_t j, int64_t cells, xt_float_or_tpsa_arg z_left,
                        xt_float_or_tpsa_arg z_right, xt_float_or_tpsa* start,
                        xt_float_or_tpsa* end) {
    const xt_float_or_tpsa h = (z_right - z_left) / cells;
    *start = z_left + j * h;
    *end = z_left + (j + 1.) * h;
}

// Compose cells in the averaged chart and undo averaging at slice interfaces.
// Internal planes exchange the physical orbit without adding a fringe.
GPUFUN
int track_rf_phase_averaged_body(xt_float_or_tpsa q[6], xt_float_or_tpsa_arg z_start,
                                 xt_float_or_tpsa_arg z_end, int64_t cells, int64_t integrator,
                                 int reverse, int first_face,
                                 int last_face, xt_float_or_tpsa_arg reference_momentum,
                                 xt_float_or_tpsa_arg Q,
                                 const RFSource* source, const RFEffects* effects) {
    RFAveragedMagnet field;
    field.solenoid = Q * source->magnetic_scale * source->ks;
    field.gradient = 0.;
    if (source->order >= 1 && xt_float_or_tpsa_is_zero(field.solenoid))
        field.gradient = Q * source->magnetic_scale * track_rf_magnet_coefficient(source, 1, 0)
                         / source->length;
    field.reference_momentum = reference_momentum;
    const xt_float_or_tpsa gradient = Q * source->forward;
    const xt_float_or_tpsa counter = Q * source->backward;
    const xt_float_or_tpsa z_left = reverse ? z_end : z_start;
    const xt_float_or_tpsa z_right = reverse ? z_start : z_end;
    double weights[RF_MODEL_COMPOSITION_MAX];
    const int levels = integrator == RF_INTEGRATOR_YOSHIDA4   ? 1
                       : integrator == RF_INTEGRATOR_YOSHIDA6 ? 2
                       : integrator == RF_INTEGRATOR_YOSHIDA8 ? 3
                                                              : 0;
    const int substeps = track_rf_composition(1, levels, weights);

    int status = track_rf_phase_averaged_plane(q, z_start, first_face, gradient, counter, Q,
                                               source, effects, 1);
    for (int64_t n = 0; n < cells && status == RF_MODEL_OK; ++n) {
        const int64_t j = reverse ? cells - 1 - n : n;
        xt_float_or_tpsa start, end;
        track_rf_cell_ends(j, cells, z_left, z_right, &start, &end);
        xt_float_or_tpsa position = reverse ? end : start;
        const xt_float_or_tpsa step = reverse ? start - end : end - start;
        double* mean = NULL;
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
        const double start_xy[2] = {q[0], q[1]};
        double mean_loss[5] = {0., 0., 0., 0., 0.};
        if (effects && effects->radiation_flag > 0 && !reverse) mean = mean_loss;
#endif
        for (int m = 0; m < substeps && status == RF_MODEL_OK; ++m) {
            const xt_float_or_tpsa sub = weights[m] * step;
            status = track_rf_phase_averaged_step(q, sub, position + .5 * sub, gradient, counter,
                                                  Q, source, &field, effects, mean);
            position += sub;
        }
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
        if (status == RF_MODEL_OK && !reverse)
            status = track_rf_radiate_state(effects, q, q, start_xy, source->k, field.solenoid,
                                            source, mean);
#endif
    }
    if (status == RF_MODEL_OK)
        status = track_rf_phase_averaged_plane(q, z_end, last_face, gradient, counter, Q, source,
                                               effects, 0);
    return status;
}

#endif
