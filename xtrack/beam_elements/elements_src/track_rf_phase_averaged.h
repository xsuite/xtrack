// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2026.                 //
// ######################################### //
#ifndef XTRACK_TRACK_RF_PHASE_AVERAGED_H
#define XTRACK_TRACK_RF_PHASE_AVERAGED_H

// The phase-averaged (Sagan-type) cavity model. Each step is the symmetric
// sequence half drift, ponderomotive half-kick, synchronous radial term, energy
// kick, synchronous radial term, ponderomotive half-kick, half drift; its planes
// add the averaging's boundary term. Coordinates are those of the phase-resolved
// model, q = (X, Y, T, Px, Py, E), and the forward wave on axis is
// Q forward cos(T - carrier Z).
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

// The static fields of a step, as in the frozen model: the exact solenoid helix
// or else the split normal quadrupole body in metres with a clock relative to
// the reference, and other multipoles as thin kicks at the step's centre.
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

// Flow of c R^2 / p.
GPUFUN
int track_rf_phase_averaged_ponderomotive(xt_float_or_tpsa q[6],
                                          xt_float_or_tpsa_arg coefficient, int freeze_zeta,
                                          const RFEffects* effects) {
    const double px0 = xt_float_or_tpsa_const_part(q[3]);
    const double py0 = xt_float_or_tpsa_const_part(q[4]);
    const xt_float_or_tpsa square = (q[5] - 1.) * (q[5] + 1.);
    if (xt_float_or_tpsa_const_part(square) <= 0.) return RF_MODEL_DOMAIN;
    const xt_float_or_tpsa p = sqrt(square);
    const xt_float_or_tpsa r2 = q[0] * q[0] + q[1] * q[1];
    if (!freeze_zeta) q[2] += coefficient * q[5] * r2 / (p * p * p);
    q[3] -= 2. * coefficient * q[0] / p;
    q[4] -= 2. * coefficient * q[1] / p;
    track_rf_spin_kick(effects, xt_float_or_tpsa_const_part(q[3]) - px0,
                       xt_float_or_tpsa_const_part(q[4]) - py0,
                       xt_float_or_tpsa_const_part(q[5]), 1);
    return RF_MODEL_OK;
}

// Implicit midpoint (symplectic) for a generator a w(E) trig(T - phase) of
// unit duration: kind 0 is a wave's edge impulse, a cos with w = E/p; kind 1
// the synchronous radial term, a sin with w = nu E/p - 1; kind 2 the
// averaging's boundary term for the backward wave, a cos with
// w = (nu E/p + 1) / (E/p + nu). Positions are invariant and the momenta
// change by c (X, Y).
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

// A wave's canonical edge impulse at a jump of its gradient, a w cos(T - phase)
// at the plane (kind 0), or the averaging's boundary term (kind 2).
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
        q, jump * r2 / 4., jump / 2., phase, kind, source->carrier,
        source->freeze_energy, source->freeze_zeta);
    if (status == RF_MODEL_OK)
        track_rf_spin_kick(effects, xt_float_or_tpsa_const_part(q[3]) - px0,
                           xt_float_or_tpsa_const_part(q[4]) - py0,
                           .5 * (energy + xt_float_or_tpsa_const_part(q[5])), 0);
    return status;
}

// The energy at an open plane of the reduced models, whose gauge has A_perp = 0
// and phi = (r^2 / 4) d_z e: the canonical energy is the kinetic one plus
// Q phi, which `inward` adds and the other way subtracts.
GPUFUN
void track_rf_reduced_open_energy(xt_float_or_tpsa q[6], xt_float_or_tpsa_arg z,
                                  xt_float_or_tpsa_arg Q, const RFSource* source, int inward) {
    if (source->freeze_energy) return;
    const xt_float_or_tpsa forward = q[2] - source->carrier * z;
    const xt_float_or_tpsa backward = q[2] + source->carrier * z + source->counter_phase;
    const xt_float_or_tpsa potential =
        .25 * (q[0] * q[0] + q[1] * q[1]) * source->carrier
        * (source->forward * sin(forward) - source->backward * sin(backward));
    q[5] += (inward ? 1. : -1.) * Q * potential;
}

// The boundary term's next order, from the offset changing along the orbit:
// the flow of kappa(E) (X Px + Y Py) sin(T - phase), with
// kappa = -jump (nu E/p + 1) / (2 p (E/p + nu)^2) and the same `jump` as the
// first-order term. X Px + Y Py is invariant, X and Y scale by exp(kappa sin)
// and Px and Py inversely; T and E by the implicit midpoint.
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
        const xt_float_or_tpsa theta = Tm - phase;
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
    const xt_float_or_tpsa grow = exp(scale);
    q[0] *= grow;
    q[1] *= grow;
    q[3] /= grow;
    q[4] /= grow;
    q[2] = T1;
    q[5] = E1;
    return RF_MODEL_OK;
}

// A plane of the averaged map. Its coordinates differ from the gauge's by the
// averaging's boundary term B, from the backward wave's radial term, which
// averages away inside: at a hard face the gauge's coordinates jump by both
// waves' edge impulses, at an open plane by Q phi in the energy. Inward that
// change, then B inverted; outward the inverse, in reverse order. B differs
// from the backward edge impulse by 1 / (p (E + nu p)), about 1 / (2 gamma^2).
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
    if (status == RF_MODEL_OK && inward)
        status = track_rf_phase_averaged_edge(q, -counter, backward, 2, source, effects);
    if (status == RF_MODEL_OK && inward)
        status = track_rf_phase_averaged_tangent(q, -counter, backward, source);
    return status;
}

// A wave's energy gain over one step along the reference trajectory, as the
// complex amplitude of int exp(i detuning Z) dZ on [z_mid - h/2, z_mid + h/2]
// (eight-point Gauss-Legendre). The counter wave's gain does not average away
// in a short cavity, and the shared calibration includes it.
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

// One symmetric step of signed length h around z_mid; a negative length
// applies the inverse map.
GPUFUN
int track_rf_phase_averaged_step(xt_float_or_tpsa q[6], xt_float_or_tpsa_arg h,
                                 xt_float_or_tpsa_arg z_mid, xt_float_or_tpsa_arg gradient,
                                 xt_float_or_tpsa_arg counter_gradient, xt_float_or_tpsa_arg Q,
                                 const RFSource* source, const RFAveragedMagnet* field,
                                 const RFEffects* effects, double mean_loss[5]) {
    const int freeze_energy = source->freeze_energy, freeze_zeta = source->freeze_zeta;
    const xt_float_or_tpsa coefficient = h * counter_gradient * counter_gradient / 32.;
    const xt_float_or_tpsa phase = source->carrier * z_mid;
    const int inverse = xt_float_or_tpsa_const_part(h) < 0.;
    int status = track_rf_phase_averaged_magnet_body(q, .5 * h, source, field, effects);
    if (status == RF_MODEL_OK)
        status = track_rf_phase_averaged_ponderomotive(q, coefficient, freeze_zeta, effects);
    // The radial kick straddles the energy kick: all of it on one side would be
    // read at the wrong energy, a first-order error of (dE/E per step) / 2.
    for (int side = 0; side < 2 && status == RF_MODEL_OK; ++side) {
        const xt_float_or_tpsa r2 = q[0] * q[0] + q[1] * q[1];
        status = track_rf_phase_averaged_midpoint(q, gradient * h * r2 / 8., gradient * h / 4.,
                                                  phase, 1, source->carrier, freeze_energy,
                                                  freeze_zeta);
        // The energy kick, then, at its mean energy, the carrier precession in
        // the forward wave's radial fields and the kick's longitudinal-field
        // rotation from the kinetic momenta. The static spin rotation does
        // not commute with the RF rotation; invert their order on a negative step.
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
            const xt_float_or_tpsa carrier_phase = q[2] - phase;
            if (!freeze_energy) {
                // Both waves integrated exactly over the step along the
                // reference trajectory T(Z) = T_mid + (Z - z_mid) / beta0.
                const xt_float_or_tpsa slip = q[2] - z_mid / source->reference_beta;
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
        status = track_rf_phase_averaged_ponderomotive(q, coefficient, freeze_zeta, effects);
    if (status == RF_MODEL_OK)
        status = track_rf_phase_averaged_magnet_body(q, .5 * h, source, field, effects);
    return status;
}

// The ends of cell j of `cells` equal cells across [z_left, z_right], from the
// index, so that the inverse crosses the same cells.
GPUFUN
void track_rf_cell_ends(int64_t j, int64_t cells, xt_float_or_tpsa_arg z_left,
                        xt_float_or_tpsa_arg z_right, xt_float_or_tpsa* start,
                        xt_float_or_tpsa* end) {
    const xt_float_or_tpsa h = (z_right - z_left) / cells;
    *start = z_left + j * h;
    *end = z_left + (j + 1.) * h;
}

// The phase-averaged body over [z_start, z_end] (backwards when reversed), in
// `cells` cells, each a composition of symmetric steps for yoshida-4, -6 and
// -8. A face stands at a hard end and an open plane elsewhere, so that slices
// compose and read the kinetic coordinates between them.
GPUFUN
int track_rf_phase_averaged_body(xt_float_or_tpsa q[6], xt_float_or_tpsa_arg z_start,
                                 xt_float_or_tpsa_arg z_end, int64_t cells, int64_t integrator,
                                 int reverse, int first_face,
                                 int last_face, xt_float_or_tpsa_arg reference_momentum,
                                 xt_float_or_tpsa_arg Q,
                                 const RFSource* source, const RFEffects* effects) {
    // Static fields as in the frozen model: the exact solenoid helix or else
    // the split normal quadrupole body, the other multipoles thin.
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
        // The fields radiate once per cell, going forward.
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
