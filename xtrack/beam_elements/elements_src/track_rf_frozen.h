// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2026.                 //
// ######################################### //
#ifndef XTRACK_TRACK_RF_FROZEN_H
#define XTRACK_TRACK_RF_FROZEN_H

// Synchronous wave following the on-axis programme E_nom(s) = E0 + gain*s/L.
// Evaluate the voltage action, linear in field and quadratic in offset,
// with coefficients on that trajectory.
// State: (x, y, d, Px, Py, E). Positions and d = c t - s/beta0 are in metres,
// momenta in m c and energy in m c^2.
#include "xtrack/beam_elements/elements_src/track_rf_field.h"
#include "xtrack/beam_elements/elements_src/track_rf_phase_resolved.h"
#include "xtrack/beam_elements/elements_src/track_rf_magnet.h"

// voltage and nominal_gain are energy gains in m c^2, using the particle
// and reference charges respectively. solenoid [1/m] and gradient [1/m^2]
// include the particle's charge Q.
typedef struct {
    xt_float_or_tpsa voltage, nominal_momentum, nominal_gain, phase;
    int levels;
    xt_float_or_tpsa Q, solenoid, gradient;
} RFFrozen;

// Edge generator G = (r^2/4)(E/p) e_z, with E/p on the nominal trajectory
// and e_z evaluated at the tracked particle's phase.
// At an open plane only the Q phi energy transformation is needed.
GPUFUN
int track_rf_frozen_face(xt_float_or_tpsa state[6], xt_float_or_tpsa_arg voltage,
                         xt_float_or_tpsa_arg length, xt_float_or_tpsa_arg wave_number,
                         xt_float_or_tpsa_arg phase, xt_float_or_tpsa_arg slowness,
                         xt_float_or_tpsa_arg delay, int inverse, int open, int freeze_energy,
                         xt_float_or_tpsa_arg solenoid, const RFEffects* effects) {
    xt_float_or_tpsa p, ps;
    const double px0 = xt_float_or_tpsa_const_part(state[3]);
    const double py0 = xt_float_or_tpsa_const_part(state[4]);
    const double energy0 = xt_float_or_tpsa_const_part(state[5]);
    int status = track_rf_magnet_shell(state, solenoid, &p, &ps);
    if (status != RF_MODEL_OK) return status;
    const xt_float_or_tpsa psi = wave_number * (state[2] - delay) - phase;
    const xt_float_or_tpsa kick = slowness * voltage * sin(psi) / (2. * length);
    xt_float_or_tpsa d_energy = -slowness * wave_number * voltage
        * (state[0] * state[0] + state[1] * state[1]) * cos(psi) / (4. * length);
    if (open) d_energy = -d_energy;
    if (freeze_energy) d_energy = 0.;
    const xt_float_or_tpsa energy = inverse ? state[5] - d_energy : state[5] + d_energy;
    if (xt_float_or_tpsa_const_part(energy) <= 1.) return RF_MODEL_DOMAIN;
    for (int plane = 0; plane < 2 && !open; ++plane) {
        if (inverse) state[plane + 3] -= kick * state[plane];
        else state[plane + 3] += kick * state[plane];
    }
    state[5] = energy;
    track_rf_spin_kick(effects, xt_float_or_tpsa_const_part(state[3]) - px0,
                       xt_float_or_tpsa_const_part(state[4]) - py0,
                       .5 * (energy0 + xt_float_or_tpsa_const_part(energy)), 0);
    return track_rf_magnet_shell(state, solenoid, &p, &ps);
}

// Voltage action G = weight (voltage + radial r^2) cos(psi)/k. The tracked
// delay d sets psi = k(d - d_nom) - phase. At fixed d the action kicks
// transverse momenta by -grad_perp G and energy by dG/dd.
GPUFUN
int track_rf_frozen_kick(xt_float_or_tpsa* state, xt_float_or_tpsa_arg weight,
                         xt_float_or_tpsa_arg voltage, xt_float_or_tpsa_arg radial,
                         xt_float_or_tpsa_arg wave_number, xt_float_or_tpsa_arg phase,
                         xt_float_or_tpsa_arg delay, xt_float_or_tpsa_arg slowness, int inverse,
                         int freeze_energy, xt_float_or_tpsa_arg solenoid,
                         const RFEffects* effects) {
    const xt_float_or_tpsa psi = wave_number * (state[2] - delay) - phase;
    xt_float_or_tpsa signed_weight = weight;
    if (inverse) signed_weight = -weight;
    const double px0 = xt_float_or_tpsa_const_part(state[3]);
    const double py0 = xt_float_or_tpsa_const_part(state[4]);
    const double energy0 = xt_float_or_tpsa_const_part(state[5]);
    if (!freeze_energy)
        state[5] -= signed_weight
                    * (voltage + radial * (state[0] * state[0] + state[1] * state[1])) * sin(psi);
    state[3] -= signed_weight * 2. * radial * state[0] * cos(psi) / wave_number;
    state[4] -= signed_weight * 2. * radial * state[1] * cos(psi) / wave_number;
    // Evaluate Thomas-BMT at the kinetic midpoint. The synchronous wave's
    // transverse fields are proportional to cos(psi).
    const double d_energy = xt_float_or_tpsa_const_part(state[5]) - energy0;
    const double gauge_x = xt_float_or_tpsa_const_part(.5 * solenoid * state[1]);
    const double gauge_y = xt_float_or_tpsa_const_part(-.5 * solenoid * state[0]);
    track_rf_spin_carrier(effects,
                          xt_float_or_tpsa_const_part(signed_weight * voltage * wave_number
                                                      * cos(psi)),
                          xt_float_or_tpsa_const_part(slowness), energy0,
                          xt_float_or_tpsa_const_part(state[0]),
                          xt_float_or_tpsa_const_part(state[1]),
                          .5 * (px0 + xt_float_or_tpsa_const_part(state[3])) + gauge_x,
                          .5 * (py0 + xt_float_or_tpsa_const_part(state[4])) + gauge_y,
                          d_energy);
    xt_float_or_tpsa p, ps;
    return track_rf_magnet_shell(state, solenoid, &p, &ps);
}

// Advance the nominal particle's clock at its own velocity to keep the wave synchronous.
GPUFUN
int track_rf_frozen_advance(xt_float_or_tpsa* state, xt_float_or_tpsa_arg distance,
                            xt_float_or_tpsa_arg reference_energy, xt_float_or_tpsa_arg p0,
                            int freeze_zeta, const RFFrozen* frozen, const RFEffects* effects,
                            xt_float_or_tpsa nominal[2]) {
    const xt_float_or_tpsa nominal_energy = nominal[1];
    const xt_float_or_tpsa p = sqrt((nominal_energy - 1.) * (nominal_energy + 1.));
    // 1/beta - 1/beta0 without cancellation.
    nominal[0] -= distance * (nominal_energy - reference_energy)
        * (nominal_energy + reference_energy)
        / (p * p0 * (p0 * nominal_energy + reference_energy * p));
    if (!state) return RF_MODEL_OK;
    return track_rf_magnet_body(state, distance, p0 / reference_energy, frozen->solenoid,
                                frozen->gradient, p0, freeze_zeta, effects);
}

// Use the node's mean nominal energy for radial = voltage k^2/(4 p_nom^2)
// and for the synchronous spatial wavenumber k/beta_nom used by spin.
GPUFUN
int track_rf_frozen_node(xt_float_or_tpsa* state, xt_float_or_tpsa_arg weight, int inverse,
                         double share, xt_float_or_tpsa_arg midpoint_energy,
                         xt_float_or_tpsa_arg phase, xt_float_or_tpsa_arg delay,
                         const RFSource* source, const RFFrozen* frozen,
                         const RFEffects* effects) {
    const xt_float_or_tpsa p2 = (midpoint_energy - 1.) * (midpoint_energy + 1.);
    const xt_float_or_tpsa radial = .25 * frozen->voltage * source->k * source->k / p2;
    xt_float_or_tpsa length = weight * share * source->length;
    if (inverse) length = -length;
    const int quadrupole_body = !xt_float_or_tpsa_is_zero(frozen->gradient);
    if (inverse)
        track_rf_magnet_multipole_kick(state[0], state[1], &state[3], &state[4], source,
                                       frozen->Q, length, quadrupole_body, effects,
                                       xt_float_or_tpsa_const_part(state[5]));
    const int status = track_rf_frozen_kick(state, weight * share, frozen->voltage, radial,
                                            source->k, phase, delay, midpoint_energy / sqrt(p2),
                                            inverse, source->freeze_energy, frozen->solenoid,
                                            effects);
    if (!inverse && status == RF_MODEL_OK)
        track_rf_magnet_multipole_kick(state[0], state[1], &state[3], &state[4], source,
                                       frozen->Q, length, quadrupole_body, effects,
                                       xt_float_or_tpsa_const_part(state[5]));
    return status;
}

// nominal holds the programme's delay [m] and energy [m c^2]. The difference
// state[2] - nominal[0] sets the tracked particle's phase at each node.
// Merge adjacent half drifts. A NULL state advances only the nominal programme.
GPUFUN
int track_rf_frozen_mesh(xt_float_or_tpsa* state, int inverse, const RFSource* source,
                         const RFFrozen* frozen, int64_t count, double entrance, double share,
                         xt_float_or_tpsa_arg length, xt_float_or_tpsa_arg gain,
                         xt_float_or_tpsa_arg reference_energy, xt_float_or_tpsa_arg phase,
                         const RFEffects* effects, xt_float_or_tpsa nominal[2]) {
    const xt_float_or_tpsa p0 = frozen->nominal_momentum;
    const int freeze_zeta = source->freeze_zeta;
    const double sign = inverse ? -1. : 1.;
    double weights[RF_MODEL_COMPOSITION_MAX];
    const int substeps = track_rf_composition(1, frozen->levels, weights);
    double previous = 0.;
    int status = RF_MODEL_OK;
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    const int radiating = state && !inverse && effects && effects->radiation_flag > 0;
    RFSource wave;
    if (radiating) {
        wave = *source;
        wave.clock_origin = 0.;   // stage[2] is the synchronous-wave phase.
        wave.forward = frozen->voltage / (frozen->Q * source->k * source->length);
        wave.backward = 0.;
        wave.radial_order = 2;
        wave.carrier = 0.;
    }
    double radiation_phase = 0.;
#endif
    for (int64_t n = 0; n < count && status == RF_MODEL_OK; ++n) {
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
        double mean_loss[5] = {0., 0., 0., 0., 0.};
#endif
        for (int m = 0; m < substeps && status == RF_MODEL_OK; ++m) {
            const double w = weights[inverse ? substeps - 1 - m : m] / count;
            status = track_rf_frozen_advance(state, sign * .5 * (previous + w) * length,
                                             reference_energy, p0, freeze_zeta, frozen, effects,
                                             nominal);
            if (status != RF_MODEL_OK) return status;
            const xt_float_or_tpsa energy_step = sign * w * gain;
            const xt_float_or_tpsa midpoint_energy = nominal[1] + .5 * energy_step;
            const xt_float_or_tpsa next_energy = nominal[1] + energy_step;
            // The signed composition can overshoot the nominal energy range.
            if (!(xt_float_or_tpsa_const_part(midpoint_energy) > 1.)
                || !(xt_float_or_tpsa_const_part(next_energy) > 1.))
                return RF_MODEL_DOMAIN;
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
            double stage[6];
            if (radiating) {
                if (wave.forward != 0.) {
                    wave.carrier = midpoint_energy
                        / sqrt((midpoint_energy - 1.) * (midpoint_energy + 1.));
                    // Local field phase psi + pi/2, so E_z is proportional to -sin(psi).
                    radiation_phase = source->k * (state[2] - nominal[0]) - phase + .5 * PI;
                }
                stage[0] = source->k * state[0];
                stage[1] = source->k * state[1];
                stage[2] = radiation_phase;
                for (int j = 3; j < 6; ++j) stage[j] = state[j];
            }
#endif
            if (state)
                status = track_rf_frozen_node(state, w, inverse, share, midpoint_energy, phase,
                                              nominal[0], source, frozen, effects);
            nominal[1] = next_energy;
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
            if (status == RF_MODEL_OK && radiating) {
                for (int j = 3; j < 6; ++j) stage[j] = .5 * (stage[j] + state[j]);
                status = track_rf_radiation_mean(effects, &wave, frozen->Q, stage, 0., NULL,
                                                 frozen->solenoid, w * length, mean_loss);
            }
#endif
            previous = w;
        }
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
        if (status == RF_MODEL_OK && radiating) {
            status = track_rf_radiate_state(
                effects, state, state, state, 1., frozen->solenoid, &wave, mean_loss);
        }
#endif
    }
    if (status == RF_MODEL_OK)
        status = track_rf_frozen_advance(state, sign * .5 * previous * length, reference_energy,
                                         p0, freeze_zeta, frozen, effects, nominal);
    return status;
}

// Slice follows the parent's nominal programme on [entrance, exit].
// The interval uses fractions of the parent length and d is timed from its entrance.
GPUFUN
int track_rf_frozen_interval(const xt_float_or_tpsa q[6], const RFSource* source,
                             const RFFrozen* frozen, int64_t cells, int entry_face,
                             int exit_face, double entrance, double exit, int reverse,
                             const RFEffects* effects, xt_float_or_tpsa output[6]) {
    if (!isfinite(entrance) || !isfinite(exit) || entrance < 0. || exit > 1. || entrance > exit)
        return RF_MODEL_ARGUMENT;
    if (entrance == exit) {
        for (int i = 0; i < 6; ++i) output[i] = q[i];
        return RF_MODEL_OK;
    }
    if (!xt_float_or_tpsa_is_zero(source->backward)
        || (!xt_float_or_tpsa_is_zero(frozen->voltage)
            && xt_float_or_tpsa_const_part(source->carrier) != 1.))
        return RF_MODEL_ARGUMENT;
    if (source->freeze_x || source->freeze_px || source->freeze_y || source->freeze_py)
        return RF_MODEL_ARGUMENT;
    if (xt_float_or_tpsa_const_part(frozen->nominal_momentum) <= 0. || cells < 1)
        return RF_MODEL_ARGUMENT;
    const xt_float_or_tpsa p0 = frozen->nominal_momentum;
    const xt_float_or_tpsa reference_energy = sqrt(1. + p0 * p0);
    const xt_float_or_tpsa beta0 = p0 / reference_energy;
    const xt_float_or_tpsa k = source->k, L = source->length;
    const xt_float_or_tpsa phase = PI - frozen->phase;
    const xt_float_or_tpsa entry_energy = reference_energy + frozen->nominal_gain * entrance;
    const xt_float_or_tpsa exit_energy = reference_energy + frozen->nominal_gain * exit;
    if (xt_float_or_tpsa_const_part(entry_energy) <= 1.
        || xt_float_or_tpsa_const_part(exit_energy) <= 1.)
        return RF_MODEL_ARGUMENT;
    const xt_float_or_tpsa entry_momentum = sqrt((entry_energy - 1.) * (entry_energy + 1.));
    const xt_float_or_tpsa gain = frozen->nominal_gain * (exit - entrance);
    const xt_float_or_tpsa length = L * (exit - entrance);

    // Initialize the nominal delay D = int (1/beta_nom - 1/beta0) ds
    // analytically at each slice entrance. The mesh then approximates this
    // integral inside the slice, with quadrature error that depends on the mesh.
    const xt_float_or_tpsa entry_delay = -entrance * L * (entry_energy - reference_energy)
        * (entry_energy + reference_energy)
        / (p0 * (entry_momentum + p0) * (p0 * entry_energy + reference_energy * entry_momentum));
    xt_float_or_tpsa nominal[2] = {entry_delay, entry_energy};
    const int entry_open = !(entry_face && entrance == 0.);
    const int exit_open = !(exit_face && exit == 1.);

    xt_float_or_tpsa state[6];
    state[0] = q[0] / k;
    state[1] = q[1] / k;
    state[2] = q[2] / k - (reverse ? exit : entrance) * L / beta0;
    for (int i = 3; i < 6; ++i) state[i] = q[i];
    xt_float_or_tpsa p, ps;
    int status = track_rf_magnet_shell(state, frozen->solenoid, &p, &ps);
    if (status != RF_MODEL_OK) return status;
    if (!reverse) {
        status = track_rf_frozen_face(state, frozen->voltage, L, k, phase,
                                      entry_energy / entry_momentum, entry_delay, 0, entry_open,
                                      source->freeze_energy, frozen->solenoid, effects);
        if (status == RF_MODEL_OK)
            status = track_rf_frozen_mesh(state, 0, source, frozen, cells, entrance,
                                          exit - entrance, length, gain, reference_energy,
                                          phase, effects, nominal);
        if (status == RF_MODEL_OK)
            status = track_rf_frozen_face(state, -frozen->voltage, L, k, phase,
                                          nominal[1] / sqrt((nominal[1] - 1.) * (nominal[1] + 1.)),
                                          nominal[0], 0, exit_open, source->freeze_energy,
                                          frozen->solenoid, effects);
    }
    else {
        // Reproduce the forward mesh's exit delay before inverting the face.
        status = track_rf_frozen_mesh(NULL, 0, source, frozen, cells, entrance, exit - entrance,
                                      length, gain, reference_energy, phase, effects, nominal);
        if (status != RF_MODEL_OK) return status;
        status = track_rf_frozen_face(state, -frozen->voltage, L, k, phase,
                                      nominal[1] / sqrt((nominal[1] - 1.) * (nominal[1] + 1.)),
                                      nominal[0], 1, exit_open, source->freeze_energy,
                                      frozen->solenoid, effects);
        if (status == RF_MODEL_OK)
            status = track_rf_frozen_mesh(state, 1, source, frozen, cells, entrance,
                                          exit - entrance, length, gain, reference_energy,
                                          phase, effects, nominal);
        if (status == RF_MODEL_OK)
            status = track_rf_frozen_face(state, frozen->voltage, L, k, phase,
                                          entry_energy / entry_momentum, entry_delay, 1,
                                          entry_open, source->freeze_energy,
                                          frozen->solenoid, effects);
    }
    if (status != RF_MODEL_OK) return status;
    output[0] = k * state[0];
    output[1] = k * state[1];
    output[2] = k * (state[2] + (reverse ? entrance : exit) * L / beta0);
    for (int i = 3; i < 6; ++i) output[i] = state[i];
    return track_rf_vector_finite(output, 6) ? RF_MODEL_OK : RF_MODEL_NONFINITE;
}

#endif
