// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2026.                 //
// ######################################### //
#ifndef XTRACK_TRACK_RF_FROZEN_H
#define XTRACK_TRACK_RF_FROZEN_H

// The frozen cavity model: one travelling wave moving with a nominal particle,
// the reference on axis gaining energy at a constant rate. Kicks first order in
// the field and quadratic in the offset, with the nominal particle's
// coefficients at each node, stand between exact drifts; the ends are impulse
// faces. State: (x [m], y [m], d = c t - s / beta0 [m], Px / (m c), Py / (m c),
// E / (m c^2)).
#include "xtrack/beam_elements/elements_src/track_rf_field.h"
#include "xtrack/beam_elements/elements_src/track_rf_phase_resolved.h"
#include "xtrack/beam_elements/elements_src/track_rf_magnet.h"

// Gains over the mass: `voltage` with the particle's charge, `nominal_gain`
// (over the cavity) with the reference's. The static fields, with the particle's
// charge Q: the exact solenoid helix (`solenoid` [1/m]), or else the split normal
// quadrupole (`gradient` [1/m^2]), and other multipoles as thin kicks at the nodes.
typedef struct {
    xt_float_or_tpsa voltage, nominal_momentum, nominal_gain;
    double phase;
    int levels;
    xt_float_or_tpsa Q, solenoid, gradient;
} RFFrozen;

// A face kicks by the edge generator (r^2/4) (E/p) e_z, E/p the nominal
// particle's. An open plane, where the field continues, changes only the
// energy, by q phi = q (r^2/4) d_z e: the face's energy term with the
// opposite sign.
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
    xt_float_or_tpsa dh = -slowness * wave_number * voltage
                          * (state[0] * state[0] + state[1] * state[1]) * cos(psi) / (4. * length);
    if (open) dh = -dh;
    if (freeze_energy) dh = 0.;
    const xt_float_or_tpsa energy = inverse ? state[5] - dh : state[5] + dh;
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

GPUFUN
int track_rf_frozen_kick(xt_float_or_tpsa state[6], xt_float_or_tpsa_arg weight,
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
    // At the kick's mean state, so that a step and its inverse cancel; the
    // carrier precession's sin(theta) is cos(psi) here.
    const double d_energy = xt_float_or_tpsa_const_part(state[5]) - energy0;
    // Kinetic momenta at the midpoint, in the solenoid's gauge.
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

// The nominal particle (`nominal`: d and E) drifts at its own speed, and a
// non-NULL `state` with it. Its delay sets the wave's phase at each node, so the
// reference on the programme keeps its phase on any mesh.
GPUFUN
int track_rf_frozen_advance(xt_float_or_tpsa* state, xt_float_or_tpsa_arg distance,
                            xt_float_or_tpsa_arg h0, xt_float_or_tpsa_arg p0, int freeze_zeta,
                            const RFFrozen* frozen, const RFEffects* effects,
                            xt_float_or_tpsa nominal[2]) {
    const xt_float_or_tpsa h = nominal[1];
    const xt_float_or_tpsa p = sqrt((h - 1.) * (h + 1.));
    // 1/beta - 1/beta0 without cancellation.
    nominal[0] -= distance * (h - h0) * (h + h0) / (p * p0 * (p0 * h + h0 * p));
    if (!state) return RF_MODEL_OK;
    return track_rf_magnet_body(state, distance, p0 / h0, frozen->solenoid, frozen->gradient, p0,
                                freeze_zeta, effects);
}

// A node of weight w, a fraction of the slice, kicks with w `share` of the
// voltage and gives the nominal particle w `gain`; its radial wave number is
// the nominal particle's at the node's mean energy, the same both ways.
GPUFUN
int track_rf_frozen_node(xt_float_or_tpsa* state, xt_float_or_tpsa_arg weight, int inverse,
                         double share, xt_float_or_tpsa_arg gain, xt_float_or_tpsa_arg phase,
                         const RFSource* source, const RFFrozen* frozen,
                         const RFEffects* effects, xt_float_or_tpsa nominal[2]) {
    xt_float_or_tpsa step = weight * gain;
    if (inverse) step = -step;
    int status = RF_MODEL_OK;
    if (state) {
        const xt_float_or_tpsa h = nominal[1] + .5 * step;
        const xt_float_or_tpsa p2 = (h - 1.) * (h + 1.);
        const xt_float_or_tpsa radial = .25 * frozen->voltage * source->k * source->k / p2;
        xt_float_or_tpsa length = weight * share * source->length;
        if (inverse) length = -length;
        const int quadrupole_body = !xt_float_or_tpsa_is_zero(frozen->gradient);
        if (inverse)
            track_rf_magnet_multipole_kick(state[0], state[1], &state[3], &state[4], source,
                                           frozen->Q, length, quadrupole_body, effects,
                                           xt_float_or_tpsa_const_part(state[5]));
        status = track_rf_frozen_kick(state, weight * share, frozen->voltage, radial, source->k,
                                      phase, nominal[0], h / sqrt(p2), inverse,
                                      source->freeze_energy, frozen->solenoid, effects);
        if (!inverse && status == RF_MODEL_OK)
            track_rf_magnet_multipole_kick(state[0], state[1], &state[3], &state[4], source,
                                           frozen->Q, length, quadrupole_body, effects,
                                           xt_float_or_tpsa_const_part(state[5]));
    }
    nominal[1] += step;
    return status;
}

// The slice's `count` equal cells, forward or back, each composed to
// `frozen->levels`; adjacent half drifts are merged, as exact drifts compose. A
// NULL `state` moves the nominal particle alone. The slice starts at `entrance`
// and spans `share`, fractions of the cavity.
GPUFUN
int track_rf_frozen_mesh(xt_float_or_tpsa* state, int inverse, const RFSource* source,
                         const RFFrozen* frozen, int64_t count, double entrance, double share,
                         xt_float_or_tpsa_arg length, xt_float_or_tpsa_arg gain,
                         xt_float_or_tpsa_arg h0, xt_float_or_tpsa_arg phase,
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
            status = track_rf_frozen_advance(state, sign * .5 * (previous + w) * length, h0, p0,
                                             freeze_zeta, frozen, effects, nominal);
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
            double stage[6];
            if (status == RF_MODEL_OK && radiating) {
                if (wave.forward != 0.) {
                    const double h = nominal[1] + .5 * w * gain;
                    wave.carrier = h / sqrt((h - 1.) * (h + 1.));
                    // The local wave's phase at the node is psi + pi/2, giving
                    // E_z proportional to -sin(psi), as in the frozen kick.
                    radiation_phase = source->k * (state[2] - nominal[0]) - phase + .5 * PI;
                }
                stage[0] = source->k * state[0];
                stage[1] = source->k * state[1];
                stage[2] = radiation_phase;
                for (int j = 3; j < 6; ++j) stage[j] = state[j];
            }
#endif
            if (status == RF_MODEL_OK)
                status = track_rf_frozen_node(state, w, inverse, share, gain, phase, source,
                                              frozen, effects, nominal);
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
        // Accumulate the coherent mean loss at the nodes, and recoil once per cell.
        if (status == RF_MODEL_OK && radiating) {
            status = track_rf_radiate_state(
                effects, state, state, state, 1., frozen->solenoid, &wave, mean_loss);
        }
#endif
    }
    if (status == RF_MODEL_OK)
        status = track_rf_frozen_advance(state, sign * .5 * previous * length, h0, p0,
                                         freeze_zeta, frozen, effects, nominal);
    return status;
}

// The slice from `entrance` to `exit`, fractions of the cavity, or its inverse,
// in `cells` cells: a frozen cavity on the cavity's programme, its nominal
// particle entering at the programme's energy and delay. Faces stand at the
// cavity's ends and open planes elsewhere, so slices exchange kinetic
// coordinates; d is timed from the cavity's entrance.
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
    const xt_float_or_tpsa h0 = sqrt(1. + p0 * p0), beta0 = p0 / h0;
    const xt_float_or_tpsa k = source->k, L = source->length;
    const xt_float_or_tpsa phase = PI - frozen->phase;
    const xt_float_or_tpsa ha = h0 + frozen->nominal_gain * entrance;
    const xt_float_or_tpsa hb = h0 + frozen->nominal_gain * exit;
    if (xt_float_or_tpsa_const_part(ha) <= 1. || xt_float_or_tpsa_const_part(hb) <= 1.)
        return RF_MODEL_ARGUMENT;
    const xt_float_or_tpsa pa = sqrt((ha - 1.) * (ha + 1.));
    const xt_float_or_tpsa gain = frozen->nominal_gain * (exit - entrance);
    const xt_float_or_tpsa length = L * (exit - entrance);

    // The programme's delay D = int (1/beta - 1/beta0) ds at the entrance.
    const xt_float_or_tpsa entry_delay =
        -entrance * L * (ha - h0) * (ha + h0) / (p0 * (pa + p0) * (p0 * ha + h0 * pa));
    xt_float_or_tpsa nominal[2] = {entry_delay, ha};
    const int entry_open = !(entry_face && entrance == 0.);
    const int exit_open = !(exit_face && exit == 1.);

    xt_float_or_tpsa state[6];
    state[0] = q[0] / k;
    state[1] = q[1] / k;
    state[2] = (q[2] - source->clock_origin) / k - (reverse ? exit : entrance) * L / beta0;
    for (int i = 3; i < 6; ++i) state[i] = q[i];
    xt_float_or_tpsa p, ps;
    int status = track_rf_magnet_shell(state, frozen->solenoid, &p, &ps);
    if (status != RF_MODEL_OK) return status;
    if (!reverse) {
        status = track_rf_frozen_face(state, frozen->voltage, L, k, phase, ha / pa, entry_delay,
                                      0, entry_open, source->freeze_energy,
                                      frozen->solenoid, effects);
        if (status == RF_MODEL_OK)
            status = track_rf_frozen_mesh(state, 0, source, frozen, cells, entrance,
                                          exit - entrance, length, gain, h0, phase, effects,
                                          nominal);
        if (status == RF_MODEL_OK)
            status = track_rf_frozen_face(state, -frozen->voltage, L, k, phase,
                                          nominal[1] / sqrt((nominal[1] - 1.) * (nominal[1] + 1.)),
                                          nominal[0], 0, exit_open, source->freeze_energy,
                                          frozen->solenoid, effects);
    }
    else {
        track_rf_frozen_mesh(NULL, 0, source, frozen, cells, entrance, exit - entrance, length,
                             gain, h0, phase, effects, nominal);
        status = track_rf_frozen_face(state, -frozen->voltage, L, k, phase,
                                      nominal[1] / sqrt((nominal[1] - 1.) * (nominal[1] + 1.)),
                                      nominal[0], 1, exit_open, source->freeze_energy,
                                      frozen->solenoid, effects);
        if (status == RF_MODEL_OK)
            status = track_rf_frozen_mesh(state, 1, source, frozen, cells, entrance,
                                          exit - entrance, length, gain, h0, phase, effects,
                                          nominal);
        if (status == RF_MODEL_OK)
            status = track_rf_frozen_face(state, frozen->voltage, L, k, phase, ha / pa,
                                          entry_delay, 1, entry_open, source->freeze_energy,
                                          frozen->solenoid, effects);
    }
    if (status != RF_MODEL_OK) return status;
    output[0] = k * state[0];
    output[1] = k * state[1];
    output[2] = source->clock_origin + k * (state[2] + (reverse ? entrance : exit) * L / beta0);
    for (int i = 3; i < 6; ++i) output[i] = state[i];
    return track_rf_vector_finite(output, 6) ? RF_MODEL_OK : RF_MODEL_NONFINITE;
}

#endif
