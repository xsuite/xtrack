// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2026.                 //
// ######################################### //
#ifndef XTRACK_TRACK_RF_RADIATION_H
#define XTRACK_TRACK_RF_RADIATION_H

// Radiation in the RF models, once per forward cell, from the static and RF fields
// together, applied as one collinear recoil. Energies are in m c^2 and momenta in
// m c, as in the models; fields in tesla; recorded energies in eV.
#include <math.h>
#include "xtrack/headers/track.h"
#include "xtrack/headers/particle_states.h"
#include "xtrack/beam_elements/elements_src/track_rf_field.h"

#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
#include "xtrack/headers/synrad_spectrum.h"

// One photon, or with XS_FLAG_SR_RECORD_MEAN one mean step, in the element's
// record, as the magnets record theirs.
GPUFUN
void track_rf_radiation_record(const RFEffects* effects, double energy, double delta,
                               double second_moment) {
    if (!effects->record) return;
    const int64_t slot =
        RecordIndex_get_slot(SynchrotronRadiationRecordData_getp__index(effects->record));
    if (slot < 0) return;
    LocalParticle* part = effects->part;
    SynchrotronRadiationRecordData_set_photon_energy(effects->record, slot, energy);
    SynchrotronRadiationRecordData_set_photon_energy_second_moment(effects->record, slot,
                                                                 second_moment);
    SynchrotronRadiationRecordData_set_at_element(effects->record, slot,
                                                  LocalParticle_get_at_element(part));
    SynchrotronRadiationRecordData_set_at_turn(effects->record, slot,
                                               LocalParticle_get_at_turn(part));
    SynchrotronRadiationRecordData_set_particle_id(effects->record, slot,
                                                   LocalParticle_get_particle_id(part));
    SynchrotronRadiationRecordData_set_particle_delta(effects->record, slot, delta);
}

// The static field at (x, y) in metres, from the strengths normalised to the
// reference rigidity, as the magnets evaluate theirs.
GPUFUN
void track_rf_radiation_static_field(const RFSource* source, double rigidity, double x,
                                     double y, double B[3]) {
    const double scale = rigidity / source->length;
    double re = 1., im = 0., by = 0., bx = 0.;
    for (int64_t n = 0; n <= source->order; ++n) {
        const double kn = track_rf_magnet_coefficient(source, n, 0);
        const double sn = track_rf_magnet_coefficient(source, n, 1);
        by += scale * (kn * re - sn * im);
        bx += scale * (kn * im + sn * re);
        const double next = (re * x - im * y) / (n + 1.);
        im = (re * y + im * x) / (n + 1.);
        re = next;
    }
    B[0] = bx;
    B[1] = by;
    B[2] = rigidity * source->ks;
}

// Synchrotron photons for an integrated transverse loss and its critical energy.
GPUFUN
int track_rf_radiate_photons(const RFEffects* effects, double mass, double critical,
                               double delta, double mean_loss, double* loss,
                               double* second_moment) {
    // The compound-Poisson variance is N <epsilon^2>, not N Var(epsilon).
    if (effects->radiation_flag == 1) {
        *second_moment = (55. / (24. * SQRT3)) * mean_loss * mass * critical;
        return isfinite(*second_moment) ? RF_MODEL_OK : RF_MODEL_NONFINITE;
    }
    LocalParticle* part = effects->part;
    const double average_nphotons = mean_loss * mass / (critical * 8. / (15. * SQRT3));
    if (!(average_nphotons >= 0. && average_nphotons < (double)INT64_MAX))
        return RF_MODEL_ARGUMENT;
    const int64_t count = synrad_gen_photon_count(part, average_nphotons);
    if (effects->radiation_flag == 3) {
        *loss += synrad_gen_total_energy_normalized_quantum_kick(part, count) * critical / mass;
        return isfinite(*loss) ? RF_MODEL_OK : RF_MODEL_NONFINITE;
    }
    for (int64_t i = 0; i < count; ++i) {
        const double photon = synrad_gen_photon_energy_normalized(part) * critical;
        track_rf_radiation_record(effects, photon, delta, 0.);
        *loss += photon / mass;
    }
    return isfinite(*loss) ? RF_MODEL_OK : RF_MODEL_NONFINITE;
}

// Sample the static fields' integrated mean loss with the local synchrotron
// spectrum at (x, y), along the unit direction n.
GPUFUN
int track_rf_radiate_static(const RFEffects* effects, const RFSource* source, double x,
                             double y, double gamma, double p, const double n[3],
                             double delta, double mean_loss, double* loss,
                             double* second_moment) {
    LocalParticle* part = effects->part;
    const double mass0 = LocalParticle_get_mass0(part);
    const double q0 = LocalParticle_get_q0(part);
    const double charge_ratio = LocalParticle_get_charge_ratio(part);
    const double mass = mass0 * (charge_ratio / LocalParticle_get_chi(part));
    const double charge = q0 * charge_ratio;
    double B[3];
    track_rf_radiation_static_field(source, LocalParticle_get_p0c(part) / (C_LIGHT * q0), x, y,
                                    B);
    const double along = B[0] * n[0] + B[1] * n[1] + B[2] * n[2];
    double across2 = 0.;
    for (int j = 0; j < 3; ++j) across2 += (B[j] - along * n[j]) * (B[j] - along * n[j]);
    const double B_perp = sqrt(across2);
    // Mirror the magnets' weak-field photon cutoff (not used for mean radiation).
    if (B_perp < 1e-4) return RF_MODEL_OK;
    const double curvature = B_perp * C_LIGHT * fabs(charge) / (p * mass);
    const double critical = 1.5 * 1.973269804593025e-07 * gamma * gamma * gamma * curvature;
    return track_rf_radiate_photons(effects, mass, critical, delta, mean_loss, loss,
                                    second_moment);
}

// The coherent Lienard losses in the particle's own m c^2, transverse and
// longitudinal. For active RF in the photon modes also integrate the transverse
// loss with absolute stage weights, and its field (T) and critical energy (eV)
// moments, so the sampled spectrum uses positive averages.
GPUFUN
int track_rf_radiation_mean(const RFEffects* effects, const RFSource* source, double Q,
                            const double q[6], double Z, double solenoid, double length,
                            double loss[5]) {
    LocalParticle* part = effects->part;
    if (effects->reference_replay && part->ipart != 0) return RF_MODEL_OK;
    const double charge_ratio = LocalParticle_get_charge_ratio(part);
    const double mass = LocalParticle_get_mass0(part) * (charge_ratio / LocalParticle_get_chi(part));
    const double charge = LocalParticle_get_q0(part) * charge_ratio;
    const double mass_kg = mass * QELEM / (C_LIGHT * C_LIGHT);
    const double r0 = (charge * QELEM) * (charge * QELEM)
                      / (4. * PI * EPSILON_0 * mass_kg * C_LIGHT * C_LIGHT);
    const double gamma = q[5], p2 = (gamma - 1.) * (gamma + 1.);
    const double px = q[3] + .5 * solenoid * q[1] / source->k;
    const double py = q[4] - .5 * solenoid * q[0] / source->k;
    const double pz2 = p2 - px * px - py * py;
    if (!(gamma > 1.) || !(pz2 > 0.)) return RF_MODEL_DOMAIN;
    const double pz = sqrt(pz2), p = sqrt(p2);
    const double n[3] = {px / p, py / p, pz / p};
    const double beta[3] = {px / gamma, py / gamma, pz / gamma};
    RFSpinField field;
    const int status = track_rf_spin_fields(q, Z, source, &field);
    if (status != RF_MODEL_OK) return status;
    double force[3], along = 0., across2 = 0.;
    track_rf_cross(beta, field.B, force);
    for (int j = 0; j < 3; ++j) {
        force[j] += field.E[j];
        along += n[j] * force[j];
    }
    for (int j = 0; j < 3; ++j) {
        const double across = force[j] - along * n[j];
        across2 += across * across;
    }
    const double factor = 2. / 3. * r0 * source->k * source->k * Q * Q * length / beta[2];
    loss[0] += factor * gamma * gamma * across2;
    loss[1] += factor * along * along;
    if ((effects->radiation_flag > 1
         || (effects->record && LocalParticle_check_track_flag(part, XS_FLAG_SR_RECORD_MEAN)))
        && (source->forward != 0. || source->backward != 0.)) {
        const double force_perp = fabs(Q) * source->k * sqrt(across2);
        const double B_perp = mass * force_perp * gamma / (C_LIGHT * fabs(charge) * p);
        const double curvature = force_perp * gamma / p2;
        const double critical = 1.5 * 1.973269804593025e-07 * gamma * gamma * gamma * curvature;
        const double transverse = fabs(factor) * gamma * gamma * across2;
        loss[2] += transverse;
        loss[3] += transverse * B_perp;
        loss[4] += transverse * critical;
        if (!isfinite(loss[2]) || !isfinite(loss[3]) || !isfinite(loss[4]))
            return RF_MODEL_NONFINITE;
    }
    return isfinite(loss[0]) && isfinite(loss[1]) ? RF_MODEL_OK : RF_MODEL_NONFINITE;
}

// The reduced maps use the midpoint state but integrate the phase over the
// reference trajectory. Resolve the highest sum frequency in the power, with
// four Gauss nodes on each interval spanning at most pi/2 of that phase.
GPUFUN
int track_rf_radiation_interval(const RFEffects* effects, const RFSource* source, double Q,
                                const double q[6], double Z, double solenoid, double length,
                                double loss[5]) {
    if (effects->reference_replay && effects->part->ipart != 0) return RF_MODEL_OK;
    if (source->forward == 0. && source->backward == 0.)
        return track_rf_radiation_mean(effects, source, Q, q, Z, solenoid, length, loss);
    const double phase_span = 2. * fabs(length * source->k)
                              * (1. / source->reference_beta + fabs(source->carrier));
    if (!(phase_span / (.5 * PI) < (double)INT64_MAX)) return RF_MODEL_ARGUMENT;
    const int64_t cells = (int64_t)fmax(1., ceil(phase_span / (.5 * PI)));
    const double width = source->k * length / cells;
    const double nodes[4] = {-0.8611363115940526, -0.3399810435848563,
                              0.3399810435848563,  0.8611363115940526};
    const double weights[4] = {0.3478548451374538, 0.6521451548625462,
                               0.6521451548625462, 0.3478548451374538};
    for (int64_t j = 0; j < cells; ++j) {
        for (int i = 0; i < 4; ++i) {
            const double offset = width * (j + .5 + .5 * nodes[i] - .5 * cells);
            double stage[6] = {q[0], q[1], q[2] + offset / source->reference_beta,
                               q[3], q[4], q[5]};
            const int status = track_rf_radiation_mean(effects, source, Q, stage, Z + offset,
                solenoid, .5 * weights[i] * length / cells, loss);
            if (status != RF_MODEL_OK) return status;
        }
    }
    return RF_MODEL_OK;
}

// Radiation after a forward cell: the static-only path samples at its mean
// position, active RF from the integrated moments. Positions are times `k`
// (k = 1 for metres), momenta canonical in the solenoid's symmetric gauge,
// S = Q B_z per unit m c. The first particle's mean kick is given to the
// others under XS_FLAG_SR_KICK_SAME_AS_FIRST, and its
// momentum's scaling under XTRACK_SYNRAD_SCALE_SAME_AS_FIRST, as by the magnets.
GPUFUN
int track_rf_radiate_state(
    const RFEffects* effects,
    const double q[6],
    double canonical[6],
    const double start[2],
    double k,
    double solenoid,
    const RFSource* source,
    const double mean_loss[5]
) {
    if (!effects || effects->radiation_flag <= 0) return RF_MODEL_OK;
    LocalParticle* part = effects->part;
    const double x = .5 * (q[0] + start[0]) / k, y = .5 * (q[1] + start[1]) / k;
    const double px = q[3] + .5 * solenoid * q[1] / k, py = q[4] - .5 * solenoid * q[0] / k;
    const double energy = q[5];
    double kick[3] = {0., 0., 0.};
    double second_moment = 0.;
    const int record_mean = effects->radiation_flag == 1 && effects->record
        && LocalParticle_check_track_flag(part, XS_FLAG_SR_RECORD_MEAN);
    const double p2 = (energy - 1.) * (energy + 1.), p = sqrt(p2);
    const double pz2 = p2 - px * px - py * py;
    if (!(pz2 > 0.)) return RF_MODEL_DOMAIN;
    double* first = NULL;
    if (effects->reference_replay) {
        RFReferenceReplay* replay = effects->reference_replay;
        if (replay->cell_index >= replay->cells) return RF_MODEL_ARGUMENT;
        first = replay->kicks + 3 * replay->cell_index++;
    }
    if (first && part->ipart != 0) {
#ifdef XTRACK_SYNRAD_SCALE_SAME_AS_FIRST
        // first[0] is (p_after - p) / p, not the rounded ratio p_after / p.
        const double dp2 = p2 * first[0] * (2. + first[0]);
        const double scale = 1. + first[0];
        kick[0] = dp2 / (sqrt(1. + p2 * scale * scale) + energy);
        kick[1] = px * first[0];
        kick[2] = py * first[0];
#else
        for (int j = 0; j < 3; ++j) kick[j] = first[j];
#endif
    }
    else {
        const double n[3] = {px / p, py / p, sqrt(pz2) / p};
        const double delta = p * LocalParticle_get_mass0(part) / LocalParticle_get_p0c(part) - 1.;
        double loss = 0.;
        if (!mean_loss || !isfinite(mean_loss[0]) || !isfinite(mean_loss[1]))
            return RF_MODEL_NONFINITE;
        const int static_only = source->forward == 0. && source->backward == 0.;
        if (effects->radiation_flag == 1) {
            loss = mean_loss[0] + mean_loss[1];
            if (!isfinite(loss)) return RF_MODEL_NONFINITE;
            // An unresolved signed quadrature must not accelerate a particle.
            if (loss < 0.) loss = 0.;
        }
        if (static_only && (effects->radiation_flag > 1 || record_mean)) {
            const double integrated_loss = mean_loss[0] + mean_loss[1];
            if (!isfinite(integrated_loss)) return RF_MODEL_NONFINITE;
            const int status = track_rf_radiate_static(effects, source, x, y,
                energy, p, n, delta, fmax(0., integrated_loss), &loss, &second_moment);
            if (status != RF_MODEL_OK) return status;
        }
        else if (!static_only && (effects->radiation_flag > 1 || record_mean)) {
            // Longitudinal acceleration has no transverse synchrotron spectrum.
            // Keep its coherent loss deterministically, without recording photons.
            if (effects->radiation_flag > 1) loss = fmax(0., mean_loss[1]);
            // Apply the magnet cutoff to the physical cell, not the signed
            // integration stages of a higher-order composition. Positive
            // spectral averages cannot turn an unresolved loss into photons.
            if (mean_loss[0] > 0. && mean_loss[2] > 0.
                && mean_loss[3] / mean_loss[2] >= 1e-4) {
                const double critical = mean_loss[4] / mean_loss[2];
                if (!(critical > 0.) || !isfinite(critical)) return RF_MODEL_ARGUMENT;
                const double mass = LocalParticle_get_mass0(part)
                    * (LocalParticle_get_charge_ratio(part) / LocalParticle_get_chi(part));
                const int status = track_rf_radiate_photons(effects, mass, critical, delta,
                    mean_loss[0], &loss, &second_moment);
                if (status != RF_MODEL_OK) return status;
            }
        }
        if (!(loss < energy - 1.)) {
            LocalParticle_set_state(part, XT_LOST_ALL_E_IN_SYNRAD);
            return RF_MODEL_LOST;
        }
        // Rationalized (p_after - p)/p, including losses smaller than an ULP of gamma.
        const double after_p2 = ((energy - 1.) - loss) * ((energy + 1.) - loss);
        const double dp = loss * (loss - 2. * energy) / (p2 * (1. + sqrt(after_p2 / p2)));
        kick[0] = -loss;
        kick[1] = px * dp;
        kick[2] = py * dp;
        if (first) {
#ifdef XTRACK_SYNRAD_SCALE_SAME_AS_FIRST
            first[0] = dp;
#else
            for (int j = 0; j < 3; ++j) first[j] = kick[j];
#endif
        }
    }
    if (!(-kick[0] < energy - 1.)) {
        LocalParticle_set_state(part, XT_LOST_ALL_E_IN_SYNRAD);
        return RF_MODEL_LOST;
    }
    if (record_mean && (kick[0] < 0. || second_moment > 0.)) {
        const double mass = LocalParticle_get_mass0(part)
                          * (LocalParticle_get_charge_ratio(part) / LocalParticle_get_chi(part));
        const double after = energy + kick[0];
        track_rf_radiation_record(effects, -kick[0] * mass,
                                  sqrt((after - 1.) * (after + 1.)) * LocalParticle_get_mass0(part)
                                  / LocalParticle_get_p0c(part) - 1., second_moment);
    }
    // Apply the kinetic recoil directly to the canonical state, at fixed position.
    // Carry the unrepresented part of each kick to the next cell.
    for (int j = 0; j < 3; ++j) {
        const int i = j == 0 ? 5 : j + 2;
        const double pending = kick[j] + effects->recoil_residual[j];
        const double before = canonical[i];
        canonical[i] += pending;
        effects->recoil_residual[j] = pending - (canonical[i] - before);
    }
    return RF_MODEL_OK;
}

#endif
#endif
