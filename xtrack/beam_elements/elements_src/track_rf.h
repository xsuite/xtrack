// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2023.                 //
// ######################################### //
#ifndef XTRACK_TRACK_RF_H
#define XTRACK_TRACK_RF_H

#include "xtrack/headers/track.h"
#include "xtrack/beam_elements/elements_src/absolute_rf_phase.h"
#include "xtrack/beam_elements/elements_src/track_magnet_drift.h"
#include "xtrack/beam_elements/elements_src/track_magnet_edge.h"
#include "xtrack/beam_elements/elements_src/track_magnet_configure.h"
#include "xtrack/beam_elements/elements_src/integrator.h"
#include "xtrack/beam_elements/elements_src/track_rf_field.h"
#include "xtrack/beam_elements/elements_src/track_rf_edge.h"
#include "xtrack/beam_elements/elements_src/track_rf_phase_resolved.h"
#include "xtrack/beam_elements/elements_src/track_rf_phase_averaged.h"
#include "xtrack/beam_elements/elements_src/track_rf_paraxial.h"
#include "xtrack/beam_elements/elements_src/track_rf_frozen.h"

#ifndef VSWAP
    #define VSWAP(a, b) { double tmp = a; a = b; b = tmp; }
#endif

// RF element or slice settings.
typedef struct {
    double weight, slice_offset;
    double length;
    double voltage, frequency, harmonic;
    // phase + lag + phase_taper + lag_taper, in radians.
    double phase;
    double counter_wave_amplitude, counter_wave_phase;
    int64_t n_cells, radial_order;
    int64_t edge_entry_active, edge_exit_active;
    // Nonzero when the line orientation mirrors the parent RF field.
    int64_t rf_reversed;
    int64_t absolute_time, num_kicks, model, integrator;
    // Uniform static fields: ks [1/m], integrated knl and ksl; order -1 without multipoles.
    double ks;
    GPUGLMEM const double *knl, *ksl;
    int64_t order;
    double multipole_scale;
    // Radiation: 0 none, 1 mean, 2 quantum, 3 quantum-kick; the element's record.
    int64_t radiation_flag;
    SynchrotronRadiationRecordData record;
    // Harmonic wave numbers [1/m] and amplitudes. calibration_beta fixes
    // the crest voltage rating. Use the table while length, wave numbers and
    // amplitudes match table_key.
    int64_t num_harmonics, table_points;
    GPUGLMEM const double *wave_numbers, *amplitudes_re, *amplitudes_im, *table, *table_key;
    double calibration_beta, table_z0, table_dz, harmonic_half_waves;
} RFSettings;

// Cache the calibrated parent, its face moments and Gauss nodes per CPU thread.
// With element settings fixed per call, frequency, mass0 and q0 key the cache.
typedef struct {
    int valid;
    double frequency, mass0, q0;
    RFSource source;
    RFEdgeMoments face[2];
    RFGaussCache gauss;
} RFSourceCache;

// Static multipole fringe and solenoid vector potential at an RF element face.
GPUFUN
void track_rf_magnet_face(
    LocalParticle* part0,
    const int is_exit,
    const int backtrack,
    const double length,
    const int64_t order,
    GPUGLMEM const double* knl,
    GPUGLMEM const double* ksl,
    const double factor_knl_ksl,
    const double ks
) {
    const double knorm[] = {0., 0., 0., 0.};
    const double kskew[] = {0., 0., 0., 0.};
    track_magnet_edge_particles(part0, 1, is_exit, 0., knorm, kskew, 3, knl, ksl, factor_knl_ksl,
                                order, NULL, NULL, 0., -1, ks, 0., 0., length, 0., 0., 0.,
                                backtrack ? -1. : 1.);
}

// The automatic RF mesh resolves the spatial harmonics and reference phase slip.
GPUFUN
int64_t track_rf_model_cells(const RFSettings* el, double frequency,
                             double voltage_over_energy, double kappa, double nominal_gain,
                             double inverse_beta_z) {
    if (el->num_kicks > 0) return el->num_kicks;
    if (el->model == RF_MODEL_FROZEN) {
        const double entry = sqrt(1. + kappa * kappa);
        const double slow = fmin(entry, entry + nominal_gain);
        const double p2 = (slow - 1.) * (slow + 1.);
        if (!(p2 > 0.)) return 1;
        // Frozen kick and gain error estimates scale as (A/6 + A R/4 + R^2/8)/n^2.
        // A = k L V/p^3 and R = V E/p^2 at the slowest nominal end,
        // with V the crest energy gain in m c^2.
        const double crest = voltage_over_energy * entry;
        const double advance =
            2. * PI * frequency / C_LIGHT * el->length * crest / (p2 * sqrt(p2));
        const double change = crest * slow / p2;
        return (int64_t)fmax(1., ceil(sqrt((advance / 6. + advance * change / 4.
                                            + change * change / 8.) / 1.e-4)));
    }
    const double half_wave = frequency > 0. ? .5 * C_LIGHT / frequency : 0.;
    double half_waves = fmax(half_wave > 0. ? el->length / half_wave : 0., (double)el->n_cells);
    if (half_wave > 0.)
        half_waves = fmax(half_waves, el->length / half_wave * (inverse_beta_z - 1.));
    half_waves = fmax(half_waves, el->harmonic_half_waves);
    if (el->model == RF_MODEL_PHASE_AVERAGED || el->model == RF_MODEL_PARAXIAL) {
        const double per_half =
            el->model == RF_MODEL_PARAXIAL && el->counter_wave_amplitude > 0. ? 4. : 2.;
        const int64_t cells = half_waves > .5 ? (int64_t)ceil(per_half * half_waves) : 1;
        if (el->model == RF_MODEL_PHASE_AVERAGED) return cells;
        // The paraxial kick error scales as (dE/E per step)^2.
        return (int64_t)fmax(fmax((double)cells, 8.), ceil(voltage_over_energy / .02));
    }
    if (el->integrator == RF_INTEGRATOR_ADAPTIVE)
        return (int64_t)fmax(48., ceil(12. * half_waves));
    return (int64_t)fmax(64., ceil(16. * half_waves));
}

// A slice traverses the parent field and includes only its external faces.
// Commit the orbit on success; otherwise mark the particle lost.
GPUFUN
void track_rf_model_single_particle(const RFSettings* el, LocalParticle* part,
                                    RFMagnusCache* cache, RFReferenceReplay* replay,
                                    RFSourceCache* source_cache) {
    if (!(isfinite(el->length) && el->length > 0.) || el->num_kicks < 0
            || ((el->integrator == INTEGRATOR_GAUSS4 || el->integrator == INTEGRATOR_GAUSS6
                  || el->integrator == INTEGRATOR_GAUSS8)
                  && el->model != RF_MODEL_PHASE_RESOLVED)
            || ((el->integrator == RF_INTEGRATOR_UNIFORM || el->integrator == RF_INTEGRATOR_YOSHIDA4)
                  && el->model == RF_MODEL_PHASE_RESOLVED)) {
        LocalParticle_kill_particle(part, XT_RF_MODEL_NOT_SUPPORTED);
        return;
    }
    int status = RF_MODEL_OK;
    const double mass0 = LocalParticle_get_mass0(part);
    const double q0 = LocalParticle_get_q0(part);
    const double beta0 = LocalParticle_get_beta0(part);
    const double chi = LocalParticle_get_chi(part);
    // Xtrack scales reference momentum by the particle's mass ratio, so
    // p0/(m c) = p0c/mass0. Q = q0 chi is the charge-to-mass factor.
    const double p0c = LocalParticle_get_p0c(part);
    const double kappa = p0c / mass0;
    const double Q = q0 * chi;
    const double charge_ratio = LocalParticle_get_charge_ratio(part);
    const double mass_ratio = chi != 0. ? charge_ratio / chi : -1.;
    const int neutral_species = chi == 0. && charge_ratio == 0.;
    if (!(isfinite(mass0) && mass0 > 0. && isfinite(q0) && isfinite(kappa)
          && kappa > 0. && isfinite(beta0) && beta0 > 0. && beta0 <= 1. && isfinite(Q)
          && (neutral_species || (isfinite(mass_ratio) && mass_ratio > 0.))))
        status = RF_MODEL_ARGUMENT;
    const xt_float_or_tpsa one_plus_delta = 1. + LocalParticle_get_delta(part);
    if (status == RF_MODEL_OK && !track_rf_scalar_finite(one_plus_delta))
        status = RF_MODEL_NONFINITE;
    if (status == RF_MODEL_OK && xt_float_or_tpsa_const_part(one_plus_delta) <= 0.)
        status = RF_MODEL_DOMAIN;

    // No Lorentz force, radiation or BMT rotation for neutral particles.
    // A neutral reference cannot define nonzero normalized magnetic strengths.
    if (status == RF_MODEL_OK && (q0 == 0. || neutral_species)) {
        if (q0 == 0.) {
            if (el->ks != 0.) status = RF_MODEL_ARGUMENT;
            for (int64_t m = 0; m <= el->order; ++m)
                if ((el->knl && el->knl[m] != 0.) || (el->ksl && el->ksl[m] != 0.))
                    status = RF_MODEL_ARGUMENT;
        }
        const xt_float_or_tpsa px = LocalParticle_get_px(part), py = LocalParticle_get_py(part);
        const xt_float_or_tpsa square = one_plus_delta * one_plus_delta - px * px - py * py;
        if (status == RF_MODEL_OK && !track_rf_scalar_finite(square)) status = RF_MODEL_NONFINITE;
        if (status == RF_MODEL_OK && !(xt_float_or_tpsa_const_part(square) > 0.))
            status = RF_MODEL_DOMAIN;
        if (status == RF_MODEL_OK) {
            const double direction = LocalParticle_check_track_flag(part, XS_FLAG_BACKTRACK) ? -1. : 1.;
            track_exact_drift_single_particle(part, direction * el->weight * el->length);
            if (el->ks != 0.) {
                LocalParticle_set_ax(part, 0.);
                LocalParticle_set_ay(part, 0.);
            }
            return;
        }
    }

    // Harmonic-locked frequency follows the reference revolution time.
    double frequency = el->frequency;
    if (el->harmonic != 0.) {
        if (!(part->line_length > 0.)) status = RF_MODEL_ARGUMENT;
        else frequency += el->harmonic * beta0 * C_LIGHT / part->line_length;
    }

    // Pi-mode cells fix the spatial wave number; the crest voltage is
    // calibrated at their phase velocity, capped at c.
    double wave_number = 2. * PI * frequency / C_LIGHT, calibration_beta = 1.;
    if (el->n_cells > 0) {
        wave_number = PI * (double)el->n_cells / el->length;
        const double synchronous = frequency * 2. * el->length / (C_LIGHT * (double)el->n_cells);
        if (synchronous < 1. && el->voltage != 0.) calibration_beta = synchronous;
    }

    RFSource source;
    if (status == RF_MODEL_OK && source_cache && source_cache->valid
            && frequency == source_cache->frequency && mass0 == source_cache->mass0
            && q0 == source_cache->q0) {
        source = source_cache->source;
    }
    else if (status == RF_MODEL_OK && el->num_harmonics > 0) {
        // Only "_phase-resolved" tracks space harmonics.
        if (el->model != RF_MODEL_PHASE_RESOLVED) status = RF_MODEL_ARGUMENT;
        else
            status = track_rf_field_prepare_harmonics(
                frequency, el->voltage, el->length, el->phase, el->calibration_beta, mass0, q0,
                el->num_harmonics, el->wave_numbers, el->amplitudes_re, el->amplitudes_im,
                &source);
        // Reuse the table only if the live length and harmonic coefficients
        // match its build inputs. Otherwise evaluate the harmonic sum.
        if (status == RF_MODEL_OK && el->table) {
            const int64_t n = el->num_harmonics;
            int valid = el->length == el->table_key[0];
            for (int64_t m = 0; m < n && valid; ++m)
                valid = el->wave_numbers[m] == el->table_key[1 + m]
                        && el->amplitudes_re[m] == el->table_key[1 + n + m]
                        && el->amplitudes_im[m] == el->table_key[1 + 2 * n + m];
            if (valid) {
                source.table = el->table;
                source.table_points = el->table_points;
                source.table_z0 = el->table_z0;
                source.table_dz = el->table_dz;
            }
        }
        if (status == RF_MODEL_OK && source_cache) {
            source_cache->source = source;
            source_cache->frequency = frequency;
            source_cache->mass0 = mass0;
            source_cache->q0 = q0;
            // Recalibration invalidates the face moments and Gauss nodes.
            source_cache->face[0].valid = source_cache->face[1].valid = 0;
            source_cache->gauss.ready_steps = 0;
            source_cache->valid = 1;
        }
    }
    else if (status == RF_MODEL_OK)
        status = track_rf_field_prepare(frequency, el->voltage, el->length, el->phase,
                                        el->counter_wave_amplitude, el->counter_wave_phase,
                                        calibration_beta, wave_number, mass0, q0, &source);

    // Backtracking inverts the map for the selected field orientation.
    const int reverse = LocalParticle_check_track_flag(part, XS_FLAG_BACKTRACK);
    const double direction = reverse ? -1. : 1.;
    // Slice offsets measured from the parent entrance in line order.
    const double start = el->slice_offset, end = el->slice_offset + el->weight * el->length;
    const int entry_face = el->edge_entry_active && start <= 1e-9 * el->length;
    const int exit_face = el->edge_exit_active && end >= (1. - 1e-9) * el->length;
    xt_float_or_tpsa q[6], absolute_phase = 0., z = 0., z_start = 0., z_end = 0.;
    double anomaly = 0., spin[3] = {0., 0., 0.};
    RFEffects effects = {NULL, 0.};
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    double recoil_residual[3] = {0., 0., 0.};
#endif

    if (status == RF_MODEL_OK) {
        source.radial_order = el->radial_order;
        // A reversed line uses P(-Z): negate the harmonic wave numbers. For two waves,
        // P(-Z) = exp(-i counter_phase) [backward exp(i carrier Z)
        //                               + forward exp(-i(carrier Z - counter_phase))].
        if (el->rf_reversed) {
            source.mirror = -1.;
            if (source.num_harmonics == 0) {
                const xt_float_or_tpsa forward = source.forward;
                source.forward = source.backward;
                source.backward = forward;
                source.clock_origin += source.counter_phase;
                source.counter_phase = -source.counter_phase;
            }
        }
        source.reference_beta = beta0;
        source.magnetic_scale = p0c / (q0 * mass0);
        source.ks = el->ks;
        if (el->order >= 0) {
            source.order = el->order;
            source.knl = el->knl;
            source.ksl = el->ksl;
            source.multipole_scale = el->multipole_scale;
        }
        source.freeze_energy = LocalParticle_check_track_flag(part, XS_FLAG_KILL_CAVITY_KICK)
                               || XT_LP_IS_FROZEN(delta) || XT_LP_IS_FROZEN(pzeta);
        source.freeze_zeta = XT_LP_IS_FROZEN(zeta);
        source.freeze_x = XT_LP_IS_FROZEN(x);
        source.freeze_px = XT_LP_IS_FROZEN(px);
        source.freeze_y = XT_LP_IS_FROZEN(y);
        source.freeze_py = XT_LP_IS_FROZEN(py);

#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
        spin[0] = LocalParticle_get_spin_x(part);
        spin[1] = LocalParticle_get_spin_y(part);
        spin[2] = LocalParticle_get_spin_z(part);
        if (spin[0] != 0. || spin[1] != 0. || spin[2] != 0.) {
            anomaly = LocalParticle_get_anomalous_magnetic_moment(part);
            if (!isfinite(anomaly) || !isfinite(spin[0]) || !isfinite(spin[1])
                || !isfinite(spin[2]))
                status = RF_MODEL_ARGUMENT;
            effects.spin = spin;
            effects.anomaly = anomaly;
        }
        // Radiation is applied only on forward traversal, as for magnets.
        if (!reverse && el->radiation_flag > 0) {
            effects.part = part;
            effects.radiation_flag = el->radiation_flag;
            effects.record = el->record;
            effects.recoil_residual = recoil_residual;
#ifdef XTRACK_SYNRAD_SCALE_SAME_AS_FIRST
            const int same_as_first = 1;
#else
            const int same_as_first =
                LocalParticle_check_track_flag(part, XS_FLAG_SR_KICK_SAME_AS_FIRST);
#endif
            if (el->radiation_flag == 1 && same_as_first) {
#if defined(XO_CONTEXT_CPU_SERIAL)
                if (LocalParticle_get__num_active_particles(part) > 1)
                    effects.reference_replay = replay;
#else
                status = RF_MODEL_ARGUMENT;
#endif
            }
        }
#endif

        // The RF phase offset belongs to clock_origin. Initialize the
        // integrated flight time T = (Z + half_span - k zeta)/beta0 here.
        z_start = source.k * (reverse ? end : start) - source.half_span;
        z_end = source.k * (reverse ? start : end) - source.half_span;
        z = z_start;
        if (el->absolute_time) {
            // All slices share the phase origin at the parent entrance.
            // Wrap the constant phase and retain the TPSA dependence on s.
            const xt_float_or_tpsa entry_s = LocalParticle_get_s(part)
                                             - (reverse ? end : start);
            const double entry_s0 = xt_float_or_tpsa_const_part(entry_s);
            const double absolute_phase0 = absolute_rf_phase(part, frequency,
                entry_s0 / (beta0 * C_LIGHT));
            const double origin0 = xt_float_or_tpsa_const_part(source.clock_origin);
            source.clock_origin = (source.clock_origin - origin0) + atan2(sin(origin0), cos(origin0));
            absolute_phase = source.k * (entry_s - entry_s0) / beta0
                             + atan2(sin(absolute_phase0), cos(absolute_phase0));
            source.clock_origin += absolute_phase;
        }
        q[0] = source.k * LocalParticle_get_x(part);
        q[1] = source.k * LocalParticle_get_y(part);
        q[2] = (z + source.half_span) / beta0
               - source.k * LocalParticle_get_zeta(part) / beta0;
        // Xtrack px, py are canonical in units of p0. Inside a solenoid the
        // kinetic components are px - ax, py - ay. The RF gauge changes at the planes.
        q[3] = kappa * LocalParticle_get_px(part);
        q[4] = kappa * LocalParticle_get_py(part);
        const xt_float_or_tpsa momentum = kappa * one_plus_delta;
        q[5] = sqrt(1. + momentum * momentum);
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
        // Retain sub-ULP momentum and energy offsets in forming the absolute state.
        if (effects.radiation_flag > 0) {
            const double p_error = fma(kappa, one_plus_delta, -momentum)
                + kappa * (LocalParticle_get_delta(part) - (one_plus_delta - 1.));
            const double p2 = momentum * momentum, e2 = 1. + p2;
            const double e2_error = fma(momentum, momentum, -p2)
                + (p2 >= 1. ? 1. - (e2 - p2) : p2 - (e2 - 1.));
            recoil_residual[0] = (fma(-q[5], q[5], e2) + e2_error
                                  + p_error * (2. * momentum + p_error)) / (2. * q[5]);
        }
#endif
    }

    // Nominal on-axis reference gain for the frozen map.
    xt_float_or_tpsa nominal_gain = 0.;
    if (status == RF_MODEL_OK && el->model == RF_MODEL_FROZEN)
        nominal_gain = fabs(q0) * el->voltage / mass0
                       * sin(el->phase + absolute_phase);
    const double voltage_over_energy = fabs(q0 * el->voltage) / sqrt(mass0 * mass0 + p0c * p0c);
    int64_t cells = 1;
    if (status == RF_MODEL_OK) {
        double inverse_beta_z = 1. / beta0;
        double slow_momentum = kappa;
        const int phase_resolved_magnet = el->num_kicks == 0 && el->model == RF_MODEL_PHASE_RESOLVED
                                        && (el->ks != 0. || el->order >= 1);
        if (el->num_kicks == 0 && (!source.freeze_zeta || phase_resolved_magnet)) {
            // Reference-based mesh: allow 5% momentum margin and crest energy loss,
            // with a floor of 25% of reference momentum. This estimates resolution,
            // not an aperture; use num_kicks for more extreme trajectories.
            const double slow = fmax(sqrt(1. + .95 * .95 * kappa * kappa)
                                      - fabs(Q * el->voltage / mass0),
                                      sqrt(1. + .25 * .25 * kappa * kappa));
            if (slow > 1.) {
                slow_momentum = sqrt((slow - 1.) * (slow + 1.));
                if (!source.freeze_zeta)
                    inverse_beta_z = fmax(inverse_beta_z, slow / slow_momentum);
            }
        }
        int64_t parent_cells = track_rf_model_cells(el, frequency, voltage_over_energy, kappa,
                                        xt_float_or_tpsa_const_part(nominal_gain), inverse_beta_z);
        const int reduced_magnet = el->num_kicks == 0 && el->model != RF_MODEL_PHASE_RESOLVED
                                && (el->voltage != 0. || effects.radiation_flag > 0 || effects.spin);
        if (phase_resolved_magnet || reduced_magnet) {
            const double scale = fabs(chi) * kappa / slow_momentum;
            const double quadrupole = el->order >= 1 ? hypot(
                track_rf_magnet_coefficient(&source, 1, 0),
                track_rf_magnet_coefficient(&source, 1, 1)) : 0.;
            const double advance = sqrt(scale * quadrupole * el->length)
                                   + scale * fabs(el->ks) * el->length;
            if (phase_resolved_magnet) {
                // Resolve the solenoid rotation and the linear quadrupole scale on the parent mesh.
                const double per_half = el->integrator == RF_INTEGRATOR_ADAPTIVE ? 12. : 16.;
                parent_cells = (int64_t)fmax((double)parent_cells, ceil(per_half * advance / PI));
            }
            else {
                // The reduced maps sample radiation near the kick and use net body kicks for spin.
                parent_cells = (int64_t)fmax((double)parent_cells, ceil(advance / .05));
            }
        }
        cells = (int64_t)fmax(1., ceil(el->weight * (double)parent_cells - 1e-9));
    }
#if defined(XO_CONTEXT_CPU_SERIAL) && !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    if (status == RF_MODEL_OK && effects.reference_replay) {
        replay->cell_index = 0;
        if (part->ipart == 0) {
            if (cells <= 0 || (uint64_t)cells > SIZE_MAX / (3 * sizeof(double)))
                status = RF_MODEL_ARGUMENT;
            else {
                replay->kicks = (double*)malloc((size_t)cells * 3 * sizeof(double));
                if (replay->kicks == NULL) status = RF_MODEL_ARGUMENT;
                else replay->cells = cells;
            }
        }
        else if (!replay->ready || replay->cells != cells)
            status = RF_MODEL_ARGUMENT;
    }
#endif
    const RFEffects* turn = effects.spin || effects.radiation_flag > 0 ? &effects : NULL;
    const int first_face = reverse ? exit_face : entry_face;
    const int last_face = reverse ? entry_face : exit_face;

    if (status == RF_MODEL_OK && el->model == RF_MODEL_FROZEN) {
        RFFrozen frozen;
        frozen.voltage = copysign(1., q0) * Q * el->voltage / mass0;
        frozen.nominal_momentum = kappa;
        frozen.nominal_gain = nominal_gain;
        frozen.phase = el->phase + absolute_phase;
        frozen.levels = el->integrator == RF_INTEGRATOR_YOSHIDA4   ? 1
                        : el->integrator == RF_INTEGRATOR_YOSHIDA6 ? 2
                        : el->integrator == RF_INTEGRATOR_YOSHIDA8 ? 3
                                                                   : 0;
        frozen.Q = Q;
        frozen.solenoid = Q * source.magnetic_scale * source.ks;
        frozen.gradient = 0.;
        if (source.order >= 1 && xt_float_or_tpsa_is_zero(frozen.solenoid))
            frozen.gradient = Q * source.magnetic_scale
                              * track_rf_magnet_coefficient(&source, 1, 0) / source.length;
        const double entrance = start <= 1e-9 * el->length ? 0. : start / el->length;
        const double exit = end >= (1. - 1e-9) * el->length ? 1. : end / el->length;
        xt_float_or_tpsa next[6];
        if (!track_rf_scalar_finite(frozen.nominal_gain)) status = RF_MODEL_NONFINITE;
        else
            status = track_rf_frozen_interval(q, &source, &frozen, cells,
                                              (int)el->edge_entry_active,
                                              (int)el->edge_exit_active, entrance, exit,
                                              reverse, turn, next);
        if (status == RF_MODEL_OK)
            for (int j = 0; j < 6; ++j) q[j] = next[j];
        z = z_end;
    }
    else if (status == RF_MODEL_OK
             && (el->model == RF_MODEL_PHASE_AVERAGED || el->model == RF_MODEL_PARAXIAL)) {
        // These reduced maps couple the transverse coordinates, so freezing
        // any of them is unsupported.
        if (source.freeze_x || source.freeze_px || source.freeze_y || source.freeze_py)
            status = RF_MODEL_ARGUMENT;
        else if (el->model == RF_MODEL_PHASE_AVERAGED)
            status = track_rf_phase_averaged_body(
                q, z_start, z_end, cells, el->integrator, reverse, first_face, last_face,
                kappa, Q, &source, turn);
        else
            status = track_rf_paraxial_body(q, z_start, z_end, cells, el->integrator, reverse,
                                            first_face, last_face, kappa, Q, &source, turn,
                                            cache);
        z = z_end;
    }
    else if (status == RF_MODEL_OK) {
        // The parent entrance has jump +1 and the parent exit has jump -1.
        // The separate flow sign selects the forward or inverse face map.
        if (first_face)
            status = track_rf_edge_hard(q, &source, Q, z, direction, direction, turn,
                                        source_cache ? &source_cache->face[reverse ? 1 : 0] : NULL);
        else
            track_rf_edge_open(q, &source, Q, z, 1);
        if (status == RF_MODEL_OK)
            status = track_rf_phase_resolved_body(q, &z, (z_end - z_start) / cells, cells,
                                                  el->integrator, Q, &source, turn,
                                                  source_cache ? &source_cache->gauss : NULL);
        // Evaluate the exit plane at its exact location, not the rounded sum of steps.
        if (status == RF_MODEL_OK) {
            z = z_end;
            if (last_face)
                status = track_rf_edge_hard(q, &source, Q, z, -direction, direction, turn,
                                            source_cache ? &source_cache->face[reverse ? 0 : 1] : NULL);
            else
                track_rf_edge_open(q, &source, Q, z, 0);
        }
    }
    xt_float_or_tpsa result[6];
    // At the end plane, check the mass shell with kinetic momenta, then
    // return canonical px and py in units of p0 and recover zeta from T.
    if (status == RF_MODEL_OK) {
        const xt_float_or_tpsa gauge = .5 * Q * source.magnetic_scale * source.ks / source.k;
        const xt_float_or_tpsa px = q[3] + gauge * q[1], py = q[4] - gauge * q[0];
        const xt_float_or_tpsa square = (q[5] - 1.) * (q[5] + 1.) - px * px - py * py;
        if (!(xt_float_or_tpsa_const_part(q[5]) > 1.)
            || !(xt_float_or_tpsa_const_part(square) > 0.))
            status = RF_MODEL_DOMAIN;
    }
    if (status == RF_MODEL_OK) {
        result[0] = q[0] / source.k;
        result[1] = q[3] / kappa;
        result[2] = q[1] / source.k;
        result[3] = q[4] / kappa;
        result[4] = beta0 / source.k * ((z + source.half_span) / beta0 - q[2]);
        result[5] = sqrt((q[5] - 1.) * (q[5] + 1.)) / kappa - 1.;
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
        if (effects.radiation_flag > 0) {
            // Avoid cancellation in delta; retain the compensated recoil.
            const double p = sqrt((q[5] - 1.) * (q[5] + 1.)), p02 = kappa * kappa;
            result[1] += recoil_residual[1] / kappa;
            result[3] += recoil_residual[2] / kappa;
            result[5] = (fma(q[5], q[5], -p02) - 1. - fma(kappa, kappa, -p02)
                + recoil_residual[0] * (2. * q[5] + recoil_residual[0])) / (kappa * (p + kappa));
        }
#endif
        if (!track_rf_vector_finite(result, 6)) status = RF_MODEL_NONFINITE;
    }

#if defined(XO_CONTEXT_CPU_SERIAL) && !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    if (status == RF_MODEL_OK && effects.reference_replay) {
        if (replay->cell_index != cells) status = RF_MODEL_ARGUMENT;
        else if (part->ipart == 0) replay->ready = 1;
    }
#endif
    if (status == RF_MODEL_OK) {
        LocalParticle_set_x(part, result[0]);
        LocalParticle_set_px(part, result[1]);
        LocalParticle_set_y(part, result[2]);
        LocalParticle_set_py(part, result[3]);
        LocalParticle_set_zeta(part, result[4]);
        LocalParticle_update_delta(part, result[5]);
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
        if (effects.radiation_flag > 0) {
            const double d = result[5] * (2. + result[5]);
            LocalParticle_set_pzeta(part, d / (1. + sqrt(1. + beta0 * beta0 * d)));
        }
#endif
        LocalParticle_add_to_s(part, direction * el->weight * el->length);
        if (el->ks != 0.) {
            const double gauge = .5 * chi * el->ks;
            LocalParticle_set_ax(part, -gauge * result[2]);
            LocalParticle_set_ay(part, gauge * result[0]);
        }
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
        if (effects.spin) {
            LocalParticle_set_spin_x(part, spin[0]);
            LocalParticle_set_spin_y(part, spin[1]);
            LocalParticle_set_spin_z(part, spin[2]);
        }
#endif
    }
    // An unresolved forward trajectory need not be a physical turning point.
    else if (status != RF_MODEL_LOST)
        LocalParticle_kill_particle(part, XT_RF_MODEL_NOT_SUPPORTED);
}


GPUFUN
void track_rf_kick_single_particle(
    LocalParticle* part,
    double voltage,
    double frequency,
    double harmonic,
    double lag,
    double phase,
    double transverse_voltage,
    double transverse_lag,
    double transverse_phase,
    int64_t absolute_time,
    int64_t order,
    double factor_knl_ksl,
    GPUGLMEM const double* knl,
    GPUGLMEM const double* ksl,
    GPUGLMEM const double* pn,
    GPUGLMEM const double* ps,
    GPUGLMEM const double* phase_n,
    GPUGLMEM const double* phase_s,
    const uint8_t kill_energy_kick
){

    double phase0 = 0;

    double const beta0 = LocalParticle_get_beta0(part);

    if (harmonic != 0) {
        double const line_length = part->line_length;
        double const t_rev0 = line_length / (beta0 * C_LIGHT);
        frequency += (harmonic / t_rev0);
    }

#ifndef XTRACK_TPSA_TRACK
    // Absolute-time cavities are native-only.
    if (absolute_time == 1) {
        double const s = LocalParticle_get_s(part);
        phase0 += absolute_rf_phase(part, frequency, s / (beta0 * C_LIGHT));
    }
#endif

    xt_float_or_tpsa const zeta  = LocalParticle_get_zeta(part);
    double const q = fabs(LocalParticle_get_q0(part)) * LocalParticle_get_charge_ratio(part);
    xt_float_or_tpsa const tau = zeta / beta0;

    xt_float_or_tpsa const energy_kick = q * voltage
        * sin(phase0 + DEG2RAD * lag + phase
              - (2.0 * PI) / C_LIGHT * frequency * tau);

    double rfmultipole_energy_kick = 0;
#ifndef XTRACK_TPSA_TRACK
    // rfmultipole kick reads x,y as doubles; only RFMultipole/CrabCavity use order>=0.
    // A plain Cavity passes order=-1 (inactive), so the TPSA flavor omits this block.
    if (order >= 0) {

        double dpx = 0.0;
        double dpy = 0.0;
        double dptr = 0.0;
        double zre = 1.0;
        double zim = 0.0;
        double factorial = 1.0;

        double const x = LocalParticle_get_x(part);
        double const y = LocalParticle_get_y(part);
        double const p0c = LocalParticle_get_p0c(part);

        for (int64_t kk = 0; kk <= order; kk++)
        {

            if (kk>0){
                factorial *= kk;
            }

            double const pn_kk = phase0 + DEG2RAD * pn[kk] + phase_n[kk] - (2.0 * PI) / C_LIGHT * frequency * tau;
            double const ps_kk = phase0 + DEG2RAD * ps[kk] + phase_s[kk] - (2.0 * PI) / C_LIGHT * frequency * tau;

            double bal_n_kk = factor_knl_ksl * knl[kk]/factorial;
            double bal_s_kk = factor_knl_ksl * ksl[kk]/factorial;

            double const cn = cos(pn_kk);
            double const cs = cos(ps_kk);
            double const sn = sin(pn_kk);
            double const ss = sin(ps_kk);

            dpx += cn * (bal_n_kk * zre) - cs * (bal_s_kk * zim);
            dpy += cs * (bal_s_kk * zre) + cn * (bal_n_kk * zim);

            double const zret = zre * x - zim * y;
            zim = zim * x + zre * y;
            zre = zret;

            // Integrate the transverse multipole: the potential has (kk+1)!.
            dptr += (sn * (bal_n_kk * zre) - ss * (bal_s_kk * zim)) / (kk + 1);
        }

        // knl/ksl already include the reference charge through the rigidity.
        rfmultipole_energy_kick = - LocalParticle_get_charge_ratio(part)
            * (frequency * (2.0 * PI / C_LIGHT) * p0c) * dptr;
        double const chi    = LocalParticle_get_chi(part);

        double const px_kick = - chi * dpx;
        double const py_kick =   chi * dpy;

        LocalParticle_add_to_px(part, px_kick);
        LocalParticle_add_to_py(part, py_kick);

    }

    if (transverse_voltage != 0) {
        double dpx = 0.0;
        double dpy = 0.0;
        double dptr = 0.0;
        double zre = 1.0;
        double zim = 0.0;

        double const x = LocalParticle_get_x(part);
        double const y = LocalParticle_get_y(part);
        double const p0c = LocalParticle_get_p0c(part);

        double const pn_kk = phase0 + DEG2RAD * (transverse_lag + 90.)
                           + transverse_phase
                           - (2.0 * PI) / C_LIGHT * frequency * tau;
        double const k0l = fabs(LocalParticle_get_q0(part)) * transverse_voltage / p0c;

        double bal_n_kk = k0l;

        double const cn = cos(pn_kk);
        double const sn = sin(pn_kk);

        dpx += cn * (bal_n_kk * zre);
        dpy += cn * (bal_n_kk * zim);

        double const zret = zre * x - zim * y;
        zim = zim * x + zre * y;
        zre = zret;

        dptr += sn * (bal_n_kk * zre);

        // The reference charge is already included in k0l.
        rfmultipole_energy_kick += - LocalParticle_get_charge_ratio(part)
            * (frequency * (2.0 * PI / C_LIGHT) * p0c) * dptr;
        double const chi    = LocalParticle_get_chi(part);

        double const px_kick = - chi * dpx;
        double const py_kick =   chi * dpy;

        LocalParticle_add_to_px(part, px_kick);
        LocalParticle_add_to_py(part, py_kick);

    }
#endif  // XTRACK_TPSA_TRACK (rfmultipole + transverse-kick blocks)


    if (!kill_energy_kick) {
        #ifdef XTRACK_CAVITY_PRESERVE_ANGLE
        LocalParticle_add_to_energy(part, energy_kick + rfmultipole_energy_kick, 0);
        #else
        LocalParticle_add_to_energy(part, energy_kick + rfmultipole_energy_kick, 1);
        #endif
    }

}


GPUFUN
void track_rf_body_single_particle(
    LocalParticle* part,
    double length,
    double voltage,
    double frequency,
    double harmonic,
    double lag,
    double phase,
    double transverse_voltage,
    double transverse_lag,
    double transverse_phase,
    int64_t absolute_time,
    int64_t order,
    double factor_knl_ksl,
    GPUGLMEM const double* knl,
    GPUGLMEM const double* ksl,
    GPUGLMEM const double* pn,
    GPUGLMEM const double* ps,
    GPUGLMEM const double* phase_n,
    GPUGLMEM const double* phase_s,
    const int64_t num_kicks,
    const int8_t drift_model,
    const int8_t integrator,
    const uint8_t kill_energy_kick
) {

    #define RF_KICK(part, kick_weight) \
        track_rf_kick_single_particle(\
            part, voltage * (kick_weight), frequency, harmonic, lag, phase,\
            transverse_voltage * (kick_weight), transverse_lag, transverse_phase,\
            absolute_time, order, \
            factor_knl_ksl * (kick_weight), knl, ksl, pn, ps, phase_n, phase_s,\
            kill_energy_kick\
        )

    #define RF_DRIFT(part, dlength) \
        track_magnet_drift_single_particle(\
            part, (dlength), 0., 0., 0., 0., 0., 0., drift_model\
        )

    // Longitudinal RF kicks do not radiate.
    #define WITH_RF_RADIATION(ll, code)\
        {\
            code;\
        }

    RUN_INTEGRATOR(
        integrator, length, num_kicks, part,
        RF_DRIFT, RF_KICK, WITH_RF_RADIATION
    );


    #undef RF_KICK
    #undef RF_DRIFT
    #undef WITH_RF_RADIATION

}

// Per-call, per-thread RF caches.
GPUFUN
void track_rf_settings_particles(LocalParticle* part0, const RFSettings* rf) {
    RFMagnusCache cache;
    RFReferenceReplay replay = {NULL, 0, 0, 0};
    track_rf_magnus_cache_init(&cache);
    RFSourceCache* source_cache = NULL;
#if !defined(XTRACK_TPSA_TRACK) && (defined(XO_CONTEXT_CPU_SERIAL) || defined(XO_CONTEXT_CPU_OPENMP))
    RFSourceCache prepared = {0};
#if defined(XO_CONTEXT_CPU_SERIAL)
    prepared.gauss.enabled = LocalParticle_get__num_active_particles(part0) > 1;
#else
    prepared.gauss.enabled = part0->endpart - part0->ipart > 1;
#endif
    if (rf->num_harmonics > 0) source_cache = &prepared;
#endif
    START_PER_PARTICLE_BLOCK(part0, part);
        track_rf_model_single_particle(rf, part, &cache, &replay, source_cache);
    END_PER_PARTICLE_BLOCK;
#if !defined(XTRACK_TPSA_TRACK) && (defined(XO_CONTEXT_CPU_SERIAL) || defined(XO_CONTEXT_CPU_OPENMP))
    if (source_cache) free(source_cache->gauss.values);
#endif
#if defined(XO_CONTEXT_CPU_SERIAL) && !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    free(replay.kicks);
#endif
    track_rf_magnus_cache_free(&cache);
}

GPUFUN
void track_rf_model_particles(LocalParticle* part0, double weight, double slice_offset,
                              double length, double voltage, double frequency,
                              double harmonic, double lag, double phase, double lag_taper,
                              double phase_taper, double counter_amplitude,
                              double counter_phase, int64_t n_cells, int64_t radial_order,
                              int64_t edge_entry_active, int64_t edge_exit_active,
                              int64_t rf_reversed, int64_t absolute_time, int64_t num_kicks,
                              int64_t model, int64_t integrator, double ks, int64_t order,
                              GPUGLMEM const double* knl, GPUGLMEM const double* ksl,
                              double multipole_scale, int64_t radiation_flag,
                              SynchrotronRadiationRecordData radiation_record) {
    RFSettings rf;
    rf.weight = weight;
    rf.slice_offset = slice_offset;
    rf.length = length;
    rf.voltage = voltage;
    rf.frequency = frequency;
    rf.harmonic = harmonic;
    rf.phase = phase + phase_taper + DEG2RAD * (lag + lag_taper);
    rf.counter_wave_amplitude = counter_amplitude;
    rf.counter_wave_phase = counter_phase;
    rf.n_cells = n_cells;
    rf.radial_order = radial_order;
    rf.edge_entry_active = edge_entry_active;
    rf.edge_exit_active = edge_exit_active;
    rf.rf_reversed = rf_reversed;
    rf.absolute_time = absolute_time;
    rf.num_kicks = num_kicks;
    rf.model = model;
    rf.integrator = integrator;
    rf.ks = ks;
    rf.knl = knl;
    rf.ksl = ksl;
    rf.order = order;
    rf.multipole_scale = multipole_scale;
    rf.radiation_flag = radiation_flag;
    rf.record = radiation_record;
    rf.num_harmonics = rf.table_points = 0;
    rf.wave_numbers = rf.amplitudes_re = rf.amplitudes_im = rf.table = rf.table_key = NULL;
    rf.calibration_beta = rf.table_z0 = rf.table_dz = rf.harmonic_half_waves = 0.;
    track_rf_settings_particles(part0, &rf);
}

GPUFUN
void track_rf_particles(
    double const weight,
    LocalParticle* part0,
    double length,
    double voltage,
    double frequency,
    double harmonic,
    double lag,
    double phase,
    double transverse_voltage,
    double transverse_lag,
    double transverse_phase,
    int64_t absolute_time,
    int64_t order,
    GPUGLMEM const double* knl,
    GPUGLMEM const double* ksl,
    GPUGLMEM const double* pn,
    GPUGLMEM const double* ps,
    GPUGLMEM const double* phase_n,
    GPUGLMEM const double* phase_s,
    int64_t num_kicks,
    int8_t model,
    int8_t default_model,
    int8_t integrator,
    int8_t default_integrator,
    int64_t radiation_flag,
    int64_t radiation_flag_parent,
    SynchrotronRadiationRecordData radiation_record,
    double lag_taper,
    double phase_taper,
    int64_t body_active,
    int64_t edge_entry_active,
    int64_t edge_exit_active,
    double counter_amplitude,
    double counter_phase,
    int64_t n_cells,
    int64_t radial_order,
    int64_t rf_reversed,
    double slice_offset
) {

    if (model == RF_MODEL_THIN_SLICE) {
        START_PER_PARTICLE_BLOCK(part0, part);
            LocalParticle_kill_particle(part, XT_RF_MODEL_NOT_SUPPORTED);
        END_PER_PARTICLE_BLOCK;
        return;
    }
    if (model >= RF_MODEL_PHASE_RESOLVED) {
        track_rf_model_particles(part0, weight, slice_offset, length, voltage, frequency,
                                 harmonic, lag, phase, lag_taper, phase_taper,
                                 counter_amplitude, counter_phase, n_cells, radial_order,
                                 edge_entry_active, edge_exit_active, rf_reversed,
                                 absolute_time, num_kicks, model, integrator, 0., -1,
                                 NULL, NULL, 1.,
                                 radiation_flag == 10 ? radiation_flag_parent
                                                         : radiation_flag,
                                 radiation_record);
        return;
    }

    double factor_knl_ksl = 1.0;
    uint8_t kill_energy_kick = LocalParticle_check_track_flag(
                    part0, XS_FLAG_KILL_CAVITY_KICK);

    // Backtracking
    double body_length;
    double factor_knl_ksl_body;

    #ifndef XTRACK_MULTIPOLE_NO_SYNRAD
        lag += lag_taper;
        phase += phase_taper;
    #endif

    if (LocalParticle_check_track_flag(part0, XS_FLAG_BACKTRACK)) {
        body_length = -length;
        factor_knl_ksl_body = -factor_knl_ksl;
        VSWAP(edge_entry_active, edge_exit_active);
        voltage = -voltage;
        transverse_voltage = -transverse_voltage;
    } else {
        body_length = length;
        factor_knl_ksl_body = factor_knl_ksl;
    }

    if (body_active){

        if (integrator == 0){
            integrator = default_integrator;
        }
        if (model == 0){
            model = default_model;
        }
        if (model==-1){ // kick only
            integrator = 3; // uniform
            num_kicks = 1;
        }

        // Adjust the number of kicks based on the weight
        if (weight != 1.0 && num_kicks > 0){
            num_kicks = (int64_t) ceil(num_kicks * weight);
        }

        // Compute the number of kicks for auto mode
        if (num_kicks == 0) { // num_kicks = 0 means auto mode
            num_kicks = 1;
        }

        xt_float_or_tpsa k0_drift=0., k1_drift=0., ks_drift=0.;
        double h_drift;
        xt_float_or_tpsa k0_kick=0., k1_kick=0.;
        double h_kick;
        xt_float_or_tpsa k0_h_correction=0., k1_h_correction=0.;
        int8_t kick_rot_frame;
        int8_t drift_model;
        uint8_t do_drift_correction;
        configure_tracking_model(
            model,
            0, // k0
            0, // k1
            0, // h
            0, // ks
            &k0_drift,
            &k1_drift,
            &h_drift,
            &ks_drift,
            &k0_kick,
            &k1_kick,
            &h_kick,
            &k0_h_correction,
            &k1_h_correction,
            &kick_rot_frame,
            &drift_model,
            &do_drift_correction
        );


        START_PER_PARTICLE_BLOCK(part0, part);
            track_rf_body_single_particle(
                part,
                body_length * weight,
                voltage * weight,
                frequency,
                harmonic,
                lag,
                phase,
                transverse_voltage * weight,
                transverse_lag,
                transverse_phase,
                absolute_time,
                order,
                factor_knl_ksl_body * weight,
                knl,
                ksl,
                pn,
                ps,
                phase_n,
                phase_s,
                num_kicks,
                drift_model,
                integrator,
                kill_energy_kick
            );
        END_PER_PARTICLE_BLOCK;


    }
}

GPUFUN
void track_rf_harmonic_particles(LocalParticle* part0, double weight,
                                 double length, double voltage, double frequency,
                                 double harmonic, double lag, double phase, double lag_taper,
                                 double phase_taper, double calibration_beta,
                                 int64_t num_harmonics, GPUGLMEM const double* wave_numbers,
                                 GPUGLMEM const double* amplitudes_re,
                                 GPUGLMEM const double* amplitudes_im, int64_t table_points,
                                 double table_z0, double table_dz,
                                 GPUGLMEM const double* table_key,
                                 GPUGLMEM const double* table, int64_t radial_order,
                                 int64_t edge_entry_active, int64_t edge_exit_active,
                                 int64_t rf_reversed, int64_t absolute_time, int64_t num_kicks,
                                 int64_t model,
                                 int64_t integrator, int64_t radiation_flag,
                                 int64_t radiation_flag_parent,
                                 SynchrotronRadiationRecordData radiation_record,
                                 double ks, int64_t order, GPUGLMEM const double* knl,
                                 GPUGLMEM const double* ksl, double delta_taper,
                                 int64_t magnet_edge_entry_active, int64_t magnet_edge_exit_active,
                                 double slice_offset) {
    RFSettings rf;
    rf.weight = weight;
    rf.slice_offset = slice_offset;
    rf.length = length;
    rf.voltage = voltage;
    rf.frequency = frequency;
    rf.harmonic = harmonic;
    rf.phase = phase + phase_taper + DEG2RAD * (lag + lag_taper);
    rf.counter_wave_amplitude = rf.counter_wave_phase = 0.;
    rf.n_cells = 0;
    rf.radial_order = radial_order;
    rf.edge_entry_active = edge_entry_active;
    rf.edge_exit_active = edge_exit_active;
    rf.rf_reversed = rf_reversed;
    rf.absolute_time = absolute_time;
    rf.num_kicks = num_kicks;
    rf.model = model == 0 ? RF_MODEL_PHASE_RESOLVED : model;
    rf.integrator = integrator;
    int64_t last_multipole = order;
    while (last_multipole >= 0 && knl[last_multipole] == 0. && ksl[last_multipole] == 0.)
        --last_multipole;
    const int has_magnet = last_multipole >= 0 || ks != 0.;
    rf.ks = ks;
    rf.knl = knl;
    rf.ksl = ksl;
    rf.order = last_multipole >= 0 ? order : -1;
    rf.multipole_scale = 1.;
    rf.radiation_flag = radiation_flag == 10 ? radiation_flag_parent : radiation_flag;
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    if (rf.order >= 0 && rf.radiation_flag) {
        if (LocalParticle_check_track_flag(part0, XS_FLAG_SR_TAPER)) {
            part0->ipart = 0;  // one particle when tapering
            delta_taper = LocalParticle_get_delta(part0);
        }
        rf.multipole_scale += delta_taper;
    }
#endif
    rf.record = radiation_record;
    rf.num_harmonics = num_harmonics;
    rf.wave_numbers = wave_numbers;
    rf.amplitudes_re = amplitudes_re;
    rf.amplitudes_im = amplitudes_im;
    rf.calibration_beta = calibration_beta;
    rf.table_points = table_points;
    rf.table = table_points > 1 ? table : NULL;
    rf.table_z0 = table_z0;
    rf.table_dz = table_dz;
    rf.table_key = table_key;
    rf.harmonic_half_waves = 0.;
    if (num_kicks == 0)
        for (int64_t m = 0; m < num_harmonics; ++m)
            if (amplitudes_re[m] != 0. || amplitudes_im[m] != 0.)
                rf.harmonic_half_waves = fmax(rf.harmonic_half_waves, fabs(wave_numbers[m]) * length / PI);
    const int backtrack = has_magnet && LocalParticle_check_track_flag(part0, XS_FLAG_BACKTRACK);
    const int entry = has_magnet && magnet_edge_entry_active
        && slice_offset <= 1e-9 * length;
    const int exit = has_magnet && magnet_edge_exit_active
        && slice_offset + weight * length >= (1. - 1e-9) * length;
    if (backtrack ? exit : entry)
        track_rf_magnet_face(part0, backtrack, backtrack, length, rf.order,
                             knl, ksl, rf.multipole_scale, ks);
    track_rf_settings_particles(part0, &rf);
    if (backtrack ? entry : exit)
        track_rf_magnet_face(part0, !backtrack, backtrack, length, rf.order,
                             knl, ksl, rf.multipole_scale, ks);
}

#endif
