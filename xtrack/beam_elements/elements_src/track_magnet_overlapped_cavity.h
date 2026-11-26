// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2026.                 //
// ######################################### //

#ifndef XTRACK_TRACK_MAGNET_OVERLAPPED_CAVITY_H
#define XTRACK_TRACK_MAGNET_OVERLAPPED_CAVITY_H

#include "xtrack/headers/track.h"
#include "xtrack/beam_elements/elements_src/track_magnet.h"
#include "xtrack/beam_elements/elements_src/track_rf.h"

// The longitudinal-kick model: a straight magnet's body, an exact drift or the
// solenoid's map and its multipole kicks, with the RF energy kick added at each
// kick; its spin and radiation step is the magnet body's (track_magnet.h) for a
// straight magnet.
GPUFUN
void track_magnet_overlapped_cavity_body_single_particle(
    LocalParticle* part,
    const double length,
    const int64_t order,
    const double inv_factorial_order,
    GPUGLMEM const double* knl,
    GPUGLMEM const double* ksl,
    const double factor_knl_ksl,
    xt_float_or_tpsa_arg ks,
    const int64_t num_kicks,
    const int8_t kick_rot_frame,
    const int8_t drift_model,
    const uint8_t do_drift_correction,
    const uint8_t kick_is_empty,
    const int8_t integrator,
    const int64_t radiation_flag,
    SynchrotronRadiationRecordData radiation_record,
    double* dp_record_exit,
    double* dpx_record_exit,
    double* dpy_record_exit,
    const double voltage,
    const double frequency,
    const double harmonic,
    const double lag,
    const double phase,
    const int64_t absolute_time,
    const uint8_t kill_energy_kick
) {

    #define MOC_DRIFT(part, dlength) \
        track_magnet_drift_single_particle(part, (dlength), 0., 0., ks, 0., 0., 0., drift_model)

    // The two kicks change disjoint coordinates; a zero voltage gives no kick, not a
    // recomputation of the energy's dependents at the same energy.
    #define MOC_KICK(part, weight) \
        do { \
            track_magnet_kick_single_particle( \
                part, length, order, inv_factorial_order, knl, ksl, -1, 0., NULL, NULL, 0., \
                factor_knl_ksl, (weight), 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., \
                kick_rot_frame, do_drift_correction, kick_is_empty); \
            if (voltage != 0.) track_rf_kick_single_particle( \
                part, voltage * (weight), frequency, harmonic, lag, phase, 0., 0., 0., \
                absolute_time, -1, 0., NULL, NULL, NULL, NULL, NULL, NULL, kill_energy_kick); \
        } while (0)

    #if defined(XTRACK_TPSA_TRACK) || defined(XTRACK_MULTIPOLE_NO_SYNRAD)
        #define MOC_STEP(ll, code)\
        {\
            code;\
        }
    #else
        #define MOC_STEP(ll, code) \
        { \
            double const old_x = LocalParticle_get_x(part); \
            double const old_y = LocalParticle_get_y(part); \
            double const old_zeta = LocalParticle_get_zeta(part); \
            double const old_kin_px = LocalParticle_get_px(part) - LocalParticle_get_ax(part); \
            double const old_kin_py = LocalParticle_get_py(part) - LocalParticle_get_ay(part); \
            code; \
            if (length > 0) { \
                double Bx_T, By_T, Bz_T; \
                double const new_x = LocalParticle_get_x(part); \
                double const new_y = LocalParticle_get_y(part); \
                double const new_kin_px = LocalParticle_get_px(part) - LocalParticle_get_ax(part); \
                double const new_kin_py = LocalParticle_get_py(part) - LocalParticle_get_ay(part); \
                evaluate_field_from_strengths( \
                    LocalParticle_get_p0c(part), LocalParticle_get_q0(part), \
                    0.5 * (old_x + new_x), 0.5 * (old_y + new_y), length, order, \
                    inv_factorial_order, knl, ksl, -1, 0., NULL, NULL, 0., factor_knl_ksl, \
                    0., 0., 0., 0., 0., 0., 0., 0., ks, 0., 0., 0., &Bx_T, &By_T, &Bz_T); \
                double const dzeta = LocalParticle_get_zeta(part) - old_zeta; \
                double const l_path = LocalParticle_get_rvv(part) * ((ll) - dzeta); \
                magnet_spin(part, Bx_T, By_T, Bz_T, 0., (ll), l_path); \
                if (radiation_flag) { \
                    double const B_perp_T = compute_b_perp_mod( \
                        0.5 * (old_kin_px + new_kin_px), 0.5 * (old_kin_py + new_kin_py), \
                        LocalParticle_get_delta(part), Bx_T, By_T, Bz_T); \
                    magnet_radiation(part, B_perp_T, (ll), l_path, radiation_flag, \
                                     radiation_record, dp_record_exit, dpx_record_exit, \
                                     dpy_record_exit); \
                } \
            } \
        }
    #endif

    RUN_INTEGRATOR(integrator, length, num_kicks, part, MOC_DRIFT, MOC_KICK, MOC_STEP);

    #undef MOC_DRIFT
    #undef MOC_KICK
    #undef MOC_STEP
}

// A face of the static fields, a Quadrupole's "full" face with a solenoid's
// vector potential: `is_exit` the element's exit face, inverted when
// backtracking.
GPUFUN
void track_magnet_overlapped_cavity_face(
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

// The weights, backtracking, tapering and faces as in track_magnet_particles.
GPUFUN
void track_magnet_overlapped_cavity_particles(
    const double weight,
    LocalParticle* part0,
    const double length,
    const int64_t order,
    const double inv_factorial_order,
    GPUGLMEM const double* knl,
    GPUGLMEM const double* ksl,
    const double ks,
    int64_t num_kicks,
    int8_t model,
    int8_t integrator,
    int64_t radiation_flag,
    const int64_t radiation_flag_parent,
    SynchrotronRadiationRecordData radiation_record,
    double delta_taper,
    const int64_t body_active,
    const int64_t edge_entry_active,
    const int64_t edge_exit_active,
    double voltage,
    const double frequency,
    const double harmonic,
    double lag,
    double phase,
    const double lag_taper,
    const double phase_taper,
    const int64_t absolute_time,
    const int64_t rf_edge_entry_active,
    const int64_t rf_edge_exit_active,
    const double counter_amplitude,
    const double counter_phase,
    const int64_t n_cells,
    const int64_t radial_order,
    const double slice_offset
) {
    // An RF model tracks the body; the faces are the magnet's for every model.
    const int rf_model = model >= RF_MODEL_PHASE_RESOLVED;

    const int backtrack = LocalParticle_check_track_flag(part0, XS_FLAG_BACKTRACK);
    const double body_length = backtrack ? -length * weight : length * weight;
    double factor_knl_ksl_body = backtrack ? -weight : weight;
    double factor_knl_ksl_edge = 1.;

    #ifndef XTRACK_MULTIPOLE_NO_SYNRAD
        if (radiation_flag == 10) radiation_flag = radiation_flag_parent;  // from parent
    #endif

#ifndef XTRACK_TPSA_TRACK
    if (LocalParticle_check_track_flag(part0, XS_FLAG_SR_TAPER)) {
        part0->ipart = 0;  // one particle when tapering
        delta_taper = LocalParticle_get_delta(part0);
    }
#endif

    #ifndef XTRACK_MULTIPOLE_NO_SYNRAD
        if (radiation_flag) {
            factor_knl_ksl_body *= (1. + delta_taper);
            factor_knl_ksl_edge *= (1. + delta_taper);
        }
    #endif

    // A thin slice drops an RF model or a solenoid, either set after slicing.
    if (model == RF_MODEL_THIN_SLICE || (body_active && model == -1 && ks != 0.)) {
        START_PER_PARTICLE_BLOCK(part0, part);
            LocalParticle_kill_particle(part, XT_RF_MODEL_NOT_SUPPORTED);
        END_PER_PARTICLE_BLOCK;
        return;
    }

    if (backtrack ? edge_exit_active : edge_entry_active)
        track_magnet_overlapped_cavity_face(part0, backtrack, backtrack, length, order, knl, ksl,
                                            factor_knl_ksl_edge, ks);

    if (body_active && rf_model) {
        // The static fields' radiation is not tracked by the RF models yet.
        #ifndef XTRACK_MULTIPOLE_NO_SYNRAD
        if (radiation_flag) {
            START_PER_PARTICLE_BLOCK(part0, part);
                LocalParticle_kill_particle(part, XT_RF_MODEL_NOT_SUPPORTED);
            END_PER_PARTICLE_BLOCK;
            return;
        }
        #endif
        track_rf_model_particles(part0, weight, slice_offset, length, voltage, frequency,
                                 harmonic, lag, phase, lag_taper, phase_taper,
                                 counter_amplitude, counter_phase, n_cells, radial_order,
                                 rf_edge_entry_active, rf_edge_exit_active, absolute_time,
                                 num_kicks, model, integrator, ks, order, knl, ksl);
    }
    else if (body_active) {
        if (backtrack) voltage = -voltage;
        #ifndef XTRACK_MULTIPOLE_NO_SYNRAD
            lag += lag_taper;
            phase += phase_taper;
        #endif
        if (integrator == 0) integrator = 3;  // uniform
        if (model == 0) model = ks != 0. ? -2 : 5;  // sol-kick-sol, drift-kick-drift-exact
        if (model == -1) {  // kick only
            integrator = 3;
            num_kicks = 1;
        }
        if (weight != 1. && num_kicks > 0) num_kicks = (int64_t)ceil(num_kicks * weight);
        // Auto mode: one kick, as for a straight magnet and a Cavity.
        if (num_kicks == 0) num_kicks = 1;

        xt_float_or_tpsa k0_drift = 0., k1_drift = 0., ks_drift = 0.;
        xt_float_or_tpsa k0_kick = 0., k1_kick = 0.;
        xt_float_or_tpsa k0_h_correction = 0., k1_h_correction = 0.;
        double h_drift = 0., h_kick = 0.;
        int8_t kick_rot_frame = 0, drift_model = 0;
        uint8_t do_drift_correction = 0;
        configure_tracking_model(model, 0., 0., 0., ks, &k0_drift, &k1_drift, &h_drift,
                                 &ks_drift, &k0_kick, &k1_kick, &h_kick, &k0_h_correction,
                                 &k1_h_correction, &kick_rot_frame, &drift_model,
                                 &do_drift_correction);
        const uint8_t kick_is_empty = kick_is_inactive(order, knl, ksl, 0., 0., 0., 0., 0., 0.,
                                                       0., 0., 0.);
        const uint8_t kill_energy_kick = LocalParticle_check_track_flag(
            part0, XS_FLAG_KILL_CAVITY_KICK);
        double dp_record_exit, dpx_record_exit, dpy_record_exit;

        START_PER_PARTICLE_BLOCK(part0, part);
            track_magnet_overlapped_cavity_body_single_particle(
                part, body_length, order, inv_factorial_order, knl, ksl, factor_knl_ksl_body,
                ks_drift, num_kicks, kick_rot_frame, drift_model, do_drift_correction,
                kick_is_empty, integrator, radiation_flag, radiation_record, &dp_record_exit,
                &dpx_record_exit, &dpy_record_exit, voltage * weight, frequency, harmonic, lag,
                phase, absolute_time, kill_energy_kick);
        END_PER_PARTICLE_BLOCK;
    }

    if (backtrack ? edge_entry_active : edge_exit_active)
        track_magnet_overlapped_cavity_face(part0, !backtrack, backtrack, length, order, knl, ksl,
                                            factor_knl_ksl_edge, ks);
}

#endif  // XTRACK_TRACK_MAGNET_OVERLAPPED_CAVITY_H
