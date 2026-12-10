// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2025.                 //
// ######################################### //

#ifndef XTRACK_TRACK_MAGNET_STRUCTS_H
#define XTRACK_TRACK_MAGNET_STRUCTS_H

#include "xtrack/headers/track.h"
#include "xtrack/beam_elements/elements_src/track_magnet_drift_structs.h"
#include "xtrack/beam_elements/elements_src/track_magnet_edge_structs.h"

// Highest multipole order of a magnet (as in MAD-X), checked in Python
#define MAGNET_MAX_MULTIPOLE_ORDER 20

// MagnetSettings is a common container for generic magnet properties, filled
// by each element. The face settings are supplied separately in MagnetFace.
// These inputs are processed into the field, face and body data used for
// tracking. MagnetPlan holds the prepared data; MagnetDrift, MagnetSplit and
// MagnetKick describe the drift maps, field splitting and kicks of the body.


// Settings of a magnet (or of a slice of it) for track_magnet_particles,
// filled by the element; the faces are given separately (MagnetFace).
typedef struct MagnetSettings_s {
    double weight;
    double length;
    int64_t order;
    double inv_factorial_order;
    GPUGLMEM const double* knl;
    GPUGLMEM const double* ksl;
    int64_t order_rel;
    GPUGLMEM const double* knl_rel;
    GPUGLMEM const double* ksl_rel;
    xt_float_or_tpsa rel_ref_strength;  // knl_rel, ksl_rel: relative to it
    int64_t num_multipole_kicks;
    int8_t model;
    int8_t integrator;
    int64_t radiation_flag;
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    SynchrotronRadiationRecordData radiation_record;
#endif
    double delta_taper;
    double h;
    double hxl;
    xt_float_or_tpsa k0;
    xt_float_or_tpsa k1;
    xt_float_or_tpsa k2;
    xt_float_or_tpsa k3;
    xt_float_or_tpsa k0s;
    xt_float_or_tpsa k1s;
    xt_float_or_tpsa k2s;
    xt_float_or_tpsa k3s;
    xt_float_or_tpsa ks;
    double dks_ds;
    double x0_solenoid;
    double y0_solenoid;
    int64_t rbend_model;  // RBEND_MODEL_*
    int64_t rbend_compensate_sagitta;
    double rbend_shift;
    double rbend_angle_diff;
    double length_straight;
    int64_t body_active;
#ifdef XTRACK_TPSA_TRACK
    // The TPSA type has no default constructor
    MagnetSettings_s()
        : rel_ref_strength(0.), k0(0.), k1(0.), k2(0.), k3(0.), k0s(0.), k1s(0.), k2s(0.),
          k3s(0.), ks(0.) {}
#endif
} MagnetSettings;


// The kick of a magnet body, prepared once per element call
// (MagnetKick_prepare): only the per-particle part is left to the kick.
typedef struct MagnetKick_s {
    double length;
    int64_t order;
    double inv_factorial_order;
    const xt_float_or_tpsa* knl;  // knl + rel_ref_strength * knl_rel
    const xt_float_or_tpsa* ksl;
    double factor_knl_ksl;
    xt_float_or_tpsa knl_main[4];  // k0 ... k3 times the length
    xt_float_or_tpsa ksl_main[4];
    double h;
    double hxl;
    double htot;                    // h + hxl / length
    xt_float_or_tpsa k0_h_coeff;    // curvature terms, see the kick
    xt_float_or_tpsa k1_h_coeff;
    uint8_t rot_frame;
    uint8_t do_drift_correction;
    uint8_t is_empty;
    uint8_t has_main;       // some of k0 ... k3 is non-zero
    uint8_t has_curvature;  // h or hxl is non-zero
#ifdef XTRACK_TPSA_TRACK
    // The TPSA type has no default constructor
    MagnetKick_s()
        : knl_main{0., 0., 0., 0.}, ksl_main{0., 0., 0., 0.},
          k0_h_coeff(0.), k1_h_coeff(0.) {}
#endif
} MagnetKick;


// Body of a magnet: an integrator (RUN_INTEGRATOR) alternating a drift and a
// kick, which share the field as the tracking model says
// (configure_tracking_model). Prepared once per element call by
// MagnetBody_prepare, so that the per-particle map only applies it.
typedef struct MagnetBody_s {
    double length;             // signed for the direction of travel
    const MagnetField* field;  // strengths, read through it (no copies)

    // Integration
    int8_t integrator;   // integrator and number of kicks resolved
    int64_t num_kicks;   // (kick only model, auto mode)
    uint8_t drift_only;  // no kicks: the body is one drift
    uint8_t kick_is_noop;  // the kick changes nothing: neither prepared nor called
    MagnetDrift drift;
    MagnetKick kick;     // prepared only if !drift_only and !kick_is_noop

    // Field along the body, for the kick and the radiation and spin
    double inv_factorial_order;  // of the order of the field
    double factor_knl_ksl;       // multiplies knl, ksl
    double dks_ds;
    double h_radiation;  // curvature
    int64_t radiation_flag;
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    SynchrotronRadiationRecordData radiation_record;
#endif
} MagnetBody;


// Misalignment of a magnet, read from the element by X_prepare_plan
// (track_local_particle_with_transformations.h); length and angle are those
// of the slice
typedef struct MagnetTransform_s {
    uint8_t active;   // a shift or a rotation is nonzero
    uint8_t invalid;  // rotated thin slice of a curved element: particles are lost
    uint8_t curved;
    double shift_x, shift_y, shift_s;
    double rot_x_rad, rot_y_rad, rot_s_rad, rot_s_rad_no_frame;
    double anchor;
    double length, angle, h;
} MagnetTransform;


// A magnet, or a slice of it, prepared once per element (MagnetPlan_prepare)
// for one direction of travel: track_magnet_particles only applies it. The
// pointers in it (field, multipoles) point into the plan or the element.
typedef struct MagnetPlan_s {
    MagnetField field;
    MagnetFace first_face, second_face;  // in the order they are crossed
    MagnetBody body;
    uint8_t first_active, second_active;
    uint8_t body_active;
    uint8_t correct_s;  // straight-body RBend: path length on the curved reference
    double ds_curved;
    uint8_t is_thick;   // the global aperture is checked after it
    // Tapering: 1 + delta_taper is folded into the strengths; while
    // compensating the radiation energy loss (taper_from_delta) they are
    // nominal and scaled per particle by 1 + delta (magnet_taper_factor)
    uint8_t taper_from_delta;
    double taper;  // 1 (kept for the layout and the per-particle factor)
    MagnetTransform transform;
    // knl + rel_ref_strength * knl_rel (same for ksl), formed only with
    // relative components; otherwise the field uses the element's arrays
#ifdef XTRACK_TPSA_TRACK
    xt_tpsa_lifted_array knl_tot, ksl_tot;
#else
    double knl_tot[MAGNET_MAX_MULTIPOLE_ORDER + 1];
    double ksl_tot[MAGNET_MAX_MULTIPOLE_ORDER + 1];
#endif
} MagnetPlan;

#endif // XTRACK_TRACK_MAGNET_STRUCTS_H
