// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2025.                 //
// ######################################### //

#ifndef XTRACK_TRACK_MAGNET_STRUCTS_H
#define XTRACK_TRACK_MAGNET_STRUCTS_H

#include "xtrack/headers/track.h"
#include "xtrack/beam_elements/elements_src/track_magnet_drift_structs.h"

// Highest multipole order of a magnet (as in MAD-X), checked in Python
#define MAGNET_MAX_MULTIPOLE_ORDER 20

// MagnetSettings contains generic magnet properties filled by each element.
// These are processed into MagnetPlan and its parts, defined in magnet_plans.py
// as Xobjects structs. Face settings are supplied directly in the plan.


// Settings of a magnet (or of a slice of it) for track_magnet_particles,
// filled by the element; the faces are set in the plan (MagnetPlan_new_face).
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
    int64_t k_order;  // order of k0 ... k3 used (MAGNET_K_ORDER, or lower)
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
} MagnetSettings;


#endif // XTRACK_TRACK_MAGNET_STRUCTS_H
