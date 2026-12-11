// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2025.                 //
// ######################################### //

#ifndef XTRACK_TRACK_MAGNET_DRIFT_STRUCTS_H
#define XTRACK_TRACK_MAGNET_DRIFT_STRUCTS_H

#include "xtrack/headers/track.h"

// The drift of a magnet body: the part of the field that the drift map
// integrates, and the map (see configure_tracking_model)
typedef struct MagnetDrift_s {
    int8_t model;
    xt_float_or_tpsa k0, k1, ks;
    double h;
    double x0_solenoid, y0_solenoid;
} MagnetDrift;


// How a magnet body is integrated: the split of the field between the drifts
// and the kicks of the integrator, for a tracking model
typedef struct MagnetSplit_s {
    MagnetDrift drift;  // solenoid offsets at 0: set by the caller
    xt_float_or_tpsa k0_kick, k1_kick;
    double h_kick;
    xt_float_or_tpsa k0_h_correction, k1_h_correction;  // curvature terms of the kick
    int8_t kick_rot_frame;
    uint8_t do_drift_correction;  // exact path correction in the kick (model 9)
} MagnetSplit;

#endif // XTRACK_TRACK_MAGNET_DRIFT_STRUCTS_H
