// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2025.                 //
// ######################################### //

#ifndef XTRACK_TRACK_MAGNET_EDGE_STRUCTS_H
#define XTRACK_TRACK_MAGNET_EDGE_STRUCTS_H

#include "xtrack/headers/track.h"
#include "xtrack/beam_elements/elements_src/magnet_config.h"
#include "xtrack/beam_elements/elements_src/edge_flags.h"

// Field of a magnet, shared by its body and its faces: the strengths
// k = knorm / kskew (orders 0 ... k_order), plus knl_scale * knl / length
// (knl includes the relative multipoles); the solenoid strength for the
// vector potential.
// The strengths are held by value: on GPU, pointers into the element's
// settings would force those settings into local memory.
typedef struct MagnetField_s {
    xt_float_or_tpsa knorm[MAGNET_K_ORDER + 1];
    xt_float_or_tpsa kskew[MAGNET_K_ORDER + 1];
    int64_t k_order;
    const xt_float_or_tpsa* knl;
    const xt_float_or_tpsa* ksl;
    int64_t kl_order;
    double knl_scale;
    double length;
    xt_float_or_tpsa ks;
    double x0_solenoid, y0_solenoid;

    // Derived by MagnetField_prepare and MagnetFace_prepare, only when a
    // face is active
    xt_float_or_tpsa k0, k1, k1s;  // total (skew) dipole and quadrupole
    // Linear edge, [is_exit_face]. Kept here and not in MagnetFace,
    // which holds only doubles: a TPSA is built only for an active face.
    xt_float_or_tpsa r21[2], r43[2];
    uint8_t has_mult;  // a multipole of order >= 1 (the multipole fringe)
#ifdef XTRACK_TPSA_TRACK
    // The TPSA type has no default constructor
    MagnetField_s() : knorm{0., 0., 0., 0.}, kskew{0., 0., 0., 0.}, ks(0.), k0(0.), k1(0.), k1s(0.),
                      r21{0., 0.}, r43{0., 0.} {}
#endif
} MagnetField;


// One face of a magnet. The settings are given in the element frame by the
// element; MagnetFace_prepare derives what the face does for one direction of
// travel, so that the per-particle code only branches on the do_* switches.
typedef struct MagnetFace_s {
    // Settings
    int64_t flags;         // fringe mask, see edge_flags.h
    uint8_t is_exit_face;  // 0: entry face, 1: exit face of the element
    double angle;          // face angle
    double angle_fdown;    // feed-down angle of the linear model
    double fint;           // fringe field integral
    double hgap;           // half gap
    double f1, f2;         // soft quadrupole fringe (Lee-Whiting)
    // Solenoid strength at the face, when it is not the one of the field
    // (VariableSolenoid: ks varies along the body). The vector potential of
    // this ks is set both when entering and when leaving: the field goes on
    // past the face
    uint8_t has_ks;
    double ks;
    // Patch between the drift and the frame of the magnet (straight-body
    // RBend): a y-rotation by patch_angle and a shift by patch_dx
    uint8_t has_patch;
    double patch_angle, patch_dx;

    // Derived by MagnetFace_prepare; angles and kicks signed for the
    // direction of travel
    const MagnetField* field;
    uint8_t backtrack;
    uint8_t has_work;  // set by MagnetFace_prepare: the face applies something
    uint8_t do_patch, do_vector_potential, do_linear;
    uint8_t do_rotate, do_bend, do_mult, do_quad_lw, do_quad_wedge, do_wedge;
    double patch_sin, patch_cos, patch_tan;
    double rot_sin, rot_cos, rot_tan;  // y-rotation by the face angle
    double wedge_angle;
    double quad_lw_g1, quad_lw_g2;
} MagnetFace;

#endif // XTRACK_TRACK_MAGNET_EDGE_STRUCTS_H
