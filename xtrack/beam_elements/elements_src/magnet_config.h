// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2023.                 //
// ######################################### //

#ifndef XTRACK_MAGNET_CONFIG_H
#define XTRACK_MAGNET_CONFIG_H


// Tracking models of a magnet body: the index of `model` in Python
// (_INDEX_TO_MODEL_* in beam_elements/_common.py), plus two internal ones
typedef enum {
    MODEL_ADAPTIVE = 0,                   // the default of the element type
    MODEL_FULL = 1,                       // = rot-kick-rot (backward compatibility)
    MODEL_BEND_KICK_BEND = 2,
    MODEL_ROT_KICK_ROT = 3,
    MODEL_MAT_KICK_MAT = 4,               // previously called `expanded`
    MODEL_DRIFT_KICK_DRIFT_EXACT = 5,
    MODEL_DRIFT_KICK_DRIFT_EXPANDED = 6,
    MODEL_ROT_KICK_ROT_LOW_ORDER = 7,
    MODEL_ROT_KICK_ROT_HIGH_ORDER = 8,
    MODEL_MAT_KICK_MAT_EXACT = 9,         // straight elements only
    MODEL_KICK_ONLY = -1,                 // internal: thin slices, thin multipoles
    MODEL_SOL_KICK_SOL = -2,              // internal: solenoids
} MagnetModel;

// Maps of the drift of a magnet body (track_magnet_drift_single_particle),
// chosen by configure_tracking_model
typedef enum {
    DRIFT_MAP_NONE = -1,                  // kick only
    DRIFT_MAP_EXPANDED = 0,
    DRIFT_MAP_EXACT = 1,
    DRIFT_MAP_POLAR = 2,                  // h, no field
    DRIFT_MAP_DIPOLE_QUAD_EXPANDED = 3,   // k0, k1, h, expanded
    DRIFT_MAP_BEND = 4,                   // k0 and h, exact
    DRIFT_MAP_BEND_STRAIGHT = 5,          // k0 without h, exact
    DRIFT_MAP_SOLENOID = 6,
    DRIFT_MAP_BEND_YOSHIDA4 = 7,          // k0 and h: rot-kick-rot, Yoshida 4
    DRIFT_MAP_BEND_YOSHIDA6 = 8,          // k0 and h: rot-kick-rot, Yoshida 6
} MagnetDriftMap;

// Integrators of a magnet body (RUN_INTEGRATOR): the index of `integrator`
// in Python (_INDEX_TO_INTEGRATOR)
typedef enum {
    INTEGRATOR_ADAPTIVE = 0,              // the default of the element type
    INTEGRATOR_TEAPOT = 1,
    INTEGRATOR_YOSHIDA6 = 2,              // historical index
    INTEGRATOR_UNIFORM = 3,
    INTEGRATOR_YOSHIDA4 = 4,
    INTEGRATOR_YOSHIDA8 = 5,
} MagnetIntegrator;

// Body of an RBend (_INDEX_TO_RBEND_MODEL), and of the other magnets
typedef enum {
    RBEND_MODEL_NONE = -1,                // not an RBend
    RBEND_MODEL_ADAPTIVE = 0,             // curved body
    RBEND_MODEL_CURVED_BODY = 1,
    RBEND_MODEL_STRAIGHT_BODY = 2,
} RBendModel;

#define BEND_DEFAULT_MODEL       MODEL_ROT_KICK_ROT
#define RBEND_DEFAULT_MODEL      MODEL_ROT_KICK_ROT
#define QUADRUPOLE_DEFAULT_MODEL MODEL_MAT_KICK_MAT
#define SEXTUPOLE_DEFAULT_MODEL  MODEL_DRIFT_KICK_DRIFT_EXPANDED
#define OCTUPOLE_DEFAULT_MODEL   MODEL_DRIFT_KICK_DRIFT_EXPANDED
#define MULTIPOLE_DEFAULT_MODEL  MODEL_DRIFT_KICK_DRIFT_EXPANDED

#define BEND_DEFAULT_INTEGRATOR       INTEGRATOR_YOSHIDA6
#define RBEND_DEFAULT_INTEGRATOR      INTEGRATOR_YOSHIDA6
#define QUADRUPOLE_DEFAULT_INTEGRATOR INTEGRATOR_UNIFORM
#define SEXTUPOLE_DEFAULT_INTEGRATOR  INTEGRATOR_UNIFORM
#define OCTUPOLE_DEFAULT_INTEGRATOR   INTEGRATOR_UNIFORM
#define SOLENOID_DEFAULT_INTEGRATOR   INTEGRATOR_UNIFORM
#define MULTIPOLE_DEFAULT_INTEGRATOR  INTEGRATOR_UNIFORM

// Highest order of the k0...k3 (k0s...k3s) strengths of a magnet
#define MAGNET_K_ORDER 3

// Below these the face angle (rotation, wedge, patch) and the dipole strength
// of the fringe maps count as zero
#define EDGE_ANGLE_EPS 1e-10
#define EDGE_K0_EPS    1e-9

#endif  // XTRACK_MAGNET_CONFIG_H
