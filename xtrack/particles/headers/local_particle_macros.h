// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2026.                 //
// ######################################### //

#ifndef XTRACK_PARTICLES_LOCAL_PARTICLE_MACROS_H
#define XTRACK_PARTICLES_LOCAL_PARTICLE_MACROS_H

/*
 * LocalParticle is the particle view passed to Xtrack element functions. The scalar backend
 * stores pointers to ParticlesData arrays and selects a particle with `ipart`; CPU tracking
 * iterates that view, while GPU tracking uses it in the executing particle thread.
 *
 * This file contains the shared X-macro field schema and accessor generators used to
 * compactly generate the LocalParticle C API for scalar and TPSA particles, keeping them
 * consistent. Numeric field lists invoke their callback as `_(NAME)`; typed lists invoke it
 * as `_(TYPE, NAME)`.
 */

// Read-only metadata stored directly in LocalParticle by both backends.
#define XT_LP_SIZE_FIELDS(_)             \
    _(int64_t, _capacity)                \
    _(int64_t, _num_active_particles)    \
    _(int64_t, _num_lost_particles)      \
    _(int64_t, start_tracking_at_element)

#define XT_LP_SCALAR_FIELDS(_)   \
    _(double, q0)                \
    _(double, mass0)             \
    _(double, t_sim)             \
    _(double, time_s)             \
    _(double, time_s_error)       \
    _(double, reference_turns)

// Phase-space coordinates represented by TPSAs during TPSA tracking.
#define XT_LP_COORD_FIELDS(_) \
    _(x)                       \
    _(px)                      \
    _(y)                       \
    _(py)                      \
    _(zeta)                    \
    _(delta)

// Derived longitudinal quantities represented by TPSAs.
#define XT_LP_DERIVED_FIELDS(_) \
    _(pzeta)                    \
    _(rvv)                      \
    _(rpp)                      \
    _(s)

// Local vector-potential components represented by TPSAs.
#define XT_LP_LOCAL_FIELDS(_) \
    _(ax)                       \
    _(ay)

// Spin coordinates represented by TPSAs.
#define XT_LP_SPIN_FIELDS(_) \
    _(spin_x)                   \
    _(spin_y)                   \
    _(spin_z)

// Complete list of TPSA-valued fields.
#define XT_LP_TPSA_NUM_FIELDS(_) \
    XT_LP_COORD_FIELDS(_)        \
    XT_LP_DERIVED_FIELDS(_)      \
    XT_LP_LOCAL_FIELDS(_)        \
    XT_LP_SPIN_FIELDS(_)

// Mutable scalar fields remain scalar during TPSA tracking.
#define XT_LP_REF_MUTABLE_FIELDS(_)       \
    _(double, p0c)                        \
    _(double, gamma0)                     \
    _(double, beta0)                      \
    _(double, chi)                        \
    _(double, charge_ratio)               \
    _(double, weight)                     \
    _(double, anomalous_magnetic_moment)  \
    _(double, cumulative_radiated_energy)  \
    _(double, cumulative_radiated_energy_second_moment)

// All scalar reference-particle fields, as a names-only list.
#define XT_LP_REF_FIELDS(_) \
    _(q0)                  \
    _(mass0)               \
    _(t_sim)               \
    _(p0c)                 \
    _(gamma0)              \
    _(beta0)               \
    _(chi)                 \
    _(charge_ratio)        \
    _(weight)              \
    _(anomalous_magnetic_moment)

// Signed integer per-particle state and identifiers.
#define XT_LP_INT_FIELDS(_)          \
    _(int64_t, pdg_id)               \
    _(int64_t, particle_id)          \
    _(int64_t, at_element)           \
    _(int64_t, at_turn)              \
    _(int64_t, state)                \
    _(int64_t, parent_particle_id)

// Unsigned per-particle random-number-generator state.
#define XT_LP_UINT32_FIELDS(_) \
    _(uint32_t, _rng_s1)         \
    _(uint32_t, _rng_s2)         \
    _(uint32_t, _rng_s3)         \
    _(uint32_t, _rng_s4)

// Scalar ParticlesData stores these as per-particle numeric arrays. Keep this order in
// sync with Particles.per_particle_vars.
#define XT_LP_SCALAR_NUM_FIELDS(_) \
    _(p0c)                         \
    _(gamma0)                      \
    _(beta0)                       \
    _(s)                           \
    _(zeta)                        \
    _(x)                           \
    _(y)                           \
    _(px)                          \
    _(py)                          \
    _(pzeta)                       \
    _(delta)                       \
    _(rpp)                         \
    _(rvv)                         \
    _(chi)                         \
    _(charge_ratio)                \
    _(weight)                      \
    _(ax)                          \
    _(ay)                          \
    _(spin_x)                      \
    _(spin_y)                      \
    _(spin_z)                      \
    _(anomalous_magnetic_moment)   \
    _(cumulative_radiated_energy)    \
    _(cumulative_radiated_energy_second_moment)

// FREEZE_VAR_<var> can be defined to suppress changes to a coordinate/property <var>.
// Flags are presence-style (`#define FREEZE_VAR_<var>`). We build a magic macro to test
// if a given flag is defined (relying on the fact that stringifying a defined macro gives
// its value (here ""), whereas an undefined one is expanded to its name.
#ifndef _STRINGIFY
#define _STRINGIFY(X) #X
#endif
#ifndef STRINGIFY
#define STRINGIFY(X) _STRINGIFY(X)
#endif

#define XT_LP_IS_FROZEN(NAME) XT_LP_IS_FROZEN_IMPL(NAME)
#define XT_LP_IS_FROZEN_IMPL(NAME) (sizeof(STRINGIFY(FREEZE_VAR_ ## NAME)) == 1)

/*
 * Generate get/set/add_to/scale accessors for an xt_float_or_tpsa field. Before expansion, a backend
 * defines NUM_GET, NUM_SET, NUM_ADD, and NUM_SCALE for its storage layout, then undefines them.
 * Read access is unconditional; modifying accessors honor the corresponding freeze flag.
 * The test for frozen is known at compile time, so even at -O1 will be optimized away.
 */
#define XT_LP_NUM_ACCESSORS(NAME)                                                  \
    GPUFUN                                                                         \
    void LocalParticle_add_to_ ## NAME(LocalParticle* part, xt_float_or_tpsa_arg value){   \
        if (!XT_LP_IS_FROZEN(NAME)) {                                              \
            NUM_ADD(part, NAME, value);                                            \
        }                                                                          \
    }                                                                              \
    GPUFUN                                                                         \
    xt_float_or_tpsa LocalParticle_get_ ## NAME(LocalParticle* part){                      \
        return NUM_GET(part, NAME);                                                \
    }                                                                              \
    GPUFUN                                                                         \
    void LocalParticle_set_ ## NAME(LocalParticle* part, xt_float_or_tpsa_arg value){      \
        if (!XT_LP_IS_FROZEN(NAME)) {                                              \
            NUM_SET(part, NAME, value);                                            \
        }                                                                          \
    }                                                                              \
    GPUFUN                                                                         \
    void LocalParticle_scale_ ## NAME(LocalParticle* part, xt_float_or_tpsa_arg value){    \
        if (!XT_LP_IS_FROZEN(NAME)) {                                              \
            NUM_SCALE(part, NAME, value);                                          \
        }                                                                          \
    }

/*
 * Generate the same accessor family for an explicitly typed field. Backends temporarily provide
 * TYPED_GET, TYPED_SET, TYPED_ADD, and TYPED_SCALE.
 */
#define XT_LP_TYPED_ACCESSORS(TYPE, NAME)                                          \
    GPUFUN                                                                         \
    void LocalParticle_add_to_ ## NAME(LocalParticle* part, TYPE value){           \
        if (!XT_LP_IS_FROZEN(NAME)) {                                              \
            TYPED_ADD(part, NAME, value);                                          \
        }                                                                          \
    }                                                                              \
    GPUFUN                                                                         \
    TYPE LocalParticle_get_ ## NAME(LocalParticle* part){                          \
        return TYPED_GET(part, NAME);                                              \
    }                                                                              \
    GPUFUN                                                                         \
    void LocalParticle_set_ ## NAME(LocalParticle* part, TYPE value){              \
        if (!XT_LP_IS_FROZEN(NAME)) {                                              \
            TYPED_SET(part, NAME, value);                                          \
        }                                                                          \
    }                                                                              \
    GPUFUN                                                                         \
    void LocalParticle_scale_ ## NAME(LocalParticle* part, TYPE value){            \
        if (!XT_LP_IS_FROZEN(NAME)) {                                              \
            TYPED_SCALE(part, NAME, value);                                        \
        }                                                                          \
    }

#endif /* XTRACK_PARTICLES_LOCAL_PARTICLE_MACROS_H */
