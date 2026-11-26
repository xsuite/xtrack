// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2023.                 //
// ######################################### //
#ifndef XTRACK_MAGNET_PLAN_H
#define XTRACK_MAGNET_PLAN_H

#include "xtrack/headers/common.h"
#include "xtrack/beam_elements/elements_src/magnet_config.h"
#ifdef XTRACK_TPSA_TRACK
#include <new>
#endif

// The arrays the plan refers to are held by address: the multipoles (of the
// element or knl_tot of the plan), the radiation record
#define MAGNET_PLAN_ADDR(ptr) ((uint64_t)(ptr))

GPUFUN XT_INLINE
const xt_float_or_tpsa* MagnetField_knl(const MagnetField field) {
    return (const xt_float_or_tpsa*)MagnetField_get_knl(field);
}

GPUFUN XT_INLINE
const xt_float_or_tpsa* MagnetField_ksl(const MagnetField field) {
    return (const xt_float_or_tpsa*)MagnetField_get_ksl(field);
}


// The radiation record of a body (held by address in the plan)
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
GPUFUN XT_INLINE
SynchrotronRadiationRecordData MagnetBody_radiation_record(const MagnetBody body) {
    return (SynchrotronRadiationRecordData)MagnetBody_get_radiation_record(body);
}
#endif


// Reset the settings of a face: all fringes switched off and no patch
GPUFUN
void MagnetFace_reset(MagnetFace face, const uint8_t is_exit_face) {
    MagnetFace_set_flags(face, 0);
    MagnetFace_set_is_exit_face(face, is_exit_face);
    MagnetFace_set_angle(face, 0);
    MagnetFace_set_angle_fdown(face, 0);
    MagnetFace_set_fint(face, 0);
    MagnetFace_set_hgap(face, 0);
    MagnetFace_set_f1(face, 0);
    MagnetFace_set_f2(face, 0);
    MagnetFace_set_has_ks(face, 0);
    MagnetFace_set_ks(face, 0);
    MagnetFace_set_has_patch(face, 0);
    MagnetFace_set_patch_angle(face, 0);
    MagnetFace_set_patch_dx(face, 0);
}


// A face of the element (is_exit_face) in the plan: the entry face is crossed
// first when tracking forward, last when backtracking
GPUFUN XT_INLINE
MagnetFace MagnetPlan_face(MagnetPlan plan, const uint8_t is_exit_face, const uint8_t backtrack) {
    return (is_exit_face == backtrack) ? MagnetPlan_getp_first_face(plan)
                                       : MagnetPlan_getp_second_face(plan);
}

// Reset the physical entry face before the element fills its settings.
GPUFUN XT_INLINE
MagnetFace MagnetPlan_set_entry_face(MagnetPlan plan, const uint8_t backtrack) {
    const MagnetFace face = MagnetPlan_face(plan, 0, backtrack);
    MagnetFace_reset(face, 0);
    return face;
}

// Reset the physical exit face before the element fills its settings.
GPUFUN XT_INLINE
MagnetFace MagnetPlan_set_exit_face(MagnetPlan plan, const uint8_t backtrack) {
    const MagnetFace face = MagnetPlan_face(plan, 1, backtrack);
    MagnetFace_reset(face, 1);
    return face;
}


#ifdef XTRACK_TPSA_TRACK
// Call f on the address of every strength of a plan
template <class F>
void MagnetPlan_for_each_strength(MagnetPlan plan, F f) {
    const MagnetField field = MagnetPlan_getp_field(plan);
    const MagnetBody body = MagnetPlan_getp_body(plan);
    const MagnetDrift drift = MagnetBody_getp_drift(body);
    const MagnetKick kick = MagnetBody_getp_kick(body);
    for (int ii = 0; ii <= MAGNET_K_ORDER; ii++) {
        f(MagnetField_getp1_knorm(field, ii));
        f(MagnetField_getp1_kskew(field, ii));
        f(MagnetKick_getp1_knl_main(kick, ii));
        f(MagnetKick_getp1_ksl_main(kick, ii));
    }
    for (int ii = 0; ii < 2; ii++) {
        f(MagnetField_getp1_r21(field, ii));
        f(MagnetField_getp1_r43(field, ii));
    }
    f(MagnetField_getp_ks(field));
    f(MagnetField_getp_k0(field));
    f(MagnetField_getp_k1(field));
    f(MagnetField_getp_k1s(field));
    f(MagnetDrift_getp_k0(drift));
    f(MagnetDrift_getp_k1(drift));
    f(MagnetDrift_getp_ks(drift));
    f(MagnetKick_getp_k0_h_coeff(kick));
    f(MagnetKick_getp_k1_h_coeff(kick));
    for (int ii = 0; ii < MagnetPlan_len_knl_tot(plan); ii++) {
        f(MagnetPlan_getp1_knl_tot(plan, ii));
        f(MagnetPlan_getp1_ksl_tot(plan, ii));
    }
}

// Each magnetic element, when tracking, gets a plan. When TPSA tracking is
// enabled the TPSA fields of the plan must be initialised at the beginning
// and destroyed at the end of tracking of said element. TPSAs are created
// on the xt_tpsa::default_scope only for the lifetime of the plan.

// Moreover, in TPSA tracking mode, there is no array of precomputed plans:
// this would be needlessly expensive in terms of TPSA allocations. Instead
// one plan is reused throughout (this wouldn't work on GPU, but is define
// when we synchronise after each element, like we do on CPU).

// The following class stores the reusable plan and acts as a limited TPSA
// scope for the plan's fields.
struct MagnetPlanTpsaStorage {
    // Since we allocate the tpsa in-place in double*, let's check that
    // we don't overwrite anything due to non-standard compiler behaviour.
    static_assert(sizeof(xt_tpsa::tpsa) == sizeof(double),
                  "TPSA objects must fit in magnet plan strength slots");
    static_assert(alignof(xt_tpsa::tpsa) <= alignof(double),
                  "TPSA alignment must fit magnet plan strength slots");

    // Plan's storage
    alignas(8) char _plan[MAGNET_PLAN_SIZE] = {};

    MagnetPlanTpsaStorage() {
        // In the plan the strengths are doubles, but when TPSA tracking,
        // similarly to magnets, these will store TPSA addresses. We must
        // allocate them and initialise to zero.
        MagnetPlan_for_each_strength(plan(), [](double* p) {
            // Allocate a zero tpsa in-place of the double*
            new (p) xt_tpsa::tpsa(0.);
        });
    }

    ~MagnetPlanTpsaStorage() {
        // Call each TPSA's destructor to release the coefficient storage.
        MagnetPlan_for_each_strength(plan(), [](double* p) {
            auto* value = reinterpret_cast<xt_tpsa::tpsa*>(p);
            value->~tpsa();
        });
    }

    // Copying the raw bytes would make two plans own the same TPSA coefficient
    // storage, which would then be freed twice. Disable copying and assignment.
    MagnetPlanTpsaStorage(const MagnetPlanTpsaStorage&) = delete;
    MagnetPlanTpsaStorage& operator=(const MagnetPlanTpsaStorage&) = delete;

    // Expose the memory through the generated Xobjects plan API, without copying it.
    MagnetPlan plan() {
        return reinterpret_cast<MagnetPlan>(_plan);
    }
};
#endif // XTRACK_TPSA_TRACK

#endif // XTRACK_MAGNET_PLAN_H
