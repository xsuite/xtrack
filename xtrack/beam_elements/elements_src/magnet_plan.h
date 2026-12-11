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

// Plan types and accessors are generated from xtrack/magnet_plans.py.

// The arrays the plan refers to are held by address: the multipoles (of the
// element or knl_tot of the plan), the radiation record
#define MAGNET_PLAN_ADDR(ptr) ((int64_t)(size_t)(ptr))

GPUFUN XT_INLINE
const xt_float_or_tpsa* MagnetField_knl(const MagnetField field) {
    return (const xt_float_or_tpsa*)(size_t)MagnetField_get_knl(field);
}

GPUFUN XT_INLINE
const xt_float_or_tpsa* MagnetField_ksl(const MagnetField field) {
    return (const xt_float_or_tpsa*)(size_t)MagnetField_get_ksl(field);
}


// The radiation record of a body (held by address in the plan)
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
GPUFUN XT_INLINE
SynchrotronRadiationRecordData MagnetBody_radiation_record(const MagnetBody body) {
    return (SynchrotronRadiationRecordData)(size_t)MagnetBody_get_radiation_record(body);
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

// A face of the element, reset, for the element to set before MagnetPlan_prepare
GPUFUN XT_INLINE
MagnetFace MagnetPlan_new_face(
    MagnetPlan plan, const uint8_t is_exit_face, const uint8_t backtrack
) {
    const MagnetFace face = MagnetPlan_face(plan, is_exit_face, backtrack);
    MagnetFace_reset(face, is_exit_face);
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

// A plan for the time of a TPSA track call, its TPSAs owned here: made after
// the TPSA default scope (xt_tpsa::default_scope), freed before it ends
struct MagnetPlanTpsaStorage {
    alignas(8) char data[MAGNET_PLAN_SIZE] = {};
    MagnetPlanTpsaStorage() {
        MagnetPlan_for_each_strength(plan(), [](double* p) { new (p) xt_float_or_tpsa(0.); });
    }
    ~MagnetPlanTpsaStorage() {
        MagnetPlan_for_each_strength(plan(), [](double* p) {
            XT_FLOAT_OR_TPSA_REF(p).~xt_float_or_tpsa();
        });
    }
    MagnetPlanTpsaStorage(const MagnetPlanTpsaStorage&) = delete;
    MagnetPlanTpsaStorage& operator=(const MagnetPlanTpsaStorage&) = delete;
    MagnetPlan plan() { return (MagnetPlan)(void*)data; }
};
#endif

#endif // XTRACK_MAGNET_PLAN_H
