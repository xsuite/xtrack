// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2023.                 //
// ######################################### //

#ifndef XTRACK_MAGNET_H
#define XTRACK_MAGNET_H

#include "xtrack/headers/track.h"
#include "xtrack/beam_elements/elements_src/track_magnet.h"
#include "xtrack/beam_elements/elements_src/edge_load.h"
#include "xtrack/beam_elements/elements_src/magnet_config.h"


GPUFUN
void Magnet_prepare_magnet(
        MagnetData el,
        MagnetPlan plan,
        LocalParticle* part0
) {

    const uint8_t backtrack = LocalParticle_check_track_flag(part0, XS_FLAG_BACKTRACK);
    MagnetFace entry_face = MagnetPlan_set_entry_face(plan, backtrack);
    EDGE_LOAD_BEND(entry_face, MagnetData_get_, el, entry);
    MagnetFace exit_face = MagnetPlan_set_exit_face(plan, backtrack);
    EDGE_LOAD_BEND(exit_face, MagnetData_get_, el, exit);

    // clang-format off
    MagnetSettings magnet;
    MagnetSettings_init_default(&magnet);
    magnet.length                   = MagnetData_get_length(el);
    magnet.order                    = MagnetData_get_order(el);
    magnet.inv_factorial_order      = MagnetData_get_inv_factorial_order(el);
    magnet.knl                      = MagnetData_getp1_knl(el, 0);
    magnet.ksl                      = MagnetData_getp1_ksl(el, 0);
    magnet.num_multipole_kicks      = MagnetData_get_num_multipole_kicks(el);
    magnet.model                    = magnet_or_default(MagnetData_get_model(el), BEND_DEFAULT_MODEL);
    magnet.integrator               = magnet_or_default(MagnetData_get_integrator(el), BEND_DEFAULT_INTEGRATOR);
    magnet.radiation_flag           = MagnetData_get_radiation_flag(el);
    #if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    magnet.radiation_record = (SynchrotronRadiationRecordData)
        MagnetData_getp_internal_record(el, part0);
    #endif
    magnet.delta_taper              = MagnetData_get_delta_taper(el);
    magnet.h                        = MagnetData_get_h(el);
    magnet.k0                       = MagnetData_get_k0(el);
    magnet.k1                       = MagnetData_get_k1(el);
    magnet.k2                       = MagnetData_get_k2(el);
    magnet.k3                       = MagnetData_get_k3(el);
    magnet.k0s                      = MagnetData_get_k0s(el);
    magnet.k1s                      = MagnetData_get_k1s(el);
    magnet.k2s                      = MagnetData_get_k2s(el);
    magnet.k3s                      = MagnetData_get_k3s(el);
    // Kept at default (MagnetSettings_init_default):
    //     weight, order_rel, knl_rel, ksl_rel, rel_ref_strength,
    //     hxl, ks, dks_ds,
    //     x0_solenoid, y0_solenoid, rbend_model, rbend_compensate_sagitta,
    //     rbend_shift, rbend_angle_diff, length_straight, body_active
    // clang-format on
    MagnetPlan_prepare(plan, &magnet, part0);
}

#endif