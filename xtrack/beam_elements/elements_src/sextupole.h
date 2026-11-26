// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2023.                 //
// ######################################### //

#ifndef XTRACK_SEXTUPOLE_H
#define XTRACK_SEXTUPOLE_H

#include "xtrack/headers/track.h"
#include "xtrack/headers/factorial.h"
#include "xtrack/beam_elements/elements_src/track_magnet.h"
#include "xtrack/beam_elements/elements_src/edge_load.h"
#include "xtrack/beam_elements/elements_src/magnet_config.h"

// The magnet, as a plan for track_magnet_particles (the misalignment is
// added by Sextupole_prepare_plan, track_magnet_element.h)
GPUFUN
void Sextupole_prepare_magnet(
        SextupoleData el,
        MagnetPlan plan,
        LocalParticle* part0
) {

    const uint8_t backtrack = LocalParticle_check_track_flag(part0, XS_FLAG_BACKTRACK);
    MagnetFace entry_face = MagnetPlan_set_entry_face(plan, backtrack);
    EDGE_LOAD_STRAIGHT(entry_face, SextupoleData_get_, el, entry);
    MagnetFace exit_face = MagnetPlan_set_exit_face(plan, backtrack);
    EDGE_LOAD_STRAIGHT(exit_face, SextupoleData_get_, el, exit);

    // clang-format off
    MagnetSettings magnet;
    MagnetSettings_init_default(&magnet);
    magnet.length                   = SextupoleData_get_length(el);
    magnet.order                    = SextupoleData_get_order(el);
    magnet.inv_factorial_order      = SextupoleData_get_inv_factorial_order(el);
    magnet.knl                      = SextupoleData_getp1_knl(el, 0);
    magnet.ksl                      = SextupoleData_getp1_ksl(el, 0);
    magnet.order_rel                = SextupoleData_len_knl_rel(el) - 1;  // order_rel is derived from the length of knl_rel and ksl_rel arrays
    magnet.knl_rel                  = SextupoleData_getp1_knl_rel(el, 0);
    magnet.ksl_rel                  = SextupoleData_getp1_ksl_rel(el, 0);
    magnet.rel_ref_strength         = SextupoleData_get_length(el) * ((SextupoleData_get_main_is_skew(el)) ? SextupoleData_get_k2s(el) : SextupoleData_get_k2(el));
    magnet.num_multipole_kicks      = SextupoleData_get_num_multipole_kicks(el);
    magnet.model                    = magnet_or_default(SextupoleData_get_model(el), SEXTUPOLE_DEFAULT_MODEL);
    magnet.integrator               = magnet_or_default(SextupoleData_get_integrator(el), SEXTUPOLE_DEFAULT_INTEGRATOR);
    magnet.radiation_flag           = SextupoleData_get_radiation_flag(el);
    #if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    magnet.radiation_record = (SynchrotronRadiationRecordData)
        SextupoleData_getp_internal_record(el, part0);
    #endif
    magnet.delta_taper              = SextupoleData_get_delta_taper(el);
    magnet.k2                       = SextupoleData_get_k2(el);
    magnet.k2s                      = SextupoleData_get_k2s(el);
    // Kept at default (MagnetSettings_init_default):
    //     weight, h, hxl, k0, k1, k3,
    //     k0s, k1s, k3s, ks, dks_ds, x0_solenoid, y0_solenoid, rbend_model,
    //     rbend_compensate_sagitta, rbend_shift, rbend_angle_diff,
    //     length_straight, body_active
    // clang-format on
    MagnetPlan_prepare(plan, &magnet, part0);
}

#endif // XTRACK_SEXTUPOLE_H