// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2026.                 //
// ######################################### //

#ifndef XTRACK_MAGNETOVERLAPPEDCAVITY_H
#define XTRACK_MAGNETOVERLAPPEDCAVITY_H

#include "xtrack/headers/track.h"
#include "xtrack/beam_elements/elements_src/track_magnet_overlapped_cavity.h"

GPUFUN
void MagnetOverlappedCavity_track_local_particle(
        MagnetOverlappedCavityData el,
        LocalParticle* part0
) {

    track_magnet_overlapped_cavity_particles(
        /*weight*/                1.,
        /*part0*/                 part0,
        /*length*/                MagnetOverlappedCavityData_get_length(el),
        /*order*/                 MagnetOverlappedCavityData_get_order(el),
        /*inv_factorial_order*/   MagnetOverlappedCavityData_get_inv_factorial_order(el),
        /*knl*/                   MagnetOverlappedCavityData_getp1_knl(el, 0),
        /*ksl*/                   MagnetOverlappedCavityData_getp1_ksl(el, 0),
        /*ks*/                    MagnetOverlappedCavityData_get_ks(el),
        /*num_multipole_kicks*/   MagnetOverlappedCavityData_get_num_kicks(el),
        /*model*/                 ((MagnetOverlappedCavityData_get_model(el) == 1) ? 0 : MagnetOverlappedCavityData_get_model(el)), // longitudinal-kick is adaptive
        /*integrator*/            MagnetOverlappedCavityData_get_integrator(el),
        /*radiation_flag*/        MagnetOverlappedCavityData_get_radiation_flag(el),
        /*radiation_flag_parent*/ 0, // not used here
        /*radiation_record*/      (SynchrotronRadiationRecordData) MagnetOverlappedCavityData_getp_internal_record(el, part0),
        /*delta_taper*/           MagnetOverlappedCavityData_get_delta_taper(el),
        /*body_active*/           1,
        /*edge_entry_active*/     MagnetOverlappedCavityData_get_edge_entry_active(el),
        /*edge_exit_active*/      MagnetOverlappedCavityData_get_edge_exit_active(el),
        /*voltage*/               MagnetOverlappedCavityData_get_voltage(el),
        /*frequency*/             MagnetOverlappedCavityData_get_frequency(el),
        /*harmonic*/              MagnetOverlappedCavityData_get_harmonic(el),
        /*lag*/                   MagnetOverlappedCavityData_get_lag(el),
        /*phase*/                 MagnetOverlappedCavityData_get_phase(el),
        /*lag_taper*/             MagnetOverlappedCavityData_get_lag_taper(el),
        /*phase_taper*/           MagnetOverlappedCavityData_get_phase_taper(el),
        /*absolute_time*/         MagnetOverlappedCavityData_get_absolute_time(el),
        /*rf_edge_entry_active*/  MagnetOverlappedCavityData_get__rf_edge_entry_active(el),
        /*rf_edge_exit_active*/   MagnetOverlappedCavityData_get__rf_edge_exit_active(el),
        /*rf_reversed*/           MagnetOverlappedCavityData_get__rf_reversed(el),
        /*counter_amplitude*/     MagnetOverlappedCavityData_get_counter_wave_amplitude(el),
        /*counter_phase*/         MagnetOverlappedCavityData_get_counter_wave_phase(el),
        /*n_cells*/               MagnetOverlappedCavityData_get_n_cells(el),
        /*radial_order*/          MagnetOverlappedCavityData_get_radial_order(el),
        /*slice_offset*/          0.
    );
}

#endif // XTRACK_MAGNETOVERLAPPEDCAVITY_H
