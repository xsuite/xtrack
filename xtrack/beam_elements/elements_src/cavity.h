// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2021.                 //
// ######################################### //

#ifndef XTRACK_CAVITY_H
#define XTRACK_CAVITY_H

#include "xtrack/beam_elements/elements_src/track_rf.h"

GPUFUN
void Cavity_track_local_particle(CavityData el, LocalParticle* part0)
{
    track_rf_particles(
        /*weight*/                1.,
        /*part0*/                 part0,
        /*length*/                CavityData_get_length(el),
        /*voltage*/               CavityData_get_voltage(el),
        /*frequency*/             CavityData_get_frequency(el),
        /*harmonic*/              CavityData_get_harmonic(el),
        /*lag*/                   CavityData_get_lag(el),
        /*phase*/                 CavityData_get_phase(el),
        /*transverse_voltage*/    0.,
        /*transverse_lag*/        0.,
        /*transverse_phase*/      0.,
        /*absolute_time*/         CavityData_get_absolute_time(el),
        /*order*/                 -1, // not used here
        /*knl*/                   NULL,
        /*ksl*/                   NULL,
        /*pn*/                    NULL,
        /*ps*/                    NULL,
        /*phase_n*/               NULL,
        /*phase_s*/               NULL,
        /*num_kicks*/             CavityData_get_num_kicks(el),
        /*model*/                 CavityData_get_model(el),
        /*default_model*/         6, // drift-kick-drift-expanded
        /*integrator*/            CavityData_get_integrator(el),
        /*default_integrator*/    3, // Uniform
        /*radiation_flag*/        CavityData_get_radiation_flag(el),
        /*radiation_flag_parent*/ 0, // not used here
        /*radiation_record*/      (SynchrotronRadiationRecordData) CavityData_getp_internal_record(el, part0),
        /*lag_taper*/             CavityData_get_lag_taper(el),
        /*phase_taper*/           CavityData_get_phase_taper(el),
        /*body_active*/           1,
        /*edge_entry_active*/     CavityData_get__rf_edge_entry_active(el),
        /*edge_exit_active*/      CavityData_get__rf_edge_exit_active(el),
        /*counter_amplitude*/     CavityData_get_counter_wave_amplitude(el),
        /*counter_phase*/         CavityData_get_counter_wave_phase(el),
        /*n_cells*/               CavityData_get_n_cells(el),
        /*radial_order*/          CavityData_get_radial_order(el),
        /*rf_reversed*/           CavityData_get__rf_reversed(el),
        /*slice_offset*/          0.
    );

}

#endif  // XTRACK_CAVITY_H
