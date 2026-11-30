// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2021.                 //
// ######################################### //

#ifndef XTRACK_RFMULTIPOLE_H
#define XTRACK_RFMULTIPOLE_H

#include "xtrack/beam_elements/elements_src/track_rf.h"

GPUFUN
void RFMultipole_track_local_particle(RFMultipoleData el, LocalParticle* part0){

    track_rf_particles(
        /*weight*/                1.,
        /*part0*/                 part0,
        /*length*/                0.,
        /*voltage*/               RFMultipoleData_get_voltage(el),
        /*frequency*/             RFMultipoleData_get_frequency(el),
        /*harmonic*/              0.,
        /*lag*/                   RFMultipoleData_get_lag(el),
        /*phase*/                 RFMultipoleData_get_phase(el),
        /*transverse_voltage*/    0.,
        /*transverse_lag*/        0.,
        /*transverse_phase*/      0.,
        /*absolute_time*/         RFMultipoleData_get_absolute_time(el),
        /*order*/                 RFMultipoleData_get_order(el),
        /*knl*/                   RFMultipoleData_getp1_knl(el, 0),
        /*ksl*/                   RFMultipoleData_getp1_ksl(el, 0),
        /*pn*/                    RFMultipoleData_getp1_pn(el, 0),
        /*ps*/                    RFMultipoleData_getp1_ps(el, 0),
        /*phase_n*/               RFMultipoleData_getp1_phase_n(el, 0),
        /*phase_s*/               RFMultipoleData_getp1_phase_s(el, 0),
        /*num_kicks*/             1, // not used here
        /*model*/                 -1, // kick only
        /*default_model*/         0, // not used here
        /*integrator*/            0, // not used here
        /*default_integrator*/    0, // not used here
        /*radiation_flag*/        0, // not used here
        /*radiation_flag_parent*/ 0, // not used here
        /*radiation_record*/      NULL,
        /*lag_taper*/             0., // not used here
        /*phase_taper*/           0., // not used here
        /*body_active*/           1,
        /*edge_entry_active*/     0, // not used here
        /*edge_exit_active*/      0, // not used here
        /*counter_wave_amplitude*/ 0., // not used here
        /*counter_wave_phase*/    0., // not used here
        /*n_cells*/               0, // not used here
        /*radial_order*/          0, // not used here
        /*rf_reversed*/           0, // not used here
        /*slice_offset*/          0.
    );

}

#endif
