// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2026.                 //
// ######################################### //

#ifndef XTRACK_FIELDEXPANSIONCAVITY_H
#define XTRACK_FIELDEXPANSIONCAVITY_H

#include "xtrack/beam_elements/elements_src/track_rf.h"

GPUFUN
void FieldExpansionCavity_track_local_particle(FieldExpansionCavityData el, LocalParticle* part0)
{
    const int64_t order = FieldExpansionCavityData_get_order(el);
    const int64_t max_order = FieldExpansionCavityData_len_knl(el) - 1;
    track_rf_harmonic_particles(
        /*part0*/                 part0,
        /*weight*/                1.,
        /*length*/                FieldExpansionCavityData_get_length(el),
        /*voltage*/               FieldExpansionCavityData_get_voltage(el),
        /*frequency*/             FieldExpansionCavityData_get_frequency(el),
        /*harmonic*/              FieldExpansionCavityData_get_harmonic(el),
        /*lag*/                   FieldExpansionCavityData_get_lag(el),
        /*phase*/                 FieldExpansionCavityData_get_phase(el),
        /*lag_taper*/             FieldExpansionCavityData_get_lag_taper(el),
        /*phase_taper*/           FieldExpansionCavityData_get_phase_taper(el),
        /*calibration_beta*/      FieldExpansionCavityData_get_calibration_beta(el),
        /*num_harmonics*/         FieldExpansionCavityData_len_wave_numbers(el),
        /*wave_numbers*/          FieldExpansionCavityData_getp1_wave_numbers(el, 0),
        /*amplitudes_re*/         FieldExpansionCavityData_getp1_amplitudes_re(el, 0),
        /*amplitudes_im*/         FieldExpansionCavityData_getp1_amplitudes_im(el, 0),
        /*table_points*/          FieldExpansionCavityData_len_field_table(el) / RF_MODEL_TABLE_ROW,
        /*table_z0*/              FieldExpansionCavityData_get_field_table_z0(el),
        /*table_dz*/              FieldExpansionCavityData_get_field_table_dz(el),
        /*table_key*/             FieldExpansionCavityData_getp1_field_table_key(el, 0),
        /*table*/                 FieldExpansionCavityData_getp1_field_table(el, 0),
        /*radial_order*/          FieldExpansionCavityData_get_radial_order(el),
        /*edge_entry_active*/     FieldExpansionCavityData_get__rf_edge_entry_active(el),
        /*edge_exit_active*/      FieldExpansionCavityData_get__rf_edge_exit_active(el),
        /*rf_reversed*/           FieldExpansionCavityData_get__rf_reversed(el),
        /*absolute_time*/         FieldExpansionCavityData_get_absolute_time(el),
        /*num_kicks*/             FieldExpansionCavityData_get_num_kicks(el),
        /*model*/                 FieldExpansionCavityData_get_model(el),
        /*integrator*/            FieldExpansionCavityData_get_integrator(el),
        /*radiation_flag*/        FieldExpansionCavityData_get_radiation_flag(el),
        /*radiation_flag_parent*/ 0, // not used here
        /*radiation_record*/      (SynchrotronRadiationRecordData) FieldExpansionCavityData_getp_internal_record(el, part0),
        /*ks*/                    FieldExpansionCavityData_get_ks(el),
        /*order*/                 order < max_order ? order : max_order,
        /*knl*/                   FieldExpansionCavityData_getp1_knl(el, 0),
        /*ksl*/                   FieldExpansionCavityData_getp1_ksl(el, 0),
        /*delta_taper*/           FieldExpansionCavityData_get_delta_taper(el),
        /*magnet_edge_entry_active*/ FieldExpansionCavityData_get_edge_entry_active(el),
        /*magnet_edge_exit_active*/  FieldExpansionCavityData_get_edge_exit_active(el),
        /*slice_offset*/          0.
    );
}

#endif  // XTRACK_FIELDEXPANSIONCAVITY_H
