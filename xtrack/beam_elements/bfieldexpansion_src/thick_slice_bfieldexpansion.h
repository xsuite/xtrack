#ifndef XTRACK_THICK_SLICE_BFIELDEXPANSION_H
#define XTRACK_THICK_SLICE_BFIELDEXPANSION_H

#include "bfieldexpansion.h"

GPUFUN
double ThickSliceBFieldExpansionData_get_slice_offset(
        ThickSliceBFieldExpansionData el) {
    // Return the physical distance from the parent entrance to the slice
    // entrance, using the current parent length.

    return ThickSliceBFieldExpansionData_get__slice_offset_fraction(el)
        * ThickSliceBFieldExpansionData_get__parent_length(el);
}

GPUFUN
void ThickSliceBFieldExpansion_track_local_particle(
        ThickSliceBFieldExpansionData el, LocalParticle* part0) {
    // Track the slice over its own interval of the parent's field expansion.
    BFieldExpansionData parent = ThickSliceBFieldExpansionData_getp__parent(el);
    const double weight = ThickSliceBFieldExpansionData_get_weight(el);
    const double parent_length = BFieldExpansionData_get_length(parent);
    const double s_start = BFieldExpansionData_get_s_start(parent)
        + parent_length * ThickSliceBFieldExpansionData_get__slice_offset_fraction(el);

    // Round the slice share of the parent step count up to at least one.
    int64_t nstep = (int64_t)ceil(BFieldExpansionData_get_num_integration_steps(parent) * weight);
    if (nstep < 1) nstep = 1;

    // Resolve the parent radiation setting unless the slice overrides it.
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    int64_t radiation_flag = ThickSliceBFieldExpansionData_get_radiation_flag(el);
    if (radiation_flag == 10) { // ID_RADIATION_FROM_PARENT
        radiation_flag = BFieldExpansionData_get_radiation_flag(parent);
    }
    SynchrotronRadiationRecordData radiation_record = (SynchrotronRadiationRecordData)
        ThickSliceBFieldExpansionData_getp_internal_record(el, part0);
#else
    const int64_t radiation_flag = 0;
    SynchrotronRadiationRecordData radiation_record = NULL;
#endif

    BFieldExpansion_track_interval(parent, part0, parent_length * weight, s_start, nstep,
                                   radiation_flag, radiation_record);
}

#endif
