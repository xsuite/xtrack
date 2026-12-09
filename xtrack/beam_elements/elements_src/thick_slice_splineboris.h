#ifndef XTRACK_THICK_SLICE_SPLINEBORIS_H
#define XTRACK_THICK_SLICE_SPLINEBORIS_H

#include "xtrack/beam_elements/elements_src/splineboris.h"

GPUFUN
void ThickSliceSplineBoris_track_local_particle(
        ThickSliceSplineBorisData el, LocalParticle* part0) {
    SplineBorisData parent = ThickSliceSplineBorisData_getp__parent(el);
    const double weight = ThickSliceSplineBorisData_get_weight(el);
    const double parent_length = SplineBorisData_get_length(parent);
    const double s_start = ThickSliceSplineBorisData_get_slice_offset(el);
    int n_steps = (int)ceil(SplineBorisData_get_n_steps(parent) * weight);
    if (n_steps < 1) n_steps = 1;
    int64_t radiation_flag = ThickSliceSplineBorisData_get_radiation_flag(el);
    if (radiation_flag == 10){ // from parent
        radiation_flag = SplineBorisData_get_radiation_flag(parent);
    }
    SynchrotronRadiationRecordData record = (SynchrotronRadiationRecordData)
        ThickSliceSplineBorisData_getp_internal_record(el, part0);

    SplineBoris_track_interval(parent, part0, parent_length * weight, s_start, n_steps,
                               radiation_flag, record);
}

#endif
