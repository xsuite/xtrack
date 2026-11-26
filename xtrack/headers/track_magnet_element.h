/* Template for a magnet element's plan preparation and standalone tracking
   entry point. Define ELEMENT_NAME and, where applicable, ALLOW_ROT_AND_SHIFT,
   CURVED, IS_SLICE, IS_THICK, IS_THICK_DYNAMIC and THIN_SLICE_OF_CURVED_ELEMENT
   before inclusion. The element must provide ELEMENT_NAME_prepare_magnet.

   Included once per element class; deliberately has no include guard.
*/

#ifndef ELEMENT_NAME
    #error "This file must be included with ELEMENT_NAME macro defined."
#endif

#include "xtrack/headers/track.h"
#include "xtrack/beam_elements/elements_src/track_misalignments.h"

// Shorthand for `ElementClassNameData`
#define ELEMENT_DATA CONCAT(ELEMENT_NAME, Data)

// Retrieve parameters attached to the element object
#define ELEMENT_GET(el, param_name) CONCAT3(ELEMENT_DATA, _get_, param_name)(el)

#ifdef IS_SLICE
    // Retrieve parameters from the parent element
    #define PARENT_GET(el, param_name) CONCAT3(ELEMENT_DATA, _get__parent_, param_name)(el)
    // In case of a slice the parameters need to be retrieved from the parent...
    #define GET_PARAM(el, param_name) PARENT_GET(el, param_name)
    // ...except the weight, which lives in the slice itself
    #define GET_WEIGHT(el) CONCAT(ELEMENT_DATA, _get_weight)(el)
#else
    // Standard retrieval of parameters from the element
    #define GET_PARAM(el, param_name) ELEMENT_GET(el, param_name)
    // Since it's not a slice, weight is always 1.0
    #define GET_WEIGHT(_) 1.0
#endif



/* The plan of a magnet: the magnet (ELEMENT_NAME_prepare_magnet) and its
   misalignment, applied by track_magnet_particles. Not inlined: the classes
   prepared in one switch (prepare_magnet_plan) would add up their frames.
*/
GPUFUN XT_NOINLINE
void CONCAT(ELEMENT_NAME, _prepare_plan)(
    ELEMENT_DATA el,
    MagnetPlan plan,
    LocalParticle* part0
) {
    CONCAT(ELEMENT_NAME, _prepare_magnet)(el, plan, part0);

    // Statically thick classes only: the global aperture is checked after them
    #ifdef IS_THICK
        MagnetPlan_set_is_thick(plan, 1);
    #endif

    #ifdef ALLOW_ROT_AND_SHIFT
        const MagnetTransform tr = MagnetPlan_getp_transform(plan);
        const double shift_x = GET_PARAM(el, shift_x);
        const double shift_y = GET_PARAM(el, shift_y);
        const double shift_s = GET_PARAM(el, shift_s);
        const double rot_x_rad = GET_PARAM(el, rot_x_rad);
        const double rot_y_rad = GET_PARAM(el, rot_y_rad);
        const double rot_s_rad = GET_PARAM(el, rot_s_rad);
        const double rot_s_rad_no_frame = GET_PARAM(el, rot_s_rad_no_frame);
        const uint8_t active = NONZERO(shift_x) || NONZERO(shift_y) || NONZERO(shift_s)
                               || NONZERO(rot_x_rad) || NONZERO(rot_y_rad)
                               || NONZERO(rot_s_rad) || NONZERO(rot_s_rad_no_frame);
        MagnetTransform_set_shift_x(tr, shift_x);
        MagnetTransform_set_shift_y(tr, shift_y);
        MagnetTransform_set_shift_s(tr, shift_s);
        MagnetTransform_set_rot_x_rad(tr, rot_x_rad);
        MagnetTransform_set_rot_y_rad(tr, rot_y_rad);
        MagnetTransform_set_rot_s_rad(tr, rot_s_rad);
        MagnetTransform_set_rot_s_rad_no_frame(tr, rot_s_rad_no_frame);
        MagnetTransform_set_active(tr, active);
        if (!active) return;

        const double weight = GET_WEIGHT(el);
        #if defined(IS_THICK_DYNAMIC)
            const double length = GET_PARAM(el, isthick) ? GET_PARAM(el, length) : 0.0;
        #elif defined(IS_THICK)
            const double length = GET_PARAM(el, length);
        #else
            const double length = 0.0;
        #endif
        MagnetTransform_set_length(tr, length * weight);
        #ifdef CURVED
            MagnetTransform_set_curved(tr, 1);
            MagnetTransform_set_angle(tr, GET_PARAM(el, angle) * weight);
            MagnetTransform_set_h(tr, GET_PARAM(el, h));
        #else
            MagnetTransform_set_curved(tr, 0);
            MagnetTransform_set_angle(tr, 0.);
            MagnetTransform_set_h(tr, 0.);
        #endif

        double anchor = GET_PARAM(el, rot_shift_anchor);
        #ifdef IS_SLICE
            anchor -= ELEMENT_GET(el, slice_offset);
        #endif
        MagnetTransform_set_anchor(tr, anchor);

        uint8_t invalid = 0;
        #ifdef THIN_SLICE_OF_CURVED_ELEMENT
            invalid = rot_x_rad != 0.0 || rot_y_rad != 0.0 || rot_s_rad_no_frame != 0.0;
        #endif
        MagnetTransform_set_invalid(tr, invalid);
    #endif
}

#ifndef XTRACK_TPSA_TRACK
/* Tracking of the element on its own (element.track()): its plan is prepared
   by ELEMENT_NAME_prepare_plan_kernel, in a plan of the element, then the
   particles are tracked through it.
*/
GPUFUN
void CONCAT(ELEMENT_NAME, _track_local_particle_with_transformations)(
    ELEMENT_DATA el,
    LocalParticle* part0,
    MagnetPlan plan
) {
    track_magnet_particles(part0, plan);
}

/* Prepare the plan of the element for element.track(): one thread (the
   track flags of element.track() are those of forward tracking). */
GPUKERN
void CONCAT(ELEMENT_NAME, _prepare_plan_kernel)(
    ELEMENT_DATA el,
    MagnetPlan plan,
    GPUGLMEM int8_t* io_buffer
) {
    #if defined(XO_CONTEXT_CUDA)
        if (blockDim.x * blockIdx.x + threadIdx.x != 0) return;
    #elif defined(XO_CONTEXT_CL)
        if (get_global_id(0) != 0) return;
    #endif
    LocalParticle lpart;
    lpart.io_buffer = io_buffer;
    lpart.track_flags = 0;
    CONCAT(ELEMENT_NAME, _prepare_plan)(el, plan, &lpart);
}
#else
/* TPSA tracking of the element on its own: its plan is made here, its TPSAs
   owned by C (MagnetPlanTpsaStorage)
*/
GPUFUN
void CONCAT(ELEMENT_NAME, _track_local_particle_with_transformations)(
    ELEMENT_DATA el,
    LocalParticle* part0
) {
    MagnetPlanTpsaStorage storage;
    const MagnetPlan plan = storage.plan();
    CONCAT(ELEMENT_NAME, _prepare_plan)(el, plan, part0);
    track_magnet_particles(part0, plan);
}
#endif


#undef ELEMENT_DATA
#undef ELEMENT_GET
#undef PARENT_GET
#undef GET_PARAM
#undef GET_WEIGHT
