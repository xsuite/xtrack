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
    MagnetPlan* plan,
    LocalParticle* part0
) {
    CONCAT(ELEMENT_NAME, _prepare_magnet)(el, plan, part0);

    // Statically thick classes only: the global aperture is checked after them
    #ifdef IS_THICK
        plan->is_thick = 1;
    #endif

    #ifdef ALLOW_ROT_AND_SHIFT
        MagnetTransform* tr = &plan->transform;
        tr->shift_x = GET_PARAM(el, shift_x);
        tr->shift_y = GET_PARAM(el, shift_y);
        tr->shift_s = GET_PARAM(el, shift_s);
        tr->rot_x_rad = GET_PARAM(el, rot_x_rad);
        tr->rot_y_rad = GET_PARAM(el, rot_y_rad);
        tr->rot_s_rad = GET_PARAM(el, rot_s_rad);
        tr->rot_s_rad_no_frame = GET_PARAM(el, rot_s_rad_no_frame);
        tr->active = NONZERO(tr->shift_x) || NONZERO(tr->shift_y) || NONZERO(tr->shift_s)
                     || NONZERO(tr->rot_x_rad) || NONZERO(tr->rot_y_rad)
                     || NONZERO(tr->rot_s_rad) || NONZERO(tr->rot_s_rad_no_frame);
        if (!tr->active) return;

        const double weight = GET_WEIGHT(el);
        #if defined(IS_THICK_DYNAMIC)
            const double length = GET_PARAM(el, isthick) ? GET_PARAM(el, length) : 0.0;
        #elif defined(IS_THICK)
            const double length = GET_PARAM(el, length);
        #else
            const double length = 0.0;
        #endif
        tr->length = length * weight;
        #ifdef CURVED
            tr->curved = 1;
            tr->angle = GET_PARAM(el, angle) * weight;
            tr->h = GET_PARAM(el, h);
        #else
            tr->curved = 0;
            tr->angle = 0.;
            tr->h = 0.;
        #endif

        tr->anchor = GET_PARAM(el, rot_shift_anchor);
        #ifdef IS_SLICE
            tr->anchor -= ELEMENT_GET(el, slice_offset);
        #endif

        tr->invalid = 0;
        #ifdef THIN_SLICE_OF_CURVED_ELEMENT
            tr->invalid = tr->rot_x_rad != 0.0 || tr->rot_y_rad != 0.0
                          || tr->rot_s_rad_no_frame != 0.0;
        #endif
    #endif
}

/* Tracking of the element on its own (element.track(), TPSA): its plan is
   made here, for the particles at hand.
*/
GPUFUN
void CONCAT(ELEMENT_NAME, _track_local_particle_with_transformations)(
    ELEMENT_DATA el,
    LocalParticle* part0
) {
    MagnetPlan plan;
    CONCAT(ELEMENT_NAME, _prepare_plan)(el, &plan, part0);
    track_magnet_particles(part0, &plan);
}


#undef ELEMENT_DATA
#undef ELEMENT_GET
#undef PARENT_GET
#undef GET_PARAM
#undef GET_WEIGHT
