#ifndef XTRACK_COMPUTE_POTENTIAL_COEFFICIENTS_H
#define XTRACK_COMPUTE_POTENTIAL_COEFFICIENTS_H

#include "compute_potential_coefficients_straight.h"
#include "compute_potential_coefficients_bent.h"

GPUFUN
void bfieldexpansion_update_evaluation_bounds(
    BFieldExpansionData el, const int64_t straight) {
    // Index the nonzero polynomials and find the orders needed to evaluate them.
    const int ncoef = BFieldExpansionData_get__ncoef(el);
    const int nm = BFieldExpansionData_get__nm(el);
    const int moff = BFieldExpansionData_get__moff(el);
    const int deg = BFieldExpansionData_get__potential_degree(el);
    GPUGLMEM const double *c = BFieldExpansionData_getp1__c(el, 0);

    // Record nonzero polynomials in row order so evaluation can skip zeros.
    GPUGLMEM int64_t* nonzero_i_indices = BFieldExpansionData_getp1__nonzero_i_indices(el, 0);
    GPUGLMEM int64_t* nonzero_m_indices = BFieldExpansionData_getp1__nonzero_m_indices(el, 0);
    int64_t num_nonzero_terms = 0;
    int last_i = -1, first_m = nm, last_m = -1, last_k = 0;
    for (int i = 0; i < ncoef; ++i) {
        for (int m = 0; m < nm; ++m) {
            int nonzero = 0;
            for (int k = 0; k <= deg; ++k) {
                if (c[(i * nm + m) * (deg + 1) + k] != 0.0) {
                    nonzero = 1;
                    last_i = i;
                    if (m < first_m) first_m = m;
                    if (m > last_m) last_m = m;
                    if (k > last_k) last_k = k;
                }
            }
            if (nonzero) {
                nonzero_i_indices[num_nonzero_terms] = i;
                nonzero_m_indices[num_nonzero_terms] = m;
                num_nonzero_terms++;
            }
        }
    }

    BFieldExpansionData_set__num_nonzero_terms(el, num_nonzero_terms);
    // Vector potentials can require one more y power than the scalar potential.
    const int requested = BFieldExpansionData_get_num_phi(el);
    int num_phi = last_i < 0 ? -1 : last_i + 1;
    if (num_phi > requested) num_phi = requested;
    BFieldExpansionData_set__eval_num_phi(el, num_phi);
    BFieldExpansionData_set__eval_degree(el, last_k);

    // Convert the occupied storage columns back to horizontal powers.
    BFieldExpansionData_set__eval_mmin(el,
        last_i < 0 || straight ? 0 : first_m - moff);
    BFieldExpansionData_set__eval_mmax(el, last_i < 0 ? -1 : last_m - moff);
}

GPUKERN
void compute_potential_coefficients(BFieldExpansionData el) {
    // Build the scalar potential in the element's geometry and update the
    // evaluation bounds. The caller clears the coefficient array first.

    VECTORIZE_OVER(ii, 1);
        const int64_t straight = BFieldExpansionData_get_straight(el);
        if (straight) {
            compute_potential_coefficients_straight(el);
        }
        else {
            compute_potential_coefficients_bent(el);
        }
        bfieldexpansion_update_evaluation_bounds(el, straight);
    END_VECTORIZE;
}

#endif
