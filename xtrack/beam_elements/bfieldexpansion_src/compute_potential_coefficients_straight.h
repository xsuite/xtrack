#ifndef XTRACK_COMPUTE_POTENTIAL_COEFFICIENTS_STRAIGHT_H
#define XTRACK_COMPUTE_POTENTIAL_COEFFICIENTS_STRAIGHT_H

#include "bfieldexpansion_helpers.h"

GPUFUN
void compute_potential_coefficients_straight(BFieldExpansionData el){
    // Compute the scalar potential coefficients of x^m s^k y^i/i! from the
    // midplane field profiles and the on-axis longitudinal field.

    const int ncoef = BFieldExpansionData_get__ncoef(el);
    const int nac   = BFieldExpansionData_get_na(el);
    const int nbc   = BFieldExpansionData_get_nb(el);
    const int nal   = BFieldExpansionData_len_ksl(el);
    const int nbl   = BFieldExpansionData_len_knl(el);
    const int na    = nac > nal ? (nac > 4 ? nac : 4) : (nal > 4 ? nal : 4);
    const int nb    = nbc > nbl ? (nbc > 4 ? nbc : 4) : (nbl > 4 ? nbl : 4);

    // Read the normal and skew strengths through octupole order.
    const double kn[4] = {
        BFieldExpansionData_get_k0(el), BFieldExpansionData_get_k1(el), BFieldExpansionData_get_k2(el), BFieldExpansionData_get_k3(el)
    };
    const double ks[4] = {
        BFieldExpansionData_get_k0s(el), BFieldExpansionData_get_k1s(el), BFieldExpansionData_get_k2s(el), BFieldExpansionData_get_k3s(el)
    };

    // Use 1/length for integrated strengths and scale_polynomial for profiles.
    const double length = BFieldExpansionData_get_length(el);
    const double inv_length = length != 0.0 ? 1.0 / length : 0.0;
    const int width_a = nac ? BFieldExpansionData_len_ksc(el) / nac : 0;
    const int width_b = nbc ? BFieldExpansionData_len_knc(el) / nbc : 0;
    const double scale = BFieldExpansionData_get_scale_polynomial(el);
    const int nsol = BFieldExpansionData_len_ksolc(el);
    const int deg = BFieldExpansionData_get__potential_degree(el);
    GPUGLMEM const double *ksc = BFieldExpansionData_getp2_ksc(el, 0, 0);
    GPUGLMEM const double *knc = BFieldExpansionData_getp2_knc(el, 0, 0);
    GPUGLMEM const double *ksolc = BFieldExpansionData_getp1_ksolc(el, 0);

    // Locate the coefficient array and its horizontal power range.
    const int mmax = BFieldExpansionData_get__mmax(el);
    const int moff = BFieldExpansionData_get__moff(el);
    const int nm   = BFieldExpansionData_get__nm(el);

    GPUGLMEM double *c = BFieldExpansionData_getp1__c(el, 0);

    // Cache 1/n! to convert transverse derivatives to polynomial coefficients.
    int nmax = (na > nb) ? na : nb;
    GPUGLMEM double *invfact = BFieldExpansionData_getp1__V(el, 0);
    invfact[0] = 1.0;
    for (int n = 1; n <= nmax; ++n) {
        invfact[n] = invfact[n - 1] / (double)n;
    }

    // Integrate -Bs on axis to set phi_0(0,s).
    for (int k = 0; k < nsol; ++k) c[cidx(0,0,k+1,nm,moff,deg)] = -scale * ksolc[k] / (double)(k + 1);

    // Integrate -Bx along x to complete the midplane potential phi_0(x,s).
    for (int n = 1; n <= na; ++n) {
        const double fac = -invfact[n];
        if (n <= nac) {
            GPUGLMEM const double *an = ksc + (size_t)(n - 1) * (size_t)width_a;
            for (int k = 0; k < width_a; ++k) c[cidx(0,n,k,nm,moff,deg)] += fac * (scale * an[k]);
        }
        if (n <= 4) {
            c[cidx(0,n,0,nm,moff,deg)] += fac * ks[n - 1];
        }
        if (n <= nal) {
            c[cidx(0,n,0,nm,moff,deg)] += fac * BFieldExpansionData_get_ksl(el, n - 1) * inv_length;
        }
    }

    // The first vertical derivative phi_1 is -By on the midplane.
    if (ncoef > 1) {
        for (int n = 1; n <= nb; ++n) {
            const double fac = -invfact[n - 1];
            if (n <= nbc) {
                GPUGLMEM const double *bn = knc + (size_t)(n - 1) * (size_t)width_b;
                for (int k = 0; k < width_b; ++k) c[cidx(1,n-1,k,nm,moff,deg)] += fac * (scale * bn[k]);
            }
            if (n <= 4) {
                c[cidx(1,n-1,0,nm,moff,deg)] += fac * kn[n - 1];
            }
            if (n <= nbl) {
                c[cidx(1,n-1,0,nm,moff,deg)] += fac * BFieldExpansionData_get_knl(el, n - 1) * inv_length;
            }
        }
    }

    // Use Laplace's equation to obtain row i+2 from the x and s
    // derivatives of row i.
    for (int i = 0; i + 2 < ncoef; ++i) {
        for (int m = 0; m <= mmax; ++m) {
            for (int k = 0; k <= deg; ++k) {
                double v = 0.0;
                if (m + 2 <= mmax) {
                    v += (double)(m + 2) * (double)(m + 1) * c[cidx(i,m+2,k,nm,moff,deg)];
                }
                if (k + 2 <= deg) {
                    v += (double)(k + 2) * (double)(k + 1) * c[cidx(i,m,k+2,nm,moff,deg)];
                }
                c[cidx(i+2,m,k,nm,moff,deg)] = -v;
            }
        }
    }
}

#endif
