#ifndef XTRACK_COMPUTE_POTENTIAL_COEFFICIENTS_BENT_H
#define XTRACK_COMPUTE_POTENTIAL_COEFFICIENTS_BENT_H

#include "bfieldexpansion_helpers.h"

GPUFUN
void compute_potential_coefficients_bent(BFieldExpansionData el){
    // Compute the scalar potential coefficients of q^m s^k y^i/i! in a
    // curved frame, where q = 1 + h*x. Higher orders can have negative m.

    const double h  = BFieldExpansionData_get_h(el);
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
    const int mmin = BFieldExpansionData_get__mmin(el);
    const int moff = BFieldExpansionData_get__moff(el);
    const int nm   = BFieldExpansionData_get__nm(el);

    GPUGLMEM double *c = BFieldExpansionData_getp1__c(el, 0);

    // Cache 1/n! and 1/h^n for the change of variable x = (q - 1)/h.
    int nmax = (na > nb) ? na : nb;
    GPUGLMEM double *invfact = BFieldExpansionData_getp1__V(el, 0);
    GPUGLMEM double *invhpow = BFieldExpansionData_getp1__D1(el, 0);
    invfact[0] = 1.0;
    invhpow[0] = 1.0;
    for (int n = 1; n <= nmax; ++n) {
        invfact[n] = invfact[n - 1] / (double)n;
        invhpow[n] = invhpow[n - 1] / h;
    }

    // Integrate -Bs on axis to set phi_0 at q = 1.
    for (int k = 0; k < nsol; ++k) c[cidx(0,0,k+1,nm,moff,deg)] = -scale * ksolc[k] / (double)(k + 1);

    // Integrate -Bx along x and expand the result in powers of q.
    /* Skew profile contribution to phi_0(q,s) = sum_m c[0,m](s) q^m
    c[0,m] = -scale_polynomial sum_(n>=max(m,1)) (-1)^(n-m) / (h^n m! (n-m)!) ksc[n-1](s) */
    for (int m = 0; m <= na; ++m) {
        for (int n = (m > 1 ? m : 1); n <= na; ++n) {
            double sgn = ((n - m) & 1) ? -1.0 : 1.0;
            double fac = -sgn * invhpow[n] * invfact[m] * invfact[n - m];
            if (n <= nac) {
                GPUGLMEM const double *an = ksc + (size_t)(n - 1) * (size_t)width_a;
                for (int k = 0; k < width_a; ++k) c[cidx(0,m,k,nm,moff,deg)] += fac * (scale * an[k]);
            }
            if (n <= 4) {
                c[cidx(0,m,0,nm,moff,deg)] += fac * ks[n - 1];
            }
            if (n <= nal) {
                c[cidx(0,m,0,nm,moff,deg)] += fac * BFieldExpansionData_get_ksl(el, n - 1) * inv_length;
            }
        }
    }

    // Expand the midplane value of -By in powers of q.
    /* Normal profile contribution to phi_1(q,s) = sum_m c[1,m](s) q^m
    c[1,m] = -scale_polynomial sum_(n>=m+1) (-1)^(n-1-m) / (h^(n-1) m! (n-1-m)!) knc[n-1](s) */
    if (ncoef > 1) {
        for (int m = 0; m <= nb - 1; ++m) {
            for (int n = m + 1; n <= nb; ++n) {
                double sgn = ((n - 1 - m) & 1) ? -1.0 : 1.0;
                double fac = -sgn * invhpow[n - 1] * invfact[m] * invfact[n - 1 - m];
                if (n <= nbc) {
                    GPUGLMEM const double *bn = knc + (size_t)(n - 1) * (size_t)width_b;
                    for (int k = 0; k < width_b; ++k) c[cidx(1,m,k,nm,moff,deg)] += fac * (scale * bn[k]);
                }
                if (n <= 4) {
                    c[cidx(1,m,0,nm,moff,deg)] += fac * kn[n - 1];
                }
                if (n <= nbl) {
                    c[cidx(1,m,0,nm,moff,deg)] += fac * BFieldExpansionData_get_knl(el, n - 1) * inv_length;
                }
            }
        }
    }

    // Use Laplace's equation to obtain row i+2 from row i, lowering
    // each power of q by two.
    /* c[i+2,m] = -(d_s^2 + h^2 (m+2)^2) c[i,m+2]
    implemented for polynomial expansion of c[i,m] in powers of s
    C[i+2,m,k] = -(C[i,m+2,k+2]*(k+2)*(k+1) + C[i,m+2,k]*h^2*(m+2)^2) */
    for (int i = 0; i + 2 < ncoef; ++i) {
        for (int m = mmin; m <= mmax - 2; ++m) {
            double lam = h * h * (double)(m + 2) * (double)(m + 2);
            for (int k = 0; k <= deg; ++k) {
                double v = lam * c[cidx(i,m+2,k,nm,moff,deg)];
                if (k + 2 <= deg) {
                    v += (double)(k + 2) * (double)(k + 1) * c[cidx(i,m+2,k+2,nm,moff,deg)];
                }
                c[cidx(i+2,m,k,nm,moff,deg)] = -v;
            }
        }
    }
}

#endif
