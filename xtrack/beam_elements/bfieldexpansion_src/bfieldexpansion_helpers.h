#ifndef XTRACK_BFIELDEXPANSION_HELPERS_H
#define XTRACK_BFIELDEXPANSION_HELPERS_H

GPUFUN
int cidx(int i, int m, int k, int nm, int moff, int deg) {
    // Return the flat index of c[i,m,k]. The power k of s varies fastest,
    // then the horizontal power m, then the vertical order i. Adding moff
    // maps the lowest horizontal power to array index zero.

    return (i * nm + (m+moff)) * (deg + 1) + k;
}

typedef struct {
    int num_phi; /* requested output order in y */
    int ncoef;   /* stored phi_i coefficients: 0..num_phi+1 */
    int deg, eval_deg; /* allocated potential degree and populated degree */
    int mmin, mmax, moff, nm;
    double h;
    double straight;
    GPUGLMEM const double *c;  /* c[i,m,k], polynomial coeff of s^k in q^m term */
    /* Nonzero polynomials c[i,m](s), sorted by i and then m.
     * nonzero_i_indices stores i; nonzero_m_indices stores m + moff, where m
     * is the power of x (straight) or q = 1+h*x (curved).
     * Only the first num_nonzero_terms entries are used. */
    int64_t num_nonzero_terms;
    GPUGLMEM const int64_t* nonzero_i_indices;
    GPUGLMEM const int64_t* nonzero_m_indices;
} Expansion;

/* Field and potentials at a point: TPSA in TPSA tracking, since they depend
 * on the coordinates */
typedef struct FieldValue_s {
    xt_float_or_tpsa phi;
    xt_float_or_tpsa Bx, By, Bs;
    xt_float_or_tpsa Ax, Ay, As;
    xt_float_or_tpsa dAx_dx, dAx_dy, dAx_ds;
    xt_float_or_tpsa dAs_dx, dAs_dy, dAs_ds;
} FieldValue;

typedef struct HamiltonianFlow_s {
    xt_float_or_tpsa rhs[6]; /* canonical flow dz/ds */
    FieldValue pot;
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    double delta, dl_ds;
#endif
} HamiltonianFlow;

GPUFUN
void bfieldexpansion_reset_field_value(FieldValue *out) {
    // Clear the field, potentials and derivatives before summing the expansion.
    out->phi = 0.0;
    out->Bx = 0.0;
    out->By = 0.0;
    out->Bs = 0.0;
    out->Ax = 0.0;
    out->Ay = 0.0;
    out->As = 0.0;
    out->dAx_dx = 0.0;
    out->dAx_dy = 0.0;
    out->dAx_ds = 0.0;
    out->dAs_dx = 0.0;
    out->dAs_dy = 0.0;
    out->dAs_ds = 0.0;
}

GPUFUN
GPUGLMEM const double *ccptr(const Expansion *f, int i, int m) {
    // Return the start of the polynomial in s for row i and storage column m.
    // The caller has already included the horizontal index offset.

    return f->c + (((size_t)i * (size_t)f->nm + (size_t)m) * (size_t)(f->deg + 1));
}

GPUFUN
void poly_eval_d2(GPUGLMEM const double *p, int deg, double s,
                  double *v, double *d1, double *d2) {
    // Evaluate a polynomial and its first two derivatives at s in one Horner pass.
    double a = p[deg], b = 0.0, c=0.0;
    for (int k = deg - 1; k >= 0; --k) {
        c = c * s + 2.0 * b;
        b = b * s + a;
        a = a * s + p[k];
    }
    *v = a;
    *d1 = b;
    *d2 = c;
}

GPUFUN
void delta_from_ptau(
    const double beta0,
    xt_float_or_tpsa_arg ptau,
    xt_float_or_tpsa* delta,
    xt_float_or_tpsa* delta1,
    xt_float_or_tpsa* ddelta1
) {
    // Convert ptau to delta and return 1 + delta and its derivative with
    // respect to ptau for Hamilton's equations.

    {
        const xt_float_or_tpsa r = 1.0 + 2.0 * ptau / beta0 + ptau * ptau;
        *delta1 = sqrt(r);
        *delta = *delta1 - 1.0;
        *ddelta1 = (1.0 / beta0 + ptau) / (*delta1);
    }
}

#endif
