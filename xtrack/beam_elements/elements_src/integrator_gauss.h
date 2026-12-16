// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2026.                 //
// ######################################### //
#ifndef XTRACK_INTEGRATOR_GAUSS_H
#define XTRACK_INTEGRATOR_GAUSS_H

#define INTEGRATOR_GAUSS4 6
#define INTEGRATOR_GAUSS6 7

// Butcher tableau for Gauss-Legendre collocation.
#define GAUSS_LEGENDRE_MAX_STAGES 3
typedef struct {
    int stages;
    double c[GAUSS_LEGENDRE_MAX_STAGES];
    double a[GAUSS_LEGENDRE_MAX_STAGES][GAUSS_LEGENDRE_MAX_STAGES];
    double b[GAUSS_LEGENDRE_MAX_STAGES];
} GaussLegendreRule;

// Gauss-Legendre coefficients (two and three stages).
#define GAUSS_LEGENDRE4_C {.21132486540518713, .7886751345948129}
#define GAUSS_LEGENDRE4_A {{.25, -.038675134594812866}, {.5386751345948129, .25}}
#define GAUSS_LEGENDRE4_B {.5, .5}

#define GAUSS_LEGENDRE6_C {.5 - sqrt(15.) / 10., .5, .5 + sqrt(15.) / 10.}
#define GAUSS_LEGENDRE6_A {{5. / 36., 2. / 9. - sqrt(15.) / 15., 5. / 36. - sqrt(15.) / 30.}, \
                     {5. / 36. + sqrt(15.) / 24., 2. / 9., 5. / 36. - sqrt(15.) / 24.}, \
                     {5. / 36. + sqrt(15.) / 30., 2. / 9. + sqrt(15.) / 15., 5. / 36.}}
#define GAUSS_LEGENDRE6_B {5. / 18., 4. / 9., 5. / 18.}

#endif
