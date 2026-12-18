// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2026.                 //
// ######################################### //
#ifndef XTRACK_INTEGRATOR_GAUSS_H
#define XTRACK_INTEGRATOR_GAUSS_H

#define INTEGRATOR_GAUSS4 6
#define INTEGRATOR_GAUSS6 7
#define INTEGRATOR_GAUSS8 8

// Butcher tableau for Gauss-Legendre collocation.
#define GAUSS_LEGENDRE_MAX_STAGES 4
typedef struct {
    int stages;
    double c[GAUSS_LEGENDRE_MAX_STAGES];
    double a[GAUSS_LEGENDRE_MAX_STAGES][GAUSS_LEGENDRE_MAX_STAGES];
    double b[GAUSS_LEGENDRE_MAX_STAGES];
} GaussLegendreRule;

// Gauss-Legendre coefficients (two to four stages).
#define GAUSS_LEGENDRE4_C {.21132486540518713, .7886751345948129}
#define GAUSS_LEGENDRE4_A {{.25, -.038675134594812866}, {.5386751345948129, .25}}
#define GAUSS_LEGENDRE4_B {.5, .5}

#define GAUSS_LEGENDRE6_C {.5 - sqrt(15.) / 10., .5, .5 + sqrt(15.) / 10.}
#define GAUSS_LEGENDRE6_A {{5. / 36., 2. / 9. - sqrt(15.) / 15., 5. / 36. - sqrt(15.) / 30.}, \
                     {5. / 36. + sqrt(15.) / 24., 2. / 9., 5. / 36. - sqrt(15.) / 24.}, \
                     {5. / 36. + sqrt(15.) / 30., 2. / 9. + sqrt(15.) / 15., 5. / 36.}}
#define GAUSS_LEGENDRE6_B {5. / 18., 4. / 9., 5. / 18.}

#define GAUSS_LEGENDRE8_C {0.069431844202973714, 0.33000947820757187, 0.66999052179242813, 0.93056815579702634}
#define GAUSS_LEGENDRE8_A {{0.086963711284363462, -0.026604180084998794, 0.012627462689404725, -0.0035551496857956833}, \
    {0.18811811749986806, 0.16303628871563652, -0.027880428602470895, 0.0067355005945381559}, \
    {0.16719192197418878, 0.35395300603374397, 0.16303628871563652, -0.014190694931141144}, \
    {0.1774825722545226, 0.31344511474186837, 0.35267675751627187, 0.086963711284363462}}
#define GAUSS_LEGENDRE8_B {0.17392742256872692, 0.32607257743127305, 0.32607257743127305, 0.17392742256872692}

#endif
