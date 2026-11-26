// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2023.                 //
// ######################################### //

#ifndef XTRACK_COMMON_H
#define XTRACK_COMMON_H

#include "xtrack/headers/track.h"

// Access scalar/TPSA objects held in storage declared as doubles.
// TPSA objects must already be constructed in that storage.
#ifdef XTRACK_TPSA_TRACK
    #define XT_FLOAT_OR_TPSA_REF(ptr) (*reinterpret_cast<xt_float_or_tpsa*>(ptr))
#else
    #define XT_FLOAT_OR_TPSA_REF(ptr) (*(ptr))
#endif
#define XT_FLOAT_OR_TPSA_PTR(ptr) (&XT_FLOAT_OR_TPSA_REF(ptr))

// asin(z)/z, regular at z = 0 (series on the constant part, like MAD-NG asinc)
GPUFUN
xt_float_or_tpsa asinc(xt_float_or_tpsa_arg z) {
    if (fabs(xt_float_or_tpsa_const_part(z)) < 1e-4) {
        xt_float_or_tpsa const z2 = POW2(z);
        return 1. + z2 * (1. / 6 + z2 * (3. / 40 + z2 * (5. / 112)));
    }
    return asin(z) / z;
}

// sinh(sqrt(m))/sqrt(m) and cosh(sqrt(m)), with sinhc(0) = 1.
GPUFUN
void sincoshq(
    xt_float_or_tpsa_arg m,
    xt_float_or_tpsa* sinhc_f,
    xt_float_or_tpsa* cosh_f
) {
#ifdef XTRACK_TPSA_TRACK
    std::tie(*sinhc_f, *cosh_f) = mad::sincoshq(m);
#else
    const double f = sqrt(m);
    *cosh_f = cosh(f);
    *sinhc_f = f == 0. ? 1. : sinh(f) / f;
#endif
}

#endif  // XTRACK_COMMON_H
