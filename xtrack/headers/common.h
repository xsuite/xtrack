// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2023.                 //
// ######################################### //

#ifndef XTRACK_COMMON_H
#define XTRACK_COMMON_H

#include "xtrack/headers/track.h"

// asin(z)/z, regular at z = 0 (series on the constant part, like MAD-NG asinc)
GPUFUN
xt_float_or_tpsa asinc(xt_float_or_tpsa_arg z) {
    if (fabs(xt_float_or_tpsa_const_part(z)) < 1e-4) {
        xt_float_or_tpsa const z2 = POW2(z);
        return 1. + z2 * (1. / 6 + z2 * (3. / 40 + z2 * (5. / 112)));
    }
    return asin(z) / z;
}

#endif  // XTRACK_COMMON_H
