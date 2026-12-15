// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2026.                 //
// ######################################### //
#ifndef XTRACK_TPSA_XT_TPSA_H
#define XTRACK_TPSA_XT_TPSA_H

#include <cstdint>
#include <math.h>
#include <stdexcept>
#include "madng_tpsa.h"
#include "madng_log.h"
#include "mad_tpsa.hpp"

namespace xt_tpsa {
    class tracking_error : public std::runtime_error {
    public:
        explicit tracking_error(const char* message)
            : std::runtime_error(message) {}
    };

    extern "C" [[noreturn]] inline void throw_tracking_error(
            const char*, const char* message) {
        throw tracking_error(message);
    }

    // Install the throwing handler only while executing an Xtrack TPSA kernel.
    class error_scope {
    public:
        error_scope()
            : previous_handler(madng_tpsa_set_error_handler(throw_tracking_error)) {}

        ~error_scope() {
            madng_tpsa_set_error_handler(previous_handler);
        }

        error_scope(const error_scope&) = delete;
        error_scope& operator=(const error_scope&) = delete;

    private:
        madng_tpsa_error_handler previous_handler;
    };

    /* Subclass mad::tpsa to implement custom behaviours for Xtrack.
     *
     * Extend mad::tpsa so scalar constants can be promoted through normal C++
     * construction syntax, e.g. `tpsa a = 7.0;`, using the active prototype.
     * Do the same for constructors.
     */
    struct tpsa : public mad::tpsa {
        inline static thread_local tpsa_t* default_proto = nullptr;

        // Default to zero using the active tracking descriptor, as for scalar promotion.
        // Allow structs with TPSA fields to use = {0}: omitted fields are default-constructed.
        tpsa() : tpsa(0.) {}

        // Promote scalar constants using the active descriptor at first order only.
        tpsa(double value)
            : mad::tpsa(mad::tpsa_ref(default_proto)) {
            mad::tpsa::operator=(value);
        }

        // GCC resolves literal 0 against the deleted tpsa(nullptr_t) constructor
        // instead of tpsa(double) (which is what Clang does), so let's be explicit.
        tpsa(int value)
            : tpsa(static_cast<double>(value)) {}

        // Default mad::tpsa constructor does not copy coefficients. This can be a little
        // confusing, so we override it so that tpsa(tpsa) just makes a copy.
        // For a new TPSA (in tracking) that is zero it suffices to write:
        // `xt_tpsa::tpsa my_tpsa = 0;`: this will create a zero-valued TPSA using
        // the `default_proto` as the prototype. This should be sufficient for now.
        tpsa(const tpsa& value)
            : mad::tpsa(static_cast<const mad::tpsa&>(value)) {
            mad::tpsa::operator=(static_cast<const mad::tpsa&>(value));
        }

#if TPSA_USE_TMP
        // Forward MAD-NG expression temporaries so the base constructor takes their storage.
        tpsa(const mad::mad_prv_::tpsa_tmp_& value)
            : mad::tpsa(value) {}
#endif

        // Construct an xt_tpsa::tpsa as a copy of mad::tpsa
        template<class A>
        tpsa(const mad::tpsa_base<A>& value)
            : mad::tpsa(value) {
            mad::tpsa::operator=(value);
        }

        // Forwarding shim to mad::tpsa, returns our overloaded type
        tpsa& operator=(double value) {
            mad::tpsa::operator=(value);
            return *this;
        }

        // Forwarding shim to mad::tpsa, returns our overloaded type
        tpsa& operator=(const tpsa& value) {
            mad::tpsa::operator=(static_cast<const mad::tpsa&>(value));
            return *this;
        }

        // Forwarding shim to mad::tpsa, returns our overloaded type
        template<class A>
        tpsa& operator=(const mad::tpsa_base<A>& value) {
            mad::tpsa::operator=(value);
            return *this;
        }
};

// Keep this scope alive for the full lifetime of TPSA tracking, or for any
// other operation that may construct xt_tpsa::tpsa values from scalar constants.
struct default_scope {
    explicit default_scope(tpsa_t* proto)
        : previous_proto(tpsa::default_proto) {
        tpsa::default_proto = proto;
    }
    ~default_scope() {
        tpsa::default_proto = previous_proto;
    }

    default_scope(const default_scope&) = delete;
    default_scope& operator=(const default_scope&) = delete;

private:
    tpsa_t* previous_proto;
};
}

typedef xt_tpsa::tpsa xt_float_or_tpsa;
typedef const xt_float_or_tpsa& xt_float_or_tpsa_arg;

// Obtain only the constant part of a FloatOrTpsa value.
static inline double xt_float_or_tpsa_const_part(xt_float_or_tpsa_arg value) {
    return value[0];
}

// Test whether a FloatOrTpsa value has no non-zero TPSA coefficients.
static inline int xt_float_or_tpsa_is_zero(xt_float_or_tpsa_arg value) {
    return value.isnul();
}

// Test whether a map driven by this value can be skipped: it is below tol and
// carries no TPSA part (a zero-valued parameter still has a derivative).
static inline int xt_float_or_tpsa_is_negligible(xt_float_or_tpsa_arg value, double tol) {
    return fabs(value[0]) < tol && mad_tpsa_isval(value.ptr());
}

// Decode a scalar FloatOrTpsa slot stored as raw uint64_t bits.
static inline double xt_float_or_tpsa_bits_to_double(uint64_t bits) {
    union { uint64_t u; double d; } value;
    value.u = bits;
    return value.d;
}

// Promote a scalar constant to the active TPSA descriptor.
static inline xt_float_or_tpsa xt_float_or_tpsa_lift(double value) {
    return xt_float_or_tpsa(value);
}

// Decode a scalar FloatOrTpsa slot and promote it to the active TPSA descriptor.
static inline xt_float_or_tpsa xt_float_or_tpsa_lift(uint64_t bits) {
    return xt_float_or_tpsa_lift(xt_float_or_tpsa_bits_to_double(bits));
}

// Read a FloatOrTpsa slot as either a TPSA pointer or a lifted scalar.
static inline xt_float_or_tpsa xt_float_or_tpsa_get(uint64_t* slot, int64_t tpsa_enabled) {
    if (tpsa_enabled) {
        return xt_float_or_tpsa(mad::tpsa_ref(reinterpret_cast<tpsa_t*>(*slot)));
    }
    return xt_float_or_tpsa_lift(*slot);
}

#endif
