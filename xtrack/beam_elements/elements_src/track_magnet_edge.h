// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2025.                 //
// ######################################### //
#ifndef XTRACK_TRACK_MAGNET_EDGE_H
#define XTRACK_TRACK_MAGNET_EDGE_H

#include "xtrack/headers/common.h"
#include "xtrack/beam_elements/elements_src/magnet_config.h"
#include "xtrack/beam_elements/elements_src/edge_flags.h"
#include "xtrack/beam_elements/elements_src/track_dipole_edge_linear.h"
#include "xtrack/beam_elements/elements_src/track_yrotation.h"
#include "xtrack/beam_elements/elements_src/track_wedge.h"
#include "xtrack/beam_elements/elements_src/track_mult_fringe.h"
#include "xtrack/beam_elements/elements_src/track_dipole_fringe.h"
#include "xtrack/beam_elements/elements_src/fringe_convergence.h"


// Face maps follow MAD-NG strex_fringe; exit maps run in reverse order.
// EDGE_LINEAR replaces hard-edge fringes and geometry, but keeps Lee-Whiting.
// MagnetFace_prepare selects the sub-maps and sets backtracking signs.


// Set the solenoid vector potential on entry; clear it on exit to a drift.
GPUFUN
void MagnetEdge_vector_potential_single_particle(
    LocalParticle* part,
    const uint8_t is_leaving_magnet,
    xt_float_or_tpsa_arg ksol,
    const double x0_solenoid,
    const double y0_solenoid
) {
    if (is_leaving_magnet) {
        LocalParticle_set_ax(part, 0.);
        LocalParticle_set_ay(part, 0.);
    }
    else {
        const double chi = LocalParticle_get_chi(part);
        LocalParticle_set_ax(
            part, -0.5 * chi * ksol * (LocalParticle_get_y(part) - y0_solenoid)
        );
        LocalParticle_set_ay(
            part, 0.5 * chi * ksol * (LocalParticle_get_x(part) - x0_solenoid)
        );
    }
}


// Lee-Whiting soft quadrupole fringe, adapted from MAD-NG qsad_fringe for
// regularity at zero strength, including TPSA derivatives. Based on SAD tqlfre
// and E. Forest, ch. 13.2.3, eq. 13.33.
// g1 and g2 include the face and tracking-direction signs (MAD-NG strex_fringe).
GPUFUN XT_NOINLINE
void MagnetEdge_quad_lw_fringe_single_particle(
    LocalParticle* part,
    xt_float_or_tpsa_arg k1,   // total quadrupole strength
    xt_float_or_tpsa_arg k1s,  // total skew quadrupole strength
    const double g1,
    const double g2
) {
    const double chi = LocalParticle_get_chi(part);
    const double beta0 = LocalParticle_get_beta0(part);

    const xt_float_or_tpsa x = LocalParticle_get_x(part);
    const xt_float_or_tpsa px = LocalParticle_get_px(part);
    const xt_float_or_tpsa y = LocalParticle_get_y(part);
    const xt_float_or_tpsa py = LocalParticle_get_py(part);
    xt_float_or_tpsa t = LocalParticle_get_zeta(part) / beta0;
    const xt_float_or_tpsa pt = LocalParticle_get_ptau(part);

    const xt_float_or_tpsa inv_pz = 1 / sqrt(1 + 2 / beta0 * pt + POW2(pt));
    const xt_float_or_tpsa dt = (1 / beta0 + pt) * inv_pz;

    const xt_float_or_tpsa c1 = chi * g1 * inv_pz;
    const xt_float_or_tpsa c2 = chi * g2 * inv_pz;

    const xt_float_or_tpsa kk = POW2(k1) + POW2(k1s);
    xt_float_or_tpsa cosh_f = 1., sinhc_f = 1.;
    sincoshq(POW2(c1) * kk, &sinhc_f, &cosh_f);

    const xt_float_or_tpsa kq_x = k1 * x - k1s * y;
    const xt_float_or_tpsa kq_y = -k1s * x - k1 * y;
    const xt_float_or_tpsa kp_x = k1 * px - k1s * py;
    const xt_float_or_tpsa kp_y = -k1s * px - k1 * py;

    // Time-of-flight correction
    const xt_float_or_tpsa a_s = cosh_f - POW2(c1) * kk / 2 * sinhc_f;
    const xt_float_or_tpsa sum =
        c1 * (x * kp_x + y * kp_y) + a_s * inv_pz * c2 * (px * kp_x + py * kp_y)
        + inv_pz * c1 * c2 * kk * (cosh_f / 2 - sinhc_f) * (POW2(px) + POW2(py));
    t -= dt * sum * inv_pz;

    LocalParticle_set_x(part, cosh_f * x + sinhc_f * c1 * kq_x + c2 * inv_pz * kp_x);
    LocalParticle_set_y(part, cosh_f * y + sinhc_f * c1 * kq_y + c2 * inv_pz * kp_y);
    LocalParticle_set_px(part, cosh_f * px - sinhc_f * c1 * kp_x);
    LocalParticle_set_py(part, cosh_f * py - sinhc_f * c1 * kp_y);
    LocalParticle_set_zeta(part, t * beta0);
}



// Lee-Whiting fringe in a solenoid, adapted from SAD tqlfre (bz != 0 branch).
// Uses canonical momenta in the symmetric gauge about the solenoid axis (x0, y0).
// g1 and g2 use the same signs as the zero-solenoid map above.
GPUFUN XT_NOINLINE
void MagnetEdge_quad_lw_fringe_solenoid_single_particle(
    LocalParticle* part,
    xt_float_or_tpsa_arg k1,   // total quadrupole strength
    xt_float_or_tpsa_arg k1s,  // total skew quadrupole strength
    const double g1,
    const double g2,
    xt_float_or_tpsa_arg bz,   // solenoid strength at the face
    const double x0,
    const double y0
) {
    const double chi = LocalParticle_get_chi(part);
    const xt_float_or_tpsa rvv = LocalParticle_get_rvv(part);
    const xt_float_or_tpsa p = 1 + LocalParticle_get_delta(part);
    const xt_float_or_tpsa x_in = LocalParticle_get_x(part);
    const xt_float_or_tpsa y_in = LocalParticle_get_y(part);
    const xt_float_or_tpsa px_in = LocalParticle_get_px(part) - bz / 2 * y0;
    const xt_float_or_tpsa py_in = LocalParticle_get_py(part) + bz / 2 * x0;

    // Rotate skew quadrupoles to their upright frame; keep signed k1 when k1s = 0.
    xt_float_or_tpsa b2 = k1, c = 1., s = 0.;
    if (!xt_float_or_tpsa_is_zero(k1s)) {
        b2 = sqrt(POW2(k1) + POW2(k1s));
        c = sqrt((1 + k1 / b2) / 2);
        s = k1s / (2 * b2 * c);
    }
    const xt_float_or_tpsa x = c * x_in - s * y_in;
    const xt_float_or_tpsa y = s * x_in + c * y_in;
    const xt_float_or_tpsa px = c * px_in - s * py_in;
    const xt_float_or_tpsa py = s * px_in + c * py_in;

    // SAD tqlfre map in the upright frame
    const xt_float_or_tpsa a = chi * b2 * g1 / p;
    const xt_float_or_tpsa bp = chi * b2 * g2 / POW2(p);
    const xt_float_or_tpsa ea = exp(a);
    const xt_float_or_tpsa bzph = bz / 2;
    const xt_float_or_tpsa bb = bp * bzph;
    const xt_float_or_tpsa f = 1 / ((1 - bb) * (1 + bb));
    const xt_float_or_tpsa xf = (ea * x + bp * (px + bzph * y / ea - bb * py)) * f;
    const xt_float_or_tpsa yf = (y / ea - bp * (py - bzph * x * ea - bb * px)) * f;
    const xt_float_or_tpsa pxf = (px + bzph * yf) / ea;
    const xt_float_or_tpsa pyf = (py - bzph * xf) * ea;
    const xt_float_or_tpsa dz =
        -((a * ea * x + bp * ea * (1 + 0.5 * a) * pxf) * pxf
          - (a * y / ea + bp / ea * (1 - 0.5 * a) * pyf) * pyf) / p;
    const xt_float_or_tpsa px_out = pxf - bzph * y;
    const xt_float_or_tpsa py_out = pyf + bzph * x;

    // Back to the frame of the magnet
    LocalParticle_set_x(part, c * xf + s * yf);
    LocalParticle_set_y(part, -s * xf + c * yf);
    LocalParticle_set_px(part, c * px_out + s * py_out + bz / 2 * y0);
    LocalParticle_set_py(part, -s * px_out + c * py_out - bz / 2 * x0);
    // SAD uses z = zeta * rvv.
    LocalParticle_add_to_zeta(part, dz / rvv);
}



// A strength in the plan (a field marked FT, magnet_plans.py), from its
// address: a double, or in TPSA builds the TPSA held in place
// (MagnetPlanTpsaStorage, track_magnet.h)
#ifdef XTRACK_TPSA_TRACK
    #define XT_FT(ptr) (*reinterpret_cast<xt_float_or_tpsa*>(ptr))
#else
    #define XT_FT(ptr) (*(ptr))
#endif
#define XT_FT_PTR(ptr) (&XT_FT(ptr))

// The arrays the plan refers to are held by address: the multipoles (of the
// element or knl_tot of the plan), the radiation record
#define MAGNET_PLAN_ADDR(ptr) ((int64_t)(size_t)(ptr))

GPUFUN XT_INLINE
const xt_float_or_tpsa* MagnetField_knl(const MagnetField field) {
    return (const xt_float_or_tpsa*)(size_t)MagnetField_get_knl(field);
}

GPUFUN XT_INLINE
const xt_float_or_tpsa* MagnetField_ksl(const MagnetField field) {
    return (const xt_float_or_tpsa*)(size_t)MagnetField_get_ksl(field);
}


// Total dipole and quadrupole strengths: k + knl / length
GPUFUN XT_INLINE
void MagnetField_prepare(MagnetField field) {
    const double length = MagnetField_get_length(field);
    const int64_t k_order = MagnetField_get_k_order(field);
    const int64_t kl_order = MagnetField_get_kl_order(field);
    const double knl_scale = MagnetField_get_knl_scale(field);
    const xt_float_or_tpsa* knl = MagnetField_knl(field);
    const xt_float_or_tpsa* ksl = MagnetField_ksl(field);
    xt_float_or_tpsa k0 = 0., k1 = 0., k1s = 0.;
    if (k_order > -1) k0 += XT_FT(MagnetField_getp1_knorm(field, 0));
    if (k_order > 0) {
        k1 += XT_FT(MagnetField_getp1_knorm(field, 1));
        k1s += XT_FT(MagnetField_getp1_kskew(field, 1));
    }
    if (fabs(length) > 1e-10 && kl_order > -1) {
        k0 += knl_scale * knl[0] / length;
        if (kl_order > 0) {
            k1 += knl_scale * knl[1] / length;
            k1s += knl_scale * ksl[1] / length;
        }
    }
    XT_FT(MagnetField_getp_k0(field)) = k0;
    XT_FT(MagnetField_getp_k1(field)) = k1;
    XT_FT(MagnetField_getp_k1s(field)) = k1s;

    uint8_t has_mult = 0;
    for (int64_t ii = 1; ii <= k_order && !has_mult; ii++) {
        has_mult = !xt_float_or_tpsa_is_zero(XT_FT(MagnetField_getp1_knorm(field, ii)))
                   || !xt_float_or_tpsa_is_zero(XT_FT(MagnetField_getp1_kskew(field, ii)));
    }
    for (int64_t ii = 1; ii <= kl_order && !has_mult; ii++) {
        has_mult = !xt_float_or_tpsa_is_zero(knl[ii]) || !xt_float_or_tpsa_is_zero(ksl[ii]);
    }
    MagnetField_set_has_mult(field, has_mult);
}



// Reset the settings of a face: all fringes switched off and no patch
GPUFUN
void MagnetFace_reset(MagnetFace face, const uint8_t is_exit_face) {
    MagnetFace_set_flags(face, 0);
    MagnetFace_set_is_exit_face(face, is_exit_face);
    MagnetFace_set_angle(face, 0);
    MagnetFace_set_angle_fdown(face, 0);
    MagnetFace_set_fint(face, 0);
    MagnetFace_set_hgap(face, 0);
    MagnetFace_set_f1(face, 0);
    MagnetFace_set_f2(face, 0);
    MagnetFace_set_has_ks(face, 0);
    MagnetFace_set_ks(face, 0);
    MagnetFace_set_has_patch(face, 0);
    MagnetFace_set_patch_angle(face, 0);
    MagnetFace_set_patch_dx(face, 0);
}


// Whether this face needs the strengths computed by MagnetField_prepare.
GPUFUN XT_INLINE
uint8_t MagnetFace_uses_field(const MagnetFace face) {
    const int64_t flags = MagnetFace_get_flags(face);
    return (flags & EDGE_ACTIVE) && (flags & (EDGE_LINEAR | EDGE_BEND | EDGE_MULT | EDGE_QUAD_LW));
}


// Use the face's solenoid strength when specified, otherwise the field's.
GPUFUN XT_INLINE
xt_float_or_tpsa MagnetFace_ks(const MagnetFace face, const MagnetField field) {
    if (MagnetFace_get_has_ks(face)) return MagnetFace_get_ks(face);
    return XT_FT(MagnetField_getp_ks(field));
}


// Whether an active face has a map, patch or vector-potential update.
// Explicit face ks requires an update even when zero: the other face may differ.
GPUFUN XT_INLINE
uint8_t MagnetFace_needs_work(const MagnetFace face, const MagnetField field) {
    const int64_t flags = MagnetFace_get_flags(face);
    if (!(flags & EDGE_ACTIVE)) return 0;
    return (flags & (EDGE_LINEAR | EDGE_BEND | EDGE_MULT | EDGE_QUAD_LW))
           || MagnetFace_get_has_patch(face) || MagnetFace_get_has_ks(face)
           || xt_float_or_tpsa_const_part(XT_FT(MagnetField_getp_ks(field))) != 0.;
}


// Prepare face maps and backtracking signs. Call MagnetField_prepare first
// if MagnetFace_uses_field is true.
GPUFUN XT_INLINE
void MagnetFace_prepare(MagnetFace face, MagnetField field, const uint8_t backtrack) {
    const int64_t flags = MagnetFace_get_flags(face);
    const uint8_t is_exit_face = MagnetFace_get_is_exit_face(face);
    const double angle = MagnetFace_get_angle(face);
    // Rotations and wedges are inverted by flipping the angle sign
    const double rot_sign = backtrack ? 1. : -1.;

    MagnetFace_set_backtrack(face, backtrack);
    const uint8_t has_work = MagnetFace_needs_work(face, field);
    MagnetFace_set_has_work(face, has_work);
    if (!has_work) {
        MagnetFace_set_do_patch(face, 0);
        MagnetFace_set_do_vector_potential(face, 0);
        MagnetFace_set_do_linear(face, 0);
        MagnetFace_set_do_rotate(face, 0);
        MagnetFace_set_do_bend(face, 0);
        MagnetFace_set_do_mult(face, 0);
        MagnetFace_set_do_quad_lw(face, 0);
        MagnetFace_set_do_quad_wedge(face, 0);
        MagnetFace_set_do_wedge(face, 0);
        return;
    }

    // Patch
    const uint8_t has_patch = MagnetFace_get_has_patch(face);
    const double patch_angle = MagnetFace_get_patch_angle(face);
    MagnetFace_set_do_patch(face, has_patch);
    double patch_sin = 0, patch_cos = 1;
    if (has_patch && fabs(patch_angle) > EDGE_ANGLE_EPS) {
        patch_sin = sin(patch_angle);
        patch_cos = cos(patch_angle);
    }
    MagnetFace_set_patch_sin(face, rot_sign * patch_sin);
    MagnetFace_set_patch_cos(face, patch_cos);
    MagnetFace_set_patch_tan(face, rot_sign * patch_sin / patch_cos);

    MagnetFace_set_do_vector_potential(face, 1);

    // Linear edge: a kick, inverted by flipping it
    const uint8_t do_linear = (flags & EDGE_LINEAR) != 0;
    MagnetFace_set_do_linear(face, do_linear);
    if (do_linear) {
        xt_float_or_tpsa* r21 = XT_FT_PTR(MagnetField_getp1_r21(field, is_exit_face));
        xt_float_or_tpsa* r43 = XT_FT_PTR(MagnetField_getp1_r43(field, is_exit_face));
        compute_dipole_edge_linear_coefficients(
            XT_FT(MagnetField_getp_k0(field)), angle, MagnetFace_get_angle_fdown(face),
            MagnetFace_get_hgap(face), MagnetFace_get_fint(face), r21, r43
        );
        if (backtrack) {
            *r21 = -*r21;
            *r43 = -*r43;
        }
    }

    // Magnet fringes; no geometric sub-map without a fringe map
    const uint8_t fringe =
        !(flags & EDGE_LINEAR) && (flags & (EDGE_BEND | EDGE_MULT | EDGE_QUAD_LW));
    const int64_t k_order = MagnetField_get_k_order(field);
    // Use the same dipole cutoff as DipoleFringe_track_single_particle.
    const uint8_t do_bend = fringe && (flags & EDGE_BEND)
                            && !xt_float_or_tpsa_is_negligible(XT_FT(MagnetField_getp_k0(field)), EDGE_K0_EPS);
    const uint8_t do_mult = fringe && (flags & EDGE_MULT) && MagnetField_get_has_mult(field);
    const uint8_t do_rotate = fringe && fabs(angle) > EDGE_ANGLE_EPS;
    MagnetFace_set_do_bend(face, do_bend);
    MagnetFace_set_do_mult(face, do_mult);
    MagnetFace_set_do_rotate(face, do_rotate);
    MagnetFace_set_do_wedge(face, do_rotate && (k_order >= 0));
    MagnetFace_set_do_quad_wedge(face, do_mult && do_rotate && (k_order >= 1));
    // Lee-Whiting can accompany either linear or full edges.
    const double f1 = MagnetFace_get_f1(face);
    const double f2 = MagnetFace_get_f2(face);
    MagnetFace_set_do_quad_lw(
        face,
        (flags & EDGE_QUAD_LW) && (f1 != 0 || f2 != 0)
            && !(xt_float_or_tpsa_is_zero(XT_FT(MagnetField_getp_k1(field)))
                 && xt_float_or_tpsa_is_zero(XT_FT(MagnetField_getp_k1s(field))))
    );

    double sin_ = 0, cos_ = 1, tan_ = 0;
    if (do_rotate) {
        sin_ = sin(angle);
        cos_ = cos(angle);
        tan_ = tan(angle);
    }
    MagnetFace_set_rot_sin(face, rot_sign * sin_);
    MagnetFace_set_rot_cos(face, cos_);
    MagnetFace_set_rot_tan(face, rot_sign * tan_);
    MagnetFace_set_wedge_angle(face, rot_sign * angle);

    // +1 on the face crossed first, -1 on the other (MAD-NG lw)
    const uint8_t entering = (is_exit_face == backtrack);
    MagnetFace_set_quad_lw_g1(face, (entering ? 1. : -1.) * (fabs(f1) * f1 / -24));
    MagnetFace_set_quad_lw_g2(face, f2 * (backtrack ? -1. : 1.));
}


// Face sub-maps use the signs set by MagnetFace_prepare.

GPUFUN XT_INLINE
void MagnetFace_patch_single_particle(
    LocalParticle* part,
    const MagnetFace f,
    const uint8_t entering
) {
    if (!MagnetFace_get_do_patch(f)) return;
    if (entering) {
        YRotation_single_particle(
            part, MagnetFace_get_patch_sin(f), MagnetFace_get_patch_cos(f),
            MagnetFace_get_patch_tan(f)
        );
        LocalParticle_add_to_x(part, MagnetFace_get_patch_dx(f));
    }
    else {
        LocalParticle_add_to_x(part, -MagnetFace_get_patch_dx(f));
        YRotation_single_particle(
            part, MagnetFace_get_patch_sin(f), MagnetFace_get_patch_cos(f),
            MagnetFace_get_patch_tan(f)
        );
    }
}

GPUFUN XT_INLINE
void MagnetFace_vector_potential_single_particle(
    LocalParticle* part,
    const MagnetFace f,
    const MagnetField field,
    const uint8_t entering
) {
    if (!MagnetFace_get_do_vector_potential(f)) return;
    // VariableSolenoid sets the face's vector potential on exit too.
    MagnetEdge_vector_potential_single_particle(
        part,
        /*is_leaving_magnet*/ !entering && !MagnetFace_get_has_ks(f),
        MagnetFace_ks(f, field),
        MagnetField_get_x0_solenoid(field),
        MagnetField_get_y0_solenoid(field)
    );
}

GPUFUN XT_INLINE
void MagnetFace_linear_single_particle(
    LocalParticle* part,
    const MagnetFace f,
    const MagnetField field,
    double taper
) {
    if (!MagnetFace_get_do_linear(f)) return;
    const uint8_t is_exit_face = MagnetFace_get_is_exit_face(f);
    xt_float_or_tpsa r21 = XT_FT(MagnetField_getp1_r21(field, is_exit_face));
    xt_float_or_tpsa r43 = XT_FT(MagnetField_getp1_r43(field, is_exit_face));
    if (taper != 1.) {
        // Tapered: r43 is not linear in k0, both are recomputed
        compute_dipole_edge_linear_coefficients(
            taper * XT_FT(MagnetField_getp_k0(field)), MagnetFace_get_angle(f),
            MagnetFace_get_angle_fdown(f), MagnetFace_get_hgap(f), MagnetFace_get_fint(f),
            &r21, &r43
        );
        if (MagnetFace_get_backtrack(f)) {
            r21 = -r21;
            r43 = -r43;
        }
    }
    DipoleEdgeLinear_single_particle(part, r21, r43);
}

GPUFUN XT_INLINE
void MagnetFace_rotation_single_particle(LocalParticle* part, const MagnetFace f) {
    if (!MagnetFace_get_do_rotate(f)) return;
    YRotation_single_particle(
        part, MagnetFace_get_rot_sin(f), MagnetFace_get_rot_cos(f), MagnetFace_get_rot_tan(f)
    );
}

GPUFUN XT_INLINE
void MagnetFace_bend_fringe_single_particle(
    LocalParticle* part,
    const MagnetFace f,
    const MagnetField field,
    double taper
) {
    if (!MagnetFace_get_do_bend(f)) return;
    // Entry and exit fringe kicks have opposite signs.
    if (MagnetFace_get_is_exit_face(f)) {
        DipoleFringe_track_single_particle(
            part, MagnetFace_get_fint(f), MagnetFace_get_hgap(f),
            -taper * XT_FT(MagnetField_getp_k0(field)), MagnetFace_get_backtrack(f)
        );
    }
    else {
        DipoleFringe_track_single_particle(
            part, MagnetFace_get_fint(f), MagnetFace_get_hgap(f),
            taper * XT_FT(MagnetField_getp_k0(field)), MagnetFace_get_backtrack(f)
        );
    }
}

GPUFUN XT_INLINE
void MagnetFace_mult_fringe_single_particle(
    LocalParticle* part,
    const MagnetFace f,
    const MagnetField field,
    double taper
) {
    if (!MagnetFace_get_do_mult(f)) return;
    MultFringe_track_single_particle(
        part,
        XT_FT_PTR(MagnetField_getp1_knorm(field, 0)),
        XT_FT_PTR(MagnetField_getp1_kskew(field, 0)),
        MagnetField_get_k_order(field),
        MagnetField_knl(field),
        MagnetField_ksl(field),
        MagnetField_get_kl_order(field),
        MagnetField_get_knl_scale(field),
        MagnetField_get_length(field),
        taper,
        MagnetFace_get_is_exit_face(f),
        /* min_order */ 1
    );
}

GPUFUN XT_INLINE
void MagnetFace_quad_lw_fringe_single_particle(
    LocalParticle* part,
    const MagnetFace f,
    const MagnetField field,
    double taper
) {
    if (!MagnetFace_get_do_quad_lw(f)) return;
    const xt_float_or_tpsa bz = MagnetFace_ks(f, field);
    if (xt_float_or_tpsa_is_zero(bz)) {
        MagnetEdge_quad_lw_fringe_single_particle(
            part, taper * XT_FT(MagnetField_getp_k1(field)), taper * XT_FT(MagnetField_getp_k1s(field)),
            MagnetFace_get_quad_lw_g1(f), MagnetFace_get_quad_lw_g2(f)
        );
    }
    else {
        MagnetEdge_quad_lw_fringe_solenoid_single_particle(
            part, taper * XT_FT(MagnetField_getp_k1(field)), taper * XT_FT(MagnetField_getp_k1s(field)),
            MagnetFace_get_quad_lw_g1(f), MagnetFace_get_quad_lw_g2(f), bz,
            MagnetField_get_x0_solenoid(field), MagnetField_get_y0_solenoid(field)
        );
    }
}

GPUFUN XT_INLINE
void MagnetFace_quad_wedge_single_particle(
    LocalParticle* part,
    const MagnetFace f,
    const MagnetField field,
    double taper
) {
    if (!MagnetFace_get_do_quad_wedge(f)) return;
    Quad_wedge_single_particle(
        part, MagnetFace_get_wedge_angle(f), taper * XT_FT(MagnetField_getp1_knorm(field, 1))
    );
}

GPUFUN XT_INLINE
void MagnetFace_wedge_single_particle(
    LocalParticle* part,
    const MagnetFace f,
    const MagnetField field,
    double taper
) {
    if (!MagnetFace_get_do_wedge(f)) return;
    // sin, cos and tan of wedge_angle are those of the face rotation
    Wedge_trig_single_particle(
        part, MagnetFace_get_rot_sin(f), MagnetFace_get_rot_cos(f), MagnetFace_get_rot_tan(f),
        taper * XT_FT(MagnetField_getp1_knorm(field, 0))
    );
}


// Cross from the drift into the field.
GPUFUN XT_INLINE
void MagnetFace_enter_single_particle(
    LocalParticle* part,
    const MagnetFace f,
    const MagnetField field,
    double taper  // factor of the strengths (tapering, 1 otherwise)
) {
    MagnetFace_patch_single_particle(part, f, 1);
    MagnetFace_vector_potential_single_particle(part, f, field, 1);
    MagnetFace_linear_single_particle(part, f, field, taper);
    MagnetFace_rotation_single_particle(part, f);
    MagnetFace_bend_fringe_single_particle(part, f, field, taper);
    MagnetFace_mult_fringe_single_particle(part, f, field, taper);
    MagnetFace_quad_lw_fringe_single_particle(part, f, field, taper);
    MagnetFace_quad_wedge_single_particle(part, f, field, taper);
    MagnetFace_wedge_single_particle(part, f, field, taper);
}


// Cross a face from the field into the drift: the same sub-maps in reverse
GPUFUN XT_INLINE
void MagnetFace_leave_single_particle(
    LocalParticle* part,
    const MagnetFace f,
    const MagnetField field,
    double taper  // factor of the strengths (tapering, 1 otherwise)
) {
    MagnetFace_wedge_single_particle(part, f, field, taper);
    MagnetFace_quad_wedge_single_particle(part, f, field, taper);
    MagnetFace_quad_lw_fringe_single_particle(part, f, field, taper);
    MagnetFace_mult_fringe_single_particle(part, f, field, taper);
    MagnetFace_bend_fringe_single_particle(part, f, field, taper);
    MagnetFace_rotation_single_particle(part, f);
    MagnetFace_linear_single_particle(part, f, field, taper);
    MagnetFace_vector_potential_single_particle(part, f, field, 0);
    MagnetFace_patch_single_particle(part, f, 0);
}


#endif // XTRACK_TRACK_MAGNET_EDGE_H
