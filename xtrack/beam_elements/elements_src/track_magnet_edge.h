// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2025.                 //
// ######################################### //
#ifndef XTRACK_TRACK_MAGNET_EDGE_H
#define XTRACK_TRACK_MAGNET_EDGE_H

#include "xtrack/headers/common.h"
#include "xtrack/beam_elements/elements_src/magnet_config.h"
#include "xtrack/beam_elements/elements_src/track_magnet_edge_structs.h"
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



// Total dipole and quadrupole strengths: k + knl / length
GPUFUN XT_INLINE
void MagnetField_prepare(MagnetField* field) {
    const double length = field->length;
    xt_float_or_tpsa k0 = 0., k1 = 0., k1s = 0.;
    if (field->k_order > -1) k0 += field->knorm[0];
    if (field->k_order > 0) {
        k1 += field->knorm[1];
        k1s += field->kskew[1];
    }
    if (fabs(length) > 1e-10 && field->kl_order > -1) {
        k0 += field->knl_scale * field->knl[0] / length;
        if (field->kl_order > 0) {
            k1 += field->knl_scale * field->knl[1] / length;
            k1s += field->knl_scale * field->ksl[1] / length;
        }
    }
    field->k0 = k0;
    field->k1 = k1;
    field->k1s = k1s;

    uint8_t has_mult = 0;
    for (int64_t ii = 1; ii <= field->k_order && !has_mult; ii++) {
        has_mult = !xt_float_or_tpsa_is_zero(field->knorm[ii])
                   || !xt_float_or_tpsa_is_zero(field->kskew[ii]);
    }
    for (int64_t ii = 1; ii <= field->kl_order && !has_mult; ii++) {
        has_mult = !xt_float_or_tpsa_is_zero(field->knl[ii])
                   || !xt_float_or_tpsa_is_zero(field->ksl[ii]);
    }
    field->has_mult = has_mult;
}



// Face with all fringes switched off and no patch
GPUFUN
MagnetFace MagnetFace_empty(const uint8_t is_exit_face) {
    MagnetFace face;
    face.flags = 0;
    face.is_exit_face = is_exit_face;
    face.angle = 0;
    face.angle_fdown = 0;
    face.fint = 0;
    face.hgap = 0;
    face.f1 = 0;
    face.f2 = 0;
    face.has_ks = 0;
    face.ks = 0;
    face.has_patch = 0;
    face.patch_angle = 0;
    face.patch_dx = 0;
    face.field = NULL;
    return face;
}


// Whether this face needs the strengths computed by MagnetField_prepare.
GPUFUN XT_INLINE
uint8_t MagnetFace_uses_field(const MagnetFace* face) {
    return (face->flags & EDGE_ACTIVE)
           && (face->flags & (EDGE_LINEAR | EDGE_BEND | EDGE_MULT | EDGE_QUAD_LW));
}


// Use the face's solenoid strength when specified, otherwise the field's.
GPUFUN XT_INLINE
xt_float_or_tpsa MagnetFace_ks(const MagnetFace* face, const MagnetField* field) {
    if (face->has_ks) return face->ks;
    return field->ks;
}


// Whether an active face has a map, patch or vector-potential update.
// Explicit face ks requires an update even when zero: the other face may differ.
GPUFUN XT_INLINE
uint8_t MagnetFace_needs_work(const MagnetFace* face, const MagnetField* field) {
    if (!(face->flags & EDGE_ACTIVE)) return 0;
    return (face->flags & (EDGE_LINEAR | EDGE_BEND | EDGE_MULT | EDGE_QUAD_LW))
           || face->has_patch || face->has_ks
           || xt_float_or_tpsa_const_part(field->ks) != 0.;
}


// Prepare face maps and backtracking signs. Call MagnetField_prepare first
// if MagnetFace_uses_field is true.
GPUFUN XT_INLINE
void MagnetFace_prepare(MagnetFace* face, MagnetField* field, const uint8_t backtrack) {
    const int64_t flags = face->flags;
    // Rotations and wedges are inverted by flipping the angle sign
    const double rot_sign = backtrack ? 1. : -1.;

    face->field = field;
    face->backtrack = backtrack;
    face->has_work = MagnetFace_needs_work(face, field);
    if (!face->has_work) {
        face->do_patch = 0;
        face->do_vector_potential = 0;
        face->do_linear = 0;
        face->do_rotate = 0;
        face->do_bend = 0;
        face->do_mult = 0;
        face->do_quad_lw = 0;
        face->do_quad_wedge = 0;
        face->do_wedge = 0;
        return;
    }

    // Patch
    face->do_patch = face->has_patch;
    double patch_sin = 0, patch_cos = 1;
    if (face->has_patch && fabs(face->patch_angle) > EDGE_ANGLE_EPS) {
        patch_sin = sin(face->patch_angle);
        patch_cos = cos(face->patch_angle);
    }
    face->patch_sin = rot_sign * patch_sin;
    face->patch_cos = patch_cos;
    face->patch_tan = rot_sign * patch_sin / patch_cos;

    face->do_vector_potential = 1;

    // Linear edge: a kick, inverted by flipping it
    face->do_linear = (flags & EDGE_LINEAR) != 0;
    if (face->do_linear) {
        xt_float_or_tpsa* r21 = &field->r21[face->is_exit_face];
        xt_float_or_tpsa* r43 = &field->r43[face->is_exit_face];
        compute_dipole_edge_linear_coefficients(
            field->k0, face->angle, face->angle_fdown, face->hgap, face->fint, r21, r43
        );
        if (backtrack) {
            *r21 = -*r21;
            *r43 = -*r43;
        }
    }

    // Magnet fringes; no geometric sub-map without a fringe map
    const uint8_t fringe =
        !(flags & EDGE_LINEAR) && (flags & (EDGE_BEND | EDGE_MULT | EDGE_QUAD_LW));
    // Use the same dipole cutoff as DipoleFringe_track_single_particle.
    face->do_bend = fringe && (flags & EDGE_BEND)
                    && !xt_float_or_tpsa_is_negligible(field->k0, EDGE_K0_EPS);
    face->do_mult = fringe && (flags & EDGE_MULT) && field->has_mult;
    face->do_rotate = fringe && fabs(face->angle) > EDGE_ANGLE_EPS;
    face->do_wedge = face->do_rotate && (field->k_order >= 0);
    face->do_quad_wedge = face->do_mult && face->do_rotate && (field->k_order >= 1);
    // Lee-Whiting can accompany either linear or full edges.
    face->do_quad_lw =
        (flags & EDGE_QUAD_LW) && (face->f1 != 0 || face->f2 != 0)
        && !(xt_float_or_tpsa_is_zero(field->k1) && xt_float_or_tpsa_is_zero(field->k1s));

    double sin_ = 0, cos_ = 1, tan_ = 0;
    if (face->do_rotate) {
        sin_ = sin(face->angle);
        cos_ = cos(face->angle);
        tan_ = tan(face->angle);
    }
    face->rot_sin = rot_sign * sin_;
    face->rot_cos = cos_;
    face->rot_tan = rot_sign * tan_;
    face->wedge_angle = rot_sign * face->angle;

    // +1 on the face crossed first, -1 on the other (MAD-NG lw)
    const uint8_t entering = (face->is_exit_face == backtrack);
    face->quad_lw_g1 = (entering ? 1. : -1.) * (fabs(face->f1) * face->f1 / -24);
    face->quad_lw_g2 = face->f2 * (backtrack ? -1. : 1.);
}


// Face sub-maps use the signs set by MagnetFace_prepare.

GPUFUN XT_INLINE
void MagnetFace_patch_single_particle(
    LocalParticle* part,
    const MagnetFace* f,
    const uint8_t entering
) {
    if (!f->do_patch) return;
    if (entering) {
        YRotation_single_particle(part, f->patch_sin, f->patch_cos, f->patch_tan);
        LocalParticle_add_to_x(part, f->patch_dx);
    }
    else {
        LocalParticle_add_to_x(part, -f->patch_dx);
        YRotation_single_particle(part, f->patch_sin, f->patch_cos, f->patch_tan);
    }
}

GPUFUN XT_INLINE
void MagnetFace_vector_potential_single_particle(
    LocalParticle* part,
    const MagnetFace* f,
    const uint8_t entering
) {
    if (!f->do_vector_potential) return;
    // VariableSolenoid sets the face's vector potential on exit too.
    MagnetEdge_vector_potential_single_particle(
        part,
        /*is_leaving_magnet*/ !entering && !f->has_ks,
        MagnetFace_ks(f, f->field),
        f->field->x0_solenoid,
        f->field->y0_solenoid
    );
}

GPUFUN XT_INLINE
void MagnetFace_linear_single_particle(
    LocalParticle* part,
    const MagnetFace* f,
    double taper
) {
    if (!f->do_linear) return;
    xt_float_or_tpsa r21 = f->field->r21[f->is_exit_face];
    xt_float_or_tpsa r43 = f->field->r43[f->is_exit_face];
    if (taper != 1.) {
        // Tapered: r43 is not linear in k0, both are recomputed
        compute_dipole_edge_linear_coefficients(
            taper * f->field->k0, f->angle, f->angle_fdown, f->hgap, f->fint, &r21, &r43
        );
        if (f->backtrack) {
            r21 = -r21;
            r43 = -r43;
        }
    }
    DipoleEdgeLinear_single_particle(part, r21, r43);
}

GPUFUN XT_INLINE
void MagnetFace_rotation_single_particle(LocalParticle* part, const MagnetFace* f) {
    if (!f->do_rotate) return;
    YRotation_single_particle(part, f->rot_sin, f->rot_cos, f->rot_tan);
}

GPUFUN XT_INLINE
void MagnetFace_bend_fringe_single_particle(
    LocalParticle* part,
    const MagnetFace* f,
    double taper
) {
    if (!f->do_bend) return;
    // Entry and exit fringe kicks have opposite signs.
    if (f->is_exit_face) {
        DipoleFringe_track_single_particle(
            part, f->fint, f->hgap, -taper * f->field->k0, f->backtrack
        );
    }
    else {
        DipoleFringe_track_single_particle(
            part, f->fint, f->hgap, taper * f->field->k0, f->backtrack
        );
    }
}

GPUFUN XT_INLINE
void MagnetFace_mult_fringe_single_particle(
    LocalParticle* part,
    const MagnetFace* f,
    double taper
) {
    if (!f->do_mult) return;
    const MagnetField* field = f->field;
    MultFringe_track_single_particle(
        part,
        field->knorm,
        field->kskew,
        field->k_order,
        field->knl,
        field->ksl,
        field->kl_order,
        field->knl_scale,
        field->length,
        taper,
        f->is_exit_face,
        /* min_order */ 1
    );
}

GPUFUN XT_INLINE
void MagnetFace_quad_lw_fringe_single_particle(
    LocalParticle* part,
    const MagnetFace* f,
    double taper
) {
    if (!f->do_quad_lw) return;
    const xt_float_or_tpsa bz = MagnetFace_ks(f, f->field);
    if (xt_float_or_tpsa_is_zero(bz)) {
        MagnetEdge_quad_lw_fringe_single_particle(
            part, taper * f->field->k1, taper * f->field->k1s, f->quad_lw_g1, f->quad_lw_g2
        );
    }
    else {
        MagnetEdge_quad_lw_fringe_solenoid_single_particle(
            part, taper * f->field->k1, taper * f->field->k1s, f->quad_lw_g1, f->quad_lw_g2, bz,
            f->field->x0_solenoid, f->field->y0_solenoid
        );
    }
}

GPUFUN XT_INLINE
void MagnetFace_quad_wedge_single_particle(
    LocalParticle* part,
    const MagnetFace* f,
    double taper
) {
    if (!f->do_quad_wedge) return;
    Quad_wedge_single_particle(part, f->wedge_angle, taper * f->field->knorm[1]);
}

GPUFUN XT_INLINE
void MagnetFace_wedge_single_particle(LocalParticle* part, const MagnetFace* f, double taper) {
    if (!f->do_wedge) return;
    // sin, cos and tan of wedge_angle are those of the face rotation
    Wedge_trig_single_particle(
        part, f->rot_sin, f->rot_cos, f->rot_tan, taper * f->field->knorm[0]
    );
}


// Cross from the drift into the field.
GPUFUN XT_INLINE
void MagnetFace_enter_single_particle(
    LocalParticle* part,
    const MagnetFace* f,
    double taper  // factor of the strengths (tapering, 1 otherwise)
) {
    MagnetFace_patch_single_particle(part, f, 1);
    MagnetFace_vector_potential_single_particle(part, f, 1);
    MagnetFace_linear_single_particle(part, f, taper);
    MagnetFace_rotation_single_particle(part, f);
    MagnetFace_bend_fringe_single_particle(part, f, taper);
    MagnetFace_mult_fringe_single_particle(part, f, taper);
    MagnetFace_quad_lw_fringe_single_particle(part, f, taper);
    MagnetFace_quad_wedge_single_particle(part, f, taper);
    MagnetFace_wedge_single_particle(part, f, taper);
}


// Cross a face from the field into the drift: the same sub-maps in reverse
GPUFUN XT_INLINE
void MagnetFace_leave_single_particle(
    LocalParticle* part,
    const MagnetFace* f,
    double taper  // factor of the strengths (tapering, 1 otherwise)
) {
    MagnetFace_wedge_single_particle(part, f, taper);
    MagnetFace_quad_wedge_single_particle(part, f, taper);
    MagnetFace_quad_lw_fringe_single_particle(part, f, taper);
    MagnetFace_mult_fringe_single_particle(part, f, taper);
    MagnetFace_bend_fringe_single_particle(part, f, taper);
    MagnetFace_rotation_single_particle(part, f);
    MagnetFace_linear_single_particle(part, f, taper);
    MagnetFace_vector_potential_single_particle(part, f, 0);
    MagnetFace_patch_single_particle(part, f, 0);
}


// Backtracking enters the field at the exit face.
GPUFUN
void MagnetFace_track_single_particle(LocalParticle* part, const MagnetFace* f) {
    if (f->is_exit_face == f->backtrack)
        MagnetFace_enter_single_particle(part, f, 1.);
    else
        MagnetFace_leave_single_particle(part, f, 1.);
}

#endif // XTRACK_TRACK_MAGNET_EDGE_H
