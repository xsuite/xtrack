// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2023.                 //
// ######################################### //
#ifndef XTRACK_TRACK_DIPOLE_FRINGE_H
#define XTRACK_TRACK_DIPOLE_FRINGE_H

#include "xtrack/headers/track.h"
#include "xtrack/beam_elements/elements_src/magnet_config.h"
#include "xtrack/beam_elements/elements_src/fringe_convergence.h"

#define XT_DIPOLE_FRINGE_MAX_ITER XT_FRINGE_MAX_ITER


#ifndef XTRACK_FRINGE_FROM_PTC

// MAD-NG implementation
// https://github.com/MethodicalAcceleratorDesign/MAD/blob/d3cabd9cdebde62ebedb51bab61ac033b9159489/src/madl_dynmap.mad#L1864
// The finite-gap angle includes 1/(pz*(1+u*u)), u=xp/(1+yp*yp).
// Expanding the outer tan then reproduces the second-order field term
// in Forest et al., Eq. (34). See the physics manual, "Dipole fringe field".

// Coefficients of the fringe generating function, at the given momenta.
GPUFUN
void DipoleFringe_coefficients(
    xt_float_or_tpsa_arg px,
    xt_float_or_tpsa_arg py,
    xt_float_or_tpsa_arg dpp,
    const xt_float_or_tpsa b0,
    xt_float_or_tpsa_arg c2,
    xt_float_or_tpsa_arg tfac,
    xt_float_or_tpsa* fi0_out,
    xt_float_or_tpsa* kx,
    xt_float_or_tpsa* ky,
    xt_float_or_tpsa* kz
) {
    const xt_float_or_tpsa pz = sqrt(dpp - POW2(px) - POW2(py));
    const xt_float_or_tpsa inv_pz = 1./pz;

    const xt_float_or_tpsa xp = px/pz;
    const xt_float_or_tpsa yp = py/pz;
    const xt_float_or_tpsa xyp = xp*yp;
    const xt_float_or_tpsa yp2 = 1.+POW2(yp);
    const xt_float_or_tpsa xp2 = POW2(xp);
    const xt_float_or_tpsa inv_yp2 = 1./yp2;

    const xt_float_or_tpsa u = xp*inv_yp2;
    const xt_float_or_tpsa du_dxp = inv_yp2;
    const xt_float_or_tpsa du_dyp = -2*xyp*POW2(inv_yp2);
    const xt_float_or_tpsa inv_den = 1./(1 + POW2(u));
    const xt_float_or_tpsa fringe_term = (1 + xp2*(1+yp2))*inv_den;
    const xt_float_or_tpsa dfringe_dxp =
        (2*xp*(1+yp2) - 2*u*du_dxp*fringe_term)*inv_den;
    const xt_float_or_tpsa dfringe_dyp =
        (2*xp2*yp - 2*u*du_dyp*fringe_term)*inv_den;

    const xt_float_or_tpsa fi0 = atan(u) - c2*fringe_term*inv_pz;
    const xt_float_or_tpsa co2 = b0/POW2(cos(fi0));

    // Derivatives of b0*tan(fi0) with respect to xp, yp and pz,
    // treating these three intermediate variables as independent.
    const xt_float_or_tpsa fi1 = co2*(du_dxp*inv_den - c2*dfringe_dxp*inv_pz);
    const xt_float_or_tpsa fi2 = co2*(du_dyp*inv_den - c2*dfringe_dyp*inv_pz);
    const xt_float_or_tpsa fi3 = co2*c2*fringe_term*POW2(inv_pz);

    *fi0_out = fi0;
    *kx = fi1*(1+xp2)*inv_pz   + fi2*xyp*inv_pz       - fi3*xp;
    *ky = fi1*xyp*inv_pz       + fi2*yp2*inv_pz       - fi3*yp;
    *kz = fi1*tfac*xp*POW2(inv_pz) + fi2*tfac*yp*POW2(inv_pz) - fi3*tfac*inv_pz;
}

// Tracks the dipole fringe, or its inverse when `backtrack` is set. Every
// relation is explicit in the outgoing y, so backtracking subtracts the same
// increments instead of adding them; only the coefficients, which the forward
// map evaluates at the incoming py, have to be recovered first.
GPUFUN XT_NOINLINE
void DipoleFringe_track_single_particle(
    LocalParticle* part,      // LocalParticle to track
    const double fint,        // Fringe field integral
    const double hgap,        // Half gap
    xt_float_or_tpsa_arg k0,  // Dipole strength
    const int64_t backtrack
) {
    if (xt_float_or_tpsa_is_negligible(k0, EDGE_K0_EPS)) {
        return;
    }

    const double beta0 = LocalParticle_get_beta0(part);

    // Particle coordinates
    xt_float_or_tpsa const x = LocalParticle_get_x(part);
    xt_float_or_tpsa const px = LocalParticle_get_px(part);
    xt_float_or_tpsa const y = LocalParticle_get_y(part);
    xt_float_or_tpsa const py = LocalParticle_get_py(part);
    xt_float_or_tpsa const t = LocalParticle_get_zeta(part) / beta0;
    xt_float_or_tpsa const pt = LocalParticle_get_ptau(part);
    xt_float_or_tpsa const delta = LocalParticle_get_delta(part);

    const double fh = hgap * fint;
    const double fsad = (fh > 10e-10) ? 1./(72 * fh) : 0;
    xt_float_or_tpsa const b0 = k0 * LocalParticle_get_chi(part);

    xt_float_or_tpsa const dpp = POW2(1. + delta);
    xt_float_or_tpsa const relp = 1./sqrt(dpp);
    xt_float_or_tpsa const tfac = -(1. / beta0 + pt);

    xt_float_or_tpsa const c2 = b0 * fh * 2;
    xt_float_or_tpsa const c3 = POW2(b0)*fsad*relp;

    xt_float_or_tpsa fi0 = 0., kx = 0., ky = 0., kz = 0.;
    DipoleFringe_coefficients(px, py, dpp, b0, c2, tfac, &fi0, &kx, &ky, &kz);

    if (backtrack) {
        xt_float_or_tpsa source_py = py;
        uint8_t converged = 0;

        for (int64_t ii = 0; ii < XT_DIPOLE_FRINGE_MAX_ITER; ii++) {
            const xt_float_or_tpsa next_py =
                py + 4 * c3 * POW3(y) + b0 * tan(fi0) * y;

            const uint8_t done = XT_FRINGE_STEP_CONVERGED(source_py, next_py);
            source_py = next_py;
            DipoleFringe_coefficients(
                px, source_py, dpp, b0, c2, tfac, &fi0, &kx, &ky, &kz);

            if (done) {
                converged = 1;
                break;
            }
        }

        if (!converged) {
            LocalParticle_kill_particle(part, XT_BACKTRACK_NOT_CONVERGED);
            return;
        }
    }

    // The outgoing y, which drives every relation in both directions.
    xt_float_or_tpsa yy = y;
    xt_float_or_tpsa new_y = y;
    if (backtrack) {
        new_y = y - 0.5 * ky * POW2(y);
    } else {
        yy = 2 * y / (1 + sqrt(1 - 2 * ky * y));
        new_y = yy;
    }
    const double sign = backtrack ? -1. : 1.;

    LocalParticle_set_x(part, x + sign * 0.5 * kx * POW2(yy));
    LocalParticle_set_y(part, new_y);
    LocalParticle_set_py(part,
        py - sign * (4 * c3 * POW3(yy) + b0 * tan(fi0) * yy));
    LocalParticle_set_zeta(part, beta0 * (t + sign * (
        0.5 * kz * POW2(yy) + c3 * POW4(yy) * POW2(relp) * tfac)));
}

#endif // no XTRACK_FRINGE_FROM_PTC


#ifdef XTRACK_FRINGE_FROM_PTC
// The following is ported from PTC:
//https://github.com/MethodicalAcceleratorDesign/MAD-X/blob/master/libs/ptc/src/Sh_def_kind.f90#L4936
// Uses the same corrected finite-gap angle and derivatives as the default map.

// The PTC fringe has no closed-form inverse, so backtracking is not supported.
GPUFUN XT_NOINLINE
void DipoleFringe_track_single_particle(
    LocalParticle* part,      // LocalParticle to track
    const double fint,        // Fringe field integral
    const double hgap,        // Half gap
    xt_float_or_tpsa_arg k0,  // Dipole strength
    const int64_t backtrack
) {
    if (xt_float_or_tpsa_is_negligible(k0, EDGE_K0_EPS)) {
        return;
    }
    if (backtrack) {
        LocalParticle_kill_particle(part, XT_BACKTRACK_NOT_SUPPORTED);
        return;
    }

    xt_float_or_tpsa const b = k0;  // PTC naming convention

    double fsad=0.0;
    if(fint*hgap != 0.){
      fsad=1./(fint*hgap*2)/36.0;
    }

    // Particle coordinates
    const double beta0 = LocalParticle_get_beta0(part);
    xt_float_or_tpsa const x = LocalParticle_get_x(part);
    xt_float_or_tpsa const px = LocalParticle_get_px(part);
    xt_float_or_tpsa const y = LocalParticle_get_y(part);
    xt_float_or_tpsa const py = LocalParticle_get_py(part);
    xt_float_or_tpsa const ptau = LocalParticle_get_ptau(part);
    xt_float_or_tpsa const delta = LocalParticle_get_delta(part);

    xt_float_or_tpsa const pz = sqrt((1.0 + delta) * (1.0 + delta) - px * px - py * py);
    xt_float_or_tpsa const time_fac = 1 / beta0 + ptau;
    xt_float_or_tpsa const rel_p = sqrt(1. + 2 * ptau / beta0 + POW2(ptau));
    xt_float_or_tpsa const c3 = b * b * fsad / rel_p;

    xt_float_or_tpsa const xp = px / pz;
    xt_float_or_tpsa const yp = py / pz;

    xt_float_or_tpsa const D_1_1 = (1.0 + xp * xp) / pz;
    xt_float_or_tpsa const D_2_1 = xp * yp / pz;
    xt_float_or_tpsa const D_3_1 = -xp;
    xt_float_or_tpsa const D_1_2 = xp * yp / pz;
    xt_float_or_tpsa const D_2_2 = (1.0 + yp * yp) / pz;
    xt_float_or_tpsa const D_3_2 = -yp;
    xt_float_or_tpsa const D_1_3 = -time_fac * xp / (pz * pz);
    xt_float_or_tpsa const D_2_3 = -time_fac * yp / (pz * pz);
    xt_float_or_tpsa const D_3_3 = time_fac / pz;

    xt_float_or_tpsa const yp2 = 1.0 + yp * yp;
    xt_float_or_tpsa const u = xp / yp2;
    xt_float_or_tpsa const du_dxp = 1.0 / yp2;
    xt_float_or_tpsa const du_dyp = -2.0 * xp * yp / POW2(yp2);
    xt_float_or_tpsa const inv_den = 1.0 / (1.0 + u * u);
    xt_float_or_tpsa const fringe_term = (1.0 + xp * xp * (1.0 + yp2)) * inv_den;
    xt_float_or_tpsa const dfringe_dxp =
        (2.0 * xp * (1.0 + yp2) - 2.0 * u * du_dxp * fringe_term) * inv_den;
    xt_float_or_tpsa const dfringe_dyp =
        (2.0 * xp * xp * yp - 2.0 * u * du_dyp * fringe_term) * inv_den;
    xt_float_or_tpsa const c2 = b * fint * hgap * 2.0;

    xt_float_or_tpsa fi0 = atan(u) - c2 * fringe_term / pz;
    xt_float_or_tpsa const co2 = b / cos(fi0) / cos(fi0);

    xt_float_or_tpsa const fi_1 = co2 * (du_dxp * inv_den - c2 * dfringe_dxp / pz);
    xt_float_or_tpsa const fi_2 = co2 * (du_dyp * inv_den - c2 * dfringe_dyp / pz);
    xt_float_or_tpsa const fi_3 = co2 * c2 * fringe_term / POW2(pz);

    fi0 = b * tan(fi0);

    xt_float_or_tpsa BB = 0;
    BB = fi_1 * D_1_2 + BB;
    BB = fi_2 * D_2_2 + BB;
    BB = fi_3 * D_3_2 + BB;

    xt_float_or_tpsa const new_y = 2.0 * y / (1.0 + sqrt(1.0 - 2.0 * BB * y));
    xt_float_or_tpsa new_py = py - fi0 * new_y;

    BB = 0;
    BB = fi_1 * D_1_1 + BB;
    BB = fi_2 * D_2_1 + BB;
    BB = fi_3 * D_3_1 + BB;
    xt_float_or_tpsa const new_x = x + 0.5 * BB * new_y * new_y;

    BB = 0;
    BB = fi_1 * D_1_3 + BB;
    BB = fi_2 * D_2_3 + BB;
    BB = fi_3 * D_3_3 + BB;
    xt_float_or_tpsa d_tau = -0.5 * BB * new_y * new_y;

    new_py = new_py - 4 * c3 * POW3(new_y);
    d_tau = d_tau + c3 * POW4(new_y) / POW2(rel_p) * time_fac;

    LocalParticle_set_x(part, new_x);
    LocalParticle_set_y(part, new_y);
    LocalParticle_set_py(part, new_py);
    // PTC uses tau = ct
    LocalParticle_set_zeta(part, LocalParticle_get_zeta(part) - d_tau * beta0);
}

#endif // XTRACK_FRINGE_FROM_PTC


// The following is derived from https://cds.cern.ch/record/2857004
// still to be checked

// GPUFUN
// void DipoleFringe_single_particle(
//         LocalParticle* part,  // LocalParticle to track
//         const double fint,    // Fringe field integral
//         const double hgap,    // Half gap
//         const double k0       // Dipole strength
// ) {
//
//     if (fabs(k0) < 10e-10) {
//         return;
//     }
//
//     const double rvv = LocalParticle_get_rvv(part);
//     // Particle coordinates
//     const double y = LocalParticle_get_y(part);
//     const double px = LocalParticle_get_px(part);
//     const double py = LocalParticle_get_py(part);
//     const double delta = LocalParticle_get_delta(part);

//     const double one_plus_delta = delta + 1.0;

//     const double pz_sq = POW2(one_plus_delta) - POW2(px) - POW2(py);
//     const double pz = sqrt(pz_sq);
//     const double xp = px / pz;
//     const double yp = py / pz;

//     const double dpz_dpx = -xp;
//     const double dpz_dpy = -yp;
//     const double dpz_ddelta = one_plus_delta / pz;

//     const double dxp_dpx =    -px/pz_sq * dpz_dpx     + 1/pz;
//     const double dxp_dpy =    -px/pz_sq * dpz_dpy;
//     const double dxp_ddelta = -px/pz_sq * dpz_ddelta;

//     const double dyp_dpx =    -py/pz_sq * dpz_dpx;
//     const double dyp_dpy =    -py/pz_sq * dpz_dpy     + 1/pz;
//     const double dyp_ddelta = -py/pz_sq * dpz_ddelta;

//     const double phi0 = xp / (1 + POW2(yp));
//     const double dphi0_dxp = 1 / (1 + POW2(yp));
//     const double dphi0_dyp = -2 * xp * yp / POW2(1 + POW2(yp));

//     const double phi1 = 1 + 2 * POW2(xp) + POW2(xp) * POW2(yp);
//     const double dphi1_dxp = 4 * xp + 2 * POW2(yp) * xp;
//     const double dphi1_dyp = 2 * POW2(xp) * yp;

//     const double dphi0_dpx = dphi0_dxp * dxp_dpx + dphi0_dyp * dyp_dpx;
//     const double dphi0_dpy = dphi0_dxp * dxp_dpy + dphi0_dyp * dyp_dpy;
//     const double dphi0_ddelta = dphi0_dxp * dxp_ddelta + dphi0_dyp * dyp_ddelta;

//     const double dphi1_dpx = dphi1_dxp * dxp_dpx + dphi1_dyp * dyp_dpx;
//     const double dphi1_dpy = dphi1_dxp * dxp_dpy + dphi1_dyp * dyp_dpy;
//     const double dphi1_ddelta = dphi1_dxp * dxp_ddelta + dphi1_dyp * dyp_ddelta;

//     const double g = 2 * hgap;
//     const double Phi = k0 * atan(phi0) - g * k0 * k0 * fint * pz * phi1;
//     const double dPhi_dpx = k0 * 1 / (1 + POW2(phi0)) * dphi0_dpx
//                     - g * k0 * k0 * fint * (pz * dphi1_dpx + phi1 * dpz_dpx);
//     const double dPhi_dpy = k0 * 1 / (1 + POW2(phi0)) * dphi0_dpy
//                     - g * k0 * k0 * fint * (pz * dphi1_dpy + phi1 * dpz_dpy);
//     const double dPhi_ddelta = k0 * 1 / (1 + POW2(phi0)) * dphi0_ddelta
//                     - g * k0 * k0 * fint * (pz * dphi1_ddelta + phi1 * dpz_ddelta);

//     // printf("dPhi_dpy = %e\n", dPhi_dpy);
//     // printf("Phi = %e\n", Phi);

//     const double new_y = 2 * y / (1 + sqrt(1 - 2 * dPhi_dpy * y));
//     const double delta_x = dPhi_dpx * POW2(new_y) / 2;
//     const double delta_py = -Phi * new_y;
//     const double delta_zeta = - 1 / (2 * rvv) * dPhi_ddelta * POW2(new_y);

//     LocalParticle_add_to_x(part, delta_x);
//     LocalParticle_add_to_py(part, delta_py);
//     LocalParticle_add_to_zeta(part, delta_zeta);
//     LocalParticle_set_y(part, new_y);

// }

#endif // XTRACK_TRACK_DIPOLE_FRINGE_H
