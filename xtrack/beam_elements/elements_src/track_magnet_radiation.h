// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2025.                 //
// ######################################### //
#ifndef XTRACK_TRACK_MAGNET_RADIATION_H
#define XTRACK_TRACK_MAGNET_RADIATION_H

#include "xtrack/headers/track.h"
#include "xtrack/headers/synrad_spectrum.h"

GPUFUN
void direction_of_motion(
    double const px,
    double const py,
    double const delta,
    double* iv_x,
    double* iv_y,
    double* iv_s){

    double iix = px / (1. + delta);
    double iiy = py / (1. + delta);
    double iis = sqrt(1 - iix * iix - iiy * iiy);

    *iv_x = iix;
    *iv_y = iiy;
    *iv_s = iis;
}

GPUFUN
void separate_par_perp_components(
    double const Bx,
    double const By,
    double const Bz,
    double const ix,
    double const iy,
    double const iz,
    double* B_par_x,
    double* B_par_y,
    double* B_par_z,
    double* B_perp_x,
    double* B_perp_y,
    double* B_perp_z
){

    double B_par = Bx * ix + By * iy + Bz * iz;
    double const BB_par_x = B_par * ix;
    double const BB_par_y = B_par * iy;
    double const BB_par_z = B_par * iz;

    double const BB_perp_x = Bx - BB_par_x;
    double const BB_perp_y = By - BB_par_y;
    double const BB_perp_z = Bz - BB_par_z;

    *B_par_x = BB_par_x;
    *B_par_y = BB_par_y;
    *B_par_z = BB_par_z;
    *B_perp_x = BB_perp_x;
    *B_perp_y = BB_perp_y;
    *B_perp_z = BB_perp_z;

}

GPUFUN
double compute_b_perp_mod(
    double const kin_px,
    double const kin_py,
    double const delta,
    double const Bx,
    double const By,
    double const Bz){

    double iv_x, iv_y, iv_z;
    direction_of_motion(kin_px, kin_py, delta,
                        &iv_x, &iv_y, &iv_z);

    double B_par_x, B_par_y, B_par_z;
    double B_perp_x, B_perp_y, B_perp_z;
    separate_par_perp_components(
        Bx,
        By,
        Bz,
        iv_x,
        iv_y,
        iv_z,
        &B_par_x,
        &B_par_y,
        &B_par_z,
        &B_perp_x,
        &B_perp_y,
        &B_perp_z);

    return sqrt(B_perp_x*B_perp_x + B_perp_y*B_perp_y + B_perp_z*B_perp_z);

}

// Spin precession over a step, from the kinetic momenta before it (old_*) and
// after it (the particle). The longitudinal field turns the transverse momentum
// by theta_z over the step. In a frame turning with it the precession vector of
// a uniform solenoid is constant, so the step is described by half of the frame
// rotation, the precession relative to the frame with the momentum at the middle
// of the step, and the other half. This is exact for a uniform solenoid and
// centers the step in the other cases.
GPUFUN
void magnet_spin(
    LocalParticle* part,
    double const old_kin_px,
    double const old_kin_py,
    double const Bx_T,
    double const By_T,
    double const Bz_T,
    double const hx,
    double const length,
    double const l_path
) {
    // track spin
    double const spin_x_0 = LocalParticle_get_spin_x(part);
    double const spin_y_0 = LocalParticle_get_spin_y(part);
    double const spin_z_0 = LocalParticle_get_spin_z(part);

    if (spin_x_0 != 0. || spin_y_0 != 0. || spin_z_0 != 0.){

        if (LocalParticle_check_track_flag(part, XS_FLAG_BACKTRACK)) {
            LocalParticle_set_state(part, -33);
        } else {

            double sin_hxl2 = 0.;
            double cos_hxl2 = 1.;
            if (hx != 0.){
                sin_hxl2 = sin(hx * length / 2);
                cos_hxl2 = cos(hx * length / 2);
            }
            double const ptau = LocalParticle_get_ptau(part);
            double const delta = LocalParticle_get_delta(part);
            double const rvv = LocalParticle_get_rvv(part);
            double const mass0 = LocalParticle_get_mass0(part);
            double const q0 = LocalParticle_get_q0(part);
            double const gamma0 = LocalParticle_get_gamma0(part);
            double const beta0 = LocalParticle_get_beta0(part);
            double const gamma = gamma0 * (1 + beta0 * ptau);
            double const beta = beta0 * rvv;
            double const mass0_kg = mass0 * QELEM / C_LIGHT / C_LIGHT;
            double const P_J = mass0_kg * beta * gamma * C_LIGHT;
            // P_J uses the reference mass; m/m0 divided by q/q0 is 1/chi.
            double const brho_part = P_J / (q0 * QELEM * LocalParticle_get_chi(part));

            // Rotation of the transverse momentum in the longitudinal field
            double const theta_z = -Bz_T * l_path / brho_part;
            double sin_thz2 = 0.;
            double cos_thz2 = 1.;
            if (theta_z != 0.){
                sin_thz2 = sin(theta_z / 2);
                cos_thz2 = cos(theta_z / 2);
            }

            // Entry rotation (bend frame)
            double const spin_x_e = spin_x_0 * cos_hxl2 + spin_z_0 * sin_hxl2;
            double const spin_z_1 = -spin_x_0 * sin_hxl2 + spin_z_0 * cos_hxl2;
            // First half of the rotation around the longitudinal axis
            double const spin_x_1 = spin_x_e * cos_thz2 - spin_y_0 * sin_thz2;
            double const spin_y_1 = spin_x_e * sin_thz2 + spin_y_0 * cos_thz2;

            // Momentum at the middle of the step, from both of its ends
            double const new_kin_px = LocalParticle_get_px(part) - LocalParticle_get_ax(part);
            double const new_kin_py = LocalParticle_get_py(part) - LocalParticle_get_ay(part);
            double const kin_px_mean = 0.5 * (
                (old_kin_px + new_kin_px) * cos_thz2 - (old_kin_py - new_kin_py) * sin_thz2);
            double const kin_py_mean = 0.5 * (
                (old_kin_py + new_kin_py) * cos_thz2 + (old_kin_px - new_kin_px) * sin_thz2);

            double iv_x, iv_y, iv_z;
            direction_of_motion(kin_px_mean, kin_py_mean, delta,
                                &iv_x, &iv_y, &iv_z);

            double B_par_spin_x, B_par_spin_y, B_par_spin_z;
            double B_perp_spin_x, B_perp_spin_y, B_perp_spin_z;

            separate_par_perp_components(
                Bx_T,
                By_T,
                Bz_T,
                iv_x,
                iv_y,
                iv_z,
                &B_par_spin_x,
                &B_par_spin_y,
                &B_par_spin_z,
                &B_perp_spin_x,
                &B_perp_spin_y,
                &B_perp_spin_z);


            double const G_spin = LocalParticle_get_anomalous_magnetic_moment(part);

            double const Omega_BMT_x = -1/brho_part * (
                (1 + G_spin*gamma) * B_perp_spin_x + (1 + G_spin) * B_par_spin_x);
            double const Omega_BMT_y = -1/brho_part * (
                (1 + G_spin*gamma) * B_perp_spin_y + (1 + G_spin) * B_par_spin_y);
            double const Omega_BMT_z = -1/brho_part * (
                (1 + G_spin*gamma) * B_perp_spin_z + (1 + G_spin) * B_par_spin_z);

            // Rotation vector over the step, relative to the rotating frame
            double const phi_x = Omega_BMT_x * l_path;
            double const phi_y = Omega_BMT_y * l_path;
            double const phi_z = Omega_BMT_z * l_path - theta_z;
            double const phi = sqrt(phi_x * phi_x + phi_y * phi_y + phi_z * phi_z);

            double spin_x_2 = spin_x_1;
            double spin_y_2 = spin_y_1;
            double spin_z_2 = spin_z_1;

            if (phi > 0.){

                double const omega_x = phi_x / phi;
                double const omega_y = phi_y / phi;
                double const omega_z = phi_z / phi;

                double const sin_phi_2 = sin(phi/2);
                double const cos_phi_2 = cos(phi/2);

                // Quaternion rotation
                double const t0 = cos_phi_2;
                double const tx = omega_x * sin_phi_2;
                double const ty = omega_y * sin_phi_2;
                double const tz = omega_z * sin_phi_2;

                // Rotation matrix
                double const M11 = t0 * t0 + tx * tx - ty * ty - tz * tz;
                double const M12 = 2 * (tx * ty - t0 * tz);
                double const M13 = 2 * (tx * tz + t0 * ty);
                double const M21 = 2 * (tx * ty + t0 * tz);
                double const M22 = t0 * t0 - tx * tx + ty * ty - tz * tz;
                double const M23 = 2 * (ty * tz - t0 * tx);
                double const M31 = 2 * (tx * tz - t0 * ty);
                double const M32 = 2 * (ty * tz + t0 * tx);
                double const M33 = t0 * t0 - tx * tx - ty * ty + tz * tz;

                // BMT rotation
                spin_x_2 = M11 * spin_x_1 + M12 * spin_y_1 + M13 * spin_z_1;
                spin_y_2 = M21 * spin_x_1 + M22 * spin_y_1 + M23 * spin_z_1;
                spin_z_2 = M31 * spin_x_1 + M32 * spin_y_1 + M33 * spin_z_1;

            }

            // Second half of the rotation around the longitudinal axis
            double const spin_x_r = spin_x_2 * cos_thz2 - spin_y_2 * sin_thz2;
            double const spin_y_3 = spin_x_2 * sin_thz2 + spin_y_2 * cos_thz2;
            // Exit rotation (bend frame)
            double const spin_x_3 = spin_x_r * cos_hxl2 + spin_z_2 * sin_hxl2;
            double const spin_z_3 = -spin_x_r * sin_hxl2 + spin_z_2 * cos_hxl2;

            LocalParticle_set_spin_x(part, spin_x_3);
            LocalParticle_set_spin_y(part, spin_y_3);
            LocalParticle_set_spin_z(part, spin_z_3);
        }
    }
}

GPUFUN
void magnet_radiation(
    LocalParticle* part,
    double const B_perp_T,
    double const length,
    double const l_path,
    const int64_t radiation_flag,
    SynchrotronRadiationRecordData record,
    double* dp_record_exit, double* dpx_record_exit, double* dpy_record_exit
) {

    double const new_ax = LocalParticle_get_ax(part);
    double const new_ay = LocalParticle_get_ay(part);

    // Synchrotron radiation
    LocalParticle_add_to_px(part, -new_ax);
    LocalParticle_add_to_py(part, -new_ay);

    if (radiation_flag == 1){
        synrad_average_kick(part, B_perp_T, l_path,
            dp_record_exit, dpx_record_exit, dpy_record_exit);
    }
    else if (radiation_flag == 2){
        RecordIndex record_index = NULL;
        if (record){
            record_index = SynchrotronRadiationRecordData_getp__index(record);
        }
        synrad_emit_photons(part, B_perp_T, l_path, record_index, record);
    }
    else if (radiation_flag == 3){
        synrad_emit_total_energy_loss(part, B_perp_T, l_path);
    }

    LocalParticle_add_to_px(part, new_ax);
    LocalParticle_add_to_py(part, new_ay);
}

GPUFUN
void magnet_estimate_field(
    LocalParticle* part,
    const double length,
    const double hx,
    const double hy,
    const double old_px, const double old_py,
    const double old_ax, const double old_ay,
    const double old_zeta,
    const double ks,
    double* Bx_T, double* By_T, double* Bz_T
) {

    // Initial energy variables
    double const rvv = LocalParticle_get_rvv(part);
    double const delta = LocalParticle_get_delta(part);
    double const ptau = LocalParticle_get_ptau(part);

    double const new_ax = LocalParticle_get_ax(part);
    double const new_ay = LocalParticle_get_ay(part);

    double const old_kin_px = old_px - old_ax;
    double const old_kin_py = old_py - old_ay;

    double const new_kin_px = LocalParticle_get_px(part) - new_ax;
    double const new_kin_py = LocalParticle_get_py(part) - new_ay;

    double const x_new = LocalParticle_get_x(part);
    double const y_new = LocalParticle_get_y(part);

    double const old_ps = sqrt((1 + delta)*(1 + delta) - old_kin_px * old_kin_px - old_kin_py * old_kin_py);
    double const new_ps = sqrt((1 + delta)*(1 + delta) - new_kin_px * new_kin_px - new_kin_py * new_kin_py);
    double const old_xp = old_kin_px / old_ps;
    double const old_yp = old_kin_py / old_ps;
    double const new_xp = new_kin_px / new_ps;
    double const new_yp = new_kin_py / new_ps;

    double const xp_mid = 0.5 * (old_xp + new_xp);
    double const yp_mid = 0.5 * (old_yp + new_yp);
    double const xpp_mid = (new_xp - old_xp) / length;
    double const ypp_mid = (new_yp - old_yp) / length;

    double const x_mid = x_new - 0.5 * length * xp_mid;
    double const y_mid = y_new - 0.5 * length * yp_mid;

    // Curvature of the particle trajectory
    double const hhh = 1 + hx * x_mid + hy * y_mid;
    double const hprime = hx * xp_mid + hy * yp_mid;
    double const tempx = (xp_mid * xp_mid + hhh * hhh);
    double const tempy = (yp_mid * yp_mid + hhh * hhh);
    double const kappa_x = (-(hhh * (xpp_mid - hhh * hx) - 2 * hprime * xp_mid)
                      / (tempx * sqrt(tempx)));
    double const kappa_y = (-(hhh * (ypp_mid - hhh * hy) - 2 * hprime * yp_mid)
                      / (tempy * sqrt(tempy)));

    // Transverse magnetic field
    double const mass0 = LocalParticle_get_mass0(part);
    double const q0 = LocalParticle_get_q0(part);
    double const p0c = LocalParticle_get_p0c(part);
    double const gamma0 = LocalParticle_get_gamma0(part);
    double const beta0 = LocalParticle_get_beta0(part);
    double const gamma = gamma0 * (1 + beta0 * ptau);
    double const beta = beta0 * rvv;
    double const mass0_kg = mass0 * QELEM / C_LIGHT / C_LIGHT;
    double const P_J = mass0_kg * beta * gamma * C_LIGHT;
    double const Q0_coulomb = q0 * QELEM;
    double const brho0 = p0c / C_LIGHT / q0;

    // Estimate magnetic field
    *Bx_T = -kappa_y * P_J / Q0_coulomb;
    *By_T = kappa_x * P_J / Q0_coulomb;
    *Bz_T = ks * brho0;
}


#endif
