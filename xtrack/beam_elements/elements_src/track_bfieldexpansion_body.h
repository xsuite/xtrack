#ifndef XTRACK_TRACK_BFIELDEXPANSION_BODY_H
#define XTRACK_TRACK_BFIELDEXPANSION_BODY_H

GPUFUN
int bfieldexpansion_hamiltonian_flow(
    Expansion* f,
    const double beta0,
    const double chi,
    double s,
    const xt_float_or_tpsa z[6],
    HamiltonianFlow* flow
) {
    xt_float_or_tpsa delta1 = 0., delta = 0., ddelta1 = 0.;

    if (evaluate_bfield_expansion(f, z[0], z[2], s, &flow->pot) != 0) return -1;
    delta_from_ptau(beta0, z[5], &delta, &delta1, &ddelta1);
    const xt_float_or_tpsa q = 1.0 + f->h * z[0];
    // Expansion potentials are normalized to the reference rigidity.
    const xt_float_or_tpsa pix = z[1] - chi * flow->pot.Ax;
    const xt_float_or_tpsa piy =
        z[3] - chi * flow->pot.Ay; /* A_y is zero in this gauge. */
    const xt_float_or_tpsa root = sqrt(delta1 * delta1 - pix * pix - piy * piy);

#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    flow->delta = delta;
    flow->dl_ds = q * delta1 / root;
#endif
    flow->rhs[0] = q * pix / root;  // dx/ds = dH/dpx
    flow->rhs[2] = q * piy / root;  // dy/ds = dH/dpy
    flow->rhs[4] = 1.0 / beta0 - q * delta1 * ddelta1 / root;  // dtau/ds = dH/dptau

    flow->rhs[1] = f->h * (root + chi * flow->pot.As)
        + q * chi * (pix * flow->pot.dAx_dx / root + flow->pot.dAs_dx);  // dpx/ds = -dH/dx
    flow->rhs[3] = q * chi * (pix * flow->pot.dAx_dy / root + flow->pot.dAs_dy);  // dpy/ds = -dH/dy
    flow->rhs[5] = 0.0;  // dptau/ds = -dH/dtau, H has no tau-dependence for these static fields.
    return 0;
}

GPUFUN
int BFieldExpansion_track_rk4_step(
    Expansion* f, LocalParticle* part, BFieldExpansionStep* step)
{
    const double ds = step->ds;
    const double s = step->s;
    HamiltonianFlow flow;
    FieldValue v;
    const double beta0  = LocalParticle_get_beta0(part);
    const double chi    = LocalParticle_get_chi(part);
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    const double gamma0 = LocalParticle_get_gamma0(part);
    const double q0     = LocalParticle_get_q0(part);
    const double mass0  = LocalParticle_get_mass0(part);
    const double G_spin = LocalParticle_get_anomalous_magnetic_moment(part);
#endif
    xt_float_or_tpsa z[6] = {
        LocalParticle_get_x(part),
        LocalParticle_get_px(part),
        LocalParticle_get_y(part),
        LocalParticle_get_py(part),
        0., // The static field only needs the change in tau.
        LocalParticle_get_ptau(part)
    };

#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    double spin[3] = {
        LocalParticle_get_spin_x(part),
        LocalParticle_get_spin_y(part),
        LocalParticle_get_spin_z(part)};
    const int track_spin = (spin[0] != 0. || spin[1] != 0. || spin[2] != 0.);
#endif
    // RK4 carries canonical momenta between steps.
    if (step->first && step->pkin_const) {
        if (evaluate_bfield_expansion(f, z[0], z[2], s, &v) != 0) {
            return XT_INVALID_BFIELD_EXPANSION;
        }
        z[1] += chi * v.Ax - LocalParticle_get_ax(part);
        z[3] += chi * v.Ay - LocalParticle_get_ay(part);
    }

    xt_float_or_tpsa ztmp[6] = {0., 0., 0., 0., 0., 0.};
    xt_float_or_tpsa k1[6] = {0., 0., 0., 0., 0., 0.};
    xt_float_or_tpsa k2[6] = {0., 0., 0., 0., 0., 0.};
    xt_float_or_tpsa k3[6] = {0., 0., 0., 0., 0., 0.};
    xt_float_or_tpsa k4[6] = {0., 0., 0., 0., 0., 0.};
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    double zold[6];
    for (int i = 0; i < 6; ++i) zold[i] = z[i];
    double w1[3], w2[3], w3[3], w4[3];
#endif
    if (bfieldexpansion_hamiltonian_flow(f, beta0, chi, s, z, &flow) != 0) {
        return XT_INVALID_BFIELD_EXPANSION;
    }
    // If a later stage hits the singular axis, keep the potential at
    // the last completed step along with its canonical momenta.
    if (!f->straight && !step->first) {
        LocalParticle_set_ax(part, chi * flow.pot.Ax);
        LocalParticle_set_ay(part, chi * flow.pot.Ay);
    }
    for (int i = 0; i < 6; ++i) k1[i] = flow.rhs[i];
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    if (track_spin) {
        bfieldexpansion_spin_omega(f->h, beta0, gamma0, G_spin, chi,
                                   z, &flow, w1);
    }
#endif
    for (int i = 0; i < 6; ++i) ztmp[i] = z[i] + 0.5 * ds * k1[i];

    if (bfieldexpansion_hamiltonian_flow(
            f, beta0, chi, s + 0.5 * ds, ztmp, &flow) != 0) {
        return XT_INVALID_BFIELD_EXPANSION;
    }
    for (int i = 0; i < 6; ++i) k2[i] = flow.rhs[i];
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    if (track_spin) {
        bfieldexpansion_spin_omega(f->h, beta0, gamma0, G_spin, chi,
                                   ztmp, &flow, w2);
    }
#endif
    for (int i = 0; i < 6; ++i) ztmp[i] = z[i] + 0.5 * ds * k2[i];

    if (bfieldexpansion_hamiltonian_flow(
            f, beta0, chi, s + 0.5 * ds, ztmp, &flow) != 0) {
        return XT_INVALID_BFIELD_EXPANSION;
    }
    for (int i = 0; i < 6; ++i) k3[i] = flow.rhs[i];
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    if (track_spin) {
        bfieldexpansion_spin_omega(f->h, beta0, gamma0, G_spin, chi,
                                   ztmp, &flow, w3);
    }
#endif
    for (int i = 0; i < 6; ++i) ztmp[i] = z[i] + ds * k3[i];

    if (bfieldexpansion_hamiltonian_flow(
            f, beta0, chi, s + ds, ztmp, &flow) != 0) {
        return XT_INVALID_BFIELD_EXPANSION;
    }
    for (int i = 0; i < 6; ++i) k4[i] = flow.rhs[i];
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    if (track_spin) {
        bfieldexpansion_spin_omega(f->h, beta0, gamma0, G_spin, chi,
                                   ztmp, &flow, w4);
    }
#endif

    for (int i = 0; i < 6; ++i) z[i] += ds * (k1[i] + 2.0*k2[i] + 2.0*k3[i] + k4[i]) / 6.0;
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    if (track_spin) {
        bfieldexpansion_rotate_spin(spin, ds, w1, w2, w3, w4);
    }
#endif

    // Radiation and the exit conversion use the same end-of-step potential.
    if (step->last || step->radiation_flag) {
        if (evaluate_bfield_expansion(f, z[0], z[2], s + ds, &v) != 0) {
            return XT_INVALID_BFIELD_EXPANSION;
        }
    } else if (!f->straight && xt_float_or_tpsa_const_part(1. + f->h * z[0]) == 0.) {
        return XT_INVALID_BFIELD_EXPANSION;
    }
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    if (step->radiation_flag) {
        double zmid[6];
        for (int i = 0; i < 6; ++i) zmid[i] = 0.5 * (zold[i] + z[i]);

        if (bfieldexpansion_hamiltonian_flow(
                f, beta0, chi, s + 0.5 * ds, zmid, &flow) != 0) {
            return XT_INVALID_BFIELD_EXPANSION;
        }

        const double mass0_kg = mass0 * QELEM / (C_LIGHT * C_LIGHT);
        const double brho_ref = mass0_kg * beta0 * gamma0 * C_LIGHT
            / (q0 * QELEM);
        const double B_perp_T = compute_b_perp_mod(
            zmid[1] - chi * flow.pot.Ax,
            zmid[3] - chi * flow.pot.Ay,
            flow.delta,
            flow.pot.Bx * brho_ref,
            flow.pot.By * brho_ref,
            flow.pot.Bs * brho_ref);
        const double l_path = ds * flow.dl_ds;

        LocalParticle_set_px(part, z[1]);
        LocalParticle_set_py(part, z[3]);
        LocalParticle_set_ax(part, chi * v.Ax);
        LocalParticle_set_ay(part, chi * v.Ay);
        magnet_radiation(part, B_perp_T, ds, l_path, step->radiation_flag,
                         step->radiation_record, &step->dp, &step->dpx, &step->dpy);
        z[1] = LocalParticle_get_px(part);
        z[3] = LocalParticle_get_py(part);
    }
    if (track_spin) {
        LocalParticle_set_spin_x(part, spin[0]);
        LocalParticle_set_spin_y(part, spin[1]);
        LocalParticle_set_spin_z(part, spin[2]);
    }
#endif
    if (step->last) {
        if (step->pkin_const) {
            z[1] -= chi * v.Ax;
            z[3] -= chi * v.Ay;
            LocalParticle_set_ax(part, 0.);
            LocalParticle_set_ay(part, 0.);
        } else {
            LocalParticle_set_ax(part, chi * v.Ax);
            LocalParticle_set_ay(part, chi * v.Ay);
        }
    }
    LocalParticle_set_x(part, z[0]);
    LocalParticle_set_px(part, z[1]);
    LocalParticle_set_y(part, z[2]);
    LocalParticle_set_py(part, z[3]);
    LocalParticle_add_to_zeta(part, z[4] * beta0);
    return 0;
}

#endif
