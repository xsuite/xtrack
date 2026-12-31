#ifndef XTRACK_TRACK_BFIELDEXPANSION_RK4_H
#define XTRACK_TRACK_BFIELDEXPANSION_RK4_H

GPUFUN
int bfieldexpansion_hamiltonian_flow(
    Expansion* f,
    const double beta0,
    const double chi,
    double s,
    const xt_float_or_tpsa z[6],
    HamiltonianFlow* flow
) {
    // Evaluate dz/ds from Hamilton's equations at (s, z). Store the six
    // derivatives in flow->rhs and the field and potentials in flow->pot.
    // Return -1 if the curved coordinate system is singular.

    xt_float_or_tpsa delta1 = 0., delta = 0., ddelta1 = 0.;

    const int status = evaluate_bfield_expansion(f, z[0], z[2], s, &flow->pot);
    if (status != 0) {
        return -1;
    }

    // Recover the kinetic momentum components from the canonical coordinates.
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

    // Evaluate Hamilton's equations for the three canonical pairs.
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
int bfieldexpansion_rk4_radiation(
    Expansion* f, LocalParticle* part, BFieldExpansionStep* step,
    const xt_float_or_tpsa z_start[6], xt_float_or_tpsa z[6], const FieldValue* v)
{
    // Estimate the radiation loss from the midpoint field and path length,
    // then apply the kick to the momenta at the end of the RK4 step.

#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    const double ds = step->ds;
    const double beta0 = LocalParticle_get_beta0(part);
    const double chi = LocalParticle_get_chi(part);
    const double gamma0 = LocalParticle_get_gamma0(part);
    const double q0 = LocalParticle_get_q0(part);
    const double mass0 = LocalParticle_get_mass0(part);

    // Estimate the midpoint coordinates by averaging the two endpoints.
    HamiltonianFlow flow;
    double zmid[6];
    for (int i = 0; i < 6; ++i) zmid[i] = 0.5 * (z_start[i] + z[i]);

    const int status = bfieldexpansion_hamiltonian_flow(
        f, beta0, chi, step->s + 0.5 * ds, zmid, &flow);
    if (status != 0) {
        return XT_INVALID_BFIELD_EXPANSION;
    }

    // Compute the path length and the field normal to the trajectory in tesla.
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

    // Supply the exit vector potential so the kick acts on kinetic momenta.
    LocalParticle_set_px(part, z[1]);
    LocalParticle_set_py(part, z[3]);
    LocalParticle_set_ax(part, chi * v->Ax);
    LocalParticle_set_ay(part, chi * v->Ay);
    magnet_radiation(part, B_perp_T, ds, l_path, step->radiation_flag,
                     step->radiation_record, &step->dp, &step->dpx, &step->dpy);
    z[1] = LocalParticle_get_px(part);
    z[3] = LocalParticle_get_py(part);
#endif
    return 0;
}

GPUFUN
int BFieldExpansion_track_rk4_step(
    Expansion* f, LocalParticle* part, BFieldExpansionStep* step)
{
    // Advance one particle by one RK4 step, including spin and radiation
    // when enabled. Return XT_INVALID_BFIELD_EXPANSION on the singular axis.

    const double ds = step->ds;
    const double s = step->s;
    HamiltonianFlow flow;
    FieldValue v;
    int status;
    const double beta0  = LocalParticle_get_beta0(part);
    const double chi    = LocalParticle_get_chi(part);

    // Initialize (x, px, y, py, tau, ptau) with tau relative to the step entrance.
    xt_float_or_tpsa z_start[6] = {
        LocalParticle_get_x(part),
        LocalParticle_get_px(part),
        LocalParticle_get_y(part),
        LocalParticle_get_py(part),
        0., // The static field only needs the change in tau.
        LocalParticle_get_ptau(part)
    };

    double spin[3];
    const int track_spin = bfieldexpansion_load_spin(part, spin);

    // RK4 carries canonical momenta between steps.
    if (step->first && step->pkin_const) {
        status = evaluate_bfield_expansion(f, z_start[0], z_start[2], s, &v);
        if (status != 0) {
            return XT_INVALID_BFIELD_EXPANSION;
        }
        z_start[1] += chi * v.Ax - LocalParticle_get_ax(part);
        z_start[3] += chi * v.Ay - LocalParticle_get_ay(part);
    }

    xt_float_or_tpsa z[6] = {0., 0., 0., 0., 0., 0.};
    xt_float_or_tpsa k1[6] = {0., 0., 0., 0., 0., 0.};
    xt_float_or_tpsa k2[6] = {0., 0., 0., 0., 0., 0.};
    xt_float_or_tpsa k3[6] = {0., 0., 0., 0., 0., 0.};
    xt_float_or_tpsa k4[6] = {0., 0., 0., 0., 0., 0.};
    double w1[3], w2[3], w3[3], w4[3];

    // Stage 1 evaluates the orbit and spin rates at the start of the step.
    status = bfieldexpansion_hamiltonian_flow(f, beta0, chi, s, z_start, &flow);
    if (status != 0) {
        return XT_INVALID_BFIELD_EXPANSION;
    }
    // If a later stage hits the singular axis, keep the potential at
    // the last completed step along with its canonical momenta.
    if (!f->straight && !step->first) {
        LocalParticle_set_ax(part, chi * flow.pot.Ax);
        LocalParticle_set_ay(part, chi * flow.pot.Ay);
    }
    for (int i = 0; i < 6; ++i) k1[i] = flow.rhs[i];
    if (track_spin) {
        bfieldexpansion_spin_omega(part, f->h, z_start, &flow, w1);
    }
    for (int i = 0; i < 6; ++i) z[i] = z_start[i] + 0.5 * ds * k1[i];

    // Stage 2 uses the midpoint predicted by k1.
    status = bfieldexpansion_hamiltonian_flow(f, beta0, chi, s + 0.5 * ds, z, &flow);
    if (status != 0) {
        return XT_INVALID_BFIELD_EXPANSION;
    }
    for (int i = 0; i < 6; ++i) k2[i] = flow.rhs[i];
    if (track_spin) {
        bfieldexpansion_spin_omega(part, f->h, z, &flow, w2);
    }
    for (int i = 0; i < 6; ++i) z[i] = z_start[i] + 0.5 * ds * k2[i];

    // Stage 3 revises the midpoint estimate using k2.
    status = bfieldexpansion_hamiltonian_flow(f, beta0, chi, s + 0.5 * ds, z, &flow);
    if (status != 0) {
        return XT_INVALID_BFIELD_EXPANSION;
    }
    for (int i = 0; i < 6; ++i) k3[i] = flow.rhs[i];
    if (track_spin) {
        bfieldexpansion_spin_omega(part, f->h, z, &flow, w3);
    }
    for (int i = 0; i < 6; ++i) z[i] = z_start[i] + ds * k3[i];

    // Stage 4 uses the endpoint predicted by k3.
    status = bfieldexpansion_hamiltonian_flow(f, beta0, chi, s + ds, z, &flow);
    if (status != 0) {
        return XT_INVALID_BFIELD_EXPANSION;
    }
    for (int i = 0; i < 6; ++i) k4[i] = flow.rhs[i];
    if (track_spin) {
        bfieldexpansion_spin_omega(part, f->h, z, &flow, w4);
    }

    // Combine the four slopes to obtain the end-of-step coordinates.
    for (int i = 0; i < 6; ++i) {
        z[i] = z_start[i] + ds * (k1[i] + 2.0*k2[i] + 2.0*k3[i] + k4[i]) / 6.0;
    }

    // Radiation and the exit conversion use the same end-of-step potential.
    if (step->last || step->radiation_flag) {
        status = evaluate_bfield_expansion(f, z[0], z[2], s + ds, &v);
        if (status != 0) {
            return XT_INVALID_BFIELD_EXPANSION;
        }
    } else if (!f->straight) {
        const double q_exit = xt_float_or_tpsa_const_part(1. + f->h * z[0]);
        if (q_exit == 0.) {
            return XT_INVALID_BFIELD_EXPANSION;
        }
    }

    // Apply the radiation kick at the step exit.
    if (step->radiation_flag) {
        status = bfieldexpansion_rk4_radiation(f, part, step, z_start, z, &v);
        if (status != 0) {
            return status;
        }
    }

    // Combine the four stage rates into a single spin rotation.
    if (track_spin) {
        bfieldexpansion_rotate_spin(part, spin, ds, w1, w2, w3, w4);
    }

    // Apply the selected momentum convention at the element or slice exit.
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

    // Store the orbit and convert the change in tau to a change in zeta.
    LocalParticle_set_x(part, z[0]);
    LocalParticle_set_px(part, z[1]);
    LocalParticle_set_y(part, z[2]);
    LocalParticle_set_py(part, z[3]);
    LocalParticle_add_to_zeta(part, z[4] * beta0);
    return 0;
}

#endif
