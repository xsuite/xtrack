#ifdef XTRACK_BFIELD_SPIN_RADIATION
#ifndef XTRACK_BFIELDEXPANSION_SPIN
#define XTRACK_BFIELDEXPANSION_SPIN
GPUFUN
void bfieldexpansion_spin_rhs(
    const double h_ref,
    const double beta0,
    const double gamma0,
    const double q0,
    const double mass0,
    const double G_spin,
    const double chi,
    const double z[6],
    const HamiltonianFlow* flow,
    const double spin[3],
    double kspin[3]
){
    // Returns dS/ds based on T-BMT differential equation for magnetic fields

    const double ptau = z[5];
    const double delta = flow->delta;
    const double gamma = gamma0 * (1.0 + beta0 * ptau);
    const double beta = sqrt(1.0 - 1.0 / (gamma * gamma));
    const double mass0_kg = mass0 * QELEM / (C_LIGHT * C_LIGHT);
    const double P_J = mass0_kg * beta * gamma * C_LIGHT;
    const double brho_part = P_J / (q0 * QELEM);
    const double brho_ref = mass0_kg * beta0 * gamma0 * C_LIGHT / (q0 * QELEM);

    const double kin_px = z[1] - chi * flow->pot.Ax;
    const double kin_py = z[3] - chi * flow->pot.Ay;
    const double Bx_T = flow->pot.Bx * brho_ref;
    const double By_T = flow->pot.By * brho_ref;
    const double Bz_T = flow->pot.Bs * brho_ref;

    double iv_x, iv_y, iv_z;
    direction_of_motion(kin_px, kin_py, delta,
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

    const double Omega_BMT_x = -1 / brho_part * (
        (1 + G_spin * gamma) * B_perp_spin_x + (1 + G_spin) * B_par_spin_x);
    const double Omega_BMT_y = -1 / brho_part * (
        (1 + G_spin * gamma) * B_perp_spin_y + (1 + G_spin) * B_par_spin_y);
    const double Omega_BMT_z = -1 / brho_part * (
        (1 + G_spin * gamma) * B_perp_spin_z + (1 + G_spin) * B_par_spin_z);

    const double dl_ds = flow->dl_ds;

    const double Omega_x = Omega_BMT_x * dl_ds;
    const double Omega_y = Omega_BMT_y * dl_ds + h_ref;
    const double Omega_z = Omega_BMT_z * dl_ds;

    kspin[0] = Omega_y * spin[2] - Omega_z * spin[1];
    kspin[1] = Omega_z * spin[0] - Omega_x * spin[2];
    kspin[2] = Omega_x * spin[1] - Omega_y * spin[0];
}

#endif // XTRACK_BFIELDEXPANSION_SPIN
#endif

/* Intentionally included twice: specialize the integration loop for each
 * geometry, with no geometry dispatch inside the Runge-Kutta stages. */
GPUFUN
int HAMILTONIAN_FLOW(
    Expansion* f,
    const double beta0,
    const double chi,
    double s,
    const xt_float_or_tpsa z[6],
    HamiltonianFlow* flow
) {
    xt_float_or_tpsa delta1 = 0., delta = 0., ddelta1 = 0.;

    if (EVALUATE_EXPANSION(f, z[0], z[2], s, &flow->pot) != 0) return -1;
    delta_from_ptau(beta0, z[5], &delta, &delta1, &ddelta1);
    const xt_float_or_tpsa q = 1.0 + f->h * z[0];
    // Expansion potentials are normalized to the reference rigidity.
    const xt_float_or_tpsa pix = z[1] - chi * flow->pot.Ax;
    const xt_float_or_tpsa piy =
        z[3] - chi * flow->pot.Ay; /* A_y is zero in this gauge. */
    const xt_float_or_tpsa root = sqrt(delta1 * delta1 - pix * pix - piy * piy);

#ifdef XTRACK_BFIELD_SPIN_RADIATION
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
void TRACK_EXPANSION(
    BFieldExpansionData el,
    LocalParticle* part0,
    const double length,
    double s_start,
    const int64_t nstep,
    const int64_t radiation_flag,
    SynchrotronRadiationRecordData radiation_record)
{
    double ds = length / nstep;

    Expansion f;
    BFieldExpansionData_init_expansion(el, &f);

    int64_t const backtrack = LocalParticle_check_track_flag(part0, XS_FLAG_BACKTRACK);
    if (backtrack) {s_start += length; ds = -ds;}

    int pkin_const = BFieldExpansionData_get_pkin_const(el);

#ifdef XTRACK_BFIELD_SPIN_RADIATION
    double dp_record_exit, dpx_record_exit, dpy_record_exit;
#endif

    START_PER_PARTICLE_BLOCK(part0, part);
        HamiltonianFlow flow;
        FieldValue v;
        int valid = 1;
        int lost_in_synrad = 0;
        const double beta0  = LocalParticle_get_beta0(part);
        const double chi    = LocalParticle_get_chi(part);
#ifdef XTRACK_BFIELD_SPIN_RADIATION
        const double gamma0 = LocalParticle_get_gamma0(part);
        const double q0     = LocalParticle_get_q0(part);
        const double mass0  = LocalParticle_get_mass0(part);
        const double G_spin = LocalParticle_get_anomalous_magnetic_moment(part);
#endif
        const xt_float_or_tpsa ax = LocalParticle_get_ax(part);
        const xt_float_or_tpsa ay = LocalParticle_get_ay(part);
        xt_float_or_tpsa z[6] = {
            LocalParticle_get_x(part),
            LocalParticle_get_px(part),
            LocalParticle_get_y(part),
            LocalParticle_get_py(part),
            LocalParticle_get_zeta(part) / beta0,
            LocalParticle_get_ptau(part)
        };

#ifdef XTRACK_BFIELD_SPIN_RADIATION
        double spin[3] = {
            LocalParticle_get_spin_x(part),
            LocalParticle_get_spin_y(part),
            LocalParticle_get_spin_z(part)};
        const int track_spin = (spin[0] != 0. || spin[1] != 0. || spin[2] != 0.);
#endif
        // Momentum has to be continuous, vector potential discontinuous, update canonical momentum
        if (pkin_const) {
            valid = EVALUATE_EXPANSION(&f, z[0], z[2], s_start, &v) == 0;
            if (valid) {
                // Stored particle ax/ay already include its charge-to-mass ratio.
                z[1] += chi * v.Ax - ax;
                z[3] += chi * v.Ay - ay;
            }
        }

        double s = s_start;
        // Stages of the RK4 steps, overwritten at every step (created once:
        // a TPSA allocates)
        xt_float_or_tpsa ztmp[6] = {0., 0., 0., 0., 0., 0.};
        xt_float_or_tpsa k1[6] = {0., 0., 0., 0., 0., 0.};
        xt_float_or_tpsa k2[6] = {0., 0., 0., 0., 0., 0.};
        xt_float_or_tpsa k3[6] = {0., 0., 0., 0., 0., 0.};
        xt_float_or_tpsa k4[6] = {0., 0., 0., 0., 0., 0.};
        for (int step = 0; valid && step < nstep; ++step) {
#ifdef XTRACK_BFIELD_SPIN_RADIATION
            double zold[6];
            for (int i = 0; i < 6; ++i) zold[i] = z[i];
            double spintmp[3], ks1[3], ks2[3], ks3[3], ks4[3];
#endif
            if (HAMILTONIAN_FLOW(&f, beta0, chi, s, z, &flow) != 0) {
                valid = 0;
                break;
            }
            for (int i = 0; i < 6; ++i) k1[i] = flow.rhs[i];
#ifdef XTRACK_BFIELD_SPIN_RADIATION
            if (track_spin) bfieldexpansion_spin_rhs(f.h, beta0, gamma0, q0, mass0, G_spin, chi, z, &flow, spin, ks1);
#endif
            for (int i = 0; i < 6; ++i) ztmp[i] = z[i] + 0.5 * ds * k1[i];
#ifdef XTRACK_BFIELD_SPIN_RADIATION
            if (track_spin) for (int i = 0; i < 3; ++i) spintmp[i] = spin[i] + 0.5 * ds * ks1[i];
#endif

            if (HAMILTONIAN_FLOW(&f, beta0, chi, s + 0.5 * ds, ztmp, &flow) != 0) {
                valid = 0;
                break;
            }
            for (int i = 0; i < 6; ++i) k2[i] = flow.rhs[i];
#ifdef XTRACK_BFIELD_SPIN_RADIATION
            if (track_spin) bfieldexpansion_spin_rhs(f.h, beta0, gamma0, q0, mass0, G_spin, chi, ztmp, &flow, spintmp, ks2);
#endif
            for (int i = 0; i < 6; ++i) ztmp[i] = z[i] + 0.5 * ds * k2[i];
#ifdef XTRACK_BFIELD_SPIN_RADIATION
            if (track_spin) for (int i = 0; i < 3; ++i) spintmp[i] = spin[i] + 0.5 * ds * ks2[i];
#endif

            if (HAMILTONIAN_FLOW(&f, beta0, chi, s + 0.5 * ds, ztmp, &flow) != 0) {
                valid = 0;
                break;
            }
            for (int i = 0; i < 6; ++i) k3[i] = flow.rhs[i];
#ifdef XTRACK_BFIELD_SPIN_RADIATION
            if (track_spin) bfieldexpansion_spin_rhs(f.h, beta0, gamma0, q0, mass0, G_spin, chi, ztmp, &flow, spintmp, ks3);
#endif
            for (int i = 0; i < 6; ++i) ztmp[i] = z[i] + ds * k3[i];
#ifdef XTRACK_BFIELD_SPIN_RADIATION
            if (track_spin) for (int i = 0; i < 3; ++i) spintmp[i] = spin[i] + ds * ks3[i];
#endif

            if (HAMILTONIAN_FLOW(&f, beta0, chi, s + ds, ztmp, &flow) != 0) {
                valid = 0;
                break;
            }
            for (int i = 0; i < 6; ++i) k4[i] = flow.rhs[i];
#ifdef XTRACK_BFIELD_SPIN_RADIATION
            if (track_spin) bfieldexpansion_spin_rhs(f.h, beta0, gamma0, q0, mass0, G_spin, chi, ztmp, &flow, spintmp, ks4);
#endif

            for (int i = 0; i < 6; ++i) z[i] += ds * (k1[i] + 2.0*k2[i] + 2.0*k3[i] + k4[i]) / 6.0;
#ifdef XTRACK_BFIELD_SPIN_RADIATION
            if (track_spin) for (int i = 0; i < 3; ++i) spin[i] += ds * (ks1[i] + 2.0*ks2[i] + 2.0*ks3[i] + ks4[i]) / 6.0;
#endif

#ifdef XTRACK_BFIELD_SPIN_RADIATION
            if (radiation_flag && ds > 0) {
                double zmid[6];
                for (int i = 0; i < 6; ++i) zmid[i] = 0.5 * (zold[i] + z[i]);

                if (HAMILTONIAN_FLOW(&f, beta0, chi, s + 0.5 * ds, zmid, &flow) != 0) {
                    valid = 0;
                    break;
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

                if (EVALUATE_EXPANSION(&f, z[0], z[2], s + ds, &v) != 0) {
                    valid = 0;
                    break;
                }

                LocalParticle_set_px(part, z[1]);
                LocalParticle_set_py(part, z[3]);
                LocalParticle_update_ptau(part, z[5]);
                LocalParticle_set_ax(part, chi * v.Ax);
                LocalParticle_set_ay(part, chi * v.Ay);

                magnet_radiation(part, B_perp_T, ds, l_path,
                                 radiation_flag, radiation_record,
                                 &dp_record_exit, &dpx_record_exit,
                                 &dpy_record_exit);

                z[1] = LocalParticle_get_px(part);
                z[3] = LocalParticle_get_py(part);
                z[5] = LocalParticle_get_ptau(part);

                if (LocalParticle_get_state(part) == XT_LOST_ALL_E_IN_SYNRAD) {
                    lost_in_synrad = 1;
                    valid = 0;
                    break;
                }
            }
#endif

            s += ds;
        }

        // Back to zero vector potential for next element
        if (valid) valid = EVALUATE_EXPANSION(&f, z[0], z[2], s, &v) == 0;
        if (!valid) {
            // The curved coordinate chart is singular at 1 + h*x == 0.
            // Leave the last committed particle coordinates intact.
            if (!lost_in_synrad) {
                LocalParticle_set_state(part, XT_INVALID_BFIELD_EXPANSION);
            }
        }
        else {
            if (pkin_const) {
                z[1] -= chi * v.Ax;
                z[3] -= chi * v.Ay;
                LocalParticle_set_ax(part, 0);
                LocalParticle_set_ay(part, 0);
            }
            else {
                LocalParticle_set_ax(part, chi * v.Ax);
                LocalParticle_set_ay(part, chi * v.Ay);
            }

            LocalParticle_set_x(part, z[0]);
            LocalParticle_set_px(part, z[1]);
            LocalParticle_set_y(part, z[2]);
            LocalParticle_set_py(part, z[3]);
            LocalParticle_set_zeta(part, z[4]*beta0);
            LocalParticle_update_ptau(part, z[5]);
            LocalParticle_add_to_s(part, ds*nstep);

#ifdef XTRACK_BFIELD_SPIN_RADIATION
            if (track_spin){
                LocalParticle_set_spin_x(part, spin[0]);
                LocalParticle_set_spin_y(part, spin[1]);
                LocalParticle_set_spin_z(part, spin[2]);
            }
#endif

        }
    END_PER_PARTICLE_BLOCK
}
