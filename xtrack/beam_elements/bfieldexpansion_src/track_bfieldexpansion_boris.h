#ifndef XTRACK_TRACK_BFIELDEXPANSION_BORIS_H
#define XTRACK_TRACK_BFIELDEXPANSION_BORIS_H

GPUFUN
void bfieldexpansion_boris_spin_and_radiation(
    LocalParticle* part, BFieldExpansionStep* step, const FieldValue* field,
    xt_float_or_tpsa_arg px_in, xt_float_or_tpsa_arg py_in, xt_float_or_tpsa_arg path)
{
    // Use the Boris midpoint field and the path through both half drifts
    // to rotate the spin and apply the radiation kick at the step exit.

#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    double spin[3];
    const int track_spin = bfieldexpansion_load_spin(part, spin);
    if (!track_spin && !step->radiation_flag) return;

    // Estimate the midpoint momentum from the incoming and outgoing momenta.
    const double delta = LocalParticle_get_delta(part);
    const double mid_px = 0.5 * (px_in + LocalParticle_get_px(part));
    const double mid_py = 0.5 * (py_in + LocalParticle_get_py(part));

    // Rotate the spin over the full path before applying radiation.
    if (track_spin) {
        const double gamma = LocalParticle_get_gamma0(part)
            * (1. + LocalParticle_get_beta0(part) * LocalParticle_get_ptau(part));
        double omega[3];
        magnet_spin_omega(mid_px, mid_py, delta, gamma,
            LocalParticle_get_anomalous_magnetic_moment(part),
            LocalParticle_get_chi(part) / (1. + delta),
            field->Bx, field->By, field->Bs, omega);
        magnet_rotate_spin(spin, omega, path);
        LocalParticle_set_spin_x(part, spin[0]);
        LocalParticle_set_spin_y(part, spin[1]);
        LocalParticle_set_spin_z(part, spin[2]);
    }

    // Use the field component perpendicular to the trajectory, in tesla.
    if (step->radiation_flag) {
        const double brho = LocalParticle_get_p0c(part)
                            / (LocalParticle_get_q0(part) * C_LIGHT);
        const double b_perp = compute_b_perp_mod(mid_px, mid_py, delta,
            brho * field->Bx, brho * field->By, brho * field->Bs);
        magnet_radiation(part, b_perp, step->ds, path, step->radiation_flag,
                         step->radiation_record, &step->dp, &step->dpx, &step->dpy);
    }
#endif
}

GPUFUN
int BFieldExpansion_track_boris_step(
    Expansion* f, LocalParticle* part, BFieldExpansionStep* step)
{
    // Advance one particle by a spatial Boris step in a straight frame.
    // The field is normalized by the signed reference rigidity. Return
    // XT_INVALID_BORIS_STEP if the squared longitudinal momentum is not positive.

    const double ds = step->ds;
    const double chi = LocalParticle_get_chi(part);
    const double half_ds = 0.5 * ds;
    xt_float_or_tpsa x = LocalParticle_get_x(part);
    xt_float_or_tpsa y = LocalParticle_get_y(part);
    xt_float_or_tpsa px = LocalParticle_get_px(part);
    xt_float_or_tpsa py = LocalParticle_get_py(part);
    xt_float_or_tpsa zeta = LocalParticle_get_zeta(part);
    FieldValue field;

    // Convert to normalized kinetic momenta at entry and keep them between steps.
    if (step->first) {
        if (step->pkin_const) {
            px -= LocalParticle_get_ax(part);
            py -= LocalParticle_get_ay(part);
        } else {
            evaluate_expansion_straight(f, x, y, step->s, &field, 0);
            px -= chi * field.Ax;
            py -= chi * field.Ay;
        }
    }

    // Drift to the midpoint and evaluate the magnetic field there.
    const xt_float_or_tpsa delta = LocalParticle_get_delta(part);
    const xt_float_or_tpsa p = 1. + delta;
    const xt_float_or_tpsa ps_in_sq = p*p - px*px - py*py;
    const double ps_in_sq_const = xt_float_or_tpsa_const_part(ps_in_sq);
    if (!(ps_in_sq_const > 0.)) {
        return XT_INVALID_BORIS_STEP;
    }
    const xt_float_or_tpsa drift_in = half_ds / sqrt(ps_in_sq);
    x += drift_in * px;
    y += drift_in * py;
    evaluate_expansion_straight(f, x, y, step->s + half_ds, &field, 1);

    // Apply the first half kick from the transverse field.
    const xt_float_or_tpsa kick_x = -chi * half_ds * field.By;
    const xt_float_or_tpsa kick_y =  chi * half_ds * field.Bx;
    const xt_float_or_tpsa pxm = px + kick_x;
    const xt_float_or_tpsa pym = py + kick_y;
    const xt_float_or_tpsa ps_mid_sq = p*p - pxm*pxm - pym*pym;
    const double ps_mid_sq_const = xt_float_or_tpsa_const_part(ps_mid_sq);
    if (!(ps_mid_sq_const > 0.)) {
        return XT_INVALID_BORIS_STEP;
    }

    // Rotate about s in the longitudinal field and apply the second half kick.
    const xt_float_or_tpsa t = chi * half_ds * field.Bs / sqrt(ps_mid_sq);
    const xt_float_or_tpsa c = (1. - t*t) / (1. + t*t);
    const xt_float_or_tpsa sn = 2.*t / (1. + t*t);
    const xt_float_or_tpsa px1 = c*pxm + sn*pym + kick_x;
    const xt_float_or_tpsa py1 = c*pym - sn*pxm + kick_y;
    const xt_float_or_tpsa ps_out_sq = p*p - px1*px1 - py1*py1;
    const double ps_out_sq_const = xt_float_or_tpsa_const_part(ps_out_sq);
    if (!(ps_out_sq_const > 0.)) {
        return XT_INVALID_BORIS_STEP;
    }

    // Complete the drift and use both halves of the path to update zeta.
    const xt_float_or_tpsa drift_out = half_ds / sqrt(ps_out_sq);
    x += drift_out * px1;
    y += drift_out * py1;
    const xt_float_or_tpsa path = p * (drift_in + drift_out);
    zeta += ds - path / LocalParticle_get_rvv(part);

    // Store kinetic momenta with zero vector potential for the radiation kick.
    LocalParticle_set_x(part, x);
    LocalParticle_set_y(part, y);
    LocalParticle_set_zeta(part, zeta);
    LocalParticle_set_px(part, px1);
    LocalParticle_set_py(part, py1);
    if (step->first) {
        LocalParticle_set_ax(part, 0.);
        LocalParticle_set_ay(part, 0.);
    }

    bfieldexpansion_boris_spin_and_radiation(part, step, &field, px, py, path);

    // Restore canonical momenta in the exit field when requested.
    if (step->last && !step->pkin_const) {
        evaluate_expansion_straight(f, x, y, step->s + ds, &field, 0);
        LocalParticle_add_to_px(part, chi * field.Ax);
        LocalParticle_add_to_py(part, chi * field.Ay);
        LocalParticle_set_ax(part, chi * field.Ax);
        LocalParticle_set_ay(part, chi * field.Ay);
    }
    return 0;
}

#endif
