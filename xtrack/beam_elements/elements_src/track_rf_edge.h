// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2026.                 //
// ######################################### //
#ifndef XTRACK_TRACK_RF_EDGE_H
#define XTRACK_TRACK_RF_EDGE_H

#include "xtrack/beam_elements/elements_src/integrator_gauss.h"
#include "xtrack/beam_elements/elements_src/track_rf_field.h"

// The hard face is the unit flow of G = -Q int A_edge . dX along the orbit
// tangent. A_edge represents the omitted fringe in temporal gauge, with
// complex amplitude E_edge/(i omega). The generator is first order in field.
#define RF_MODEL_FACE_LENGTH (RF_MODEL_MAX_RADIAL_ORDER + 4)
#define RF_MODEL_FACE_ITERATIONS 60
#define RF_MODEL_FACE_TOLERANCE 1e-15

// Open plane: change gauge by adding Q A_RF,perp on entry and subtracting
// it on exit. The static solenoid contribution is unchanged.
GPUFUN
void track_rf_edge_open(
    xt_float_or_tpsa q[6],
    const RFSource* source,
    xt_float_or_tpsa_arg Q,
    xt_float_or_tpsa_arg z,
    int inward
) {
    const int M = (int)(source->radial_order / 2), jets = 2 * M;
    xt_float_or_tpsa real[RF_MODEL_JETS], imag[RF_MODEL_JETS];
    xt_float_or_tpsa S[RF_MODEL_JETS];
    track_rf_field_profile(z, source, real, imag, jets);
    const xt_float_or_tpsa T = q[2] + source->clock_origin;
    const xt_float_or_tpsa c = cos(T), s = sin(T);
    for (int j = 0; j < jets; ++j) S[j] = real[j] * s - imag[j] * c;
    const xt_float_or_tpsa r2 = q[0] * q[0] + q[1] * q[1];
    xt_float_or_tpsa radial = 0., power = 1.;
    double coefficient = .5;
    for (int n = 0; n < M; ++n) {
        radial += coefficient * power * S[1];
        power = power * r2;
        for (int j = 0; j + 2 < jets - 2 * n; ++j) S[j] += S[j + 2];
        coefficient *= -.25 / ((n + 1.) * (n + 2.));
    }
    const xt_float_or_tpsa charge = (inward ? 1. : -1.) * Q;
    q[3] += charge * q[0] * radial;
    q[4] += charge * q[1] * radial;
}

// Divided differences for S_n(w) = (1-w^2)^n and R_n(w) = w S_n(w).
// For harmonic alpha = k_m/k, S_(n+1)[alpha,w] = (1-w^2) S_n[alpha,w]
// - (w+alpha) S_n(alpha), and R_n[alpha,w] = w S_n[alpha,w] + S_n(alpha).
GPUFUN
void track_rf_edge_divided(
    int n, int moment_index,
    const xt_float_or_tpsa (*moments)[RF_MODEL_JETS],
    xt_float_or_tpsa_arg w,
    xt_float_or_tpsa_arg one_minus_w2,
    xt_float_or_tpsa derivatives[2][2][RF_MODEL_FACE_LENGTH]
) {
    for (int part = 0; part < 2; ++part) {
        xt_float_or_tpsa* s = derivatives[0][part];
        xt_float_or_tpsa* r = derivatives[1][part];
        // Differentiate in w. S_n(alpha) and alpha S_n(alpha) are fixed face moments.
        if (n > 0) {
            const int degree = 2 * n - 1;
            for (int j = degree; j >= 2; --j)
                s[j] = one_minus_w2 * s[j] - (2. * j) * w * s[j - 1]
                       - (j * (j - 1.)) * s[j - 2];
            s[1] = one_minus_w2 * s[1] - 2. * w * s[0] - moments[part][moment_index + 2];
            s[0] = one_minus_w2 * s[0] - w * moments[part][moment_index + 2]
                   - moments[part][moment_index + 1];
        }
        r[0] = w * s[0] + moments[part][moment_index];
        for (int j = 1; j <= 2 * n; ++j) r[j] = w * s[j] + j * s[j - 1];
    }
}

// Step integral sum_j i^j V_j D_(j + shift), with D_j the j-th derivative
// of the divided difference in w and V_j in ascending powers of u.
GPUFUN
void track_rf_edge_step_rule(
    const xt_float_or_tpsa* V,
    const xt_float_or_tpsa D[2][RF_MODEL_FACE_LENGTH],
    int count,
    int shift,
    xt_float_or_tpsa sum[2]
) {
    sum[0] = sum[1] = 0.;
    for (int j = 0; j < count && j + shift < RF_MODEL_FACE_LENGTH; ++j) {
        const xt_float_or_tpsa re = V[j] * D[0][j + shift];
        const xt_float_or_tpsa im = V[j] * D[1][j + shift];
        switch (j % 4) {
            case 0: sum[0] += re; sum[1] += im; break;
            case 1: sum[0] -= im; sum[1] += re; break;
            case 2: sum[0] -= re; sum[1] -= im; break;
            default: sum[0] += im; sum[1] -= re;
        }
    }
}

// F = sum_{n<=M} along_n L_S[Q_n] - sum_{n<M} across_n L_R[Q_(n+1)']/[4(n+1)].
// Q_n = (r^2)^n, along_n = (-1/4)^n/n!^2 and across_n = (-1/4)^n/[n!(n+1)!].
// Rows of series hold F and derivatives in the three tangent coefficients and w.
GPUFUN
void track_rf_edge_series(
    const xt_float_or_tpsa (*moments)[RF_MODEL_JETS],
    const xt_float_or_tpsa rho[3],
    xt_float_or_tpsa_arg w,
    int M,
    const xt_float_or_tpsa* tangent,
    xt_float_or_tpsa series[5][2],
    xt_float_or_tpsa fields[5][2]
) {
    enum { L = RF_MODEL_FACE_LENGTH };
    xt_float_or_tpsa lower[L], power[L], upper[L];   // Q_(n-1), Q_n, Q_(n+1)
    for (int j = 0; j < L; ++j) lower[j] = power[j] = upper[j] = 0.;
    power[0] = 1.;
    for (int j = 0; j < 3; ++j) upper[j] = rho[j];
    for (int i = 0; i < 5; ++i) {
        series[i][0] = series[i][1] = 0.;
        if (tangent) fields[i][0] = fields[i][1] = 0.;
    }

    xt_float_or_tpsa D[2][2][L];
    for (int kind = 0; kind < 2; ++kind)
        for (int part = 0; part < 2; ++part)
            for (int j = 0; j < L; ++j) D[kind][part][j] = 0.;
    const xt_float_or_tpsa one_minus_w2 = (1. - w) * (1. + w);
    double along = 1., across = 1.;
    for (int n = 0;; ++n) {
        if (n == M) across = 0.;
        track_rf_edge_divided(n, 2 * (M - n), moments, w, one_minus_w2, D);

        // Q_n = (r^2)^n and its rho derivatives; use Q_(n+1)' for E_perp.
        const int count[2] = {2 * n + 1, 2 * n + 2};
        xt_float_or_tpsa V[2][4][L];
        for (int j = 0; j < count[1]; ++j) {
            V[0][0][j] = power[j];
            V[0][1][j] = n * lower[j];
            V[0][2][j] = 0.;
            V[0][3][j] = 0.;
            if (j >= 1) V[0][2][j] = n * lower[j - 1];
            if (j >= 2) V[0][3][j] = n * lower[j - 2];
            V[1][0][j] = (j + 1.) * upper[j + 1];
            V[1][1][j] = (n + 1.) * (j + 1.) * power[j + 1];
            V[1][2][j] = (n + 1.) * (j + 1.) * power[j];
            V[1][3][j] = 0.;
            if (j >= 1) V[1][3][j] = (n + 1.) * (j + 1.) * power[j - 1];
        }
        const double weight[2] = {along, -across / (4. * (n + 1.))};
        for (int kind = 0; kind < 2; ++kind) {
            if (weight[kind] == 0.) continue;
            for (int partial = 0; partial < 5; ++partial) {
                xt_float_or_tpsa sum[2];
                track_rf_edge_step_rule(V[kind][partial == 4 ? 0 : partial], D[kind],
                                        count[kind], partial == 4, sum);
                // f_S carries -i: -i (A + i B) = B - i A.
                const xt_float_or_tpsa re = kind ? sum[0] : sum[1];
                const xt_float_or_tpsa im = (kind ? 1. : -1.) * (kind ? sum[1] : sum[0]);
                series[partial][0] += weight[kind] * re;
                series[partial][1] += weight[kind] * im;
                if (tangent && kind == 0 && partial == 0) {
                    fields[2][0] += along * re;
                    fields[2][1] += along * im;
                }
            }
        }

        if (tangent && across != 0.) {
            // (X + X' u) Q_n and (Y + Y' u) Q_n on f_R for E_perp and on f_S,
            // without its -i, for c B_perp, which carries i k / 2.
            for (int axis = 0; axis < 2; ++axis) {
                xt_float_or_tpsa V_line[L], sum[2][2];
                for (int j = 0; j < 2 * n + 2; ++j) {
                    V_line[j] = tangent[2 * axis] * power[j];
                    if (j >= 1) V_line[j] += tangent[2 * axis + 1] * power[j - 1];
                }
                for (int kind = 0; kind < 2; ++kind)
                    track_rf_edge_step_rule(V_line, D[kind], 2 * n + 2, 0, sum[kind]);
                for (int part = 0; part < 2; ++part) {
                    fields[axis][part] += -across / 2. * sum[1][part];
                    fields[4 - axis][part] += (axis ? across : -across) / 2. * sum[0][part];
                }
            }
        }

        if (n == M) break;
        along *= -.25 / ((n + 1.) * (n + 1.));
        across *= -.25 / ((n + 1.) * (n + 2.));
        for (int j = 0; j <= 2 * n + 2; ++j) {
            lower[j] = power[j];
            power[j] = upper[j];
        }
        for (int j = 2 * n + 4; j >= 0; --j) {
            upper[j] = rho[0] * power[j];
            if (j >= 1) upper[j] += rho[1] * power[j - 1];
            if (j >= 2) upper[j] += rho[2] * power[j - 2];
        }
    }
}

// Hard-face G and its canonical gradient; jump = +1 at field start, -1 at field end.
// For spin also return field integrals along the same tangent.
GPUFUN
int track_rf_edge_generator(
    const xt_float_or_tpsa q[6],
    const RFSource* source,
    xt_float_or_tpsa_arg Q,
    const xt_float_or_tpsa (*moments)[RF_MODEL_JETS],
    double jump,
    xt_float_or_tpsa gradient[6],
    xt_float_or_tpsa fields[6]
) {
    const xt_float_or_tpsa X = q[0], Y = q[1], T = q[2] + source->clock_origin, E = q[5];
    const xt_float_or_tpsa gauge = .5 * Q * source->magnetic_scale * source->ks / source->k;
    const xt_float_or_tpsa Px = q[3] + gauge * Y, Py = q[4] - gauge * X;
    const xt_float_or_tpsa square = (E - 1.) * (E + 1.) - Px * Px - Py * Py;
    if (xt_float_or_tpsa_const_part(square) <= 0.) return RF_MODEL_DOMAIN;
    const xt_float_or_tpsa Pz = sqrt(square);
    // Along the kinetic tangent u = Z - Z_face and w = E/Pz.
    // The squared radius is r^2(u) = rho_0 + rho_1 u + rho_2 u^2.
    const xt_float_or_tpsa Xp = Px / Pz, Yp = Py / Pz, w = E / Pz;
    const xt_float_or_tpsa rho[3] = {X * X + Y * Y, 2. * (X * Xp + Y * Yp), Xp * Xp + Yp * Yp};
    const xt_float_or_tpsa tangent[4] = {X, Xp, Y, Yp};
    const int M = (int)(source->radial_order / 2);

    xt_float_or_tpsa partial[5];
    const xt_float_or_tpsa phase_re = jump * cos(T), phase_im = -jump * sin(T);
    // Apply the phase and jump to the field integrals, and i Q to the generator.
    const xt_float_or_tpsa p_re = -Q * phase_im, p_im = Q * phase_re;
    xt_float_or_tpsa series[5][2], line_fields[5][2];
    track_rf_edge_series(moments, rho, w, M, fields ? tangent : NULL, series,
                         fields ? line_fields : NULL);
    for (int i = 0; i < 4; ++i)
        partial[i] = p_re * series[i + 1][0] - p_im * series[i + 1][1];
    partial[4] = p_re * series[0][1] + p_im * series[0][0];
    if (fields) {
        // Line integrals of E_x, E_y, E_z, c B_x and c B_y.
        for (int i = 0; i < 5; ++i)
            fields[i] = phase_re * line_fields[i][0] - phase_im * line_fields[i][1];
        fields[5] = 0.;
    }

    // Chain rule from the kinetic tangent to the canonical gradient.
    // After the RF gauge change, the leading kinetic entrance kick for a
    // near-axis parallel ray is -Q E_z R_perp/(2 beta_z).
    const xt_float_or_tpsa G_Xp = 2. * (partial[1] * X + partial[2] * Xp);
    const xt_float_or_tpsa G_Yp = 2. * (partial[1] * Y + partial[2] * Yp);
    const xt_float_or_tpsa G_w = partial[3], cube = Pz * Pz * Pz;
    gradient[0] = 2. * (partial[0] * X + partial[1] * Xp);
    gradient[1] = 2. * (partial[0] * Y + partial[1] * Yp);
    gradient[2] = partial[4];
    gradient[3] = G_Xp * (1. / Pz + Px * Px / cube) + G_Yp * Px * Py / cube + G_w * E * Px / cube;
    gradient[4] = G_Xp * Px * Py / cube + G_Yp * (1. / Pz + Py * Py / cube) + G_w * E * Py / cube;
    gradient[5] = -(G_Xp * Px + G_Yp * Py) * E / cube + G_w * (1. / Pz - E * E / cube);
    gradient[0] -= gauge * gradient[4];
    gradient[1] += gauge * gradient[3];
    return track_rf_vector_finite(gradient, 6) ? RF_MODEL_OK : RF_MODEL_NONFINITE;
}

// Unit-time flow of G by three-stage Gauss-Legendre collocation.
// Hamiltonian vector: (G_Px, G_Py, -G_E, -G_X, -G_Y, G_T).
GPUFUN
int track_rf_edge_flow(
    xt_float_or_tpsa q[6],
    const RFSource* source,
    xt_float_or_tpsa_arg Q,
    const xt_float_or_tpsa (*moments)[RF_MODEL_JETS],
    double jump,
    double sign
) {
    const double A[3][3] = GAUSS_LEGENDRE6_A;
    const double B[3] = GAUSS_LEGENDRE6_B;
    const int frozen[6] = {source->freeze_x, source->freeze_y, source->freeze_zeta,
                           source->freeze_px, source->freeze_py, source->freeze_energy};
    xt_float_or_tpsa K[3][6];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 6; ++j) K[i][j] = 0.;
    int converged = 0;
    for (int iteration = 0; iteration < RF_MODEL_FACE_ITERATIONS; ++iteration) {
        double change = 0.;
        for (int i = 0; i < 3; ++i) {
            xt_float_or_tpsa stage[6], g[6];
            for (int j = 0; j < 6; ++j) {
                stage[j] = q[j];
                for (int l = 0; l < 3; ++l) stage[j] += sign * A[i][l] * K[l][j];
            }
            const int status = track_rf_edge_generator(stage, source, Q, moments, jump, g, NULL);
            if (status != RF_MODEL_OK) return status;
            xt_float_or_tpsa vector[6] = {g[3], g[4], -g[5], -g[0], -g[1], g[2]};
            for (int j = 0; j < 6; ++j) {
                if (frozen[j]) vector[j] = 0.;
                change = fmax(change, track_rf_residual(vector[j] - K[i][j], vector[j],
                                          1. + fabs(xt_float_or_tpsa_const_part(q[j]))));
                K[i][j] = vector[j];
            }
        }
        if (change <= RF_MODEL_FACE_TOLERANCE) {
            converged = 1;
            break;
        }
    }
    if (!converged) return RF_MODEL_ITERATIONS;
    for (int j = 0; j < 6; ++j)
        for (int i = 0; i < 3; ++i) q[j] += sign * B[i] * K[i][j];
    return RF_MODEL_OK;
}

// Face moments of S_n(alpha) and alpha S_n(alpha), in descending radial order.
// At radial order n, the first moment is at 2*(M-n). The second moment is
// one slot lower and is needed only for n < M.
typedef struct {
    int valid;
    xt_float_or_tpsa values[2][RF_MODEL_JETS];
} RFEdgeMoments;

// Integrate the hard-face generator by Gauss collocation.
// Thomas-BMT uses the fringe field integrated along the midpoint tangent.
// The physical face sets jump, and sign = -1 inverts the map.
GPUFUN
int track_rf_edge_hard(
    xt_float_or_tpsa q[6],
    const RFSource* source,
    xt_float_or_tpsa_arg Q,
    xt_float_or_tpsa_arg z,
    double jump,
    double sign,
    const RFEffects* effects,
    RFEdgeMoments* prepared
) {
    if (xt_float_or_tpsa_is_zero(source->forward) && xt_float_or_tpsa_is_zero(source->backward))
        return RF_MODEL_OK;
#ifndef XTRACK_TPSA_TRACK
    double before[6];
    for (int j = 0; j < 6; ++j) before[j] = q[j];
#endif
    RFEdgeMoments face;
    if (!prepared) {
        face.valid = 0;
        prepared = &face;
    }
    if (!prepared->valid) {
        // The hard face uses the exact harmonic profile, even with a body table.
        xt_float_or_tpsa (*values)[RF_MODEL_JETS] = prepared->values;
        track_rf_field_profile_direct(z, source, values[0], values[1], source->radial_order + 1);
        for (int last = source->radial_order; last > 0; last -= 2) {
            const xt_float_or_tpsa axial[2] = {values[0][0], values[1][0]};
            const xt_float_or_tpsa slope[2] = {values[1][1], -values[0][1]};
            for (int part = 0; part < 2; ++part) {
                // Apply 1 + d_Z^2, saving the current moments in the vacated slots.
                for (int j = 0; j + 2 <= last; ++j) values[part][j] += values[part][j + 2];
                values[part][last] = axial[part];
                values[part][last - 1] = slope[part];
            }
        }
        prepared->valid = 1;
    }
    const int flow = track_rf_edge_flow(q, source, Q, prepared->values, jump, sign);
    if (flow != RF_MODEL_OK) return flow;

#ifndef XTRACK_TPSA_TRACK
    if (!effects || !effects->spin) return RF_MODEL_OK;
    double mid[6], gradient[6], line[6];
    for (int j = 0; j < 6; ++j) mid[j] = (before[j] + q[j]) * .5;
    const int status = track_rf_edge_generator(mid, source, Q, prepared->values, jump, gradient, line);
    if (status != RF_MODEL_OK) return status;
    RFSpinField field;
    for (int j = 0; j < 3; ++j) {
        field.E[j] = sign * line[j];
        field.B[j] = j < 2 ? sign * line[j + 3] : 0.;
    }
    const double gauge = .5 * Q * source->magnetic_scale * source->ks / source->k;
    const double px = mid[3] + gauge * mid[1], py = mid[4] - gauge * mid[0];
    const double pz = sqrt(mid[5] * mid[5] - 1. - px * px - py * py);
    const double u[3] = {px, py, pz};
    double omega[3];
    const int precession = track_rf_spin_precession(u, Q, effects->anomaly, &field, omega);
    if (precession != RF_MODEL_OK) return precession;
    // Turned by c dt/dz = E / P_z along the tangent.
    track_rf_spin_rotate(effects->spin, omega[0] * mid[5] / pz, omega[1] * mid[5] / pz,
                         omega[2] * mid[5] / pz);
#endif
    return RF_MODEL_OK;
}

#endif
