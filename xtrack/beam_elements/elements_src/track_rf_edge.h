// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2026.                 //
// ######################################### //
#ifndef XTRACK_TRACK_RF_EDGE_H
#define XTRACK_TRACK_RF_EDGE_H

// The end planes of the RF cavity models: hard and open faces.
#include "xtrack/beam_elements/elements_src/track_rf_field.h"

// The end planes. At a hard face the field starts or ends in a step. Its exact
// effect exists only at first order in the field, so a hard face is defined,
// as in the Lorentz reference, as the exact flow of that first-order
// generator: in canonical coordinates continuous across the plane,
//     G = -Q int A_edge . dX
// along the orbit's tangent at the plane, A_edge = E / (i omega) the part of
// the temporal-gauge potential that the step leaves out. A wave of amplitude
// A_m, E_z = Re[A_m e^(i (alpha Z - T))], contributes
// G = Re[i Q jump A_m e^(i (alpha Z0 - T)) F], with the tangent's
// r^2(u) = rho_0 + rho_1 u + rho_2 u^2, w = E / P_z and
//     F = sum_{n<=M} along_n L_S[Q_n] - sum_{n<M} across_n / (4 (n+1)) L_R[Q_(n+1)'],
// Q_n = (r^2)^n in u, along_n = (-1/4)^n / n!^2, across_n = (-1/4)^n / (n! (n+1)!).
// The step rule L[V] = sum_j i^j V_j d_w^j f[alpha, w], on the divided
// difference of f_S = -i (1 - w^2)^n (E_z) or f_R = w (1 - w^2)^n (E_perp
// along the tangent), is the step's line integral, its phase advancing at
// s = i (w - alpha) along the orbit. At an open face the field continues past
// the plane, and the kinetic momentum with it.
#define RF_MODEL_FACE_LENGTH (RF_MODEL_MAX_RADIAL_ORDER + 4)
// The faces' implicit solve: fixed-point sweeps and tolerance on the constant
// part, and under TPSA the fixed sweeps after it that settle the Taylor
// coefficients.
#define RF_MODEL_FACE_ITERATIONS 60
#define RF_MODEL_FACE_TOLERANCE 1e-15

// An open face: inside, the canonical momentum of the temporal gauge is
// P + Q A_perp, A_perp = r_perp sum_{n<M} (-1/4)^n / (2 n! (n+1)!) r^2n P_n';
// `inward` adds Q A_perp, the other way subtracts it.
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
    const xt_float_or_tpsa c = cos(q[2]), s = sin(q[2]);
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

// Sum the divided differences of f over the waves before evaluating them:
// f[alpha,w] = sum_{l>=1} f_l sum_{j=0}^{l-1} w^j alpha^(l-1-j).
// The coefficient of w^j is therefore sum_l f_l M_(l-1-j), where
// M_r = sum_m A_m exp(i alpha_m Z0) alpha_m^r = i^(-r) P^(r)(Z0).
// Horner's shift then gives the derivatives at w.
GPUFUN
void track_rf_edge_divided(
    int n,
    const xt_float_or_tpsa (*moments)[RF_MODEL_JETS],
    xt_float_or_tpsa_arg w,
    xt_float_or_tpsa derivatives[2][2][RF_MODEL_FACE_LENGTH]
) {
    double f[RF_MODEL_FACE_LENGTH];   // f_S, ascending in w
    double binomial = 1.;
    for (int i = 0; i <= 2 * n; ++i) f[i] = 0.;
    for (int i = 0; i <= n; ++i) {
        f[2 * i] = i % 2 ? -binomial : binomial;
        binomial *= (double)(n - i) / (i + 1.);
    }
    for (int kind = 0; kind < 2; ++kind) {
        const int degree = 2 * n + kind - 1;
        for (int part = 0; part < 2; ++part) {
            xt_float_or_tpsa* t = derivatives[kind][part];
            for (int j = 0; j < RF_MODEL_FACE_LENGTH; ++j) t[j] = 0.;
            for (int j = 0; j <= degree; ++j)
                for (int l = j + 1; l <= degree + 1; ++l)
                    t[j] += (kind ? f[l - 1] : f[l]) * moments[part][l - 1 - j];
            for (int k = 0; k < degree; ++k)
                for (int i = degree - 1; i >= k; --i) t[i] += w * t[i + 1];
            double factorial = 1.;
            for (int k = 1; k <= degree; ++k) {
                factorial *= k;
                t[k] *= factorial;
            }
        }
    }
}

// The step rule sum_j i^j V_j D_(j + shift) over the `count` coefficients of
// V, as real and imaginary parts.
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

// The edge series summed over the waves, before multiplication by
// i Q jump exp(-i T): `series` receives F and its partials along rho_0, rho_1,
// rho_2 and w, as real and imaginary parts. With the `tangent` (X, X', Y, Y'),
// `fields` receives the line integrals of E_x, E_y, E_z, c B_x and c B_y
// before multiplication by jump exp(-i T), for the spin.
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

    double along = 1., across = 1.;
    for (int n = 0;; ++n) {
        if (n == M) across = 0.;
        xt_float_or_tpsa D[2][2][L];
        track_rf_edge_divided(n, moments, w, D);

        // The polynomials in u and their partials along rho: for E_z, Q_n and
        // n Q_(n-1), n u Q_(n-1), n u^2 Q_(n-1); along the tangent's E_perp,
        // Q_(n+1)' and (n+1) times (Q_n)', (u Q_n)', (u^2 Q_n)'.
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
                // The w partial takes the next derivative of the divided difference.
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
        // Q_(n-1), Q_n, Q_(n+1) move up one power of r^2(u).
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

// The generator G of the hard face at Z0, `jump` +1 where the field starts and
// -1 where it ends, and its gradient along q, summed over the waves to the
// source's radial order. With `fields`, the line integrals of E and B along the
// same tangent, for the spin.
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
    const xt_float_or_tpsa X = q[0], Y = q[1], T = q[2], E = q[5];
    const xt_float_or_tpsa gauge = .5 * Q * source->magnetic_scale * source->ks / source->k;
    const xt_float_or_tpsa Px = q[3] + gauge * Y, Py = q[4] - gauge * X;
    const xt_float_or_tpsa square = (E - 1.) * (E + 1.) - Px * Px - Py * Py;
    if (xt_float_or_tpsa_const_part(square) <= 0.) return RF_MODEL_DOMAIN;
    const xt_float_or_tpsa Pz = sqrt(square);
    const xt_float_or_tpsa Xp = Px / Pz, Yp = Py / Pz, w = E / Pz;
    const xt_float_or_tpsa rho[3] = {X * X + Y * Y, 2. * (X * Xp + Y * Yp), Xp * Xp + Yp * Yp};
    const xt_float_or_tpsa tangent[4] = {X, Xp, Y, Yp};
    const int M = (int)(source->radial_order / 2);

    // Partials of G along rho_0, rho_1, rho_2, w and T.
    xt_float_or_tpsa partial[5];
    const xt_float_or_tpsa phase_re = jump * cos(T), phase_im = -jump * sin(T);
    const xt_float_or_tpsa p_re = -Q * phase_im, p_im = Q * phase_re;
    xt_float_or_tpsa series[5][2], line_fields[5][2];
    track_rf_edge_series(moments, rho, w, M, fields ? tangent : NULL, series,
                         fields ? line_fields : NULL);
    for (int i = 0; i < 4; ++i)
        partial[i] = p_re * series[i + 1][0] - p_im * series[i + 1][1];
    partial[4] = p_re * series[0][1] + p_im * series[0][0];
    if (fields) {
        for (int i = 0; i < 5; ++i)
            fields[i] = phase_re * line_fields[i][0] - phase_im * line_fields[i][1];
        fields[5] = 0.;
    }

    // Through rho to X, Y, X', Y', then through the slopes to Px, Py, E.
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

// The face's flow over unit time, `sign` -1 for its inverse: one step of the
// three-stage Gauss-Legendre method, sixth order and symplectic, its stages'
// Hamiltonian vectors (G_Px, G_Py, -G_E, -G_X, -G_Y, G_T) found by fixed-point
// sweeps.
GPUFUN
int track_rf_edge_flow(
    xt_float_or_tpsa q[6],
    const RFSource* source,
    xt_float_or_tpsa_arg Q,
    const xt_float_or_tpsa (*moments)[RF_MODEL_JETS],
    double jump,
    double sign
) {
    const double r = sqrt(15.);
    const double A[3][3] = {{5. / 36., 2. / 9. - r / 15., 5. / 36. - r / 30.},
                            {5. / 36. + r / 24., 2. / 9., 5. / 36. - r / 24.},
                            {5. / 36. + r / 30., 2. / 9. + r / 15., 5. / 36.}};
    const double B[3] = {5. / 18., 4. / 9., 5. / 18.};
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

// Exact field moments for one face of an unchanged source.
typedef struct {
    int valid;
    xt_float_or_tpsa values[2][RF_MODEL_JETS];
} RFEdgeMoments;

// A hard RF face: the flow over unit time of its generator, to sixth order, as
// at the strongest faces a second-order flow misses the exact one by 1e-8;
// `sign` -1 applies the inverse. The spin turns with it by the Thomas-BMT
// rotation of the end's fields integrated along the tangent, at the midpoint
// state.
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
        const int orders = source->radial_order + 1;
        // The hard face uses the exact harmonic profile, even with a body table.
        track_rf_field_profile_direct(z, source, prepared->values[0], prepared->values[1], orders);
        for (int j = 0; j < orders; ++j) {
            const xt_float_or_tpsa re = prepared->values[0][j], im = prepared->values[1][j];
            switch (j % 4) {
                case 1: prepared->values[0][j] = im; prepared->values[1][j] = -re; break;
                case 2: prepared->values[0][j] = -re; prepared->values[1][j] = -im; break;
                case 3: prepared->values[0][j] = -im; prepared->values[1][j] = re; break;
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
