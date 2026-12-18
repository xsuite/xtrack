// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2026.                 //
// ######################################### //
#ifndef XTRACK_TRACK_RF_PARAXIAL_H
#define XTRACK_TRACK_RF_PARAXIAL_H

// The paraxial RF perturbation is linear in field and quadratic in offset.
// For on-axis field e, phi = (r^2/4) d_Z e and A_z = -int e dT - (r^2/4) d_T e.
// In this gauge A_perp = 0 for the RF field.
// Integrate the first two drift-frame Magnus terms by Gauss quadrature.
#include "xtrack/beam_elements/elements_src/track_rf_phase_averaged.h"

#define RF_MAGNUS_NODES 8
#define RF_MAGNUS_TERMS 31
#define RF_MAGNUS_KEY 6
#if (defined(XO_CONTEXT_CPU_SERIAL) || defined(XO_CONTEXT_CPU_OPENMP)) &&                          \
    !defined(XTRACK_TPSA_TRACK)
    #define RF_MAGNUS_CACHE
    #include <stdlib.h>
#endif

////////////////////////////////////////
// Complex arithmetic and quadrature
////////////////////////////////////////
typedef struct {
    xt_float_or_tpsa re, im;
} RFComplex;

GPUFUN
RFComplex track_rf_complex_make(xt_float_or_tpsa_arg re, xt_float_or_tpsa_arg im) {
    RFComplex out;
    out.re = re;
    out.im = im;
    return out;
}

GPUFUN
RFComplex track_rf_complex_mul(RFComplex a, RFComplex b) {
    return track_rf_complex_make(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
}

GPUFUN
RFComplex track_rf_complex_conj(RFComplex a) {
    return track_rf_complex_make(a.re, -a.im);
}

GPUFUN
void track_rf_complex_add_scaled(RFComplex* out, RFComplex a, double re, double im) {
    out->re += a.re * re - a.im * im;
    out->im += a.re * im + a.im * re;
}

// Eight-point Gauss-Legendre rule on [-1, 1]; local arrays for GPU kernels.
#define RF_MAGNUS_NODE_VALUES                                                                      \
    {-0.96028985649753623, -0.79666647741362674, -0.52553240991632899, -0.1834346424956498,        \
     0.1834346424956498,   0.52553240991632899,  0.79666647741362674,  0.96028985649753623}
#define RF_MAGNUS_WEIGHT_VALUES                                                                    \
    {0.10122853629037626, 0.22238103445337447, 0.31370664587788729, 0.36268378337836198,           \
     0.36268378337836198, 0.31370664587788729, 0.22238103445337447, 0.10122853629037626}
// Spectral integration matrix: int_{-1}^{x_i} l_j for the nodes' Lagrange basis l_j.
#define RF_MAGNUS_INTEGRAL_VALUES                                                                  \
    {{0.05061426814518813, -0.01821188661194015, 0.012561662294060948, -0.0089660312261095029,     \
      0.0061569827366535598, -0.0038353505092739047, 0.0019455153281185271,                        \
      -0.00055501665423383845},                                                                    \
     {0.10951864353510864, 0.11119051722668724, -0.027279592471563339, 0.016299417716721101,       \
      -0.010430704178294307, 0.0062795059709273379, -0.0031298698218978848,                        \
      0.00088560460868447563},                                                                     \
     {0.097175071997825762, 0.24171904999434633, 0.15685332293894364, -0.031950206723756863,       \
      0.016743465440452328, -0.0092869317242089596, 0.0044514295505697994,                         \
      -0.0012376113905010307},                                                                     \
     {0.10373104194116247, 0.21238698029669681, 0.34134226854910724, 0.18134189168918099,          \
      -0.032042082642050026, 0.01448241312244454, -0.0063956286207215406, 0.0017184731685297054},  \
     {0.099510063121846554, 0.22877666307409601, 0.29922423275544275, 0.39472586602041201,         \
      0.18134189168918099, -0.027635622671219955, 0.0099940541566776568, -0.00250250565078621},    \
     {0.10246614768087729, 0.21792960490280467, 0.32299357760209625, 0.34594031793790966,          \
      0.39463399010211885, 0.15685332293894364, -0.019338015540971864, 0.0040534642925504973},     \
     {0.10034293168169178, 0.22551090427527236, 0.30742713990695995, 0.37311448755665629,          \
      0.34638436566164088, 0.34098623834945063, 0.11119051722668724, -0.0082901072447323814},      \
     {0.1017835529446101, 0.22043551912525594, 0.31754199638716119, 0.35652680064170842,           \
      0.37164981460447149, 0.30114498358382634, 0.24059292106531462, 0.05061426814518813}}
// Omega = sum Re[e^(i n Theta) C] E^c p^-d M. The layout columns are n, c, d
// and the index of M in {1, X^2+Y^2, XU+YV, U^2+V^2}, with (U,V) = (Px,Py).
// Terms with n = 1 are linear in charge. Terms with n = 0 or 2 are quadratic.
#define RF_MAGNUS_LAYOUT_VALUES                                                                    \
    {{0, 0, 1, 1}, {0, 0, 2, 2}, {0, 0, 3, 1}, {0, 0, 3, 3}, {0, 0, 4, 2}, {0, 0, 5, 3},           \
     {0, 1, 2, 1}, {0, 1, 3, 2}, {0, 1, 4, 3}, {0, 2, 3, 1}, {0, 2, 4, 2}, {0, 2, 5, 3},           \
     {1, 0, 0, 0}, {1, 0, 0, 1}, {1, 0, 1, 2}, {1, 0, 2, 3}, {1, 1, 1, 1}, {1, 1, 2, 2},           \
     {1, 1, 3, 3}, {2, 0, 1, 1}, {2, 0, 2, 2}, {2, 0, 3, 1}, {2, 0, 3, 3}, {2, 0, 4, 2},           \
     {2, 0, 5, 3}, {2, 1, 2, 1}, {2, 1, 3, 2}, {2, 1, 4, 3}, {2, 2, 3, 1}, {2, 2, 4, 2},           \
     {2, 2, 5, 3}}

GPUFUN
int track_rf_paraxial_slot(int n, int c, int d, int monomial) {
    const int layout[RF_MAGNUS_TERMS][4] = RF_MAGNUS_LAYOUT_VALUES;
    for (int i = 0; i < RF_MAGNUS_TERMS; ++i)
        if (layout[i][0] == n && layout[i][1] == c && layout[i][2] == d && layout[i][3] == monomial)
            return i;
    return -1;
}

////////////////////////////////////////
// Step generator
////////////////////////////////////////
typedef struct {
    RFComplex term[RF_MAGNUS_TERMS];
    // Unit-charge node samples reused for spin.
    double tau[RF_MAGNUS_NODES], weight[RF_MAGNUS_NODES];
    double sample[3][RF_MAGNUS_NODES][2];
} RFMagnusStep;

// Sample the uniform body per unit charge at Z = z_mid + tau, with phase advance
// tau/beta0 from the midpoint. For c_w = a_w exp(i(tau/beta0 - nu_w Z + phi_w)),
// out holds eps = sum_w c_w, alpha1 = sum_w nu_w c_w, alpha0 = -eps.
GPUFUN
void track_rf_paraxial_samples(const RFSource* source, xt_float_or_tpsa_arg z_mid,
                               xt_float_or_tpsa_arg width, xt_float_or_tpsa tau[RF_MAGNUS_NODES],
                               RFComplex out[3][RF_MAGNUS_NODES]) {
    const double node[RF_MAGNUS_NODES] = RF_MAGNUS_NODE_VALUES;
    for (int i = 0; i < RF_MAGNUS_NODES; ++i) {
        tau[i] = node[i] * width * .5;
        for (int k = 0; k < 3; ++k) out[k][i] = track_rf_complex_make(0., 0.);
        for (int wave = 0; wave < 2; ++wave) {
            xt_float_or_tpsa amplitude = source->forward, nu = source->carrier, phase = 0.;
            if (wave) {
                amplitude = source->backward;
                nu = -source->carrier;
                phase = source->counter_phase;
            }
            const xt_float_or_tpsa angle =
                tau[i] / source->reference_beta - nu * (z_mid + tau[i]) + phase;
            const RFComplex carrier =
                track_rf_complex_make(amplitude * cos(angle), amplitude * sin(angle));
            const xt_float_or_tpsa f = 1., df = 0.;
            out[0][i].re += carrier.re * f;
            out[0][i].im += carrier.im * f;
            out[1][i] = track_rf_complex_make(out[1][i].re + carrier.re * nu * f - carrier.im * df,
                                              out[1][i].im + carrier.im * nu * f + carrier.re * df);
            out[2][i].re -= carrier.re * f;
            out[2][i].im -= carrier.im * f;
        }
    }
}

// sum_i w_i tau_i^p1 x_i Y_i, with Y the cumulative integral of tau^p2 y.
GPUFUN
RFComplex track_rf_paraxial_double(const xt_float_or_tpsa tau[RF_MAGNUS_NODES],
                                   const xt_float_or_tpsa weight[RF_MAGNUS_NODES],
                                   RFComplex cumulative[3][3][RF_MAGNUS_NODES],
                                   RFComplex samples[3][RF_MAGNUS_NODES], int p1, int x, int conj_x,
                                   int p2, int y, int conj_y) {
    RFComplex total = track_rf_complex_make(0., 0.);
    for (int i = 0; i < RF_MAGNUS_NODES; ++i) {
        RFComplex a = samples[x][i], b = cumulative[p2][y][i];
        if (conj_x) a = track_rf_complex_conj(a);
        if (conj_y) b = track_rf_complex_conj(b);
        xt_float_or_tpsa scale = weight[i];
        for (int k = 0; k < p1; ++k) scale = scale * tau[i];
        const RFComplex product = track_rf_complex_mul(a, b);
        total.re += scale * product.re;
        total.im += scale * product.im;
    }
    return total;
}

GPUFUN
void track_rf_paraxial_add(RFMagnusStep* step, int n, int c, int d, int monomial, RFComplex value,
                           double re, double im) {
    track_rf_complex_add_scaled(&step->term[track_rf_paraxial_slot(n, c, d, monomial)], value, re,
                                im);
}

GPUFUN
void track_rf_paraxial_prepare_step(const RFSource* source, xt_float_or_tpsa_arg z_mid,
                                    xt_float_or_tpsa_arg width, RFMagnusStep* step) {
    const double node_weight[RF_MAGNUS_NODES] = RF_MAGNUS_WEIGHT_VALUES;
    const double integral[RF_MAGNUS_NODES][RF_MAGNUS_NODES] = RF_MAGNUS_INTEGRAL_VALUES;
    xt_float_or_tpsa tau[RF_MAGNUS_NODES], weight[RF_MAGNUS_NODES];
    RFComplex samples[3][RF_MAGNUS_NODES];
    RFComplex cumulative[3][3][RF_MAGNUS_NODES];
    track_rf_paraxial_samples(source, z_mid, width, tau, samples);
    const xt_float_or_tpsa half_width = width * .5;
    for (int i = 0; i < RF_MAGNUS_NODES; ++i) {
        weight[i] = node_weight[i] * half_width;
        step->tau[i] = xt_float_or_tpsa_const_part(tau[i]);
        step->weight[i] = xt_float_or_tpsa_const_part(weight[i]);
        for (int k = 0; k < 3; ++k) {
            step->sample[k][i][0] = xt_float_or_tpsa_const_part(samples[k][i].re);
            step->sample[k][i][1] = xt_float_or_tpsa_const_part(samples[k][i].im);
        }
    }
    // Integrate tau^p times each wave coefficient up to each outer Gauss node.
    // This gives the ordered bracket with outer tau1 and inner tau2 < tau1.
    for (int p = 0; p < 3; ++p)
        for (int k = 0; k < 3; ++k)
            for (int i = 0; i < RF_MAGNUS_NODES; ++i) {
                RFComplex sum = track_rf_complex_make(0., 0.);
                for (int j = 0; j < RF_MAGNUS_NODES; ++j) {
                    xt_float_or_tpsa scale = half_width * integral[i][j];
                    for (int m = 0; m < p; ++m) scale = scale * tau[j];
                    sum.re += scale * samples[k][j].re;
                    sum.im += scale * samples[k][j].im;
                }
                cumulative[p][k][i] = sum;
            }
    for (int i = 0; i < RF_MAGNUS_TERMS; ++i) step->term[i] = track_rf_complex_make(0., 0.);
    // First Magnus term: integrate a [1 + r^2 (nu E/p - 1)/4] sin(Theta - nu Z + phi_w)
    // for each wave. The drift R(tau) = R_mid + tau P_perp/p gives the three monomials.
    for (int p = 0; p < 3; ++p) {
        RFComplex moment[3];
        for (int k = 0; k < 3; ++k) {
            moment[k] = track_rf_complex_make(0., 0.);
            for (int i = 0; i < RF_MAGNUS_NODES; ++i) {
                xt_float_or_tpsa scale = weight[i];
                for (int m = 0; m < p; ++m) scale = scale * tau[i];
                moment[k].re += scale * samples[k][i].re;
                moment[k].im += scale * samples[k][i].im;
            }
        }
        if (p == 0) track_rf_paraxial_add(step, 1, 0, 0, 0, moment[0], 0., -1.);
        const double scale = p == 1 ? .5 : .25;
        track_rf_paraxial_add(step, 1, 1, 1 + p, 1 + p, moment[1], 0., -scale);
        track_rf_paraxial_add(step, 1, 0, p, 1 + p, moment[2], 0., -scale);
    }
    // Transverse Poisson bracket: (tau2 - tau1) R(tau1) . R(tau2)/(16 p)
    // times Re[b1 conj(b2) - exp(2i Theta) b1 b2], with b = (E/p) alpha1 + alpha0.
    // Expand the geometric factor into separable powers of tau1 and tau2.
    const int split[3][2][2] = {{{0, 1}, {1, 0}}, {{0, 2}, {2, 0}}, {{1, 2}, {2, 1}}};
    for (int m = 0; m < 3; ++m)
        for (int x = 0; x < 2; ++x)
            for (int y = 0; y < 2; ++y) {
                const int kx = x ? 1 : 2, ky = y ? 1 : 2;
                RFComplex conj_part = track_rf_complex_make(0., 0.),
                          plain = track_rf_complex_make(0., 0.);
                for (int s = 0; s < 2; ++s) {
                    const double sign = s ? -1. : 1.;
                    track_rf_complex_add_scaled(
                        &conj_part,
                        track_rf_paraxial_double(tau, weight, cumulative, samples, split[m][s][0],
                                                 kx, 0, split[m][s][1], ky, 1),
                        sign, 0.);
                    track_rf_complex_add_scaled(
                        &plain,
                        track_rf_paraxial_double(tau, weight, cumulative, samples, split[m][s][0],
                                                 kx, 0, split[m][s][1], ky, 0),
                        sign, 0.);
                }
                track_rf_paraxial_add(step, 0, x + y, x + y + 1 + m, 1 + m, conj_part, 1. / 16.,
                                      0.);
                track_rf_paraxial_add(step, 2, x + y, x + y + 1 + m, 1 + m, plain, -1. / 16., 0.);
            }
    // Mixed axial and transverse Hamiltonians in the (-T, E) bracket.
    // Columns encode each dE H_perp term: monomial index, prefactor,
    // powers of E, 1/p and tau, and field selector (1 for alpha1, 0 for alpha0).
    const double pieces[7][6] = {{1, -.25, 0, 3, 0, 1}, {2, -.5, 0, 4, 1, 1},  {2, -.5, 2, 4, 1, 1},
                                 {2, -.5, 1, 3, 1, 0},  {3, -.25, 0, 5, 2, 1}, {3, -.5, 2, 5, 2, 1},
                                 {3, -.5, 1, 4, 2, 0}};
    for (int j = 0; j < 7; ++j) {
        const int monomial = (int)pieces[j][0], c = (int)pieces[j][2], d = (int)pieces[j][3];
        const int t = (int)pieces[j][4], z = pieces[j][5] > .5 ? 1 : 2;
        const double scale = pieces[j][1] / 4.;
        RFComplex plain = track_rf_complex_make(0., 0.), conj_part = track_rf_complex_make(0., 0.);
        track_rf_complex_add_scaled(
            &plain, track_rf_paraxial_double(tau, weight, cumulative, samples, 0, 0, 0, t, z, 0),
            -1., 0.);
        track_rf_complex_add_scaled(
            &plain, track_rf_paraxial_double(tau, weight, cumulative, samples, t, z, 0, 0, 0, 0),
            1., 0.);
        track_rf_complex_add_scaled(
            &conj_part,
            track_rf_paraxial_double(tau, weight, cumulative, samples, 0, 0, 1, t, z, 0), -1., 0.);
        track_rf_complex_add_scaled(
            &conj_part,
            track_rf_paraxial_double(tau, weight, cumulative, samples, t, z, 0, 0, 0, 1), 1., 0.);
        track_rf_paraxial_add(step, 2, c, d, monomial, plain, 0., -scale);
        track_rf_paraxial_add(step, 0, c, d, monomial, conj_part, 0., -scale);
    }
}

// Integrating the scalar potential at an RF envelope jump gives the generator
// (r^2/4)(E/p) Re{e^{i Theta} sum_w a_w jump e^{i(phi_w - nu_w Z)}} per unit charge.
GPUFUN
RFComplex track_rf_paraxial_edge_amplitude(const RFSource* source, xt_float_or_tpsa_arg z,
                                           xt_float_or_tpsa_arg jump) {
    const xt_float_or_tpsa forward = -source->carrier * z;
    const xt_float_or_tpsa backward = source->carrier * z + source->counter_phase;
    return track_rf_complex_make(
        jump * (source->forward * cos(forward) + source->backward * cos(backward)),
        jump * (source->forward * sin(forward) + source->backward * sin(backward)));
}

////////////////////////////////////////
// Flow
////////////////////////////////////////
// Gradient of Omega with respect to (X, Y, T, U, V, E).
GPUFUN
int track_rf_paraxial_gradient(const RFComplex* term, xt_float_or_tpsa_arg Q,
                               const xt_float_or_tpsa q[6], xt_float_or_tpsa_arg clock_origin,
                               xt_float_or_tpsa out[6]) {
    const int layout[RF_MAGNUS_TERMS][4] = RF_MAGNUS_LAYOUT_VALUES;
    const xt_float_or_tpsa X = q[0], Y = q[1], T = q[2] + clock_origin, U = q[3], V = q[4], E = q[5];
    if (!(xt_float_or_tpsa_const_part(E) > 1.)) return RF_MODEL_DOMAIN;
    const xt_float_or_tpsa p = sqrt((E - 1.) * (E + 1.)), inverse = 1. / p;
    xt_float_or_tpsa power_e[3], power_p[8];
    power_e[0] = 1.;
    power_e[1] = E;
    power_e[2] = E * E;
    power_p[0] = 1.;
    for (int i = 1; i < 8; ++i) power_p[i] = power_p[i - 1] * inverse;
    const xt_float_or_tpsa c1 = cos(T), s1 = sin(T), c2 = c1 * c1 - s1 * s1, s2 = 2. * s1 * c1;
    const xt_float_or_tpsa value[4] = {1., X * X + Y * Y, X * U + Y * V, U * U + V * V};

    // Each transverse term multiplies one of the quadratic monomials above.
    xt_float_or_tpsa weight[4] = {0., 0., 0., 0.};
    xt_float_or_tpsa clock_derivative = 0., energy_derivative = 0.;
    for (int i = 0; i < RF_MAGNUS_TERMS; ++i) {
        const int n = layout[i][0], c = layout[i][1];
        const int d = layout[i][2], monomial = layout[i][3];
        xt_float_or_tpsa charge = Q;
        if (n != 1) charge = Q * Q;
        xt_float_or_tpsa cn = 1., sn = 0.;
        if (n == 1) {
            cn = c1;
            sn = s1;
        }
        if (n == 2) {
            cn = c2;
            sn = s2;
        }
        const xt_float_or_tpsa phase = charge * (term[i].re * cn - term[i].im * sn);
        const xt_float_or_tpsa phase_t = -(double)n * charge * (term[i].re * sn + term[i].im * cn);
        const xt_float_or_tpsa F = power_e[c] * power_p[d];
        xt_float_or_tpsa dF = -(double)d * power_e[c] * E * power_p[d + 2];
        if (c == 1) dF += power_p[d];
        if (c == 2) dF += 2. * E * power_p[d];
        weight[monomial] += phase * F;
        clock_derivative += phase_t * F * value[monomial];
        energy_derivative += phase * dF * value[monomial];
    }
    out[0] = 2. * X * weight[1] + U * weight[2];
    out[1] = 2. * Y * weight[1] + V * weight[2];
    out[2] = clock_derivative;
    out[3] = X * weight[2] + 2. * U * weight[3];
    out[4] = Y * weight[2] + 2. * V * weight[3];
    out[5] = energy_derivative;
    return RF_MODEL_OK;
}

// Implicit midpoint flow of Omega in pairs (X,U), (Y,V), (-T,E).
GPUFUN
int track_rf_paraxial_flow(xt_float_or_tpsa q[6], const RFComplex* term,
                           xt_float_or_tpsa_arg Q, double sign, int freeze_energy,
                           int freeze_zeta, xt_float_or_tpsa_arg clock_origin) {
    xt_float_or_tpsa next[6], mid[6], g[6];
    for (int j = 0; j < 6; ++j) next[j] = q[j];
    int converged = 0;
    for (int iteration = 0; iteration < RF_PHASE_AVERAGED_MIDPOINT_ITERATIONS; ++iteration) {
        for (int j = 0; j < 6; ++j) mid[j] = (q[j] + next[j]) * .5;
        const int status = track_rf_paraxial_gradient(term, Q, mid, clock_origin, g);
        if (status != RF_MODEL_OK) return status;
        xt_float_or_tpsa candidate[6];
        candidate[0] = q[0] + sign * g[3];
        candidate[1] = q[1] + sign * g[4];
        candidate[2] = q[2];
        candidate[5] = q[5];
        if (!freeze_zeta) candidate[2] = q[2] - sign * g[5];
        candidate[3] = q[3] - sign * g[0];
        candidate[4] = q[4] - sign * g[1];
        if (!freeze_energy) candidate[5] = q[5] + sign * g[2];
        double change = 0.;
        for (int j = 0; j < 6; ++j)
            change = fmax(change, track_rf_residual(candidate[j] - next[j], candidate[j],
                                      1. + fabs(xt_float_or_tpsa_const_part(q[j]))));
        for (int j = 0; j < 6; ++j) next[j] = candidate[j];
        if (change <= RF_PHASE_AVERAGED_MIDPOINT_TOLERANCE) {
            converged = 1;
            break;
        }
    }
    if (!converged) return RF_MODEL_ITERATIONS;
    if (!(xt_float_or_tpsa_const_part(next[5]) > 1.)) return RF_MODEL_DOMAIN;
    for (int j = 0; j < 6; ++j) q[j] = next[j];
    return RF_MODEL_OK;
}

GPUFUN
int track_rf_paraxial_edge(xt_float_or_tpsa q[6], const RFSource* source, xt_float_or_tpsa_arg Q,
                           xt_float_or_tpsa_arg z, xt_float_or_tpsa_arg jump, double sign,
                           const RFEffects* effects) {
    if (xt_float_or_tpsa_is_zero(jump)) return RF_MODEL_OK;
    RFComplex term[RF_MAGNUS_TERMS];
    for (int i = 0; i < RF_MAGNUS_TERMS; ++i) term[i] = track_rf_complex_make(0., 0.);
    const RFComplex amplitude = track_rf_paraxial_edge_amplitude(source, z, jump);
    term[track_rf_paraxial_slot(1, 1, 1, 1)] =
        track_rf_complex_make(.25 * amplitude.re, .25 * amplitude.im);
    double before[6];
    for (int j = 0; j < 6; ++j) before[j] = xt_float_or_tpsa_const_part(q[j]);
    const int status =
        track_rf_paraxial_flow(q, term, Q, sign, source->freeze_energy,
                               source->freeze_zeta, source->clock_origin);
    if (status != RF_MODEL_OK || !effects || !effects->spin) return status;
    // At the face midpoint the radial electric impulse rotates spin by
    // rho (Y, -X, (X uy - Y ux)/p), with p = beta E and kinetic momenta ux, uy.
    // rho = c_E Re[C exp(i Theta)]/2, with the charge and flow sign in C.
    double mid[6];
    for (int j = 0; j < 6; ++j) mid[j] = (before[j] + xt_float_or_tpsa_const_part(q[j])) * .5;
    mid[2] += xt_float_or_tpsa_const_part(source->clock_origin);
    // Subtract Q A_perp in the symmetric solenoid gauge before applying BMT.
    const double gauge = .5 * xt_float_or_tpsa_const_part(
        Q * source->magnetic_scale * source->ks / source->k);
    const double ux = mid[3] + gauge * mid[1], uy = mid[4] - gauge * mid[0];
    const double E = mid[5], beta = sqrt(E * E - 1.) / E, c_E = effects->anomaly + 1. / (E + 1.);
    const double rho = sign * xt_float_or_tpsa_const_part(Q) * c_E * .5 *
                       (xt_float_or_tpsa_const_part(amplitude.re) * cos(mid[2]) -
                        xt_float_or_tpsa_const_part(amplitude.im) * sin(mid[2]));
    track_rf_spin_energy(effects, ux, uy, before[5],
                         xt_float_or_tpsa_const_part(q[5]) - before[5],
                         mid[1] * rho, -mid[0] * rho,
                         (mid[0] * uy - mid[1] * ux) / E * rho / beta);
    return RF_MODEL_OK;
}

////////////////////////////////////////
// Spin
////////////////////////////////////////
// Integrate Thomas-BMT, dS/dZ = w x S, along the midpoint drift.
// The second Magnus term includes the spin-orbit bracket and the commutator
// of successive spin rotations.
GPUFUN
void track_rf_paraxial_spin_step(const RFEffects* effects, const RFMagnusStep* step, double Q,
                                 double sign, const double m[6]) {
    const double node[RF_MAGNUS_NODES] = RF_MAGNUS_NODE_VALUES;
    const double integral[RF_MAGNUS_NODES][RF_MAGNUS_NODES] = RF_MAGNUS_INTEGRAL_VALUES;
    if (!effects || !effects->spin) return;
    const double X = m[0], Y = m[1], U = m[3], V = m[4], E = m[5];
    const double p = sqrt(E * E - 1.), beta = p / E, a = effects->anomaly;
    const double c_B = a + 1. / E, c_E = a + 1. / (E + 1.), dc_B = -1. / (E * E),
                 dc_E = -1. / ((E + 1.) * (E + 1.));
    const double dbeta = 1. / (p * E * E), c_A = a * E / (E + 1.), dc_A = a / ((E + 1.) * (E + 1.));
    const double axial = c_E / p, axial_E = dc_E / p - c_E * E / (p * p * p);
    const double cT = cos(m[2]), sT = sin(m[2]), ang = (X * V - Y * U) / E;
    double w[3][RF_MAGNUS_NODES], gw[3][6][RF_MAGNUS_NODES], rate[6][RF_MAGNUS_NODES];
    for (int i = 0; i < RF_MAGNUS_NODES; ++i) {
        const double tau = step->tau[i];
        double e_re[3], e_im[3];
        for (int k = 0; k < 3; ++k) {
            const double re = Q * step->sample[k][i][0], im = Q * step->sample[k][i][1];
            e_re[k] = re * cT - im * sT;
            e_im[k] = re * sT + im * cT;
        }
        // The radial BMT coefficient is rho = Im[exp(i Theta)
        //     * (c_B alpha0/(2 beta) + c_E alpha1/2)] for charge-weighted phasors.
        const double core_re = c_B * e_re[2] / (2. * beta) + c_E * e_re[1] * .5;
        const double core_im = c_B * e_im[2] / (2. * beta) + c_E * e_im[1] * .5;
        const double dcore_im =
            (dc_B / (2. * beta) - c_B * dbeta / (2. * beta * beta)) * e_im[2] + dc_E * e_im[1] * .5;
        const double rho = core_im, rho_T = core_re, rho_E = dcore_im;
        const double e = e_re[0], e_T = -e_im[0];
        // The axial precession coefficient is Im[exp(i Theta)
        //     * (c_E alpha1/(2 beta) - c_A eps/2)], with c_A = a gamma/(gamma+1).
        const double lz_im = -c_A * .5 * e_im[0] + c_E / (2. * beta) * e_im[1];
        const double lz_re = -c_A * .5 * e_re[0] + c_E / (2. * beta) * e_re[1];
        const double lz_E = -dc_A * .5 * e_im[0] +
                            (dc_E / (2. * beta) - c_E * dbeta / (2. * beta * beta)) * e_im[1];
        // Transverse precession combines the radial fields and E_z.
        // Axial precession is proportional to the drift's transverse angular momentum.
        const double x = X + tau * U / p, y = Y + tau * V / p;
        w[0][i] = y * rho + V * axial * e;
        w[1][i] = -x * rho - U * axial * e;
        w[2][i] = ang * lz_im;
        const double row0[6] = {0.,
                                rho,
                                y * rho_T + V * axial * e_T,
                                0.,
                                tau / p * rho + axial * e,
                                y * rho_E - tau * V * E / (p * p * p) * rho + V * axial_E * e};
        const double row1[6] = {-rho,
                                0.,
                                -x * rho_T - U * axial * e_T,
                                -tau / p * rho - axial * e,
                                0.,
                                -x * rho_E + tau * U * E / (p * p * p) * rho - U * axial_E * e};
        const double row2[6] = {V / E * lz_im,  -U / E * lz_im, ang * lz_re,
                                -Y / E * lz_im, X / E * lz_im,  -ang / E * lz_im + ang * lz_E};
        for (int j = 0; j < 6; ++j) {
            gw[0][j][i] = row0[j];
            gw[1][j][i] = row1[j];
            gw[2][j][i] = row2[j];
        }
        // J grad H_I at the node.
        const double b_re = E / p * e_re[1] + e_re[2], b_im = E / p * e_im[1] + e_im[2];
        const double R = x * x + y * y, imb = .25 * b_im;
        const double H_X = 2. * x * imb, H_Y = 2. * y * imb, H_U = H_X * tau / p,
                     H_V = H_Y * tau / p;
        const double H_T = e_re[0] + .25 * b_re * R;
        const double H_E = .25 * (-e_im[1] / (p * p * p) * R -
                                  b_im * 2. * tau * E * (x * U + y * V) / (p * p * p));
        rate[0][i] = H_U;
        rate[1][i] = H_V;
        rate[2][i] = -H_E;
        rate[3][i] = -H_X;
        rate[4][i] = -H_Y;
        rate[5][i] = H_T;
    }
    const double half_width =
        (step->tau[RF_MAGNUS_NODES - 1] - step->tau[0]) / (node[RF_MAGNUS_NODES - 1] - node[0]);
    double theta[3] = {0., 0., 0.};
    for (int i = 0; i < RF_MAGNUS_NODES; ++i) {
        double cum_rate[6] = {0., 0., 0., 0., 0., 0.}, cum_gw[3][6];
        double cum_wx = 0., cum_wy = 0.;
        for (int a3 = 0; a3 < 3; ++a3)
            for (int j = 0; j < 6; ++j) cum_gw[a3][j] = 0.;
        for (int l = 0; l < RF_MAGNUS_NODES; ++l) {
            const double s = integral[i][l] * half_width;
            cum_wx += s * w[0][l];
            cum_wy += s * w[1][l];
            for (int j = 0; j < 6; ++j) {
                cum_rate[j] += s * rate[j][l];
                for (int a3 = 0; a3 < 3; ++a3) cum_gw[a3][j] += s * gw[a3][j][l];
            }
        }
        // Spin-orbit bracket: grad w(1) J grad H(2) - grad w(2) J grad H(1).
        // The inner integrals run up to node 1, with factor 1/2 in the Magnus term.
        for (int a3 = 0; a3 < 3; ++a3) {
            double second = 0.;
            for (int j = 0; j < 6; ++j)
                second += gw[a3][j][i] * cum_rate[j] - cum_gw[a3][j] * rate[j][i];
            theta[a3] += step->weight[i] * (w[a3][i] + .5 * second);
        }
        // Axial spin commutator w x int(w), retained through quadratic order.
        theta[2] += .5 * step->weight[i] * (w[0][i] * cum_wy - w[1][i] * cum_wx);
    }
    track_rf_spin_rotate(effects->spin, sign * theta[0], sign * theta[1], sign * theta[2]);
}

////////////////////////////////////////
// Interval
////////////////////////////////////////
// Per-call, per-thread cache sized to the mesh on the CPU heap.
typedef struct {
    int valid;
    int64_t cells, capacity;
    double key[RF_MAGNUS_KEY];
    RFMagnusStep* step;
} RFMagnusCache;

GPUFUN
void track_rf_magnus_cache_init(RFMagnusCache* cache) {
    cache->valid = 0;
    cache->cells = 0;
    cache->capacity = 0;
    cache->step = NULL;
}

GPUFUN
void track_rf_magnus_cache_free(RFMagnusCache* cache) {
#ifdef RF_MAGNUS_CACHE
    free(cache->step);
#endif
    track_rf_magnus_cache_init(cache);
}

// The cached steps depend on the field and the reference's speed.
GPUFUN
void track_rf_paraxial_key(const RFSource* source, double key[RF_MAGNUS_KEY]) {
    key[0] = xt_float_or_tpsa_const_part(source->forward);
    key[1] = xt_float_or_tpsa_const_part(source->backward);
    key[2] = xt_float_or_tpsa_const_part(source->carrier);
    key[3] = xt_float_or_tpsa_const_part(source->counter_phase);
    key[4] = xt_float_or_tpsa_const_part(source->k);
    key[5] = source->reference_beta;
}

// Compose symmetric cells; the reference-only generators are cached on CPU.
// Apply the Magnus generator by midpoint flow between two static half maps.
GPUFUN
int track_rf_paraxial_body(xt_float_or_tpsa q[6], xt_float_or_tpsa_arg z_start,
                           xt_float_or_tpsa_arg z_end, int64_t cells, int64_t integrator,
                           int reverse, int first_face, int last_face,
                           xt_float_or_tpsa_arg reference_momentum,
                           xt_float_or_tpsa_arg Q, const RFSource* source, const RFEffects* effects,
                           RFMagnusCache* cache) {
    RFAveragedMagnet field;
    field.solenoid = Q * source->magnetic_scale * source->ks;
    field.gradient = 0.;
    if (source->order >= 1 && xt_float_or_tpsa_is_zero(field.solenoid))
        field.gradient = Q * source->magnetic_scale * track_rf_magnet_coefficient(source, 1, 0)
                         / source->length;
    field.reference_momentum = reference_momentum;
    const int quadrupole_body = !xt_float_or_tpsa_is_zero(field.gradient);
    const xt_float_or_tpsa z_left = reverse ? z_end : z_start;
    const xt_float_or_tpsa z_right = reverse ? z_start : z_end;
    const double sign = reverse ? -1. : 1.;
    const double Q_spin = xt_float_or_tpsa_const_part(Q);
    double weights[RF_MODEL_COMPOSITION_MAX];
    const int levels = integrator == RF_INTEGRATOR_YOSHIDA4   ? 1
                       : integrator == RF_INTEGRATOR_YOSHIDA6 ? 2
                       : integrator == RF_INTEGRATOR_YOSHIDA8 ? 3
                                                              : 0;
    const int substeps = track_rf_composition(1, levels, weights);
    int cached = 0;
#ifdef RF_MAGNUS_CACHE
    // This cache stores one generator per outer cell. Only the map with a
    // single substep per cell uses these entries.
    const int cacheable = cache && substeps == 1 && cells > 0
                          && (uint64_t)cells <= SIZE_MAX / sizeof(RFMagnusStep);
    if (cacheable && cells > cache->capacity) {
        RFMagnusStep* grown = (RFMagnusStep*)realloc(
            cache->step, (size_t)cells * sizeof(RFMagnusStep));
        if (grown) {
            cache->step = grown;
            cache->capacity = cells;
        }
        cache->valid = 0;
    }
    if (cacheable && cells <= cache->capacity) {
        double key[RF_MAGNUS_KEY];
        track_rf_paraxial_key(source, key);
        int same = cache->valid && cache->cells == cells;
        for (int i = 0; i < RF_MAGNUS_KEY && same; ++i) same = key[i] == cache->key[i];
        if (!same) {
            for (int64_t j = 0; j < cells; ++j) {
                xt_float_or_tpsa start, end;
                track_rf_cell_ends(j, cells, z_left, z_right, &start, &end);
                track_rf_paraxial_prepare_step(source, (start + end) * .5, end - start,
                                               &cache->step[j]);
            }
            cache->valid = 1;
            cache->cells = cells;
            for (int i = 0; i < RF_MAGNUS_KEY; ++i) cache->key[i] = key[i];
        }
        cached = 1;
    }
#else
    (void)cache;
#endif
    int status = RF_MODEL_OK;
    if (first_face)
        status = track_rf_paraxial_edge(q, source, Q, z_start, reverse ? -1. : 1., sign, effects);
    else
        track_rf_reduced_open_energy(q, z_start, Q, source, 1);
    for (int64_t n = 0; n < cells && status == RF_MODEL_OK; ++n) {
        const int64_t j = reverse ? cells - 1 - n : n;
        xt_float_or_tpsa start, end;
        track_rf_cell_ends(j, cells, z_left, z_right, &start, &end);
        double* mean = NULL;
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
        const double start_xy[2] = {q[0], q[1]};
        double mean_loss[5] = {0., 0., 0., 0., 0.};
        if (effects && effects->radiation_flag > 0 && !reverse) mean = mean_loss;
#endif
        // Negative composition weights apply the inverse on the same interval.
        xt_float_or_tpsa position = reverse ? end : start;
        for (int m = 0; m < substeps && status == RF_MODEL_OK; ++m) {
            const double w = weights[m];
            const xt_float_or_tpsa sub_start = position;
            position += w * sign * (end - start);
            const xt_float_or_tpsa width = fabs(w) * (end - start);
            const double sub_sign = w > 0 ? sign : -sign;
            const xt_float_or_tpsa half_step = .5 * sub_sign * width;
            RFMagnusStep local_step;
            const RFMagnusStep* step = &local_step;
#ifdef RF_MAGNUS_CACHE
            if (cached) step = &cache->step[j];
#endif
            if (!cached)
                track_rf_paraxial_prepare_step(source, (sub_start + position) * .5, width, &local_step);
            status = track_rf_phase_averaged_magnet_body(q, half_step, source, &field, effects);
            if (status == RF_MODEL_OK)
                track_rf_magnet_multipole_kick(q[0] / source->k, q[1] / source->k, &q[3], &q[4],
                                               source, Q, half_step / source->k, quadrupole_body,
                                               effects, xt_float_or_tpsa_const_part(q[5]));
            double before[6], mid[6];
            for (int i = 0; i < 6; ++i) before[i] = xt_float_or_tpsa_const_part(q[i]);
            if (status == RF_MODEL_OK)
                status = track_rf_paraxial_flow(q, step->term, Q, sub_sign, source->freeze_energy,
                                                source->freeze_zeta, source->clock_origin);
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
            if (status == RF_MODEL_OK && mean) {
                for (int i = 0; i < 6; ++i) mid[i] = (before[i] + q[i]) * .5;
                status = track_rf_radiation_interval(effects, source, Q_spin, mid,
                    (sub_start + position) * .5, field.solenoid,
                    sub_sign * width / source->k, mean);
            }
#endif
            if (status == RF_MODEL_OK && effects && effects->spin) {
                // Thomas-BMT takes kinetic momenta and the full RF phase.
                for (int i = 0; i < 6; ++i)
                    mid[i] = (before[i] + xt_float_or_tpsa_const_part(q[i])) * .5;
                const double solenoid = xt_float_or_tpsa_const_part(field.solenoid);
                mid[3] += .5 * solenoid * mid[1] / xt_float_or_tpsa_const_part(source->k);
                mid[4] -= .5 * solenoid * mid[0] / xt_float_or_tpsa_const_part(source->k);
                mid[2] += xt_float_or_tpsa_const_part(source->clock_origin);
                track_rf_paraxial_spin_step(effects, step, Q_spin, sub_sign, mid);
            }
            if (status == RF_MODEL_OK)
                track_rf_magnet_multipole_kick(q[0] / source->k, q[1] / source->k, &q[3], &q[4],
                                               source, Q, half_step / source->k, quadrupole_body,
                                               effects, xt_float_or_tpsa_const_part(q[5]));
            if (status == RF_MODEL_OK)
                status = track_rf_phase_averaged_magnet_body(q, half_step, source, &field, effects);
        }
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
        if (status == RF_MODEL_OK && !reverse)
            status = track_rf_radiate_state(effects, q, q, start_xy, source->k, field.solenoid,
                                            source, mean);
#endif
    }
    if (status == RF_MODEL_OK && last_face)
        status = track_rf_paraxial_edge(q, source, Q, z_end, reverse ? 1. : -1., sign, effects);
    else if (status == RF_MODEL_OK)
        track_rf_reduced_open_energy(q, z_end, Q, source, 0);
    return status;
}

#endif
