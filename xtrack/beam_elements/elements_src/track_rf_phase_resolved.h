// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2026.                 //
// ######################################### //
#ifndef XTRACK_TRACK_RF_PHASE_RESOLVED_H
#define XTRACK_TRACK_RF_PHASE_RESOLVED_H

// The phase-resolved model: the full Hamiltonian of the RF field, integrated in
// Gauss-Legendre cells (fourth or sixth order, symplectic) or compositions of
// fourth-order cells, with hard RF faces and the spin turned along.
#include "xtrack/beam_elements/elements_src/integrator_gauss.h"
#include "xtrack/beam_elements/elements_src/track_rf_field.h"
#include "xtrack/beam_elements/elements_src/track_rf_radiation.h"

// Triple-jump compositions of a symmetric step of order 2 first_level: each
// level l up to last_level replaces every substep by three, with
// w = 1 / (2 - 2^(1 / (2 l + 1))) outside and 1 - 2w inside, raising the order
// by 2. Returns the number of substeps; a negative weight is a step backwards.
#define RF_MODEL_COMPOSITION_MAX 27
GPUFUN
int track_rf_composition(int first_level, int last_level,
                         double weights[RF_MODEL_COMPOSITION_MAX]) {
    int count = 1;
    weights[0] = 1.;
    for (int level = first_level; level <= last_level && 3 * count <= RF_MODEL_COMPOSITION_MAX;
         ++level) {
        const double outer = 1. / (2. - pow(2., 1. / (2. * level + 1.)));
        const double inner = 1. - 2. * outer;
        for (int i = 0; i < count; ++i) {
            weights[count + i] = inner * weights[i];
            weights[2 * count + i] = outer * weights[i];
            weights[i] *= outer;
        }
        count *= 3;
    }
    return count;
}

// Collocation solve of one Gauss cell.
#define RF_PHASE_RESOLVED_GAUSS_ITERATIONS 80
#define RF_PHASE_RESOLVED_GAUSS_TOLERANCE 2e-13

// Per-call, per-thread cache of the fixed spatial nodes of a harmonic field.
// The source owner invalidates it on recalibration; the mesh is keyed here.
typedef struct {
    RFFieldPolynomials* values;
    size_t capacity, ready_steps;   // polynomials allocated, substeps filled
    int64_t cells;
    int stages, substeps, enabled;
    double z, h;
} RFGaussCache;

// Hamilton's equations for H = -Q A_z - sqrt((E - Q phi)^2 - 1 - |P - Q A_perp|^2),
// with z the independent variable.
GPUFUN
int track_rf_phase_resolved_flow(
    const xt_float_or_tpsa q[6],
    const RFFieldPolynomials* polynomials,
    xt_float_or_tpsa_arg Q,
    const RFSource* source,
    xt_float_or_tpsa flow[6]
) {
    if (!track_rf_vector_finite(q, 6)) return RF_MODEL_NONFINITE;
    RFPotential potential;
    track_rf_field_potential_from_polynomials(q, source, polynomials, &potential);
    track_rf_magnet_potential(q, source, &potential);
    if (!track_rf_vector_finite(potential.a, 4)) return RF_MODEL_NONFINITE;

    const xt_float_or_tpsa energy = q[5] - Q * potential.a[3];
    const xt_float_or_tpsa px = q[3] - Q * potential.a[0];
    const xt_float_or_tpsa py = q[4] - Q * potential.a[1];
    const xt_float_or_tpsa square = (energy - 1.) * (energy + 1.) - px * px - py * py;
    if (xt_float_or_tpsa_const_part(energy) <= 1. || xt_float_or_tpsa_const_part(square) <= 0.)
        return RF_MODEL_DOMAIN;
    const xt_float_or_tpsa denominator = sqrt(square);
    flow[0] = px / denominator;
    flow[1] = py / denominator;
    flow[2] = energy / denominator;
    for (int coordinate = 0; coordinate < 3; ++coordinate) {
        const xt_float_or_tpsa derivative =
            Q * (potential.d[2][coordinate] + flow[0] * potential.d[0][coordinate]
                 + flow[1] * potential.d[1][coordinate] - flow[2] * potential.d[3][coordinate]);
        flow[coordinate + 3] = (coordinate == 2 ? -1. : 1.) * derivative;
    }

    if (source->freeze_energy) flow[5] = 0.;
    if (source->freeze_zeta) flow[2] = 1. / source->reference_beta;
    if (source->freeze_x) flow[0] = 0.;
    if (source->freeze_px) flow[3] = 0.;
    if (source->freeze_y) flow[1] = 0.;
    if (source->freeze_py) flow[4] = 0.;
    return track_rf_vector_finite(flow, 6) ? RF_MODEL_OK : RF_MODEL_NONFINITE;
}

// One Gauss cell of length h along Z (negative steps backwards). The stages are
// solved as increments about q, so the residual does not subtract the large
// energy and clock; under TPSA every Taylor coefficient must converge.
// `stages_out`, if given, receives the accepted stage states for the spin.
// The orbit and stage outputs are written only on success. The checked flow
// at the endpoint supplies the next cell's initial predictor.
GPUFUN
int track_rf_phase_resolved_gauss(
    const xt_float_or_tpsa q[6],
    xt_float_or_tpsa_arg h,
    xt_float_or_tpsa_arg Q,
    const RFSource* source,
    const RFFieldPolynomials* nodes,  // stage polynomials followed by the endpoint
    const GaussLegendreRule* rule,
    xt_float_or_tpsa endpoint_flow[6],
    xt_float_or_tpsa output[6],
    xt_float_or_tpsa* stages_out
) {
    const int n = rule->stages;
    xt_float_or_tpsa state[6], stages[GAUSS_LEGENDRE_MAX_STAGES][6],
                     values[GAUSS_LEGENDRE_MAX_STAGES][6], proposed[GAUSS_LEGENDRE_MAX_STAGES][6];
    int status;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < 6; ++j) stages[i][j] = rule->c[i] * h * endpoint_flow[j];

    for (int iteration = 0; iteration < RF_PHASE_RESOLVED_GAUSS_ITERATIONS; ++iteration) {
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < 6; ++j) state[j] = q[j] + stages[i][j];
            status = track_rf_phase_resolved_flow(state, &nodes[i], Q, source, values[i]);
            if (status != RF_MODEL_OK) return status;
        }
        double change = 0.;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < 6; ++j) {
                xt_float_or_tpsa sum = rule->a[i][0] * values[0][j] + rule->a[i][1] * values[1][j];
                if (n == 3) sum += rule->a[i][2] * values[2][j];
                proposed[i][j] = h * sum;
                change = fmax(change, track_rf_residual(proposed[i][j] - stages[i][j],
                                                       proposed[i][j], 1.));
                stages[i][j] = proposed[i][j];
            }
        if (change >= RF_PHASE_RESOLVED_GAUSS_TOLERANCE) continue;

        // Converged: check the residual at the final stages.
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < 6; ++j) state[j] = q[j] + stages[i][j];
            status = track_rf_phase_resolved_flow(state, &nodes[i], Q, source, values[i]);
            if (status != RF_MODEL_OK) return status;
        }
        double residual = 0.;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < 6; ++j) {
                xt_float_or_tpsa sum = rule->a[i][0] * values[0][j] + rule->a[i][1] * values[1][j];
                if (n == 3) sum += rule->a[i][2] * values[2][j];
                residual = fmax(residual, track_rf_residual(stages[i][j] - h * sum,
                                                           stages[i][j], 1.));
            }
        if (residual >= RF_PHASE_RESOLVED_GAUSS_TOLERANCE) continue;

        // The cell ends where the particle can still move along Z.
        xt_float_or_tpsa result[6];
        // Preserve the two-stage sum's rounding.
        for (int j = 0; j < 6; ++j) {
            if (n == 2) result[j] = q[j] + h * (values[0][j] + values[1][j]) * .5;
            else result[j] = q[j] + h * (rule->b[0] * values[0][j] + rule->b[1] * values[1][j]
                                         + rule->b[2] * values[2][j]);
        }
        status = track_rf_phase_resolved_flow(result, &nodes[n], Q, source, endpoint_flow);
        if (status != RF_MODEL_OK) return status;
        if (stages_out)
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < 6; ++j) stages_out[6 * i + j] = q[j] + stages[i][j];
        for (int j = 0; j < 6; ++j) output[j] = result[j];
        return RF_MODEL_OK;
    }
    return RF_MODEL_ITERATIONS;
}

#ifndef XTRACK_TPSA_TRACK
// The spin's rotation generator at q: the precession rate per unit Z.
GPUFUN
int track_rf_phase_resolved_spin_generator(
    const double q[6],
    const RFFieldPolynomials* polynomials,
    double Q,
    const RFSource* source,
    double anomaly,
    double G[9]
) {
    RFSpinField field;
    int status = track_rf_spin_fields_from_polynomials(q, source, polynomials, &field);
    if (status != RF_MODEL_OK) return status;

    // Kinetic momenta: the potential's transverse part taken from the canonical.
    RFPotential potential;
    track_rf_field_potential_from_polynomials(q, source, polynomials, &potential);
    track_rf_magnet_potential(q, source, &potential);
    const double gamma = q[5] - Q * potential.a[3];
    double u[3] = {q[3] - Q * potential.a[0], q[4] - Q * potential.a[1], 0.};
    const double shell = gamma * gamma - 1. - u[0] * u[0] - u[1] * u[1];
    if (!(gamma > 1.) || !(shell > 0.)) return RF_MODEL_DOMAIN;
    u[2] = sqrt(shell);

    double omega[3];
    status = track_rf_spin_precession(u, Q, anomaly, &field, omega);
    if (status != RF_MODEL_OK) return status;
    // dT/dZ converts the rate per unit time to one per unit Z: gamma / u_z, or the
    // reference's rate when an analysis freezes the clock, as in the orbit.
    const double clock = source->freeze_zeta ? 1. / source->reference_beta : gamma / u[2];
    const double w[3] = {omega[0] * clock, omega[1] * clock, omega[2] * clock};
    const double skew[9] = {0., -w[2], w[1], w[2], 0., -w[0], -w[1], w[0], 0.};
    for (int j = 0; j < 9; ++j) G[j] = skew[j];
    return RF_MODEL_OK;
}

// The spin's rotation over one Gauss cell, at the orbit's accepted stages: the
// collocation equations, linear in the spin, are solved for its three columns,
// and their residual checked independently of the factorisation.
GPUFUN
int track_rf_phase_resolved_spin_rotation(
    const double stages[],
    const RFFieldPolynomials* nodes,
    const GaussLegendreRule* rule,
    double h,
    double Q,
    const RFSource* source,
    double anomaly,
    double out[9]
) {
    const int n = rule->stages, dim = 3 * n;
    double G[GAUSS_LEGENDRE_MAX_STAGES][9],
           matrix[3 * GAUSS_LEGENDRE_MAX_STAGES][3 * GAUSS_LEGENDRE_MAX_STAGES + 3],
           solution[3 * GAUSS_LEGENDRE_MAX_STAGES][3];
    for (int i = 0; i < n; ++i) {
        const int status = track_rf_phase_resolved_spin_generator(
            stages + 6 * i, &nodes[i], Q, source, anomaly, G[i]);
        if (status != RF_MODEL_OK) return status;
    }

    // [1 - h A (x) G] S = 1, by Gaussian elimination with partial pivoting.
    for (int i = 0; i < n; ++i)
        for (int row = 0; row < 3; ++row) {
            const int r = 3 * i + row;
            for (int j = 0; j < n; ++j)
                for (int col = 0; col < 3; ++col)
                    matrix[r][3 * j + col] = (i == j && row == col ? 1. : 0.)
                                             - h * rule->a[i][j] * G[j][3 * row + col];
            for (int col = 0; col < 3; ++col) matrix[r][dim + col] = row == col ? 1. : 0.;
        }
    for (int pivot = 0; pivot < dim; ++pivot) {
        int best = pivot;
        for (int row = pivot + 1; row < dim; ++row)
            if (fabs(matrix[row][pivot]) > fabs(matrix[best][pivot])) best = row;
        if (!isfinite(matrix[best][pivot]) || matrix[best][pivot] == 0.)
            return RF_MODEL_ITERATIONS;
        if (best != pivot)
            for (int col = pivot; col < dim + 3; ++col) {
                const double saved = matrix[pivot][col];
                matrix[pivot][col] = matrix[best][col];
                matrix[best][col] = saved;
            }
        for (int row = pivot + 1; row < dim; ++row) {
            const double factor = matrix[row][pivot] / matrix[pivot][pivot];
            for (int col = pivot + 1; col < dim + 3; ++col)
                matrix[row][col] -= factor * matrix[pivot][col];
            matrix[row][pivot] = 0.;
        }
    }
    for (int row = dim - 1; row >= 0; --row)
        for (int col = 0; col < 3; ++col) {
            double value = matrix[row][dim + col];
            for (int j = row + 1; j < dim; ++j) value -= matrix[row][j] * solution[j][col];
            solution[row][col] = value / matrix[row][row];
            if (!isfinite(solution[row][col])) return RF_MODEL_NONFINITE;
        }

    // Residual of the collocation equations, and the cell's rotation.
    double products[GAUSS_LEGENDRE_MAX_STAGES][9], residual = 0.;
    for (int i = 0; i < n; ++i)
        for (int row = 0; row < 3; ++row)
            for (int col = 0; col < 3; ++col) {
                double value = 0.;
                for (int k = 0; k < 3; ++k) value += G[i][3 * row + k] * solution[3 * i + k][col];
                products[i][3 * row + col] = value;
            }
    for (int i = 0; i < n; ++i)
        for (int row = 0; row < 3; ++row)
            for (int col = 0; col < 3; ++col) {
                double sum = rule->a[i][0] * products[0][3 * row + col]
                           + rule->a[i][1] * products[1][3 * row + col];
                if (n == 3) sum += rule->a[i][2] * products[2][3 * row + col];
                const double defect = solution[3 * i + row][col] - (row == col ? 1. : 0.) - h * sum;
                if (!isfinite(defect)) return RF_MODEL_NONFINITE;
                residual = fmax(residual, fabs(defect));
            }
    if (residual >= RF_PHASE_RESOLVED_GAUSS_TOLERANCE) return RF_MODEL_ITERATIONS;
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 3; ++col) {
            const int j = 3 * row + col;
            if (n == 2) out[j] = (row == col ? 1. : 0.) + h * (products[0][j] + products[1][j]) * .5;
            else out[j] = (row == col ? 1. : 0.) + h * (rule->b[0] * products[0][j]
                                                        + rule->b[1] * products[1][j]
                                                        + rule->b[2] * products[2][j]);
            if (!isfinite(out[j])) return RF_MODEL_NONFINITE;
        }
    return RF_MODEL_OK;
}

#endif  // !XTRACK_TPSA_TRACK

// One cell, the spin turned along when `effects` carries it. The requested
// mesh is fixed: state-dependent subdivision would not be reversible.
GPUFUN
int track_rf_phase_resolved_cell(
    const xt_float_or_tpsa q[6],
    xt_float_or_tpsa_arg z,
    xt_float_or_tpsa_arg h,
    xt_float_or_tpsa_arg Q,
    const RFSource* source,
    const RFEffects* effects,
    const RFFieldPolynomials* nodes,
    const GaussLegendreRule* rule,
    xt_float_or_tpsa endpoint_flow[6],
    xt_float_or_tpsa out[6],
    double mean_loss[5]
) {
    xt_float_or_tpsa* stage_states = NULL;
#ifndef XTRACK_TPSA_TRACK
    double stages[6 * GAUSS_LEGENDRE_MAX_STAGES];
    if ((effects && effects->spin) || mean_loss) stage_states = stages;
#endif
    int status = track_rf_phase_resolved_gauss(q, h, Q, source, nodes, rule,
                                               endpoint_flow, out, stage_states);
    if (status != RF_MODEL_OK) return status;
#ifndef XTRACK_TPSA_TRACK
    if (effects && effects->spin) {
        double rotation[9], next[3];
        status = track_rf_phase_resolved_spin_rotation(stages, nodes, rule, h, Q, source,
                                                       effects->anomaly, rotation);
        if (status != RF_MODEL_OK) return status;
        for (int i = 0; i < 3; ++i) {
            next[i] = 0.;
            for (int j = 0; j < 3; ++j) next[i] += rotation[3 * i + j] * effects->spin[j];
            if (!isfinite(next[i])) return RF_MODEL_NONFINITE;
        }
        for (int i = 0; i < 3; ++i) effects->spin[i] = next[i];
    }
#endif
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    if (mean_loss) {
        for (int i = 0; i < rule->stages; ++i) {
            double* stage = stages + 6 * i;
            RFPotential potential;
            track_rf_field_potential_from_polynomials(stage, source, &nodes[i], &potential);
            track_rf_magnet_potential(stage, source, &potential);
            double u[6] = {stage[0], stage[1], stage[2], stage[3] - Q * potential.a[0],
                           stage[4] - Q * potential.a[1], stage[5] - Q * potential.a[3]};
            status = track_rf_radiation_mean(effects, source, Q, u, z + rule->c[i] * h, &nodes[i], 0.,
                                             rule->b[i] * h / source->k, mean_loss);
            if (status != RF_MODEL_OK) return status;
        }
    }
#endif
    return RF_MODEL_OK;
}

// The phase-resolved body: `cells` Gauss cells of length h along Z, each a
// composition for yoshida-6 and -8; the spin turned along when `effects`
// carries it.
GPUFUN
int track_rf_phase_resolved_body(
    xt_float_or_tpsa q[6],
    xt_float_or_tpsa* z,
    xt_float_or_tpsa_arg h,
    int64_t cells,
    int64_t integrator,
    xt_float_or_tpsa_arg Q,
    const RFSource* source,
    const RFEffects* effects,
    RFGaussCache* cache
) {
    // Direct Gauss 6 uses the three-stage rule. The other choices use
    // the two-stage rule, with triple-jump compositions for Yoshida 6 and 8.
    const GaussLegendreRule fourth = {2, GAUSS_LEGENDRE4_C, GAUSS_LEGENDRE4_A, GAUSS_LEGENDRE4_B};
    const GaussLegendreRule sixth = {3, GAUSS_LEGENDRE6_C, GAUSS_LEGENDRE6_A, GAUSS_LEGENDRE6_B};
    const GaussLegendreRule* rule = integrator == INTEGRATOR_GAUSS6 ? &sixth : &fourth;
    double substeps[RF_MODEL_COMPOSITION_MAX];
    int count = 1;
    substeps[0] = 1.;
    if (integrator == RF_INTEGRATOR_YOSHIDA6) count = track_rf_composition(2, 2, substeps);
    if (integrator == RF_INTEGRATOR_YOSHIDA8) count = track_rf_composition(2, 3, substeps);

    const int stride = rule->stages + 1;
    RFFieldPolynomials* cached = NULL;
#if !defined(XTRACK_TPSA_TRACK) && (defined(XO_CONTEXT_CPU_SERIAL) || defined(XO_CONTEXT_CPU_OPENMP))
    if (cache && cache->enabled && !source->table && source->forward != 0. && cells > 0
            && (uint64_t)cells <= SIZE_MAX / sizeof(RFFieldPolynomials) / (stride * count)) {
        const size_t required = (size_t)cells * stride * count;
        if (required > cache->capacity) {
            RFFieldPolynomials* grown = (RFFieldPolynomials*)realloc(
                cache->values, required * sizeof(RFFieldPolynomials));
            if (grown) {
                cache->values = grown;
                cache->capacity = required;
            }
        }
        if (required <= cache->capacity) {
            if (cache->cells != cells || cache->stages != rule->stages || cache->substeps != count
                    || cache->z != *z || cache->h != h) {
                cache->ready_steps = 0;
                cache->cells = cells;
                cache->stages = rule->stages;
                cache->substeps = count;
                cache->z = *z;
                cache->h = h;
            }
            cached = cache->values;
        }
    }
#endif
    RFFieldPolynomials local_nodes[GAUSS_LEGENDRE_MAX_STAGES + 1];
    const RFFieldPolynomials* nodes = local_nodes;
    track_rf_field_polynomials(*z, source, &local_nodes[rule->stages]);
    xt_float_or_tpsa endpoint_flow[6];
    int status = track_rf_phase_resolved_flow(q, &local_nodes[rule->stages], Q, source, endpoint_flow);
    for (int64_t cell = 0; status == RF_MODEL_OK && cell < cells; ++cell) {
        double* mean = NULL;
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
        const double start_xy[2] = {q[0], q[1]};
        double mean_loss[5] = {0., 0., 0., 0., 0.};
        if (effects && effects->radiation_flag > 0 && h > 0.) mean = mean_loss;
#endif
        for (int sub = 0; status == RF_MODEL_OK && sub < count; ++sub) {
            const xt_float_or_tpsa step = h * substeps[sub];
            const size_t index = (size_t)cell * count + sub;
            RFFieldPolynomials* prepared = cached ? cached + stride * index : local_nodes;
            if (!cached || index >= cache->ready_steps) {
                for (int i = 0; i < rule->stages; ++i)
                    track_rf_field_polynomials(*z + rule->c[i] * step, source, &prepared[i]);
                track_rf_field_polynomials(*z + step, source, &prepared[rule->stages]);
                if (cached) cache->ready_steps = index + 1;
            }
            nodes = prepared;
            xt_float_or_tpsa next[6];
            status = track_rf_phase_resolved_cell(q, *z, step, Q, source, effects, nodes,
                                                  rule, endpoint_flow, next, mean);
            if (status == RF_MODEL_OK) {
                for (int j = 0; j < 6; ++j) q[j] = next[j];
                *z += step;
            }
        }
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
        // The fields radiate once per cell, at its end, from the kinetic momenta and
        // the energy outside the potential.
        if (status == RF_MODEL_OK && effects && effects->radiation_flag > 0) {
            RFPotential potential;
            track_rf_field_potential_from_polynomials(q, source, &nodes[rule->stages], &potential);
            track_rf_magnet_potential(q, source, &potential);
            double u[6] = {q[0], q[1], q[2], q[3] - Q * potential.a[0],
                           q[4] - Q * potential.a[1], q[5] - Q * potential.a[3]};
            status = track_rf_radiate_state(effects, u, q, start_xy, source->k, 0.,
                                            source, mean);
            // Radiation changes the state at the endpoint used by the next cell.
            if (status == RF_MODEL_OK && cell + 1 < cells)
                status = track_rf_phase_resolved_flow(q, &nodes[rule->stages], Q, source, endpoint_flow);
        }
#endif
    }
    return status;
}

#endif
