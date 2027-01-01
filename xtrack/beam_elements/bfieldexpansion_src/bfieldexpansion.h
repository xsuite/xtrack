#ifndef XTRACK_BFIELDEXPANSION_H
#define XTRACK_BFIELDEXPANSION_H

#include "xtrack/headers/particle_states.h"
#include "evaluate_bfieldexpansion_straight.h"
#include "evaluate_bfieldexpansion_bent.h"
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)

// Declare the random number generators used by the radiation routines.
GPUFUN uint32_t RandomUniformUInt32_generate(LocalParticle* part);
GPUFUN double RandomUniform_generate(LocalParticle* part);
GPUFUN double RandomExponential_generate(LocalParticle* part);
#include "xtrack/beam_elements/elements_src/track_magnet_radiation.h"
#endif

GPUFUN
int bfieldexpansion_load_spin(LocalParticle* part, double spin[3]) {
    // Load the spin when available and return whether it needs tracking.
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    spin[0] = LocalParticle_get_spin_x(part);
    spin[1] = LocalParticle_get_spin_y(part);
    spin[2] = LocalParticle_get_spin_z(part);
    return spin[0] != 0. || spin[1] != 0. || spin[2] != 0.;
#else
    return 0;
#endif
}

GPUFUN
void bfieldexpansion_spin_omega(
    LocalParticle* part, double h_ref, const xt_float_or_tpsa z[6],
    const HamiltonianFlow* flow, double omega[3]
) {
    // Compute the spin precession rate per unit reference length at one RK4
    // stage, expressed in the local frame.

#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    const double beta0 = LocalParticle_get_beta0(part);
    const double gamma0 = LocalParticle_get_gamma0(part);
    const double G_spin = LocalParticle_get_anomalous_magnetic_moment(part);
    const double chi = LocalParticle_get_chi(part);
    const double gamma = gamma0 * (1.0 + beta0 * z[5]);
    // Convert the normalized field to a precession rate per unit path length.
    const double rigidity_ratio = chi / (1.0 + flow->delta);
    magnet_spin_omega(z[1] - chi * flow->pot.Ax, z[3] - chi * flow->pot.Ay,
                      flow->delta, gamma, G_spin, rigidity_ratio,
                      flow->pot.Bx, flow->pot.By, flow->pot.Bs, omega);
    // Change from path length to reference s and follow the rotating frame.
    for (int i = 0; i < 3; ++i) omega[i] *= flow->dl_ds;
    omega[1] += h_ref;
#endif
}

GPUFUN
void bfieldexpansion_rotate_spin(
    LocalParticle* part, double spin[3], double ds,
    const double w1[3], const double w2[3], const double w3[3], const double w4[3]
) {
    // Combine the four precession rates into a fourth-order Magnus rotation
    // and store the rotated spin on the particle.

#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    // Correct the RK4 average for the changing rotation axis. The cross
    // product contributes ds^2 / 12 times (w4 cross w1) to the rotation vector.
    double omega[3];
    for (int i = 0; i < 3; ++i) {
        const int j = (i + 1) % 3;
        const int k = (i + 2) % 3;
        omega[i] = (w1[i] + 2.*w2[i] + 2.*w3[i] + w4[i]) / 6.
                 + ds * (w4[j]*w1[k] - w4[k]*w1[j]) / 12.;
    }
    magnet_rotate_spin(spin, omega, ds);
    LocalParticle_set_spin_x(part, spin[0]);
    LocalParticle_set_spin_y(part, spin[1]);
    LocalParticle_set_spin_z(part, spin[2]);
#endif
}

#define BFIELDEXPANSION_FIELD_VALUE_SIZE 13

GPUFUN
void BFieldExpansionData_init_expansion(BFieldExpansionData el, Expansion *f) {
    // Set up a view of the element's cached coefficients and evaluation bounds.
    f->num_phi  = BFieldExpansionData_get__eval_num_phi(el);
    f->ncoef    = BFieldExpansionData_get__ncoef(el);
    f->deg      = BFieldExpansionData_get__potential_degree(el);
    f->eval_deg = BFieldExpansionData_get__eval_degree(el);
    f->mmin     = BFieldExpansionData_get__eval_mmin(el);
    f->mmax     = BFieldExpansionData_get__eval_mmax(el);
    f->moff     = BFieldExpansionData_get__moff(el);
    f->nm       = BFieldExpansionData_get__nm(el);
    f->h        = BFieldExpansionData_get_h(el);
    f->straight = BFieldExpansionData_get_straight(el);
    f->c        = BFieldExpansionData_getp1__c(el, 0);
    f->num_nonzero_terms = BFieldExpansionData_get__num_nonzero_terms(el);
    f->nonzero_i_indices = BFieldExpansionData_getp1__nonzero_i_indices(el, 0);
    f->nonzero_m_indices = BFieldExpansionData_getp1__nonzero_m_indices(el, 0);
}

GPUFUN
int evaluate_bfield_expansion(
    Expansion* f,
    xt_float_or_tpsa_arg x,
    xt_float_or_tpsa_arg y,
    double s,
    FieldValue* out
) {
    // Evaluate the field, both potentials and the vector potential derivatives
    // at (x, y, s). Return -1 on the singular axis of the curved frame.

    if (f->straight) {
        return evaluate_expansion_straight(f, x, y, s, out, 0);
    }
    return evaluate_expansion_bent(f, x, y, s, out);
}

#ifndef XTRACK_TPSA_TRACK
GPUKERN
void BFieldExpansion_get_field(
    BFieldExpansionData el,
    GPUGLMEM const double *x,
    GPUGLMEM const double *y,
    GPUGLMEM const double *s,
    const int64_t n_points,
    GPUGLMEM double *field_values)
{
    // Evaluate the field and potentials at each point requested by get_field.
    // Fill the output for a singular point with NaNs.

    VECTORIZE_OVER(ii, n_points);
        Expansion f;
        BFieldExpansionData_init_expansion(el, &f);

        FieldValue field;
        const int status = evaluate_bfield_expansion(
            &f, x[ii], y[ii], s[ii], &field);

        // Pack the results in the field order expected by the Python interface.
        const int64_t offset = ii * BFIELDEXPANSION_FIELD_VALUE_SIZE;
        if (status == 0) {
            field_values[offset + 0] = field.phi;
            field_values[offset + 1] = field.Bx;
            field_values[offset + 2] = field.By;
            field_values[offset + 3] = field.Bs;
            field_values[offset + 4] = field.Ax;
            field_values[offset + 5] = field.Ay;
            field_values[offset + 6] = field.As;
            field_values[offset + 7] = field.dAx_dx;
            field_values[offset + 8] = field.dAx_dy;
            field_values[offset + 9] = field.dAx_ds;
            field_values[offset + 10] = field.dAs_dx;
            field_values[offset + 11] = field.dAs_dy;
            field_values[offset + 12] = field.dAs_ds;
        }
        else {
            for (int jj = 0; jj < BFIELDEXPANSION_FIELD_VALUE_SIZE; ++jj) {
                field_values[offset + jj] = 0.0 / 0.0;
            }
        }
    END_VECTORIZE;
}
#endif


typedef struct {
    double s, ds;
    int first, last, pkin_const;
    int64_t radiation_flag;
    SynchrotronRadiationRecordData radiation_record;
    double dp, dpx, dpy;
} BFieldExpansionStep;

#include "track_bfieldexpansion_rk4.h"
#include "track_bfieldexpansion_boris.h"

GPUFUN
void BFieldExpansion_track_interval(
    BFieldExpansionData el,
    LocalParticle* part0,
    const double length,
    double s_start,
    const int64_t nstep,
    const int64_t radiation_flag,
    SynchrotronRadiationRecordData radiation_record)
{
    // Track all active particles through an element or thick slice, advancing
    // the whole bunch by one integration step at a time.

    double ds = length / nstep;

    Expansion f;
    BFieldExpansionData_init_expansion(el, &f);

    // For backtracking, start at the far end and take negative steps.
    int64_t const backtrack = LocalParticle_check_track_flag(part0, XS_FLAG_BACKTRACK);
    if (backtrack) {s_start += length; ds = -ds;}

    // Select the integrator and enable radiation only for forward steps.
    const int boris = BFieldExpansionData_get_integrator(el) == 1;
    BFieldExpansionStep step;
    step.pkin_const = BFieldExpansionData_get_pkin_const(el);
    step.ds = ds;
    step.radiation_flag = ds > 0. ? radiation_flag : 0;
    step.radiation_record = radiation_record;

    for (int64_t i = 0; i < nstep; ++i) {
        step.s = s_start + i * ds;
        step.first = i == 0;
        step.last = i == nstep - 1;
        // Start each step with a neutral kick in case the reference particle
        // is lost before it can supply the kick or scale to the other particles.
#ifdef XTRACK_SYNRAD_SCALE_SAME_AS_FIRST
        step.dp = 1.;
#else
        step.dp = 0.;
#endif
        step.dpx = step.dpy = 0.;

        // In shared radiation modes, the first particle supplies the kick or scale.
        START_PER_PARTICLE_BLOCK(part0, part);
            int64_t state = LocalParticle_get_state(part);
            if (state > 0) {
                int status;
                if (boris) {
                    status = BFieldExpansion_track_boris_step(&f, part, &step);
                } else {
                    status = BFieldExpansion_track_rk4_step(&f, part, &step);
                }
                // A radiation loss can end tracking after a completed step.
                if (status == 0 && !step.last) {
                    state = LocalParticle_get_state(part);
                }
                // Accumulate s once, including only completed steps.
                if (status != 0) {
                    LocalParticle_set_state(part, status);
                    LocalParticle_add_to_s(part, i * ds);
                } else if (step.last || state <= 0) {
                    LocalParticle_add_to_s(part, (i + 1) * ds);
                }
            }
        END_PER_PARTICLE_BLOCK
    }
}

GPUFUN
void BFieldExpansion_track_local_particle(BFieldExpansionData el,
                                          LocalParticle* part0) {
    // Track the full element using its integration steps and radiation settings.
#if !defined(XTRACK_TPSA_TRACK) && !defined(XTRACK_MULTIPOLE_NO_SYNRAD)
    const int64_t radiation_flag = BFieldExpansionData_get_radiation_flag(el);
    SynchrotronRadiationRecordData radiation_record =
        (SynchrotronRadiationRecordData)
            BFieldExpansionData_getp_internal_record(el, part0);
#else
    const int64_t radiation_flag = 0;
    SynchrotronRadiationRecordData radiation_record = NULL;
#endif
    BFieldExpansion_track_interval(el, part0,
        BFieldExpansionData_get_length(el),
        BFieldExpansionData_get_s_start(el),
        BFieldExpansionData_get_num_integration_steps(el),
        radiation_flag, radiation_record);
}

#endif
