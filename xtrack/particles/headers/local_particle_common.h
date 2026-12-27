// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2026.                 //
// ######################################### //

#ifndef XTRACK_PARTICLES_LOCAL_PARTICLE_COMMON_H
#define XTRACK_PARTICLES_LOCAL_PARTICLE_COMMON_H

// Helpers over LocalParticle metadata shared by scalar and TPSA tracking.
GPUFUN
GPUGLMEM int8_t* LocalParticle_get_io_buffer(LocalParticle* part) {
    return part->io_buffer;
}

GPUFUN
uint64_t LocalParticle_check_track_flag(LocalParticle* part, uint8_t index) {
    return (part->track_flags >> index) & 1;
}

// Swap all per-particle scalar arrays when reorganizing native particles. A TPSA map
// represents one particle and therefore has nothing to exchange.
GPUFUN
void LocalParticle_exchange(LocalParticle* part, int64_t i1, int64_t i2) {
#ifndef XTRACK_TPSA_TRACK
    #define EXCHANGE_NUM_FIELD(NAME) \
        {                                              \
            xt_float_or_tpsa temp = part->NAME[i2];            \
            part->NAME[i2] = part->NAME[i1];           \
            part->NAME[i1] = temp;                     \
        }
        XT_LP_SCALAR_NUM_FIELDS(EXCHANGE_NUM_FIELD)
    #undef EXCHANGE_NUM_FIELD

    #define EXCHANGE_FIELD(TYPE, NAME) \
        {                                                \
            TYPE temp = part->NAME[i2];                  \
            part->NAME[i2] = part->NAME[i1];             \
            part->NAME[i1] = temp;                       \
        }
        XT_LP_INT_FIELDS(EXCHANGE_FIELD)
        XT_LP_UINT32_FIELDS(EXCHANGE_FIELD)
    #undef EXCHANGE_FIELD
#else
    (void)part;
    (void)i1;
    (void)i2;
#endif
}

// Transverse slopes derived from canonical momenta.
GPUFUN
xt_float_or_tpsa LocalParticle_get_xp(LocalParticle* part) {
    return LocalParticle_get_px(part) * LocalParticle_get_rpp(part);
}

GPUFUN
xt_float_or_tpsa LocalParticle_get_yp(LocalParticle* part) {
    return LocalParticle_get_py(part) * LocalParticle_get_rpp(part);
}

GPUFUN
xt_float_or_tpsa LocalParticle_get_exact_xp(LocalParticle* part) {
    xt_float_or_tpsa const px = LocalParticle_get_px(part);
    xt_float_or_tpsa const py = LocalParticle_get_py(part);
    xt_float_or_tpsa const one_plus_delta = 1.0 + LocalParticle_get_delta(part);
    xt_float_or_tpsa const rpp = 1.0 / sqrt(one_plus_delta * one_plus_delta - px * px - py * py);
    return px * rpp;
}

GPUFUN
xt_float_or_tpsa LocalParticle_get_exact_yp(LocalParticle* part) {
    xt_float_or_tpsa const px = LocalParticle_get_px(part);
    xt_float_or_tpsa const py = LocalParticle_get_py(part);
    xt_float_or_tpsa const one_plus_delta = 1.0 + LocalParticle_get_delta(part);
    xt_float_or_tpsa const rpp = 1.0 / sqrt(one_plus_delta * one_plus_delta - px * px - py * py);
    return py * rpp;
}

GPUFUN
void LocalParticle_set_xp(LocalParticle* part, xt_float_or_tpsa_arg xp) {
    LocalParticle_set_px(part, xp / LocalParticle_get_rpp(part));
}

GPUFUN
void LocalParticle_set_yp(LocalParticle* part, xt_float_or_tpsa_arg yp) {
    LocalParticle_set_py(part, yp / LocalParticle_get_rpp(part));
}

GPUFUN
void LocalParticle_set_exact_xp(LocalParticle* part, xt_float_or_tpsa_arg xp) {
    xt_float_or_tpsa const yp = LocalParticle_get_exact_yp(part);
    xt_float_or_tpsa rpp = LocalParticle_get_rpp(part);
    rpp *= sqrt(1.0 + xp * xp + yp * yp);
    LocalParticle_set_px(part, xp / rpp);
}

GPUFUN
void LocalParticle_set_exact_yp(LocalParticle* part, xt_float_or_tpsa_arg yp) {
    xt_float_or_tpsa const xp = LocalParticle_get_exact_xp(part);
    xt_float_or_tpsa rpp = LocalParticle_get_rpp(part);
    rpp *= sqrt(1.0 + xp * xp + yp * yp);
    LocalParticle_set_py(part, yp / rpp);
}

GPUFUN
void LocalParticle_add_to_xp(LocalParticle* part, xt_float_or_tpsa_arg xp) {
    LocalParticle_set_xp(part, LocalParticle_get_xp(part) + xp);
}

GPUFUN
void LocalParticle_add_to_yp(LocalParticle* part, xt_float_or_tpsa_arg yp) {
    LocalParticle_set_yp(part, LocalParticle_get_yp(part) + yp);
}

GPUFUN
void LocalParticle_add_to_exact_xp(LocalParticle* part, xt_float_or_tpsa_arg xp) {
    LocalParticle_set_exact_xp(part, LocalParticle_get_exact_xp(part) + xp);
}

GPUFUN
void LocalParticle_add_to_exact_yp(LocalParticle* part, xt_float_or_tpsa_arg yp) {
    LocalParticle_set_exact_yp(part, LocalParticle_get_exact_yp(part) + yp);
}

GPUFUN
void LocalParticle_scale_xp(LocalParticle* part, xt_float_or_tpsa_arg value) {
    LocalParticle_set_xp(part, LocalParticle_get_xp(part) * value);
}

GPUFUN
void LocalParticle_scale_yp(LocalParticle* part, xt_float_or_tpsa_arg value) {
    LocalParticle_set_yp(part, LocalParticle_get_yp(part) * value);
}

GPUFUN
void LocalParticle_scale_exact_xp(LocalParticle* part, xt_float_or_tpsa_arg value) {
    LocalParticle_set_exact_xp(part, LocalParticle_get_exact_xp(part) * value);
}

GPUFUN
void LocalParticle_scale_exact_yp(LocalParticle* part, xt_float_or_tpsa_arg value) {
    LocalParticle_set_exact_yp(part, LocalParticle_get_exact_yp(part) * value);
}

GPUFUN
void LocalParticle_set_xp_yp(LocalParticle* part, xt_float_or_tpsa_arg xp, xt_float_or_tpsa_arg yp) {
    xt_float_or_tpsa const rpp = LocalParticle_get_rpp(part);
    LocalParticle_set_px(part, xp / rpp);
    LocalParticle_set_py(part, yp / rpp);
}

GPUFUN
void LocalParticle_set_exact_xp_yp(LocalParticle* part, xt_float_or_tpsa_arg xp, xt_float_or_tpsa_arg yp) {
    xt_float_or_tpsa rpp = LocalParticle_get_rpp(part);
    rpp *= sqrt(1.0 + xp * xp + yp * yp);
    LocalParticle_set_px(part, xp / rpp);
    LocalParticle_set_py(part, yp / rpp);
}

GPUFUN
void LocalParticle_add_to_xp_yp(LocalParticle* part, xt_float_or_tpsa_arg xp, xt_float_or_tpsa_arg yp) {
    LocalParticle_set_xp_yp(
        part, LocalParticle_get_xp(part) + xp, LocalParticle_get_yp(part) + yp);
}

GPUFUN
void LocalParticle_add_to_exact_xp_yp(
        LocalParticle* part, xt_float_or_tpsa_arg xp, xt_float_or_tpsa_arg yp) {
    LocalParticle_set_exact_xp_yp(
        part, LocalParticle_get_exact_xp(part) + xp, LocalParticle_get_exact_yp(part) + yp);
}

GPUFUN
void LocalParticle_scale_xp_yp(
        LocalParticle* part, xt_float_or_tpsa_arg value_x, xt_float_or_tpsa_arg value_y) {
    LocalParticle_set_xp_yp(
        part, LocalParticle_get_xp(part) * value_x, LocalParticle_get_yp(part) * value_y);
}

GPUFUN
void LocalParticle_scale_exact_xp_yp(
        LocalParticle* part, xt_float_or_tpsa_arg value_x, xt_float_or_tpsa_arg value_y) {
    LocalParticle_set_exact_xp_yp(
        part,
        LocalParticle_get_exact_xp(part) * value_x,
        LocalParticle_get_exact_yp(part) * value_y);
}

// Reference-energy and longitudinal-coordinate conversions. The algebra is the
// established scalar implementation from before TPSA tracking was introduced.
GPUFUN
double LocalParticle_get_energy0(LocalParticle* part) {
    double const p0c = LocalParticle_get_p0c(part);
    double const mass0 = LocalParticle_get_mass0(part);
    return sqrt(p0c * p0c + mass0 * mass0);
}

GPUFUN
void LocalParticle_update_pzeta(LocalParticle* part, xt_float_or_tpsa_arg new_pzeta_value) {
    double const beta0 = LocalParticle_get_beta0(part);
    xt_float_or_tpsa const pzeta = new_pzeta_value;
    xt_float_or_tpsa const ptau = pzeta * beta0;
    xt_float_or_tpsa const irpp = sqrt(ptau * ptau + 2.0 * pzeta + 1.0);
    xt_float_or_tpsa const new_rpp = 1.0 / irpp;
    xt_float_or_tpsa const new_rvv = irpp / (1.0 + beta0 * ptau);

    LocalParticle_set_delta(part, irpp - 1.0);
    LocalParticle_set_rvv(part, new_rvv);
    LocalParticle_set_pzeta(part, pzeta);
    LocalParticle_set_rpp(part, new_rpp);
}

// Derive delta, rvv, rpp in the same order as xt.Particles,
// to avoid rounding errors to native tracking.
GPUFUN
void LocalParticle_derive_delta_rvv_rpp_from_pzeta(LocalParticle* part) {
    double const beta0 = LocalParticle_get_beta0(part);
    xt_float_or_tpsa const ptau = LocalParticle_get_pzeta(part) * beta0;
    xt_float_or_tpsa const delta = sqrt(ptau * ptau + 2.0 * ptau / beta0 + 1.0) - 1.0;
    xt_float_or_tpsa const delta_beta0 = delta * beta0;
    xt_float_or_tpsa const ptau_beta0 = sqrt(
        delta_beta0 * delta_beta0 + 2.0 * delta_beta0 * beta0 + 1.0) - 1.0;

    LocalParticle_set_delta(part, delta);
    LocalParticle_set_rvv(part, (1.0 + delta) / (1.0 + ptau_beta0));
    LocalParticle_set_rpp(part, 1.0 / (1.0 + delta));
}

// ptau is not stored: it is derived from pzeta as ptau = pzeta * beta0.
GPUFUN
xt_float_or_tpsa LocalParticle_get_ptau(LocalParticle* part) {
    return LocalParticle_get_pzeta(part) * LocalParticle_get_beta0(part);
}

GPUFUN
void LocalParticle_update_ptau(LocalParticle* part, xt_float_or_tpsa_arg new_ptau_value) {
    LocalParticle_update_pzeta(part, new_ptau_value / LocalParticle_get_beta0(part));
}

GPUFUN
void LocalParticle_update_delta(LocalParticle* part, xt_float_or_tpsa_arg new_delta_value) {
    double const beta0 = LocalParticle_get_beta0(part);
    xt_float_or_tpsa const delta_beta0 = new_delta_value * beta0;
    xt_float_or_tpsa const ptau_beta0 = sqrt(
        delta_beta0 * delta_beta0 + 2.0 * delta_beta0 * beta0 + 1.0) - 1.0;
    xt_float_or_tpsa const one_plus_delta = 1.0 + new_delta_value;
    xt_float_or_tpsa const rvv = one_plus_delta / (1.0 + ptau_beta0);
    xt_float_or_tpsa const rpp = 1.0 / one_plus_delta;
    xt_float_or_tpsa const pzeta = ptau_beta0 / (beta0 * beta0);

    LocalParticle_set_delta(part, new_delta_value);
    LocalParticle_set_rvv(part, rvv);
    LocalParticle_set_rpp(part, rpp);
    LocalParticle_set_pzeta(part, pzeta);
}

// Turn and element counters operate over the context-specific LocalParticle block.
GPUFUN
void increment_at_element(LocalParticle* part0, int64_t const increment) {
    START_PER_PARTICLE_BLOCK(part0, part);
        LocalParticle_add_to_at_element(part, increment);
    END_PER_PARTICLE_BLOCK;
}

GPUFUN
void increment_at_turn(LocalParticle* part0, int flag_reset_s, double line_length,
                       int64_t num_elements, int direction) {
    // direction is +1 after a forward turn, -1 before a backward turn.
    int64_t next_at_element = 0;
    double next_s = 0.;
    if (direction < 0) {
        next_at_element = num_elements;
        next_s = line_length;
    }
    START_PER_PARTICLE_BLOCK(part0, part);
        // Conventional turns advance the longitudinal origin by one circumference.
        // EnergyProgram and SyncTime instead use the clock interval, preserving
        // time_s + (s-zeta)/(beta0*c). Paused particles are handled by the controller.
        double zeta_shift = 0.;
        if (LocalParticle_check_track_flag(part, XS_FLAG_USE_TIME_BASED_ZETA_UPDATE)) {
            zeta_shift = LocalParticle_get_beta0(part) * C_LIGHT
                * LocalParticle_get_t_sim(part);
            if (flag_reset_s > 0) {
                zeta_shift -= line_length;
            }
        }
        else if (flag_reset_s <= 0) {
            zeta_shift = line_length;
        }
        LocalParticle_add_to_zeta(part, direction * zeta_shift);
        LocalParticle_add_to_at_turn(part, direction);
        LocalParticle_set_at_element(part, next_at_element);
        if (flag_reset_s > 0) {
            LocalParticle_set_s(part, next_s);
            LocalParticle_set_cumulative_radiated_energy(part, 0.);
        }
    END_PER_PARTICLE_BLOCK;
    // Advance the local clock once per tracking context, not once per particle
    // in a CPU chunk. The Python tracker advances the shared Particles values.
    // Compensated addition of the frame duration (two sums).
    double const step = direction * part0->t_sim;
    double const sum = part0->time_s + step;
    double const b = sum - part0->time_s;
    double const error = (part0->time_s - (sum - b)) + (step - b);
    double const low = part0->time_s_error + error;
    double const high = sum + low;
    double const bb = high - sum;
    part0->time_s_error = (sum - (high - bb)) + (low - bb);
    part0->time_s = high;
    part0->reference_turns += direction;
}

// Native CPU contexts reorganize particle arrays. TPSA and GPU contexts track one
// LocalParticle directly and only need its state.
#if defined(XTRACK_TPSA_TRACK)

GPUFUN
int64_t check_is_active(LocalParticle* part) {
    return LocalParticle_get_state(part) > 0;
}

#elif defined(XO_CONTEXT_CPU_SERIAL)

// Index of the first lost particle, n if none. Out of line: the scan then does not
// depend on the register allocation of the large track_line function that calls it.
__attribute__((noinline))
int64_t first_lost_particle(const int64_t* state, int64_t n) {
    int64_t ipart = 0;
    while (ipart < n && state[ipart] > 0) {
        ipart++;
    }
    return ipart;
}

GPUFUN
int64_t check_is_active(LocalParticle* part) {
    int64_t num_active = part->_num_active_particles;
    #ifndef XSUITE_RESTORE_LOSS
        int64_t ipart = first_lost_particle(part->state, num_active);
        while (ipart < num_active) {
            if (part->state[ipart] < 1) {
                LocalParticle_exchange(part, ipart, num_active - 1);
                num_active--;
                part->_num_lost_particles++;
            } else {
                ipart++;
            }
        }
        part->_num_active_particles = num_active;
    #endif
    return num_active > 0;
}

#elif defined(XO_CONTEXT_CPU_OPENMP)

GPUFUN
int64_t check_is_active(LocalParticle* part) {
#ifndef SKIP_SWAPS
    int64_t left = part->ipart;
    int64_t right = part->endpart - 1;
    int64_t swap_made = 0;
    int64_t has_alive = 0;

    if (left == right) {
        return part->state[left] > 0;
    }
    while (left < right) {
        if (part->state[left] > 0) {
            left++;
            has_alive = 1;
        } else if (part->state[right] <= 0) {
            right--;
        } else {
            LocalParticle_exchange(part, left, right);
            left++;
            right--;
            swap_made = 1;
        }
    }
    return swap_made || has_alive;
#else
    return 1;
#endif
}

GPUFUN
void count_reorganized_particles(LocalParticle* part) {
    int64_t num_active = 0;
    int64_t num_lost = 0;
    for (int64_t i = part->ipart; i < part->endpart; i++) {
        if (part->state[i] <= -999999999) {
            break;
        } else if (part->state[i] > 0) {
            num_active++;
        } else {
            num_lost++;
        }
    }
    part->_num_active_particles = num_active;
    part->_num_lost_particles = num_lost;
}

// Each chunk owns a disjoint interval. Only the serial sections before and
// after the parallel loop may write the shared particle counts.
GPUFUN
int64_t xt_omp_reorganize(ParticlesData particles) {
    LocalParticle part;
    Particles_to_LocalParticle(particles, &part, 0,
                               ParticlesData_get__capacity(particles));
    check_is_active(&part);
    count_reorganized_particles(&part);
    ParticlesData_set__num_active_particles(particles, part._num_active_particles);
    ParticlesData_set__num_lost_particles(particles, part._num_lost_particles);
    return part._num_active_particles;
}

#ifndef XT_OMP_CHUNKS_PER_THREAD
    #if defined(__APPLE__) && defined(__aarch64__)
        #define XT_OMP_CHUNKS_PER_THREAD 16
    #else
        #define XT_OMP_CHUNKS_PER_THREAD 1
    #endif
#endif

#if XT_OMP_CHUNKS_PER_THREAD < 1
    #error "XT_OMP_CHUNKS_PER_THREAD must be a positive integer"
#elif XT_OMP_CHUNKS_PER_THREAD == 1
    #define XT_OMP_PARALLEL_FOR _Pragma("omp parallel for schedule(static)")
#else
    #define XT_OMP_PARALLEL_FOR _Pragma("omp parallel for schedule(dynamic, 1)")
#endif

GPUFUN
int64_t xt_omp_chunk_size(int64_t n, int64_t threads) {
    // Limit scheduling overhead and preserve the original small-bunch split.
    // The loop is empty for n == 0, but its step must still be positive.
    if (n <= 0) return 1;
    const int64_t original = 1 + (n - 1) / threads;
    if (threads == 1 || original <= 64) return original;
    const int64_t chunk = 1 + (original - 1) / XT_OMP_CHUNKS_PER_THREAD;
    return chunk < 64 ? 64 : chunk;
}

#else

GPUFUN
int64_t check_is_active(LocalParticle* part) {
    return LocalParticle_get_state(part) > 0;
}

#endif

// Energy kicks and reference-momentum updates.
GPUFUN
void LocalParticle_add_to_energy(LocalParticle* part, xt_float_or_tpsa_arg delta_energy, int pz_only) {
    xt_float_or_tpsa pzeta = LocalParticle_get_pzeta(part);
    double const p0c = LocalParticle_get_p0c(part);
    double const beta0 = LocalParticle_get_beta0(part);
    double const charge_ratio = LocalParticle_get_charge_ratio(part);
    double const chi = LocalParticle_get_chi(part);
    double const mass_ratio = charge_ratio / chi;

    pzeta += delta_energy / (beta0 * p0c) / mass_ratio;
    xt_float_or_tpsa const old_rpp = LocalParticle_get_rpp(part);
    LocalParticle_update_pzeta(part, pzeta);

    if (!pz_only) {
        xt_float_or_tpsa const new_rpp = LocalParticle_get_rpp(part);
        xt_float_or_tpsa const factor = old_rpp / new_rpp;
        LocalParticle_scale_px(part, factor);
        LocalParticle_scale_py(part, factor);
    }
}

GPUFUN
void LocalParticle_update_p0c(LocalParticle* part, double new_p0c_value) {
    double const mass0 = LocalParticle_get_mass0(part);
    double const old_p0c = LocalParticle_get_p0c(part);
    xt_float_or_tpsa const old_delta = LocalParticle_get_delta(part);
    double const old_beta0 = LocalParticle_get_beta0(part);

    xt_float_or_tpsa const ppc = old_p0c * old_delta + old_p0c;
    xt_float_or_tpsa const new_delta = (ppc - new_p0c_value) / new_p0c_value;
    double const new_energy0 = sqrt(new_p0c_value * new_p0c_value + mass0 * mass0);
    double const new_beta0 = new_p0c_value / new_energy0;
    double const new_gamma0 = new_energy0 / mass0;

    LocalParticle_set_p0c(part, new_p0c_value);
    LocalParticle_set_gamma0(part, new_gamma0);
    LocalParticle_set_beta0(part, new_beta0);
    LocalParticle_update_delta(part, new_delta);
    LocalParticle_scale_px(part, old_p0c / new_p0c_value);
    LocalParticle_scale_py(part, old_p0c / new_p0c_value);
    // ax/ay carry q*A/p0 in the same normalization as canonical momenta.
    LocalParticle_set_ax(part, LocalParticle_get_ax(part) * old_p0c / new_p0c_value);
    LocalParticle_set_ay(part, LocalParticle_get_ay(part) * old_p0c / new_p0c_value);
    if (LocalParticle_check_track_flag(part, XS_FLAG_USE_TIME_BASED_ZETA_UPDATE)) {
        // Preserve absolute arrival time when changing the reference velocity.
        LocalParticle_set_zeta(part, LocalParticle_get_s(part)
            + (LocalParticle_get_zeta(part) - LocalParticle_get_s(part))
                * (new_beta0 / old_beta0));
    }
    else {
        // Conventional reference updates preserve the relative delay zeta/beta0.
        LocalParticle_scale_zeta(part, new_beta0 / old_beta0);
    }
}

// Loss-state helpers.
GPUFUN
void LocalParticle_kill_particle(LocalParticle* part, int64_t kill_state) {
    LocalParticle_set_x(part, 1e30);
    LocalParticle_set_px(part, 1e30);
    LocalParticle_set_y(part, 1e30);
    LocalParticle_set_py(part, 1e30);
    LocalParticle_set_zeta(part, 1e30);
    LocalParticle_update_delta(part, -1);
    LocalParticle_set_state(part, kill_state);
}

#ifdef XTRACK_GLOBAL_XY_LIMIT

GPUFUN
void global_aperture_check(LocalParticle* part0) {
    if (LocalParticle_check_track_flag(part0, XS_FLAG_IGNORE_GLOBAL_APERTURE)) {
        return;
    }

    START_PER_PARTICLE_BLOCK(part0, part);
        xt_float_or_tpsa const x = LocalParticle_get_x(part);
        xt_float_or_tpsa const y = LocalParticle_get_y(part);
        double const x0 = xt_float_or_tpsa_const_part(x);
        double const y0 = xt_float_or_tpsa_const_part(y);
        int64_t const is_within_global_aperture = (int64_t)(
            x0 >= -XTRACK_GLOBAL_XY_LIMIT && x0 <= XTRACK_GLOBAL_XY_LIMIT
            && y0 >= -XTRACK_GLOBAL_XY_LIMIT && y0 <= XTRACK_GLOBAL_XY_LIMIT);
        if (LocalParticle_get_state(part) > 0 && !is_within_global_aperture) {
            LocalParticle_set_state(part, -1);
        }
    END_PER_PARTICLE_BLOCK;
}

#endif

#endif /* XTRACK_PARTICLES_LOCAL_PARTICLE_COMMON_H */
