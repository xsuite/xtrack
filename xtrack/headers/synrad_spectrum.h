// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2021.                 //
// ######################################### //

#ifndef XTRACK_SYNRAD_SPECTRUM_H
#define XTRACK_SYNRAD_SPECTRUM_H

#include "xtrack/headers/track.h"
#include "xtrack/random/random_src/uniform_accurate.h"
#include "xtrack/headers/synrad_total_energy_tables.h"


#define SQRT3 1.732050807568877
#define ALPHA_EM 0.0072973525693

#if defined(XTRACK_SYNRAD_SCALE_SAME_AS_FIRST) && !defined(XO_CONTEXT_CPU_SERIAL)
#error "XTRACK_SYNRAD_SCALE_SAME_AS_FIRST not supported when multithreading"
#endif

GPUFUN
double synrad_average_number_of_photons(double mass, double q,
                          double beta0_gamma0, double B_T, double lpath);

GPUFUN
void synrad_average_kick(LocalParticle* part, double B_T, double lpath,
                         double* dp_record, double* dpx_record, double* dpy_record
                        ){
    double const gamma0  = LocalParticle_get_gamma0(part);
    double const charge_ratio = LocalParticle_get_charge_ratio(part);
    double const mass_ratio = charge_ratio / LocalParticle_get_chi(part);
    double const mass = LocalParticle_get_mass0(part) * mass_ratio;
    double const q = LocalParticle_get_q0(part) * charge_ratio;

    double const Q_coulomb = fabs(q) * QELEM;
    double const mass_kg = mass / C_LIGHT / C_LIGHT * QELEM;

    double const delta  = LocalParticle_get_delta(part);
    double const ptau_before = LocalParticle_get_ptau(part);
    double const gamma = gamma0 * (1 + delta); // Ultra-relativistic approximation

    double const r0_m = Q_coulomb * Q_coulomb/  (4 * PI * EPSILON_0 * mass_kg * C_LIGHT * C_LIGHT);

    double const Ps_W = 2 * r0_m * C_LIGHT * Q_coulomb * Q_coulomb * gamma * gamma * B_T * B_T / (3 * mass_kg);
    double const Delta_E_eV = Ps_W * lpath / C_LIGHT / QELEM;
    double f_t = 1 - Delta_E_eV / (gamma0 * mass * (1 + delta));

    #ifdef XTRACK_SYNRAD_SCALE_SAME_AS_FIRST
    if (part -> ipart == 0){
      *dp_record = f_t;
    }
    else{
      f_t = *dp_record;
    }
    #endif

    if (LocalParticle_check_track_flag(part, XS_FLAG_SR_KICK_SAME_AS_FIRST)){
      if (part -> ipart == 0){
        *dp_record = LocalParticle_get_delta(part);
        *dpx_record = LocalParticle_get_px(part);
        *dpy_record = LocalParticle_get_py(part);
      }
      else{
        f_t = 1.0;
      }
    }

    LocalParticle_update_delta(part, (delta+1) * f_t - 1);
    LocalParticle_scale_px(part, f_t);
    LocalParticle_scale_py(part, f_t);

    if (LocalParticle_check_track_flag(part, XS_FLAG_SR_KICK_SAME_AS_FIRST)){
      if (part -> ipart == 0){
        *dp_record = LocalParticle_get_delta(part) - *dp_record;
        *dpx_record = LocalParticle_get_px(part) - *dpx_record;
        *dpy_record = LocalParticle_get_py(part) - *dpy_record;
      }
    else{
      LocalParticle_update_delta(part, LocalParticle_get_delta(part) + *dp_record);
      LocalParticle_add_to_px(part, *dpx_record);
      LocalParticle_add_to_py(part, *dpy_record);
    }
  }

    // In kick_as_co and scale_as_co only the first particle radiates normally.
    #if defined(XO_CONTEXT_CPU_SERIAL)
        #ifdef XTRACK_SYNRAD_SCALE_SAME_AS_FIRST
            int8_t const reference_radiation = 1;
        #else
            int8_t const reference_radiation =
                LocalParticle_check_track_flag(part, XS_FLAG_SR_KICK_SAME_AS_FIRST);
        #endif
        if (reference_radiation && part->ipart != 0){
            LocalParticle_set_cumulative_radiated_energy(part, NAN);
            LocalParticle_set_cumulative_radiated_energy_second_moment(part, NAN);
            return;
        }
    #endif

    // Energy decrement implied by the momentum kick, rationalized to
    // avoid subtracting two nearly equal absolute energies.
    double const beta0 = LocalParticle_get_beta0(part);
    double const p0c = LocalParticle_get_p0c(part) * mass_ratio;
    double const p_before = p0c * (1. + delta);
    double const momentum_loss = beta0 * Delta_E_eV;
    double const energy_sum = gamma0 * mass
        * (2. + beta0 * (ptau_before + LocalParticle_get_ptau(part)));
    double const radiated_energy = momentum_loss
        * ((2. * p_before - momentum_loss) / energy_sum);
    if (radiated_energy > 0.){
        LocalParticle_add_to_cumulative_radiated_energy(part, radiated_energy);
    }
    // Compound-Poisson energy-loss variance: Var(Delta E) = <N> <epsilon^2>.
    // For the synchrotron spectrum, <epsilon^2> = (11/27) epsilon_c^2.
    if (fabs(B_T) >= 1e-4 && lpath > 0.){
        double const average_nphotons = synrad_average_number_of_photons(
            mass, q, beta0 * gamma0, B_T, lpath);
        double const P0_J = mass * QELEM / C_LIGHT / C_LIGHT * beta0 * gamma0 * C_LIGHT;
        double const curv = B_T / P0_J * Q_coulomb;
        double const energy_critical = 1.5 * 1.973269804593025e-07
            * (gamma * gamma * gamma0) * curv;
        LocalParticle_add_to_cumulative_radiated_energy_second_moment(part,
            average_nphotons * (11. / 27.) * energy_critical * energy_critical);
    }
}

GPUFUN
double SynRad(double x)
{
  // x :    energy normalized to the critical energy
  // returns function value _SynRadC   photon spectrum dn/dx
  // (integral of modified 1/3 order Bessel function)
  // principle: Chebyshev series see H.H.Umstaetter CERN/PS/SM/81-13 10-3-1981
  // see also my LEP Note 632 of 12/1990
  // converted to C++, H.Burkhardt 21-4-1996    */
  double synrad = 0.;
  if(x>0. && x<800.) {	// otherwise result synrad remains 0
    if(x<6.) {
      double a,b,z;
      z=x*x/16.-2.;
      b=          .00000000000000000012;
      a=z*b  +    .00000000000000000460;
      b=z*a-b+    .00000000000000031738;
      a=z*b-a+    .00000000000002004426;
      b=z*a-b+    .00000000000111455474;
      a=z*b-a+    .00000000005407460944;
      b=z*a-b+    .00000000226722011790;
      a=z*b-a+    .00000008125130371644;
      b=z*a-b+    .00000245751373955212;
      a=z*b-a+    .00006181256113829740;
      b=z*a-b+    .00127066381953661690;
      a=z*b-a+    .02091216799114667278;
      b=z*a-b+    .26880346058164526514;
      a=z*b-a+   2.61902183794862213818;
      b=z*a-b+  18.65250896865416256398;
      a=z*b-a+  92.95232665922707542088;
      b=z*a-b+ 308.15919413131586030542;
      a=z*b-a+ 644.86979658236221700714;
      double p;
      p=.5*z*a-b+  414.56543648832546975110;
      a=          .00000000000000000004;
      b=z*a+      .00000000000000000289;
      a=z*b-a+    .00000000000000019786;
      b=z*a-b+    .00000000000001196168;
      a=z*b-a+    .00000000000063427729;
      b=z*a-b+    .00000000002923635681;
      a=z*b-a+    .00000000115951672806;
      b=z*a-b+    .00000003910314748244;
      a=z*b-a+    .00000110599584794379;
      b=z*a-b+    .00002581451439721298;
      a=z*b-a+    .00048768692916240683;
      b=z*a-b+    .00728456195503504923;
      a=z*b-a+    .08357935463720537773;
      b=z*a-b+    .71031361199218887514;
      a=z*b-a+   4.26780261265492264837;
      b=z*a-b+  17.05540785795221885751;
      a=z*b-a+  41.83903486779678800040;
      double q;
      q=.5*z*a-b+28.41787374362784178164;
      double y;
      y=pow(x,2./3.);
      synrad=(p/y-q*y-1.)*1.81379936423421784215530788143;

    } else {// 6 <= x < 800

      double a,b,z;
      z=20./x-2.;
      a=      .00000000000000000001;
      b=z*a  -.00000000000000000002;
      a=z*b-a+.00000000000000000006;
      b=z*a-b-.00000000000000000020;
      a=z*b-a+.00000000000000000066;
      b=z*a-b-.00000000000000000216;
      a=z*b-a+.00000000000000000721;
      b=z*a-b-.00000000000000002443;
      a=z*b-a+.00000000000000008441;
      b=z*a-b-.00000000000000029752;
      a=z*b-a+.00000000000000107116;
      b=z*a-b-.00000000000000394564;
      a=z*b-a+.00000000000001489474;
      b=z*a-b-.00000000000005773537;
      a=z*b-a+.00000000000023030657;
      b=z*a-b-.00000000000094784973;
      a=z*b-a+.00000000000403683207;
      b=z*a-b-.00000000001785432348;
      a=z*b-a+.00000000008235329314;
      b=z*a-b-.00000000039817923621;
      a=z*b-a+.00000000203088939238;
      b=z*a-b-.00000001101482369622;
      a=z*b-a+.00000006418902302372;
      b=z*a-b-.00000040756144386809;
      a=z*b-a+.00000287536465397527;
      b=z*a-b-.00002321251614543524;
      a=z*b-a+.00022505317277986004;
      b=z*a-b-.00287636803664026799;
      a=z*b-a+.06239591359332750793;
      double p;
      p=.5*z*a-b    +1.06552390798340693166;
      synrad=p*sqrt(0.5*PI/x)/exp(x);
    }
  }
  return synrad;
}

GPUFUN
double synrad_gen_photon_energy_normalized(LocalParticle *part)
{
  // initialize constants used in the approximate expressions
  // for SYNRAD   (integral over the modified Bessel function K5/3)
  //  xmin = 0.;
  double const xlow = 1.;
  double const a1 = 2.149528241534391; // Synrad(1.e-38)/pow(1.e-38,-2./3.);
  double const a2 = 1.770750801624037; // Synrad(xlow)/exp(-xlow);
  double const c1 = 0.; //
  double const ratio = 0.908250405131381;
  double appr=0;
  double exact=1000;
  double result=0;
  do {
    if (RandomUniform_generate(part) < ratio) { // use low energy approximation
      result=c1+(1.-c1)*RandomUniform_generate(part);
      double tmp = result*result;
      result*=tmp;  	// take to 3rd power;
      exact=SynRad(result);
      appr=a1/tmp;
    } else {				// use high energy approximation
      double const u = RandomUniformAccurate_generate(part);
      if (u < 1.e-50) continue;  // avoid log(0), retrigger generation
      result=xlow-log(u);
      exact=SynRad(result);
      appr=a2*exp(-result);
    }
  } while (exact < appr*RandomUniform_generate(part));	// reject in proportion of approx
  return result; // result now exact spectrum with unity weight
}

GPUFUN
double synrad_average_number_of_photons(double mass, double q,
                          double beta0_gamma0, double B_T, double lpath){

    double const mass_kg = mass * QELEM / C_LIGHT / C_LIGHT;
    double const P0_J = mass_kg * beta0_gamma0 * C_LIGHT;
    double const Q_coulomb = fabs(q) * QELEM;
    double const curv = B_T / P0_J * Q_coulomb;
    double const kick = curv * lpath;
    // q is the particle charge in units of e; the radiation coupling is q^2*alpha.
    return 2.5/SQRT3*ALPHA_EM*q*q*beta0_gamma0*fabs(kick);
}

GPUFUN
int64_t synrad_gen_photon_count(LocalParticle *part, double average_nphotons){

    if (average_nphotons <= 0.0)
        return 0;

    if (average_nphotons < 700.0){
        double const threshold = exp(-average_nphotons);
        double product = 1.0;
        int64_t nphot = -1;
        do {
            nphot++;
            product *= RandomUniform_generate(part);
        } while (product > threshold);
        return nphot;
    }

    double n = RandomExponential_generate(part);
    int64_t nphot = 0;
    while (n < average_nphotons) {
        nphot++;
        n += RandomExponential_generate(part);
    }
    return nphot;
}

GPUFUN
int64_t synrad_largest_power_of_two_leq(int64_t value){
    int64_t out = 1;
    while (out <= value / 2)
        out *= 2;
    if (out > 256)
        out = 256;
    return out;
}

GPUFUN
int64_t synrad_total_energy_find_grid_index_direct_segment(
        double const value, const double* grid, int64_t size,
        int64_t is_log_spaced){

    if (value <= grid[0])
        return 0;
    if (value >= grid[size - 1])
        return size - 2;

    if (is_log_spaced){
        if (value < grid[1])
            return 0;
        double const position = (
            (log(value) - log(grid[1]))
            / (log(grid[size - 1]) - log(grid[1]))
            * (size - 2));
        int64_t i_low = 1 + (int64_t) floor(position);
        if (i_low < 0)
            i_low = 0;
        if (i_low > size - 2)
            i_low = size - 2;
        return i_low;
    }

    double const du = (grid[size - 1] - grid[0]) / (size - 1);
    int64_t i_low = (int64_t) floor((value - grid[0]) / du);
    if (i_low < 0)
        i_low = 0;
    if (i_low > size - 2)
        i_low = size - 2;
    return i_low;
}

GPUFUN
double synrad_total_energy_interpolate_segment(
        double const value,
        const double* grid,
        const double* table,
        int64_t offset,
        int64_t size,
        int64_t is_log_spaced){

    if (value <= grid[0])
        return table[offset];
    if (value >= grid[size - 1])
        return table[offset + size - 1];

    int64_t i_low = synrad_total_energy_find_grid_index_direct_segment(
        value, grid, size, is_log_spaced);
    if (i_low < 0)
        i_low = 0;
    if (i_low >= size - 1)
        i_low = size - 2;

    int64_t const i_high = i_low + 1;
    double const u_low = grid[i_low];
    double const u_high = grid[i_high];
    double w;
    if (is_log_spaced && u_low > 0.0 && value > 0.0){
        w = (log(value) - log(u_low)) / (log(u_high) - log(u_low));
    }
    else{
        w = (value - u_low) / (u_high - u_low);
    }
    return (
        (1.0 - w) * table[offset + i_low]
        + w * table[offset + i_high]);
}

GPUFUN
double synrad_total_energy_interpolate_log_table(
        double const u, const double* table){

    if (u < XTRACK_SYNRAD_TOTAL_ENERGY_TAIL_PROBABILITY_MAX){
        return synrad_total_energy_interpolate_segment(
            u,
            synrad_total_energy_left_u_grid,
            table,
            XTRACK_SYNRAD_TOTAL_ENERGY_LEFT_OFFSET,
            XTRACK_SYNRAD_TOTAL_ENERGY_LEFT_SIZE,
            1);
    }
    else if (u <= 1.0 - XTRACK_SYNRAD_TOTAL_ENERGY_TAIL_PROBABILITY_MAX){
        return synrad_total_energy_interpolate_segment(
            u,
            synrad_total_energy_center_u_grid,
            table,
            XTRACK_SYNRAD_TOTAL_ENERGY_CENTER_OFFSET,
            XTRACK_SYNRAD_TOTAL_ENERGY_CENTER_SIZE,
            0);
    }
    else{
        double const v = 1.0 - u;
        return synrad_total_energy_interpolate_segment(
            v,
            synrad_total_energy_right_v_grid,
            table,
            XTRACK_SYNRAD_TOTAL_ENERGY_RIGHT_OFFSET,
            XTRACK_SYNRAD_TOTAL_ENERGY_RIGHT_SIZE,
            1);
    }
}

GPUFUN
double synrad_gen_total_energy_normalized_from_log_table(
        LocalParticle *part, GPUGLMEM const double* table){

    // For each emitted fixed photon count table, the table stores
    // log(F_nphot^{-1}(u)), where F_nphot is the CDF of the sum of nphot
    // independent synchrotron-radiation photon energies normalized to the
    // critical energy. At runtime, a uniform random number u is drawn,
    // log(F^{-1}(u)) is interpolated on the shared probability grid, and exp()
    // turns it into one random sample of the total normalized energy loss.
    // This inverse-CDF sampling avoids generating each photon individually.
    if (table != 0){
        double const u = RandomUniform_generate(part);
        double const log_value = synrad_total_energy_interpolate_log_table(
            u, table);
        return exp(log_value);
    }

    return 0.0;
}

GPUFUN
double synrad_gen_total_energy_normalized_quantum_kick(
        LocalParticle *part, int64_t nphot){

    // Direct fixed-count tables cover the common low-count range. Counts above
    // the direct-table range remain table-based by combining high-count
    // power-of-two chunks and a final direct remainder. The probability grid
    // index is computed directly from the structured grid.
    double total = 0.0;
    int64_t nphot_left = nphot;

    while (nphot_left > XTRACK_SYNRAD_TOTAL_ENERGY_DIRECT_TABLE_MAX){
        int64_t const chunk = synrad_largest_power_of_two_leq(nphot_left);
        total += synrad_gen_total_energy_normalized_from_log_table(
            part, synrad_get_total_energy_log_table_power2(chunk));
        nphot_left -= chunk;
    }

    if (nphot_left > 0){
        total += synrad_gen_total_energy_normalized_from_log_table(
            part, synrad_get_total_energy_log_table_direct32(nphot_left));
    }

    return total;
}

GPUFUN
int64_t synrad_emit_total_energy_loss(LocalParticle *part, double B_T,
                            double lpath /* m */){

    if (fabs(B_T) < 1e-4)
        return 0;

    double const charge_ratio = LocalParticle_get_charge_ratio(part);
    double const mass_ratio = charge_ratio / LocalParticle_get_chi(part);
    double const mass = LocalParticle_get_mass0(part) * mass_ratio; // eV
    double const q = LocalParticle_get_q0(part) * charge_ratio; // e
    double const gamma0  = LocalParticle_get_gamma0(part);
    double const beta0  = LocalParticle_get_beta0(part);

    double const average_nphotons = synrad_average_number_of_photons(
        mass, q, beta0 * gamma0, B_T, lpath);
    int64_t const nphot = synrad_gen_photon_count(part, average_nphotons);

    if (nphot == 0)
        return 0;

    double const Q_coulomb = fabs(q) * QELEM;

    double const mass_kg = mass * QELEM / C_LIGHT / C_LIGHT;
    double const P0_J = mass_kg * beta0 * gamma0 * C_LIGHT;
    double const curv = B_T / P0_J * Q_coulomb;

    double const delta  = LocalParticle_get_delta(part);
    double gamma = gamma0 * (1 + delta); // Ultra-relativistic approximation

    // Convert the mass-normalized energy coordinates to physical energy.
    double const initial_energy = (LocalParticle_get_energy0(part)
        + LocalParticle_get_ptau(part)*LocalParticle_get_p0c(part)) * mass_ratio; // eV
    double energy_loss_total = 0.0; // eV

    double const c1 = 1.5 * 1.973269804593025e-07; // hbar * c = 1.973269804593025e-07 eV * m
    double const energy_critical = c1 * (gamma*gamma*gamma0) * curv; // eV
    energy_loss_total = synrad_gen_total_energy_normalized_quantum_kick(
        part, nphot) * energy_critical; // eV

    if (energy_loss_total >= initial_energy)
        energy_loss_total = initial_energy;

    LocalParticle_add_to_cumulative_radiated_energy(part, energy_loss_total);

    if (energy_loss_total >= initial_energy)
      LocalParticle_set_state(part, XT_LOST_ALL_E_IN_SYNRAD); // used to flag this kind of loss
    else{
      double const energy = initial_energy - energy_loss_total;
      double f_t = energy/initial_energy;
      LocalParticle_update_delta(part, (LocalParticle_get_delta(part)+1) * f_t - 1);
      LocalParticle_scale_px(part, f_t);
      LocalParticle_scale_py(part, f_t);
    }

    return nphot;
}

GPUFUN
int64_t synrad_emit_photons(LocalParticle *part, double B_T,
                            double lpath /* m */,
                            RecordIndex record_index,
                            SynchrotronRadiationRecordData record
                            ){

    if (fabs(B_T) < 1e-4)
        return 0;

    int64_t nphot = 0;

    double const charge_ratio = LocalParticle_get_charge_ratio(part);
    double const mass_ratio = charge_ratio / LocalParticle_get_chi(part);
    double const mass = LocalParticle_get_mass0(part) * mass_ratio; // eV
    double const q = LocalParticle_get_q0(part) * charge_ratio; // e
    double const gamma0  = LocalParticle_get_gamma0(part);
    double const beta0  = LocalParticle_get_beta0(part);

    double const Q_coulomb = fabs(q) * QELEM;

    double const mass_kg = mass * QELEM / C_LIGHT / C_LIGHT;
    double const P0_J = mass_kg * beta0 * gamma0 * C_LIGHT;
    double const curv = B_T / P0_J * Q_coulomb;

    double const delta  = LocalParticle_get_delta(part);
    double gamma = gamma0 * (1 + delta); // Ultra-relativistic approximation

    // Convert the mass-normalized energy coordinates to physical energy.
    double const initial_energy = (LocalParticle_get_energy0(part)
        + LocalParticle_get_ptau(part)*LocalParticle_get_p0c(part)) * mass_ratio; // eV
    double energy = initial_energy; // eV
    double radiated_energy = 0.; // eV
    double n = RandomExponential_generate(part); // path_length / mean_free_path;
    while (n < synrad_average_number_of_photons(mass, q, beta0 * gamma0, B_T, lpath)) {
        nphot++;
        double const c1 = 1.5 * 1.973269804593025e-07; // hbar * c = 1.973269804593025e-07 eV * m
        double const energy_critical = c1 * (gamma*gamma*gamma0) * curv; // eV
        double const energy_loss = synrad_gen_photon_energy_normalized(part) * energy_critical; // eV
        if (energy_loss >= energy) {
            radiated_energy += energy;
            energy = 0.0; // eV
            break;
        }
        radiated_energy += energy_loss;
        energy -= energy_loss; // eV
        // beta_gamma = sqrt(gamma*gamma-1); // that's how beta gamma is
        n += RandomExponential_generate(part);
        if (record){
          int64_t i_slot = RecordIndex_get_slot(record_index);
          // The returned slot id is negative if record is NULL or if record is full

          if (i_slot>=0){
              SynchrotronRadiationRecordData_set_photon_energy(record, i_slot,
                                                               energy_loss);
              SynchrotronRadiationRecordData_set_at_element(record, i_slot,
                                          LocalParticle_get_at_element(part));
              SynchrotronRadiationRecordData_set_at_turn(record, i_slot,
                                          LocalParticle_get_at_turn(part));
              SynchrotronRadiationRecordData_set_particle_id(record, i_slot,
                                          LocalParticle_get_particle_id(part));
              SynchrotronRadiationRecordData_set_particle_delta(record, i_slot,
                                          LocalParticle_get_delta(part));
          }
        }
    }

    LocalParticle_add_to_cumulative_radiated_energy(part, radiated_energy);

    if (energy <= 0.0)
      LocalParticle_set_state(part, XT_LOST_ALL_E_IN_SYNRAD); // used to flag this kind of loss
    else{
      //LocalParticle_add_to_energy(part, energy-initial_energy, 0);
      double f_t = energy/initial_energy;
      LocalParticle_update_delta(part, (LocalParticle_get_delta(part)+1) * f_t - 1);
      LocalParticle_scale_px(part, f_t);
      LocalParticle_scale_py(part, f_t);
    }

    return nphot;
}

#endif /* XTRACK_SYNRAD_SPECTRUM_H */
