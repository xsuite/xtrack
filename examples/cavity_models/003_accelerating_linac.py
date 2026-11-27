# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

################################################################################
# EXPERIMENTAL
################################################################################
# The RF models are experimental; their interfaces may change.

################################################################################
# Required packages
################################################################################
from scipy.constants import c

import matplotlib.pyplot as plt
import numpy as np
import xtrack as xt

################################################################################
# User parameters
################################################################################
P0C             = 100e6                 # Electron reference momentum [eV/c]
LENGTH          = 0.3                   # [m]
VOLTAGE         = 1e6                   # [V]
FREQUENCY       = 1e9                   # [Hz]
PHASE           = np.pi / 2             # [rad]
NUM_KICKS       = 32
N_CAVITIES      = 3
DRIFT_LENGTH    = 0.2                   # [m]
K1              = 0.8                   # Quadrupole gradient [m^-2]
QUAD_LENGTH     = 0.1                   # [m]
NEMITT          = 1e-6                  # [m]
X_START         = np.array([-1e-3, 0., 1e-3])

################################################################################
# Build the same linac with reference-update markers after each cavity
################################################################################
reference = xt.Particles('electron', p0c = P0C)
elements = {}
for index in range(N_CAVITIES):
    location = index * (LENGTH + DRIFT_LENGTH + QUAD_LENGTH)
    elements[f'rf.{index}'] = xt.Cavity(
        length          = LENGTH,
        voltage         = VOLTAGE,
        frequency       = FREQUENCY,
        phase           = PHASE - 2 * np.pi * FREQUENCY * location
                          / (reference.beta0[0] * c),
        absolute_time   = True,
        model           = '_phase-resolved',
        num_kicks       = NUM_KICKS)
    elements[f'ref.{index}'] = xt.ReferenceEnergyIncrease(Delta_p0c = 0.)
    elements[f'quad.{index}'] = xt.Quadrupole(
        length = QUAD_LENGTH, k1 = (-1)**index * K1)
    elements[f'drift.{index}'] = xt.Drift(length = DRIFT_LENGTH)
elements['exit'] = xt.Marker()
fixed = xt.Line(elements = elements, particle_ref = reference)
updated = fixed.copy()

################################################################################
# Determine a common reference programme from the on-axis pilot
################################################################################
# The same RF and quadrupole fields: k1 is scaled to the local reference.
updated.build_tracker()
pilot = reference.copy()
for index in range(N_CAVITIES):
    updated.track(pilot, ele_start = f'rf.{index}', ele_stop = f'ref.{index}')
    target_p0c = pilot.p0c[0] * (1 + pilot.delta[0])
    updated[f'ref.{index}'].Delta_p0c = target_p0c - pilot.p0c[0]
    updated[f'quad.{index}'].k1 = (-1)**index * K1 * P0C / target_p0c
    updated.track(pilot, ele_start = f'ref.{index}',
                  ele_stop = f'rf.{index + 1}' if index + 1 < N_CAVITIES
                  else 'exit')

################################################################################
# Track identical launches with and without reference increases
################################################################################
results = []
fig, axes = plt.subplots(3, 1, sharex = True, figsize = (9, 8),
                         layout = 'constrained')
print('Fixed and increasing reference momentum\n'
      '---------------------------------------')
for line, label, style in [(fixed, 'Fixed reference', '-'),
                            (updated, 'Increasing reference', '--')]:
    particles = line.build_particles(x = X_START)
    line.track(particles, turn_by_turn_monitor = 'ONE_TURN_EBE')
    record = line.record_last_track
    results.append(particles)
    print(f'{label}: final p0c [MeV/c] = {particles.p0c[1] * 1e-6:.6f}, '
          f'delta = {particles.delta[1]:.6f}')
    print('Final energies [MeV]:', np.round(particles.energy * 1e-6, 6))
    # Monitor stores local p0c and ptau: E=E0+p0c*ptau.
    energy = np.sqrt(record.p0c[1]**2 + reference.mass0**2)
    energy += record.p0c[1] * record.ptau[1]
    axes[0].plot(record.s[1], energy * 1e-6, style, label = label)
    axes[1].plot(record.s[1], record.p0c[1] * 1e-6, style, label = label)
    axes[2].plot(record.s[1], record.delta[1], style, label = label)
difference = results[1].energy - results[0].energy
print(f'Maximum physical energy difference [eV]: {max(abs(difference)):.3e}')
print(f'Maximum exit x difference [m]: '
      f'{max(abs(results[1].x - results[0].x)):.3e}')
axes[0].set_ylabel('Pilot energy [MeV]')
axes[1].set_ylabel('Reference momentum [MeV/c]')
axes[2].set(xlabel = 's [m]', ylabel = 'Pilot delta')
for ax in axes:
    ax.grid()
    ax.legend()

################################################################################
# Propagate open optics through both lines
################################################################################
# With a fixed reference the coordinates' momenta grow with the energy, so its
# beta functions carry the adiabatic damping, p0c / p; with the reference
# increased they are the conventional ones. The beam sizes are physical in the
# fixed-reference line, whose emittance stays at the entrance energy's.
fig, axes = plt.subplots(3, 1, sharex = True, figsize = (9, 8),
                         layout = 'constrained')
for line, label, style in [(fixed, 'Fixed reference', '-'),
                            (updated, 'Increasing reference', '--')]:
    tw = line.twiss(
        method  = '6d',
        betx    = 5.,
        bety    = 5.,
        start   = xt.START,
        end     = xt.END)
    print(f'{label}: exit betx, bety [m] = {tw.betx[-1]:.4f}, {tw.bety[-1]:.4f}')
    axes[0].plot(tw.s, tw.betx, style, label = label)
    axes[1].plot(tw.s, tw.bety, style, label = label)
    if line is fixed:
        beam = tw.get_beam_covariance(nemitt_x = NEMITT, nemitt_y = NEMITT)
        axes[2].plot(tw.s, beam.sigma_x * 1e3, label = 'Horizontal')
        axes[2].plot(tw.s, beam.sigma_y * 1e3, '--', label = 'Vertical')
axes[0].set_ylabel('betx [m]')
axes[1].set_ylabel('bety [m]')
axes[2].set(xlabel = 's [m]', ylabel = 'Rms beam size [mm]')
for ax in axes:
    ax.grid()
    ax.legend()
plt.show()
