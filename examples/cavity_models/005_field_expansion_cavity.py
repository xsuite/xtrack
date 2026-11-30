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
from pathlib import Path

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
NUM_KICKS       = 64
PROFILE_FILE    = 'data/illustrative_profile.dat'
N_HARMONICS     = 6
N_SLICES        = 64
X_START         = 1e-3                  # [m]

################################################################################
# Construct a smooth illustrative profile from sampled data
################################################################################
settings = dict(
    length      = LENGTH,
    voltage     = VOLTAGE,
    frequency   = FREQUENCY,
    phase       = PHASE,
    num_kicks   = NUM_KICKS)
sample_path = Path(__file__).resolve().parent / PROFILE_FILE
z, profile = np.loadtxt(sample_path, unpack = True)
settings['length'] = z[-1] - z[0]
cavity = xt.FieldExpansionCavity.from_samples(
    profile, num_harmonics = N_HARMONICS, calibration_beta = 1.,
    **settings)
reconstructed = np.real(
    np.exp(1j * z[:, None] * cavity.wave_numbers) @ cavity.amplitudes)
################################################################################
# Compare a sampled profile with the ideal two-wave cavity
################################################################################
# A Cavity's two waves have constant amplitudes between its faces; a
# FieldExpansionCavity follows the shape of a sampled field. The same voltage
# does not give the same transverse forces or the same gain along the way.
ideal = xt.Cavity(model = '_phase-resolved', **settings)
fig, axes = plt.subplots(3, 1, figsize = (8, 8), layout = 'constrained')
axes[0].plot(z, profile, label = 'Sampled envelope')
axes[0].plot(z, reconstructed, '--', label = 'Fourier reconstruction')
ideal_profile = np.cos(2 * np.pi * FREQUENCY * z / c)
axes[0].plot(z, ideal_profile, ':', label = 'Ideal standing wave')
axes[0].set(xlabel = 'Position from center [m]', ylabel = 'Relative axial profile')
print('Shaped and ideal cavity profiles\n'
      '--------------------------------')
print(f'Sampled-profile reconstruction difference: '
      f'{max(abs(profile - reconstructed)):.2e}')
outputs = []
for element, label, style in [
    (cavity, 'Sampled field', '-'), (ideal, 'Ideal two-wave field', '--'),
]:
    line = xt.Line(elements = {'rf': element})
    line.particle_ref = xt.Particles('electron', p0c = P0C)
    line.slice_thick_elements(
        [xt.Strategy(xt.Uniform(N_SLICES, mode = 'thick'),
                     element_type = type(element))], with_progress = False)
    particles = line.build_particles(x = X_START)
    line.track(particles, turn_by_turn_monitor = 'ONE_TURN_EBE')
    record = line.record_last_track
    outputs.append(particles)
    gain = (particles.energy[0] - line.particle_ref.energy0[0]) * 1e-6
    print(f'{label}: gain [MeV] = {gain:.6f}, '
          f'exit px = {particles.px[0]:.3e}')
    axes[1].plot(record.s[0], P0C * record.ptau[0] * 1e-6, style, label = label)
    axes[2].plot(record.s[0], record.px[0] * 1e6, style, label = label)
print(f'Exit px discrepancy: {outputs[1].px[0] - outputs[0].px[0]:.3e}')
axes[1].set(xlabel = 's [m]', ylabel = 'Energy gain [MeV]')
axes[2].set(xlabel = 's [m]', ylabel = 'px [1e-6]')
for ax in axes:
    ax.grid()
    ax.legend()
plt.show()
