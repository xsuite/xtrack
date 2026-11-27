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
NUM_KICKS       = 64
N_CELLS         = 3
BETA_SCAN       = np.linspace(0.45, 0.95, 11)
PHASE_SCAN      = np.linspace(-np.pi, np.pi, 25)
COUNTER_PHASE   = 0.4                   # Backward-wave phase [rad]

################################################################################
# Add a reflected wave and inspect its spatial modulation
################################################################################
# The backward wave's amplitude r and phase set the modulation of the field.
settings = dict(
    length      = LENGTH,
    voltage     = VOLTAGE,
    frequency   = FREQUENCY,
    phase       = PHASE,
    num_kicks   = NUM_KICKS)
z = np.linspace(-LENGTH / 2, LENGTH / 2, 401)
k = 2 * np.pi * FREQUENCY / c
fig, ax = plt.subplots(figsize = (8, 4), layout = 'constrained')
for ratio, label in [(0., 'Travelling'), (0.5, 'Partially reflected'),
                      (1., 'Standing')]:
    # Divided by 1 + r for a unit maximum.
    phasor = (np.exp(1j * k * z)
              + ratio * np.exp(-1j * (k * z + COUNTER_PHASE)))
    ax.plot(z, abs(phasor) / (1 + ratio), label = label + f' (r={ratio:g})')
ax.set(xlabel = 'Position from center [m]',
        ylabel = 'Normalized field amplitude',
        title = 'Reflection creates fixed amplitude modulation')
ax.grid()
ax.legend()
print('Reflected-wave configuration\n----------------------------')
print(f'Backward-wave phase [rad]: {COUNTER_PHASE:g}')

################################################################################
# Scan the reference particle arrival phase
################################################################################
# voltage sets the integrated crest gain per unit of absolute reference charge
# at the design speed in the constant-speed limit, not a peak field.
cavity = xt.Cavity(
    model                   = '_phase-resolved',
    counter_wave_amplitude  = 1.,
    counter_wave_phase      = COUNTER_PHASE,
    **settings)
gains = []
for phase in PHASE_SCAN:
    cavity.phase = phase
    particles = xt.Particles('electron', p0c = P0C)
    energy = particles.energy[0]
    cavity.track(particles)
    gains.append((particles.energy[0] - energy) * 1e-6)
print('\nRF phase and energy gain\n------------------------')
print(f'Peak sampled energy gain [MeV]: {max(gains):.4f}')
fig, ax = plt.subplots(figsize = (8, 4), layout = 'constrained')
ax.plot(PHASE_SCAN, gains, 'o-', label = 'Tracked standing wave')
ax.plot(PHASE_SCAN, VOLTAGE * np.sin(PHASE_SCAN) * 1e-6, '--',
        label = 'Calibrated sinusoidal gain')
ax.set(xlabel = 'Arrival phase [rad]', ylabel = 'Energy gain [MeV]')
ax.grid()
ax.legend()

################################################################################
# Match cell geometry to particle velocity
################################################################################
# n_cells sets kz = pi n_cells / length, so the wave's phase velocity omega/kz.
# A 1 kV gain keeps each proton's speed nearly constant through the cavity.
beta_sync = 2 * FREQUENCY * LENGTH / (N_CELLS * c)
velocity_gain = []
for beta in BETA_SCAN:
    probe = xt.Particles(
        'proton', p0c = xt.PROTON_MASS_EV * beta / np.sqrt(1 - beta**2))
    cavity = xt.Cavity(
        model = '_phase-resolved', n_cells = N_CELLS,
        **{**settings, 'voltage': 1000.})
    initial_energy = probe.energy[0]
    cavity.track(probe)
    velocity_gain.append((probe.energy[0] - initial_energy) / 1000.)
print('\nCell synchronism\n----------------')
print(f'Pi-mode cells: {N_CELLS}')
print(f'Cell synchronous beta: {beta_sync:.4f}')
fig, ax = plt.subplots(figsize = (8, 4), layout = 'constrained')
ax.plot(BETA_SCAN / beta_sync, velocity_gain, 'o-', label = 'Tracked gain')
ax.axvline(1., linestyle = '--', color = 'C1',
           label = 'Forward wave synchronous with particle')
ax.set(xlabel = 'Particle beta / cell synchronous beta',
        ylabel = 'Energy gain / voltage [eV/V]',
        title = 'The field geometry is fixed; only the probe velocity changes')
ax.grid()
ax.legend()

################################################################################
# Show why off-design particles slip in RF phase
################################################################################
distance = np.linspace(0, LENGTH, 101)
fig, ax = plt.subplots(figsize = (8, 4), layout = 'constrained')
for beta in [0.5, beta_sync, 0.85]:
    slip = (2 * np.pi * FREQUENCY / (beta * c)
            - np.pi * N_CELLS / LENGTH) * distance
    ax.plot(distance, slip, label = f'beta = {beta:.3f}')
    print(f'beta {beta:.3f}: forward-wave phase slip [rad] = {slip[-1]:+.3f}')
ax.set(xlabel = 'Distance from entrance [m]',
        ylabel = 'Forward-wave phase slip [rad]',
        title = 'Design velocity preserves the forward-wave phase')
ax.grid()
ax.legend()
plt.show()
