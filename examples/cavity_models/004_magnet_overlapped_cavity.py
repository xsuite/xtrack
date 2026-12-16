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
K1L             = 0.1                   # Integrated normal quad [m^-1]
KS              = 3.0                   # Solenoid strength [m^-1]

N_PARTICLES     = 1024
SEED            = 12345
SIGMA_X         = 1e-3                  # [m]
DIVERGENCE      = 0.002                 # px/x and py/y [m^-1]
DRIFT_LENGTH    = 2.0                   # Observation plane distance [m]

################################################################################
# Prepare an outward-moving particle distribution
################################################################################
rng = np.random.default_rng(SEED)
x = rng.normal(0., SIGMA_X, N_PARTICLES)
y = rng.normal(0., SIGMA_X, N_PARTICLES)
launch = xt.Particles('electron', p0c = P0C,
                      x = x, y = y, px = DIVERGENCE * x, py = DIVERGENCE * y)
fig, axes = plt.subplots(2, 2, figsize = (10, 8), layout = 'constrained')
axes[0, 0].scatter(x * 1e3, y * 1e3, s = 2)
axes[0, 0].set_title('Entrance distribution')
print('Transport to the same downstream plane\n'
      '--------------------------------------')

################################################################################
# Compare RF only, quadrupole focusing and solenoid focusing
################################################################################
for k1l, ks, label in [
    (0., 0., 'RF only'), (K1L, 0., 'RF + quadrupole'), (0., KS, 'RF + solenoid'),
]:
    line = xt.Line(elements = {
        'combined': xt.MagnetOverlappedCavity(
            model       = '_phase-resolved',
            length      = LENGTH,
            voltage     = VOLTAGE,
            frequency   = FREQUENCY,
            phase       = PHASE,
            num_kicks   = NUM_KICKS,
            knl         = [0., k1l],
            ks          = ks),
        'drift': xt.Drift(length = DRIFT_LENGTH)})
    particles = launch.copy()
    line.track(particles, turn_by_turn_monitor = 'ONE_TURN_EBE')
    record = line.record_last_track
    print(f'{label}: rms x/y at observation [mm] = '
          f'{np.std(particles.x) * 1e3:.3f}, {np.std(particles.y) * 1e3:.3f}')
    axes[0, 1].scatter(particles.x * 1e3, particles.y * 1e3,
                       s = 2, alpha = 0.25, label = label)
    axes[1, 0].plot(record.s[0], np.std(record.x, axis = 0) * 1e3,
                    'o-', label = label)
    axes[1, 1].plot(record.s[0], np.std(record.y, axis = 0) * 1e3,
                    'o-', label = label)
# A quadrupole focuses one plane and defocuses the other; a solenoid couples
# and focuses both.
for ax in axes[0]:
    ax.set(xlabel = 'x [mm]', ylabel = 'y [mm]', aspect = 'equal')
axes[0, 1].set_title('After cavity and downstream drift')
axes[1, 0].set(xlabel = 's [m]', ylabel = 'Rms x [mm]')
axes[1, 1].set(xlabel = 's [m]', ylabel = 'Rms y [mm]')
for ax in axes.flat:
    ax.grid()
axes[0, 1].legend(markerscale = 3)
axes[1, 0].legend()
plt.show()
