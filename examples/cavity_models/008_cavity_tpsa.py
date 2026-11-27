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
import xtrack.tpsa as xtpsa

import matplotlib.pyplot as plt
import numpy as np
import xtrack as xt

################################################################################
# User parameters
################################################################################
P0C             = 20e6                 # Electron reference momentum [eV/c]
LENGTH          = 0.3                   # [m]
VOLTAGE         = 1e6                   # [V]
FREQUENCY       = 1e9                   # [Hz]
PHASE           = 1.0                   # [rad]
NUM_KICKS       = 64
ZETA_SCAN       = np.linspace(-0.02, 0.02, 41)

################################################################################
# Build local polynomial maps around the reference arrival time
################################################################################
# A first-order map keeps the slope of the RF kick; a third-order one also its
# curvature. Both are expansions about zeta = 0.
# The maps here are relative-phase maps. Absolute-time standalone maps with a
# fixed frequency also preserve the longitudinal position between elements.
cavity = xt.Cavity(
    model       = '_phase-resolved',
    length      = LENGTH,
    voltage     = VOLTAGE,
    frequency   = FREQUENCY,
    phase       = PHASE,
    num_kicks   = NUM_KICKS)
maps = []
for order in [1, 3]:
    transfer = xtpsa.ParticlesTpsa(
        order = order, pdg_id_0 = 'electron', p0c = P0C)
    cavity.track(transfer)
    maps.append(transfer)

################################################################################
# Track arrival-time offsets directly
################################################################################
particles = xt.Particles('electron', p0c = P0C, zeta = ZETA_SCAN)
entrance_energy = particles.energy.copy()
cavity.track(particles)
gain = (particles.energy - entrance_energy) * 1e-6
fig, axes = plt.subplots(2, 1, sharex = True, figsize = (8, 6),
                         layout = 'constrained')
axes[0].plot(ZETA_SCAN * 1e3, gain, 'o', label = 'Particle tracking')
print('Local maps of RF acceleration\n-----------------------------')

################################################################################
# Evaluate the maps along the same one-coordinate scan
################################################################################
for order, transfer in zip([1, 3], maps):
    # Only zeta varies: keep the monomials of delta in zeta alone.
    coefficients = transfer.coords[5].monomial_coeffs(tol = 0.)
    delta = np.array([
        sum(coefficient * value**powers[4]
            for powers, coefficient in coefficients.items()
            if not any(powers[:4]) and powers[5] == 0)
        for value in ZETA_SCAN])
    energy = np.sqrt((P0C * (1 + delta))**2 + xt.ELECTRON_MASS_EV**2)
    predicted_gain = (energy - entrance_energy) * 1e-6
    error = (energy - particles.energy) * 1e-3
    axes[0].plot(ZETA_SCAN * 1e3, predicted_gain,
                 '--' if order == 1 else '-', label = f'Order {order}')
    axes[1].plot(ZETA_SCAN * 1e3, error, label = f'Order {order}')
    print(f'Order {order}: maximum energy error [keV] = '
          f'{np.max(abs(error)):.6f}')
axes[0].set_ylabel('Energy gain [MeV]')
axes[1].set(xlabel = 'Entrance zeta [mm]', ylabel = 'Energy prediction error [keV]')
for ax in axes:
    ax.grid()
    ax.legend()
plt.show()
