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
KS              = 0.5                   # Solenoid strength [m^-1]
X_START         = 1e-3                  # [m]
N_SLICES        = 32

################################################################################
# Follow spin through RF and an overlapping solenoid
################################################################################
settings = dict(
    length      = LENGTH,
    voltage     = VOLTAGE,
    frequency   = FREQUENCY,
    phase       = PHASE,
    num_kicks   = NUM_KICKS)
fig, axes = plt.subplots(2, 1, sharex = True, figsize = (8, 6),
                         layout = 'constrained')
print('Spin transport\n--------------')
for ks, label, style in [(0., 'RF only', '--'), (KS, 'RF and solenoid', '-')]:
    line = xt.Line(elements = {'rf': xt.MagnetOverlappedCavity(
        model = '_phase-resolved', ks = ks, **settings)})
    line.particle_ref = xt.Particles('electron', p0c = P0C)
    line.slice_thick_elements(
        [xt.Strategy(xt.Uniform(N_SLICES, mode = 'thick'),
                     element_type = xt.MagnetOverlappedCavity)],
        with_progress = False)
    line.configure_spin(True)
    particles = line.build_particles(
        x = X_START, spin_x = 1., spin_y = 0., spin_z = 0.)
    line.track(particles, turn_by_turn_monitor = 'ONE_TURN_EBE')
    record = line.record_last_track
    norm = np.sqrt(particles.spin_x[0]**2 + particles.spin_y[0]**2
                   + particles.spin_z[0]**2)
    print(f'{label}: spin = ({particles.spin_x[0]:.6f}, '
          f'{particles.spin_y[0]:.6f}, {particles.spin_z[0]:.6f}), '
          f'|S| = {norm:.9f}')
    # Transverse azimuth shows the static solenoid contribution.
    azimuth = np.unwrap(np.arctan2(record.spin_y[0], record.spin_x[0]))
    axes[0].plot(record.s[0], azimuth * 1e3, style, label = label)
    axes[1].plot(record.s[0], record.spin_z[0] * 1e6, style, label = label)
axes[0].set_ylabel('Spin azimuth [mrad]')
axes[1].set(xlabel = 's [m]', ylabel = 'Longitudinal spin [1e-6]')
for ax in axes:
    ax.grid()
    ax.legend()
plt.show()
