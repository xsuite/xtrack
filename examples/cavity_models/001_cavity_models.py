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
from time import perf_counter

from scipy.constants import c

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
PHASE           = np.pi / 2             # [rad]
NUM_KICKS       = 64
X_SCAN          = np.linspace(-2e-3, 2e-3, 21)
N_REPEATS       = 10
N_SLICES        = 8
N_PARTICLES     = 2048
SEED            = 12345
SIGMA_X         = 1e-3                  # [m]
SIGMA_PX        = 1e-6                  # Normalized canonical momentum
SIGMA_ZETA      = 1e-3                  # [m]

################################################################################
# Define travelling and standing waves
################################################################################
# The field is a forward and a backward wave. Without the backward wave the
# pattern travels with the beam; with equal waves it stands, its nodes fixed.
settings = dict(
    length      = LENGTH,
    voltage     = VOLTAGE,
    frequency   = FREQUENCY,
    phase       = PHASE,
    num_kicks   = NUM_KICKS)

########################################
# Construct the two field configurations
########################################
travelling_cavity = xt.Cavity(
    model                   = '_phase-resolved',
    counter_wave_amplitude  = 0.,
    **settings)
standing_cavity = xt.Cavity(
    model                   = '_phase-resolved',
    counter_wave_amplitude  = 1.,
    **settings)

########################################
# Visualize the wave patterns at different times
########################################
# Normalized sketches: the pattern's motion, not the calibrated field.
z = np.linspace(-LENGTH / 2, LENGTH / 2, 201)
k = 2 * np.pi * FREQUENCY / c
fig, axes = plt.subplots(1, 2, figsize = (10, 4), layout = 'constrained')
for phase_time, label, style in [
    (0., 't = 0', '-'), (np.pi / 4, 't = T/8', '--'),
    (np.pi / 2, 't = T/4', ':'),
    (3 * np.pi / 4, 't = 3T/8', '-.'),
    (np.pi, 't = T/2', (0, (5, 2))),
]:
    axes[0].plot(z, np.cos(k * z - phase_time),
                 linestyle = style, label = label)
    axes[1].plot(z, np.cos(k * z) * np.cos(phase_time),
                 linestyle = style, label = label)
for ax, title in zip(axes, ['Travelling wave: moving pattern',
                            'Standing wave: fixed nodes']):
    ax.set(xlabel = 'Position from center [m]',
            ylabel = 'Normalized longitudinal field', title = title)
    ax.grid()
    ax.legend()

################################################################################
# Track the same distribution through each cavity
################################################################################
# The longitudinal field accelerates; the transverse fields, the faces' included,
# focus. Particles arriving early or late see other RF phases.
rng = np.random.default_rng(SEED)
launch = xt.Particles(
    'electron',
    p0c     = P0C,
    x       = rng.normal(0., SIGMA_X, N_PARTICLES),
    px      = rng.normal(0., SIGMA_PX, N_PARTICLES),
    zeta    = rng.normal(0., SIGMA_ZETA, N_PARTICLES))
fig, axes = plt.subplots(1, 3, sharex = True, sharey = True,
                         figsize = (12, 4), layout = 'constrained')
axes[0].scatter(launch.x * 1e3, launch.px * 1e6, s = 4, alpha = 0.5)
axes[0].set_title('Entrance distribution')
print('Travelling and standing cavities\n'
      '--------------------------------')
for ax, cavity, label in [
    (axes[1], travelling_cavity, 'Travelling wave'),
    (axes[2], standing_cavity, 'Standing wave'),
]:
    particles = launch.copy()
    cavity.track(particles)
    gain = (particles.energy - launch.energy) * 1e-6
    print(f'{label}: mean gain [MeV] = {np.mean(gain):.5f}, '
          f'rms px [1e-6] = {np.std(particles.px) * 1e6:.3f}')
    ax.scatter(particles.x * 1e3, particles.px * 1e6, s = 4, alpha = 0.5)
    ax.set_title(label + ' exit')
for ax in axes:
    ax.set_xlabel('x [mm]')
    ax.grid()
axes[0].set_ylabel('px [1e-6]')

################################################################################
# Choose an approximation for the same standing-wave field
################################################################################
# adaptive: the energy kick alone, without the transverse RF field.
# phase-resolved: the motion in the radially expanded field, its faces included.
# phase-averaged: averaged over the RF phase; small energy change per cell.
# paraxial: the field to second order in the offset.
models = ['adaptive', '_phase-resolved', '_phase-averaged',
          '_phase-resolved-paraxial']
x = X_SCAN
results = []
times = []
for model in models:
    cavity = xt.Cavity(model = model, counter_wave_amplitude = 1, **settings)
    probes = xt.Particles('electron', p0c = P0C, x = x)
    cavity.track(probes.copy())
    durations = []
    for repeat in range(N_REPEATS):
        particles = probes.copy()
        start = perf_counter()
        cavity.track(particles)
        durations.append(perf_counter() - start)
    times.append(np.median(durations))
    results.append(particles)
reference = results[1]
print('\nStanding-wave approximations\n----------------------------')
for model, elapsed, particles in zip(models, times, results):
    print(f'{model}: warmed median [ms] = {elapsed * 1e3:.3f}, '
          f'max |px - px phase-resolved| = {np.max(abs(particles.px - reference.px)):.3e}')
fig, axes = plt.subplots(1, 2, layout = 'constrained', figsize = (10, 4))
for index, (model, particles) in enumerate(zip(models, results)):
    style = ['-', '--', ':', '-.'][index]
    axes[0].plot(particles.x * 1e3, particles.px * 1e6,
                 linestyle = style, label = model.lstrip('_'))
    if model != 'adaptive':
        axes[1].plot(x * 1e3, (particles.px - reference.px) * 1e9,
                     linestyle = style, label = model.lstrip('_'))
axes[0].set(xlabel = 'Exit x [mm]', ylabel = 'Exit px [1e-6]')
axes[1].set(xlabel = 'Entrance x [mm]',
            ylabel = 'RF model px difference [1e-9]')
for ax in axes:
    ax.grid()
    ax.legend(fontsize = 'small')

################################################################################
# Compare the frozen approximation on its supported travelling wave
################################################################################
# The frozen approximation follows one wave moving with the nominal particle.
settings['counter_wave_amplitude'] = 0.
travelling = []
for model in ['_phase-resolved', '_phase-resolved-frozen']:
    particles = xt.Particles('electron', p0c = P0C, x = x)
    xt.Cavity(model = model, **settings).track(particles)
    travelling.append(particles)
print('\nTravelling-wave frozen approximation\n'
      '-------------------------------------')
print(f'Maximum px difference: '
      f'{np.max(abs(travelling[1].px - travelling[0].px)):.3e}')

################################################################################
# Observe intermediate positions with thick slices
################################################################################
# Thick slices are observation planes in the parent's field; they add no
# faces. Thin slicing is not supported.
settings.pop('counter_wave_amplitude')
line = xt.Line(elements = {
    'rf': xt.Cavity(model = '_phase-resolved', **settings)})
line.particle_ref = xt.Particles('electron', p0c = P0C)
whole = line.build_particles(x = 1e-3)
line.track(whole)
sliced = line.copy()
sliced.discard_tracker()
sliced.slice_thick_elements(
    [xt.Strategy(xt.Uniform(N_SLICES, mode = 'thick'),
                 element_type = xt.Cavity)],
    with_progress = False)
particles = sliced.build_particles(x = 1e-3)
sliced.track(particles)
print('\nWhole and sliced cavity\n-----------------------')
print(f'Exit x difference [m]: {particles.x[0] - whole.x[0]:.2e}')
print(f'Exit energy difference [eV]: '
      f'{particles.energy[0] - whole.energy[0]:.2e}')
plt.show()
