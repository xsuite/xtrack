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
from scipy.constants import c
import xtrack as xt

################################################################################
# User parameters
################################################################################
P0C                 = 20e9              # Electron reference momentum [eV/c]
LENGTH              = 0.3               # [m]
VOLTAGE             = 1e6               # [V]
FREQUENCY           = 1e9               # [Hz]
PHASE               = np.pi / 2         # [rad]
NUM_KICKS           = 32
VOLTAGE_SCAN        = VOLTAGE * np.array([0.25, 0.5, 1., 2.])
N_PARTICLES         = 65536
X_START             = 1e-3              # [m]
K1L                 = 0.5               # [m^-1]
RECORD_CAPACITY     = 100000
PHOTON_LOW_QUANTILE = 0.01              # Omit softest 1% from spectrum display

################################################################################
# Build a cavity with an overlapping quadrupole field
################################################################################
line = xt.Line(elements = {
    'rf': xt.MagnetOverlappedCavity(
        model       = '_phase-resolved',
        length      = LENGTH,
        voltage     = VOLTAGE,
        frequency   = FREQUENCY,
        phase       = PHASE,
        num_kicks   = NUM_KICKS,
        knl         = [0., K1L])},
    particle_ref = xt.Particles('electron', p0c = P0C))
line.build_tracker()
print('Operating point\n---------------')
print('Element: MagnetOverlappedCavity; standing-wave RF and normal quadrupole.')
print(f'Electron reference momentum [GeV/c]: {P0C * 1e-9:g}')
print(f'Length [m]: {LENGTH:g}; voltage [MV]: {VOLTAGE * 1e-6:g}; '
      f'frequency [GHz]: {FREQUENCY * 1e-9:g}')
print(f'Entrance x [mm]: {X_START * 1e3:g}; integrated k1 [m^-1]: {K1L:g}')
print(f'Nominal accelerating gain / reference energy: '
      f'{VOLTAGE / line.particle_ref.energy0[0]:.2e}')

################################################################################
# Record the mean emitted energy with each field configuration
################################################################################
# With this flag, the record contains mean loss steps rather than photons.
line.configure_radiation(model = 'mean')
line.tracker.track_flags.XS_FLAG_SR_RECORD_MEAN = True
mean_losses = {}
print('\nMean radiation by field configuration\n'
      '-------------------------------------')
for voltage, k1l, label in [
    (VOLTAGE, 0., 'RF only'), (0., K1L, 'Quadrupole only'),
    (VOLTAGE, K1L, 'RF + quadrupole'),
]:
    line['rf'].voltage = voltage
    line['rf'].knl[1] = k1l
    record = line.start_internal_logging_for_elements_of_type(
        xt.MagnetOverlappedCavity, capacity = 4 * NUM_KICKS)
    particles = line.build_particles(x = X_START)
    line.track(particles)
    mean_losses[label] = np.sum(record.photon_energy)
    line.stop_internal_logging_for_elements_of_type(xt.MagnetOverlappedCavity)
    print(f'{label}: mean emitted energy [eV] = {mean_losses[label]:.6f}')
# The total force enters coherently, and each configuration follows its own
# orbit, so the losses need not add exactly.

################################################################################
# Vary RF voltage while keeping the other RF-only settings fixed
################################################################################
# The RF's radiated power goes as the square of its field.
line['rf'].knl[1] = 0.
rf_losses = []
print('\nRF-only voltage scan\n--------------------')
for voltage in VOLTAGE_SCAN:
    line['rf'].voltage = voltage
    record = line.start_internal_logging_for_elements_of_type(
        xt.MagnetOverlappedCavity, capacity = 4 * NUM_KICKS)
    particles = line.build_particles(x = X_START)
    line.track(particles)
    rf_losses.append(np.sum(record.photon_energy))
    line.stop_internal_logging_for_elements_of_type(xt.MagnetOverlappedCavity)
    print(f'Voltage [MV]: {voltage * 1e-6:.2f}; '
          f'mean emitted energy [eV]: {rf_losses[-1]:.6f}')
fig, ax = plt.subplots(layout = 'constrained', figsize = (8, 5))
ax.plot(VOLTAGE_SCAN * 1e-6, rf_losses, 'o-', label = 'Tracked RF-only mean')
ax.plot(VOLTAGE_SCAN * 1e-6,
        mean_losses['RF only'] * (VOLTAGE_SCAN / VOLTAGE)**2,
        '--', label = 'Voltage-squared guide')
ax.set(title = 'RF radiation at fixed beam momentum and cavity geometry',
       xlabel = 'Cavity voltage [MV]', ylabel = 'Mean emitted energy [eV]',
       xscale = 'log', yscale = 'log')
ax.legend()
ax.grid()

################################################################################
# Record individual photons from static, RF and combined fields
################################################################################
# Photon energies follow the local synchrotron spectrum of the total transverse
# force, not the resolved spectrum of a weak periodic RF wave.
line['rf'].voltage = 0.
line['rf'].knl[1] = K1L
k = 2 * np.pi * FREQUENCY / c
rf_line = xt.Line(elements = [xt.FieldExpansionCavity(
    length = 21 * np.pi / (2 * k), voltage = 30e6 / k,
    frequency = FREQUENCY, phase = 0., num_kicks = 128,
    wave_numbers = [-k], amplitudes = [1.], field_table_points = 0)],
    particle_ref = line.particle_ref.copy())
rf_line.build_tracker()
rf_line.configure_radiation(model = 'mean')
rf_line.tracker.track_flags.XS_FLAG_SR_RECORD_MEAN = True
record = rf_line.start_internal_logging_for_elements_of_type(
    xt.FieldExpansionCavity, capacity = 256)
particles = rf_line.build_particles(x = 3e-3)
rf_line.track(particles)
mean_losses['Backward RF (local spectrum)'] = np.sum(record.photon_energy)
rf_line.stop_internal_logging_for_elements_of_type(xt.FieldExpansionCavity)

photon_samples = {}
print('\nQuantum ensembles\n-----------------')
for ensemble_line, element_type, x, label in [
    (line, xt.MagnetOverlappedCavity, X_START, 'Quadrupole only'),
    (line, xt.MagnetOverlappedCavity, X_START, 'RF + quadrupole'),
    (rf_line, xt.FieldExpansionCavity, 3e-3, 'Backward RF (local spectrum)'),
]:
    if label == 'RF + quadrupole':
        ensemble_line['rf'].voltage = VOLTAGE
    ensemble_line.tracker.track_flags.XS_FLAG_SR_RECORD_MEAN = False
    ensemble_line.configure_radiation(model = 'quantum')
    record = ensemble_line.start_internal_logging_for_elements_of_type(
        element_type, capacity = RECORD_CAPACITY)
    particles = ensemble_line.build_particles(x = np.full(N_PARTICLES, x))
    ensemble_line.track(particles)
    assert np.all(particles.state == 1)
    populated = record.photon_energy > 0
    photons = record.photon_energy[populated].copy()
    photon_ids = record.particle_id[populated]
    if len(photons) == RECORD_CAPACITY:
        raise RuntimeError('Photon record is full; increase RECORD_CAPACITY.')
    photon_samples[label] = photons
    # Each electron's photons summed; those emitting none stay at zero.
    emitted_energy = np.bincount(
        photon_ids, weights = photons, minlength = N_PARTICLES)
    if label == 'Backward RF (local spectrum)':
        rf_emission = emitted_energy
    standard_error = np.std(emitted_energy, ddof = 1) / np.sqrt(N_PARTICLES)
    print(f'{label}: {N_PARTICLES} electrons; {len(photons)} recorded photons')
    print(f'  Mean emitted energy [eV]: '
          f'{np.mean(emitted_energy):.3f} +/- {standard_error:.3f}')
    ensemble_line.stop_internal_logging_for_elements_of_type(element_type)

################################################################################
# Inspect the electron ensemble: one entry per incident electron
################################################################################
print('\nEnergy emitted by each electron: Backward RF (local spectrum)\n'
      '-----------------------------------------------')
print(f'Electrons emitting no photons: {np.count_nonzero(rf_emission == 0)}')
print(f'Electrons emitting photons: {np.count_nonzero(rf_emission > 0)}')
fig, ax = plt.subplots(layout = 'constrained', figsize = (8, 5))
ax.hist(rf_emission * 1e-3, bins = 35, alpha = 0.7,
        label = 'Quantum ensemble')
ax.axvline(mean_losses['Backward RF (local spectrum)'] * 1e-3,
           color = 'C1', linestyle = '--', label = 'Mean-radiation prediction')
ax.set(title = 'Backward RF (local spectrum): one entry per electron',
       xlabel = 'Total emitted photon energy per electron [keV]',
       ylabel = 'Electrons per bin', yscale = 'log')
ax.legend()
ax.grid()

################################################################################
# Inspect photon energies: one entry per emitted photon
################################################################################
# One entry per photon, in the same logarithmic bins for both ensembles.
# All these spectra are local synchrotron approximations; the critical energy
# depends on the total transverse Lorentz force.
all_photons = np.concatenate(list(photon_samples.values())) * 1e-3
photon_min = np.quantile(all_photons, PHOTON_LOW_QUANTILE)
photon_bins = np.geomspace(photon_min, all_photons.max(), 46)
print('\nPhoton energy distributions\n---------------------------')
print(f'Display lower limit [keV]: {photon_min:.3e} '
      f'(pooled {100 * PHOTON_LOW_QUANTILE:g}% quantile).')
fig, ax = plt.subplots(layout = 'constrained', figsize = (8, 5))
for label, color, style in [
    ('Backward RF (local spectrum)', 'C0', '-'), ('Quadrupole only', 'C1', '--'),
    ('RF + quadrupole', 'C2', '-.'),
]:
    ax.hist(photon_samples[label] * 1e-3, bins = photon_bins,
            histtype = 'step', color = color, linestyle = style, label = label)
ax.set(title = 'Photon energies: local synchrotron approximation',
       xlabel = 'Photon energy [keV]', ylabel = 'Photons per bin',
       xscale = 'log', yscale = 'log')
ax.legend()
ax.grid()
plt.show()
