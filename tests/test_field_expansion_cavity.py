# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #
"""FieldExpansionCavity: Cavity as its special case, and fields of many harmonics
against the Lorentz force."""
import numpy as np
import pytest
from scipy.constants import c as clight
from xobjects.test_helpers import allow_kernel_compilation

import xobjects as xo
from xobjects.test_helpers import for_all_test_contexts

import xtrack as xt
from xtrack._temp.lorentz_reference import HarmonicField, LorentzIntegrator

# TESLA 9-cell on-axis field, Fourier cosine series over 1.31879807 m (PRST-AB 3, 092001).
TESLA = np.array([
    0.1644024074311037, -0.1324009958969339, 4.3443060026047219e-2, 8.5602654094946495e-2,
    -0.2433578169042885, 0.5297150596779437, 0.7164884680963959, -5.2579522442877296e-3,
    -5.5025369142193678e-2, 4.6845673335028933e-2, -2.3279346335638568e-2, 4.0800777539657775e-3,
    4.1378326533752169e-3, -2.5040533340490805e-3, -4.0654981400000964e-3, 9.6630592067498289e-3,
    -8.5275895985990214e-3, -5.8078747006425020e-2, -2.4044337836660403e-2, 1.0968240064697212e-2,
    -3.4461179858301418e-3, -8.1201564869443749e-4, 2.1438992904959380e-3, -1.4997753525697276e-3,
    1.8685171825676386e-4])
TESLA_LENGTH = 1.31879807
TESLA_SETTINGS = dict(length=TESLA_LENGTH, frequency=1.3e9, voltage=20e6, phase=1.2)
COORDS = ('x', 'px', 'y', 'py', 'zeta', 'delta')
SPIN = ('spin_x', 'spin_y', 'spin_z')
LAUNCH = dict(x=[1e-3, -2e-3, 5e-4], px=[1e-4, -2e-4, 0.], y=[-1.5e-3, 1e-3, 0.],
              py=[0., 1e-4, 3e-4], zeta=[0., 1e-3, -1e-3], delta=[0., 1e-3, -1e-3])
SPIN_LAUNCH = dict(spin_x=[.6, 0., .8], spin_y=[0., .6, 0.], spin_z=[.8, .8, .6])


_rng = np.random.default_rng(3)
HARMONICS = dict(wave_numbers=np.concatenate([[0.], _rng.uniform(-60., 60., 6)]),
                 amplitudes=_rng.normal(size=7) + 1j * _rng.normal(size=7))
_z = np.linspace(-.3, .3, 201)
CELL = np.exp(-(_z / .08)**4) * np.cos(2 * np.pi * _z / .5)


# A field map's series; harmonics large at the hard faces, for slow protons; a
# single cell's samples. Errors at the default cells, relative to the kick, the
# energy gain and the spin's turn, measured at 2e-11 m, 2e-8, 5e-12 and 1e-7
# (TESLA), 1e-12 m, 2e-6, 6e-7 and 3e-6 (harmonics; reversed, 1.3e-11 m), 1e-14 m,
# 7e-12, 4e-12 and 9e-12 (cell), and falling at fourth order with the cells.
FIELDS = {
    'TESLA': (lambda: xt.FieldExpansionCavity.from_fourier_series(TESLA, **TESLA_SETTINGS),
              'electron', 10., (1e-10, 1e-7, 3e-11, 5e-7)),
    'harmonics': (lambda: xt.FieldExpansionCavity(**HARMONICS, length=.7,
                                                  voltage=4e6, frequency=352.2e6, phase=.4,
                                                  calibration_beta=.6),
                  'proton', 1.5, (3e-11, 1e-5, 3e-6, 1e-5)),
    'cell': (lambda: xt.FieldExpansionCavity.from_samples(CELL, length=.6,
                                                          voltage=2e6, frequency=1.3e9,
                                                          phase=-.5),
             'electron', 5., (1e-13, 3e-11, 2e-11, 5e-11)),
}


@pytest.mark.parametrize('species, gamma, n_cells, ratio, counter_phase, phase, radial_order', [
    ('proton', 1.5, 5, .5, .7, 1.2, 8),
    ('electron', 40., 9, 1., 0., .3, 4),
    ('electron', 40., 7, .3, -2., 2.1, 8)])
def test_cavity_is_the_two_harmonic_case(species, gamma, n_cells, ratio, counter_phase, phase,
                                         radial_order):
    frequency = 704.4e6
    length = n_cells * np.sqrt(1 - 1 / gamma**2) * clight / frequency / 2
    wave_number = np.pi * n_cells / length
    common = dict(length=length, voltage=3e6 * length, frequency=frequency, phase=phase,
                  num_kicks=16 * n_cells, shift_x=1e-4, rot_s_rad=.1, radial_order=radial_order)
    cavity = xt.Cavity(model='_phase-resolved', n_cells=n_cells,
                       counter_wave_amplitude=ratio, counter_wave_phase=counter_phase, **common)
    expansion = xt.FieldExpansionCavity(
        wave_numbers=[wave_number, -wave_number],
        amplitudes=[1., ratio * np.exp(-1j * counter_phase)],
        calibration_beta=cavity.synchronous_beta, field_table_points=0, **common)
    # Splitting each harmonic leaves both the body field and hard faces unchanged.
    split = xt.FieldExpansionCavity(
        wave_numbers=np.repeat(expansion.wave_numbers, 2),
        amplitudes=np.repeat(expansion.amplitudes, 2) * np.tile([1.5, -.5], 2),
        calibration_beta=cavity.synchronous_beta, field_table_points=0, **common)
    p0c = xt.Particles(species).mass0 * np.sqrt(gamma**2 - 1)
    ends = []
    for element in (cavity, expansion, split):
        line = xt.Line(elements={'rf': element})
        line.particle_ref = xt.Particles(species, p0c=p0c)
        line.configure_spin(True)
        particles = xt.Particles(species, p0c=p0c, x=[1e-3, -4e-4], px=[2e-4, 1e-4],
                                 y=[-5e-4, 3e-4], py=[1e-4, -2e-4], zeta=[1e-3, -2e-3],
                                 delta=[1e-3, -2e-3], spin_x=.6, spin_z=.8)
        line.track(particles)
        assert np.all(particles.state == 1)
        ends.append(np.array([getattr(particles, name) for name in COORDS + SPIN]))
    for end in ends[1:]:
        np.testing.assert_allclose(end, ends[0], rtol=0, atol=2e-15)


@pytest.mark.parametrize('length_offset, voltage', [(0., 1e-10), (1e-3, 100.)],
                         ids=['zero gain', 'finite gain'])
def test_single_wave_voltage_calibration_at_a_transit_time_zero(length_offset, voltage):
    frequency = 1e9
    # At v=c, the single forward wave slips by 2*pi over 3*lambda/2.
    length = 1.5 * clight / frequency * (1. + length_offset)
    common = dict(length=length, frequency=frequency, voltage=voltage, phase=.6,
                  _rf_edge_entry_active=False, _rf_edge_exit_active=False)
    cavity = xt.Cavity(model='_phase-resolved', n_cells=1, counter_wave_amplitude=0.,
                       **common)
    expansion = xt.FieldExpansionCavity(wave_numbers=[np.pi / length], amplitudes=[1.],
                                        **common)
    start = xt.Particles('electron', gamma0=100., x=1e-3, zeta=.01)
    ends = []
    for element in (cavity, expansion):
        particles = start.copy()
        element.track(particles)
        if length_offset == 0.:
            assert particles.state[0] == -61  # XT_RF_MODEL_NOT_SUPPORTED
        else:
            assert particles.state[0] == 1
            assert abs(particles.delta[0]) > 1e-8
            ends.append([getattr(particles, name)[0] for name in COORDS])
    if ends:
        np.testing.assert_allclose(ends[0], ends[1], rtol=0, atol=1e-13)


def test_sampled_rf_with_static_fields_matches_uniform_overlap():
    """The same RF and static fields give the same orbit, spin and loss,
    including when the sampled cavity is tracked in thick slices."""
    frequency = 1.3e9
    counter_amplitude, counter_phase = .4, .7
    theta = np.linspace(-np.pi, np.pi, 33)
    samples = np.exp(1j * theta) + counter_amplitude * np.exp(-1j * (theta + counter_phase))
    settings = dict(length=clight / frequency, frequency=frequency, voltage=4e6,
                    phase=.4, integrator='_gauss-6', num_kicks=120, ks=.3,
                    knl=[.001, .08, .3], ksl=[-.001, .03, -.1], _rf_edge_entry_active=0)
    uniform = xt.MagnetOverlappedCavity(
        model='_phase-resolved', counter_wave_amplitude=counter_amplitude,
        counter_wave_phase=counter_phase, **settings)
    sampled = xt.FieldExpansionCavity.from_samples(
        samples, num_harmonics=1, field_table_points=0, **settings)
    whole = xt.Line(elements=[sampled])
    sliced = whole.copy()
    sliced.slice_thick_elements([xt.Strategy(xt.Uniform(3, mode='thick'))])

    start = xt.Particles('electron', gamma0=40., **LAUNCH, **SPIN_LAUNCH)
    ends, losses = [], []
    for line in (xt.Line(elements=[uniform]), whole, sliced):
        line.particle_ref = xt.Particles('electron', gamma0=40.)
        line.configure_spin(True)
        line.configure_radiation(model='mean')
        particles = start.copy()
        line.track(particles, turn_by_turn_monitor='ONE_TURN_EBE')
        assert np.all(particles.state == 1)
        np.testing.assert_array_equal(particles.ax, 0.)
        np.testing.assert_array_equal(particles.ay, 0.)
        ends.append(np.array([getattr(particles, name) for name in COORDS + SPIN]))
        losses.append(line.record_last_track.cumulative_radiated_energy[:, -1].copy())

    assert np.all(losses[0] > 0.)
    for end, loss in zip(ends[1:], losses[1:]):
        np.testing.assert_allclose(end, ends[0], rtol=0, atol=2e-14)
        np.testing.assert_allclose(loss, losses[0], rtol=2e-12, atol=0)


def test_field_expansion_auto_mesh_with_static_fields():
    length, frequency, voltage = .3, .35e9, .2e6
    ref = xt.Particles('electron', kinetic_energy0=1.5e6)
    ks = .3 * clight / ref.p0c[0]
    knl, ksl = [0., 12.], [0., 5.]
    settings = dict(length=length, frequency=frequency, voltage=voltage, phase=.87,
                    wave_numbers=(2 * np.pi * frequency / clight) * np.array([.85, -1.16, 1.8]),
                    amplitudes=[.91+.13j, .34-.23j, -.17+.16j], field_table_points=0,
                    ks=ks, knl=knl, ksl=ksl)
    auto = xt.Line(elements=[xt.FieldExpansionCavity(**settings)], particle_ref=ref)
    sliced = auto.copy()
    sliced.slice_thick_elements([xt.Strategy(xt.Uniform(2, mode='thick'))])

    fine = xt.Line(elements=[xt.FieldExpansionCavity(num_kicks=288, **settings)],
                   particle_ref=ref)

    launch = xt.Particles('electron', kinetic_energy0=1.5e6, **LAUNCH, **SPIN_LAUNCH)
    ends = []
    for line in (auto, fine, sliced):
        line.configure_spin(True)
        particles = launch.copy()
        line.track(particles)
        assert np.all(particles.state == 1)
        ends.append(np.array([getattr(particles, name) for name in COORDS + SPIN]))
    np.testing.assert_allclose(ends[0], ends[1], rtol=0., atol=2e-8)
    np.testing.assert_allclose(ends[2], ends[1], rtol=0., atol=2e-8)


@pytest.mark.parametrize('field, reversed, integrator', [
    ('TESLA', 0, 'adaptive'), ('harmonics', 1, 'adaptive'),
    ('harmonics', 0, '_gauss-6'), ('cell', 1, '_gauss-6')])
@for_all_test_contexts
@allow_kernel_compilation
def test_fields_follow_the_lorentz_force(test_context, field, reversed, integrator):
    """Through the hard faces, each harmonic's, with the spin; reversed, through the
    field read from the exit, the harmonics' wave numbers negated."""
    make, species, gamma, (position, kick, gain, turn) = FIELDS[field]
    rf = make()
    if field == 'harmonics':
        rf = xt.FieldExpansionCavity.from_dict(
            {**rf.to_dict(), 'field_table_points': 0})
    rf.integrator = integrator
    rf._rf_reversed = reversed
    p0c = xt.Particles(species).mass0 * np.sqrt(gamma**2 - 1)
    line = xt.Line(elements={'rf': rf})
    line.particle_ref = xt.Particles(species, p0c=p0c)
    line.build_tracker(_context=test_context)
    line.configure_spin(True)
    particles = xt.Particles(species, p0c=p0c, **LAUNCH, **SPIN_LAUNCH, _context=test_context)
    line.track(particles)
    particles.move(_context=xo.ContextCpu())
    assert np.all(particles.state == 1)

    truth = xt.Particles(species, p0c=p0c, **LAUNCH, **SPIN_LAUNCH)
    reference = HarmonicField.from_voltage(rf.wave_numbers, rf.amplitudes, rf.frequency,
                                           rf.length, rf.voltage, rf.phase,
                                           rf.calibration_beta, charge=truth.q0)
    delay = reference.k * rf.length / 2 * (1 / truth.beta0[0] - 1 / rf.calibration_beta)
    reference = HarmonicField((-1.)**reversed * reference.wave_numbers,
                              reference.amplitudes * np.exp(-1j * delay), reference.frequency)
    LorentzIntegrator(rf.length, rf=reference, order=rf.radial_order, faces=True, spin=True,
                      rtol=1e-13, backend='c').track(truth)

    def change(name):
        return np.max(abs(getattr(truth, name) - np.array({**LAUNCH, **SPIN_LAUNCH}[name])))

    assert np.all(truth.state == 1)
    for name in ('x', 'y', 'zeta'):
        xo.assert_allclose(getattr(particles, name), getattr(truth, name),
                           rtol=0, atol=position)
    for name in ('px', 'py'):
        xo.assert_allclose(getattr(particles, name), getattr(truth, name),
                           rtol=0, atol=kick * change(name))
    assert np.max(abs(particles.delta - truth.delta)) < gain * change('delta')
    assert max(np.max(abs(getattr(particles, n) - getattr(truth, n))) for n in SPIN) \
        < turn * change('spin_x')


@pytest.mark.parametrize('points', [0, 600], ids=['summed', 'table'])
@pytest.mark.parametrize('integrator', ['adaptive', '_gauss-6'])
@for_all_test_contexts
@allow_kernel_compilation
def test_field_expansion_bunch_with_different_reference_frequencies(test_context, points, integrator):
    # A harmonic-locked field is calibrated separately at each reference speed.
    # Particles sharing the same speed can still carry different charge/mass ratios.
    rf = xt.FieldExpansionCavity(**HARMONICS, length=.7, voltage=4e6, harmonic=300,
                                 phase=.4, calibration_beta=.6, field_table_points=points,
                                 integrator=integrator)
    line = xt.Line(elements=[rf, xt.Drift(length=99.3)])
    line.particle_ref = xt.Particles('proton', p0c=1e9)
    line.build_tracker(_context=test_context)
    p0c = np.array([.5, .5, 1., .5, 1., 1., .5, 1.]) * 1e9
    chi = np.array([1., .5, 1., 2., .5, 1., 1., 2.])
    settings = dict(x=1e-3, px=1e-4, y=-2e-3, py=-3e-4, zeta=1e-3, delta=2e-3,
                    spin_x=.6, spin_z=.8, _context=test_context)
    bunch = xt.Particles('proton', p0c=p0c, chi=chi, charge_ratio=np.ones(len(chi)),
                         **settings)
    line.track(bunch, ele_start=0, ele_stop=1)
    bunch.move(_context=xo.ContextCpu())
    assert np.all(bunch.state == 1)
    reference = []
    for momentum, ratio in zip(p0c, chi):
        particle = xt.Particles('proton', p0c=momentum, chi=ratio, charge_ratio=1., **settings)
        line.track(particle, ele_start=0, ele_stop=1)
        particle.move(_context=xo.ContextCpu())
        assert particle.state[0] == 1
        reference.append([getattr(particle, name)[0] for name in COORDS + SPIN])
    np.testing.assert_array_equal(
        np.array([getattr(bunch, name) for name in COORDS + SPIN]).T, reference)


@pytest.mark.parametrize('integrator', ['adaptive', '_gauss-6'])
@for_all_test_contexts
@allow_kernel_compilation
def test_field_expansion_bunch_with_different_reference_meshes(test_context, integrator):
    """The seen phase advance selects a reference-dependent mesh even at fixed frequency."""
    rf = xt.FieldExpansionCavity(length=.4, frequency=1e9, voltage=1e4, phase=.4,
                                 wave_numbers=[0., 5., -3.], amplitudes=[1., .2j, .1],
                                 calibration_beta=.7, integrator=integrator,
                                 field_table_points=0)
    # The slower protons need more cells to resolve the RF oscillations in
    # their flight time, but the calibrated spatial field is the same.
    p0c = np.array([.03, .03, 1., .08, 1., 1., .03, .08]) * 1e9
    settings = dict(x=1e-3, px=1e-4, y=-2e-3, py=-3e-4, zeta=1e-3, delta=2e-3,
                    spin_x=.6, spin_z=.8, _context=test_context)
    bunch = xt.Particles('proton', p0c=p0c, **settings)
    rf.move(_context=test_context)
    rf.track(bunch)
    bunch.move(_context=xo.ContextCpu())
    assert np.all(bunch.state == 1)
    reference = []
    for momentum in p0c:
        particle = xt.Particles('proton', p0c=momentum, **settings)
        rf.track(particle)
        particle.move(_context=xo.ContextCpu())
        assert particle.state[0] == 1
        reference.append([getattr(particle, name)[0] for name in COORDS + SPIN])
    np.testing.assert_array_equal(
        np.array([getattr(bunch, name) for name in COORDS + SPIN]).T, reference)


@pytest.mark.parametrize('integrator', ['adaptive', '_gauss-6'])
@allow_kernel_compilation
def test_field_expansion_lost_particle_does_not_change_other_particles(integrator):
    """A particle stopped by the RF field cannot affect another particle's map."""
    rf = xt.FieldExpansionCavity(length=.5, voltage=5e6, frequency=1e5,
                                 phase=-np.pi / 2, wave_numbers=[0.], amplitudes=[1.],
                                 num_kicks=64, integrator=integrator,
                                 field_table_points=0)
    start = dict(kinetic_energy0=1e6, x=1e-3)
    bunch = xt.Particles('proton', delta=[0., 10.], **start)
    survivor = xt.Particles('proton', delta=10., **start)
    rf.track(bunch)
    rf.track(survivor)
    assert np.count_nonzero(bunch.state == 1) == 1 and survivor.state[0] == 1
    alive = bunch.state == 1
    assert bunch.particle_id[alive][0] == 1
    for name in COORDS:
        np.testing.assert_array_equal(getattr(bunch, name)[alive], getattr(survivor, name))


def test_samples_of_a_fourier_series_give_its_field():
    """The same field from two sets of harmonics, summed: equal to round-off."""
    settings = dict(**TESLA_SETTINGS, num_kicks=200, field_table_points=0)
    series = xt.FieldExpansionCavity.from_fourier_series(TESLA, **settings)
    z = np.linspace(-TESLA_LENGTH / 2, TESLA_LENGTH / 2, 101)
    n = np.arange(len(TESLA))
    samples = (TESLA * np.where(n == 0, .5, 1.)
               * np.cos(2 * np.pi * n * z[:, None] / TESLA_LENGTH)).sum(axis=1)
    sampled = xt.FieldExpansionCavity.from_samples(samples, **settings)
    ends = []
    for rf in (series, sampled):
        particles = xt.Particles('electron', p0c=20e6, x=1e-3, px=1e-4)
        rf.track(particles)
        ends.append([particles.x[0], particles.px[0], particles.delta[0]])
    np.testing.assert_allclose(ends[1], ends[0], rtol=1e-12, atol=1e-16)


def test_samples_keep_their_end_value():
    """A travelling wave under a half-sine envelope vanishes at the ends with a
    slope, which a truncated series misses by O(1/N): the fit keeps the end
    value, so the hard faces see no field."""
    length, k = .8, 2 * np.pi * 3e9 / clight
    z = np.linspace(-length / 2, length / 2, 4001)
    cavity = xt.FieldExpansionCavity.from_samples(
        np.cos(np.pi * z / length) * np.exp(1j * k * z), num_harmonics=60, length=length,
        frequency=3e9, voltage=5e6)
    ends = np.exp(1j * np.outer([-length / 2, length / 2], cavity.wave_numbers)) @ cavity.amplitudes
    assert np.max(abs(ends)) < 1e-13 * np.max(abs(cavity.amplitudes))


def test_samples_give_the_nyquist_harmonic():
    settings = dict(length=.3, voltage=1e6, frequency=1e9)
    z = np.linspace(-.15, .15, 5)
    values = np.array([1., -1., 1., -1., 1.])
    for samples in (values, (1. + .5j) * values):
        for count in (None, 2):
            rf = xt.FieldExpansionCavity.from_samples(samples, num_harmonics=count, **settings)
            field = np.exp(1j * np.outer(z, rf.wave_numbers)) @ rf.amplitudes
            np.testing.assert_allclose(field, samples, rtol=0, atol=2e-15)
    with pytest.raises(ValueError, match='num_harmonics'):
        xt.FieldExpansionCavity.from_samples(values, num_harmonics=3, **settings)


@pytest.mark.parametrize('seed, radial_order', [(1, 4), (2, 8), (3, 8)])
def test_field_table_follows_the_harmonic_sum(seed, radial_order):
    """Space harmonics within a few k of the vacuum wave number, around a
    synchronous one: the table's map is the summed harmonics' to 2e-6 of each
    change."""
    rng = np.random.default_rng(seed)
    count = int(rng.integers(5, 40))
    frequency = rng.uniform(.5e9, 3e9)
    k = 2 * np.pi * frequency / clight
    settings = dict(wave_numbers=np.append(rng.uniform(-3., 3., count) * k, k),
                    amplitudes=np.append(.3 * (rng.normal(size=count)
                                               + 1j * rng.normal(size=count)), 3.),
                    length=rng.uniform(.3, 1.5), frequency=frequency, voltage=5e6,
                    phase=np.pi / 2, num_kicks=256, radial_order=radial_order)
    start = xt.Particles('electron', gamma0=40., x=1e-3, y=-5e-4, px=1e-4,
                         zeta=-.5 / k, spin_x=.6, spin_z=.8)
    ends = []
    for points in (None, 0):
        line = xt.Line(elements={'rf': xt.FieldExpansionCavity(field_table_points=points,
                                                               **settings)})
        line.particle_ref = xt.Particles('electron', gamma0=40.)
        line.configure_spin(True)
        particles = start.copy()
        line.track(particles)
        assert particles.state[0] == 1
        ends.append(np.array([getattr(particles, name)[0] for name in COORDS + SPIN]))
    launch = np.array([getattr(start, name)[0] for name in COORDS + SPIN])
    assert np.all(abs(ends[0] - ends[1]) <= 2e-6 * abs(ends[1] - launch) + 1e-15)


@pytest.mark.parametrize('points', [0, 64])
@pytest.mark.parametrize('scale', [1e-200, 1e200])
def test_field_expansion_common_amplitude_scale(points, scale):
    k = 2 * np.pi * 1e9 / clight
    amplitudes = np.array([1., .4j])
    settings = dict(length=.3, frequency=1e9, voltage=1e6, phase=1.1,
                    wave_numbers=[k, -k], num_kicks=64, field_table_points=points)
    element = xt.FieldExpansionCavity(amplitudes=amplitudes, **settings)
    p = xt.Particles('electron', p0c=100e6, x=.002, y=.001, px=.0002)
    ref = p.copy()
    element.track(ref)
    assert ref.state[0] == 1
    for change in ('constructor', 'assignment', 'in-place'):
        if change == 'constructor':
            varied = xt.FieldExpansionCavity(amplitudes=scale * amplitudes, **settings)
        else:
            varied = element.copy()
            if change == 'assignment':
                varied.amplitudes = scale * amplitudes
            else:
                varied.amplitudes_re[:] *= scale
                varied.amplitudes_im[:] *= scale
        q = p.copy()
        varied.track(q)
        assert q.state[0] == 1
        for name in COORDS:
            np.testing.assert_allclose(getattr(q, name), getattr(ref, name),
                                       rtol=1e-10, atol=1e-12)


def test_field_table_follows_its_settings():
    settings = dict(wave_numbers=[-60., 25., 80.], frequency=1e9, voltage=5e6,
                    phase=np.pi / 2, num_kicks=256)
    element = xt.FieldExpansionCavity(length=.8, amplitudes=[1., .4j, -.3], **settings)
    element.amplitudes = [.7, .2j, .5]
    summed = xt.FieldExpansionCavity(length=.8, amplitudes=[.7, .2j, .5],
                                     field_table_points=0, **settings)

    def end(rf):
        particles = xt.Particles('electron', gamma0=20., x=1e-3, y=-5e-4, px=1e-4)
        rf.track(particles)
        assert particles.state[0] == 1
        return np.array([getattr(particles, name)[0] for name in COORDS])

    np.testing.assert_allclose(end(element), end(summed), rtol=1e-6, atol=1e-12)
    # A set length or set wave numbers rebuild the table at its points, as loading does.
    element.length = .9
    element.wave_numbers = [-50., 30., 70.]
    fresh = xt.FieldExpansionCavity(**{**settings, 'wave_numbers': [-50., 30., 70.]},
                                    length=.9, amplitudes=[.7, .2j, .5],
                                    field_table_points=element.field_table_points)
    for other in (fresh, xt.FieldExpansionCavity.from_dict(element.to_dict())):
        np.testing.assert_array_equal(end(element), end(other))


@pytest.mark.parametrize('settings, real_parts, launch', [
    pytest.param(dict(length=.1, voltage=1e6, wave_numbers=[0., 20.],
                      amplitudes=[1., 1.], num_kicks=64),
                 [3., 0.], dict(p0c=20e6, x=.001), id='large-edit'),
    pytest.param(dict(length=.8, voltage=1e5, wave_numbers=[-600., 250., 800.],
                      amplitudes=[.7, .2j, .5], num_kicks=0),
                 [.7 + 5e-10, 0., .5], dict(gamma0=20., x=1e-3, y=-5e-4, px=1e-4),
                 id='small-edit'),
])
def test_field_table_falls_back_after_inplace_harmonic_edit(settings, real_parts, launch):
    """Even a small edit invalidates a table built from different harmonics."""
    settings = dict(frequency=1e9, phase=np.pi / 2, **settings)
    element = xt.FieldExpansionCavity(**settings)
    element.amplitudes_re[:] = real_parts
    summed = xt.FieldExpansionCavity(**{**settings, 'amplitudes': element.amplitudes},
                                     field_table_points=0)
    ends = []
    for rf in (element, summed):
        particles = xt.Particles('electron', **launch)
        rf.track(particles)
        assert particles.state[0] == 1
        ends.append([getattr(particles, name)[0] for name in COORDS])
    np.testing.assert_array_equal(ends[0], ends[1])


@pytest.mark.parametrize('points', [None, 0], ids=['table', 'direct'])
def test_zero_harmonics_keep_their_slots_and_do_not_set_resolution(points):
    frequency, length = 1e9, .3
    k = 2 * np.pi * frequency / clight
    settings = dict(length=length, voltage=1e6, frequency=frequency, phase=.9,
                    field_table_points=points)
    compact = xt.FieldExpansionCavity(wave_numbers=[k, -k], amplitudes=[1., .3j], **settings)
    wave_numbers = [k, -24*k, -k]
    amplitudes = [1., 0., .3j]
    padded = xt.FieldExpansionCavity(wave_numbers=wave_numbers, amplitudes=amplitudes, **settings)
    launch = xt.Particles('electron', p0c=10e6, x=.0007, y=-.0003, px=-.0002, zeta=.0002)

    def end(trackable):
        particles = launch.copy()
        trackable.track(particles)
        assert particles.state[0] == 1
        return np.array([getattr(particles, name)[0] for name in COORDS])

    assert padded.field_table_points == compact.field_table_points
    if points is None:
        np.testing.assert_array_equal(padded.field_table, compact.field_table)
        # Even a coefficient whose squared magnitude underflows sets the resolution.
        tiny = xt.FieldExpansionCavity(wave_numbers=wave_numbers,
                                       amplitudes=[1., 1e-200j, .3j], **settings)
        assert tiny.field_table_points > padded.field_table_points

    env = xt.Environment()
    env.elements['rf'] = padded
    env.elements['alias'] = xt.Replica('rf')
    line = env.new_line(components=['alias'])
    env['spare'] = 0.
    env.ref['rf'].amplitudes_im[1] = env.ref['spare']
    original = end(compact)
    np.testing.assert_array_equal(end(line), original)

    # Activating the short wave requires direct evaluation at a finer body mesh.
    env['spare'] = 1e-3
    activated = xt.FieldExpansionCavity(wave_numbers=wave_numbers, amplitudes=[1., 1e-3j, .3j],
                                        **{**settings, 'field_table_points': 0})
    aliased = end(line)
    np.testing.assert_array_equal(aliased, end(activated))
    assert abs(aliased[-1] - original[-1]) > 1e-9

    env['spare'] = 0.
    np.testing.assert_array_equal(end(line), original)


@pytest.mark.parametrize('change', ['wave_numbers', 'length', 'initial'])
def test_field_table_falls_back_when_under_resolved(change):
    frequency, length = 1.3e9, .2
    k = 2 * np.pi * frequency / clight
    settings = dict(length=length, frequency=frequency, voltage=1e6, phase=np.pi / 2,
                    wave_numbers=[k, np.pi * 126 / length], amplitudes=[1., 1.],
                    num_kicks=512)
    if change == 'wave_numbers':
        element = xt.FieldExpansionCavity(**{**settings, 'wave_numbers': [k, k + 1.]})
        element.wave_numbers = settings['wave_numbers']
    elif change == 'length':
        element = xt.FieldExpansionCavity(**{**settings, 'length': .001})
        element.length = length
    else:
        element = xt.FieldExpansionCavity(field_table_points=64, **settings)
    summed = xt.FieldExpansionCavity(field_table_points=0, **settings)
    ends = []
    for rf in (element, summed):
        particles = xt.Particles('electron', p0c=20e6)
        rf.track(particles)
        assert particles.state[0] == 1
        ends.append([getattr(particles, name)[0] for name in COORDS])
    np.testing.assert_array_equal(ends[0], ends[1])


@pytest.mark.parametrize('integrator', ['adaptive', '_gauss-6'])
def test_thick_slices_and_backtracking_retrace_the_whole(integrator):
    """On the same cells, thick slices equal the whole element, serialized, and
    backtracking returns to the launch; "adaptive" is "_phase-resolved"."""
    rf = xt.FieldExpansionCavity(**HARMONICS, length=.7, voltage=4e6, frequency=352.2e6,
                                 phase=.4, calibration_beta=.99, num_kicks=240,
                                 integrator=integrator)
    whole = xt.Line(elements={'rf': rf})
    sliced = xt.Line.from_dict(whole.to_dict())
    sliced.slice_thick_elements([xt.Strategy(xt.Teapot(3, mode='thick'))])
    sliced = xt.Line.from_dict(sliced.to_dict())
    assert sliced['rf'].calibration_beta == .99
    np.testing.assert_array_equal(sliced['rf'].amplitudes, rf.amplitudes)
    resolved = xt.Line(elements={'rf': xt.FieldExpansionCavity.from_dict(
        {**rf.to_dict(), 'model': '_phase-resolved'})})
    for line in (whole, sliced, resolved):
        line.particle_ref = xt.Particles('proton', gamma0=1.5)
        line.configure_spin(True)
    start = xt.Particles('proton', gamma0=1.5, **LAUNCH, **SPIN_LAUNCH)
    for reversed in (0, 1):
        ends = []
        for line in (whole, sliced, resolved):
            line['rf']._rf_reversed = reversed
            particles = start.copy()
            line.track(particles)
            assert np.all(particles.state == 1)
            ends.append(np.array([getattr(particles, name) for name in COORDS + SPIN]))
            line.track(particles, backtrack=True)
            assert np.all(particles.state == 1)
            for name in COORDS:
                xo.assert_allclose(getattr(particles, name), getattr(start, name),
                                   rtol=0, atol=1e-14)
            for name in SPIN:
                xo.assert_allclose(getattr(particles, name), getattr(start, name),
                                   rtol=0, atol=1e-12)
        np.testing.assert_allclose(ends[1], ends[0], rtol=0, atol=1e-14)
        np.testing.assert_array_equal(ends[2], ends[0])


def test_radiation_loss_compensation_as_for_cavity():
    """On a ring of 40 FODO cells at 3 GeV, two equivalent fields give the same
    taper and closed orbit when compensated with their own maps."""
    settings = dict(length=.5, voltage=3e6, frequency=640 * clight / 320.5,
                    phase=np.pi / 2, shift_x=.02)
    k = 2 * np.pi * settings['frequency'] / clight
    found = []
    for rf in (xt.Cavity(model='_phase-resolved', **settings),
               xt.FieldExpansionCavity(wave_numbers=[k, -k], amplitudes=[1., 1.],
                                       field_table_points=0, **settings)):
        cell = [xt.Quadrupole(length=.5, k1=.6), xt.Drift(length=1.),
                xt.Bend(length=2., angle=np.pi / 40, k0_from_h=True), xt.Drift(length=1.),
                xt.Quadrupole(length=.5, k1=-.6), xt.Drift(length=1.),
                xt.Bend(length=2., angle=np.pi / 40, k0_from_h=True), xt.Drift(length=1.)]
        line = xt.Line(elements=[el.copy() for _ in range(40) for el in cell] + [rf])
        line.particle_ref = xt.Particles('electron', p0c=3e9)
        line.configure_radiation(model='mean')
        flags_before = dict(line.tracker.track_flags.flags)
        line.compensate_radiation_energy_loss(delta0=0)
        assert dict(line.tracker.track_flags.flags) == flags_before
        orbit = line.find_closed_orbit()
        after = orbit.copy()
        line.track(after)
        np.testing.assert_allclose([getattr(after, name)[0] for name in COORDS],
                                   [getattr(orbit, name)[0] for name in COORDS],
                                   rtol=0, atol=1e-11)
        found.append([rf.phase_taper, orbit.delta[0], line[line.element_names[2]].delta_taper])
    np.testing.assert_allclose(found[1], found[0], rtol=0, atol=2e-9)


def test_settings_are_refused():
    harmonics = dict(wave_numbers=[0., 20.], amplitudes=[1., .5j])
    settings = dict(length=.5, voltage=1e6, frequency=1e9, **harmonics)
    assert xt.FieldExpansionCavity.get_available_models() == ['adaptive', '_phase-resolved']
    for bad, message in [(dict(calibration_beta=0.), 'calibration_beta'),
                         (dict(calibration_beta=1.5), 'calibration_beta'),
                         (dict(amplitudes=[0., 0.]), 'not all zero'),
                         (dict(amplitudes=[1.]), 'equal-length'),
                         (dict(field_table_points=1), 'field_table_points'),
                         (dict(integrator='teapot'), 'teapot'),
                         (dict(radial_order=3), 'radial_order'),
                         (dict(model='_phase-averaged'), 'Invalid FieldExpansionCavity model'),
                         (dict(length=0.), 'positive length'),
                         (dict(frequency=0.), 'frequency or a harmonic')]:
        with pytest.raises(ValueError, match=message):
            xt.FieldExpansionCavity(**{**settings, **bad})


@pytest.mark.parametrize('points,valid', [(2.5, False), (np.nan, False), (np.inf, False),
                                          ('64', False), (2., True), (np.int64(64), True),
                                          (0, True)])
def test_field_table_point_count(points, valid):
    settings = dict(length=.3, voltage=1e6, frequency=1e9,
                    wave_numbers=[20.], amplitudes=[1.], field_table_points=points)
    if valid:
        assert xt.FieldExpansionCavity(**settings).field_table_points == int(points)
    else:
        with pytest.raises(ValueError, match='field_table_points'):
            xt.FieldExpansionCavity(**settings)


@pytest.mark.parametrize('bad,message', [
    (dict(wave_numbers=[np.nan]), 'space harmonics must be finite'),
    (dict(wave_numbers=[np.inf]), 'space harmonics must be finite'),
    (dict(amplitudes=[complex(0., np.inf)]), 'space harmonics must be finite'),
    (dict(amplitudes=None, amplitudes_re=[1.], amplitudes_im=[np.inf]),
     'space harmonics must be finite'),
    (dict(amplitudes=[0.]), 'not all zero'),
    (dict(length=np.nan), 'positive length'),
    (dict(length=np.inf), 'positive length'),
])
@pytest.mark.filterwarnings('error::RuntimeWarning')
def test_invalid_harmonics_and_length_before_field_table(bad, message):
    settings = dict(length=.3, voltage=1e6, frequency=1e9,
                    wave_numbers=[20.], amplitudes=[1.], field_table_points=None)
    with pytest.raises(ValueError, match=message):
        xt.FieldExpansionCavity(**{**settings, **bad})


def test_amplitudes_are_read_only_in_place():
    rf = xt.FieldExpansionCavity(length=.3, voltage=1e6, frequency=1e9,
                                 wave_numbers=[10., 20.], amplitudes=[1., 1.])
    with pytest.raises(ValueError, match='read-only'):
        rf.amplitudes[0] = 2.
    rf.amplitudes = [2., 1. + .5j]
    np.testing.assert_array_equal(rf.amplitudes, [2., 1. + .5j])


@pytest.mark.parametrize('order,expected_factorial', [(0, 1.), (2, .5)])
def test_multipole_cutoff_round_trip(order, expected_factorial):
    rf = xt.FieldExpansionCavity(length=.3, frequency=1e9, wave_numbers=[20.],
                                amplitudes=[1.], order=1, knl=[0., 0., 0., .2])
    assert rf.order == 3
    rf.order = order

    restored = xt.FieldExpansionCavity.from_dict(rf.to_dict())
    assert restored.order == order
    assert restored.inv_factorial_order == expected_factorial
    np.testing.assert_array_equal(restored.knl, [0., 0., 0., .2])
    np.testing.assert_array_equal(restored.ksl, [0., 0., 0., 0.])

    rf.knl[3] = 0.
    restored = xt.FieldExpansionCavity.from_dict(rf.to_dict())
    assert restored.order == order
    np.testing.assert_array_equal(restored.knl, [0., 0., 0., 0.])
    np.testing.assert_array_equal(restored.ksl, [0., 0., 0., 0.])


@pytest.mark.parametrize('sliced', [False, True], ids=['whole', 'sliced'])
def test_multipole_order_can_exceed_allocated_coefficients(sliced):
    cavity = xt.FieldExpansionCavity(length=.3, wave_numbers=[20.], amplitudes=[1.],
                                    order=1, knl=[.005, .2], ksl=[.001, -.1],
                                    num_kicks=32)
    line = xt.Line(elements={'rf': cavity})
    if sliced:
        line.slice_thick_elements([xt.Strategy(xt.Uniform(2, mode='thick'))])

    launch = xt.Particles('electron', gamma0=20., x=.01, y=-.015)
    expected, actual = launch.copy(), launch.copy()
    line.track(expected)
    line['rf'].order = 7
    assert len(line['rf'].knl) == len(line['rf'].ksl) == 2
    line.track(actual)

    assert actual.state[0] == expected.state[0] == 1
    for name in COORDS:
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))


def test_wave_numbers_assignment_requires_matching_size():
    rf = xt.FieldExpansionCavity(length=.3, voltage=1e6, frequency=1e9,
                                 wave_numbers=[10., 20.], amplitudes=[1., 1.])
    for bad in ([30.], [10., 20., 30.], 30.):
        with pytest.raises(ValueError, match='wave_numbers'):
            rf.wave_numbers = bad
        np.testing.assert_array_equal(rf.wave_numbers, [10., 20.])
    rf.wave_numbers = [30., 40.]
    np.testing.assert_array_equal(rf.wave_numbers, [30., 40.])
