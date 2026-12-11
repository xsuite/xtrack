# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #
"""Reversal of the RF cavities, as a reversed line (a MAD-X bv = -1 sequence) makes
them: the field is read from the exit, the phase becomes pi - phase as for the
longitudinal maps, and the static fields and the faces' flags follow the magnets'."""
from math import factorial

import numpy as np
import pytest
import xobjects as xo
from scipy.constants import c as clight

import xtrack as xt
from xobjects.test_helpers import allow_kernel_compilation
from xtrack._temp.lorentz_reference import HarmonicField, LorentzIntegrator, StaticField
from xtrack.environment import _reverse_element as _reverse

FREQUENCY = 1.3e9
LENGTH = 5.3 * clight / FREQUENCY / 2
LAUNCH = dict(x=[1e-3, -2e-3, 5e-4], px=[1e-4, -2e-4, 0.], y=[-1.5e-3, 1e-3, 0.],
              py=[5e-5, 1e-4, 0.], zeta=[1e-3, -2e-3, 0.], delta=[1e-3, -1e-3, 0.])
COORDS = ('x', 'px', 'y', 'py', 'zeta', 'delta')
RF = dict(length=LENGTH, voltage=5e6 * LENGTH, frequency=FREQUENCY, phase=1.2)
STATIC = dict(knl=[1e-4, .02, .3], ksl=[2e-5, -.01, .1], ks=.4)
ELEMENTS = {
    'Cavity': lambda: xt.Cavity(model='_phase-averaged', counter_wave_amplitude=.4,
                                counter_wave_phase=.7, **RF),
    'MagnetOverlappedCavity': lambda: xt.MagnetOverlappedCavity(
        model='_phase-resolved-paraxial', counter_wave_amplitude=0., edge_entry_active=0,
        **RF, **STATIC),
    'FieldExpansionCavity': lambda: xt.FieldExpansionCavity(
        wave_numbers=[0., 25., -40.], amplitudes=[.3, 1., .4j], **RF),
}


def _reverse_element(line, name):
    """As the MAD-X loader reverses a line's element, with its `pi`."""
    line.vars['pi'] = np.pi
    _reverse(line, name)


def ends(line):
    particles = xt.Particles('electron', gamma0=20., **LAUNCH)
    line.track(particles)
    assert np.all(particles.state == 1)
    return np.array([getattr(particles, name) for name in COORDS])


@pytest.mark.parametrize('element', ELEMENTS)
def test_reversal_reads_the_field_from_the_exit(element):
    """The flags follow their physical faces, as the magnets'; twice, the element
    and its tracking are restored exactly."""
    line = xt.Line(elements={'rf': ELEMENTS[element]()})
    line.particle_ref = xt.Particles('electron', gamma0=20.)
    line['rf']._rf_edge_exit_active = 0
    before = ends(line)
    settings = line['rf'].to_dict()
    _reverse_element(line, 'rf')
    rf = line['rf']
    assert rf._rf_reversed == 1
    assert (rf._rf_edge_entry_active, rf._rf_edge_exit_active) == (0, 1)
    xo.assert_allclose(rf.phase, np.pi - RF['phase'], rtol=0, atol=1e-15)
    if element == 'MagnetOverlappedCavity':
        assert (rf.edge_entry_active, rf.edge_exit_active) == (1, 0)
        assert rf.ks == -STATIC['ks']
        np.testing.assert_array_equal(rf.knl[:3], [1e-4, -.02, .3])
        np.testing.assert_array_equal(rf.ksl[:3], [-2e-5, -.01, -.1])
    assert np.max(abs(ends(line) - before)) > 1e-6
    _reverse_element(line, 'rf')
    for name, value in line['rf'].to_dict().items():
        np.testing.assert_array_equal(value, settings[name])
    np.testing.assert_array_equal(ends(line), before)


@pytest.mark.parametrize('element', ELEMENTS)
def test_rf_reversal_preserves_face_flag_expressions(element):
    line = xt.Line(elements={'rf': ELEMENTS[element]()})
    line.vars['entry_on'], line.vars['exit_on'] = 0, 1
    line.ref['rf']._rf_edge_entry_active = line.vars['entry_on']
    line.ref['rf']._rf_edge_exit_active = line.vars['exit_on']
    _reverse_element(line, 'rf')
    rf = line['rf']
    assert (rf._rf_edge_entry_active, rf._rf_edge_exit_active) == (1, 0)
    line.vars['entry_on'], line.vars['exit_on'] = 1, 0
    assert (rf._rf_edge_entry_active, rf._rf_edge_exit_active) == (0, 1)
    _reverse_element(line, 'rf')
    assert (rf._rf_edge_entry_active, rf._rf_edge_exit_active) == (1, 0)


@pytest.mark.parametrize('faces', [(1, 0), (0, 1)], ids=['entry', 'exit'])
@allow_kernel_compilation
def test_reversal_exchanges_the_physical_rf_faces(faces):
    rf = xt.FieldExpansionCavity(length=.6, frequency=FREQUENCY, voltage=1e6,
        phase=.8, wave_numbers=[0., 25., -40.], amplitudes=[.3, 1., .4j],
        calibration_beta=.9, field_table_points=0, num_kicks=640,
        _rf_edge_entry_active=faces[0], _rf_edge_exit_active=faces[1])
    line = xt.Line(elements={'rf': rf}, particle_ref=xt.Particles('electron', gamma0=40.))
    _reverse_element(line, 'rf')
    assert (rf._rf_edge_entry_active, rf._rf_edge_exit_active) == faces[::-1]
    line.configure_spin(True)
    p = line.build_particles(**LAUNCH, spin_x=.6, spin_z=.8)
    truth = p.copy()
    line.track(p)

    field = HarmonicField.from_voltage(rf.wave_numbers, rf.amplitudes, rf.frequency,
        rf.length, rf.voltage, rf.phase, rf.calibration_beta, charge=truth.q0)
    delay = field.k * rf.length / 2 * (1 / truth.beta0[0] - 1 / rf.calibration_beta)
    field = HarmonicField(-field.wave_numbers, field.amplitudes * np.exp(-1j * delay),
                          field.frequency)
    LorentzIntegrator(rf.length, rf=field, order=rf.radial_order, faces=faces[::-1],
                      spin=True, rtol=1e-13, backend='c').track(truth)
    assert np.all(p.state == 1) and np.all(truth.state == 1)
    for name in ('x', 'px', 'y', 'py', 'zeta'):
        xo.assert_allclose(getattr(p, name), getattr(truth, name), rtol=0, atol=1e-12)
    for name in ('delta', 'spin_x', 'spin_y', 'spin_z'):
        xo.assert_allclose(getattr(p, name), getattr(truth, name), rtol=0, atol=2e-11)


def test_the_frozen_model_refuses_reversal():
    """Its wave moves with the nominal particle; a reversed cavity runs against it."""
    line = xt.Line(elements={'rf': xt.Cavity(model='_phase-resolved-frozen',
                                             counter_wave_amplitude=0., **RF)})
    with pytest.raises(NotImplementedError, match='_phase-resolved-frozen'):
        _reverse_element(line, 'rf')
    rf = xt.Cavity(counter_wave_amplitude=0., _rf_reversed=1, **RF)
    with pytest.raises(ValueError, match='reversed cavity'):
        rf.model = '_phase-resolved-frozen'


@pytest.mark.parametrize('model', ['_phase-resolved', '_phase-averaged',
                                   '_phase-resolved-paraxial'])
def test_a_reversed_standing_wave_gains_as_the_reversed_longitudinal_map(model):
    """A uniform standing wave reads the same from either end, so reversed it gains
    on axis as the reversed longitudinal map does, by pi - phase, to the transit
    factor of the cells, here gamma 2e4."""
    gains = {}
    for name in ('adaptive', model):
        line = xt.Line(elements={'rf': xt.Cavity(model=name, **RF)})
        _reverse_element(line, 'rf')
        line.particle_ref = xt.Particles('electron', gamma0=2e4)
        particles = xt.Particles('electron', gamma0=2e4, zeta=[0., 1e-2, -1e-2])
        line.track(particles)
        gains[name] = particles.delta
    xo.assert_allclose(gains[model], gains['adaptive'], rtol=1e-3, atol=0)


def test_a_reversed_line_follows_the_lorentz_force_through_the_static_fields():
    """MagnetOverlappedCavity with multipoles and a solenoid, reversed: against the
    Lorentz force through its reversed static fields and its RF field read from the
    exit, a travelling wave met as a backward wave; every face off, as the magnet's
    edges turn no spin and the reference's would."""
    p0c = xt.ELECTRON_MASS_EV * np.sqrt(400.**2 - 1)
    line = xt.Line(elements={'rf': xt.MagnetOverlappedCavity(
        model='_phase-resolved', counter_wave_amplitude=0., num_kicks=170, edge_entry_active=0,
        edge_exit_active=0, _rf_edge_entry_active=0, _rf_edge_exit_active=0, **RF, **STATIC)})
    line.particle_ref = xt.Particles('electron', p0c=p0c)
    _reverse_element(line, 'rf')
    rf = line['rf']
    ks = rf.ks
    ax = -.5 * ks * np.array(LAUNCH['y'])
    ay = .5 * ks * np.array(LAUNCH['x'])
    particles = xt.Particles('electron', p0c=p0c, ax=ax, ay=ay,
                             **{**LAUNCH, 'px': LAUNCH['px'] + ax, 'py': LAUNCH['py'] + ay})
    line.track(particles)

    truth = xt.Particles('electron', p0c=p0c, **LAUNCH)
    field = HarmonicField.from_voltage([rf.wave_number, -rf.wave_number], [1., 0.], FREQUENCY,
                                       LENGTH, rf.voltage, rf.phase, 1., charge=truth.q0)
    delay = field.k * LENGTH / 2 * (1 / truth.beta0[0] - 1)
    field = HarmonicField(-field.wave_numbers, field.amplitudes * np.exp(-1j * delay),
                          field.frequency)
    rigidity = p0c / clight / truth.q0
    scale = rigidity / LENGTH
    static = StaticField(solenoid=rigidity * ks,
                         normal=[scale * k / factorial(n) for n, k in enumerate(rf.knl)],
                         skew=[scale * k / factorial(n) for n, k in enumerate(rf.ksl)])
    LorentzIntegrator(LENGTH, rf=field, static=static, order=rf.radial_order, faces=False,
                      rtol=1e-13, backend='c').track(truth)

    kick = max(np.max(abs(truth.px - np.array(LAUNCH['px']))),
               np.max(abs(truth.py - np.array(LAUNCH['py']))))
    assert np.all(particles.state == 1)
    for name in ('x', 'y'):
        xo.assert_allclose(getattr(particles, name), getattr(truth, name), rtol=0, atol=1e-12)
    xo.assert_allclose(particles.px - particles.ax, truth.px, rtol=0, atol=1e-7 * kick)
    xo.assert_allclose(particles.py - particles.ay, truth.py, rtol=0, atol=1e-7 * kick)
    xo.assert_allclose(particles.energy, truth.energy, rtol=0, atol=5e-8 * rf.voltage)


@pytest.mark.parametrize('element, integrator', [
    *[(element, 'adaptive') for element in ('_phase-resolved', '_phase-averaged',
                                            '_phase-resolved-paraxial', 'FieldExpansionCavity')],
    ('_phase-resolved', '_gauss-6'), ('FieldExpansionCavity', '_gauss-6')])
def test_reversed_thick_slices_track_as_the_whole(element, integrator):
    """Each slice's interval is taken from the reversed entry: on the same cells the
    slices move the particles as the whole reversed cavity."""
    out = []
    for slices in (0, 3):
        rf = (xt.FieldExpansionCavity(wave_numbers=[0., 25., -40.], amplitudes=[.3, 1., .4j],
                                      num_kicks=180, _rf_reversed=1, **RF)
              if element == 'FieldExpansionCavity'
              else xt.Cavity(model=element, counter_wave_amplitude=.4, counter_wave_phase=.7,
                             num_kicks=180, _rf_reversed=1, **RF))
        rf.integrator = integrator
        line = xt.Line(elements={'rf': rf})
        if slices:
            line.slice_thick_elements([xt.Strategy(xt.Uniform(slices, mode='thick'))])
        line.particle_ref = xt.Particles('electron', gamma0=20.)
        out.append(ends(line))
    np.testing.assert_allclose(out[1], out[0], rtol=0, atol=1e-14)
