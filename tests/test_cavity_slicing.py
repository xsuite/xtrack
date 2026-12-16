# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #
import numpy as np
import pytest
import xobjects as xo
from xobjects.test_helpers import for_all_test_contexts
from scipy.constants import c as clight

import xtrack as xt

FREQUENCY = 1.3e9
HALF_WAVE = clight / FREQUENCY / 2
MODELS = ('_phase-resolved', '_phase-averaged', '_phase-resolved-paraxial')


@pytest.mark.parametrize('element_class, model', [
    *((xt.Cavity, model) for model in (*MODELS, '_phase-resolved-frozen')),
    (xt.MagnetOverlappedCavity, '_phase-resolved'),
    (xt.MagnetOverlappedCavity, '_phase-resolved-frozen'),
    (xt.FieldExpansionCavity, '_phase-resolved')])
def test_rf_field_model_thin_slicing_refused(element_class, model):
    if element_class is xt.FieldExpansionCavity:
        extra = dict(wave_numbers=[0., 20.], amplitudes=[1., .5j])
    elif element_class is xt.MagnetOverlappedCavity:
        extra = dict(counter_wave_amplitude=0., knl=[0., .02, .5], ksl=[0., -.01])
    else:
        extra = dict(counter_wave_amplitude=0.)
    settings = dict(length=5 * HALF_WAVE, voltage=5e6, frequency=FREQUENCY,
                    phase=1.2, **extra)
    line = xt.Line(elements={'rf': element_class(model=model, **settings)})
    with pytest.raises(NotImplementedError, match='only supports thick slicing'):
        line.slice_thick_elements([xt.Strategy(xt.Teapot(4, mode='thin'))])
    if element_class is xt.FieldExpansionCavity:
        return
    # Changing the model on an existing thin-sliced line cannot make the
    # unsupported map track.
    line = xt.Line(elements={'rf': element_class(**settings)})
    line.slice_thick_elements([xt.Strategy(xt.Teapot(4, mode='thin'))])
    line.build_tracker()
    line['rf'].model = model
    particles = xt.Particles('electron', gamma0=20., x=[0., 1e-3])
    line.track(particles)
    assert np.all(particles.state == -61)


def test_cavity_rf_model_thin_slice_remains_invalid_after_optimization():
    line = xt.Line(elements={'rf': xt.Cavity(length=5 * HALF_WAVE, voltage=5e6,
                                             frequency=FREQUENCY, phase=1.2)})
    line.slice_thick_elements([xt.Strategy(xt.Teapot(4, mode='thin'))])
    line['rf'].model = '_phase-resolved'
    line.build_tracker()
    line.optimize_for_tracking(compile=False, verbose=False)
    particles = xt.Particles('electron', gamma0=20., x=[0., 1e-3])
    line.track(particles)
    assert all(particles.state == -61)  # XT_RF_MODEL_NOT_SUPPORTED


@pytest.mark.parametrize('model, integrator, num_slices, faces', [
    *((model, 'adaptive', 2, 1) for model in MODELS),
    ('_phase-resolved', '_gauss-6', 5, 0),
    ('_phase-averaged', 'adaptive', 5, 0),
    ('_phase-resolved-paraxial', 'adaptive', 5, 0)])
@for_all_test_contexts
def test_cavity_rf_model_thick_slices(test_context, num_slices, faces, model, integrator):
    """Each slice tracks its interval of the cavity's field, with the cavity's
    faces at the first and last slices and open planes between them: on the
    same cells the slices move both the orbit and the spin as the whole cavity,
    in either orientation, forward and back."""
    lines = []
    for sliced in (False, True):
        cavity = xt.Cavity(model=model, integrator=integrator, length=5 * HALF_WAVE, voltage=5e6,
                           frequency=FREQUENCY, phase=1.2, n_cells=5,
                           counter_wave_amplitude=.5, counter_wave_phase=.7, num_kicks=120,
                           _rf_edge_entry_active=faces, _rf_edge_exit_active=faces)
        line = xt.Line(elements={'rf': cavity})
        if sliced:
            line.slice_thick_elements([xt.Strategy(xt.Uniform(num_slices, mode='thick'))])
        line.particle_ref = xt.Particles('electron', gamma0=20.)
        line.build_tracker(_context=test_context)
        line.configure_spin(True)
        lines.append(line)
    whole, sliced = lines
    assert sum(isinstance(sliced[name], xt.ThickSliceCavity)
               for name in sliced.element_names) == num_slices

    start = xt.Particles('electron', gamma0=20., x=[1e-2, -3e-3], px=[1e-3, 0.],
                         y=[2e-3, 5e-3], py=[0., -1e-3], zeta=[1e-3, 0.], delta=[0., 1e-3],
                         spin_x=.6, spin_z=.8, _context=test_context)
    ctx2np = test_context.nparray_from_context_array
    for reversed in (0, 1):
        for line in lines:
            line['rf']._rf_reversed = reversed
        through_whole, through_slices = start.copy(), start.copy()
        whole.track(through_whole)
        sliced.track(through_slices)
        assert np.all(ctx2np(through_whole.state) == 1)
        assert np.all(ctx2np(through_slices.state) == 1)
        assert np.max(abs(ctx2np(through_whole.px - start.px))) > 1e-5
        assert np.max(abs(ctx2np(through_whole.spin_y - start.spin_y))) > 1e-8
        for name in ('x', 'px', 'y', 'py', 'zeta', 'delta'):
            xo.assert_allclose(getattr(through_slices, name), getattr(through_whole, name),
                               rtol=0, atol=1e-14)
        for name in ('spin_x', 'spin_y', 'spin_z'):
            xo.assert_allclose(getattr(through_slices, name), getattr(through_whole, name),
                               rtol=0, atol=1e-12)
        for line, particles in ((whole, through_whole), (sliced, through_slices)):
            line.track(particles, backtrack=True)
            assert np.all(ctx2np(particles.state) == 1)
            for name in ('x', 'px', 'y', 'py', 'zeta', 'delta'):
                xo.assert_allclose(getattr(particles, name), getattr(start, name),
                                   rtol=0, atol=1e-14)
            for name in ('spin_x', 'spin_y', 'spin_z'):
                xo.assert_allclose(getattr(particles, name), getattr(start, name),
                                   rtol=0, atol=1e-12)


@pytest.mark.parametrize('model, rtol', [('_phase-averaged', 5e-4),
                                         ('_phase-resolved-paraxial', 5e-5)])
@pytest.mark.parametrize('counter_wave_amplitude', [0., 1.], ids=['travelling', 'standing'])
def test_cavity_rf_model_kinetic_coordinates_between_slices(counter_wave_amplitude, model,
                                                            rtol):
    """At mid cavity, mid cell, a reduced model's coordinates are the
    phase-resolved ones to its level of approximation."""
    middle = []
    for name in ('_phase-resolved', model):
        cavity = xt.Cavity(model=name, length=5 * HALF_WAVE, voltage=5e6,
                           frequency=FREQUENCY, phase=1.2, n_cells=5,
                           counter_wave_amplitude=counter_wave_amplitude)
        line = xt.Line(elements={'rf': cavity})
        line.slice_thick_elements([xt.Strategy(xt.Uniform(2, mode='thick'))])
        line.particle_ref = xt.Particles('electron', gamma0=20.)
        second = [n for n in line.element_names if isinstance(line[n], xt.ThickSliceCavity)][1]
        particles = xt.Particles('electron', gamma0=20., x=1e-3)
        line.track(particles, ele_start=0, ele_stop=second)
        middle.append(particles)
    xo.assert_allclose(middle[1].px, middle[0].px, rtol=rtol, atol=0)
    xo.assert_allclose(middle[1].delta, middle[0].delta, rtol=rtol, atol=0)


@pytest.mark.parametrize('integrator, num_kicks, position, kick, gain', [
    ('adaptive', 0, 2e-8, 1e-5, 5e-6), ('uniform', 60, 1e-8, 1e-5, 3e-6),
    ('yoshida-4', 6, 2e-10, 3e-7, 1e-7)])
@pytest.mark.parametrize('num_slices, faces', [
    pytest.param(2, 1, id='hard faces'), pytest.param(3, 0, id='open faces')])
def test_cavity_frozen_thick_slices(faces, num_slices, integrator, num_kicks, position, kick,
                                    gain):
    """A slice is a frozen cavity of its own on the cavity's nominal programme,
    with its own mesh and its share of num_kicks: the slices move slow protons
    as the whole cavity to the mesh's error, and back exactly."""
    reference_particle = xt.Particles('proton', gamma0=1.2)
    lines = []
    for sliced in (False, True):
        cavity = xt.Cavity(model='_phase-resolved-frozen',
                           length=5 * reference_particle.beta0[0] * HALF_WAVE, voltage=3e7,
                           frequency=FREQUENCY, phase=1.1, counter_wave_amplitude=0.,
                           integrator=integrator, num_kicks=num_kicks,
                           _rf_edge_entry_active=faces, _rf_edge_exit_active=faces)
        line = xt.Line(elements={'rf': cavity})
        if sliced:
            line.slice_thick_elements([xt.Strategy(xt.Uniform(num_slices, mode='thick'))])
        line.particle_ref = reference_particle.copy()
        lines.append(line)
    whole, sliced = lines

    start = xt.Particles('proton', gamma0=1.2, x=[1e-2, -3e-3], px=[1e-3, 0.],
                         y=[2e-3, 5e-3], py=[0., -1e-3], zeta=[1e-3, 0.], delta=[0., 1e-3])
    through_whole, through_slices = start.copy(), start.copy()
    whole.track(through_whole)
    sliced.track(through_slices)
    largest_kick = max(abs(through_whole.px - start.px))
    largest_gain = max(abs(through_whole.delta - start.delta))
    assert largest_kick > 1e-6
    xo.assert_allclose(through_slices.x, through_whole.x, rtol=0, atol=position)
    xo.assert_allclose(through_slices.y, through_whole.y, rtol=0, atol=position)
    xo.assert_allclose(through_slices.zeta, through_whole.zeta, rtol=0, atol=3 * position)
    xo.assert_allclose(through_slices.px, through_whole.px, rtol=0, atol=kick * largest_kick)
    xo.assert_allclose(through_slices.py, through_whole.py, rtol=0, atol=kick * largest_kick)
    xo.assert_allclose(through_slices.delta, through_whole.delta, rtol=0,
                       atol=gain * largest_gain)

    for line, particles in ((whole, through_whole), (sliced, through_slices)):
        line.track(particles, backtrack=True)
        assert np.all(particles.state == 1)
        for name in ('x', 'px', 'y', 'py', 'zeta', 'delta'):
            xo.assert_allclose(getattr(particles, name), getattr(start, name),
                               rtol=0, atol=1e-14)


@pytest.mark.parametrize('species, gamma, voltage, rtol', [('electron', 20., 5e6, 2e-3),
                                                           ('proton', 1.2, 3e4, 2e-4)])
def test_cavity_frozen_kinetic_coordinates_between_slices(species, gamma, voltage, rtol):
    """At mid cavity, each slice on its own default mesh, the frozen model's
    coordinates are those of a travelling wave whose cells keep it synchronous
    with the reference."""
    reference_particle = xt.Particles(species, gamma0=gamma)
    length = 5 * reference_particle.beta0[0] * HALF_WAVE
    middle = []
    for cavity in (xt.Cavity(model='_phase-resolved', length=length, voltage=voltage,
                             frequency=FREQUENCY, phase=1.2, counter_wave_amplitude=0.,
                             n_cells=5),
                   xt.Cavity(model='_phase-resolved-frozen', length=length, voltage=voltage,
                             frequency=FREQUENCY, phase=1.2, counter_wave_amplitude=0.)):
        line = xt.Line(elements={'rf': cavity})
        line.slice_thick_elements([xt.Strategy(xt.Uniform(2, mode='thick'))])
        line.particle_ref = reference_particle.copy()
        second = [n for n in line.element_names if isinstance(line[n], xt.ThickSliceCavity)][1]
        particles = xt.Particles(species, gamma0=gamma, x=1e-3)
        line.track(particles, ele_start=0, ele_stop=second)
        middle.append(particles)
    xo.assert_allclose(middle[1].px, middle[0].px, rtol=rtol, atol=0)
    xo.assert_allclose(middle[1].delta, middle[0].delta, rtol=rtol, atol=0)


@pytest.mark.parametrize('element_type, extra', [
    (xt.Cavity, {}),
    (xt.MagnetOverlappedCavity, dict(knl=[0., .001])),
    (xt.FieldExpansionCavity, dict(wave_numbers=[5., 15.], amplitudes=[1., 1j])),
])
def test_cavity_thick_slices_follow_parent_length(element_type, extra):
    whole = xt.Line(elements={'rf': element_type(
        model='_phase-resolved', length=.6, voltage=4e6,
        frequency=1e9, phase=1.1, num_kicks=120, **extra)})
    sliced = whole.copy()
    sliced.slice_thick_elements([xt.Strategy(xt.Uniform(2, mode='thick'))])

    whole['rf'].length = .8
    sliced['rf'].length = .8
    for line in (whole, sliced):
        line.particle_ref = xt.Particles('electron', gamma0=40.)
    p = xt.Particles('electron', gamma0=40., x=.002, px=.001)
    q = p.copy()
    whole.track(p)
    sliced.track(q)
    assert p.state[0] == q.state[0] == 1
    atol = 1e-12 if element_type is xt.MagnetOverlappedCavity else 1e-14
    for name in ('x', 'px', 'y', 'py', 'zeta', 'delta'):
        xo.assert_allclose(getattr(q, name), getattr(p, name), rtol=0, atol=atol)


def test_cavity_thick_slice_offset_serialization():
    sliced = xt.Line(elements={'rf': xt.Cavity(
        model='_phase-resolved', length=.8, voltage=4e6, frequency=1e9)})
    sliced.slice_thick_elements([xt.Strategy(xt.Uniform(2, mode='thick'))])
    dct = sliced.to_dict()
    restored = xt.Line.from_dict(dct)
    for ee in dct['elements'].values():
        if ee['__class__'] == 'ThickSliceCavity':
            ee['slice_offset'] = ee.pop('_slice_offset_fraction', 0.) * .8
    restored_legacy = xt.Line.from_dict(dct)
    for line in (restored, restored_legacy):
        line.build_tracker(compile=False)
        line['rf'].length = 1.
        second = [n for n in line.element_names if isinstance(line[n], xt.ThickSliceCavity)][1]
        assert line[second].slice_offset == .5
