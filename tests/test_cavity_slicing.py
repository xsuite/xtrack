# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #
import pytest
import xobjects as xo
from scipy.constants import c as clight

import xtrack as xt

FREQUENCY = 1.3e9
HALF_WAVE = clight / FREQUENCY / 2
MODELS = ('_phase-resolved', '_phase-averaged', '_phase-resolved-paraxial')


@pytest.mark.parametrize('model', MODELS)
def test_cavity_rf_model_thin_slicing_refused(model):
    line = xt.Line(elements={'rf': xt.Cavity(model=model, length=5 * HALF_WAVE, voltage=5e6,
                                             frequency=FREQUENCY, phase=1.2)})
    with pytest.raises(NotImplementedError, match='only supports thick slicing'):
        line.slice_thick_elements([xt.Strategy(xt.Teapot(4, mode='thin'))])
    # Set after thin slicing, it loses the particles.
    line = xt.Line(elements={'rf': xt.Cavity(length=5 * HALF_WAVE, voltage=5e6,
                                             frequency=FREQUENCY, phase=1.2)})
    line.slice_thick_elements([xt.Strategy(xt.Teapot(4, mode='thin'))])
    line.build_tracker()
    line['rf'].model = model
    particles = xt.Particles('electron', gamma0=20., x=[0., 1e-3])
    line.track(particles)
    assert all(particles.state == -61)  # XT_RF_MODEL_NOT_SUPPORTED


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


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('num_slices', [2, 5])
@pytest.mark.parametrize('faces', [1, 0], ids=['hard faces', 'open faces'])
def test_cavity_rf_model_thick_slices(num_slices, faces, model):
    """Each slice tracks its interval of the cavity's field, with the cavity's
    faces at the first and last slices and open planes between them: on the
    same cells the slices move the particles as the whole cavity, forward and
    back."""
    lines = []
    for sliced in (False, True):
        cavity = xt.Cavity(model=model, length=5 * HALF_WAVE, voltage=5e6,
                           frequency=FREQUENCY, phase=1.2, n_cells=5,
                           counter_wave_amplitude=.5, num_kicks=600,
                           _rf_edge_entry_active=faces, _rf_edge_exit_active=faces)
        line = xt.Line(elements={'rf': cavity})
        if sliced:
            line.slice_thick_elements([xt.Strategy(xt.Uniform(num_slices, mode='thick'))])
        line.particle_ref = xt.Particles('electron', gamma0=20.)
        lines.append(line)
    whole, sliced = lines
    assert sum(isinstance(sliced[name], xt.ThickSliceCavity)
               for name in sliced.element_names) == num_slices

    start = xt.Particles('electron', gamma0=20., x=[1e-2, -3e-3], px=[1e-3, 0.],
                         y=[2e-3, 5e-3], py=[0., -1e-3], zeta=[1e-3, 0.], delta=[0., 1e-3])
    through_whole, through_slices = start.copy(), start.copy()
    whole.track(through_whole)
    sliced.track(through_slices)
    assert max(abs(through_whole.px - start.px)) > 1e-5
    for name in ('x', 'px', 'y', 'py', 'zeta', 'delta'):
        xo.assert_allclose(getattr(through_slices, name), getattr(through_whole, name),
                           rtol=0, atol=1e-14)

    sliced.track(through_slices, backtrack=True)
    for name in ('x', 'px', 'y', 'py', 'zeta', 'delta'):
        xo.assert_allclose(getattr(through_slices, name), getattr(start, name),
                           rtol=0, atol=1e-14)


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


@pytest.mark.parametrize('element_type, extra', [
    (xt.Cavity, {}),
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
    atol = 1e-14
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
