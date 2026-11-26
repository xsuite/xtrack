"""MagnetOverlappedCavity's longitudinal-kick model: the static fields tracked as a
straight magnet with its faces, with the RF energy kick added to each of the magnet's
kicks.
"""
import pathlib

import numpy as np
import pytest
import xobjects as xo
import xtrack as xt
from xobjects.test_helpers import for_all_test_contexts

COORDS = ('x', 'px', 'y', 'py', 'zeta', 'delta')
SPIN = ('spin_x', 'spin_y', 'spin_z')
LENGTH, NUM_KICKS = 1.2, 8
RF = dict(voltage=3e6, frequency=400e6, phase=.4)
STATIC = dict(knl=[0., .02, .5], ksl=[0., -.01])
LAUNCH = dict(x=1e-3, px=2e-4, y=-1e-3, py=1e-4, zeta=1e-2, delta=1e-3)
REFERENCE = dict(p0c=2e9, mass0=xt.PROTON_MASS_EV)
TEST_DATA = pathlib.Path(__file__).parent.parent / "test_data"


@for_all_test_contexts
def test_longitudinal_kick_is_the_magnet_with_a_thin_rf_kick_at_each_kick(test_context):
    """With the uniform integrator each kick sits at the centre of its cell, so the
    body is exactly the chain: half cell, multipole and thin cavity, half cell."""
    end = {}
    for layout in ('element', 'chain'):
        if layout == 'element':
            elements = [xt.MagnetOverlappedCavity(length=LENGTH, num_kicks=NUM_KICKS,
                                                  edge_entry_active=0, edge_exit_active=0,
                                                   **STATIC, **RF)]
        else:
            elements = []
            for _ in range(NUM_KICKS):
                elements += [xt.DriftExact(length=LENGTH / (2 * NUM_KICKS)),
                             xt.Multipole(knl=np.array(STATIC['knl']) / NUM_KICKS,
                                          ksl=np.array(STATIC['ksl']) / NUM_KICKS),
                             xt.Cavity(voltage=RF['voltage'] / NUM_KICKS,
                                       frequency=RF['frequency'], phase=RF['phase']),
                             xt.DriftExact(length=LENGTH / (2 * NUM_KICKS))]
        line = xt.Line(elements=elements)
        line.particle_ref = xt.Particles(**REFERENCE)
        line.build_tracker(_context=test_context)

        particles = line.build_particles(**LAUNCH)
        line.track(particles)
        particles.move(_context=xo.ContextCpu())

        assert particles.state[0] == 1
        end[layout] = np.array([getattr(particles, name)[0] for name in COORDS])

    assert np.max(np.abs(end['element'] - np.array(list(LAUNCH.values())))) > 1e-4
    np.testing.assert_allclose(end['element'], end['chain'], rtol=0, atol=1e-15)


@for_all_test_contexts
@pytest.mark.parametrize('integrator', ['uniform', 'teapot', 'yoshida-4'])
@pytest.mark.parametrize('backtrack', [False, True])
@pytest.mark.parametrize('case', ['no static fields', 'no voltage', 'no voltage, spin',
                                  'no voltage, radiation'])
def test_longitudinal_kick_reduces_to_the_cavity_and_to_the_magnet(test_context, case,
                                                                   backtrack, integrator):
    """Faces included, those of a Magnet with "full" edges, and the spin and mean
    radiation of the static fields, which backtracking leaves as a Magnet does."""
    settings = dict(length=LENGTH, num_kicks=NUM_KICKS, integrator=integrator)
    if case == 'no static fields':
        element = xt.MagnetOverlappedCavity(**settings, **RF)
        reference = xt.Cavity(**settings, **RF, model='drift-kick-drift-exact')
    else:
        element = xt.MagnetOverlappedCavity(**settings, **STATIC)
        reference = xt.Magnet(length=LENGTH, **STATIC, num_multipole_kicks=NUM_KICKS,
                              integrator=integrator, model='drift-kick-drift-exact',
                              edge_entry_model='full', edge_exit_model='full')
    spin = dict(spin_x=.6, spin_y=0., spin_z=.8) if case.endswith('spin') else {}
    radiation = case.endswith('radiation')
    reference_particle = (dict(p0c=45.6e9, mass0=xt.ELECTRON_MASS_EV) if radiation
                          else REFERENCE)
    end = {}
    for name, chosen in (('element', element), ('reference', reference)):
        line = xt.Line(elements=[chosen])
        line.particle_ref = xt.Particles(**reference_particle)
        line.build_tracker(_context=test_context)
        if spin:
            line.configure_spin(True)
        if radiation:
            line.configure_radiation(model='mean')

        particles = line.build_particles(**LAUNCH, **spin)
        line.track(particles, backtrack=backtrack)
        particles.move(_context=xo.ContextCpu())
        end[name] = np.array([getattr(particles, n)[0]
                              for n in ('state',) + COORDS + (SPIN if spin else ())])

    np.testing.assert_array_equal(end['element'], end['reference'])
    assert end['element'][0] == 1
    if radiation and not backtrack:
        assert end['element'][-1] < LAUNCH['delta'] - 1e-12
    if spin and not backtrack:
        assert abs(end['element'][-3] - spin['spin_x']) > 1e-9


@for_all_test_contexts
def test_longitudinal_kick_slices_keep_the_static_fields(test_context):
    """Two thick slices split the kicks exactly, the faces in their edge slices;
    thin slices converge at second order."""
    end = {}
    for key, slicing in (('whole', None), ('thick 2', xt.Teapot(2, mode='thick')),
                         ('thin 8', xt.Teapot(8, mode='thin')),
                         ('thin 32', xt.Teapot(32, mode='thin'))):
        rf = xt.MagnetOverlappedCavity(length=LENGTH, num_kicks=64, **STATIC, **RF)
        line = xt.Line(elements={'rf': rf, 'end': xt.Marker()})
        if slicing is not None:
            line.slice_thick_elements([xt.Strategy(slicing)])
        line.particle_ref = xt.Particles(**REFERENCE)
        line.build_tracker(_context=test_context)

        particles = line.build_particles(**LAUNCH)
        line.track(particles, ele_stop='end')
        particles.move(_context=xo.ContextCpu())
        end[key] = np.array([getattr(particles, n)[0] for n in COORDS])

    np.testing.assert_array_equal(end['thick 2'], end['whole'])
    thin_8 = np.max(np.abs(end['thin 8'] - end['whole']))
    thin_32 = np.max(np.abs(end['thin 32'] - end['whole']))
    assert thin_32 < thin_8 / 10


@for_all_test_contexts
def test_longitudinal_kick_slices_follow_a_misaligned_parent(test_context):
    """The slices, faces included, take the shifted and tilted parent's frame."""
    end = {}
    for key, slicing in (('whole', None), ('thick 2', xt.Teapot(2, mode='thick'))):
        rf = xt.MagnetOverlappedCavity(length=LENGTH, num_kicks=64, shift_x=2e-3,
                                       rot_s_rad=.1, **STATIC, **RF)
        line = xt.Line(elements={'rf': rf, 'end': xt.Marker()})
        if slicing is not None:
            line.slice_thick_elements([xt.Strategy(slicing)])
        line.particle_ref = xt.Particles(**REFERENCE)
        line.build_tracker(_context=test_context)

        particles = line.build_particles(**LAUNCH)
        line.track(particles, ele_stop='end')
        particles.move(_context=xo.ContextCpu())
        end[key] = np.array([getattr(particles, n)[0] for n in COORDS])

    np.testing.assert_allclose(end['thick 2'], end['whole'], rtol=0, atol=1e-15)


@pytest.mark.parametrize('static_fields', [False, True])
def test_optimize_for_tracking_preserves_the_overlapped_fields(static_fields):
    end = {}
    for key in ('sliced', 'optimized'):
        rf = xt.MagnetOverlappedCavity(length=LENGTH, num_kicks=8,
                                      **(STATIC if static_fields else {}), **RF)
        line = xt.Line(elements={'rf': rf, 'end': xt.Marker()})
        line.slice_thick_elements([xt.Strategy(xt.Teapot(4, mode='thin'))])
        line.particle_ref = xt.Particles(**REFERENCE)
        line.build_tracker()
        if key == 'optimized':
            line.optimize_for_tracking(verbose=False)

        particles = line.build_particles(**LAUNCH)
        line.track(particles)
        end[key] = np.array([getattr(particles, n)[0] for n in COORDS])

    np.testing.assert_array_equal(end['optimized'], end['sliced'])


def test_tapering_refuses_slices():
    """The slices' voltage is the parent's, which the compensation cannot set."""
    rf = xt.MagnetOverlappedCavity(length=LENGTH, **STATIC, **RF)
    line = xt.Line(elements={'rf': rf, 'bend': xt.Bend(length=1., angle=.1)})
    line.slice_thick_elements([xt.Strategy(None), xt.Strategy(
        xt.Teapot(2, mode='thick'), element_type=xt.MagnetOverlappedCavity)])
    line.particle_ref = xt.Particles(p0c=45.6e9, mass0=xt.ELECTRON_MASS_EV)
    line.build_tracker()
    with pytest.raises(ValueError, match='SliceMagnetOverlappedCavity'):
        line.compensate_radiation_energy_loss()


@pytest.mark.parametrize('model', ['_phase-resolved', '_phase-resolved-frozen'])
def test_an_rf_model_after_thin_slicing_loses_the_particles(model):
    line = xt.Line(elements={'rf': xt.MagnetOverlappedCavity(length=LENGTH, **STATIC, **RF,
                                                             counter_wave_amplitude=0.)})
    line.slice_thick_elements([xt.Strategy(xt.Teapot(4, mode='thin'))])
    line.build_tracker()
    line['rf'].model = model
    particles = xt.Particles(**REFERENCE, **LAUNCH)
    line.track(particles)
    assert np.all(particles.state == -61)  # XT_RF_MODEL_NOT_SUPPORTED


def test_only_the_longitudinal_kick_and_the_rf_models_are_offered():
    assert xt.MagnetOverlappedCavity().model == 'adaptive'
    assert xt.MagnetOverlappedCavity.get_available_models() == [
        'adaptive', 'longitudinal-kick', '_phase-resolved', '_phase-averaged',
        '_phase-resolved-paraxial', '_phase-resolved-frozen']
    with pytest.raises(ValueError, match='Invalid MagnetOverlappedCavity model'):
        xt.MagnetOverlappedCavity(model='drift-kick-drift-exact')
    assert 'model' not in xt.MagnetOverlappedCavity(length=1.).to_dict()
    rf = xt.MagnetOverlappedCavity(length=LENGTH, **RF, model='longitudinal-kick')
    assert rf.model == 'longitudinal-kick'


@pytest.mark.parametrize('model', ['_phase-resolved', '_phase-averaged',
                                   '_phase-resolved-paraxial', '_phase-resolved-frozen'])
def test_rf_models_refuse_the_static_fields(model):
    """Until they track them; a kernel reached anyway kills the particle."""
    with pytest.raises(ValueError, match='does not track the static fields'):
        xt.MagnetOverlappedCavity(length=LENGTH, **RF, **STATIC, model=model)
    rf = xt.MagnetOverlappedCavity(length=LENGTH, **RF, **STATIC)
    rf._model = xt.Cavity(length=LENGTH, **RF, model=model, counter_wave_amplitude=0.)._model
    particles = xt.Particles(**REFERENCE, x=1e-3)
    rf.track(particles)
    assert particles.state[0] == -61  # XT_RF_MODEL_NOT_SUPPORTED


def test_line_with_static_fields_saves_as_json(tmp_path):
    line = xt.Line(elements=[xt.MagnetOverlappedCavity(length=LENGTH, **STATIC, **RF,
                                                       integrator='teapot')],
                   element_names=['rf'])
    line.to_json(tmp_path / 'line.json')
    restored = xt.load(tmp_path / 'line.json')
    np.testing.assert_array_equal(restored['rf'].knl, line['rf'].knl)
    np.testing.assert_array_equal(restored['rf'].ksl, line['rf'].ksl)
    assert restored['rf'].integrator == 'teapot'


@pytest.mark.parametrize('slicing', [None, 'thin', 'thick'])
def test_photon_record_of_the_element_and_its_slices(slicing):
    """The photons of the static fields are recorded, with the energy lost."""
    rf = xt.MagnetOverlappedCavity(length=LENGTH, num_kicks=NUM_KICKS, knl=[1e-2], ksl=[0.])
    line = xt.Line(elements={'rf': rf, 'end': xt.Marker()})
    if slicing is not None:
        line.slice_thick_elements([xt.Strategy(xt.Teapot(4, mode=slicing))])
    line.particle_ref = xt.Particles(p0c=45.6e9, mass0=xt.ELECTRON_MASS_EV)
    line.build_tracker()
    line.configure_radiation(model='quantum')
    record_type = getattr(xt, {None: '', 'thin': 'ThinSlice', 'thick': 'ThickSlice'}[slicing]
                          + 'MagnetOverlappedCavity')
    record = line.start_internal_logging_for_elements_of_type(record_type, capacity=100000)

    particles = line.build_particles(x=np.zeros(1000))
    line.track(particles)

    num_recorded = record._index.num_recorded
    assert 0 < num_recorded < 100000
    xo.assert_allclose(np.sum(record.photon_energy[:num_recorded]),
                       -np.sum(particles.ptau) * particles.p0c[0], rtol=1e-6, atol=0)


def test_radiation_analysis_counts_the_static_fields_radiation():
    """U0 does not depend on whether the RF kick sits in the element that radiates."""
    energy_loss = {}
    for rf_on_element in (False, True):
        line = xt.load(TEST_DATA / 'clic_dr/line_for_taper.json')
        rf = dict(voltage=5e6, harmonic=2852, phase=np.pi)
        line.append('moc', xt.MagnetOverlappedCavity(length=.5, knl=[3e-3], ksl=[0.],
                                                     **(rf if rf_on_element else {})))
        line.append('back', xt.Multipole(knl=[-3e-3]))
        if not rf_on_element:
            line.append('cavity', xt.Cavity(**rf))
        line.build_tracker()
        line.configure_radiation(model='mean')
        energy_loss[rf_on_element] = line.twiss(radiation_analysis=True).energy_loss

    xo.assert_allclose(energy_loss[True], energy_loss[False], rtol=1e-7, atol=0)
