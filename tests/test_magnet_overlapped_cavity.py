"""MagnetOverlappedCavity's longitudinal-kick model: the static fields tracked as a
straight magnet with its faces, with the RF energy kick added to each of the magnet's
kicks.
"""
import pathlib
from math import factorial

import numpy as np
import pytest
import xobjects as xo
import xtrack as xt
from scipy.constants import c as clight
from scipy.spatial.transform import Rotation
from xobjects.test_helpers import allow_kernel_compilation, for_all_test_contexts
from xtrack._temp.lorentz_reference import HarmonicField, LorentzIntegrator, StaticField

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


@pytest.mark.parametrize('preserve_angle', [False, True])
def test_longitudinal_kick_backtracks_with_angle_preservation(preserve_angle):
    rf = xt.MagnetOverlappedCavity(
        length=.3, voltage=20e6, frequency=100e6, phase=1.3,
        model='longitudinal-kick', knl=[.02, .03], ksl=[.005, -.007],
        num_kicks=3, edge_entry_active=False, edge_exit_active=False)
    line = xt.Line(elements=[rf], particle_ref=xt.Particles('proton', kinetic_energy0=100e6))
    line.config.XTRACK_CAVITY_PRESERVE_ANGLE = preserve_angle
    start = line.build_particles(**LAUNCH)
    particles = start.copy()

    line.track(particles)
    assert abs(particles.delta[0] - start.delta[0]) > .01
    assert abs(particles.px[0] - start.px[0]) > .01
    line.track(particles, backtrack=True)

    assert particles.state[0] == 1
    for name in COORDS:
        np.testing.assert_allclose(getattr(particles, name), getattr(start, name),
                                   rtol=0, atol=1e-14)


@for_all_test_contexts
@pytest.mark.parametrize('integrator, case', [
    ('uniform', 'no static fields'),
    ('uniform', 'no voltage, spin'),
    ('uniform', 'no voltage, spin, radiation'),
    ('uniform', 'no voltage, solenoid and multipoles'),
    ('uniform', 'no voltage, solenoid, spin, radiation'),
    ('teapot', 'no static fields'),
    ('teapot', 'no voltage, spin'),
    ('teapot', 'no voltage, solenoid, radiation'),
    ('yoshida-4', 'no static fields'),
    ('yoshida-4', 'no voltage, radiation'),
    ('yoshida-4', 'no voltage, solenoid, spin')])
def test_longitudinal_kick_reduces_to_the_cavity_and_to_the_magnet(test_context, case,
                                                                  integrator):
    """Faces included, those of a Magnet with "full" edges or of a UniformSolenoid,
    and the spin and mean radiation of the static fields, which backtracking leaves
    as a Magnet does. A UniformSolenoid's faces carry only its vector potential, so
    with multipoles both are off."""
    settings = dict(length=LENGTH, num_kicks=NUM_KICKS, integrator=integrator)
    if case == 'no static fields':
        element = xt.MagnetOverlappedCavity(**settings, **RF)
        reference = xt.Cavity(**settings, **RF, model='drift-kick-drift-exact')
    elif 'solenoid' in case:
        static = dict(ks=.5, **(STATIC if 'multipoles' in case else {}))
        faces = dict(edge_entry_active=0, edge_exit_active=0) if 'multipoles' in case else {}
        element = xt.MagnetOverlappedCavity(**settings, **static, **faces)
        reference = xt.UniformSolenoid(length=LENGTH, **static, **faces,
                                       num_multipole_kicks=NUM_KICKS, integrator=integrator)
    else:
        element = xt.MagnetOverlappedCavity(**settings, **STATIC)
        reference = xt.Magnet(length=LENGTH, **STATIC, num_multipole_kicks=NUM_KICKS,
                              integrator=integrator, model='drift-kick-drift-exact',
                              edge_entry_model='full', edge_exit_model='full')
    spin = dict(spin_x=.6, spin_y=0., spin_z=.8) if 'spin' in case else {}
    radiation = 'radiation' in case
    reference_particle = (dict(p0c=45.6e9, mass0=xt.ELECTRON_MASS_EV) if radiation
                          else REFERENCE)
    lines, particles = [], []
    for chosen in (element, reference):
        line = xt.Line(elements=[chosen])
        line.particle_ref = xt.Particles(**reference_particle)
        line.build_tracker(_context=test_context)
        if spin:
            line.configure_spin(True)
        if radiation:
            line.configure_radiation(model='mean')
        lines.append(line)
        particles.append(line.build_particles(**LAUNCH, **spin))

    fields = ('state', 'ax', 'ay') + COORDS + (SPIN if spin else ())
    for backtrack in (False, True):
        end = []
        for line, p in zip(lines, particles):
            line.track(p, backtrack=backtrack)
            end.append(np.array([test_context.nparray_from_context_array(
                getattr(p, name))[0] for name in fields]))
        np.testing.assert_array_equal(end[0], end[1])
        assert end[0][0] == 1
        if radiation and not backtrack:
            assert end[0][fields.index('delta')] < LAUNCH['delta'] - 1e-12
        if spin and not backtrack:
            assert abs(end[0][-3] - spin['spin_x']) > 1e-9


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


@pytest.mark.parametrize('integrator', ['adaptive', '_gauss-6'])
def test_rf_map_automatic_tapering(integrator):
    """Automatic tapering at a given delta has the same map as an explicit taper."""
    rf = xt.MagnetOverlappedCavity(length=LENGTH, model='_phase-resolved',
                                  integrator=integrator,
                                  num_kicks=NUM_KICKS,
                                  **STATIC, **RF)
    line = xt.Line(elements={'rf': rf})
    line.particle_ref = xt.Particles(**REFERENCE)
    line.build_tracker()
    line.configure_radiation(model='mean')
    start = line.build_particles(**LAUNCH)
    # The taper uses the stored delta, which can differ by round-off from
    # the value passed to build_particles.
    rf.delta_taper = start.delta[0]
    ends = []
    for flag in (False, True):
        line.tracker.track_flags.XS_FLAG_SR_TAPER = flag
        particles = start.copy()
        line.track(particles)
        assert particles.state[0] == 1
        ends.append(np.array([getattr(particles, name)[0] for name in COORDS]))
    np.testing.assert_array_equal(ends[1], ends[0])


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


def test_a_solenoid_refuses_thin_slices():
    """As a UniformSolenoid: the drift slices would drop its field. A solenoid switched
    on after thin slicing loses the particles."""
    line = xt.Line(elements={'rf': xt.MagnetOverlappedCavity(length=LENGTH, ks=.5, **RF)})
    with pytest.raises(NotImplementedError, match='only supports thick slicing'):
        line.slice_thick_elements([xt.Strategy(xt.Teapot(4, mode='thin'))])
    line = xt.Line(elements={'rf': xt.MagnetOverlappedCavity(length=LENGTH, **RF)})
    line.slice_thick_elements([xt.Strategy(xt.Teapot(4, mode='thin'))])
    line.build_tracker()
    line['rf'].ks = .5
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


RF_MODELS = ('_phase-resolved', '_phase-averaged', '_phase-resolved-paraxial',
             '_phase-resolved-frozen')
FREQUENCY = 1.3e9
RF_LENGTH = 5 * clight / FREQUENCY / 2
RF_LAUNCH = dict(x=[1e-3, -2e-3, 5e-4], px=[1e-4, -2e-4, 0.], y=[-1.5e-3, 1e-3, 0.],
                 py=[5e-5, 1e-4, 0.], zeta=[1e-3, -2e-3, 0.], delta=[1e-3, -1e-3, 0.])


@pytest.mark.parametrize('model, integrator, species, gradient, ks', [
    *((model, 'adaptive', species, 20e6, ks) for model in RF_MODELS
      for species, ks in [('electron', .5), ('proton', 0.)]),
    ('_phase-resolved', '_gauss-6', 'electron', 20e6, .5),
    ('_phase-resolved', 'adaptive', 'electron', 0., 0.),
    ('_phase-resolved-paraxial', 'adaptive', 'proton', 0., .5)])
@for_all_test_contexts
@allow_kernel_compilation
def test_rf_models_track_the_static_fields(test_context, species, gradient, ks, model, integrator):
    """Compare orbit and spin with the Lorentz and Thomas-BMT equations for
    combined fields. Disable the faces: the magnet convention omits fringe spin.
    The reduced multipole spin map retains the transverse-field rotation."""
    p0c = xt.Particles(species).mass0 * np.sqrt(400.**2 - 1)
    spin = dict(spin_x=[.6, 0., .8], spin_y=[0., .6, 0.], spin_z=[.8, .8, .6])
    rf = xt.MagnetOverlappedCavity(length=RF_LENGTH, voltage=gradient * RF_LENGTH,
                                   frequency=FREQUENCY, phase=1.2, counter_wave_amplitude=0.,
                                   edge_entry_active=0, edge_exit_active=0,
                                   _rf_edge_entry_active=0, _rf_edge_exit_active=0,
                                   num_kicks=160 if model == '_phase-resolved' else 32,
                                   ks=ks, **STATIC)
    rf.model = model
    rf.integrator = integrator
    line = xt.Line(elements={'rf': rf})
    line.particle_ref = xt.Particles(species, p0c=p0c)
    line.build_tracker(_context=test_context)
    line.configure_spin(True)
    ax = -.5 * ks * np.array(RF_LAUNCH['y'])
    ay = .5 * ks * np.array(RF_LAUNCH['x'])
    particles = xt.Particles(species, p0c=p0c, **{**RF_LAUNCH, **spin,
                                                  'px': RF_LAUNCH['px'] + ax,
                                                  'py': RF_LAUNCH['py'] + ay},
                             ax=ax, ay=ay, _context=test_context)
    line.track(particles)
    particles.move(_context=xo.ContextCpu())

    truth = xt.Particles(species, p0c=p0c, **RF_LAUNCH, **spin)
    beta_c = min(rf.synchronous_beta, 1.)
    field = HarmonicField.from_voltage([rf.wave_number, -rf.wave_number], [1., 0.], FREQUENCY,
                                       RF_LENGTH, rf.voltage, rf.phase, beta_c,
                                       charge=truth.q0)
    delay = field.k * RF_LENGTH / 2 * (1 / truth.beta0[0] - 1 / beta_c)
    field = HarmonicField(field.wave_numbers, field.amplitudes * np.exp(-1j * delay),
                          field.frequency)
    rigidity = p0c / clight / truth.q0
    scale = rigidity / RF_LENGTH
    static = StaticField(solenoid=rigidity * ks,
                         normal=[scale * k / factorial(n) for n, k in enumerate(STATIC['knl'])],
                         skew=[scale * k / factorial(n) for n, k in enumerate(STATIC['ksl'])])
    LorentzIntegrator(RF_LENGTH, rf=field, static=static, order=rf.radial_order,
                      faces=False, spin=True, rtol=1e-13, backend='c').track(truth)

    position, kick, turning = {'_phase-resolved': (1e-16, 1e-13, 1e-9),
                               '_phase-averaged': (1e-9, 1e-5, 2e-3),
                               '_phase-resolved-paraxial': (1e-9, 1e-5, 1e-3),
                               '_phase-resolved-frozen': (2e-9, 1e-4, 2e-3)}[model]
    static_kick = max(np.max(abs(truth.px - np.array(RF_LAUNCH['px']))),
                      np.max(abs(truth.py - np.array(RF_LAUNCH['py']))))
    turn = max(np.max(abs(truth.spin_x - spin['spin_x'])),
               np.max(abs(truth.spin_y - spin['spin_y'])))
    assert np.all(particles.state == 1) and np.all(truth.state == 1)
    for name in ('x', 'y'):
        xo.assert_allclose(getattr(particles, name), getattr(truth, name), rtol=0, atol=position)
    xo.assert_allclose(particles.px - particles.ax, truth.px, rtol=0, atol=kick * static_kick)
    xo.assert_allclose(particles.py - particles.ay, truth.py, rtol=0, atol=kick * static_kick)
    xo.assert_allclose(particles.zeta, truth.zeta, rtol=0, atol=max(position, 1e-14))
    gain_tolerance = {'_phase-resolved': 5e-8, '_phase-averaged': 1e-5,
                      '_phase-resolved-paraxial': 5e-6, '_phase-resolved-frozen': 2e-4}[model]
    xo.assert_allclose(particles.energy, truth.energy, rtol=0,
                       atol=gain_tolerance * gradient * RF_LENGTH
                            + 8 * np.max(np.spacing(truth.energy)))
    for name in SPIN:
        xo.assert_allclose(getattr(particles, name), getattr(truth, name), rtol=0,
                           atol=turning * turn)


@pytest.mark.parametrize('model', RF_MODELS[1:])
def test_reduced_static_spin_resolves_the_static_phase_advance(model):
    k1, length = 100., np.pi / 10
    spins = []
    for n in (0, 512):
        line = xt.Line(elements=[xt.MagnetOverlappedCavity(
            length=length, frequency=100e6, voltage=0.,
            counter_wave_amplitude=0., model=model, knl=[0., k1 * length],
            num_kicks=n, edge_entry_active=False, edge_exit_active=False)],
            particle_ref=xt.Particles('electron', p0c=10e9))
        line.build_tracker()
        line.configure_spin(True)
        p = line.build_particles(x=1e-3, y=.5e-3, spin_x=.6, spin_z=.8)
        line.track(p)
        assert p.state[0] == 1
        spins.append([getattr(p, name)[0] for name in SPIN])
    np.testing.assert_allclose(spins[0], spins[1], rtol=0, atol=1e-5)


@pytest.mark.parametrize('integrator', ['adaptive', '_gauss-8'])
def test_phase_resolved_auto_mesh_resolves_a_solenoid_helix(integrator):
    length = .1
    x, y, u, v, zeta = .00091, -.00057, .00035, -.00049, .00025
    p = xt.Particles('electron', kinetic_energy0=30e3, x=x, y=y, zeta=zeta)
    ks = clight / p.p0c[0]  # A 1 T solenoid.
    ax, ay = -.5 * ks * y, .5 * ks * x
    p.ax[:], p.ay[:] = ax, ay
    p.px[:], p.py[:] = u + ax, v + ay
    rf = xt.MagnetOverlappedCavity(length=length, ks=ks, model='_phase-resolved',
                                   integrator=integrator, edge_entry_active=False,
                                   edge_exit_active=False)
    rf.track(p)
    assert p.state[0] == 1

    inverse_pz = 1. / np.sqrt(1. - u*u - v*v)  # p0 / pz, constant in the body
    theta = ks * length * inverse_pz
    sn, cs = np.sin(theta), np.cos(theta)
    expected = [x + (u*sn + v*(1. - cs)) / ks, y + (v*sn - u*(1. - cs)) / ks,
                u*cs + v*sn, v*cs - u*sn, zeta + length*(1. - inverse_pz)]
    actual = [p.x[0], p.y[0], (p.px - p.ax)[0], (p.py - p.ay)[0], p.zeta[0]]
    np.testing.assert_allclose(actual, expected, atol=4e-10, rtol=0.)


def test_rf_models_follow_a_solenoid_with_large_canonical_momenta():
    """A particle parallel to the field has zero transverse kinetic momentum."""
    ks = 300.
    x, y = np.array([.01, 0.]), np.array([0., -.01])
    ax, ay = -.5 * ks * y, .5 * ks * x
    start = xt.Particles('electron', p0c=1e6, x=x, y=y, px=ax, py=ay, ax=ax, ay=ay)
    rf = xt.MagnetOverlappedCavity(length=.1, ks=ks, voltage=0., frequency=1e9,
                                   counter_wave_amplitude=0., num_kicks=32,
                                   edge_entry_active=0, edge_exit_active=0,
                                   _rf_edge_entry_active=0, _rf_edge_exit_active=0)
    for model in RF_MODELS:
        rf.model = model
        particles = start.copy()
        rf.track(particles)
        assert np.all(particles.state == 1), model
        xo.assert_allclose(particles.s, .1, rtol=0, atol=1e-15)
        for name in COORDS + ('ax', 'ay'):
            xo.assert_allclose(getattr(particles, name), getattr(start, name), rtol=0, atol=1e-13)


@pytest.mark.parametrize('voltage', [0., 1e3])
def test_rf_faces_inside_a_solenoid_with_large_canonical_momenta(voltage):
    ks = 300.
    x, y = np.array([.01, 0.]), np.array([0., -.01])
    ax, ay = -.5 * ks * y, .5 * ks * x
    start = xt.Particles('electron', p0c=1e6, x=x, y=y, px=ax, py=ay,
                         ax=ax, ay=ay, spin_x=.6, spin_z=.8)
    rf = xt.MagnetOverlappedCavity(length=.1, ks=ks, voltage=voltage, frequency=1e9,
                                   counter_wave_amplitude=0., num_kicks=32,
                                   edge_entry_active=0, edge_exit_active=0,
                                   model='_phase-resolved')
    line = xt.Line(elements=[rf])
    line.particle_ref = xt.Particles('electron', p0c=1e6)
    particles = start.copy()
    line.track(particles)
    assert np.all(particles.state == 1)
    if voltage == 0.:
        rf._rf_edge_entry_active = rf._rf_edge_exit_active = False
        truth = start.copy()
        line.track(truth)
        for name in COORDS + SPIN:
            xo.assert_allclose(getattr(particles, name), getattr(truth, name), rtol=0, atol=1e-14)
        rf._rf_edge_entry_active = rf._rf_edge_exit_active = True
    line.track(particles, backtrack=True)
    for name in COORDS + SPIN:
        xo.assert_allclose(getattr(particles, name), getattr(start, name), rtol=0, atol=1e-11)


@pytest.mark.parametrize('ks', [25., -300.])
def test_paraxial_rf_face_spin_inside_a_solenoid(ks):
    """The RF-face Thomas-BMT rotation uses the kinetic orbit tangent."""
    k = 2 * np.pi * 1e9 / clight
    rf = xt.MagnetOverlappedCavity(
        length=.1, frequency=1e9, phase=.2, voltage=4e4, ks=ks, num_kicks=4,
        model='_phase-resolved-paraxial', counter_wave_amplitude=0.,
        edge_entry_active=False, edge_exit_active=False, _rf_edge_exit_active=False)
    ref = xt.Particles('electron', gamma0=3.)
    line = xt.Line(elements=[rf], particle_ref=ref)
    line.configure_spin(True)
    x, y = np.array([.007, -.005]), np.array([-.003, .006])
    ax, ay = -.5 * rf.ks * y, .5 * rf.ks * x
    # Parallel kinetic launch followed by a nonmeridional launch.
    start = line.build_particles(x=x, y=y, px=ax + [0., .025], py=ay + [0., -.02],
                                 ax=ax, ay=ay, spin_x=.6, spin_y=0., spin_z=.8)
    particles = start.copy()
    line.track(particles)
    assert np.all(particles.state == 1)

    # Undo the body without the entrance spin kick. The open plane removes
    # the reduced scalar potential from the energy, which is restored below.
    rf._rf_edge_entry_active = False
    line.track(particles, backtrack=True)
    assert np.all(particles.state == 1)
    beta0 = ref.beta0[0]
    phase_in = .5 * np.pi + rf.phase - k * start.zeta / beta0
    phase_out = .5 * np.pi + rf.phase - k * particles.zeta / beta0
    X, Y = k * x, k * y
    alpha = -rf.voltage / (ref.mass0 * k * rf.length)  # q E_z/(mc^2 k)
    energy_in = start.energy / ref.mass0
    energy_out = particles.energy / ref.mass0 + alpha * (X**2 + Y**2) * np.sin(phase_out) / 4
    gamma = .5 * (energy_in + energy_out)
    p = np.sqrt(gamma**2 - 1)
    p0 = ref.p0c[0] / ref.mass0
    ux = p0 * (.5 * (start.px + particles.px) - ax)
    uy = p0 * (.5 * (start.py + particles.py) - ay)
    pz = np.sqrt(p**2 - ux**2 - uy**2)
    c_E = start.anomalous_magnetic_moment + 1 / (gamma + 1)
    rho = .5 * c_E * alpha * np.cos(.5 * (phase_in + phase_out))
    # Radial electric impulse and its longitudinal energy change at the face.
    impulse = np.array([-X * rho, -Y * rho, c_E * (energy_out - energy_in)])
    theta = np.cross(np.array([ux, uy, pz]).T, impulse.T) / pz[:, None]
    theta[:, 2] *= pz / p  # Paraxial longitudinal factor in the axial rotation.
    assert abs(theta[0, 2]) < 1e-17 and abs(theta[1, 2]) > 1e-7
    spin_in = np.array([start.spin_x, start.spin_y, start.spin_z]).T
    spin_out = np.array([particles.spin_x, particles.spin_y, particles.spin_z]).T
    np.testing.assert_allclose(spin_out, Rotation.from_rotvec(theta).apply(spin_in),
                               rtol=0, atol=2e-13)


@pytest.mark.parametrize('model, integrator, static, ks, faces', [
    *((model, 'adaptive', True, ks, True) for model in RF_MODELS[:-1] for ks in (0., .1)),
    ('_phase-resolved', '_gauss-6', True, 0., True),
    ('_phase-resolved', '_gauss-6', True, .1, True),
    ('_phase-resolved', 'adaptive', False, 0., True),
    ('_phase-averaged', 'adaptive', False, 0., True),
    ('_phase-resolved-paraxial', 'adaptive', True, .1, False)])
def test_rf_models_slice_and_backtrack_orbit_and_spin(model, integrator, static, ks, faces):
    """Equal cells give equal sliced and whole maps, and both retrace the
    entrance even when the RF and static spin rotations do not commute."""
    rf = xt.MagnetOverlappedCavity(
        length=.6, frequency=1e9, voltage=3e6, phase=.7,
        model=model, integrator=integrator, counter_wave_amplitude=0., num_kicks=24,
        ks=ks, knl=[.02, .03, .1] if static else [0.],
        ksl=[.01, .02, .08] if static else [0.],
        edge_entry_active=faces, edge_exit_active=faces,
        _rf_edge_entry_active=faces, _rf_edge_exit_active=faces)
    whole = xt.Line(elements={'rf': rf, 'end': xt.Marker()},
                    particle_ref=xt.Particles('electron', gamma0=5.))
    sliced = whole.copy()
    sliced.slice_thick_elements([xt.Strategy(xt.Teapot(2, mode='thick'))])
    start = whole.build_particles(x=.003, y=.001, px=.01, py=-.005,
                                  spin_x=.6, spin_z=.8)
    ends = []
    for line in (whole, sliced):
        line.configure_spin(True)
        particles = start.copy()
        line.track(particles, ele_stop='end')
        assert particles.state[0] == 1
        assert abs(particles.spin_y[0]) > 1e-6
        xo.assert_allclose(particles.spin_x**2 + particles.spin_y**2 + particles.spin_z**2,
                           1., rtol=0, atol=1e-13)
        ends.append(np.array([getattr(particles, name)[0]
                              for name in COORDS + ('ax', 'ay') + SPIN]))
        line.track(particles, backtrack=True)
        assert particles.state[0] == 1
        for name in COORDS:
            xo.assert_allclose(getattr(particles, name), getattr(start, name), rtol=0, atol=1e-14)
        for name in SPIN:
            xo.assert_allclose(getattr(particles, name), getattr(start, name), rtol=0, atol=1e-12)
    xo.assert_allclose(ends[1], ends[0], rtol=0, atol=1e-12)


@pytest.mark.parametrize('faces', [True, False])
def test_frozen_backtrack_spin(faces):
    # The inverse of the discrete spin map must undo its rotations even when
    # RF and static spin rotations do not commute.
    rf = xt.MagnetOverlappedCavity(
        length=.6, frequency=1e9, voltage=3e6, phase=.7,
        model='_phase-resolved-frozen', counter_wave_amplitude=0., num_kicks=24,
        ks=.1, knl=[.02, .03, .1], ksl=[.01, .02, .08],
        edge_entry_active=faces, edge_exit_active=faces,
        _rf_edge_entry_active=faces, _rf_edge_exit_active=faces)
    line = xt.Line(elements=[rf], particle_ref=xt.Particles('electron', gamma0=5.))
    line.build_tracker()
    line.configure_spin(True)
    start = line.build_particles(x=.003, y=.001, px=.01, py=-.005,
                                 spin_x=.6, spin_z=.8)
    p = start.copy()
    line.track(p)
    assert p.state[0] == 1
    assert abs(p.spin_y[0]) > 1e-6
    xo.assert_allclose(p.spin_x**2 + p.spin_y**2 + p.spin_z**2, 1.,
                       rtol=0, atol=1e-13)
    line.track(p, backtrack=True)
    assert p.state[0] == 1
    for name in COORDS + SPIN:
        xo.assert_allclose(getattr(p, name), getattr(start, name), rtol=0, atol=1e-12)


@pytest.mark.parametrize('ks', [0., .5])
def test_frozen_slices_with_static_fields(ks):
    """The frozen slices have their own nominal programme; at small gain
    the whole and sliced orbits agree to round-off."""
    lines = []
    for slicing in (None, xt.Teapot(2, mode='thick')):
        rf = xt.MagnetOverlappedCavity(length=RF_LENGTH, voltage=20e6 * RF_LENGTH,
                                       frequency=FREQUENCY, phase=1.2, counter_wave_amplitude=0.,
                                       num_kicks=32, ks=ks, **STATIC)
        rf.model = '_phase-resolved-frozen'
        line = xt.Line(elements={'rf': rf, 'end': xt.Marker()})
        if slicing is not None:
            line.slice_thick_elements([xt.Strategy(slicing)])
        line.particle_ref = xt.Particles('electron', p0c=200e6)
        line.build_tracker()
        line.configure_spin(True)
        lines.append(line)

    start = lines[0].build_particles(**RF_LAUNCH, spin_x=.6, spin_z=.8)
    spin_errors = []
    for n in (32, 64):
        ends = [start.copy(), start.copy()]
        for line, p in zip(lines, ends):
            line['rf'].num_kicks = n
            line.track(p, ele_stop='end')
            assert np.all(p.state == 1)
        assert np.max(abs(ends[0].px - start.px)) > 1e-5
        for name in COORDS + ('ax', 'ay'):
            xo.assert_allclose(getattr(ends[1], name), getattr(ends[0], name),
                               rtol=0, atol=1e-12)
        spin_errors.append(max(np.max(abs(getattr(ends[1], name) - getattr(ends[0], name)))
                               for name in SPIN))
        for line, p in zip(lines, ends):
            line.track(p, backtrack=True)
            assert np.all(p.state == 1)
            for name in COORDS:
                xo.assert_allclose(getattr(p, name), getattr(start, name), rtol=0, atol=1e-14)
            for name in SPIN:
                xo.assert_allclose(getattr(p, name), getattr(start, name), rtol=0, atol=1e-12)
    # Each slice starts at the exact nominal delay; the body integrates that
    # delay at second order, so the spin discrepancy converges with the mesh.
    assert spin_errors[1] < spin_errors[0] / 3 + 1e-13


def test_line_with_static_fields_saves_as_json(tmp_path):
    line = xt.Line(elements=[xt.MagnetOverlappedCavity(length=LENGTH, **STATIC, **RF,
                                                       integrator='teapot')],
                   element_names=['rf'])
    line.to_json(tmp_path / 'line.json')
    restored = xt.load(tmp_path / 'line.json')
    np.testing.assert_array_equal(restored['rf'].knl, line['rf'].knl)
    np.testing.assert_array_equal(restored['rf'].ksl, line['rf'].ksl)
    assert restored['rf'].integrator == 'teapot'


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


@pytest.mark.parametrize('model', ['_phase-resolved', '_phase-resolved-paraxial',
                                   'longitudinal-kick'])
def test_tilted_moc_exit_slice_follows_parent_length(model):
    whole = xt.Line(elements={'rf': xt.MagnetOverlappedCavity(
        model=model, length=.6, voltage=4e6, frequency=1e9, phase=1.1,
        num_kicks=120, ks=.8, knl=[0., .5, 3.], ksl=[0., .2],
        rot_y_rad=.03, rot_shift_anchor=.3)},
        particle_ref=xt.Particles('electron', gamma0=40.))
    sliced = whole.copy()
    sliced.slice_thick_elements([xt.Strategy(xt.Uniform(2, mode='thick'))])
    # Accept old serialized absolute exit offsets, then follow the parent's length.
    old = sliced.to_dict()
    edge = old['elements']['rf..exit_map']
    edge.pop('_slice_offset_fraction', None)
    edge['slice_offset'] = .6
    restored = xt.Line.from_dict(old)
    whole['rf'].length = .8
    p = whole.build_particles(x=.003, y=.001, px=.002, py=.003)
    for line in (sliced, restored):
        line['rf'].length = .8
        q = p.copy()
        ref = p.copy()
        whole.track(ref)
        line.track(q)
        assert q.state[0] == ref.state[0] == 1
        for name in COORDS:
            xo.assert_allclose(getattr(q, name), getattr(ref, name), rtol=0, atol=1e-12)
        assert line['rf..exit_map'].slice_offset == .8


@pytest.mark.parametrize('model', ['longitudinal-kick', '_phase-resolved',
                                   '_phase-averaged', '_phase-resolved-paraxial',
                                   '_phase-resolved-frozen'])
def test_overlapped_solenoid_species_scaling(model):
    ks = .4
    line = xt.Line(elements={'rf': xt.MagnetOverlappedCavity(
        length=.6, ks=ks, voltage=0., frequency=0., model=model,
        counter_wave_amplitude=0., num_kicks=64,
        edge_entry_active=False, edge_exit_active=False)},
        particle_ref=xt.Particles('proton', p0c=1e9))
    line.build_tracker()
    line.configure_spin(True)
    for chi in (2., .5, -1.):
        launch = dict(p0c=1e9, delta=.02, x=.003, y=.001,
                      px=.002, py=-.001, ax=-chi * ks * .001 / 2,
                      ay=chi * ks * .003 / 2, spin_x=.6, spin_z=.8)
        p = xt.Particles('proton', charge_ratio=chi, mass_ratio=1., **launch)
        q = xt.Particles('proton', **launch)
        line['rf'].ks = ks
        line.track(p)
        line['rf'].ks = chi * ks
        line.track(q)
        assert p.state[0] == q.state[0] == 1
        for name in COORDS + ('ax', 'ay', 'spin_x', 'spin_y', 'spin_z'):
            xo.assert_allclose(getattr(p, name), getattr(q, name), rtol=0, atol=2e-12)


def test_model_switch_keeps_overlapped_cavity_serializable():
    rf = xt.MagnetOverlappedCavity(length=1., frequency=1e9, voltage=1e6,
                                   model='_phase-resolved', radial_order=4)
    for model in ('adaptive', 'longitudinal-kick'):
        with pytest.raises(ValueError, match='radial_order'):
            rf.model = model
        assert rf.model == '_phase-resolved'
    rf.radial_order = xt.Cavity().radial_order
    for model in ('adaptive', 'longitudinal-kick'):
        rf.model = model
        restored = xt.MagnetOverlappedCavity.from_dict(rf.to_dict())
        assert restored.model == model
