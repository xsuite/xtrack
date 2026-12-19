import pathlib

import numpy as np
import pytest
import xobjects as xo
from madng_tpsa import Descriptor, Tpsa, TpsaMap, compose, lie_exp
from xobjects.test_helpers import allow_kernel_compilation

import xtrack as xt
import xtrack.tpsa as xtpsa
from xtrack._temp import lhc_match as lm
from xtrack.tpsa import KnobParameters
from xtrack.tpsa.particles import COORDS
from xtrack.tpsa.match_action import set_jacobian, set_param_jacobian
from xtrack.tpsa.optics import TpsaOptics
from xtrack.twiss.twiss_init import _6d_w_matrix

test_data_folder = pathlib.Path(
    __file__).parent.joinpath('../test_data').absolute()

P0C = 7e12
MASS0 = xt.PROTON_MASS_EV
# Off-axis seed with all six coordinates non-zero, so no residual hides in a zero.
BETA0 = P0C / np.sqrt(P0C**2 + MASS0**2)
def _pzeta_from_delta(delta):
    delta_beta0 = delta * BETA0
    return (np.sqrt(delta_beta0**2 + 2 * delta * BETA0**2 + 1) - 1) / BETA0**2
_delta0 = 2e-3
X0 = dict(x=1e-4, px=1.5e-4, y=-1e-4, py=1e-4, zeta=1e-3, pzeta=_pzeta_from_delta(_delta0))

_SUPPORTED_FLOAT_OR_TPSA_ELEMENTS = [
    ("b", xt.Bend, {"length": 1.0, "k0": 0.01}, "k0"),
    ("rb", xt.RBend, {"length_straight": 1.0, "k0": 0.01}, "k0"),
    ("q", xt.Quadrupole, {"length": 1.0, "k1": 0.1}, "k1"),
    ("s", xt.Sextupole, {"length": 1.0, "k2": 0.2}, "k2"),
    ("o", xt.Octupole, {"length": 1.0, "k3": 0.3}, "k3"),
    ("sol", xt.UniformSolenoid, {"length": 1.0, "ks": 0.01}, "ks"),
]


def _line(k1=0.1):
    elements = []
    element_names = []
    for name, element_cls, kwargs, field in _SUPPORTED_FLOAT_OR_TPSA_ELEMENTS:
        element_kwargs = dict(kwargs)
        if field == "k1":
            element_kwargs[field] = k1
        elements.append(element_cls(**element_kwargs))
        element_names.append(name)

    line = xt.Line(
        elements=elements,
        element_names=element_names,
    )
    line.particle_ref = xt.Particles(p0c=7e12, mass0=xt.PROTON_MASS_EV)
    line.build_tracker()
    return line


def _particle():
    return xt.Particles(
        x=1e-4,
        px=2e-5,
        y=0.0,
        py=0.0,
        zeta=0.0,
        delta=0.0,
        p0c=7e12,
        mass0=xt.PROTON_MASS_EV,
    )


def _map(truncation_order=1, descriptor=None):
    return xtpsa.ParticlesTpsa(
        truncation_order=truncation_order,
        descriptor=descriptor,
        x=1e-4, px=2e-5, y=0.0, py=0.0, zeta=0.0, delta=0.0,
        p0c=7e12,
        mass0=xt.PROTON_MASS_EV,
    )


@allow_kernel_compilation
def test_tpsa_tracking_error_marks_particle_lost():
    class IllegalTpsaOperation(xt.BeamElement):
        _extra_c_sources = [r"""
            #include "xtrack/headers/track.h"

            GPUFUN
            void IllegalTpsaOperation_track_local_particle(
                    IllegalTpsaOperationData el, LocalParticle* part0) {
                START_PER_PARTICLE_BLOCK(part0, part)
                    xt_float_or_tpsa zero = 0.0;
                    LocalParticle_set_x(part, sqrt(zero));
                END_PER_PARTICLE_BLOCK;
            }
        """]

    line = xt.Line(elements=[IllegalTpsaOperation()])
    line.particle_ref = xt.Particles(p0c=P0C, mass0=MASS0)
    line.build_tracker(compile=False)
    particles = _map()

    with pytest.raises(RuntimeError, match="TPSA map lost"):
        line.track(particles)

    assert particles._xobject.state == -50


@allow_kernel_compilation
def test_xt_float_or_tpsa_captures_madng_expression_temporary():
    class CheckXtFloatOrTpsaTemporaryCapture(xt.BeamElement):
        _extra_c_sources = [r"""
            #include "xtrack/headers/track.h"

            GPUFUN
            void CheckXtFloatOrTpsaTemporaryCapture_track_local_particle(
                    CheckXtFloatOrTpsaTemporaryCaptureData el, LocalParticle* part0) {
                START_PER_PARTICLE_BLOCK(part0, part)
                    xt_float_or_tpsa source = LocalParticle_get_x(part);
                    auto expression = source + source;
                    xt_float_or_tpsa result = expression;
                    if (expression.ptr() != nullptr || result[0] != 2.0 * source[0]) {
                        LocalParticle_set_state(part, -1);
                    }
                END_PER_PARTICLE_BLOCK;
            }
        """]

    line = xt.Line(elements=[CheckXtFloatOrTpsaTemporaryCapture()])
    line.particle_ref = xt.Particles(p0c=P0C, mass0=MASS0)
    line.build_tracker(compile=False)
    particles = _map(truncation_order=3)
    line.track(particles)

    assert particles._xobject.state == 1


def test_tracking_scopes_tracker_tpsa_config():
    line = _line()
    assert line.tracker.config.XTRACK_TPSA_TRACK is False

    line.track(_map())

    assert line.tracker.config.XTRACK_TPSA_TRACK is False
    assert any(
        ("XTRACK_TPSA_TRACK", True) in key
        for key in line.tracker.track_kernel
    )

    line.tracker.config.XTRACK_TPSA_TRACK = True
    line.track(_particle())
    assert line.tracker.config.XTRACK_TPSA_TRACK is True


def test_particles_tpsa_requires_synrad_disabled():
    line = _line()
    line.config.XTRACK_MULTIPOLE_NO_SYNRAD = False
    m = _map()

    with pytest.raises(NotImplementedError, match="synchrotron radiation"):
        line.track(m)

    assert line.tracker.config.XTRACK_TPSA_TRACK is False


def test_tpsa_line_track_matches_scalar_const_part():
    line_scalar = _line()
    part = _particle()
    line_scalar.track(part)

    line_tpsa = _line()
    m = _map()
    line_tpsa.track(m)

    assert np.allclose(
        m.const_part,
        [
            float(part.x[0]),
            float(part.px[0]),
            float(part.y[0]),
            float(part.py[0]),
            float(part.zeta[0]),
            float(part.delta[0]),
        ],
        rtol=0,
        atol=1e-15,
    )


def test_tpsa_roll_inside_solenoid():
    p = xtpsa.ParticlesTpsa(p0c=P0C, mass0=MASS0)
    ks = .1
    line = xt.Line(elements=[
        xt.UniformSolenoid(length=1., ks=ks, edge_exit_active=False),
        xt.Rotation(rot_s_rad=-.37),
    ])
    line.build_tracker(compile=False)
    line.track(p)

    # The symmetric-gauge relation (ax, ay) = ks/2 * (-y, x) holds to first order.
    ax = p._local_series['ax']
    ay = p._local_series['ay']
    xo.assert_allclose(ax.grad(), -ks / 2 * np.asarray(p.y.grad()), atol=1e-14)
    xo.assert_allclose(ay.grad(), ks / 2 * np.asarray(p.x.grad()), atol=1e-14)


def test_tpsa_element_track_matches_scalar_const_part():
    element_scalar = xt.Quadrupole(length=1.0, k1=0.1)
    part = _particle()
    element_scalar.track(part)

    element_tpsa = xt.Quadrupole(length=1.0, k1=0.1)
    m = _map()
    element_tpsa.track(m)

    assert np.allclose(
        m.const_part,
        [
            float(part.x[0]),
            float(part.px[0]),
            float(part.y[0]),
            float(part.py[0]),
            float(part.zeta[0]),
            float(part.delta[0]),
        ],
        rtol=0,
        atol=1e-15,
    )


@pytest.mark.parametrize('change_time', [False, True])
def test_tpsa_multiturn_track_matches_scalar_const_part(change_time):
    line_scalar = _line()
    part = _particle()
    m = _map()
    initial_turns = 0.
    if change_time:
        # Exercise the public setter after a counter has already been set.
        part.reference_turns = m.reference_turns = 1.
        period = line_scalar.get_length() / (float(part.beta0[0]) * 299792458.)
        part.time_s = m.time_s = 4 * period
        assert np.isnan(part.reference_turns)
        assert np.isnan(m.reference_turns)
        part.time_s_error = m.time_s_error = 1e-24
        initial_turns = 4.
    line_scalar.track(part, num_turns=2)

    line_tpsa = _line()
    line_tpsa.track(m, num_turns=2)

    xo.assert_allclose(m.time_s, part.time_s, rtol=1e-15)
    xo.assert_allclose(m.to_particles().time_s, part.time_s, rtol=1e-15)
    assert m.time_s_error == m.to_particles().time_s_error == part.time_s_error
    xo.assert_allclose([m.reference_turns, part.reference_turns,
                       m.to_particles().reference_turns], initial_turns + 2, rtol=1e-15)

    assert np.allclose(
        m.const_part,
        [
            float(part.x[0]),
            float(part.px[0]),
            float(part.y[0]),
            float(part.py[0]),
            float(part.zeta[0]),
            float(part.delta[0]),
        ],
        rtol=0,
        atol=1e-15,
    )


@allow_kernel_compilation
def test_tpsa_local_particle_freezing_and_turn_state():
    line = xt.Line(elements=[xt.Drift(length=1.0)])
    line.particle_ref = xt.Particles(p0c=7e12, mass0=xt.PROTON_MASS_EV)
    line.freeze_vars(["x"])
    line.build_tracker(use_prebuilt_kernels=False)
    m = _map()

    x_before = m.x.copy()
    line.track(m, num_turns=2)

    assert m.x == x_before
    assert m._xobject.at_turn == 2


def test_tpsa_reference_energy_change_matches_scalar():
    delta_p0c = 1e9
    p0c = P0C + delta_p0c
    line_scalar = xt.Line(elements=[xt.ReferenceEnergyChange(p0c=p0c)])
    part = _particle()
    line_scalar.track(part)

    line_tpsa = xt.Line(elements=[xt.ReferenceEnergyChange(p0c=p0c)])
    line_tpsa.build_tracker()
    m = _map()
    line_tpsa.track(m)

    assert m.p0c == pytest.approx(float(part.p0c[0]))
    assert m.delta.const_part == pytest.approx(float(part.delta[0]))


def test_scalar_track_tpsa_enabled_element_uses_const_part():
    line_scalar = _line(k1=0.125)
    part_scalar = _particle()
    line_scalar.track(part_scalar)

    line_tpsa_enabled = _line(k1=0.125)
    descriptor = Descriptor(var_names=COORDS, order=1, param_names=1, param_order=1)
    line_tpsa_enabled["q"].k1 = descriptor.param(1, 0.125)
    part_tpsa_enabled = _particle()
    line_tpsa_enabled.track(part_tpsa_enabled)

    assert np.allclose(
        [
            float(part_tpsa_enabled.x[0]),
            float(part_tpsa_enabled.px[0]),
            float(part_tpsa_enabled.y[0]),
            float(part_tpsa_enabled.py[0]),
            float(part_tpsa_enabled.zeta[0]),
            float(part_tpsa_enabled.delta[0]),
        ],
        [
            float(part_scalar.x[0]),
            float(part_scalar.px[0]),
            float(part_scalar.y[0]),
            float(part_scalar.py[0]),
            float(part_scalar.zeta[0]),
            float(part_scalar.delta[0]),
        ],
        rtol=0,
        atol=1e-15,
    )


def test_tpsa_tracking_rejects_turn_by_turn_monitor():
    line = _line()

    with pytest.raises(NotImplementedError, match="turn-by-turn"):
        line.track(_map(), turn_by_turn_monitor=True)


def test_tpsa_tracking_rejects_particles_monitor_element():
    monitor = xt.ParticlesMonitor(num_particles=1, start_at_turn=0, stop_at_turn=1)
    line = xt.Line(elements=[monitor])
    line.particle_ref = xt.Particles(p0c=P0C, mass0=MASS0)
    line.build_tracker(compile=False)

    with pytest.raises(NotImplementedError, match="ParticlesMonitor elements"):
        line.track(_map())


def test_line_disable_tpsa_elements():
    line = _line(k1=0.125)
    descriptor = Descriptor(var_names=COORDS, order=1, param_names=1, param_order=1)
    line["q"].k1 = descriptor.param(1, 0.125)

    assert np.array_equal(line.attr['_tpsa_enabled'], [0, 0, 1, 0, 0, 0])

    line.disable_tpsa_elements()

    assert np.array_equal(line.attr['_tpsa_enabled'], np.zeros(6))
    assert line["q"].k1 == 0.125


def test_disable_keep_series_then_reuse_matches_fresh_series():
    descriptor = Descriptor(var_names=COORDS, order=2, param_names=1, param_order=1)
    line = _line()
    quad = line.element_dict["q"]
    k1_series = 2.0 * descriptor.param(1, 0.0625)
    quad.k1 = k1_series
    owned = quad.k1
    assert owned is not k1_series
    assert owned.equals(k1_series, tol=0.0)

    quad.disable_tpsa(keep_series=True)
    assert not quad._xobject._tpsa_enabled
    assert quad.k1 == 0.125

    quad.k1 = 0.3
    quad.enable_tpsa(descriptor, reuse_cached=True)
    assert quad.k1 is owned
    assert k1_series.const_part == 0.125
    assert quad.k1.const_part == 0.3
    assert quad.k1.param_grad() == [2.0]

    fresh_line = _line()
    fresh_line.element_dict["q"].k1 = 2.0 * descriptor.param(1, 0.15)
    reused, fresh = _map(2, descriptor), _map(2, descriptor)
    line.track(reused)
    fresh_line.track(fresh)
    for coord in COORDS:
        assert getattr(reused, coord).equals(getattr(fresh, coord), tol=0.0)


def test_enable_reuse_cached_guards():
    descriptor = Descriptor(var_names=COORDS, order=1, param_names=1, param_order=1)
    other = Descriptor(var_names=COORDS, order=2, param_names=1, param_order=1)
    quad = _line().element_dict["q"]
    with pytest.raises(ValueError, match="No cached"):
        quad.enable_tpsa(descriptor, reuse_cached=True)

    quad.k1 = descriptor.param(1, 0.1)
    with pytest.raises(ValueError, match="TPSA-disabled"):
        quad.enable_tpsa(descriptor, reuse_cached=True)

    quad.disable_tpsa(keep_series=True)
    with pytest.raises(ValueError, match="another descriptor"):
        quad.enable_tpsa(other, reuse_cached=True)
    quad.enable_tpsa(descriptor, reuse_cached=True)

    quad.disable_tpsa(keep_series=True)
    quad.disable_tpsa()
    with pytest.raises(ValueError, match="No cached"):
        quad.enable_tpsa(descriptor, reuse_cached=True)


def test_build_tracker_preserves_tpsa_enabled_elements_moved_to_common_buffer():
    ctx = xo.ContextCpu()
    buffer_a = ctx.new_buffer(capacity=1024)
    buffer_b = ctx.new_buffer(capacity=1024)

    q1 = xt.Quadrupole(length=1.0, k1=0.1, _buffer=buffer_a)
    q2 = xt.Quadrupole(length=1.0, k1=0.2, _buffer=buffer_b)
    descriptor = Descriptor(var_names=COORDS, order=1, param_names=1, param_order=1)
    k1_tpsa = descriptor.param(1, 0.2)
    q2.k1 = k1_tpsa
    owned = q2.k1
    assert owned is not k1_tpsa
    q2_handles = q2._tpsa_handles

    line = xt.Line(elements=[q1, q2], element_names=["q1", "q2"])
    line.particle_ref = xt.Particles(p0c=7e12, mass0=xt.PROTON_MASS_EV)

    assert line._element_dict["q1"]._buffer is not line._element_dict["q2"]._buffer
    line.build_tracker(compile=False)

    q1_after = line._element_dict["q1"]
    q2_after = line._element_dict["q2"]
    assert q2_after is q2
    assert q2_after._tpsa_handles is q2_handles
    assert q1_after._buffer is q2_after._buffer
    assert q2_after._buffer is line.tracker._buffer
    assert q2_after._xobject._tpsa_enabled
    assert q2_after.k1 is owned
    assert q2_after.k1.const_part == pytest.approx(0.2)

    scalar_line = xt.Line(
        elements=[
            xt.Quadrupole(length=1.0, k1=0.1),
            xt.Quadrupole(length=1.0, k1=0.2),
        ],
        element_names=["q1", "q2"],
    )
    scalar_line.particle_ref = xt.Particles(p0c=7e12, mass0=xt.PROTON_MASS_EV)
    scalar_line.build_tracker()

    p_ref = xt.Particles(
        x=1e-4, px=2e-5, y=0.0, py=0.0, zeta=0.0, delta=0.0,
        p0c=7e12, mass0=xt.PROTON_MASS_EV,
    )
    p_moved = p_ref.copy()
    scalar_line.track(p_ref)
    line.track(p_moved)

    assert np.allclose(
        [
            float(p_moved.x[0]),
            float(p_moved.px[0]),
            float(p_moved.y[0]),
            float(p_moved.py[0]),
            float(p_moved.zeta[0]),
            float(p_moved.delta[0]),
        ],
        [
            float(p_ref.x[0]),
            float(p_ref.px[0]),
            float(p_ref.y[0]),
            float(p_ref.py[0]),
            float(p_ref.zeta[0]),
            float(p_ref.delta[0]),
        ],
        rtol=0,
        atol=1e-15,
    )


def test_tpsa_enabled_element_copy_is_rejected():
    q = xt.Quadrupole(length=1.0, k1=0.1)
    descriptor = Descriptor(var_names=COORDS, order=1, param_names=1, param_order=1)
    k1_tpsa = descriptor.param(1, 0.1)
    q.k1 = k1_tpsa

    with pytest.raises(NotImplementedError, match="Copying TPSA-enabled"):
        q.copy()


def test_float_or_tpsa_field_assignment():
    line = _line()
    descriptor = Descriptor(var_names=COORDS, order=1, param_names=1, param_order=1)
    line["q"].k1 = descriptor.param(1, 0.1)

    assert line["q"]._tpsa_enabled
    assert line["q"].k1.const_part == pytest.approx(0.1)


@pytest.mark.parametrize("name, element_cls, kwargs, field", _SUPPORTED_FLOAT_OR_TPSA_ELEMENTS)
def test_supported_float_or_tpsa_elements_accept_tpsa_fields(
        name, element_cls, kwargs, field):
    element = element_cls(**kwargs)
    descriptor = Descriptor(var_names=COORDS, order=1, param_names=1, param_order=1)

    setattr(element, field, descriptor.param(1, kwargs[field]))

    assert element._tpsa_enabled
    assert getattr(element, field).const_part == pytest.approx(kwargs[field])


def test_tpsa_enabled_element_to_dict_is_rejected():
    line = _line()
    descriptor = Descriptor(var_names=COORDS, order=1, param_names=1, param_order=1)
    line["q"].k1 = descriptor.param(1, 0.1)

    with pytest.raises(NotImplementedError, match="Serializing TPSA-enabled"):
        line["q"].to_dict()


def test_tpsa_constructor_assignment_without_container_is_rejected():
    descriptor = Descriptor(6, 1, param_names=1, param_order=1)

    with pytest.raises(ValueError, match="without an owning container"):
        xt.Quadrupole(length=1.0, k1=descriptor.param(1, 0.1))


def test_parametric_element_field_tracks_with_shared_descriptor():
    line = _line()
    descriptor = Descriptor(var_names=COORDS, order=1, param_names=1, param_order=1)
    line["q"].k1 = descriptor.param(1, 0.1)

    m = _map(descriptor=descriptor)
    line.track(m)

    assert m.num_params == 1
    assert m.x.param_grad()[0] != 0


def test_particles_tpsa_rejects_descriptor_shape_mismatch():
    descriptor = Descriptor(5, 1)
    with pytest.raises(ValueError, match="6 variables"):
        _map(descriptor=descriptor)


def test_tpsa_match_optics():
    collider = xt.Environment.from_json(test_data_folder /
                    'hllhc15_thick/hllhc15_collider_thick.json')
    collider.vars.load(test_data_folder /
                    'hllhc15_thick/opt_round_150_1500.madx')

    line = collider.lhcb1
    tw0 = line.twiss()

    lm.set_var_limits_and_steps(collider)

    # Match with Xsuite Targets
    opt = line.match(
    solve=False,
    default_tol={None: 1e-8, 'betx': 1e-6, 'bety': 1e-6, 'alfx': 1e-6, 'alfy': 1e-6},
    start='s.ds.l8.b1', end='ip1',
    init=tw0, init_at=xt.START,
    vary=[
        # Only IR8 quadrupoles including DS
        xt.VaryList(['kq6.l8b1', 'kq7.l8b1', 'kq8.l8b1', 'kq9.l8b1', 'kq10.l8b1',
            'kqtl11.l8b1', 'kqt12.l8b1', 'kqt13.l8b1',
            'kq4.l8b1', 'kq5.l8b1', 'kq4.r8b1', 'kq5.r8b1',
            'kq6.r8b1', 'kq7.r8b1', 'kq8.r8b1', 'kq9.r8b1',
            'kq10.r8b1', 'kqtl11.r8b1', 'kqt12.r8b1', 'kqt13.r8b1'])],
    targets=[
        xt.TargetSet(at='ip8', tars=('betx', 'bety', 'alfx', 'alfy', 'dx', 'dpx'), value=tw0, weight=1),
        xt.TargetSet(at='ip1', betx=0.15, bety=0.1, alfx=0, alfy=0, dx=0, dpx=0, weight=1),
        xt.TargetRelPhaseAdvance('mux', value = tw0['mux', 'ip1.l1'] - tw0['mux', 's.ds.l8.b1'], start='s.ds.l8.b1', end='ip1.l1', weight=1),
        xt.TargetRelPhaseAdvance('muy', value = tw0['muy', 'ip1.l1'] - tw0['muy', 's.ds.l8.b1'], start='s.ds.l8.b1', end='ip1.l1', weight=1),
    ],
    use_tpsa=True, tpsa_backend="madng_tpsa")

    # The action keeps the parametric maps internally; line variables stay scalar so
    # that the optimizer can log and update them.
    for name in opt.actions[0].vary_names:
        assert isinstance(line.vars.val[name], float)

    opt.step(30)

    assert opt._err.call_counter < 20
    assert len(opt.log()) < 10

    tw = line.twiss(init=tw0, start='s.ds.l8.b1', end='ip1')

    xo.assert_allclose(tw['betx', 'ip1'], 0.15, atol=1e-6, rtol=0)
    xo.assert_allclose(tw['bety', 'ip1'], 0.1, atol=1e-6, rtol=0)
    xo.assert_allclose(tw['alfx', 'ip1'], 0., atol=1e-6, rtol=0)
    xo.assert_allclose(tw['alfy', 'ip1'], 0., atol=1e-6, rtol=0)
    xo.assert_allclose(tw['dx', 'ip1'], 0., atol=1e-6, rtol=0)
    xo.assert_allclose(tw['dy', 'ip1'], 0., atol=1e-6, rtol=0)

    xo.assert_allclose(tw['betx', 'ip8'], tw0['betx', 'ip8'], atol=1e-6, rtol=0)
    xo.assert_allclose(tw['bety', 'ip8'], tw0['bety', 'ip8'], atol=1e-6, rtol=0)
    xo.assert_allclose(tw['alfx', 'ip8'], tw0['alfx', 'ip8'], atol=1e-6, rtol=0)
    xo.assert_allclose(tw['alfy', 'ip8'], tw0['alfy', 'ip8'], atol=1e-6, rtol=0)
    xo.assert_allclose(tw['dx', 'ip8'], tw0['dx', 'ip8'], atol=1e-6, rtol=0)
    xo.assert_allclose(tw['dy', 'ip8'], tw0['dy', 'ip8'], atol=1e-6, rtol=0)

    xo.assert_allclose(tw['mux', 'ip1.l1'] - tw['mux', 's.ds.l8.b1'], tw0['mux', 'ip1.l1'] - tw0['mux', 's.ds.l8.b1'], atol=1e-6, rtol=0)
    xo.assert_allclose(tw['muy', 'ip1.l1'] - tw['muy', 's.ds.l8.b1'], tw0['muy', 'ip1.l1'] - tw0['muy', 's.ds.l8.b1'], atol=1e-6, rtol=0)

    opt.reload(0)


    opt.actions[0].teardown()
    # Check for doubles in the variables after teardown
    assert opt.actions[0]._already_prepared is False
    for name in opt.actions[0].vary_names:
        assert isinstance(line.vars.val[name], float)

    # Match on full line without initial conditions
    opt = line.match(
    solve=False,
    default_tol={None: 1e-8, 'betx': 1e-6, 'bety': 1e-6, 'alfx': 1e-6, 'alfy': 1e-6},
    vary=[
        # Only IR8 quadrupoles including DS
        xt.VaryList(['kq6.l8b1', 'kq7.l8b1', 'kq8.l8b1', 'kq9.l8b1', 'kq10.l8b1',
            'kqtl11.l8b1', 'kqt12.l8b1', 'kqt13.l8b1',
            'kq4.l8b1', 'kq5.l8b1', 'kq4.r8b1', 'kq5.r8b1',
            'kq6.r8b1', 'kq7.r8b1', 'kq8.r8b1', 'kq9.r8b1',
            'kq10.r8b1', 'kqtl11.r8b1', 'kqt12.r8b1', 'kqt13.r8b1'])],
    targets=[
            xt.TargetSet(at='ip8', tars=('betx', 'bety', 'alfx', 'alfy', 'dx', 'dpx'), value=tw0, weight=1),
            xt.TargetSet(at='ip1', betx=0.15, bety=0.1, alfx=0, alfy=0, dx=0, dpx=0, weight=1),
            xt.TargetRelPhaseAdvance('mux', value = tw0['mux', 'ip1.l1'] - tw0['mux', 's.ds.l8.b1'], start='s.ds.l8.b1', end='ip1.l1', weight=1),
            xt.TargetRelPhaseAdvance('muy', value = tw0['muy', 'ip1.l1'] - tw0['muy', 's.ds.l8.b1'], start='s.ds.l8.b1', end='ip1.l1', weight=1),
    ],
    use_tpsa=True, tpsa_backend="madng_tpsa")

    opt.step(30)

    assert opt._err.call_counter < 20
    assert len(opt.log()) < 10

    tw = line.twiss(init=tw0)

    xo.assert_allclose(tw['betx', 'ip1.l1'], 0.15, atol=1e-6, rtol=0)
    xo.assert_allclose(tw['bety', 'ip1.l1'], 0.1, atol=1e-6, rtol=0)
    xo.assert_allclose(tw['alfx', 'ip1.l1'], 0., atol=1e-6, rtol=0)
    xo.assert_allclose(tw['alfy', 'ip1.l1'], 0., atol=1e-6, rtol=0)
    xo.assert_allclose(tw['dx', 'ip1.l1'], 0., atol=1e-6, rtol=0)
    xo.assert_allclose(tw['dy', 'ip1.l1'], 0., atol=1e-6, rtol=0)

    xo.assert_allclose(tw['betx', 'ip8'], tw0['betx', 'ip8'], atol=1e-6, rtol=0)
    xo.assert_allclose(tw['bety', 'ip8'], tw0['bety', 'ip8'], atol=1e-6, rtol=0)
    xo.assert_allclose(tw['alfx', 'ip8'], tw0['alfx', 'ip8'], atol=1e-6, rtol=0)
    xo.assert_allclose(tw['alfy', 'ip8'], tw0['alfy', 'ip8'], atol=1e-6, rtol=0)
    xo.assert_allclose(tw['dx', 'ip8'], tw0['dx', 'ip8'], atol=1e-6, rtol=0)
    xo.assert_allclose(tw['dy', 'ip8'], tw0['dy', 'ip8'], atol=1e-6, rtol=0)

    xo.assert_allclose(tw['mux', 'ip1.l1'] - tw['mux', 's.ds.l8.b1'], tw0['mux', 'ip1.l1'] - tw0['mux', 's.ds.l8.b1'], atol=1e-6, rtol=0)
    xo.assert_allclose(tw['muy', 'ip1.l1'] - tw['muy', 's.ds.l8.b1'], tw0['muy', 'ip1.l1'] - tw0['muy', 's.ds.l8.b1'], atol=1e-6, rtol=0)

# Helpers for the map surface, optics and knob tests below

def _offaxis_map(truncation_order=2, descriptor=None, **coords):
    initial = dict(X0)
    if "delta" in coords:
        initial.pop("pzeta", None)
    if "pzeta" in coords:
        initial.pop("delta", None)
    initial.update(coords)
    return xtpsa.ParticlesTpsa(truncation_order=truncation_order,
                               descriptor=descriptor, p0c=P0C, mass0=MASS0,
                               **initial)


def _demo_line():
    """Mixed thick line: drift, quad, exact drift, bend."""
    line = xt.Line(
        elements=[xt.Drift(length=1.2), xt.Quadrupole(length=0.5, k1=0.08),
                  xt.DriftExact(length=0.9),
                  xt.Bend(length=1.5, k0=0.008, angle=0.02),
                  xt.Drift(length=0.7)],
        element_names=["d0", "q", "d1", "b", "d2"])
    line.particle_ref = xt.Particles(p0c=P0C, mass0=MASS0, q0=1)
    line.build_tracker()
    return line


def _native_orbit(line, coords=None):
    """Native (doubles) tracked orbit of one particle through the whole line."""
    p = line.build_particles(**(coords or X0))
    line.track(p)
    return np.array([float(getattr(p, c)[0]) for c in COORDS])


def _fd_jacobian(line, h=1e-7):
    """Central-difference Jacobian of the native line map at X0."""
    jac = np.zeros((6, 6))
    for j, c in enumerate(COORDS):
        plus, minus = dict(X0), dict(X0)
        plus[c] += h
        minus[c] -= h
        jac[:, j] = (_native_orbit(line, plus) - _native_orbit(line, minus)) / (2 * h)
    return jac


def _knob_line():
    """Knob-driven quads, including a var->var chain (kqc = 2*klink)."""
    env = xt.Environment()
    env["kqa"] = 0.012
    env["kqb"] = -0.020
    env["klink"] = 0.003
    env["kqc"] = "2.0 * klink"
    line = env.new_line(components=[
        env.new("mq1", xt.Quadrupole, length=1.0, k1="0.5*kqa + kqb"),
        env.new("d0", xt.Drift, length=2.0),
        env.new("mq2", xt.Quadrupole, length=1.0, k1="kqa"),
        env.new("mq3", xt.Quadrupole, length=1.0, k1="kqc"),
    ])
    line.particle_ref = xt.Particles(p0c=P0C, mass0=MASS0)
    return line


def _nonlinear_knob_line():
    """A strength quadratic in the knob (k1 = kqa**2)."""
    env = xt.Environment()
    env["kqa"] = 0.012
    line = env.new_line(components=[
        env.new("mq1", xt.Quadrupole, length=1.0, k1="kqa * kqa"),
        env.new("d0", xt.Drift, length=2.0),
    ])
    line.particle_ref = xt.Particles(p0c=P0C, mass0=MASS0)
    return line


def _fodo_knob_line():
    """FODO-like line with knobbed quads and a knobbed sextupole."""
    env = xt.Environment()
    env["kqf"] = 0.02
    env["kqd"] = -0.015
    env["ksx"] = 3.0
    line = env.new_line(components=[
        env.new("d0", xt.Drift, length=0.5),
        env.new("qf", xt.Quadrupole, length=1.0, k1="kqf"),
        env.new("d1", xt.Drift, length=1.2),
        env.new("sx", xt.Sextupole, length=0.3, k2="ksx"),
        env.new("d2", xt.Drift, length=1.2),
        env.new("qd", xt.Quadrupole, length=1.0, k1="kqd"),
        env.new("d3", xt.Drift, length=0.5),
    ])
    line.particle_ref = xt.Particles(p0c=P0C, mass0=MASS0)
    return line


# ParticlesTpsa surface

def test_fresh_map_is_identity():
    m = _offaxis_map(truncation_order=3)
    xo.assert_allclose(m.const_part, [X0[c] for c in COORDS], rtol=0, atol=0)
    xo.assert_allclose(m.evaluate_jacobian(), np.eye(6), rtol=0, atol=0)
    assert (m.truncation_order, m.num_vars, m.num_params) == (3, 6, 0)


def test_maps_of_the_same_order_share_a_descriptor():
    a, b, c = _offaxis_map(truncation_order=2), _offaxis_map(truncation_order=2), _offaxis_map(truncation_order=3)
    assert a.descriptor is b.descriptor
    assert a.descriptor is not c.descriptor
    assert all(s.descriptor is a.descriptor for s in a.components)


def test_getattr_and_to_particles():
    m = _offaxis_map(truncation_order=2)
    assert isinstance(m.x, Tpsa)
    assert isinstance(m.beta0, float)
    with pytest.raises(AttributeError):
        m.bogus

    p = m.to_particles()
    assert isinstance(p, xt.Particles)
    for c in COORDS:
        assert float(getattr(p, c)[0]) == X0[c]


@pytest.mark.parametrize("kwargs", [
    dict(p0c=P0C, mass0=MASS0, delta=2e-3),
    dict(energy0=P0C, mass0=MASS0),
    dict(gamma0=7460.0, mass0=MASS0),
])
def test_reference_algebra_matches_particles(kwargs):
    m = xtpsa.ParticlesTpsa(truncation_order=2, **kwargs)
    p = xt.Particles(**kwargs)
    for var in ("q0", "mass0", "beta0", "gamma0", "p0c", "chi", "charge_ratio"):
        expected = float(np.asarray(getattr(p, var)).reshape(-1)[0])
        xo.assert_allclose(getattr(m, var), expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize('species', ['electron', 'positron', 'proton', 'Pb208', 'O16'])
def test_named_species_magnetic_moment_matches_particles(species):
    native = xt.Particles(species, p0c=5e9)
    mapping = xtpsa.ParticlesTpsa(pdg_id_0=species, p0c=5e9, truncation_order=1)
    for name in ['q0', 'mass0', 'anomalous_magnetic_moment']:
        expected = float(np.asarray(getattr(native, name)).reshape(-1)[0])
        assert getattr(mapping, name) == expected
    assert mapping.to_particles().anomalous_magnetic_moment[0] == (
        native.anomalous_magnetic_moment[0])


def test_tpsa_custom_reference_keeps_anomaly_fallback():
    mapping = xtpsa.ParticlesTpsa(pdg_id_0='electron', p0c=5e9, mass0=1e6, truncation_order=1)
    assert mapping.anomalous_magnetic_moment == 0.


def test_from_coords_view_shares_series():
    m = _offaxis_map(truncation_order=2)
    view = m.to_map()
    assert view.components[0] is m.components[0]     # shared series, not copies
    assert view.truncation_order == 2
    xo.assert_allclose(view.const_part, m.const_part, rtol=0, atol=0)
    with pytest.raises(AttributeError):
        view.beta0


def test_particles_tpsa_rejects_descriptor_order_mismatch():
    with pytest.raises(ValueError, match="descriptor is order 3, map asks for 2"):
        _offaxis_map(truncation_order=2, descriptor=Descriptor(var_names=COORDS, order=3))


def test_particles_tpsa_rejects_vector_coordinates():
    with pytest.raises(ValueError, match="single map"):
        xtpsa.ParticlesTpsa(truncation_order=1, x=[1e-4, 2e-4], p0c=P0C, mass0=MASS0)


def test_order_truncation_integrity():
    """A map carries terms only up to its own order, and shared ones are bit-identical."""
    element = xt.Sextupole(length=0.3, k2=50.0)
    m2, m3 = _offaxis_map(truncation_order=2), _offaxis_map(truncation_order=3)
    element.track(m2)
    element.track(m3)

    low = m2.px.monomial_coeffs()
    high = m3.px.monomial_coeffs()
    assert max(sum(mono) for mono in low) <= 2
    third = {mono: c for mono, c in high.items() if sum(mono) == 3}
    assert third and all(c != 0.0 for c in third.values())
    for mono, coeff in low.items():
        assert high[mono] == coeff


def test_longitudinal_coordinate_is_canonical():
    m = xtpsa.ParticlesTpsa(truncation_order=3, p0c=P0C, mass0=MASS0, delta=2e-3)
    p = xt.Particles(p0c=P0C, mass0=MASS0, delta=2e-3)
    assert m.component_names[-2:] == ("zeta", "pzeta")
    assert isinstance(m.pzeta, Tpsa)
    xo.assert_allclose(m.pzeta.const_part, p.pzeta[0], rtol=0, atol=0)
    xo.assert_allclose(m.delta.const_part, p.delta[0], rtol=0, atol=1e-15)


def test_delta_is_derived_from_pzeta():
    m = xtpsa.ParticlesTpsa(truncation_order=3, p0c=P0C, mass0=MASS0, delta=2e-3)
    # dpzeta/ddelta = rvv
    # therefore ddelta/dpzeta = 1/rvv.
    assert m.delta.grad()[5] == pytest.approx(1 / m.rvv.const_part)

# Tracking a map against native tracking

def test_track_line_const_part_and_jacobian_vs_native():
    line = _demo_line()
    m = _offaxis_map(truncation_order=2)
    line.track(m)
    # Native doubles and TPSA arithmetic need not round identically.
    # Use the same absolute tolerance as the scalar-orbit monitor test.
    xo.assert_allclose(m.const_part, _native_orbit(line), rtol=0, atol=1e-14)
    xo.assert_allclose(m.evaluate_jacobian(), _fd_jacobian(line), rtol=0, atol=1e-7)


def test_track_line_partial_range():
    line = _demo_line()

    by_name = _offaxis_map(truncation_order=2)
    line.track(by_name, ele_stop="d1")
    by_count = _offaxis_map(truncation_order=2)
    line.track(by_count, num_elements=2)
    xo.assert_allclose(by_name.const_part, by_count.const_part, rtol=0, atol=0)

    from_name = _offaxis_map(truncation_order=2)
    line.track(from_name, ele_start="q", ele_stop="b")
    from_index = _offaxis_map(truncation_order=2)
    line.track(from_index, ele_start=1, ele_stop=3)
    xo.assert_allclose(from_name.const_part, from_index.const_part, rtol=0, atol=0)

    full = _offaxis_map(truncation_order=2)
    line.track(full)
    assert not np.allclose(full.const_part, by_name.const_part)


def test_track_range_and_argument_errors():
    line = _demo_line()
    with pytest.raises(ValueError, match="Cannot use both num_elements and ele_stop"):
        line.track(_offaxis_map(), ele_stop=2, num_elements=1)
    with pytest.raises(TypeError, match="unsupported TPSA tracking arguments"):
        line.track(_offaxis_map(), bogus_kwarg=1)


def test_track_partial_range_multiturn_matches_scalar_semantics():
    line = _demo_line()
    multi_turn = _offaxis_map()
    line.track(multi_turn, ele_start=1, ele_stop=3, num_turns=3)

    line_repeated = _demo_line()
    expected = _offaxis_map()
    line_repeated.track(expected, ele_start=1)
    line_repeated.track(expected)
    line_repeated.track(expected, ele_stop=3)

    scalar_line = _demo_line()
    scalar_particle = scalar_line.build_particles(**X0)
    scalar_line.track(scalar_particle, ele_start=1, ele_stop=3, num_turns=3)

    xo.assert_allclose(multi_turn.const_part, expected.const_part, rtol=0, atol=0)
    xo.assert_allclose(multi_turn.evaluate_jacobian(), expected.evaluate_jacobian(), rtol=0, atol=0)
    xo.assert_allclose(
        multi_turn.const_part,
        [float(getattr(scalar_particle, cc)[0]) for cc in COORDS],
        rtol=0,
        atol=1e-14,
    )
    assert (
        multi_turn._xobject.at_turn
        == expected._xobject.at_turn
        == scalar_particle.at_turn[0]
    )
    assert (
        multi_turn._xobject.at_element
        == expected._xobject.at_element
        == scalar_particle.at_element[0]
    )


@pytest.mark.parametrize("kwargs, match", [
    (dict(freeze_longitudinal=True), "freeze_longitudinal"),
    (dict(backtrack=True), "backtracking"),
    (dict(with_progress=True), "progress"),
    (dict(turn_by_turn_monitor=True), "turn-by-turn"),
])
def test_track_unwired_features_raise(kwargs, match):
    line = _demo_line()
    with pytest.raises(NotImplementedError, match=match):
        line.track(_offaxis_map(), **kwargs)


_APERTURES = [
    (xt.LimitRect, dict(min_x=-1e-2, max_x=1e-2, min_y=-1e-2, max_y=1e-2), "x"),
    (xt.LimitEllipse, dict(a=1e-2, b=1e-2), "x"),
    (xt.LimitRacetrack, dict(min_x=-1e-2, max_x=1e-2, min_y=-1e-2, max_y=1e-2,
                             a=1e-3, b=1e-3), "x"),
    (xt.LimitPolygon, dict(x_vertices=[1e-2, -1e-2, -1e-2, 1e-2],
                           y_vertices=[1e-2, 1e-2, -1e-2, -1e-2]), "x"),
    (xt.LimitRectEllipse, dict(max_x=1e-2, max_y=1e-2, a=1e-2, b=1e-2), "x"),
    (xt.LongitudinalLimitRect, dict(min_zeta=-1e-2, max_zeta=1e-2,
                                    min_pzeta=-1e-2, max_pzeta=1e-2), "zeta"),
]


def _aperture_line(aperture):
    elements = [xt.Drift(length=1.2), xt.Drift(length=0.9)]
    names = ["d0", "d1"]
    if aperture is not None:
        elements.insert(1, aperture)
        names.insert(1, "ap")
    line = xt.Line(elements=elements, element_names=names)
    line.particle_ref = xt.Particles(p0c=P0C, mass0=MASS0)
    line.build_tracker()
    return line


def test_tpsa_enabled_element_rejects_scalar_element_track():
    line = _line()
    descriptor = Descriptor(var_names=COORDS, order=1, param_names=1, param_order=1)
    line["q"].k1 = descriptor.param(1, 0.1)
    with pytest.raises(RuntimeError, match="Cannot track normal Particles"):
        line.element_dict["q"].track(_particle())


def test_set_jacobian_from_w_matrix():
    W = _6d_w_matrix(betx=12.0, bety=8.0, alfx=-1.5, alfy=0.7, bets=100.0,
                     dx=1.2, dpx=0.03, dy=-0.4, dpy=0.01)
    m = _offaxis_map(truncation_order=2)
    set_jacobian(m, W)
    xo.assert_allclose(m.evaluate_jacobian(), W, rtol=0, atol=0)
    xo.assert_allclose(m.evaluate_jacobian()[0, 0], np.sqrt(12.0), rtol=1e-14, atol=0)


# MultiElementMonitor recording full maps in the single TPSA track pass

def test_multi_element_monitor_records_maps():
    line = _demo_line()
    m = _offaxis_map(truncation_order=2)
    line.track(m, multi_element_monitor_at=["q", "b"])
    mon = line.tracker.record_multi_element_last_track

    assert isinstance(mon, xt.MultiElementMonitor)
    assert list(mon.obs_names) == ["q", "b"]
    assert len(mon) == 2
    assert mon.map_jacobian().shape == (2, 6, 6)

    # a slot is recorded on entry, so it equals a track that stops there
    for name in ("q", "b"):
        up_to = _offaxis_map(truncation_order=2)
        line.track(up_to, ele_stop=name)
        recorded = mon.map_at(name)
        # Accessing a recorded map must not allocate new scalar TPSAs.
        again = mon.map_at(name)
        assert all(recorded[c] is again[c] for c in COORDS)
        xo.assert_allclose(recorded.const_part, up_to.const_part, rtol=0, atol=0)
        xo.assert_allclose(recorded.evaluate_jacobian(), up_to.evaluate_jacobian(), rtol=0, atol=0)
        for c in COORDS:                       # the whole polynomial, not just truncation_order 1
            recorded_c = getattr(recorded, c)
            up_to_c = getattr(up_to, c)
            assert recorded_c.monomial_coeffs() == up_to_c.monomial_coeffs()
        # the doubles buffer holds the same orbit
        xo.assert_allclose(mon.get("x", name)[0, 0], up_to.const_part[0],
                           rtol=0, atol=0)


def test_multi_element_monitor_slot_order_and_lookup():
    line = _demo_line()
    m = _offaxis_map(truncation_order=2)
    line.track(m, multi_element_monitor_at=["b", "q"])   # not in line order
    mon = line.tracker.record_multi_element_last_track

    # slots follow the requested order, so slot 0 is 'b' even though 'q' comes first
    assert list(mon.obs_names) == ["b", "q"]
    xo.assert_allclose(mon.map_at(0).const_part, mon.map_at("b").const_part,
                       rtol=0, atol=0)
    xo.assert_allclose(mon.map_at(1).const_part, mon.map_at("q").const_part,
                       rtol=0, atol=0)
    # and 'q' sits earlier in the line, so its slot is the shorter track
    up_to_q = _offaxis_map(truncation_order=2)
    line.track(up_to_q, ele_stop="q")
    xo.assert_allclose(mon.map_at("q").const_part, up_to_q.const_part,
                       rtol=0, atol=0)
    with pytest.raises(KeyError, match="not a recorded location"):
        mon.map_at("nope")


def test_multi_element_monitor_records_every_turn():
    line = _demo_line()
    m = _offaxis_map(truncation_order=2)
    line.track(m, num_turns=2, multi_element_monitor_at=["q"])
    mon = line.tracker.record_multi_element_last_track

    first = _offaxis_map(truncation_order=2)
    line.track(first, ele_stop="q")
    xo.assert_allclose(mon.map_at("q", turn=0).const_part, first.const_part,
                       rtol=0, atol=0)

    second = _offaxis_map(truncation_order=2)
    line.track(second)                 # one full turn ...
    line.track(second, ele_stop="q")   # ... then up to q again
    xo.assert_allclose(mon.map_at("q", turn=1).const_part, second.const_part,
                       rtol=0, atol=0)


def test_multi_element_monitor_without_maps_rejects_map_at():
    line = _demo_line()
    line.track(_particle(), multi_element_monitor_at=["q"])
    mon = line.tracker.record_multi_element_last_track
    with pytest.raises(AttributeError, match="only holds doubles"):
        mon.map_at("q")


def test_multi_element_monitor_records_parameters():
    """A parametric map is recorded whole, so the knob columns survive into each slot."""
    line = _fodo_knob_line()
    names = ["kqf", "kqd", "ksx"]
    descriptor = Descriptor(var_names=COORDS, order=2, param_names=names, param_order=1)
    knobs = KnobParameters(line, descriptor)
    knobs.apply()

    m = _offaxis_map(truncation_order=2, descriptor=descriptor)
    line.track(m, multi_element_monitor_at=["sx", "d3"])
    mon = line.tracker.record_multi_element_last_track

    assert mon.map_at("sx").evaluate_jacobian(wrt='params').shape == (6, 3)
    # 'd3' is the last element: its slot is the map at the end of the line minus d3
    up_to = _offaxis_map(truncation_order=2, descriptor=descriptor)
    line.track(up_to, ele_stop="d3")
    xo.assert_allclose(mon.map_at("d3").evaluate_jacobian(wrt='params'), up_to.evaluate_jacobian(wrt='params'),
                       rtol=0, atol=0)
    assert np.abs(mon.map_at("sx").evaluate_jacobian(wrt='params')).max() > 1e-6
    knobs.teardown()


# MultiElementMonitor recording selected map coefficients instead of full maps

def _coefficient_reference(line, obs_names, monomial, coords, turn=0):
    """The same coefficients read off the full recorded maps."""
    ref_map = _offaxis_map(truncation_order=2)
    line.track(ref_map, num_turns=turn + 1, multi_element_monitor_at=obs_names)
    ref = line.tracker.record_multi_element_last_track
    maps = [ref.map_at(name, turn=turn) for name in obs_names]
    return np.array([[m[coord].get(monomial) for coord in coords]
                     for m in maps])


def _recorded_over_coords(mon, monomial, coords=COORDS, turn=0):
    """`monomial` in every listed series, `(locations, coords)`."""
    return np.stack([mon.coefficient(c, monomial, turn=turn) for c in coords],
                    axis=-1)


def _monitor_coordinate(mon, coord, *args, **kwargs):
    return np.asarray(mon.get(coord, *args, **kwargs))

def test_monitor_monomials_match_the_full_maps():
    line = _demo_line()
    obs = ["q", "b", "d2"]
    monomials = np.array([[1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 2]], dtype=np.uint8)
    line.track(_offaxis_map(truncation_order=2), multi_element_monitor_at=obs,
               monitor_monomials=monomials)
    mon = line.tracker.record_multi_element_last_track

    assert mon.coefficients.shape == (1, len(obs), 2 * len(COORDS))
    assert mon._map_series is None                  # no full maps allocated
    for monomial in monomials:
        monomial = tuple(int(o) for o in monomial)
        xo.assert_allclose(
            _recorded_over_coords(mon, monomial),
            _coefficient_reference(line, obs, monomial, COORDS),
            rtol=0, atol=0)


def test_monitor_monomials_dict_selects_coordinates():
    line = _demo_line()
    obs = ["q", "d2"]
    monomial = (0, 0, 0, 0, 0, 2)
    line.track(_offaxis_map(truncation_order=2), multi_element_monitor_at=obs,
               monitor_monomials={"x": monomial, "zeta": monomial})
    mon = line.tracker.record_multi_element_last_track

    assert mon.recorded_monomials == [("x", monomial), ("zeta", monomial)]
    xo.assert_allclose(_recorded_over_coords(mon, monomial, ["x", "zeta"]),
                       _coefficient_reference(line, obs, monomial, ["x", "zeta"]),
                       rtol=0, atol=0)
    with pytest.raises(KeyError, match="was not recorded for"):
        mon.coefficient("py", monomial)


def test_monitor_monomials_axes_and_turns():
    line = _demo_line()
    obs = ["q", "b"]
    monomial = (1, 0, 0, 0, 0, 0)
    line.track(_offaxis_map(truncation_order=2), num_turns=3, multi_element_monitor_at=obs,
               monitor_monomials={coord: monomial for coord in COORDS})
    mon = line.tracker.record_multi_element_last_track

    assert mon.coefficient("x", monomial).shape == (3, 2)
    assert mon.coefficient("x", monomial, obs_name="b").shape == (3,)
    assert np.shape(mon.coefficient("x", monomial, obs_name="b", turn=2)) == ()

    for turn in range(3):
        xo.assert_allclose(
            _recorded_over_coords(mon, monomial, turn=turn),
            _coefficient_reference(line, obs, monomial, COORDS, turn=turn),
            rtol=0, atol=0)
    with pytest.raises(IndexError, match="not recorded"):
        mon.coefficient("x", monomial, turn=3)


def test_monitor_monomials_leave_the_tracked_map_untouched():
    line = _demo_line()
    m = _offaxis_map(truncation_order=2)
    line.track(m, multi_element_monitor_at=["q"],
               monitor_monomials=np.array([[1, 0, 0, 0, 0, 0]], dtype=np.uint8))
    plain = _offaxis_map(truncation_order=2)
    line.track(plain)
    for c in COORDS:
        m_c = getattr(m, c)
        plain_c = getattr(plain, c)
        assert m_c.monomial_coeffs() == plain_c.monomial_coeffs()


def test_monitor_monomials_rejects_bad_requests():
    line = _demo_line()
    monomials = np.array([[1, 0, 0, 0, 0, 0]], dtype=np.uint8)
    with pytest.raises(ValueError, match="beyond the order"):
        line.track(_offaxis_map(truncation_order=2), multi_element_monitor_at=["q"],
                   monitor_monomials={"x": (0, 0, 0, 0, 0, 3)})
    with pytest.raises(ValueError, match="expected length 6"):
        line.track(_offaxis_map(truncation_order=2), multi_element_monitor_at=["q"],
                   monitor_monomials=np.array([[1, 0, 0, 0, 0]], dtype=np.uint8))
    with pytest.raises(ValueError, match="not an output coordinate"):
        line.track(_offaxis_map(truncation_order=2), multi_element_monitor_at=["q"],
                   monitor_monomials={"s": (1, 0, 0, 0, 0, 0)})
    with pytest.raises(ValueError, match="needs .multi_element_monitor_at."):
        line.track(_offaxis_map(truncation_order=2), monitor_monomials=monomials)
    with pytest.raises(ValueError, match="needs TPSA tracking"):
        line.track(_particle(), multi_element_monitor_at=["q"],
                   monitor_monomials=monomials)


def test_monitor_monomials_constant_part_is_the_scalar_particle():
    """The recorded slot is the same particle, at the same place and turn, as a
    doubles track through the same monitor."""
    line = _demo_line()
    obs = ["q", "b", "d2"]
    constant = (0,) * len(COORDS)

    p = line.build_particles(**X0)
    line.track(p, num_turns=3, multi_element_monitor_at=obs)
    scalar = line.tracker.record_multi_element_last_track

    line.track(_offaxis_map(truncation_order=2), num_turns=3, multi_element_monitor_at=obs,
               monitor_monomials={coord: constant for coord in COORDS})
    mon = line.tracker.record_multi_element_last_track

    for turn in range(3):
        for name in obs:
            recorded = [mon.coefficient(c, constant, obs_name=name, turn=turn)
                        for c in COORDS]
            native = [np.ravel(_monitor_coordinate(scalar, c, name, turn=turn))[0]
                      for c in COORDS]
            xo.assert_allclose(recorded, native, rtol=0, atol=1e-14)
            # the monitor's own doubles buffer is written by the same C block from
            # the same series, but indexed (turn, particle, coord, location)
            own = [np.ravel(_monitor_coordinate(mon, c, name, turn=turn))[0]
                   for c in COORDS]
            # x, px, y, py and zeta are stored directly in both places.
            xo.assert_allclose(recorded, own, rtol=0, atol=0)

    # a swapped turn or location index cannot pass unnoticed
    orbit = mon.coefficient("x", constant)
    assert len(set(orbit.ravel())) == orbit.size


def test_monitor_monomials_first_order_matches_scalar_differences():
    """Order-1 slots are the derivatives of that same scalar particle."""
    line = _demo_line()
    obs = ["q", "d2"]
    monomials = np.eye(len(COORDS), dtype=np.uint8)
    h = 1e-7

    displaced = {c: [] for c in COORDS}
    for varied in COORDS:                       # two particles per coordinate
        for sign in (+1, -1):
            for c in COORDS:
                displaced[c].append(X0[c] + sign * h * (c == varied))
    p = line.build_particles(**{c: np.array(v) for c, v in displaced.items()})
    line.track(p, num_turns=2, multi_element_monitor_at=obs)
    scalar = line.tracker.record_multi_element_last_track

    line.track(_offaxis_map(truncation_order=2), num_turns=2, multi_element_monitor_at=obs,
               monitor_monomials=monomials)
    mon = line.tracker.record_multi_element_last_track

    for turn in range(2):
        for name in obs:
            fd = np.zeros((len(COORDS), len(COORDS)))
            for i, ci in enumerate(COORDS):
                column = np.ravel(_monitor_coordinate(scalar, ci, name, turn=turn))
                for j in range(len(COORDS)):
                    fd[i, j] = (column[2 * j] - column[2 * j + 1]) / (2 * h)
            recorded = np.array(
                [[mon.coefficient(c, monomial, obs_name=name, turn=turn)
                  for monomial in monomials] for c in COORDS])
            xo.assert_allclose(recorded, fd, rtol=0, atol=1e-8)


def test_monitor_full_maps_reject_coefficient():
    line = _demo_line()
    line.track(_offaxis_map(truncation_order=2), multi_element_monitor_at=["q"])
    mon = line.tracker.record_multi_element_last_track
    with pytest.raises(AttributeError, match="holds full TPSA maps"):
        mon.coefficient("x", (1, 0, 0, 0, 0, 0))


# TpsaOptics

def test_optics_round_trip_from_w_matrix():
    W = _6d_w_matrix(3.0, 4.0, 0.7, -0.4, 1.0, 0.1, 0.02, -0.03, 0.05)
    m = _offaxis_map(truncation_order=2, pzeta=0)
    set_jacobian(m, W)
    o = TpsaOptics(m)
    xo.assert_allclose([o.betx, o.bety, o.alfx, o.alfy], [3.0, 4.0, 0.7, -0.4],
                       rtol=0, atol=1e-13)
    xo.assert_allclose([o.dx, o.dpx, o.dy, o.dpy], [0.1, 0.02, -0.03, 0.05],
                       rtol=0, atol=1e-13)
    assert set(o.to_dict()) == {"betx", "bety", "alfx", "alfy", "mux", "muy",
                                "dx", "dpx", "dy", "dpy"}


def test_optics_drift_propagation():
    """On-axis, beta after a drift follows beta(L) = b0 - 2 a0 L + g0 L^2."""
    L = 2.5
    line = xt.Line(elements=[xt.Drift(length=L)], element_names=["d"])
    line.particle_ref = xt.Particles(p0c=P0C, mass0=MASS0)
    line.build_tracker()

    betx0, alfx0 = 3.0, 0.7
    gamx0 = (1 + alfx0 ** 2) / betx0
    m = xtpsa.ParticlesTpsa(truncation_order=2, p0c=P0C, mass0=MASS0)
    set_jacobian(m, _6d_w_matrix(betx0, 4.0, alfx0, -0.4, 1.0, 0.0, 0.0, 0.0, 0.0))
    line.track(m)

    o = TpsaOptics(m)
    xo.assert_allclose(o.betx, betx0 - 2 * alfx0 * L + gamx0 * L ** 2,
                       rtol=0, atol=1e-12)
    xo.assert_allclose(o.alfx, alfx0 - gamx0 * L, rtol=0, atol=1e-12)


def test_optics_values_vs_twiss():
    """Optics off a recorded map match line.twiss at the same element."""
    line = _demo_line()
    init = dict(betx=3.0, bety=4.0, alfx=0.7, alfy=-0.4,
                dx=0.1, dpx=0.02, dy=0.0, dpy=0.0)
    tw = line.twiss(**init)

    m = _offaxis_map(truncation_order=2, x=0, px=0, y=0, py=0, zeta=0, pzeta=0)
    set_jacobian(m, _6d_w_matrix(init["betx"], init["bety"], init["alfx"],
                                init["alfy"], 1.0, init["dx"], init["dpx"],
                                init["dy"], init["dpy"]))
    line.track(m, multi_element_monitor_at=["b"])
    o = line.tracker.record_multi_element_last_track.optics_at("b")

    i = list(line.element_names).index("b")
    for name in ("betx", "bety", "alfx", "alfy", "dx", "dpx", "mux", "muy"):
        xo.assert_allclose(getattr(o, name), tw[name][i], rtol=0, atol=1e-12)


def test_optics_parameter_gradient_vs_finite_differences():
    """d(optics)/d(knob) is the chain rule on the map's mixed coefficients."""
    A0 = _6d_w_matrix(3.0, 4.0, 0.7, -0.4, 1.0, 0.1, 0.02, 0.0, 0.0)
    dA = {(0, 0): [1.3, -0.5], (0, 1): [0.4, 0.9], (1, 0): [0.2, 0.1],
          (1, 1): [-0.7, 0.3], (0, 5): [0.05, -0.02]}

    descriptor = Descriptor(var_names=COORDS, order=2, param_names=["kqa", "kqb"], param_order=1)
    m = _offaxis_map(truncation_order=2, pzeta=0, descriptor=descriptor)
    set_jacobian(m, A0)
    for (i, j), gradient in dA.items():
        for k, value in enumerate(gradient):
            mono = [0] * (6 + len(gradient))
            mono[j] = 1
            mono[6 + k] = 1
            m[i].set(tuple(mono), value)
    o = TpsaOptics(m)

    # analytic: d betx = 2 A00 dA00 + 2 A01 dA01, d dx = dA05
    xo.assert_allclose(o.gradient("betx"),
                       2 * A0[0, 0] * np.array(dA[(0, 0)])
                       + 2 * A0[0, 1] * np.array(dA[(0, 1)]), rtol=0, atol=1e-13)
    xo.assert_allclose(o.gradient("dx"), dA[(0, 5)], rtol=0, atol=1e-13)
    assert set(o.gradients()) == set(o.to_dict())

    # betx built from A0 + h*dA, differentiated along the first parameter
    def betx_at(h):
        Ah = A0.copy()
        for (i, j), gradient in dA.items():
            Ah[i, j] += h * gradient[0]
        mm = _offaxis_map(truncation_order=1, pzeta=0)
        set_jacobian(mm, Ah)
        return TpsaOptics(mm).betx

    h = 1e-6
    xo.assert_allclose(o.gradient("betx")[0], (betx_at(h) - betx_at(-h)) / (2 * h),
                       rtol=1e-6, atol=1e-8)


def test_optics_gradient_guards():
    """Values need no parameters, gradients need parameters and order >= 2."""
    plain = _offaxis_map(truncation_order=2, pzeta=0)
    set_jacobian(plain, _6d_w_matrix(3.0, 4.0, 0.7, -0.4, 1.0, 0.1, 0.02, 0.0, 0.0))
    assert TpsaOptics(plain).betx > 0
    with pytest.raises(ValueError, match="no parameters"):
        TpsaOptics(plain).gradient("betx")

    parameters = dict(param_names=["kqa", "kqb"], param_order=1)
    order_one = _offaxis_map(truncation_order=1, pzeta=0, descriptor=Descriptor(var_names=COORDS, order=1, **parameters))
    with pytest.raises(ValueError, match="order >= 2"):
        TpsaOptics(order_one).gradient("betx")

    parametric = _offaxis_map(truncation_order=2, pzeta=0, descriptor=Descriptor(var_names=COORDS, order=2, **parameters))
    with pytest.raises(KeyError, match="unknown optical function"):
        TpsaOptics(parametric).gradient("nope")


def test_optics_dispersion_is_reported_wrt_delta_off_momentum():
    m = _offaxis_map(truncation_order=2, pzeta=0)
    rvv = m.rvv.const_part
    expected_dx = 0.3
    jacobian = np.eye(6)
    # Internal coordinate is pzeta:
    # dx/ddelta = dx/dpzeta * dpzeta/ddelta.
    jacobian[0, 5] = expected_dx / rvv
    set_jacobian(m, jacobian)
    assert TpsaOptics(m).dx == pytest.approx(expected_dx)


# KnobParameters: line variables held as GTPSA parameters

def test_knob_parameters_rejects_bad_names_and_shapes():
    line = _knob_line()
    with pytest.raises(KeyError, match="not a line variable"):
        KnobParameters(line, Descriptor(var_names=COORDS, order=2, param_names=["nope"]))
    # Unnamed parameters get the names p_1, p_2, ...
    with pytest.raises(KeyError, match="'p_1' is not a line variable"):
        KnobParameters(line, Descriptor(var_names=COORDS, order=2, param_names=1))


def test_knob_parameters_apply_and_driven_elements():
    line = _knob_line()
    names = ["kqa", "kqb", "klink"]
    knobs = KnobParameters(line, Descriptor(var_names=COORDS, order=2, param_names=names,
                                           param_order=1))
    assert len(knobs) == 3 and not knobs.applied
    knobs.teardown()          # a no-op before apply
    knobs.apply()
    assert knobs.applied
    assert "applied=True" in repr(knobs)

    # every element the expressions reach is enabled, with all its strength fields
    assert knobs.driven_elements() == [("mq1", "k1"), ("mq1", "k1s"),
                                       ("mq2", "k1"), ("mq2", "k1s"),
                                       ("mq3", "k1"), ("mq3", "k1s")]
    assert line.element_dict["mq1"].k1.const_part == pytest.approx(
        0.5 * 0.012 - 0.020)
    knobs.teardown()


def test_knob_param_names_strength_jacobian_vs_fd():
    """d strength / d knob through the xdeps expressions, incl. a var->var chain."""
    line = _knob_line()
    names = ["kqa", "kqb", "klink"]
    knobs = KnobParameters(line, Descriptor(var_names=COORDS, order=2, param_names=names,
                                           param_order=1))
    knobs.apply()
    jacobian = knobs.strength_jacobian()

    expected = {("mq1", "k1"): [0.5, 1.0, 0.0],
                ("mq2", "k1"): [1.0, 0.0, 0.0],
                ("mq3", "k1"): [0.0, 0.0, 2.0]}
    for target, grads in expected.items():
        xo.assert_allclose(jacobian[target], grads, rtol=0, atol=1e-14)
    # the skew fields are along for the ride and carry no knob dependence
    for element in ("mq1", "mq2", "mq3"):
        xo.assert_allclose(jacobian[(element, "k1s")], np.zeros(3), rtol=0, atol=0)

    # central differences on the plain-double strengths
    knobs.teardown()

    def fd(element, attr, knob, h=1e-6):
        value0 = line[knob]
        line[knob] = value0 + h
        high = float(getattr(line.element_dict[element], attr))
        line[knob] = value0 - h
        low = float(getattr(line.element_dict[element], attr))
        line[knob] = value0
        return (high - low) / (2 * h)

    for (element, attr), grads in expected.items():
        xo.assert_allclose([fd(element, attr, n) for n in names], grads,
                           rtol=0, atol=1e-9)


def test_knob_parameters_refresh_moves_a_nonlinear_knob():
    """refresh re-seeds the parameters, so the gradient follows the knob value."""
    line = _nonlinear_knob_line()
    knobs = KnobParameters(line, Descriptor(var_names=COORDS, order=2, param_names=["kqa"]))
    knobs.apply()
    xo.assert_allclose(knobs.strength_jacobian()[("mq1", "k1")], [2 * 0.012],
                       rtol=0, atol=1e-14)

    for value in (0.05, -0.03, 0.11):
        knobs.apply([value])
        xo.assert_allclose(knobs.strength_jacobian()[("mq1", "k1")], [2 * value],
                           rtol=0, atol=1e-14)
        assert line.element_dict["mq1"].k1.const_part == pytest.approx(value ** 2)
    knobs.teardown()


def test_knob_parameters_teardown_restores_doubles():
    line = _knob_line()
    names = ["kqa", "kqb", "klink"]
    knobs = KnobParameters(line, Descriptor(var_names=COORDS, order=2, param_names=names,
                                           param_order=1))
    knobs.apply()
    knobs.teardown()

    assert not knobs.applied
    assert knobs.strength_jacobian() == {}
    for name in names:
        assert isinstance(line.vars.val[name], float)
    for element_name in ("mq1", "mq2", "mq3"):
        element = line.element_dict[element_name]
        assert not element._xobject._tpsa_enabled
        assert isinstance(element.k1, (float, np.floating))
    assert float(line.element_dict["mq2"].k1) == pytest.approx(0.012)


def test_parametric_track_matches_finite_differences():
    """One knobbed track gives d(coord)/d(knob) == central differences."""
    line = _fodo_knob_line()
    names = ["kqf", "kqd", "ksx"]
    descriptor = Descriptor(var_names=COORDS, order=2, param_names=names, param_order=1)
    knobs = KnobParameters(line, descriptor)
    knobs.apply()

    m = _offaxis_map(truncation_order=2, descriptor=descriptor)
    line.track(m)
    param_jacobian = m.evaluate_jacobian(wrt='params')
    assert np.abs(param_jacobian).max() > 1e-6      # knob dependence is really there
    knobs.teardown()

    def orbit():
        q = _offaxis_map(truncation_order=1)
        line.track(q)
        return q.const_part

    fd = np.zeros((6, len(names)))
    h = 1e-6
    for j, name in enumerate(names):
        value0 = line[name]
        line[name] = value0 + h
        high = orbit()
        line[name] = value0 - h
        low = orbit()
        line[name] = value0
        fd[:, j] = (high - low) / (2 * h)

    xo.assert_allclose(param_jacobian, fd, rtol=0, atol=1e-9)


# ActionTpsaTrack: the native GTPSA match action

def _fodo_ring(num_cells=4):
    """Small FODO ring with the two quad families on knobs."""
    env = xt.Environment()
    env["kqf"] = 0.28
    env["kqd"] = -0.28
    components = []
    for i in range(num_cells):
        components += [
            env.new(f"qf{i}", xt.Quadrupole, length=0.5, k1="kqf"),
            env.new(f"d{i}a", xt.Drift, length=1.0),
            env.new(f"qd{i}", xt.Quadrupole, length=0.5, k1="kqd"),
            env.new(f"d{i}b", xt.Drift, length=1.0),
        ]
    line = env.new_line(components=components)
    line.particle_ref = xt.Particles(p0c=P0C, mass0=MASS0)
    return line


def test_action_tpsa_track_values_and_jacobian_vs_twiss():
    """Values match twiss on the same fixed init, the Jacobian matches its differences."""
    from xtrack.tpsa.match_action import ActionTpsaTrack

    line = _fodo_ring()
    tw0 = line.twiss(method="4d")
    start, end, at = "qf0", "d3b", "qd2"
    quantities = ["betx", "bety", "alfx", "dx", "mux"]

    action = ActionTpsaTrack(
        line, ["kqf", "kqd"],
        targets=[xt.Target(q, at=at, value=1.0) for q in quantities],
        tw_kwargs=dict(init=tw0, start=start, end=end), truncation_order=2)
    res = action.run()

    tw_ref = line.twiss(init=tw0, start=start, end=end)
    row = list(res["name"]).index(at)
    for q in quantities:
        xo.assert_allclose(res[q][row], tw_ref[q, at], rtol=0, atol=1e-13)

    jacobian = action.acquire_jacobian()
    action.teardown()
    assert not action._already_prepared
    assert isinstance(line.vars.val["kqf"], float)

    fd = np.zeros((len(quantities), 2))
    h = 1e-7
    for j, name in enumerate(["kqf", "kqd"]):
        value0 = line[name]
        line[name] = value0 + h
        high = line.twiss(init=tw0, start=start, end=end)
        line[name] = value0 - h
        low = line.twiss(init=tw0, start=start, end=end)
        line[name] = value0
        for i, q in enumerate(quantities):
            fd[i, j] = (high[q, at] - low[q, at]) / (2 * h)
    xo.assert_allclose(jacobian, fd, rtol=1e-6, atol=1e-6)


def test_action_tpsa_track_rejects_unsupported_targets():
    from xtrack.tpsa.match_action import ActionTpsaTrack

    line = _fodo_ring()
    tw0 = line.twiss(method="4d")
    kwargs = dict(tw_kwargs=dict(init=tw0, start="qf0", end="d3b"))

    action = ActionTpsaTrack(line, ["kqf"],
                             targets=[xt.Target("ddx", at="qd2", value=0.0)], **kwargs)
    with pytest.raises(ValueError):
        action.prepare()

    with pytest.raises(AssertionError):
        action = ActionTpsaTrack(
            line, ["kqf"],
            targets=[xt.TargetRelPhaseAdvance("dqx", value=0.0,
                                            start="qf0", end="qd2")], **kwargs)


def test_tpsa_map_lost_at_global_aperture():
    # The orbit of the map (its constant part) is checked against the global
    # aperture after thick elements, as for a scalar particle
    line = xt.Line(elements=[xt.Drift(length=10.0)], element_names=['d'])
    line.build_tracker()

    part = xt.Particles(px=0.2, p0c=7e12, mass0=xt.PROTON_MASS_EV)
    line.track(part)
    assert part.state[0] == -1

    m = xtpsa.ParticlesTpsa(
        truncation_order=1,
        x=0.0,
        px=0.2,
        y=0.0,
        py=0.0,
        zeta=0.0,
        delta=0.0,
        p0c=7e12,
        mass0=xt.PROTON_MASS_EV,
    )
    with pytest.raises(RuntimeError, match='TPSA map lost at element index 0'):
        line.track(m)


def test_particles_tpsa_is_tpsa_map():
    particles = xtpsa.ParticlesTpsa(
        truncation_order=2,
        p0c=P0C,
        mass0=MASS0,
    )
    assert isinstance(particles, TpsaMap)
    assert particles.component_names == COORDS


def test_particles_tpsa_inherits_map_operations():
    particles = xtpsa.ParticlesTpsa(
        truncation_order=2,
        p0c=P0C,
        mass0=MASS0,
    )
    identity = TpsaMap(particles.descriptor)
    result = compose(particles, identity)
    assert type(result) is TpsaMap
    assert (particles ** identity).is_close(result)
    assert type(compose(identity, particles)) is TpsaMap
    transformed = lie_exp(particles.descriptor.zero(), particles)
    assert type(transformed) is TpsaMap
    assert transformed.is_close(particles.to_map())
    for c in COORDS:
        result_c = getattr(result, c)
        particles_c = getattr(particles, c)
        assert result_c.monomial_coeffs() == particles_c.monomial_coeffs()
    assert particles.num_vars == 6
    assert particles.num_params == 0


def test_inherited_set_const_part_remains_trackable():
    line = xt.Line(elements=[xt.Drift(length=1.0)])
    line.particle_ref = xt.Particles(p0c=P0C, mass0=MASS0)
    line.build_tracker()
    coordinates = np.array([1e-4, 2e-5, -2e-4, 3e-5, 1e-3, 2e-3])
    m = xtpsa.ParticlesTpsa(truncation_order=2, p0c=P0C, mass0=MASS0)
    addresses = tuple(int(getattr(m._xobject, c)) for c in COORDS)
    components = m.components
    m.const_part = coordinates
    assert all(a is b for a, b in zip(m.components, components, strict=True))
    assert tuple(int(getattr(m._xobject, c)) for c in COORDS) == addresses
    p = xt.Particles(
        x=coordinates[0],
        px=coordinates[1],
        y=coordinates[2],
        py=coordinates[3],
        zeta=coordinates[4],
        pzeta=coordinates[5],
        p0c=P0C,
        mass0=MASS0,
    )
    line.track(m)
    line.track(p)
    xo.assert_allclose(
        m.const_part,
        [float(getattr(p, cc)[0]) for cc in COORDS],
        rtol=0,
        atol=1e-14,
    )

@pytest.mark.parametrize('whole_line', [False, True])
def test_pointer_stable_particle_assignments(whole_line):
    from madng_tpsa import ffi

    drift = xt.Drift(length=1.0)
    line = xt.Line(elements=[drift])
    line.particle_ref = xt.Particles(p0c=P0C, mass0=MASS0)
    m = xtpsa.ParticlesTpsa(truncation_order=2, p0c=P0C, mass0=MASS0)
    components = m.components
    addresses = tuple(tt.ptr for tt in components)
    m.x += 1e-4
    m['px'] = 2e-5 + m.px
    m.y = -2e-4
    assert m.y.is_constant()
    m.set_coefficient('y', (0, 0, 1, 0, 0, 0), 1.)
    m.select(['py', 'zeta']).const_part = [3e-5, 1e-3]
    m.linear_coefficients = np.eye(6)
    m[:].const_part = [1e-4, 2e-5, -2e-4, 3e-5, 1e-3, 2e-3]
    reference = m.to_particles()
    for c, tt, ptr in zip(COORDS, components, addresses, strict=True):
        assert m[c] is tt and tt.ptr == ptr
        assert int(getattr(m._xobject, c)) == int(ffi.cast('uintptr_t', ptr))
    if whole_line:
        line.build_tracker()
        line.track(m)
        line.track(reference)
    else:
        drift.track(m)
        drift.track(reference)
    xo.assert_allclose(m.const_part, [float(getattr(reference, c)[0]) for c in COORDS],
                       rtol=0, atol=1e-14)
    assert all(tt.ptr == ptr for tt, ptr in zip(m.components, addresses, strict=True))
    assert m.x.const_part != 1e-4
    assert m.linear_coefficients[0, 1] != 0


def test_new_like_keeps_trackable_particle_state_and_no_pointer_addresses():
    m = _offaxis_map(truncation_order=2)
    m.pzeta.const_part += 0.013
    m.s.const_part = 1.23
    copy = m.copy()
    assert isinstance(copy, xtpsa.ParticlesTpsa)
    assert copy.pzeta is not m.pzeta
    assert copy.s.const_part == pytest.approx(1.23)
    assert copy.delta.const_part == pytest.approx(
        xt.Particles(p0c=P0C, mass0=MASS0, pzeta=copy.pzeta.const_part).delta[0]
    )
    assert copy.to_particles().pzeta[0] == pytest.approx(copy.pzeta.const_part)
    restored = xtpsa.ParticlesTpsa.from_dict(copy.to_dict())
    assert restored.s.monomial_coeffs() == copy.s.monomial_coeffs()
    assert restored.pzeta.monomial_coeffs() == copy.pzeta.monomial_coeffs()
    line = _demo_line()
    scalar = copy.to_particles()
    line.track(copy)
    line.track(scalar)
    xo.assert_allclose(copy.const_part,
                       [getattr(scalar, c)[0] for c in COORDS], atol=1e-12, rtol=0)


def test_derived_coordinates_follow_direct_pzeta_coefficient_changes():
    m = _offaxis_map(truncation_order=2)
    m.pzeta.const_part = 0.05
    ref = xt.Particles(p0c=P0C, mass0=MASS0, pzeta=0.05)
    assert m.delta.const_part == pytest.approx(ref.delta[0])
    assert m.rvv.const_part == pytest.approx(ref.rvv[0])
    assert m.rpp.const_part == pytest.approx(ref.rpp[0])
    assert m.to_particles().delta[0] == pytest.approx(ref.delta[0])


def test_monitor_reports_delta_and_pzeta_without_conflating_them():
    line = _demo_line()
    part = line.build_particles(**X0)
    line.track(part, multi_element_monitor_at=["q"])
    monitor = line.tracker.record_multi_element_last_track
    assert monitor.get("delta", "q").shape == (1, 1)
    assert monitor.get("pzeta", "q").shape == (1, 1)
    assert monitor.get("delta", "q")[0, 0] != monitor.get("pzeta", "q")[0, 0]


def test_off_momentum_dispersion_and_parameter_gradient_use_delta():
    p0c = 1e9  # deliberately non-ultrarelativistic
    beta = p0c / np.hypot(p0c, MASS0)
    d = Descriptor(var_names=COORDS, order=2, param_names=["k"])
    m = xtpsa.ParticlesTpsa(descriptor=d, p0c=p0c, mass0=MASS0, pzeta=0.08)
    W = np.eye(6)
    W[0, 5] = 0.3
    set_jacobian(m, W)
    param_jac = np.zeros((6, 1))
    param_jac[5, 0] = 0.04
    set_param_jacobian(m, param_jac)
    optics = TpsaOptics(m)
    def reference_dx(pzeta):
        delta = np.sqrt(1 + 2*pzeta + beta**2*pzeta**2)-1
        return 0.3 * (1 + delta) / (1 + beta**2*pzeta)
    assert optics.dx == pytest.approx(reference_dx(0.08), rel=1e-13)
    h = 1e-6
    fd = (reference_dx(0.08+0.04*h)-reference_dx(0.08-0.04*h))/(2*h)
    assert optics.gradient("dx")[0] == pytest.approx(fd, rel=1e-6, abs=1e-9)


def test_reference_beta0_is_recorded_at_each_monitor_location():
    line = xt.Line(
        elements=[xt.Drift(length=1),
                  xt.ReferenceEnergyChange(p0c=P0C + 3e12),
                  xt.Drift(length=1)],
        element_names=['start', 'ramp', 'after'])
    line.particle_ref = xt.Particles(p0c=P0C, mass0=MASS0)
    line.build_tracker()
    m = _offaxis_map(truncation_order=2)
    line.track(m, multi_element_monitor_at=['ramp', 'after'])
    mon = line.tracker.record_multi_element_last_track
    assert mon.optics_at('ramp').beta0 == pytest.approx(BETA0)
    assert mon.optics_at('after').beta0 == pytest.approx(m.beta0)
    assert mon.optics_at('ramp').beta0 != mon.optics_at('after').beta0


def test_tpsa_monitor_turns_are_absolute():
    line = _demo_line()
    m = _offaxis_map(truncation_order=1)
    line.track(m, num_turns=2)
    line.track(m, multi_element_monitor_at=['q'])
    mon = line.tracker.record_multi_element_last_track
    assert mon.start_at_turn == 2
    mon.map_at('q', turn=2)
    with pytest.raises(IndexError):
        mon.map_at('q', turn=0)


def test_knob_parameter_length_validation_is_atomic():
    line = _knob_line()
    names = ["kqa", "kqb"]
    knobs = KnobParameters(line, Descriptor(var_names=COORDS, order=2, param_names=names))
    baseline = [line[name] for name in names]
    with pytest.raises(ValueError, match="Exactly one value"):
        knobs.apply([0.1])
    assert [line[name] for name in names] == baseline
    knobs.apply()
    with pytest.raises(ValueError, match="Exactly one value"):
        knobs.apply_doubles([0.1])
    knobs.teardown()

def test_knob_teardown_keeps_a_series_it_did_not_promote():
    env = xt.Environment()
    env['knob'] = .3
    line = env.new_line(components=[env.new('driven', xt.Quadrupole, length=1., k1='knob'),
                                    env.new('unrelated', xt.Quadrupole, length=1., k1=.1)])
    line['unrelated'].k1 = Descriptor(6, 1, param_names=2, param_order=1).param(2, .6)
    knobs = KnobParameters(line, Descriptor(6, 1, param_names=['knob'], param_order=1))

    knobs.apply()
    knobs.teardown()

    assert not line['driven']._tpsa_enabled
    np.testing.assert_array_equal(line['unrelated'].k1.param_grad(), [0., 1.])


def test_knob_parameters_refuse_a_reached_preenabled_element():
    env = xt.Environment()
    env['knob'] = .3
    line = env.new_line(components=[env.new('driven', xt.Quadrupole, length=1., k1='knob')])
    line['driven'].k1s = Descriptor(6, 1, param_names=['other'], param_order=1).param(1, .1)
    with pytest.raises(ValueError, match=r"already TPSA-enabled: \['driven'\]"):
        KnobParameters(line, Descriptor(6, 1, param_names=['knob'], param_order=1))


def test_affine_knobs_match_the_exact_parameters():
    names = ["kqf", "kqd", "ksx"]
    descriptor = Descriptor(var_names=COORDS, order=2, param_names=names, param_order=1)
    exact_line, affine_line = _fodo_knob_line(), _fodo_knob_line()
    exact = KnobParameters(exact_line, descriptor)
    affine = KnobParameters(affine_line, descriptor, affine=True)

    def assert_same_series_and_map():
        assert affine.driven_elements() == exact.driven_elements()
        for name, field in exact.driven_elements():
            series = getattr(affine_line.element_dict[name], field)
            assert series.equals(getattr(exact_line.element_dict[name], field), tol=0.0)
        exact_map = _offaxis_map(truncation_order=2, descriptor=descriptor)
        affine_map = _offaxis_map(truncation_order=2, descriptor=descriptor)
        exact_line.track(exact_map)
        affine_line.track(affine_map)
        for coord in COORDS:
            assert getattr(affine_map, coord).equals(getattr(exact_map, coord), tol=0.0)

    exact.apply()
    affine.apply()
    assert_same_series_and_map()

    exact.apply([0.021, -0.014, 2.5])
    affine.apply([0.021, -0.014, 2.5])
    assert_same_series_and_map()

    exact.apply_doubles([0.019, -0.016, 3.5])
    affine.apply_doubles([0.019, -0.016, 3.5])
    assert not affine_line.element_dict["qf"]._tpsa_enabled
    assert affine_line.element_dict["qf"].k1 == exact_line.element_dict["qf"].k1 == 0.019
    exact.apply()
    affine.apply()
    assert_same_series_and_map()
    exact.teardown()
    affine.teardown()


def test_affine_knobs_with_a_field_driven_by_two_knobs():
    names = ["kqa", "kqb", "klink"]
    descriptor = Descriptor(var_names=COORDS, order=2, param_names=names, param_order=1)
    exact_line, affine_line = _knob_line(), _knob_line()
    exact = KnobParameters(exact_line, descriptor)
    affine = KnobParameters(affine_line, descriptor, affine=True)

    for values in (None, [0.013, -0.021, 0.004]):
        exact.apply(values)
        affine.apply(values)
        for name, field in exact.driven_elements():
            series = getattr(affine_line.element_dict[name], field)
            assert series.equals(getattr(exact_line.element_dict[name], field), tol=0.0)
    assert affine_line.element_dict["mq1"].k1.param_grad() == [0.5, 1.0, 0.0]
    exact.teardown()
    affine.teardown()


@pytest.mark.parametrize("applied", [True, False])
def test_affine_knobs_teardown_with_a_field_driven_by_two_knobs(applied):
    line = _knob_line()
    descriptor = Descriptor(var_names=COORDS, order=2, param_names=["kqa", "kqb", "klink"],
                            param_order=1)
    knobs = KnobParameters(line, descriptor, affine=True)
    knobs.apply([0.013, -0.021, 0.004])
    if not applied:
        knobs.apply_doubles([0.014, -0.022, 0.005])
    knobs.teardown()

    kqa, kqb = line.vars.val["kqa"], line.vars.val["kqb"]
    assert all(isinstance(line.vars.val[name], float) for name in ("kqa", "kqb", "klink"))
    for name in ("mq1", "mq2", "mq3"):
        element = line.element_dict[name]
        assert not element._tpsa_enabled
        assert "_tpsa_cached_handles" not in element.__dict__
    assert line.element_dict["mq1"].k1 == 0.5 * kqa + kqb
    # A clean line takes a new set of knobs.
    KnobParameters(line, descriptor).apply()


def test_affine_knobs_reuse_the_series_and_keep_floats_in_the_variables():
    line = _fodo_knob_line()
    knobs = KnobParameters(line, Descriptor(var_names=COORDS, order=2, param_names=["kqf"],
                                            param_order=1), affine=True)
    knobs.apply()
    series = line.element_dict["qf"].k1
    assert isinstance(line["kqf"], float)

    knobs.apply_doubles([0.03])
    assert line.element_dict["qf"].k1 == 0.03
    knobs.apply()
    assert line.element_dict["qf"].k1 is series
    assert series.const_part == 0.03
    assert series.param_grad() == [1.0]

    knobs.teardown()
    assert not line.element_dict["qf"]._tpsa_enabled
    assert "_tpsa_cached_handles" not in line.element_dict["qf"].__dict__


def test_affine_knobs_refuse_a_knob_assigned_while_parametric():
    line = _fodo_knob_line()
    knobs = KnobParameters(line, Descriptor(var_names=COORDS, order=2, param_names=["kqf"],
                                            param_order=1), affine=True)
    knobs.apply()
    line.vars["kqf"] = 0.03
    with pytest.raises(RuntimeError, match="Series changed"):
        knobs.apply_doubles([0.03])
    knobs.teardown()


def _fodo_cell():
    """Periodic FODO cell, qd driven by both knobs."""
    env = xt.Environment()
    env["kqf"] = 0.3
    env["kqd"] = -0.3
    line = env.new_line(components=[
        env.new("qf", xt.Quadrupole, length=0.5, k1="kqf"),
        env.new("d0", xt.Drift, length=2.0),
        env.new("qd", xt.Quadrupole, length=0.5, k1="kqd + 0.1 * kqf"),
        env.new("d1", xt.Drift, length=2.0),
        env.new("end", xt.Marker),
    ])
    line.particle_ref = xt.Particles(p0c=P0C, mass0=MASS0)
    line.twiss_default["method"] = "4d"
    line.build_tracker()
    return line


def test_tpsa_match_with_affine_knobs_matches_the_exact_parameters():

    line = _fodo_cell()
    tw0 = line.twiss()
    line.vars["kqf"], line.vars["kqd"] = 0.31, -0.29
    target = line.twiss(init=tw0, start="qf", end="end")

    def solve(affine):
        line.vars["kqf"], line.vars["kqd"] = 0.3, -0.3
        opt = line.match(
            solve=False, start="qf", end="end", init=tw0, init_at=xt.START,
            vary=xt.VaryList(["kqf", "kqd"]),
            targets=xt.TargetSet(at="end", betx=target["betx", "end"],
                                 bety=target["bety", "end"]),
            use_tpsa=True, tpsa_backend="madng_tpsa", affine=affine)
        action = opt.actions[0]
        opt.step(1)
        # Between steps the series are kept and the elements hold doubles.
        assert action._knobs.affine == (action._knobs._kept_series is not None)
        assert not action._knobs.applied
        assert not line.element_dict["qd"]._tpsa_enabled
        opt.solve()
        # solve() calls cleanup(), which drops the kept series.
        assert action._knobs is None
        assert not line.element_dict["qd"]._tpsa_enabled
        assert all(isinstance(line.vars.val[name], float) for name in ("kqf", "kqd"))
        return [line.vars.val["kqf"], line.vars.val["kqd"]], opt.log().penalty

    affine_knobs, affine_penalty = solve(True)
    exact_knobs, exact_penalty = solve(False)

    xo.assert_allclose(affine_knobs, exact_knobs, rtol=0, atol=1e-12)
    xo.assert_allclose(affine_penalty, exact_penalty, rtol=1e-9, atol=1e-12)
    xo.assert_allclose(affine_knobs, [0.31, -0.29], rtol=0, atol=1e-10)


def test_knob_teardown_releases_every_element_a_shared_knob_promoted():
    env = xt.Environment()
    env['knob'] = .3
    line = env.new_line(components=[env.new('first', xt.Quadrupole, length=1., k1='knob'),
                                    env.new('second', xt.Quadrupole, length=1., k1='knob')])
    knobs = KnobParameters(line, Descriptor(6, 1, param_names=['knob'], param_order=1))

    knobs.apply()
    knobs.teardown()

    assert not line['first']._tpsa_enabled
    assert not line['second']._tpsa_enabled


def test_knob_apply_moves_the_knob_and_keeps_its_derivative():
    env = xt.Environment()
    env['knob'] = .3
    line = env.new_line(components=[env.new('driven', xt.Quadrupole, length=1., k1='2 * knob')])
    knobs = KnobParameters(line, Descriptor(6, 1, param_names=['knob'], param_order=1))
    knobs.apply()

    knobs.apply([.5])

    assert line['driven'].k1.const_part == pytest.approx(1.)
    np.testing.assert_allclose(line['driven'].k1.param_grad(), [2.])
    knobs.teardown()


def test_knob_apply_refuses_the_wrong_number_of_values():
    env = xt.Environment()
    env['knob'] = .3
    line = env.new_line(components=[env.new('driven', xt.Quadrupole, length=1., k1='knob')])
    knobs = KnobParameters(line, Descriptor(6, 1, param_names=['knob'], param_order=1))
    with pytest.raises(ValueError, match='one value'):
        knobs.apply([.5, .6])


def test_tpsa_element_fields_own_stable_independent_allocations():
    d = Descriptor(var_names=COORDS, order=3, param_names=["k"])
    k = d.param("k", 0.1)
    q1 = xt.Quadrupole(length=0.5, k1=0.1)
    q2 = xt.Quadrupole(length=0.5, k1=0.1)
    q1.k1 = k
    q2.k1 = k
    owned = q1.k1
    ptr = owned.ptr
    assert owned is not k and q2.k1 is not owned
    assert owned.equals(k, tol=0.0)
    assert owned.truncation_order == d.order

    q1.k1 = k + d.var("x") ** 2
    assert q1.k1 is owned and owned.ptr == ptr
    assert owned.get((2, 0, 0, 0, 0, 0, 0)) == 1
    assert k.param_grad() == [1]
    assert q2.k1.equals(k, tol=0.0)

    q1.k1 = 0.3
    assert owned.is_constant() and owned.const_part == 0.3
    assert q1.k1 is owned and owned.ptr == ptr
    q1.k1 = k
    q1.k1.const_part = 0.7
    assert k.const_part == 0.1
    assert q2.k1.const_part == 0.1
    assert owned.param_grad() == [1]

    other = Descriptor(var_names=COORDS, order=3, param_names=["other"])
    with pytest.raises(ValueError, match="same descriptor"):
        q1.k1 = other.param("other")
    with pytest.raises(ValueError, match="another descriptor"):
        q1.enable_tpsa(other)
    assert q1.k1 is owned and owned.descriptor is d
    q1.enable_tpsa(d)
    assert q1.k1 is owned

    q1.disable_tpsa(keep_series=True)
    q1.k1 = 0.5
    q1.enable_tpsa(d, reuse_cached=True)
    assert q1.k1 is owned and owned.ptr == ptr
    assert owned.const_part == 0.5 and owned.param_grad() == [1]


def test_particles_tpsa_rejects_shared_canonical_addresses():
    d = Descriptor(var_names=COORDS, order=2)
    x = d.var("x")
    with pytest.raises(ValueError, match="distinct native addresses"):
        xtpsa.ParticlesTpsa(descriptor=d, p0c=P0C, mass0=MASS0,
                            x=x, px=x, copy=False)
    m = xtpsa.ParticlesTpsa(descriptor=d, p0c=P0C, mass0=MASS0,
                           x=x, px=x)
    assert m.x.ptr != m.px.ptr
    assert m.x.ptr != x.ptr and m.px.ptr != x.ptr
    x.const_part = 7
    assert m.x.const_part == 0 and m.px.const_part == 0


def test_particles_tpsa_auxiliary_orders_and_descriptor_conversion():
    d = Descriptor(var_names=COORDS, order=3, param_names=["k"])
    m = _offaxis_map(truncation_order=3, descriptor=d)
    m.s = 2 + d.var("x") + d.var("x") ** 3 + d.param("k")
    m.spin_x = 3 + 2 * d.param("k")
    low = m.truncate(2)
    assert isinstance(low, xtpsa.ParticlesTpsa)
    assert low.truncation_order == 2
    assert all(tt.truncation_order == 2 for tt in low._extra_coords.values())
    assert low.s.equals(m.s.truncate(2), tol=0.0)
    assert low.spin_x.equals(m.spin_x, tol=0.0)
    assert low.s.ptr != m.s.ptr
    assert low.delta.truncation_order == 2
    assert low.rvv.truncation_order == 2
    assert low.rpp.truncation_order == 2

    target = Descriptor(var_names=COORDS, order=4, param_names=["knob", "extra"])
    converted = low.change_descriptor(target, param_name_map={"k": "knob"})
    assert converted.truncation_order == 2
    for name in ("s", "spin_x"):
        expected = getattr(low, name).change_descriptor(
            target, param_name_map={"k": "knob"})
        assert getattr(converted, name).equals(expected, tol=0.0)
        assert getattr(converted, name).ptr != getattr(low, name).ptr
    assert converted.delta.truncation_order == 2
    with pytest.raises(ValueError, match="Cannot remove"):
        low.change_descriptor(Descriptor(var_names=COORDS, order=3))


def test_tpsa_descriptor_mismatch_detected_before_tracking():
    d = Descriptor(var_names=COORDS, order=2, param_names=["k"])
    other = Descriptor(var_names=COORDS, order=2, param_names=["other"])
    # The native descriptor is shared, but the parameter labels differ.
    assert d.ptr == other.ptr
    q = xt.Quadrupole(length=0.5, k1=0.1)
    q.k1 = d.param("k", 0.1)
    m = _offaxis_map(descriptor=other)
    before = m.const_part.copy()
    with pytest.raises(ValueError, match="TPSA descriptor mismatch"):
        q.track(m)
    np.testing.assert_array_equal(m.const_part, before)

    line = xt.Line(elements=[xt.Drift(length=1), q], element_names=["d", "q"])
    line.particle_ref = xt.Particles(p0c=P0C, mass0=MASS0)
    line.build_tracker()
    with pytest.raises(ValueError, match="TPSA descriptor mismatch.*q"):
        line.track(m)
    np.testing.assert_array_equal(m.const_part, before)
    # A range which does not include the enabled quadrupole is valid.
    line.track(m, ele_stop="q")
    line.track(_offaxis_map(descriptor=d))
    # The cache must not cache enabled states/descriptors.
    q.disable_tpsa()
    line.track(_offaxis_map(descriptor=other))
    q.k1 = d.param("k", 0.1)
    with pytest.raises(ValueError, match="TPSA descriptor mismatch"):
        line.track(_offaxis_map(descriptor=other))
    q.disable_tpsa()


def test_scalar_tracking_does_not_run_tpsa_descriptor_validation(monkeypatch):
    line = _demo_line()
    def fail_if_called(*args, **kwargs):
        raise AssertionError("scalar tracking entered the TPSA validation path")
    monkeypatch.setattr(line.tracker, "_validate_tpsa_track_descriptors", fail_if_called)
    p = _particle()
    line.track(p)
    assert p.state[0] == 1
    assert not hasattr(line.tracker._tracker_data_base, "_tpsa_field_owners")
    assert not any(("XTRACK_TPSA_TRACK", True) in key
                   for key in line.tracker.track_kernel)


@allow_kernel_compilation
def test_tpsa_nested_default_scope_restores_outer_prototype():
    class CheckTpsaDefaultScope(xt.BeamElement):
        _extra_c_sources = [r"""
            #include "xtrack/headers/track.h"

            GPUFUN
            void CheckTpsaDefaultScope_track_local_particle(
                    CheckTpsaDefaultScopeData el, LocalParticle* part0) {
                #ifdef XTRACK_TPSA_TRACK
                    START_PER_PARTICLE_BLOCK(part0, part)
                        auto* outer = xt_tpsa::tpsa::default_proto;
                        {
                            xt_tpsa::default_scope nested(part->px);
                            if (xt_tpsa::tpsa::default_proto != part->px)
                                LocalParticle_set_state(part, -1);
                        }
                        if (xt_tpsa::tpsa::default_proto != outer)
                            LocalParticle_set_state(part, -1);
                        xt_float_or_tpsa one = 1.0;
                        if (one[0] != 1.0)
                            LocalParticle_set_state(part, -1);
                    END_PER_PARTICLE_BLOCK;
                #endif
            }
        """]

    el = CheckTpsaDefaultScope()
    el.track(_particle())  # ordinary C compilation, with no TPSA declarations
    m = _map()
    el.track(m)
    assert m.state == 1


def test_tpsa_descriptor_validation_includes_slice_parents():
    d = Descriptor(var_names=COORDS, order=2, param_names=["k"])
    other = Descriptor(var_names=COORDS, order=2, param_names=["other"])
    line = xt.Line(elements=[xt.Quadrupole(length=0.5, k1=0.1)],
                   element_names=["q"])
    line.particle_ref = xt.Particles(p0c=P0C, mass0=MASS0)
    line.slice_thick_elements(slicing_strategies=[
        xt.Strategy(slicing=xt.Teapot(2), element_type=xt.Quadrupole)])
    line.build_tracker()
    q = line.element_dict["q"]
    q.k1 = d.param("k", 0.1)
    with pytest.raises(ValueError, match="TPSA descriptor mismatch"):
        line.track(_offaxis_map(descriptor=other))
    q.disable_tpsa()
    line.track(_offaxis_map(descriptor=other))


def test_tpsa_optics_is_a_coherent_snapshot():
    d = Descriptor(var_names=COORDS, order=2, param_names=["k"], param_order=1)
    m = _offaxis_map(truncation_order=2, descriptor=d)
    m.x.set((1, 0, 0, 0, 0, 0, 1), 3.)
    optics = TpsaOptics(m, quantities=["betx"])
    value = optics.betx
    gradient = optics.gradient("betx").copy()
    m.x.set((1, 0, 0, 0, 0, 0, 1), 5.)
    m.x.linear_coefficients = [2., 0., 0., 0., 0., 0.]
    assert optics.betx == value
    np.testing.assert_array_equal(optics.gradient("betx"), gradient)
    assert set(optics.to_dict()) == {"betx"}
    with pytest.raises(ValueError, match="not requested"):
        optics.bety


def test_tpsa_match_reuses_seed_and_handles_nonlinear_knobs(monkeypatch):
    from xtrack.tpsa.match_action import ActionTpsaTrack

    line = _fodo_ring()
    tw0 = line.twiss(method="4d")
    line.vars["u"] = np.sqrt(line["kqf"])
    line.vars["kqf"] = line.vars["u"] ** 2
    action = ActionTpsaTrack(
        line, ["u"], targets=[xt.Target("betx", at="qd2", value=1.)],
        tw_kwargs=dict(init=tw0, start="qf0", end="d3b"))
    action.run()
    assert not action._knobs.affine
    work = action._working_maps[True]
    addresses = [series.ptr for series in work.components]
    first = action._last_res["betx"].copy()
    action.run()
    assert action._working_maps[True] is work
    assert [series.ptr for series in work.components] == addresses
    np.testing.assert_allclose(action._last_res["betx"], first, rtol=0, atol=1e-13)

    line.vars["u"] = 0.6
    action.run()
    analytic = action.acquire_jacobian()[0, 0]
    action.set_build_parametric(False)
    h = 1e-6
    line.vars["u"] = 0.6 + h
    high = action.run()["betx"][0]
    line.vars["u"] = 0.6 - h
    low = action.run()["betx"][0]
    np.testing.assert_allclose(analytic, (high - low) / (2*h), rtol=1e-6, atol=1e-7)

    action.set_build_parametric(True)
    def fail(*args, **kwargs):
        raise RuntimeError("injected tracking failure")
    monkeypatch.setattr(line, "track", fail)
    with pytest.raises(RuntimeError, match="injected tracking failure"):
        action.run()
    assert action._last_parametric is None
    assert isinstance(line.vars.val["u"], float)
    assert not action._knobs.applied
    action.teardown()


def test_monitor_bulk_runs_preserve_request_order_and_reuse():
    line = _demo_line()
    d = Descriptor(var_names=COORDS, order=3)
    m = _offaxis_map(truncation_order=3, descriptor=d, particle_id=12).truncate(2)
    first_order = np.eye(6, dtype=int)
    # Two contiguous runs and an isolated coefficient, in a non-sorted order.
    rows = first_order[[3, 4, 0, 1, 5]]
    line.track(m, multi_element_monitor_at=["b", "q"],
               monitor_monomials={"x": rows})
    mon = line.tracker.record_multi_element_last_track
    assert mon.part_id_start == 12
    assert mon.recorded_monomials == [("x", tuple(row)) for row in rows]
    assert np.count_nonzero(np.asarray(mon.run_lengths) > 1) == 2
    first = mon.coefficient_block("x", rows, "b", turn=0)
    ref = _offaxis_map(truncation_order=3, descriptor=d, particle_id=12).truncate(2)
    line.track(ref, multi_element_monitor_at=["b", "q"])
    full = line.tracker.record_multi_element_last_track
    np.testing.assert_allclose(first, full.map_at("b").x.get_coefficients(rows),
                               rtol=0, atol=0)
    assert full.map_at("b").truncation_order == 2
    assert full.map_at("b") is full.map_at("b")

    # Reuse at a different absolute turn and compare against an independent
    # allocation. The earlier coefficient_block result must remain independent.
    ref2 = m.copy()
    line.track(m, multi_element_monitor_at=mon)
    assert line.tracker.record_multi_element_last_track is mon
    assert mon.start_at_turn == 1
    line.track(ref2, multi_element_monitor_at=["b", "q"])
    full2 = line.tracker.record_multi_element_last_track
    np.testing.assert_allclose(mon.coefficient_block("x", rows, "b", turn=1),
                               full2.map_at("b", turn=1).x.get_coefficients(rows),
                               rtol=0, atol=0)
    np.testing.assert_array_equal(first, full.map_at("b", turn=0).x.get_coefficients(rows))
    with pytest.raises(IndexError, match="Particle ID"):
        mon.get("x", "b", particle_id=11)
    with pytest.raises(ValueError, match="incompatible TPSA descriptor or order"):
        line.track(_offaxis_map(truncation_order=3, descriptor=d),
                   multi_element_monitor_at=mon)


def test_monitor_rejects_duplicate_locations_and_inactive_order():
    line = _demo_line()
    d = Descriptor(var_names=COORDS, order=3)
    m = _offaxis_map(truncation_order=3, descriptor=d).truncate(2)
    with pytest.raises(ValueError, match="Duplicate"):
        line.track(m, multi_element_monitor_at=["q", "q"])
    with pytest.raises(ValueError, match="beyond the order"):
        line.track(m, multi_element_monitor_at=["q"],
                   monitor_monomials={"x": (3, 0, 0, 0, 0, 0)})


def test_matching_selected_monitor_reuse_and_snapshot():
    from xtrack.tpsa.match_action import ActionTpsaTrack

    line = _fodo_ring()
    tw = line.twiss(method="4d")
    action = ActionTpsaTrack(
        line, ["kqf", "kqd"],
        targets=[xt.Target(q, at=at, value=0.)
                 for q, at in [("betx", "qd2"), ("dx", "qd2"),
                               ("x", "d3b"), ("delta", "qd2")]],
        tw_kwargs=dict(init=tw, start="qf0", end="d3b"))
    first = action.run()
    mon = action._monitor
    assert mon._map_series is None
    assert mon.recorded_monomials is not None
    jac = action.acquire_jacobian().copy()
    # Numeric values and gradients extracted from the same tracked map
    # should agree with a reference full-map recording.
    action._knobs.apply()
    try:
        m = action._seed_map()
        line.track(m, ele_start="qf0", ele_stop="d3b",
                   multi_element_monitor_at=["qd2"])
        ref = line.tracker.record_multi_element_last_track
        optics = ref.optics_at("qd2")
        np.testing.assert_allclose(first["betx", "qd2"], optics.betx, atol=1e-13)
        np.testing.assert_allclose(first["dx", "qd2"], optics.dx, atol=1e-13)
        np.testing.assert_allclose(jac[0], optics.gradient("betx"), atol=1e-13)
        np.testing.assert_allclose(jac[1], optics.gradient("dx"), atol=1e-13)
        np.testing.assert_allclose(jac[2], m.x.linear_param_coefficients, atol=1e-13)
    finally:
        action._knobs.teardown()
    line.vars["kqf"] = line["kqf"] + 0.001
    action.run()
    assert action._monitor is mon
    action.set_build_parametric(False)
    action.run()
    assert action._monitor is not mon
    action.set_build_parametric(True)
    action.run()
    assert action._monitor is mon
    action.teardown()
