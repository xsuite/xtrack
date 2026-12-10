# copyright ############################### #
# This file is part of the Xpart Package.   #
# Copyright (c) CERN, 2023.                 #
# ######################################### #
import numpy as np
import pytest
from scipy.constants import c as clight
from xobjects.test_helpers import allow_kernel_compilation, for_all_test_contexts

import xtrack as xt
import xobjects as xo
import xpart as xp


@pytest.mark.parametrize('particle_class', [xt.Particles, xt.ParticlesTpsa])
def test_time_assignment_resets_clock(particle_class):
    p = particle_class(p0c=1e9, time_s=1e-6, time_s_error=1e-23,
                       reference_turns=3.25)
    assert p.time_s == 1e-6
    assert p.time_s_error == 1e-23
    assert p.reference_turns == 3.25

    p.time_s = 2e-6
    assert p.time_s == 2e-6
    assert p.time_s_error == 0.
    assert np.isnan(p.reference_turns)

    # The residual and counter can be supplied after choosing a new time.
    p.time_s_error = -1e-23
    p.reference_turns = 4.25
    assert p.time_s_error == -1e-23
    assert p.reference_turns == 4.25


@pytest.mark.parametrize('reference_turns', [np.nan, 3.25])
def test_combine_particles_with_reference_turns(reference_turns):
    first = xt.Particles(p0c=1e9, x=1., _capacity=3, reference_turns=reference_turns)
    second = xt.Particles(p0c=1e9, x=2., reference_turns=reference_turns)
    # Unset or matching counters allow combining compatible beams.
    merged = xt.Particles.merge([first, second])
    np.testing.assert_equal(merged.reference_turns, reference_turns)
    xo.assert_allclose(np.sort(merged.x[merged.state > 0]), [1., 2.])
    first.add_particles(second)
    np.testing.assert_equal(first.reference_turns, reference_turns)
    xo.assert_allclose(np.sort(first.x[first.state > 0]), [1., 2.])


@pytest.mark.parametrize('other_turns', [np.nan, 4.25])
def test_merge_particles_rejects_different_reference_turns(other_turns):
    first = xt.Particles(p0c=1e9, _capacity=3, reference_turns=3.25)
    second = xt.Particles(p0c=1e9, reference_turns=other_turns)
    with pytest.raises(AssertionError):
        xt.Particles.merge([first, second])


@pytest.mark.parametrize('reference_turns', [np.nan, 3.25])
@pytest.mark.parametrize('incoming_clock', [
    {},
    {'time_s': 7e-5, 'time_s_error': -1e-21, 'reference_turns': 42., 't_sim': 3e-6},
])
def test_add_particles_retains_receiving_clock(reference_turns, incoming_clock):
    first = xt.Particles(p0c=1e9, x=1., _capacity=3,
                         time_s=2e-5, time_s_error=1e-21,
                         reference_turns=reference_turns, t_sim=2e-6)
    # Secondary-particle producers need not supply clock metadata. Even explicit
    # incoming clocks do not change the receiving frame or transform coordinates.
    second = xt.Particles(p0c=1e9, x=2., zeta=28., s=7., at_turn=5,
                          **incoming_clock)
    incoming_before = (second.time_s, second.time_s_error,
                       second.reference_turns, second.t_sim)
    first.add_particles(second)

    assert first.time_s == 2e-5
    assert first.time_s_error == 1e-21
    np.testing.assert_equal(first.reference_turns, reference_turns)
    assert first.t_sim == 2e-6
    added = (first.state > 0) & (first.x == 2.)
    assert np.count_nonzero(added) == 1
    xo.assert_allclose(first.zeta[added], [28.], rtol=0, atol=0)
    xo.assert_allclose(first.s[added], [7.], rtol=0, atol=0)
    np.testing.assert_equal(first.at_turn[added], [5])
    np.testing.assert_equal(
        (second.time_s, second.time_s_error, second.reference_turns, second.t_sim),
        incoming_before)


@pytest.mark.parametrize('reference', [{'q0': 2.}, {'mass0': 2*xt.PROTON_MASS_EV}])
def test_add_particles_rejects_different_physical_reference(reference):
    first = xt.Particles(p0c=1e9, _capacity=3, time_s=2e-5, reference_turns=3.25)
    second = xt.Particles(p0c=1e9, **reference)
    with pytest.raises(AssertionError):
        first.add_particles(second)


@pytest.mark.parametrize('field', ['cumulative_radiated_energy',
                                   'cumulative_radiated_energy_second_moment'])
def test_radiation_particle_storage(field):
    p = xt.Particles(p0c=1e9, **{field: [1., 2.]})
    assert np.array_equal(getattr(p.copy(), field), [1., 2.])
    added = xt.Particles(p0c=1e9, _capacity=2, **{field: 1.})
    added.add_particles(xt.Particles(p0c=1e9, **{field: 2.}))
    assert np.array_equal(getattr(added, field), [1., 2.])
    merged = xt.Particles.merge([p, p])
    filtered = merged.filter(np.array([True, False, False, True]))
    for compact in (False, True):
        data = filtered.to_dict(compact=compact)
        restored = xt.Particles.from_dict(data)
        assert np.array_equal(getattr(restored, field), [1., 2.])
        data.pop(field)
        assert np.all(getattr(xt.Particles.from_dict(data), field) == 0.)
    tpsa = xt.ParticlesTpsa(p0c=1e9, **{field: 3.})
    assert getattr(tpsa.to_particles(), field)[0] == 3.
    setattr(tpsa, field, 4.)
    assert getattr(tpsa._xobject, field) == 4.
    assert getattr(tpsa.to_particles(), field)[0] == 4.


@for_all_test_contexts
@pytest.mark.parametrize('reset_s', [True, False])
@pytest.mark.parametrize('field', ['cumulative_radiated_energy',
                                   'cumulative_radiated_energy_second_moment'])
def test_radiation_reset_with_s(test_context, reset_s, field):
    line = xt.Line(elements=[xt.Drift(length=1.)])
    line.build_tracker(_context=test_context)
    line.reset_s_at_end_turn = reset_s
    p = xt.Particles(_context=test_context, p0c=1e9, **{field: 3.})
    line.track(p, turn_by_turn_monitor='ONE_TURN_EBE')
    ctx2np = test_context.nparray_from_context_array
    assert ctx2np(p.s)[0] == (0. if reset_s else 1.)
    assert ctx2np(getattr(p, field))[0] == (0. if reset_s else 3.)
    assert ctx2np(getattr(line.record_last_track, field))[0, -1] == 3.


@allow_kernel_compilation
def test_check_is_active_sorting_openmp():


    test_context = xo.ContextCpu(omp_num_threads=5)

    class TestElement(xt.BeamElement):
        _xofields = {
            'states': xo.Int64[:],
        }

        _extra_c_sources = ["""
            #include "xtrack/headers/track.h"
            #define XT_OMP_SKIP_REORGANIZE

            GPUFUN
            void TestElement_track_local_particle(
                TestElementData el,
                LocalParticle* part0
            ) {
                START_PER_PARTICLE_BLOCK(part0, part);
                    int64_t state = check_is_active(part);
                    int64_t id = LocalParticle_get_particle_id(part);
                    TestElementData_set_states(el, id, state);
                END_PER_PARTICLE_BLOCK;
            }
        """]

    el = TestElement(
        _context=test_context,
        states=np.zeros(18, dtype=np.int64),
    )
    particles = xp.Particles(
        _context=test_context,
        state=[
            1, 0, 1, 0, 1,  # should be reordered to 1, 1, 1, 0, 0
            0, 0, 0, 0, 0,  # should be left intact
            0, 1, 0, 1, 1,  # should be reordered to 1, 1, 1, 0, 0
            1, 1, 0,        # should be left intact
        ],
        _capacity=22,       # there are 4 particles that are unallocated
        _no_reorganize=True,
    )

    el.track(particles)

    # We have five threads, so the particles should be split into chunks
    # of 5, 5, 5, 3 + 2 (unallocated), 2 (unallocated).
    assert len(particles.state) == 22

    # Check that each chunk is reorganized correctly.
    # First batch:
    assert np.all(particles.state[0:5] == [1, 1, 1, 0, 0])
    assert set(particles.particle_id[0:3]) == {0, 2, 4}
    assert set(particles.particle_id[3:5]) == {1, 3}

    # Second batch:
    assert np.all(particles.state[5:10] == [0, 0, 0, 0, 0])
    # Don't reorder if not needed:
    assert np.all(particles.particle_id[5:10] == [5, 6, 7, 8, 9])

    # Third batch:
    assert np.all(particles.state[10:15] == [1, 1, 1, 0, 0])
    assert set(particles.particle_id[10:13]) == {11, 13, 14}
    assert set(particles.particle_id[13:15]) == {10, 12}

    # Fourth batch:
    assert np.all(particles.state[15:20] == [1, 1, 0, -999999999, -999999999])
    # Don't reorder if not needed:
    assert np.all(particles.particle_id[15:18] == [15, 16, 17])

    # Fifth batch (unallocated):
    assert np.all(particles.state[20:22] == [-999999999, -999999999])


@pytest.mark.parametrize(
    'test_context',
    [
        xo.ContextCpu(),
        xo.ContextCpu(omp_num_threads=4),
    ]
)
@allow_kernel_compilation
def test_check_is_active_sorting_cpu_default(test_context):


    class TestElement(xt.BeamElement):
        _xofields = {
            'states': xo.Int64[:],
        }

        _extra_c_sources = ["""
            #include "xtrack/headers/track.h"

            GPUFUN
            void TestElement_track_local_particle(
                TestElementData el,
                LocalParticle* part0
            ) {
                START_PER_PARTICLE_BLOCK(part0, part);
                    int64_t state = check_is_active(part);
                    int64_t id = LocalParticle_get_particle_id(part);
                    TestElementData_set_states(el, id, state);
                END_PER_PARTICLE_BLOCK;
            }
        """]

    el = TestElement(
        _context=test_context,
        states=np.zeros(18, dtype=np.int64),
    )
    particles = xp.Particles(
        _context=test_context,
        state=[
            1, 0, 1, 0, 1,
            0, 0, 0, 0, 0,
            0, 1, 0, 1, 1,
            1, 1, 0,
        ],
        _no_reorganize=True,
    )
    # We want to simulate a situation where a recount is needed, so we put a
    # value of active particles to be equal to the total number of particles:
    particles._num_active_particles = 18

    el.track(particles)

    # Here we don't reorganize by batches, so we just check the whole array
    # to see if it's sensible:
    assert np.all(particles.state == ([1] * 8) + ([0] * 10))
    assert set(particles.particle_id[:8]) == {0, 2, 4, 11, 13, 14, 15, 16}
    assert set(particles.particle_id[8:]) == {1, 3, 5, 6, 7, 8, 9, 10, 12, 17}

@pytest.mark.parametrize('mass', [None, 1e9, [1e9, 2e9]])
def test_particles_rejects_mass_argument(mass):
    with pytest.raises(NameError) as exc_info:
        xt.Particles(mass=mass)
    assert 'The `mass` argument is not supported.' in str(exc_info.value)
    assert '`mass0`' in str(exc_info.value)
    assert '`mass_ratio`' in str(exc_info.value)


def test_particles_energy_coordinates():
    p = xt.Particles(mass0=xt.PROTON_MASS_EV, q0=2,
                    kinetic_energy0=50e6, delta=0.1)

    beta0 = p.beta0[0]
    gamma0 = p.gamma0[0]
    mass0_ev = p.mass0
    energy0 = p.energy0[0]
    energy = p.energy[0]
    p0c = p.p0c[0]
    rigidity0 = p.rigidity0[0]

    delta = p.delta[0]
    ptau = p.ptau[0]
    pzeta = p.pzeta[0]

    beta = beta0 * p.rvv[0]
    gamma = energy / energy0 * gamma0

    xo.assert_allclose(gamma0, 1 / np.sqrt(1 - beta0**2), rtol=0, atol=1e-14)
    xo.assert_allclose(gamma, 1 / np.sqrt(1 - beta**2), rtol=0, atol=1e-14)
    xo.assert_allclose(energy, mass0_ev * gamma, rtol=0, atol=1e-6) # 1e-6 eV
    xo.assert_allclose(energy0, mass0_ev * gamma0, rtol=0, atol=1e-6) # 1e-6 eV
    xo.assert_allclose(rigidity0, p0c / clight / p.q0, rtol=0, atol=1e-14)

    Pc = p0c * (1 + delta)
    xo.assert_allclose(Pc, mass0_ev * gamma * beta, rtol=0, atol=1e-6) # 1e-6 eV

    # Definitions delta/ptau/pzeta
    xo.assert_allclose(delta, (Pc - p0c) / p0c, rtol=0, atol=1e-14)
    xo.assert_allclose(ptau, (energy - energy0) / energy0 / beta0, rtol=0, atol=1e-14)
    xo.assert_allclose(pzeta,(energy - energy0) / energy0 / beta0**2, rtol=0, atol=1e-14)
    xo.assert_allclose(pzeta,(energy - energy0) / p0c / beta0, rtol=0, atol=1e-14)

    # Conversions
    xo.assert_allclose(delta, np.sqrt(ptau**2 + 2*ptau/beta0 + 1) - 1, rtol=0, atol=1e-14)
    xo.assert_allclose(delta, np.sqrt(beta0**2 * pzeta**2 + 2*pzeta + 1) - 1, rtol=0, atol=1e-14)
    xo.assert_allclose(delta, beta * ptau + (beta - beta0)/beta0, rtol=0, atol=1e-14)
    xo.assert_allclose(delta, beta * beta0 * pzeta + (beta - beta0)/beta0, rtol=0, atol=1e-14)

    # More relations from the physics manual
    xo.assert_allclose(gamma, gamma0 * (1 + beta0 * ptau), rtol=0, atol=1e-14)
    xo.assert_allclose(beta, np.sqrt(1 - (1 - beta0**2)/(1 + beta0 * ptau)**2), rtol=0, atol=1e-14)

    # Check relations for small energy deviations
    p_small = xt.Particles(mass0=xt.PROTON_MASS_EV, q0=1,
                        kinetic_energy0=50e6, delta=1e-4)
    delta_small = p_small.delta[0]
    ptau_small = p_small.ptau[0]
    pzeta_small = p_small.pzeta[0]
    beta_small = beta0 * p_small.rvv[0]

    xo.assert_allclose(delta_small, ptau_small/beta0, rtol=0, atol=1e-8)
    xo.assert_allclose(delta_small, pzeta_small, rtol=0, atol=1e-8)
    xo.assert_allclose(beta_small, beta0 + (1 - beta0**2) * ptau_small, rtol=0, atol=1e-8)

def test_energy0_setter():

    p = xt.Particles('electron', beta0=[0.6, 0.7, 0.8])
    xo.assert_allclose(p.q0, -1, rtol=0, atol=1e-15)
    xo.assert_allclose(p.mass0, xt.ELECTRON_MASS_EV, rtol=0, atol=1e-15)

    beta0_expected = np.array([0.6, 0.7, 0.8])
    gamma0_expected = 1 / np.sqrt(1 - beta0_expected**2)
    energy0_expected = p.mass0 * gamma0_expected
    kin_energy0_expected = energy0_expected - p.mass0
    p0c_expected = p.mass0 * gamma0_expected * beta0_expected
    xo.assert_allclose(p.beta0, beta0_expected, rtol=1e-14, atol=1e-14)
    xo.assert_allclose(p.gamma0, gamma0_expected, rtol=1e-14, atol=1e-14)
    xo.assert_allclose(p.energy0, energy0_expected, rtol=1e-14, atol=1e-14)
    xo.assert_allclose(p.kinetic_energy0, kin_energy0_expected, rtol=1e-14, atol=1e-14)
    xo.assert_allclose(p.p0c, p0c_expected, rtol=1e-14, atol=1e-14)

    p.energy0[:1] = p.energy0[1]
    beta0_expected = np.array([0.7, 0.7, 0.8])
    gamma0_expected = 1 / np.sqrt(1 - beta0_expected**2)
    energy0_expected = p.mass0 * gamma0_expected
    kin_energy0_expected = energy0_expected - p.mass0
    p0c_expected = p.mass0 * gamma0_expected * beta0_expected
    xo.assert_allclose(p.beta0, beta0_expected, rtol=1e-14, atol=1e-14)
    xo.assert_allclose(p.gamma0, gamma0_expected, rtol=1e-14, atol=1e-14)
    xo.assert_allclose(p.energy0, energy0_expected, rtol=1e-14, atol=1e-14)
    xo.assert_allclose(p.kinetic_energy0, kin_energy0_expected, rtol=1e-14, atol=1e-14)
    xo.assert_allclose(p.p0c, p0c_expected, rtol=1e-14, atol=1e-14)

    p.kinetic_energy0[2:] = p.kinetic_energy0[1]
    beta0_expected = np.array([0.7, 0.7, 0.7])
    gamma0_expected = 1 / np.sqrt(1 - beta0_expected**2)
    energy0_expected = p.mass0 * gamma0_expected
    kin_energy0_expected = energy0_expected - p.mass0
    p0c_expected = p.mass0 * gamma0_expected * beta0_expected
    xo.assert_allclose(p.beta0, beta0_expected, rtol=1e-14, atol=1e-14)
    xo.assert_allclose(p.gamma0, gamma0_expected, rtol=1e-14, atol=1e-14)
    xo.assert_allclose(p.energy0, energy0_expected, rtol=1e-14, atol=1e-14)
    xo.assert_allclose(p.kinetic_energy0, kin_energy0_expected, rtol=1e-14, atol=1e-14)
    xo.assert_allclose(p.p0c, p0c_expected, rtol=1e-14, atol=1e-14)


@for_all_test_contexts
def test_kinetic_momentum_is_kept_through_a_reference_energy_increase(test_context):
    # ax/ay carry q*A/p0, normalized like px/py, so kin_px * p0c does not change with p0c.
    ctx2np = test_context.nparray_from_context_array
    particles = xt.Particles(_context=test_context, p0c=1e10, px=1e-3, py=-2e-3, ax=4e-4, ay=-5e-4)

    xt.ReferenceEnergyIncrease(_context=test_context, Delta_p0c=1e10).track(particles)

    xo.assert_allclose(ctx2np(particles.kin_px)[0] * 2e10, (1e-3 - 4e-4) * 1e10, rtol=1e-14)
    xo.assert_allclose(ctx2np(particles.kin_py)[0] * 2e10, (-2e-3 + 5e-4) * 1e10, rtol=1e-14)


def test_kinetic_momentum_is_kept_when_p0c_is_updated_from_python():
    particles = xt.Particles(p0c=1e10, px=1e-3, py=-2e-3, ax=4e-4, ay=-5e-4)

    particles.update_p0c_and_energy_deviations(p0c=2e10, update_pxpy=True)

    xo.assert_allclose(particles.kin_px[0] * 2e10, (1e-3 - 4e-4) * 1e10, rtol=1e-14)
    xo.assert_allclose(particles.kin_py[0] * 2e10, (-2e-3 + 5e-4) * 1e10, rtol=1e-14)


def test_twiss_kinetic_momentum_is_kept_through_a_reference_energy_increase():
    # A solenoid sets ax/ay, so kin_px differs from px at the reference step inside it.
    line = xt.Line(elements={
        'before_step': xt.UniformSolenoid(length=1., ks=.5, edge_exit_active=False),
        'step': xt.ReferenceEnergyIncrease(Delta_p0c=1e8),
        'after_step': xt.UniformSolenoid(length=1., ks=.5 / 1.1, edge_entry_active=False)})
    line.particle_ref = xt.Particles(p0c=1e9)
    line.build_tracker()

    tw = line.twiss4d(betx=1, bety=1, x=1e-3, start='before_step', end='_end_point')

    xo.assert_allclose(tw['kin_px', 'after_step'] * 1.1e9, tw['kin_px', 'step'] * 1e9, rtol=1e-12)
    xo.assert_allclose(tw['kin_py', 'after_step'] * 1.1e9, tw['kin_py', 'step'] * 1e9, rtol=1e-12)


def test_clock_residual_survives_particle_storage():
    p = xt.Particles(p0c=1e9, x=[1., 2.], time_s=1e-6, time_s_error=1e-23,
                     reference_turns=3.25)
    for particles in (p.copy(), p.filter(np.array([True, False])),
                      xt.Particles.merge([p, p]),
                      xt.Particles.from_dict(p.to_dict()),
                      xt.Particles.from_dict(p.to_dict(compact=True)),
                      xt.Particles.from_pandas(p.to_pandas())):
        assert particles.time_s == 1e-6
        assert particles.time_s_error == 1e-23
        assert particles.reference_turns == 3.25
    record = p.to_dict()
    del record['time_s_error']
    assert xt.Particles.from_dict(record).time_s_error == 0.
