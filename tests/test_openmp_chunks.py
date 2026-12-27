import numpy as np
import pytest
import xobjects as xo
import xtrack as xt
from xobjects.test_helpers import allow_kernel_compilation


@pytest.fixture(autouse=True)
def force_kernel_compilation():
    # Exercise the current C sources, including when Xsuite has prebuilt kernels.
    with xo.settings.override(force_kernel_compilation=True):
        yield


@allow_kernel_compilation
def test_dynamic_chunks_match_static_by_particle_id():
    ctx = xo.ContextCpu(omp_num_threads=3)
    line = xt.Line(elements=[
        xt.Drift(length=0.25),
        xt.LimitRect(min_x=-0.002, max_x=0.002),
        xt.SimpleThinQuadrupole(knl=[0., 0.015]),
        xt.Drift(length=0.5, model='exact'),
    ])
    line.config.XT_OMP_CHUNKS_PER_THREAD = 1
    line.build_tracker(_context=ctx)
    n = 4099
    rng = np.random.default_rng(42)
    p = xt.Particles(_context=ctx, p0c=7e12, _capacity=n + 11,
                     x=rng.normal(0., 0.002, n), px=rng.normal(0., 0.0004, n))
    p._init_random_number_generator(seeds=np.arange(1, p._capacity + 1, dtype=np.uint32))
    # Exercise a stale active count as well as losses during the first turn.
    p.state[5] = 0

    def track(chunks):
        line.config.XT_OMP_CHUNKS_PER_THREAD = chunks
        q = p.copy()
        line.track(q, num_turns=3, turn_by_turn_monitor=True)
        assert 0 < q._num_active_particles < n
        assert q._num_active_particles + q._num_lost_particles == n
        assert np.all(q.state[:q._num_active_particles] > 0)
        assert np.all(q.state[q._num_active_particles:n] <= 0)
        assert np.all(q.state[n:] == -999999999)
        order = np.argsort(q.particle_id[:n])
        fields = {name: np.asarray(getattr(q, name))[order]
                  for _, name in q.per_particle_vars}
        fields['monitor_x'] = line.record_last_track.x.copy()
        fields['monitor_state'] = line.record_last_track.state.copy()
        return fields

    static = track(1)
    dynamic = track(16)
    for name in static:
        np.testing.assert_array_equal(static[name].view('u1'), dynamic[name].view('u1'),
                                      err_msg=name)

    # Reuse the compiled dynamic kernel with different team sizes and no work.
    ctx.omp_num_threads = 5
    for size in (1, 2, 64, 65, 1027):
        q = xt.Particles(_context=ctx, p0c=7e12, x=np.zeros(size), _capacity=size+7)
        line.track(q)
        assert np.all(q.at_turn[:size] == 1)
        line.track(q, backtrack=True)
        assert np.all(q.at_turn[:size] == 0)
        q.state[:size] = 0
        line.track(q)
        assert q._num_active_particles == 0
        assert q._num_lost_particles == size
        assert np.all(q.at_turn[:size] == 0)


@allow_kernel_compilation
def test_omp_element_recounts_after_losses():
    ctx = xo.ContextCpu(omp_num_threads=4)
    aperture = xt.LimitRect(_context=ctx, min_x=-1, max_x=1)
    p = xt.Particles(_context=ctx, p0c=7e12, x=np.arange(257), _capacity=263)
    aperture.track(p, increment_at_element=True)
    assert p._num_active_particles == 2
    assert p._num_lost_particles == 255
    assert np.all(p.at_element[:2] == 1)
    assert np.all(p.at_element[2:257] == 0)
    aperture.track(p)
    assert p._num_active_particles == 2


@allow_kernel_compilation
def test_omp_element_keeps_chunk_swaps_without_increment():
    class LoseFirst(xt.BeamElement):
        _xofields = {'dummy': xo.Int64}
        _extra_c_sources = ["""
            #define XT_OMP_SKIP_REORGANIZE
            GPUFUN void LoseFirst_track_local_particle(
                    LoseFirstData el, LocalParticle* part0) {
                START_PER_PARTICLE_BLOCK(part0, part);
                    if (LocalParticle_get_particle_id(part) == 0) {
                        LocalParticle_set_state(part, 0);
                    }
                END_PER_PARTICLE_BLOCK;
            }
        """]

    ctx = xo.ContextCpu(omp_num_threads=2)
    el = LoseFirst(_context=ctx)
    p = xt.Particles(_context=ctx, p0c=7e12, x=np.zeros(8))
    el.track(p, increment_at_element=False)
    # No global reorganisation. Particle 0 moves to the end of its own chunk.
    np.testing.assert_array_equal(p.state, [1, 1, 1, 0, 1, 1, 1, 1])
    assert p.particle_id[3] == 0
    assert np.all(p.at_element == 0)
