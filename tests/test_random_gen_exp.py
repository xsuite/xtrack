# copyright ############################### #
# This file is part of the Xpart Package.   #
# Copyright (c) CERN, 2021.                 #
# ######################################### #

import copy

import numpy as np

import xobjects as xo
import xpart as xp
import xtrack as xt
from xobjects.test_helpers import (
    allow_kernel_compilation, fix_random_seed, for_all_test_contexts)


@for_all_test_contexts
@fix_random_seed(46543143)
@allow_kernel_compilation
def test_random_generation(test_context):


    part = xp.Particles(_context=test_context, p0c=6.5e12, x=[1,2,3])
    part._init_random_number_generator()

    class TestElement(xt.BeamElement):
        _xofields={
            'dummy': xo.Float64,
            }

        _depends_on = [xt.RandomExponential]

        _extra_c_sources = [
            '''
                #include "xtrack/headers/track.h"

                GPUFUN
                void TestElement_track_local_particle(
                        TestElementData el, LocalParticle* part0){
                    START_PER_PARTICLE_BLOCK(part0, part);
                        double rr = RandomExponential_generate(part);
                        LocalParticle_set_x(part, rr);
                    END_PER_PARTICLE_BLOCK;
                }
            '''
        ]

    telem = TestElement(_context=test_context)

    telem.track(part)

    # Use turn-by-turn monitor to acquire some statistics
    line = xt.Line(elements=[telem])
    line.build_tracker(_buffer=telem._buffer)

    line.track(part, num_turns=1e6, turn_by_turn_monitor=True)

    for i_part in range(part._capacity):
        x = line.record_last_track.x[i_part, :]
        assert np.all(x>0)
        hstgm, bin_edges = np.histogram(x,  bins=50, range=(0, 10), density=True)
        bin_centers = (bin_edges[:-1]+bin_edges[1:])/2
        exp = np.exp(-bin_centers)
        xo.assert_allclose(hstgm, exp, rtol=1e-10, atol=1E-2)


@for_all_test_contexts
@fix_random_seed(187542)
def test_direct_sampling(test_context):
    n_seeds = 3
    n_samples = 3e6
    ran = xt.RandomExponential(_context=test_context)
    samples = ran.generate(n_samples=n_samples, n_seeds=n_seeds)
    samples = test_context.nparray_from_context_array(samples)

    for i_part in range(n_seeds):
        assert np.all(samples[i_part]>0)
        hstgm, bin_edges = np.histogram(samples[i_part],  bins=50, range=(0, 10), density=True)
        bin_centers = (bin_edges[:-1]+bin_edges[1:])/2
        exp = np.exp(-bin_centers)
        xo.assert_allclose(hstgm, exp, rtol=1e-10, atol=1E-2)


@for_all_test_contexts
def test_reproducibility(test_context):
    # 1e8 samples in total
    n_seeds = int(1e5)
    n_samples_per_seed = int(1e3)
    x_init = np.random.uniform(0.001, 0.003, n_seeds)
    part_init = xp.Particles(x=x_init, p0c=4e11, _context=test_context)
    part_init._init_random_number_generator(seeds=np.arange(n_seeds, dtype=int))
    ran = xt.RandomExponential(_context=test_context)
    part1 = part_init.copy(_context=test_context)
    part2 = part_init.copy(_context=test_context)
    # Instead of having more particles - which would lead to memory issues -
    # we repeatedly sample and compare
    for i in range(20):
        results1 = ran.generate(n_samples=n_samples_per_seed*n_seeds, particles=part1)
        results1 = test_context.nparray_from_context_array(results1)
        results1 = copy.deepcopy(results1)
        results2 = ran.generate(n_samples=n_samples_per_seed*n_seeds, particles=part2)
        results2 = test_context.nparray_from_context_array(results2)
        assert np.all(results1 == results2)


@for_all_test_contexts
@allow_kernel_compilation
def test_unseeded_particles_do_not_hang(test_context):
    part = xp.Particles(_context=test_context, p0c=6.5e12, x=[0.0, 0.0])
    assert not part._has_valid_rng_state()

    class UnseededExpElement(xt.BeamElement):
        _xofields = {'dummy': xo.Float64}
        _depends_on = [xt.RandomExponential]
        _extra_c_sources = [
            '''
                #include "xtrack/headers/track.h"

                GPUFUN
                void UnseededExpElement_track_local_particle(
                        UnseededExpElementData el, LocalParticle* part0){
                    START_PER_PARTICLE_BLOCK(part0, part);
                        double rr = RandomExponential_generate(part);
                        LocalParticle_set_x(part, rr);
                    END_PER_PARTICLE_BLOCK;
                }
            '''
        ]

    telem = UnseededExpElement(_context=test_context)
    telem.track(part)

    state = test_context.nparray_from_context_array(part.state)
    assert np.all(state == -20)  # RNG_ERR_SEEDS_NOT_SET
