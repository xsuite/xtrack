"""Compare OpenMP particle scheduling on a real Xtrack line.

Run with e.g. python benchmark_openmp_chunks.py --threads 12 --particles 100000
Set line.config.XT_OMP_CHUNKS_PER_THREAD before building a tracker. A value
of 1 selects static scheduling. Higher values allow dynamic scheduling of
up to that many chunks per thread, with a minimum target size of 64 particles.
The default is 16 on Apple Silicon and 1 elsewhere. Particle ordering after
losses can depend on chunk boundaries. Compare results by particle_id.
Set OpenMP wait policies in the shell before starting Python if desired.
"""
import argparse
import os
from time import perf_counter

import numpy as np
import xobjects as xo
import xtrack as xt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=os.cpu_count())
    parser.add_argument('--particles', type=int, default=500000)
    parser.add_argument('--turns', type=int, default=4)
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--chunks', type=int, nargs='+', default=[1, 4, 16, 32, 64])
    args = parser.parse_args()
    if min(args.threads, args.particles, args.turns, args.repeats, *args.chunks) < 1:
        parser.error('All arguments must be positive.')
    ctx = xo.ContextCpu(omp_num_threads=args.threads)
    line = xt.Line(elements=[
        xt.SimpleThinQuadrupole(knl=[0., 0.025 * (-1)**j]) if i == 0
        else xt.Drift(length=0.87, model='exact')
        for j in range(32) for i in range(2)])
    line.config.XT_OMP_CHUNKS_PER_THREAD = 1
    line.build_tracker(_context=ctx, use_prebuilt_kernels=False)
    rng = np.random.default_rng(42)
    initial = xt.Particles(_context=ctx, p0c=7e12,
                           x=rng.normal(0., 1e-3, args.particles),
                           py=rng.normal(0., 5e-5, args.particles))
    samples = {k: [] for k in dict.fromkeys([1, *args.chunks])}
    expected = None
    for trial in range(args.repeats + 1):
        order = list(samples)
        if trial:
            rng.shuffle(order)
        for k in order:
            line.config.XT_OMP_CHUNKS_PER_THREAD = k
            p = initial.copy()
            start = perf_counter()
            line.track(p, num_turns=args.turns)
            elapsed = perf_counter() - start
            if trial:
                samples[k].append(elapsed * 1e3)
            if expected is None:
                expected = p
            for _, name in p.per_particle_vars:
                np.testing.assert_array_equal(getattr(p, name).view('u1'),
                                              getattr(expected, name).view('u1'))
    for k, times in samples.items():
        print(f'{k:2} chunks/thread  {np.median(times):8.3f} ms  '
              f'{np.median(samples[1])/np.median(times):.3f}x  bitwise OK')


if __name__ == '__main__':
    main()
