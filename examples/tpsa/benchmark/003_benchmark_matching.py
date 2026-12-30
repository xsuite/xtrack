"""Isolate the costs of TPSA matching and multi-element monitoring.

Run e.g.:
    python 003_benchmark_matching.py --knobs 2 20 100 --orders 2 3 5
    python 003_benchmark_matching.py --knobs 20 --orders 2 --output matching.json

No MAD-NG process is needed. Timings include the Python/native transitions,
but exclude initial tracker compilation through the warmup runs. Recording
timings include monitor preparation/allocation or reset, respectively; their
difference from the no-monitor case is the incremental cost of recording.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import xtrack as xt

from benchmarking import stats, timings_ms, split_timings_ms
from xtrack.tpsa.knobs import KnobParameters
from xtrack.tpsa.match_action import ActionTpsaTrack


QUANTITIES = ("betx", "bety", "alfx", "dx", "mux")


def make_line(n_knobs, min_cells, n_observations):
    """Stable FODO ring, with independently varied quadrupole strengths."""
    n_cells = max(min_cells, (n_knobs + 1) // 2)
    env = xt.Environment()
    names = [f"k{i}" for i in range(n_knobs)]
    for name in names:
        env[name] = 0.28
    components = []
    for i in range(n_cells):
        kf = names[(2 * i) % n_knobs]
        kd = names[(2 * i + 1) % n_knobs]
        components.extend([
            env.new(f"qf{i}", xt.Quadrupole, length=0.5, k1=kf),
            env.new(f"da{i}", xt.Drift, length=1.0),
            env.new(f"qd{i}", xt.Quadrupole, length=0.5, k1=f"-{kd}"),
            env.new(f"db{i}", xt.Drift, length=1.0),
        ])
    components.append(env.new("end", xt.Marker))
    line = env.new_line(components=components)
    line.particle_ref = xt.Particles(p0c=7e12, mass0=xt.PROTON_MASS_EV)
    line.build_tracker()
    indices = np.unique(np.linspace(0, n_cells - 1,
                                    min(n_cells, n_observations), dtype=int))
    return line, names, [f"db{i}" for i in indices]


def bench_case(n_knobs, order, args):
    line, names, obs = make_line(n_knobs, args.cells, args.observations)
    tw = line.twiss(method="4d")
    targets = [xt.Target(qty, at=loc, value=float(tw[qty, loc]))
               for loc in [*obs, "end"] for qty in QUANTITIES]
    kwargs = dict(init=tw, start="qf0", end="end")
    action = ActionTpsaTrack(line, names, targets, tw_kwargs=kwargs,
                             truncation_order=order)
    action.prepare()
    values = [float(line[name]) for name in names]
    result = dict(n_knobs=n_knobs, order=order, n_elements=len(line.element_names),
                  n_observations=len(obs), timings={})

    def measure(name, call):
        result["timings"][name] = stats(timings_ms(
            call, reps=args.reps, warmup=args.warmup))

    def measure_track(name, call):
        reset, track = split_timings_ms(
            lambda: action._reset_seed_map(True), call,
            reps=args.reps, warmup=args.warmup)
        result["timings"][f"{name}_reset"] = stats(reset)
        result["timings"][name] = stats(track)

    measure("seed_new", lambda: action._seed_map(True))
    measure("seed_reset", lambda: action._reset_seed_map(True))
    request = action._monitor_request(action._descriptor)

    for affine in (False, True):
        knobs = KnobParameters(line, action._descriptor, affine=affine)
        other_values = [v + 1e-6 for v in values]
        # Include both state transitions; use different values rather than
        # benchmarking a no-op assignment of unchanged knobs.
        def switch():
            knobs.apply(other_values)
            knobs.apply_doubles(values)
        try:
            measure("knob_switch_affine" if affine else "knob_switch_exact", switch)
        finally:
            knobs.teardown()

    action._knobs.apply(values)
    try:
        def track(m, **monitor_kwargs):
            return line.track(m, ele_start="qf0", ele_stop="end", **monitor_kwargs)

        measure_track("track_no_monitor", track)
        measure_track("track_full_fresh",
                      lambda m: track(m, multi_element_monitor_at=obs))
        full = line.record_multi_element_last_track
        measure_track("track_full_reused",
                      lambda m: track(m, multi_element_monitor_at=full))

        measure_track("track_selected_fresh",
                      lambda m: track(m, multi_element_monitor_at=obs,
                                      monitor_monomials=request))
        selected = line.record_multi_element_last_track
        measure_track("track_selected_reused",
                      lambda m: track(m, multi_element_monitor_at=selected))

        def extract(monitor):
            for loc in obs:
                optics = monitor.optics_at(loc, quantities=QUANTITIES)
                optics.to_dict()
                optics.gradients()

        # The two recording modes must produce the same optical data.
        for loc in obs:
            a = full.optics_at(loc, quantities=QUANTITIES)
            b = selected.optics_at(loc, quantities=QUANTITIES)
            for qty in QUANTITIES:
                np.testing.assert_allclose(getattr(a, qty), getattr(b, qty),
                                           rtol=1e-13, atol=1e-13)
                np.testing.assert_allclose(a.gradient(qty), b.gradient(qty),
                                           rtol=1e-13, atol=1e-13)
        measure("extract_full", lambda: extract(full))
        measure("extract_selected", lambda: extract(selected))
        result["full_recorded_series"] = 6 * len(obs)
        result["selected_coefficients_per_location"] = len(selected.recorded_monomials)
    finally:
        action._knobs.apply_doubles(values)
        action.teardown()

    for affine in (False, True):
        action = ActionTpsaTrack(line, names, targets, tw_kwargs=kwargs,
                                 truncation_order=order, affine=affine)
        action.prepare()
        suffix = "affine" if affine else "exact"
        def value():
            action.set_build_parametric(False)
            action.run()

        def value_and_jacobian():
            action.set_build_parametric(True)
            action.run()
            action.acquire_jacobian()

        try:
            measure(f"match_value_{suffix}", value)
            measure(f"match_value_jacobian_{suffix}", value_and_jacobian)
            measure(f"match_extract_jacobian_{suffix}", action.acquire_jacobian)
        finally:
            action.teardown()

    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--knobs", nargs="+", type=int, default=[2, 20])
    parser.add_argument("--orders", nargs="+", type=int, default=[2])
    parser.add_argument("--cells", type=int, default=8)
    parser.add_argument("--observations", type=int, default=8)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (min(args.knobs) < 1 or min(args.orders) < 2 or args.cells < 1
            or args.observations < 1 or args.reps < 2 or args.warmup < 1):
        parser.error("need positive knob/observation/cell counts, orders >= 2, "
                     "at least two repetitions and one warmup")
    results = []
    for order in args.orders:
        for n_knobs in args.knobs:
            row = bench_case(n_knobs, order, args)
            results.append(row)
            print(f"\n{n_knobs} knobs, order {order}, {row['n_elements']} elements, "
                  f"{row['n_observations']} observations")
            print(f"{'stage':<36}{'mean (ms)':>14}{'sem (ms)':>14}")
            for name, timing in row["timings"].items():
                print(f"{name:<36}{timing['mean']:>14.4f}{timing['sem']:>14.4f}")
            print(f"Full series: {row['full_recorded_series']}; "
                  f"selected coefficients per location: "
                  f"{row['selected_coefficients_per_location']}")
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
