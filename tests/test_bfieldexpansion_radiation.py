# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

import numpy as np
import pytest
import xobjects as xo
import xtrack as xt
from xobjects.test_helpers import fix_random_seed
import xobjects
xobjects.settings.allow_kernel_compilation = True

p0c = 5e9

def _make_particles(n_particles):
    return xt.Particles(
        p0c=p0c,
        mass0=xt.ELECTRON_MASS_EV,
        x=np.linspace(-1e-3, 1e-3, n_particles),
        px=np.linspace(-1e-4, 1e-4, n_particles),
        y=np.linspace(1e-3, -1e-3, n_particles),
        py=np.linspace(-1e-4, 1e-4, n_particles),
        delta=0.0,
        zeta=0.0,
    )

def _energy_loss_vs_no_radiation(element, radiation_flag, n_particles):
    with_radiation = _make_particles(n_particles)
    without_radiation = _make_particles(n_particles)

    if radiation_flag in (2, 3):
        with_radiation._init_random_number_generator()

    element.radiation_flag = radiation_flag
    element.track(with_radiation)

    element.radiation_flag = 0
    element.track(without_radiation)

    active = (with_radiation.state > 0) & (without_radiation.state > 0)
    assert np.count_nonzero(active) > 0.99 * n_particles

    delta_ptau = (with_radiation.ptau - without_radiation.ptau)[active]
    return np.mean(delta_ptau) * p0c


@pytest.mark.parametrize('radiation_flag, n_particles, rtol', [
    (1, 1000, 2e-2),
    (2, 5000, 5e-2),
    (3, 5000, 5e-2),
])
@fix_random_seed(12345)
def test_bfieldexpansion_radiation_matches_bend(radiation_flag, n_particles, rtol):
    length = 1
    h = 0.2
    k0 = 0.1

    bend = xt.Bend(
        length = length,
        angle = h*length,
        k0 = k0,
        k0_from_h = False,
    )
    bfe = xt.BFieldExpansion(
        length = length,
        h = h*length,
        k0 = k0,
        num_integration_steps = 200,
    )

    loss_bend = _energy_loss_vs_no_radiation(bend, radiation_flag, n_particles)
    loss_bfe = _energy_loss_vs_no_radiation(bfe, radiation_flag, n_particles)

    assert loss_bend > 0
    xo.assert_allclose(loss_bfe, loss_bend, rtol=rtol, atol=0)
