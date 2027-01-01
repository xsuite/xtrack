# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2021.                 #
# ######################################### #

import numpy as np
from scipy.constants import c as clight
from scipy.linalg import block_diag, solve_discrete_lyapunov

import xtrack as xt
from xtrack.twiss.radiation import _get_equilibrium_emittance_full


def test_full_equilibrium_covariance():
    # The columns of W_d are normalized in pairs, but W_d is not symplectic.
    # We know the normalized coordinates without diagonalizing the map.
    W_d = np.diag([2., 0.5, 0.25, 4., 1., 1.])
    W_d[0, 5] = 0.2
    W_inv = np.linalg.inv(W_d)
    rotations = block_diag(*[r * xt.linear_normal_form.Rot2D(mu)
                             for r, mu in [(0.97, 0.7), (0.93, 1.2), (0.89, 0.3)]])
    M = W_d @ rotations @ W_inv
    R = np.array([np.eye(6), np.eye(6), np.eye(6), M])
    R[1, 0, 5] = 0.4
    R[1, 2, 1] = 0.1
    R[2, 2, 5] = -0.2
    R[2, 0, 3] = 0.3

    # Two sources separated by a non-radiating element. Nonzero mechanical
    # momenta in both planes excite all three momentum cross terms.
    tw = xt.TwissTable(dict(
        name=np.array(['a', 'b', 'c', '_end_point']),
        particle_on_co=xt.Particles(p0c=5e9, mass0=xt.ELECTRON_MASS_EV),
        length=np.array([1., 0.5, 2., 0.]),
        radiation_flag=np.array([1, 0, 1, 0]),
        angle=np.array([0.02, 0., -0.04, 0.]),
        rot_s_rad=np.zeros(4), x=np.zeros(4), y=np.zeros(4),
        px=np.zeros(4), py=np.zeros(4),
        kin_px=np.array([0.01, 0.02, -0.03, 0.01]),
        kin_py=np.array([-0.02, 0.01, 0.04, -0.02]),
        delta=np.array([0.03, 0.01, -0.02, 0.03]),
        ptau=np.array([0.03, 0.01, -0.02, 0.03]),
    ), col_names=['name'])
    res = _get_equilibrium_emittance_full(tw, R, radiation_method='full')

    # For an independent reference, propagate local covariances forward through
    # each element and solve the real, discrete Lyapunov equation.
    q_ds = res['n_dot_delta_kick_sq_ave'] * res['dl_radiation'] / clight
    assert q_ds[0] > 0 and q_ds[1] == 0 and q_ds[2] > 0

    def local_kick(i):
        g = np.array([0., tw.kin_px[i] / (1 + tw.delta[i]),
                      0., tw.kin_py[i] / (1 + tw.delta[i]), 0., 1.])
        return np.outer(g, g)

    def propagate(Sigma):
        result = [Sigma]
        for i, variance in enumerate(q_ds):
            A = R[i+1] @ np.linalg.inv(R[i])
            # Half the variance is applied before transport and half after.
            Q_in = 0.5 * variance * local_kick(i)
            Q_out = 0.5 * variance * local_kick(i+1)
            result.append(A @ (result[-1] + Q_in) @ A.T + Q_out)
        return np.array(result)

    D_end = propagate(np.zeros((6, 6)))[-1]
    Sigma0 = solve_discrete_lyapunov(M, D_end)
    Sigma = res['eq_beam_covariance_matrix'].Sigma
    # The maps are well conditioned. Allow round-off in the two solves.
    atol = 1e-14 * np.max(np.abs(Sigma0))
    np.testing.assert_allclose(Sigma, propagate(Sigma0), rtol=1e-12, atol=atol)
    np.testing.assert_allclose(Sigma[-1], Sigma[0], rtol=1e-12, atol=atol)
    actions = np.diag(W_inv @ Sigma0 @ W_inv.T).reshape(3, 2).mean(axis=1)
    np.testing.assert_allclose(
        [res['eq_gemitt_x'], res['eq_gemitt_y'], res['eq_gemitt_zeta']],
        actions, rtol=1e-12, atol=0)
