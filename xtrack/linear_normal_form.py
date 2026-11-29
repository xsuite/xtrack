# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2021.                 #
# ######################################### #

import numpy as np
from warnings import warn

from .general import _print, DEPRECATION_INFO_PREP_1_0


def healy_symplectify(M):
    # https://accelconf.web.cern.ch/e06/PAPERS/WEPCH152.PDF
    #_print("Symplectifying linear One-Turn-Map...")

    #_print("Before symplectifying: det(M) = {}".format(np.linalg.det(M)))
    I = np.identity(6)

    S = np.array(
        [
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, -1.0, 0.0],
        ]
    )

    V = np.matmul(S, np.matmul(I - M, np.linalg.inv(I + M)))
    W = (V + V.T) / 2
    if np.linalg.det(I - np.matmul(S, W)) != 0:
        M_new = np.matmul(I + np.matmul(S, W),
                          np.linalg.inv(I - np.matmul(S, W)))
    else:
        _print("WARNING: det(I - SW) = 0!")
        V_else = np.matmul(S, np.matmul(I + M, np.linalg.inv(I - M)))
        W_else = (V_else + V_else.T) / 2
        M_new = -np.matmul(
            I + np.matmul(S, W_else), np.linalg.det(I - np.matmul(S, W_else))
        )

    #_print("After symplectifying: det(M) = {}".format(np.linalg.det(M_new)))
    return M_new

S = np.array([[0., 1., 0., 0., 0., 0.],
              [-1., 0., 0., 0., 0., 0.],
              [ 0., 0., 0., 1., 0., 0.],
              [ 0., 0.,-1., 0., 0., 0.],
              [ 0., 0., 0., 0., 0., 1.],
              [ 0., 0., 0., 0.,-1., 0.]])

######################################################
### Implement Normalization of fully coupled motion ##
######################################################

def Rot2D(phi):
    return np.array([[ np.cos(phi), np.sin(phi)],
                     [-np.sin(phi), np.cos(phi)]])

def get_linear_normal_form(M, symplectify=False, only_4d_block=False,
                        responsiveness_tol=None,
                        stability_tol=None):

    '''
    Compute the linear normal form of a 6x6 matrix M in the form:

    M = W x Rot x W^-1

    where Rot is a block diagonal matrix with 2x2 rotations.

    Parameters
    ----------
    M : np.ndarray
        6x6 matrix
    symplectify : bool
        If True, symplectify the matrix before computing the normal form
    only_4d_block : bool
        If True, only use the 4x4 block of M to compute the normal form
    responsiveness_tol : float
        Tolerance for the responsiveness of the matrix M
    stability_tol : float
        Tolerance for the stability of the matrix M

    Returns
    -------
    W : np.ndarray
        6x6 matrix
    invW : np.ndarray
        6x6 matrix
    Rot : np.ndarray
        6x6 matrix
    eigenvalues : np.ndarray
        3x1 vector

    Notes
    -----
    After identifying the longitudinal mode, the transverse mode with the
    larger signed vertical symplectic contribution, divided by its total
    symplectic norm, is labelled vertical. This assignment is independent of
    eigenvector normalization and of symplectic coordinate changes within
    each transverse plane. It is a local polarization convention, not mode
    continuation: labels can exchange when the polarizations cross. Equal
    vertical contributions do not define a unique transverse ordering.
    '''

    if only_4d_block:
        M = M.copy()
        M[4:, :] = 0
        M[:, 4:] = 0
        muz_dummy = np.pi/10
        M[4:, 4:] = np.array([[np.cos(muz_dummy), np.sin(muz_dummy)],
                              [-np.sin(muz_dummy), np.cos(muz_dummy)]])

    if responsiveness_tol is not None:
        _assert_matrix_responsiveness(M, responsiveness_tol)

    if symplectify:
        M = healy_symplectify(M)

    if stability_tol is not None:
        _assert_matrix_determinant_within_tol(M, stability_tol)

    # Diagonalize M
    w0, v0 = np.linalg.eig(M)

    if stability_tol is not None:
        _assert_matrix_stability(w0, stability_tol)



    modes = sort_modes(v0, w0)
    W = _build_w_matrix_from_eigenvectors(
        v0, modes, only_4d_block=only_4d_block)
    #invW = np.matmul(np.matmul(S.T, W.T), S)
    invW = np.linalg.inv(W)

    ##################################################
    #### Get tunes and rotation matrix in the normalized coordinates ####

    mu1 = np.log(w0[modes[0]]).imag
    mu2 = np.log(w0[modes[1]]).imag
    mu3 = np.log(w0[modes[2]]).imag

    #q1 = mu1/(2.*np.pi)
    #q2 = mu2/(2.*np.pi)
    #q3 = mu3/(2.*np.pi)

    R = np.zeros_like(W)
    R[0:2,0:2] = Rot2D(mu1)
    R[2:4,2:4] = Rot2D(mu2)
    R[4:6,4:6] = Rot2D(mu3)
    ##################################################

    eigenvalues = w0[modes]

    return W, invW, R, eigenvalues


def compute_linear_normal_form(*args, **kwargs):
    warn(
        '`compute_linear_normal_form()` is deprecated and will be removed in '
        'future versions. Please use `get_linear_normal_form()` instead.'
        + DEPRECATION_INFO_PREP_1_0,
        FutureWarning,
    )
    return get_linear_normal_form(*args, **kwargs)


def _build_w_matrix_from_eigenvectors(v0, modes, only_4d_block=False):
    """
    Build a real normalized W matrix from sorted complex eigenvectors.
    """
    v0 = v0.copy()

    ##################################################
    #### Rotate eigenvectors to the Courant-Snyder parameterization ####
    for mode, row in zip(modes, (0, 2, 4)):
        phase = np.log(v0[row, mode]).imag
        v0[:, mode] *= np.exp(-1.j * phase)

    ##################################################
    #### Construct W #################################

    columns = []
    for ii, mode in enumerate(modes):
        avec = v0[:, mode].real
        bvec = v0[:, mode].imag
        n_inv_sq = np.matmul(np.matmul(avec, S), bvec)

        if only_4d_block and ii == 2:
            n_inv_sq = 1.0 # Just to avoid errors

        if not n_inv_sq > 0:
            raise ValueError(f'Invalid n{ii + 1}')

        norm = 1. / np.sqrt(n_inv_sq)
        columns.extend([avec * norm, bvec * norm])

    W = np.array(columns).T
    W[abs(W) < 1.e-14] = 0. # Set very small numbers to zero.
    return W


def _assert_matrix_responsiveness(M,
                responsiveness_tol, only_4d=False):
    n_check = 4 if only_4d else 6
    for ii in range(n_check):
        mask_non_zero = np.abs(M[:, ii]) > responsiveness_tol
        mask_non_zero[ii] = False
        if np.sum(mask_non_zero)<1:
            raise ValueError(
                'Invalid one-turn map: No coordinates respond to variations of '
                + 'x px y py zeta delta'.split()[ii])


def _assert_matrix_determinant_within_tol(M, tol=1e-15):
    if np.abs(np.linalg.det(M)-1) > tol:
        raise ValueError(
            f'The determinant of M is out of tolerance. det={np.linalg.det(M)}')

def _assert_matrix_stability(eigenvals, tol=1e-3):
    if np.any(np.abs(eigenvals) > 1. + tol):
        raise ValueError('One-turn matrix is unstable. '
                         f'Magnitudes of eigenvalues are:\n{repr(np.abs(eigenvals))}')


def sort_modes(v0, w0):

    a0 = np.real(v0)
    b0 = np.imag(v0)

    index_list = [0,5,1,2,3,4] # we mix them up to check the algorithm

    ##### Sort modes in pairs of conjugate modes #####
    conj_modes = np.zeros([3,2], dtype=np.int64)
    for j in [0,1]:
        conj_modes[j,0] = index_list[0]
        del index_list[0]

        min_index = 0
        min_diff = abs(np.imag(w0[conj_modes[j,0]] + w0[index_list[min_index]]))
        for i in range(1,len(index_list)):
            diff = abs(np.imag(w0[conj_modes[j,0]] + w0[index_list[i]]))
            if min_diff > diff:
                min_diff = diff
                min_index = i

        conj_modes[j,1] = index_list[min_index]
        del index_list[min_index]

    conj_modes[2,0] = index_list[0]
    conj_modes[2,1] = index_list[1]

    ##################################################
    #### Select mode from pairs with positive (real @ S @ imag) #####

    modes = np.empty(3, dtype=np.int64)
    for ii,ind in enumerate(conj_modes):
        if np.matmul(np.matmul(a0[:,ind[0]], S), b0[:,ind[0]]) > 0:
            modes[ii] = ind[0]
        else:
            modes[ii] = ind[1]

    ##################################################
    #### Sort modes such that (1,2,3) is close to (x,y,zeta) ####
    # Identify the longitudinal mode
    for i in [0,1]:
        if abs(v0[:,modes[2]])[5] < abs(v0[:,modes[i]])[5]:
            modes[2], modes[i] = modes[i], modes[2]

    # Identify the vertical mode by its normalized symplectic contribution in
    # (y, py). Raw |y| depends on the Euclidean normalization of the eigenvectors
    # and can select the horizontal-like mode, e.g. at a small-beta waist.
    a = a0[:, modes[:2]]
    b = b0[:, modes[:2]]
    norms = np.sum(a * (S @ b), axis=0)
    vertical = a[2, :] * b[3, :] - a[3, :] * b[2, :]
    # Compare vertical / norms using the positive signatures selected above.
    if vertical[1] * norms[0] < vertical[0] * norms[1]:
        modes[0], modes[1] = modes[1], modes[0]

    return modes
