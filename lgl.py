"""Legendre-Gauss-Lobatto pseudospectral method utilities for CasADi."""

import numpy as np


def lgl_nodes_weights(N):
    """Compute LGL nodes and weights for N points (including endpoints -1, 1).

    Args:
        N: Number of collocation points (>= 2).

    Returns:
        tau: LGL nodes in [-1, 1], shape (N,)
        w:   Quadrature weights, shape (N,)
    """
    if N == 2:
        return np.array([-1.0, 1.0]), np.array([1.0, 1.0])

    n = N - 1  # polynomial degree
    # Initial guess: Chebyshev-Gauss-Lobatto points
    tau = -np.cos(np.pi * np.arange(N) / n)

    # Newton iteration on P'_n(x)
    P = np.zeros((N, N))
    for _ in range(100):
        P[:, 0] = 1.0
        P[:, 1] = tau
        for k in range(2, N):
            P[:, k] = ((2 * k - 1) * tau * P[:, k - 1] - (k - 1) * P[:, k - 2]) / k

        # LGL nodes satisfy (1 - x^2) * P'_n(x) = 0
        # Use: P'_n(x) = n * (P_{n-1}(x) - x * P_n(x)) / (1 - x^2)
        # Newton update for: f(x) = (1-x^2)*P'_n = n*(P_{n-1} - x*P_n)
        # f(x)  = n * (P_{n-1} - x * P_n)
        # f'(x) = n * (P'_{n-1} - P_n - x * P'_n)
        #       = n * (-n * P_n)  [simplifies at LGL nodes]  -> actually use direct form
        num = tau * P[:, n] - P[:, n - 1]
        den = (n + 1) * P[:, n]
        dtau = num / den
        tau -= dtau
        if np.max(np.abs(dtau)) < 1e-15:
            break

    # Weights
    P_n = P[:, n]
    w = 2.0 / (n * (n + 1) * P_n**2)

    return tau, w


def differentiation_matrix(tau):
    """Compute the LGL differentiation matrix.

    Args:
        tau: LGL nodes, shape (N,)

    Returns:
        D: Differentiation matrix, shape (N, N)
    """
    N = len(tau)
    n = N - 1
    D = np.zeros((N, N))

    # Compute Legendre polynomial values at nodes
    P = np.zeros(N)
    Pmat = np.zeros((N, N))
    Pmat[:, 0] = 1.0
    if N > 1:
        Pmat[:, 1] = tau
    for k in range(2, N):
        Pmat[:, k] = ((2 * k - 1) * tau * Pmat[:, k - 1] - (k - 1) * Pmat[:, k - 2]) / k
    P = Pmat[:, n]

    for i in range(N):
        for j in range(N):
            if i != j:
                D[i, j] = P[i] / (P[j] * (tau[i] - tau[j]))
            elif i == 0 and j == 0:
                D[i, j] = -n * (n + 1) / 4.0
            elif i == n and j == n:
                D[i, j] = n * (n + 1) / 4.0
            else:
                D[i, j] = 0.0

    return D
