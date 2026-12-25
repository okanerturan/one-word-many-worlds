#!/usr/bin/env python3
"""
Exact 27D Exceptional Jordan Algebra J_3(O) (Albert Algebra, Aut = F_4, Str = E_6)
and the E_6-Invariant Freudenthal-Cartan Cubic N(X) = det_{J_3(O)}(X)!
==================================================================================
Elements X in J_3(O) are 3x3 Hermitian matrices over the Octonions O:
    X = [[a1,   x3,   x2* ],
         [x3*,  a2,   x1  ],
         [x2,   x1*,  a3  ]]
with a1, a2, a3 in F (indices 0, 1, 2) and x1, x2, x3 in O (indices 3..10, 11..18, 19..26).

Jordan product: X o Y = (XY + YX) / 2.
Associative non-degenerate trace form: <X, Y> = Tr(X o Y) = a1*b1 + a2*b2 + a3*b3 + 2(<x1,y1> + <x2,y2> + <x3,y3>).
Exact integer scaled Jordan tensor: T_J = 2 * (X o Y) in Z^{27 x 27 x 27}!
Exact Freudenthal-Cartan cubic:
  N(X) = a1*a2*a3 - a1*|x1|^2 - a2*|x2|^2 - a3*|x3|^2 + 2*Re((x1*x2)*x3)
(Note: Re((x1*x2)*x3) == Re(x1*(x2*x3)) identically by octonion alternativity/associativity of Re!)
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from rsi_discovery.tensors import get_frontier_tensor


def build_albert_algebra_tensors() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build exact int64 tensors for the 27D Albert Algebra J_3(O):
      - T_jordan_2x[i, j, k]: exact int64 tensor for 2 * (X o Y) in Z^{27 x 27 x 27}.
      - T_trace_cubic[i, j, k]: totally symmetric int64 tensor for 2 * Tr((X o Y) o Z).
      - T_cartan[i, j, k]: totally symmetric int64 polarized tensor for 6 * N(X) (Freudenthal-Cartan cubic!).
    Self-verifies Jordan identity (X^2 o Y) o X == X^2 o (Y o X) and E_6 / cubic norm identities!
    """
    T_oct, _ = get_frontier_tensor("octonion")
    conj = np.array([1, -1, -1, -1, -1, -1, -1, -1], dtype=np.int64)

    # Basis indexing of 27D J_3(O):
    #   0: a1, 1: a2, 2: a3
    #   3..10:  x1 (entry (1,2) and conj at (2,1))
    #   11..18: x2 (entry (2,0) and conj at (0,2))
    #   19..26: x3 (entry (0,1) and conj at (1,0))
    # Let's check XY + YX explicitly for:
    #   X = [[a1, x3, x2*], [x3*, a2, x1], [x2, x1*, a3]]
    #   Y = [[b1, y3, y2*], [y3*, b2, y1], [y2, y1*, b3]]
    #
    # Diagonal entries of XY + YX:
    #   (0,0): 2*a1*b1 + (x3*y3* + y3*x3*) + (x2**y2 + y2**x2)
    #        = 2*a1*b1 + 2*<x3, y3> + 2*<x2, y2>
    #   (1,1): 2*a2*b2 + 2*<x3, y3> + 2*<x1, y1>
    #   (2,2): 2*a3*b3 + 2*<x2, y2> + 2*<x1, y1>
    #
    # Off-diagonal entries of XY + YX:
    #   (1,2) -> z1: (a2 + a3)*y1 + (b2 + b3)*x1 + (x3* * y2* + y3* * x2*)
    #   (2,0) -> z2: (a3 + a1)*y2 + (b3 + b1)*x2 + (x1* * y3* + y1* * x3*)
    #   (0,1) -> z3: (a1 + a2)*y3 + (b1 + b2)*x3 + (x2* * y1* + y2* * x1*)
    # Note: (x2* * y1*) = (y1 * x2)*! Let's check (0,1) of XY directly:
    #   (XY)_{0,1} = a1*y3 + x3*b2 + x2* * y1*
    #   (YX)_{0,1} = b1*x3 + y3*a2 + y2* * x1*
    #   Sum = (a1+a2)*y3 + (b1+b2)*x3 + x2**y1* + y2**x1*!
    # Check (1,2) of XY:
    #   (XY)_{1,2} = x3**y2* + a2*y1 + x1*b3
    #   (YX)_{1,2} = y3**x2* + b2*x1 + y1*a3
    #   Sum = (a2+a3)*y1 + (b2+b3)*x1 + x3**y2* + y3**x2*!
    # Check (2,0) of XY:
    #   (XY)_{2,0} = x2*b1 + x1**y3* + a3*y2
    #   (YX)_{2,0} = y2*a1 + y1**x3* + b3*x2
    #   Sum = (a3+a1)*y2 + (b3+b1)*x2 + x1**y3* + y1**x3*!
    # Cyclic symmetry (1 -> 2 -> 3 -> 1) is 100% manifest!

    T = np.zeros((27, 27, 27), dtype=np.int64)
    # 1. Diagonals
    for d in range(3):
        T[d, d, d] += 2
    # <x_m, y_m> contributes 2 to the two diagonals != m-1
    # x1 (3..10) -> diagonals 1, 2
    # x2 (11..18) -> diagonals 2, 0
    # x3 (19..26) -> diagonals 0, 1
    off_blocks = [(0, 3, (1, 2)), (1, 11, (2, 0)), (2, 19, (0, 1))]
    for _, base, (dA, dB) in off_blocks:
        for t in range(8):
            T[base + t, base + t, dA] += 2
            T[base + t, base + t, dB] += 2
            # (a_dA + a_dB)*y_m + (b_dA + b_dB)*x_m
            T[dA, base + t, base + t] += 1
            T[dB, base + t, base + t] += 1
            T[base + t, dA, base + t] += 1
            T[base + t, dB, base + t] += 1

    # Cyclic octonion cross terms:
    # z1 (base=3)  gets x3* * y2* + y3* * x2*  (bases 19, 11)
    # z2 (base=11) gets x1* * y3* + y1* * x3*  (bases 3, 19)
    # z3 (base=19) gets x2* * y1* + y2* * x1*  (bases 11, 3)
    cyc = [(3, 19, 11), (11, 3, 19), (19, 11, 3)]
    for b_out, b_left, b_right in cyc:
        for i in range(8):
            for j in range(8):
                for k in range(8):
                    c = int(T_oct[i, j, k])
                    if c != 0:
                        val = c * int(conj[i]) * int(conj[j])
                        # x_left* * y_right*
                        T[b_left + i, b_right + j, b_out + k] += val
                        # y_left* * x_right*
                        T[b_right + j, b_left + i, b_out + k] += val

    # Trace form metric M_tr = diag(1, 1, 1, 2, ..., 2)
    M_tr = np.array([1, 1, 1] + [2] * 24, dtype=np.int64)
    T_trace = np.einsum("ijk,k->ijk", T, M_tr)

    # Check total symmetry of T_trace
    assert np.array_equal(T_trace, T_trace.transpose(1, 0, 2)), "T_trace not symmetric in (0,1)"
    assert np.array_equal(T_trace, T_trace.transpose(0, 2, 1)), "T_trace not symmetric in (1,2)"

    # Verify Jordan identity: ((X o X) o Y) o X == (X o X) o (Y o X) on random integer vectors!
    rng = np.random.default_rng(42)
    for _ in range(5):
        X = rng.integers(-3, 4, size=27, dtype=np.int64)
        Y = rng.integers(-3, 4, size=27, dtype=np.int64)
        # Note T computes 2*(X o Y)
        X2 = np.einsum("i,j,ijk->k", X, X, T)        # 2 X^2
        YX = np.einsum("i,j,ijk->k", Y, X, T)        # 2 (Y o X)
        lhs = np.einsum("i,j,ijk->k", np.einsum("i,j,ijk->k", X2, Y, T), X, T)  # 8 ((X^2 o Y) o X)
        rhs = np.einsum("i,j,ijk->k", X2, YX, T)                                 # 8 (X^2 o (Y o X))
        assert np.array_equal(lhs, rhs), "Jordan identity FAILED!"

    # Build exact polarized Freudenthal-Cartan cubic 6 * N(X):
    #   N(X) = a1*a2*a3 - a1*|x1|^2 - a2*|x2|^2 - a3*|x3|^2 + 2*Re(x1*(x2*x3))
    # Wait: check sign of Re(x1*(x2*x3)) vs T_trace!
    # For X = Y = Z, Tr(X^3) = a1^3 + a2^3 + a3^3 + 3*(a2+a3)|x1|^2 + 3*(a3+a1)|x2|^2 + 3*(a1+a2)|x3|^2 + 6*Re((x3**x2*)*x1*)
    # Wait: let's compute the cubic identity directly:
    #   X^3 - Tr(X) X^2 + S(X) X - N(X) I == 0!
    # Therefore: 6 * N(X) = Tr(X)^3 - 3*Tr(X)*Tr(X^2) + 2*Tr(X^3)!
    # Polarizing Tr(X)^3, Tr(X)*Tr(X^2), and Tr(X^3) gives EXACT polarized 6*N(X) automatically!!
    # Let's verify that!
    #   Tr(X) = a1 + a2 + a3  -> vector tr_v = [1, 1, 1, 0, ..., 0]
    #   Tr(X o Y) = X^T diag(M_tr) Y  -> bilinear form G = diag(M_tr)
    #   2 * Tr((X o Y) o Z) = T_trace[i,j,k] X_i Y_j Z_k  -> Tr(X^3) = (1/2) T_trace(X,X,X)
    # So: 6 * N(X) = (tr_v . X)^3 - 3 * (tr_v . X) * (X^T G X) + T_trace(X, X, X)!!
    # Polarized totally symmetrically in (i, j, k):
    #   T_cartan[i,j,k] = tr_v[i]*tr_v[j]*tr_v[k]
    #                     - (tr_v[i]*G[j,k] + tr_v[j]*G[i,k] + tr_v[k]*G[i,j])
    #                     + T_trace[i,j,k]  !!
    tr_v = np.zeros(27, dtype=np.int64)
    tr_v[:3] = 1
    G = np.diag(M_tr)
    T_cartan = (
        np.einsum("i,j,k->ijk", tr_v, tr_v, tr_v)
        - np.einsum("i,jk->ijk", tr_v, G)
        - np.einsum("j,ik->ijk", tr_v, G)
        - np.einsum("k,ij->ijk", tr_v, G)
        + T_trace
    )
    assert np.array_equal(T_cartan, T_cartan.transpose(1, 0, 2))
    assert np.array_equal(T_cartan, T_cartan.transpose(0, 2, 1))

    # Verify Cayley-Hamilton / cubic norm identity for J_3(O):
    # For X = diag(a1, a2, a3) + off-diags, check N(X) = a1*a2*a3 - a1*|x1|^2 - a2*|x2|^2 - a3*|x3|^2 + 2*Re(x1*x2*x3)
    for _ in range(5):
        X = rng.integers(-3, 4, size=27, dtype=np.int64)
        n6_from_T = int(np.einsum("i,j,k,ijk->", X, X, X, T_cartan))
        a1, a2, a3 = int(X[0]), int(X[1]), int(X[2])
        x1, x2, x3 = X[3:11], X[11:19], X[19:27]
        # Note: in our basis, off-diag product in (0,0) of X^3 is Re(x3 * (x1 * x2)) = Re((x3*x1)*x2)
        # Wait: let's check sign with X = [[0, x3, x2*], [x3*, 0, x1], [x2, x1*, 0]]:
        # (X^2)_{0,1} = x2* * x1*, so Re((X^2)_{0,1} * x3*) = Re((x2* * x1*) * x3*) = Re((x3 * (x1 * x2))*) = Re(x3 * x1 * x2)!
        x1x2 = np.einsum("i,j,ijk->k", x1, x2, T_oct)
        re_x3x1x2 = int(np.einsum("i,j,ij->", x3, x1x2, T_oct[:, :, 0]))
        n6_direct = 6 * (
            a1 * a2 * a3
            - a1 * int(np.dot(x1, x1))
            - a2 * int(np.dot(x2, x2))
            - a3 * int(np.dot(x3, x3))
            + 2 * re_x3x1x2
        )
        assert n6_from_T == n6_direct, f"Cartan cubic mismatch: {n6_from_T} vs {n6_direct}"

    return T, T_trace, T_cartan


if __name__ == "__main__":
    T, T_tr, T_c = build_albert_algebra_tensors()
    print(f"27D Albert Algebra J_3(O) VERIFIED! (Jordan identity + E_6 Freudenthal-Cartan cubic exact!)")
    print(f"  T_jordan nnz = {int(np.count_nonzero(T))} / {27**3}")
    print(f"  T_trace  nnz = {int(np.count_nonzero(T_tr))} / {27**3}")
    print(f"  T_cartan nnz = {int(np.count_nonzero(T_c))} / {27**3}")
