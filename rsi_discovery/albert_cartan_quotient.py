#!/usr/bin/env python3
"""
G_192 <= F_4 <= E_6 Exact Symmetry Quotient & Symmetric Waring / Bilinear Rank Hunter
for:
  1. The 27-variable E_6-Invariant Freudenthal-Cartan Cubic N(X) = det_{J_3(O)}(X)
  2. The 27D Exceptional Jordan Algebra J_3(O) (Albert Algebra) multiplication tensor Tr(X^3)!

Wait: recall for ANY totally symmetric cubic tensor T in S^3(F^{27}), a symmetric Waring
decomposition:
    T(X, X, X) = sum_{r=1}^W  (l_r . X)^3     (over C, absorb c_r into l_r; over R, c_r = +/-1)
IMMEDIATELY yields a bilinear multiplication algorithm of rank <= W (by polarizing in X, Y, Z)!
And the group G_192 = ((Z_2)^3 x (Z_2)^2) |x S_3 <= F_4 <= E_6 has ORDER 192 of 100% PURE
INTEGER MONOMIAL MATRICES in GL_27(Z), collapsing all 3,654 symmetric cubic monomials
(19,683 tensor entries!) to ONLY ~20-40 invariant equations!
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import least_squares

from rsi_discovery.albert_algebra import build_albert_algebra_tensors

DISC_DIR = Path(__file__).resolve().parent / "discoveries"


def build_G192_albert() -> List[np.ndarray]:
    """
    Generate the exact order-192 pure-integer monomial subgroup G_192 <= F_4 <= E_6 acting on J_3(O):
      - G_8 = (Z_2)^3 <= G_2: Fano octonion sign automorphisms acting identically on x1, x2, x3
      - V_4 = (Z_2)^2 <= Spin(8): sign flips (-x1, -x2, +x3) and (-x1, +x2, -x3)
      - S_3 <= F_4: permutations of the 3 diagonal entries (a1, a2, a3) and 3 octonion blocks (x1, x2, x3),
        with octonion conjugation on odd permutations (transpositions)!
    Wait: check transposition (1 <-> 2):
      X = [[a1, x3, x2*], [x3*, a2, x1], [x2, x1*, a3]]
      Conjugating X by permutation matrix P_{01} (swapping rows/cols 0 and 1):
        (P X P)_{0,0} = a2, (P X P)_{1,1} = a1, (P X P)_{2,2} = a3
        (P X P)_{0,1} = x3*, (P X P)_{1,2} = x2*, (P X P)_{2,0} = x1*!
      WAIT A SECOND! That sends:
        (a1, a2, a3) -> (a2, a1, a3)
        (x1, x2, x3) -> (x2*, x1*, x3*)!!
      Let's check Re(x1' x2' x3') = Re(x2* x1* x3*) = Re((x3 x1 x2)*) = Re(x3 x1 x2) = Re(x1 x2 x3)!!
      100% EXACT AUTOMORPHISM OF BOTH J_3(O) AND N(X)!!
    """
    conj = np.array([1, -1, -1, -1, -1, -1, -1, -1], dtype=np.int64)
    # G_8 generators on O (indices 0..7)
    g8_1 = np.array([1, 1, 1, 1, -1, -1, -1, -1], dtype=np.int64)
    g8_2 = np.array([1, 1, -1, -1, 1, 1, -1, -1], dtype=np.int64)
    g8_3 = np.array([1, -1, 1, -1, 1, -1, 1, -1], dtype=np.int64)

    def make_diag_27(s_oct: np.ndarray, b_signs: Tuple[int, int, int]) -> np.ndarray:
        d = np.ones(27, dtype=np.int64)
        d[3:11] = b_signs[0] * s_oct
        d[11:19] = b_signs[1] * s_oct
        d[19:27] = b_signs[2] * s_oct
        return np.diag(d)

    # Cyclic shift (0 -> 1 -> 2 -> 0): (a1,a2,a3) -> (a2,a3,a1), (x1,x2,x3) -> (x2,x3,x1)
    P_cyc = np.zeros((27, 27), dtype=np.int64)
    P_cyc[0, 1] = P_cyc[1, 2] = P_cyc[2, 0] = 1
    for t in range(8):
        P_cyc[3 + t, 11 + t] = 1
        P_cyc[11 + t, 19 + t] = 1
        P_cyc[19 + t, 3 + t] = 1

    # Transposition (0 <-> 1): (a1,a2,a3) -> (a2,a1,a3), (x1,x2,x3) -> (x2*, x1*, x3*)
    P_swap = np.zeros((27, 27), dtype=np.int64)
    P_swap[0, 1] = P_swap[1, 0] = P_swap[2, 2] = 1
    for t in range(8):
        P_swap[3 + t, 11 + t] = conj[t]
        P_swap[11 + t, 3 + t] = conj[t]
        P_swap[19 + t, 19 + t] = conj[t]

    gens = [
        make_diag_27(g8_1, (1, 1, 1)),
        make_diag_27(g8_2, (1, 1, 1)),
        make_diag_27(g8_3, (1, 1, 1)),
        make_diag_27(np.ones(8, dtype=np.int64), (-1, -1, 1)),
        make_diag_27(np.ones(8, dtype=np.int64), (-1, 1, -1)),
        P_cyc,
        P_swap,
    ]

    # Generate group closure
    def key(M: np.ndarray) -> bytes:
        return M.tobytes()

    seen = {key(np.eye(27, dtype=np.int64)): np.eye(27, dtype=np.int64)}
    queue = [np.eye(27, dtype=np.int64)]
    while queue:
        cur = queue.pop()
        for g in gens:
            nxt = cur @ g
            k = key(nxt)
            if k not in seen:
                seen[k] = nxt
                queue.append(nxt)
    return list(seen.values())


def verify_and_analyze_symmetric_quotient(
    name: str, T_sym: np.ndarray, G: List[np.ndarray]
) -> Tuple[List[Tuple[int, int, int]], np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
    """
    Verify G leaves T_sym identically invariant, build exact monomial-orbit basis of S^3(Z^{27})^G!
    Because every M in G is a signed permutation matrix (monomial!), we represent each M as
    (perm[27], sign[27]) for 1000x faster exact orbit evaluation!
    """
    d = T_sym.shape[0]
    G_mono: List[Tuple[np.ndarray, np.ndarray]] = []
    for M in G:
        perm = np.argmax(np.abs(M), axis=1).astype(np.int64)
        sgn = M[np.arange(d), perm].astype(np.int64)
        # Verify M is exact monomial
        assert np.count_nonzero(M) == d
        G_mono.append((perm, sgn))

    # Verify exact invariance of T_sym on all generators / entire group!
    for perm, sgn in G_mono:
        # (g . T)[i,j,k] = sgn[i]*sgn[j]*sgn[k] * T[perm[i], perm[j], perm[k]]
        T_rot = (
            T_sym[np.ix_(perm, perm, perm)]
            * sgn[:, None, None]
            * sgn[None, :, None]
            * sgn[None, None, :]
        )
        assert np.array_equal(T_rot, T_sym), f"Element failed invariance for {name}!"

    # Find exact G-orbits on the 3,654 sorted triples (i <= j <= k) in S^3(Z^{27})!
    # Wait: because G acts monomially, each monomial x_i x_j x_k maps to +/- x_{p(i)} x_{p(j)} x_{p(k)}!
    # So an invariant cubic polynomial is spanned by orbits whose stabilizer acts trivially (+1)!
    triples = [(i, j, k) for i in range(d) for j in range(i, d) for k in range(j, d)]
    visited = set()
    inv_reps: List[Tuple[int, int, int]] = []
    target_vals: List[int] = []
    for tri in triples:
        if tri in visited:
            continue
        orbit_signs: Dict[Tuple[int, int, int], set] = {}
        for perm, sgn in G_mono:
            img = tuple(sorted((int(perm[tri[0]]), int(perm[tri[1]]), int(perm[tri[2]]))))
            s = int(sgn[tri[0]] * sgn[tri[1]] * sgn[tri[2]])
            orbit_signs.setdefault(img, set()).add(s)
        for img in orbit_signs:
            visited.add(img)
        # If every element in the orbit has a SINGLE consistent sign (no +/- cancellation!),
        # then this orbit supports a 1D G-invariant cubic polynomial!
        consistent = all(len(s_set) == 1 for s_set in orbit_signs.values())
        if consistent:
            inv_reps.append(tri)
            target_vals.append(int(T_sym[tri]))
        else:
            # Must be 0 in T_sym!
            assert T_sym[tri] == 0, f"Non-zero T_sym on cancelling orbit {tri}!"

    print(
        f"[{name}] |G| = {len(G)} verified EXACT! "
        f"3,654 symmetric cubic monomials -> ONLY {len(inv_reps)} G-invariant equations!! "
        f"(non-zero target eqs = {sum(1 for v in target_vals if v != 0)})"
    )
    return inv_reps, np.array(target_vals, dtype=np.float64), G_mono


def discover_vector_orbits(G_mono: List[Tuple[np.ndarray, np.ndarray]]) -> List[Dict[str, object]]:
    """
    Find clean linear subspaces V_H <= R^27 whose G-orbit of rays {g . v} has small size L
    (dividing |G| = 192, e.g., L = 1, 3, 6, 12, 16, 24, 32, 48, 64, 96, 192)!
    We generate candidate subspaces by:
      - Fixed subspaces of subgroups generated by 1, 2, or 3 elements of G (with optional +/-1 sign)!
    """
    d = 27
    # Build integer matrices for fast nullspace/fixed-space computation
    G_mats = []
    for perm, sgn in G_mono:
        M = np.zeros((d, d), dtype=np.int64)
        M[np.arange(d), perm] = sgn
        G_mats.append(M)

    # Known natural geometric subspaces in J_3(O) (invariant under rich stabilizers in G_192!):
    # 1. Pure diagonal: a1=a2=a3 (dim 1 -> orbit 1); (a1, a2, a2) (dim 2 -> orbit 3); (a1, a2, a3) (dim 3 -> orbit 6)
    # 2. Rank-1 Peirce slice: (a1, a2, a3, x1, 0, 0) where x1 lies in subalgebras R, C, H, O!
    # 3. Symmetric diagonal + single octonion coord: (a, b, c, x1_0, 0..., x2_0, 0..., x3_0, 0...)
    # 4. General x1 in O with symmetries: e.g. fixed under G_8, V_4, Z_2, C_3, etc.!
    # Let's systematically enumerate distinct stabilizer orbit sizes by testing natural coordinate templates
    # AND random fixed subspaces of cyclic/elementary abelian subgroups!
    templates: List[Tuple[str, np.ndarray]] = []

    def add_basis(name: str, cols: List[np.ndarray]) -> None:
        B = np.column_stack(cols).astype(np.float64)
        # Orthonormalize
        Q, _ = np.linalg.qr(B)
        # Determine exact projective orbit size of a generic vector in span(Q) under G_mono
        rng = np.random.default_rng(12345 + len(templates))
        v = Q @ rng.standard_normal(Q.shape[1])
        # Canonicalize rays up to +/-1? CAREFUL: for CUBES (l.X)^3, (-l.X)^3 = -(l.X)^3!
        # So -v is NOT the same cube unless we allow +/- weights, wait:
        # In sum_{g in G} (g.v . X)^3, if -v is in G.v then g.v and -g.v CANCEL to 0!
        # Let's check BOTH unsigned orbit size (unique vectors g.v) and whether -v in G.v!
        orb = []
        has_neg = False
        for perm, sgn in G_mono:
            gv = sgn * v[perm]
            if np.linalg.norm(gv + v) < 1e-9:
                has_neg = True
            if not any(np.linalg.norm(gv - u) < 1e-9 for u in orb):
                orb.append(gv)
        # Deduplicate by (orbit_size, dim, has_neg, name)
        templates.append((name, Q, len(orb), has_neg))

    def e_vec(idxs: List[int], vals: List[float] | None = None) -> np.ndarray:
        v = np.zeros(27)
        for k, idx in enumerate(idxs):
            v[idx] = 1.0 if vals is None else vals[k]
        return v

    # Orbit 1: (a, a, a)
    add_basis("diag_1", [e_vec([0, 1, 2])])
    # Orbit 3: (a, b, b)
    add_basis("diag_3", [e_vec([0]), e_vec([1, 2])])
    # Orbit 6: (a, b, c)
    add_basis("diag_6", [e_vec([0]), e_vec([1]), e_vec([2])])
    # Orbit 6: (a, b, b, x1_0, 0, 0)  [x1 real, fixed by G_8 and swap(1<->2)!]
    add_basis("real1_6", [e_vec([0]), e_vec([1, 2]), e_vec([3])])
    # Orbit 12: (a, b, c, x1_0, 0, 0)
    add_basis("real1_12", [e_vec([0]), e_vec([1]), e_vec([2]), e_vec([3])])
    # Orbit 12: (a, b, b, x1_0, x1_1, 0...) [x1 in C]
    add_basis("cplx1_12", [e_vec([0]), e_vec([1, 2]), e_vec([3]), e_vec([4])])
    # Orbit 24: (a, b, b, x1 in H)
    add_basis("quat1_24", [e_vec([0]), e_vec([1, 2]), e_vec([3]), e_vec([4]), e_vec([5]), e_vec([6])])
    # Orbit 24: (a, b, c, x1 in C)
    add_basis("cplx1_24", [e_vec([0]), e_vec([1]), e_vec([2]), e_vec([3]), e_vec([4])])
    # Orbit 48: (a, b, b, x1 in O)
    add_basis("oct1_48", [e_vec([0]), e_vec([1, 2])] + [e_vec([3 + t]) for t in range(8)])
    # Orbit 48: (a, b, c, x1 in H)
    add_basis("quat1_48", [e_vec([0]), e_vec([1]), e_vec([2])] + [e_vec([3 + t]) for t in range(4)])
    # Orbit 96: (a, b, c, x1 in O)
    add_basis("oct1_96", [e_vec([0]), e_vec([1]), e_vec([2])] + [e_vec([3 + t]) for t in range(8)])
    # Orbit 4: (a, a, a, r, r, r) [all 3 octonions equal & real!]
    add_basis("sym3_real_4", [e_vec([0, 1, 2]), e_vec([3, 11, 19])])
    # Orbit 12: (a, b, b, r1, r2, r2) [real x1, x2=x3]
    add_basis("sym3_real_12", [e_vec([0]), e_vec([1, 2]), e_vec([3]), e_vec([11, 19])])
    # Orbit 24: (a, b, c, r1, r2, r3) [all 3 real]
    add_basis("sym3_real_24", [e_vec([0]), e_vec([1]), e_vec([2]), e_vec([3]), e_vec([11]), e_vec([19])])
    # Orbit 8: (a, a, a, z, z, z) with z in C (x_m = r + s*e_1, wait swap conjugates e_1!)
    add_basis("cyc3_C_16", [e_vec([0, 1, 2]), e_vec([3, 11, 19]), e_vec([4, 12, 20])])
    # Orbit 32: (a, a, a, q, q, q) with q in H (cyclic C_3 invariant!)
    add_basis("cyc3_H_32", [e_vec([0, 1, 2])] + [e_vec([3 + t, 11 + t, 19 + t]) for t in range(4)])
    # Orbit 64: (a, a, a, x, x, x) with x in O (cyclic C_3 invariant!)
    add_basis("cyc3_O_64", [e_vec([0, 1, 2])] + [e_vec([3 + t, 11 + t, 19 + t]) for t in range(8)])
    # Orbit 32: (a, a, a, x1_0..3 in H, x2_0..3 in H, x3_0..3 in H) with x1=x2=x3? That's cyc3_H_32!
    # Orbit 16: x1, x2, x3 in {e0, e1} with (a, b, b, x1_0, x2_0=x3_0, x2_1=-x3_1) [swap-invariant!]
    add_basis(
        "swap_C_24",
        [
            e_vec([0]), e_vec([1, 2]),
            e_vec([3]), e_vec([11, 19]), e_vec([12, 20], [1.0, -1.0]),
        ],
    )
    # Orbit 48: swap-invariant (a, b, b, x1_0, x2 in H, x3 = x2*)!
    add_basis(
        "swap_H_48",
        [e_vec([0]), e_vec([1, 2]), e_vec([3]), e_vec([11, 19])]
        + [e_vec([11 + t, 19 + t], [1.0, -1.0]) for t in range(1, 4)],
    )
    # Orbit 96: swap-invariant (a, b, b, x1_0, x2 in O, x3 = x2*)!
    add_basis(
        "swap_O_96",
        [e_vec([0]), e_vec([1, 2]), e_vec([3]), e_vec([11, 19])]
        + [e_vec([11 + t, 19 + t], [1.0, -1.0]) for t in range(1, 8)],
    )
    # Orbit 16: (a, b, b, 0, x2 in C_pure, x3=x2*)? Check x1 in Im(O)? No, if -v in G.v it cancels!
    # Orbit 32: (a, a, a, x1 in R+e1+e2+e3? No, check full Fano-symmetric octonion (1,1,1,1,1,1,1,1)!)
    # Wait: under G_8, (1,1,1,1,1,1,1,1) has orbit size 8 (all signs with even parity!),
    # and with V_4 on blocks: (x, x, x) has orbit size 4*8 = 32, and swap gives 64!
    # What about (a, b, c) + x1 in C + x2 in C + x3 in C -> stabilizer has order 4 (g8_1, g8_2? No, g8_1 fixes 0..3, g8_2 fixes 0..1)!
    # Orbit 48: (a, b, c) + x1, x2, x3 in C (fixed by g8_1 and g8_2 -> order 4 stabilizer -> 192/4 = 48)!
    add_basis(
        "all3_C_48",
        [e_vec([0]), e_vec([1]), e_vec([2])]
        + [e_vec([3]), e_vec([4]), e_vec([11]), e_vec([12]), e_vec([19]), e_vec([20])],
    )
    # Orbit 96: (a, b, c) + x1, x2, x3 in H (fixed by g8_1 -> order 2 stabilizer -> 192/2 = 96)!
    add_basis(
        "all3_H_96",
        [e_vec([0]), e_vec([1]), e_vec([2])]
        + [e_vec([3 + t]) for t in range(4)]
        + [e_vec([11 + t]) for t in range(4)]
        + [e_vec([19 + t]) for t in range(4)],
    )
    # Orbit 192: full generic vector in R^27!
    add_basis("full_192", [e_vec([k]) for k in range(27)])

    out = []
    for name, Q, orb_sz, has_neg in templates:
        # Compute deduplicated orbit indices in G_mono for fast evaluation
        rng = np.random.default_rng(777)
        v0 = Q @ rng.standard_normal(Q.shape[1])
        chosen_g = []
        seen_v = []
        for idx_g, (perm, sgn) in enumerate(G_mono):
            gv = sgn * v0[perm]
            if not any(np.linalg.norm(gv - u) < 1e-8 for u in seen_v):
                seen_v.append(gv)
                chosen_g.append(idx_g)
        print(f"  Orbit template {name:14s}: size={orb_sz:3d}, dim={Q.shape[1]:2d}, cancels(-v in G.v)={has_neg}")
        if not has_neg:
            out.append({
                "name": name,
                "Q": Q,
                "orbit_size": orb_sz,
                "dim": Q.shape[1],
                "chosen_g": chosen_g,
            })
    return out


def hunt_symmetric_waring(
    target_name: str,
    inv_reps: List[Tuple[int, int, int]],
    target_vals: np.ndarray,
    G_mono: List[Tuple[np.ndarray, np.ndarray]],
    orbits: Dict[str, Dict[str, object]],
    partition: List[str],
    field: str = "C",
    n_restarts: int = 24,
    seed: int = 42,
) -> Tuple[float, int, np.ndarray | None]:
    """
    Fast scipy/Accelerate LM solver for G_192-equivariant Waring decomposition of a
    27-variable symmetric cubic tensor (Cartan Cubic N(X) or Albert Algebra Tr(X^3))!
      sum_{o in partition} sum_{g in Orb(o)} (g . (Q_o theta_o))^{\otimes 3} == T_sym
    Evaluated ONLY on the M_inv (~20-40!) G_192-invariant triples!
    """
    M_inv = len(inv_reps)
    idx_i = np.array([t[0] for t in inv_reps], dtype=np.int64)
    idx_j = np.array([t[1] for t in inv_reps], dtype=np.int64)
    idx_k = np.array([t[2] for t in inv_reps], dtype=np.int64)

    total_rank = sum(int(orbits[p]["orbit_size"]) for p in partition)
    # Precompute for each orbit block o: array of shape (L_o, 27, dim_o) mapping theta_o -> L_o vectors in R^27!
    blocks = []
    param_offsets = []
    off = 0
    for p_name in partition:
        info = orbits[p_name]
        Q = info["Q"]  # (27, dim)
        dim = int(info["dim"])
        chosen_g = info["chosen_g"]
        L = len(chosen_g)
        A = np.zeros((L, 27, dim), dtype=np.float64)
        for idx_l, g_idx in enumerate(chosen_g):
            perm, sgn = G_mono[g_idx]
            A[idx_l] = sgn[:, None] * Q[perm, :]
        # Slice only the coordinates needed for idx_i, idx_j, idx_k!
        blocks.append((A[:, idx_i, :], A[:, idx_j, :], A[:, idx_k, :], dim, L))
        param_offsets.append((off, off + dim))
        off += dim

    n_params = off * (2 if field == "C" else 1)

    if field == "C":
        def residual(x: np.ndarray) -> np.ndarray:
            acc = np.zeros(M_inv, dtype=np.complex128)
            for (Ai, Aj, Ak, dim, L), (s0, s1) in zip(blocks, param_offsets):
                z = x[2 * s0 : 2 * s1 : 2] + 1j * x[2 * s0 + 1 : 2 * s1 : 2]
                vi = np.einsum("lmd,d->lm", Ai, z)
                vj = np.einsum("lmd,d->lm", Aj, z)
                vk = np.einsum("lmd,d->lm", Ak, z)
                acc += np.sum(vi * vj * vk, axis=0)
            diff = acc - target_vals
            out = np.empty(2 * M_inv, dtype=np.float64)
            out[0::2] = diff.real
            out[1::2] = diff.imag
            return out
    else:
        def residual(x: np.ndarray) -> np.ndarray:
            acc = np.zeros(M_inv, dtype=np.float64)
            for (Ai, Aj, Ak, dim, L), (s0, s1) in zip(blocks, param_offsets):
                th = x[s0:s1]
                vi = np.einsum("lmd,d->lm", Ai, th)
                vj = np.einsum("lmd,d->lm", Aj, th)
                vk = np.einsum("lmd,d->lm", Ak, th)
                acc += np.sum(vi * vj * vk, axis=0)
            return acc - target_vals

    rng = np.random.default_rng(seed)
    best_err = 1e9
    best_x = None
    t0 = time.time()
    for r in range(n_restarts):
        x0 = rng.standard_normal(n_params) * 0.6
        res = least_squares(residual, x0, method="lm", max_nfev=1500, xtol=1e-13, ftol=1e-13, gtol=1e-13)
        err = float(np.max(np.abs(res.fun)))
        if err < best_err:
            best_err = err
            best_x = res.x.copy()
        if best_err < 1e-12:
            break
    elapsed = time.time() - t0
    print(
        f"  [{target_name} | {field}] R={total_rank:3d} ({'+'.join(partition)}) "
        f"[vars={n_params}, eqs={M_inv*(2 if field=='C' else 1)}] -> best_err={best_err:.3e} ({elapsed:.2f}s)"
    )
    return best_err, total_rank, best_x


def main() -> None:
    T_J, T_tr, T_cartan = build_albert_algebra_tensors()
    G = build_G192_albert()
    print(f"Built G_192 <= F_4 <= E_6: exact order = {len(G)}")

    inv_c, targ_c, G_mono = verify_and_analyze_symmetric_quotient("Cartan_Cubic_E6", T_cartan, G)
    inv_j, targ_j, _ = verify_and_analyze_symmetric_quotient("Albert_J3O_Trace", T_tr, G)

    orbit_list = discover_vector_orbits(G_mono)
    orbits = {o["name"]: o for o in orbit_list}

    print("\n--- HUNT 1: E_6 FREUDENTHAL-CARTAN CUBIC N(X) WARING RANK (Lit upper bounds: 95 / 122 / 132!) ---")
    # Note: 34 eqs over R (68 over C), so we want vars >= eqs!
    # Notice: cyc3_O_64 (dim 9, orb 64), oct1_48 (dim 10, orb 48), all3_C_48 (dim 9, orb 48),
    #         swap_H_48 (dim 7, orb 48), quat1_24 (dim 6, orb 24), sym3_real_24 (dim 6, orb 24)!
    cartan_configs = [
        ("C", ["oct1_48"]),
        ("C", ["cyc3_O_64"]),
        ("C", ["oct1_48", "sym3_real_4", "diag_1"]),
        ("C", ["oct1_48", "sym3_real_12"]),
        ("C", ["oct1_48", "quat1_24"]),
        ("C", ["cyc3_O_64", "real1_6", "diag_1"]),
        ("C", ["cyc3_O_64", "sym3_real_12"]),
        ("C", ["cyc3_O_64", "quat1_24"]),
        ("C", ["oct1_48", "all3_C_48"]),
        ("R", ["oct1_48", "quat1_24"]),
        ("R", ["cyc3_O_64", "sym3_real_12"]),
        ("R", ["cyc3_O_64", "quat1_24"]),
        ("R", ["oct1_48", "all3_C_48"]),
    ]
    for fld, part in cartan_configs:
        err, rk, bx = hunt_symmetric_waring("Cartan_E6", inv_c, targ_c, G_mono, orbits, part, field=fld, n_restarts=16)
        if err < 1e-11 and bx is not None:
            print(f"    *** BREAKTHROUGH HIT ON E_6 CARTAN CUBIC ({fld}): R = {rk}, err = {err:.3e}! ***")
            np.savez(DISC_DIR / f"HIT_cartan_E6_{fld}_R{rk}.npz", x=bx, partition=part)

    print("\n--- HUNT 2: 27D ALBERT ALGEBRA J_3(O) SYMMETRIC BILINEAR RANK (Naive = 729!) ---")
    for fld, part in [
        ("C", ["oct1_48", "quat1_24"]),
        ("C", ["cyc3_O_64", "sym3_real_12"]),
        ("C", ["cyc3_O_64", "quat1_24"]),
        ("C", ["oct1_48", "all3_C_48"]),
        ("R", ["cyc3_O_64", "quat1_24"]),
        ("R", ["oct1_48", "all3_C_48"]),
    ]:
        err, rk, bx = hunt_symmetric_waring("Albert_J3O", inv_j, targ_j, G_mono, orbits, part, field=fld, n_restarts=16)
        if err < 1e-11 and bx is not None:
            print(f"    *** BREAKTHROUGH HIT ON 27D ALBERT ALGEBRA ({fld}): R = {rk}, err = {err:.3e}! ***")
            np.savez(DISC_DIR / f"HIT_albert_J3O_{fld}_R{rk}.npz", x=bx, partition=part)


if __name__ == "__main__":
    main()
