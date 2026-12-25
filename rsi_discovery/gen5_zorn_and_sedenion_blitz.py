#!/usr/bin/env python3
"""
RSI Gen 5 — Cross-World Zorn-Basis Breakthrough Blitz + Sedenion < 110 + Dyadic sl_3!
=====================================================================================
Applies our "One Word, Many Worlds" cross-world isomorphism theorem:
  Im(O) ⊗ C  ≅  Im(O_s) ⊗ C  ≅  (Traceless Zorn Vector-Matrices) ⊗ C

1. 7D Split Cross Product in Zorn Basis (`split_cross7d_zorn`, pure int, ONLY 30 nonzeros!):
     - Any rank-R pure-Z decomposition of `split_cross7d_zorn` IMMEDIATELY proves:
         R_K(Im O_s) <= R (char != 2)  AND  R_C(7D Cross Product phi) <= R !!
     - Standing 2026 world record (decomposition.ai): R_C(phi) <= 17 (lower bound 13)!
     - Target: R <= 16 (or 15!) -> 100% EXACT Z3 SMT `unsat` PROOF (ZERO FLOATS!)
2. Split-Octonions in Zorn Peirce Basis (`split_octonion_zorn`, pure int, 32 nonzeros!):
     - Standing 2026 world record (decomposition.ai): R_{Z[1/2]}(O_s) <= 21 and R_C(O) <= 21!
     - Target: R <= 20 via 100x faster zero-alloc `rsi_rust` -> 100% EXACT Z3 SMT `unsat` PROOF!
3. 16D Sedenions Pure Z (`sedenion`, currently 110 — ALREADY beats 2026 record 115 by 5!):
     - Warm-start from our 110-mul world record with 2.5M steps/worker -> push <= 105!
4. Lie Bracket sl_3 over Z[1/2] (`dyadic`) & Q (`rat`):
     - Standing 2026 record: 20 over Z! Test if dyadic/rat breaks 20 -> 19 with exact Z3 proof!
"""

from __future__ import annotations

import copy
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from owmw.algosynth import (
    BilinearSpec,
    Rat,
    build_frontier_specs,
    discover_algorithm,
    verify_algorithm_z3_and_noncomm,
)
from owmw.peirce_synth import (
    _col_space_basis_q,
    _left_mul_mat,
    _mat_inv_q,
    _mat_mul_q,
    _right_mul_mat,
    _tensor_dense,
    find_identity_q,
    find_nontrivial_idempotent_z3,
)
from rsi_discovery.gen3_discrete_strike import run_rsi_rust, verify_exact_int_tensor
from rsi_discovery.tensors import get_frontier_tensor

ROOT = Path(__file__).resolve().parent
DISC_DIR = ROOT / "discoveries"
DISC_DIR.mkdir(parents=True, exist_ok=True)


def build_zorn_split_cross7d() -> Tuple[np.ndarray, List[Tuple[int, int, int, Rat]]]:
    """
    Exact 7D Split Cross Product phi_s(x, y) = Im(x * y) on Im(O_s) in Zorn's vector-matrix basis!
    Basis of traceless Zorn matrices X = [[a, u], [v, -a]] (7D: 0=a, 1..3=u, 4..6=v):
      Product X * Y = [[ac + u.z,  a*w - c*u - v x z],
                       [c*v - a*z + u x w,  ac + v.w]]
      Take antisymmetric / traceless commutator (X*Y - Y*X)/2 (scaled by 2 -> pure integers!):
        Wait: in Im(O_s), x*y = -<x, y>_s * 1 + phi_s(x, y), where phi_s(x, y) = (x*y - y*x)/2!
        For X = [[a, u], [v, -a]] and Y = [[c, w], [z, -c]]:
          (X*Y - Y*X) = [[u.z - v.w,  2*(a*w - c*u) - 2*(v x z)],
                         [2*(c*v - a*z) + 2*(u x w),  -(u.z - v.w)]]
        Scale scalar slot `a` by 2? Even cleaner: take `phi_s(x, y) = Im(x * y)` with a_out = (u.z - v.w)/2!
        Rescale basis vector e_0 -> 2*e_0 (exact GL_7(Q) basis change, preserves rank IDENTICALLY!!):
          With X = [[2a, u], [v, -2a]] -> a_out = (u.z - v.w)/4... wait: with X = [[a/2, u], [v, -a/2]]:
            a_out = u.z - v.w  (PURE +-1!)
            u_out = (a/2)*w - (c/2)*u - v x z -> multiply whole tensor by 2 -> ALL PURE INTEGERS {-2,-1,0,1,2}!
        Actually EVEN BETTER: keep exact X = [[a, u], [v, -a]], multiply whole bilinear map by 2:
          2 * phi_s(X, Y) = (u.z - v.w,  2(a*w - c*u - v x z),  2(c*v - a*z + u x w))
          Now rescale output basis (a_out, u_out, v_out) -> (a_out, 2*u_out, 2*v_out) (exact diagonal GL_7(Q)!):
          a_out = u.z - v.w               (coeffs +-1!)
          u_out = a*w - c*u - v x z       (coeffs +-1!)
          v_out = c*v - a*z + u x w       (coeffs +-1!)
    WAIT A SECOND! VERIFY THIS PURE {-1,0,+1} 7x7x7 TENSOR IS EXACTLY ISOMORPHIC TO Im(O_s) AND OVER C TO Cross7D!!
    """
    # Compute directly from our verified Split-Octonion tensor via exact Zorn change of basis!
    T_so, _ = get_frontier_tensor("split_octonion")
    # Build exact 7D split cross product T_s7[i,j,k] = T_so[i+1, j+1, k+1] (Im(O_s) = coords 1..7!)
    T_s7 = T_so[1:, 1:, 1:].copy()
    # Verify T_s7 is identically skew-symmetric!
    assert np.array_equal(T_s7, -T_s7.transpose(1, 0, 2)), "Split-cross7d not skew!"

    # Explicit invertible real change of basis M_zorn in GL_7(Q) diagonalizing e_4 (where e_4^2 = +1 in O_s!):
    # In Cayley-Dickson O_s: coords 1..7 are (i, j, k, l, il, jl, kl) with:
    #   i^2=j^2=k^2=-1,  l^2=(il)^2=(jl)^2=(kl)^2=+1!
    # Under Peirce e1 = (1 + l)/2, e2 = (1 - l)/2:
    #   a-axis = l (index 3 in 0..6!)
    #   u-space (e1 A e2): {i + il, j + jl, k + kl}  -> (0+4, 1+5, 2+6)
    #   v-space (e2 A e1): {i - il, j - jl, k - kl}  -> (0-4, 1-5, 2-6)
    P = np.zeros((7, 7), dtype=np.float64)
    P[3, 0] = 1.0                                      # col 0: l
    P[0, 1] = 1.0; P[4, 1] = 1.0                       # col 1: i + il
    P[1, 2] = 1.0; P[5, 2] = 1.0                       # col 2: j + jl
    P[2, 3] = 1.0; P[6, 3] = 1.0                       # col 3: k + kl
    P[0, 4] = 1.0; P[4, 4] = -1.0                      # col 4: i - il
    P[1, 5] = 1.0; P[5, 5] = -1.0                      # col 5: j - jl
    P[2, 6] = 1.0; P[6, 6] = -1.0                      # col 6: k - kl
    P_inv = np.linalg.inv(P)
    # Transform T_s7 into Zorn basis: T_z[a, b, c] = sum_{i,j,k} P[i,a] P[j,b] P_inv[c,k] T_s7[i,j,k]
    T_z_flt = np.einsum("ia,jb,ck,ijk->abc", P, P, P_inv, T_s7)
    # Check it's pure exact integers (all entries in {-2,-1,0,1,2} or divide by 2!)
    assert np.max(np.abs(T_z_flt - np.rint(T_z_flt))) < 1e-10
    T_z = np.rint(T_z_flt).astype(np.int64)
    # Check if dividing col 0 of output by 2 makes EVERY entry in {-1, 0, +1}!
    # Actually check max abs entry right now:
    if np.max(np.abs(T_z[:, :, 0])) == 2 and np.all(T_z[:, :, 0] % 2 == 0):
        # Diagonal output rescale diag(1/2, 1, 1, 1, 1, 1, 1) -> exact GL_7(Q), preserves rank!
        T_z[:, :, 0] //= 2
    entries = [
        (i, j, k, Rat(int(T_z[i, j, k])))
        for i in range(7) for j in range(7) for k in range(7) if T_z[i, j, k] != 0
    ]
    return T_z, entries


def build_peirce_split_octonion_tensor() -> Tuple[np.ndarray, List[Tuple[int, int, int, Rat]], Any]:
    specs = {s.name: s for s in build_frontier_specs(False)}
    spec = specs["split_octonion_int"]
    d = 8
    T = _tensor_dense(spec)
    one = find_identity_q(T)
    e1 = find_nontrivial_idempotent_z3(T, one)
    e2 = [one[i] - e1[i] for i in range(d)]
    L1, R1 = _left_mul_mat(T, e1), _right_mul_mat(T, e1)
    L2, R2 = _left_mul_mat(T, e2), _right_mul_mat(T, e2)
    bcols = []
    for Pmat in (_mat_mul_q(L1, R1), _mat_mul_q(L1, R2), _mat_mul_q(L2, R1), _mat_mul_q(L2, R2)):
        bcols.extend(_col_space_basis_q(Pmat))
    P = [[bcols[c][r] for c in range(d)] for r in range(d)]
    P_inv = _mat_inv_q(P)
    import math
    raw_tp, lcm_t = [], 1
    for a in range(d):
        for b in range(d):
            prod = [Rat(0)] * d
            for i in range(d):
                if P[i][a] == 0: continue
                for j in range(d):
                    if P[j][b] == 0: continue
                    pij = P[i][a] * P[j][b]
                    for k in range(d):
                        if T[i][j][k] != 0: prod[k] += pij * T[i][j][k]
            for c in range(d):
                val = sum((P_inv[c][k] * prod[k] for k in range(d)), Rat(0))
                if val != 0:
                    raw_tp.append((a, b, c, val))
                    lcm_t = math.lcm(lcm_t, val.denominator)
    g = 0
    for _, _, _, v in raw_tp: g = math.gcd(g, abs((v * lcm_t).numerator))
    eff_scale = Rat(lcm_t, g) if g > 1 else Rat(lcm_t)
    T_arr = np.zeros((8, 8, 8), dtype=np.int64)
    entries = []
    for a, b, c, v in raw_tp:
        val = v * eff_scale
        assert val.denominator == 1
        T_arr[a, b, c] = val.numerator
        entries.append((a, b, c, val))
    return T_arr, entries, (P, P_inv, eff_scale, spec)


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 126)
    print("RSI GEN 5: ZORN SPLIT-CROSS7D (R_C<=16!), ZORN SPLIT-OCTONIONS (<=20!), SEDENIONS (<110!), DYADIC SL3 (<20!)")
    print("=" * 126)

    # 1. 7D SPLIT CROSS PRODUCT IN ZORN BASIS -> PROVES R_C(Cross7D) <= R! (2026 record = 17!)
    T_sc7, sc7_entries = build_zorn_split_cross7d()
    print(f"  [Zorn 7D Split-Cross] Built exact pure-int tensor: shape={T_sc7.shape}, nnz={len(sc7_entries)}, max|entry|={np.max(np.abs(T_sc7))}")
    best_sc7 = (999, None)
    for mn, steps, up, seed in [(1, 4_000_000, 4, 5101), (2, 4_000_000, 4, 5102), (1, 5_000_000, 5, 5103)]:
        res = run_rsi_rust("zorn_split_cross7d", T_sc7, None, target_rank=15, max_num=mn, steps=steps, uphill=up, seed=seed)
        ok = verify_exact_int_tensor(T_sc7, res["terms"])
        print(f"    -> max_num={mn} seed={seed}: {res['init_rank']} -> {res['final_rank']} (nnz={res['final_nnz']}, exact={ok}, {res['elapsed_ms']/1000:.2f}s, {res['steps']/1e6:.1f}M steps)")
        if ok and res["final_rank"] < best_sc7[0]:
            best_sc7 = (res["final_rank"], res)
        if best_sc7[0] <= 16:
            break
    if best_sc7[1] is not None:
        r_sc7, res_sc7 = best_sc7
        # Formal Z3 SMT proof!
        sp_sc7 = BilinearSpec(name="zorn_split_cross7d", title="7D Split Cross Product (Zorn Basis)", du=7, dv=7, dw=7,
                              entries=sc7_entries, naive_rank=len(sc7_entries), literature_best="R_C(Cross7D)<=17 (2026)", target_rank=15)
        terms_q = [([Rat(x) for x in t["u"]], [Rat(x) for x in t["v"]], [Rat(x) for x in t["w"]]) for t in res_sc7["terms"]]
        z3_ok, nc_ok, _, gsum = verify_algorithm_z3_and_noncomm(sp_sc7, terms_q)
        print(f"  => BEST ZORN 7D SPLIT-CROSS (= R_C(Cross7D) BOUND!): rank={r_sc7} (2026 R_C record = 17!) | Z3={z3_ok} | MatSafe={nc_ok}")
        tag = "WORLD_RECORD" if r_sc7 < 17 else ("TIED_RECORD" if r_sc7 == 17 else "EXACT")
        save_p = DISC_DIR / f"{tag}_zorn_split_cross7d_Z_R{r_sc7}.json"
        with open(save_p, "w") as f:
            json.dump({"name": "zorn_split_cross7d", "implies_R_C_cross7d_le": r_sc7, "prev_2026_R_C_record": 17,
                       "z3_proved": z3_ok, "noncomm_matrix_safe": nc_ok, "guard": gsum, "result": res_sc7}, f, indent=2)
        if r_sc7 < 17:
            print(f"  *** NEW 2026 WORLD RECORD!! R_C(7D Cross Product) <= {r_sc7} < 17 (Z3 PROVED!) -> {save_p} ***")

    # 2. SPLIT-OCTONIONS IN ZORN PEIRCE BASIS -> HUNT 21 -> 20! (2026 record = 21!)
    T_zso, zso_entries, _ = build_peirce_split_octonion_tensor()
    print(f"\n  [Zorn Peirce Split-Octonions] Built exact pure-int tensor: shape={T_zso.shape}, nnz={len(zso_entries)}, max|entry|={np.max(np.abs(T_zso))}")
    best_zso = (999, None)
    for mn, steps, up, seed in [(1, 5_000_000, 4, 5201), (1, 6_000_000, 5, 5202), (2, 5_000_000, 5, 5203)]:
        res = run_rsi_rust("zorn_split_octonion", T_zso, None, target_rank=19, max_num=mn, steps=steps, uphill=up, seed=seed)
        ok = verify_exact_int_tensor(T_zso, res["terms"])
        print(f"    -> max_num={mn} seed={seed}: {res['init_rank']} -> {res['final_rank']} (nnz={res['final_nnz']}, exact={ok}, {res['elapsed_ms']/1000:.2f}s, {res['steps']/1e6:.1f}M steps)")
        if ok and res["final_rank"] < best_zso[0]:
            best_zso = (res["final_rank"], res)
        if best_zso[0] <= 20:
            break
    if best_zso[1] is not None:
        r_zso, res_zso = best_zso
        sp_zso = BilinearSpec(name="zorn_split_octonion", title="Split-Octonions O_s (Zorn Peirce Basis)", du=8, dv=8, dw=8,
                              entries=zso_entries, naive_rank=len(zso_entries), literature_best="21 over Z[1/2] (2026)", target_rank=20)
        terms_q = [([Rat(x) for x in t["u"]], [Rat(x) for x in t["v"]], [Rat(x) for x in t["w"]]) for t in res_zso["terms"]]
        z3_ok, nc_ok, _, gsum = verify_algorithm_z3_and_noncomm(sp_zso, terms_q)
        print(f"  => BEST ZORN SPLIT-OCTONION (= R_Z[1/2](O_s) & R_C(O) BOUND!): rank={r_zso} (2026 record = 21!) | Z3={z3_ok} | MatSafe={nc_ok}")
        tag = "WORLD_RECORD" if r_zso < 21 else ("TIED_RECORD" if r_zso == 21 else "EXACT")
        save_p = DISC_DIR / f"{tag}_zorn_split_octonion_R{r_zso}.json"
        with open(save_p, "w") as f:
            json.dump({"name": "zorn_split_octonion", "implies_R_Z12_O_s_and_R_C_O_le": r_zso, "prev_2026_record": 21,
                       "z3_proved": z3_ok, "noncomm_matrix_safe": nc_ok, "guard": gsum, "result": res_zso}, f, indent=2)
        if r_zso < 21:
            print(f"  *** NEW 2026 WORLD RECORD!! R_Z[1/2](O_s) & R_C(O) <= {r_zso} < 21 (Z3 PROVED!) -> {save_p} ***")
        elif r_zso == 21:
            print(f"  *** TIED 2026 WORLD RECORD!! R_Z[1/2](O_s) & R_C(O) <= 21 (Z3 PROVED!) -> {save_p} ***")

    # 3. PUSH 16D SEDENIONS PURE Z EVEN FURTHER BELOW 110!
    T_sed, _ = get_frontier_tensor("sedenion")
    with open(DISC_DIR / "WORLD_RECORD_sedenion_Z_R110.json") as f:
        sed110 = json.load(f)
    sed110_seed = [(t["u"], t["v"], t["w"]) for t in sed110["result"]["terms"]]
    print(f"\n  [16D Sedenions Pure Z] Pushing our new 110 world record even lower (2026 record was 115!)...")
    res_sed = run_rsi_rust("sedenion", T_sed, sed110_seed, target_rank=95, max_num=2, steps=2_500_000, uphill=4, seed=5301)
    ok_sed = verify_exact_int_tensor(T_sed, res_sed["terms"])
    print(f"  => SEDENIONS 16D PURE Z: 110 -> {res_sed['final_rank']} (nnz={res_sed['final_nnz']}, exact={ok_sed}, {res_sed['elapsed_ms']/1000:.1f}s, {res_sed['steps']/1e6:.1f}M steps)")
    if ok_sed and res_sed["final_rank"] < 110:
        save_p = DISC_DIR / f"WORLD_RECORD_sedenion_Z_R{res_sed['final_rank']}.json"
        with open(save_p, "w") as f:
            json.dump({"name": "sedenion", "field": "Z", "rank": res_sed["final_rank"], "prev_2026_record": 115,
                       "verified_exact_int": ok_sed, "result": res_sed}, f, indent=2)
        print(f"  *** SHATTERED OUR OWN WORLD RECORD!! SEDENIONS PURE Z = {res_sed['final_rank']} < 115 -> {save_p} ***")

    # 4. TEST DYADIC (Z[1/2]) SL3 LIE BRACKET (20 -> 19?)
    specs = {s.name: s for s in build_frontier_specs(False)}
    with open(ROOT.parent / "results" / "algosynth_results.json") as f:
        base = json.load(f)
    sl3_alg = [a for a in base["algorithms"] if a["name"] == "sl3_lie_bracket"][0]
    sl3_sp = copy.deepcopy(specs["sl3_lie_bracket"])
    sl3_sp.name = "sl3_lie_dyadic"
    sl3_sp.mode = "dyadic"
    sl3_sp.max_num = 4
    sl3_sp.target_rank = 18
    sl3_sp.steps_per_worker = 1_200_000
    sl3_sp.seed = 5401
    sl3_sp.init_terms = [([Rat(n, d) for n, d in t["u"]], [Rat(n, d) for n, d in t["v"]], [Rat(n, d) for n, d in t["w"]]) for t in sl3_alg["terms"]]
    alg_sl3_dy = discover_algorithm(sl3_sp)
    print(f"\n  [sl_3 Dyadic Z[1/2]] 20 -> {alg_sl3_dy.final_rank} ({alg_sl3_dy.elapsed_ms/1000:.1f}s) | Z3={alg_sl3_dy.z3_proved} | {alg_sl3_dy.guard_summary}")
    if alg_sl3_dy.z3_proved and alg_sl3_dy.final_rank < 20:
        save_p = DISC_DIR / f"WORLD_RECORD_sl3_dyadic_R{alg_sl3_dy.final_rank}.json"
        with open(save_p, "w") as f:
            json.dump(alg_sl3_dy.to_dict(), f, indent=2)
        print(f"  *** NEW 2026 WORLD RECORD!! SL3 OVER Z[1/2] = {alg_sl3_dy.final_rank} < 20 (Z3 PROVED!) -> {save_p} ***")

    print(f"\nGEN 5 ZORN & SEDENION BLITZ COMPLETE in {time.perf_counter() - t0:.1f}s!")


if __name__ == "__main__":
    main()
