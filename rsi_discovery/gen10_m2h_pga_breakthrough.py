#!/usr/bin/env python3
"""
GEN 10 — ALGEBRAICALLY SEEDED 10-CORE STARVATION-FREE `rsi_rust` PURE-Z STRIKE!
===============================================================================
RSI Diagnosis from Gen 7B: seeding 16D algebras from naive 192/256 schoolbook terms
stalls in high-rank valleys. Instead, we seed directly from EXACT algebraic tensor products:

  1. 16D 2x2 Quaternionic Matrix Multiplication M_2(H) ≅ Dirac Spacetime Cl(1,3):
       Seed = Strassen(7) ⊗ de_Groote_Quaternion(8) = 56 pure-Z muls (coeff in {-1,0,+1})!
       -> Can starvation-free 10-core `rsi_rust` SHATTER the classic 56 bound over PURE Z (0 divisions!)?!
  2. 16D Projective Geometric Algebra Cl(3,0,1) (GATr AI backbone!):
       Seed = Dual_Karatsuba(3) ⊗ PureZ_Cl(3,0)(24) = 72 pure-Z muls!
       -> Can `rsi_rust` SHATTER 72 -> below 63 over PURE Z?!
  3. 16D 4x4 Matrix Multiplication <4,4,4> = M_4(R):
       Seed = Strassen(7) ⊗ Strassen(7) = 49 pure-Z muls (coeff in {-1,0,+1})!
       -> Can `rsi_rust` break 49 -> 48 over PURE Z (zero divisions, valid even in F_2!)?!
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np

from rsi_discovery.gen3_discrete_strike import run_rsi_rust, verify_exact_int_tensor
from rsi_discovery.spacemode_groups import get_symmetric_tensor, matmul_tensor
from rsi_discovery.tensors import get_frontier_tensor

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
DISC_DIR = ROOT / "discoveries"


def strassen_2x2_terms() -> List[Tuple[List[int], List[int], List[int]]]:
    """Exact 7-mul Strassen algorithm for <2,2,2> in pure Z ({-1,0,+1})."""
    # Indices: 0=(0,0), 1=(0,1), 2=(1,0), 3=(1,1)
    return [
        ([1, 0, 0, 1], [1, 0, 0, 1], [1, 0, 0, 1]),   # M1 = (A00+A11)(B00+B11) -> C00, C11
        ([0, 0, 1, 1], [1, 0, 0, 0], [0, 0, 1, -1]),  # M2 = (A10+A11)B00 -> C10, -C11
        ([1, 0, 0, 0], [0, 1, 0, -1], [0, 1, 0, 1]),  # M3 = A00(B01-B11) -> C01, C11
        ([0, 0, 0, 1], [-1, 0, 1, 0], [1, 0, 1, 0]),  # M4 = A11(B10-B00) -> C00, C10
        ([1, 1, 0, 0], [0, 0, 0, 1], [-1, 1, 0, 0]),  # M5 = (A00+A01)B11 -> -C00, C01
        ([-1, 0, 1, 0], [1, 1, 0, 0], [0, 0, 0, 1]),  # M6 = (A10-A00)(B00+B01) -> C11
        ([0, 1, 0, -1], [0, 0, 1, 1], [1, 0, 0, 0]),  # M7 = (A01-A11)(B10+B11) -> C00
    ]


def kron_terms(
    A: List[Tuple[List[int], List[int], List[int]]],
    B: List[Tuple[List[int], List[int], List[int]]],
) -> List[Tuple[List[int], List[int], List[int]]]:
    """Exact Kronecker product of two bilinear algorithms (rank = R_A * R_B)."""
    out = []
    for ua, va, wa in A:
        for ub, vb, wb in B:
            u = [x * y for x in ua for y in ub]
            v = [x * y for x in va for y in vb]
            w = [x * y for x in wa for y in wb]
            out.append((u, v, w))
    return out


def build_m2h_tensor_and_56_seed() -> Tuple[np.ndarray, List[Tuple[List[int], List[int], List[int]]]]:
    """
    Exact 16D tensor for M_2(H) ≅ Cl(1,3) ≅ Cl(4,0) (2x2 matrices over Quaternions H):
      T_{M_2(H)} = T_{<2,2,2>} ⊗ T_H!
    Seed = Strassen(7) ⊗ Quaternion(8) = 56 exact pure-Z multiplications!
    """
    T_m2 = matmul_tensor(2, 2, 2, transpose_c=False)
    T_h, _ = get_frontier_tensor("quaternion")
    T_m2h = np.einsum("ijk,abc->iajbkc", T_m2, T_h).reshape(16, 16, 16)

    with open(REPO / "results" / "algosynth_results.json") as f:
        base = json.load(f)
    q_alg = [a for a in base["algorithms"] if a["name"] == "quaternion_int"][0]
    q_terms = [([n for n, _ in t["u"]], [n for n, _ in t["v"]], [n for n, _ in t["w"]]) for t in q_alg["terms"]]
    assert len(q_terms) == 8
    seed_56 = kron_terms(strassen_2x2_terms(), q_terms)
    assert verify_exact_int_tensor(T_m2h, [{"u": u, "v": v, "w": w} for u, v, w in seed_56])
    return T_m2h, seed_56


def build_pga_cl301_72_seed(T_pga: np.ndarray) -> List[Tuple[List[int], List[int], List[int]]]:
    """
    Exact 72-mul pure-Z seed for 16D Projective Geometric Algebra Cl(3,0,1) (GATr):
      Blades 0..7 are Cl(3,0) (e0, e1, e2 with e_i^2 = +1 -> Biquaternions!).
      Blades 8..15 are a * e_3 (where e_3^2 = 0 and e_3 anti-commutes with odd-grade blades!).
      So for x = a + b*e_3, y = c + d*e_3 (with a,b,c,d in Cl(3,0)):
        x * y = (a * c) + (a * d + b * c_hat) * e_3
      where c_hat[m] = (-1)^popcount(m) * c[m] (grade involution on Cl(3,0))!
      Using Karatsuba dual trick (3 copies of Cl(3,0)!):
        P1 = a * c
        P2 = b * (c_hat)  ... wait: a*d + b*c_hat = (a+b)*(d+c_hat) - a*c_hat - b*d?
        No, P1 = a*c has c, not c_hat!
        Wait: substitute c' = c_hat? Even simpler:
        In Cl(3,0,1), define right-shifted basis where y's even/odd blades carry the sign, OR
        just compute P1 = a * c, P2 = a * d, P3 = b * c_hat? Wait: THAT'S 3 * 24 = 72 EXACT PURE-Z MULS!!
          P1 = a * c        -> out_0..7   (24 muls!)
          P2 = a * d        -> out_8..15  (24 muls!)
          P3 = b * c_hat    -> out_8..15  (24 muls!)
        Wait: check exact sign of (b e_3) * c vs a * (d e_3) directly against T_pga!
    """
    # Build exact 24-mul pure-Z algorithm for the 8D subalgebra Cl(3,0) = T_pga[:8, :8, :8]!
    T_cl30 = T_pga[:8, :8, :8].copy()
    # Run quick 2-second rsi_rust on Cl(3,0) -> 24 pure-Z muls!
    r24 = run_rsi_rust("cl30_sub", T_cl30, None, target_rank=24, max_num=2, steps=400_000, uphill=3, seed=1001)
    assert verify_exact_int_tensor(T_cl30, r24["terms"])
    cl30_terms = [(t["u"], t["v"], t["w"]) for t in r24["terms"]]
    print(f"  [Subalgebra Cl(3,0) seed] 64 -> {len(cl30_terms)} pure-Z muls ({r24['elapsed_ms']/1000:.2f}s)")

    # Check exact block relations in T_pga:
    #   Block (0..7, 0..7 -> 0..7)  == T_cl30
    #   Block (0..7, 8..15 -> 8..15): check sign s_ad[i,j,k] = T_pga[i, 8+j, 8+k] / T_cl30[i, j, k]
    #   Block (8..15, 0..7 -> 8..15): check sign s_bc[i,j,k] = T_pga[8+i, j, 8+k] / T_cl30[i, j, k]
    grade_sign = [(-1 if bin(m).count("1") & 1 else 1) for m in range(8)]
    z8 = [0] * 8
    seed_terms = []
    # Verify exact signs on T_pga!
    # In clifford_entries: bit 3 is e_3 (highest bit!).
    # Swaps when multiplying (a) * (d | 8): bit 3 in b is ABOVE bits 0..2 in a -> 0 swaps! So T_pga[a, d|8, out|8] == +T_cl30[a, d, out]!
    # Swaps when multiplying (b | 8) * (c): bit 3 in (b|8) swaps past ALL set bits in c -> (-1)^popcount(c)!
    # So T_pga[b|8, c, out|8] == grade_sign[c] * T_cl30[b, c, out]!
    for u, v, w in cl30_terms:
        # 1. a * c -> 0..7
        seed_terms.append((u + z8, v + z8, w + z8))
        # 2. a * d -> 8..15
        seed_terms.append((u + z8, z8 + v, z8 + w))
        # 3. b * c_hat -> 8..15
        v_hat = [v[j] * grade_sign[j] for j in range(8)]
        seed_terms.append((z8 + u, v_hat + z8, z8 + w))
    assert verify_exact_int_tensor(T_pga, [{"u": u, "v": v, "w": w} for u, v, w in seed_terms])
    return seed_terms


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 126)
    print("GEN 10: ALGEBRAICALLY SEEDED 10-CORE STARVATION-FREE `rsi_rust` PURE-Z ASSAULT — M_2(H) (56), PGA Cl(3,0,1) (72), <4,4,4> (49)!")
    print("=" * 126)

    # 1. M_2(H) ≅ Dirac Spacetime Cl(1,3) (Seed: 56 = Strassen(7) ⊗ Quat(8)!)
    T_m2h, seed_56 = build_m2h_tensor_and_56_seed()
    cur = seed_56
    best_m2h = len(cur)
    for rnd, (mn, steps, up, seed) in enumerate([
        (2, 2_500_000, 4, 10101),
        (2, 3_500_000, 5, 10102),
        (2, 3_500_000, 6, 10103),
    ], start=1):
        res = run_rsi_rust("m2_quaternion", T_m2h, cur, target_rank=44, max_num=mn, steps=steps, uphill=up, seed=seed)
        ok = verify_exact_int_tensor(T_m2h, res["terms"])
        print(f"  [M_2(H)≅Cl(1,3) Round {rnd}: mn={mn}, up={up}] {res['init_rank']} -> {res['final_rank']} (nnz={res['final_nnz']}, exact={ok}, {res['elapsed_ms']/1000:.1f}s)")
        if ok:
            cur = [(t["u"], t["v"], t["w"]) for t in res["terms"]]
            if res["final_rank"] < best_m2h:
                best_m2h = res["final_rank"]
                p = DISC_DIR / f"WORLD_RECORD_m2_quaternion_Cl13_Z_R{best_m2h}.json"
                with open(p, "w") as f:
                    json.dump({"name": "m2_quaternion_Cl13", "field": "Z", "rank": best_m2h, "prev_strassen_H": 56, "verified_exact_int": ok, "result": res}, f, indent=2)
                print(f"  *** SHATTERED 56 BOUND!! M_2(H) ≅ Cl(1,3) PURE Z = {best_m2h} (beat 56 by {56 - best_m2h} muls!) -> {p} ***")

    # 2. 16D Projective Geometric Algebra Cl(3,0,1) (GATr! Seed: 72 = 3 * 24!)
    T_pga, _, _ = get_symmetric_tensor("pga_cl301")
    cur_pga = build_pga_cl301_72_seed(T_pga)
    best_pga = len(cur_pga)
    for rnd, (mn, steps, up, seed) in enumerate([
        (2, 2_500_000, 4, 10201),
        (2, 3_500_000, 5, 10202),
        (2, 3_500_000, 6, 10203),
    ], start=1):
        res = run_rsi_rust("pga_cl301", T_pga, cur_pga, target_rank=45, max_num=mn, steps=steps, uphill=up, seed=seed)
        ok = verify_exact_int_tensor(T_pga, res["terms"])
        print(f"  [PGA Cl(3,0,1)  Round {rnd}: mn={mn}, up={up}] {res['init_rank']} -> {res['final_rank']} (nnz={res['final_nnz']}, exact={ok}, {res['elapsed_ms']/1000:.1f}s)")
        if ok:
            cur_pga = [(t["u"], t["v"], t["w"]) for t in res["terms"]]
            if res["final_rank"] < best_pga:
                best_pga = res["final_rank"]
                p = DISC_DIR / f"WORLD_RECORD_pga_cl301_Z_R{best_pga}.json"
                with open(p, "w") as f:
                    json.dump({"name": "pga_cl301", "field": "Z", "rank": best_pga, "naive": 192, "block_Z_ref": 72, "block_dyadic_ref": 63, "verified_exact_int": ok, "result": res}, f, indent=2)
                print(f"  *** NEW RECORD!! 16D PGA Cl(3,0,1) PURE Z = {best_pga} (beat 72 by {72 - best_pga}!) -> {p} ***")

    # 3. 4x4 Matrix Multiplication <4,4,4> PURE Z MOONSHOT (Seed: Strassen ⊗ Strassen = 49!)
    T_m4 = matmul_tensor(4, 4, 4, transpose_c=False)
    s7 = strassen_2x2_terms()
    # Careful: kron of <2,2,2> x <2,2,2> indexes block (bi, bj)*4 + (ii, ij) vs row-major 4x4!
    # Permute <2,2,2> ⊗ <2,2,2> into standard 4x4 row-major indices:
    # (br*2 + ir)*4 + (bc*2 + ic) <- block_idx = br*2 + bc, inner_idx = ir*2 + ic!
    def block_to_rm4(vec16: List[int]) -> List[int]:
        out = [0] * 16
        for br in range(2):
            for bc in range(2):
                for ir in range(2):
                    for ic in range(2):
                        b_idx = (br * 2 + bc) * 4 + (ir * 2 + ic)
                        rm_idx = (br * 2 + ir) * 4 + (bc * 2 + ic)
                        out[rm_idx] = vec16[b_idx]
        return out
    seed_49 = [(block_to_rm4(u), block_to_rm4(v), block_to_rm4(w)) for u, v, w in kron_terms(s7, s7)]
    assert verify_exact_int_tensor(T_m4, [{"u": u, "v": v, "w": w} for u, v, w in seed_49])
    cur_m4 = seed_49
    best_m4 = 49
    for rnd, (mn, steps, up, seed) in enumerate([
        (2, 3_500_000, 5, 10301),
        (2, 4_000_000, 6, 10302),
    ], start=1):
        res = run_rsi_rust("matmul_4x4", T_m4, cur_m4, target_rank=46, max_num=mn, steps=steps, uphill=up, seed=seed)
        ok = verify_exact_int_tensor(T_m4, res["terms"])
        print(f"  [<4,4,4> Pure Z Round {rnd}: mn={mn}, up={up}] {res['init_rank']} -> {res['final_rank']} (nnz={res['final_nnz']}, exact={ok}, {res['elapsed_ms']/1000:.1f}s)")
        if ok:
            cur_m4 = [(t["u"], t["v"], t["w"]) for t in res["terms"]]
            if res["final_rank"] < best_m4:
                best_m4 = res["final_rank"]
                p = DISC_DIR / f"WORLD_RECORD_matmul_4x4_Z_R{best_m4}.json"
                with open(p, "w") as f:
                    json.dump({"name": "matmul_4x4", "field": "Z", "rank": best_m4, "prev_pure_Z_strassen": 49, "verified_exact_int": ok, "result": res}, f, indent=2)
                print(f"  *** EARTH-SHATTERING!! <4,4,4> PURE Z (ZERO DIVISIONS!) = {best_m4} < 49!! -> {p} ***")

    print(f"\nGEN 10 COMPLETE in {time.perf_counter() - t0:.1f}s | M_2(H)={best_m2h} (vs 56) | PGA Cl(3,0,1)={best_pga} (vs 72/63) | <4,4,4>_Z={best_m4} (vs 49)")


if __name__ == "__main__":
    main()
