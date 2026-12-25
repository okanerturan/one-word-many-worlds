#!/usr/bin/env python3
"""
Grand Slam Frontier Strike (Peirce -> F_2/Z3-Lift & Deep Flip -> 21, Toom-3 BN254 -> 5, Swept F_2->Z)!
=======================================================================================================
1. Runs `f2_flip` (collecting 48 diverse skeletons!) -> Z3 PB-SAT exact `{-1,0,+1}` lifting DIRECTLY
   inside the machine-discovered Peirce basis for:
     - Biquaternions / Pauli Cl(3,0) (Peirce = M_2(C), 32 nnz): hunting exact rank 21 (-67.2%)!
     - Split-Octonions O_s           (Peirce = Zorn,  32 nnz): hunting exact rank 21 (2025 world record!) or 20!
2. Runs symmetric-auto-detected `continuous_synth` on `poly2_fp3_rat`: hunting exact Toom-3 rank 5
   (dropping Ethereum BN254 F_{p^12} R1CS from 144 -> 45 = -68.8%!).
3. Runs multi-skeleton `f2_flip` (48 diverse skeletons!) -> Z3 PB-SAT sign-lifting on:
     - Octonions O (rank 29, 28 over pure {-1,0,+1} Z!)
     - 7D Cross Product (rank 22, 21, 20 over pure {-1,0,+1} Z!)
     - Dual Quaternions (rank 23, 22 over pure {-1,0,+1} Z!)
"""

from __future__ import annotations

import copy
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from benchmarks.f2_lift_hunt import F2_BIN, z3_sign_lift
from owmw.algo_compiler import benchmark_bn254_zk_tower, benchmark_matrix_algebra
from owmw.algosynth import (
    BilinearSpec,
    DiscoveredAlgorithm,
    Rat,
    _count_additions_and_cse,
    build_frontier_specs,
    discover_algorithm,
    verify_algorithm_z3_and_noncomm,
)
from owmw.continuous_synth import synthesize_continuous_exact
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

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"


def build_peirce_transform(spec: BilinearSpec):
    d = spec.du
    T = _tensor_dense(spec)
    one = find_identity_q(T)
    e1 = find_nontrivial_idempotent_z3(T, one)
    e2 = [one[i] - e1[i] for i in range(d)]
    L1, R1 = _left_mul_mat(T, e1), _right_mul_mat(T, e1)
    L2, R2 = _left_mul_mat(T, e2), _right_mul_mat(T, e2)
    basis_cols, block_dims = [], {}
    for bname, Pmat in [("A_11", _mat_mul_q(L1, R1)), ("A_12", _mat_mul_q(L1, R2)),
                        ("A_21", _mat_mul_q(L2, R1)), ("A_22", _mat_mul_q(L2, R2))]:
        bcols = _col_space_basis_q(Pmat)
        block_dims[bname] = len(bcols)
        basis_cols.extend(bcols)
    P = [[basis_cols[c][r] for c in range(d)] for r in range(d)]
    P_inv = _mat_inv_q(P)
    raw_tp, lcm_t = [], 1
    for a in range(d):
        for b in range(d):
            prod = [Rat(0) for _ in range(d)]
            for i in range(d):
                if P[i][a] == 0: continue
                for j in range(d):
                    if P[j][b] == 0: continue
                    pij = P[i][a] * P[j][b]
                    for k in range(d):
                        if T[i][j][k] != 0:
                            prod[k] += pij * T[i][j][k]
            for c in range(d):
                val = sum((P_inv[c][k] * prod[k] for k in range(d)), Rat(0))
                if val != 0:
                    raw_tp.append((a, b, c, val))
                    lcm_t = math.lcm(lcm_t, val.denominator)
    scale = Rat(lcm_t)
    g_num = 0
    for _, _, _, v in raw_tp:
        g_num = math.gcd(g_num, abs((v * scale).numerator))
    eff_scale = scale / Rat(g_num) if g_num > 1 else scale
    T_peirce = [(a, b, c, v * eff_scale) for a, b, c, v in raw_tp]
    peirce_spec = BilinearSpec(
        name=f"{spec.name}_peirce_inner", title=f"{spec.title} [Peirce]",
        du=d, dv=d, dw=d, entries=T_peirce, naive_rank=len(T_peirce),
        literature_best=spec.literature_best, target_rank=20, mode="int", max_num=1,
    )
    return e1, block_dims, P, P_inv, eff_scale, peirce_spec


def pullback_and_certify(spec: BilinearSpec, inner_terms, P, P_inv, eff_scale, elapsed_ms: float) -> DiscoveredAlgorithm:
    d = spec.du
    pulled = []
    for u_p, v_p, w_p in inner_terms:
        u_orig = [sum((P_inv[a][i] * u_p[a] for a in range(d)), Rat(0)) for i in range(d)]
        v_orig = [sum((P_inv[b][j] * v_p[b] for b in range(d)), Rat(0)) for j in range(d)]
        w_orig = [sum((P[k][c] * w_p[c] for c in range(d)), Rat(0)) / eff_scale for k in range(d)]
        for vec in (u_orig, v_orig):
            ld = 1
            for r in vec: ld = math.lcm(ld, r.denominator)
            if ld > 1:
                for idx in range(d): vec[idx] *= ld
                for idx in range(d): w_orig[idx] /= ld
            g = 0
            for r in vec: g = math.gcd(g, abs(r.numerator))
            if g > 1:
                for idx in range(d): vec[idx] /= g
                for idx in range(d): w_orig[idx] *= g
            first = next((r for r in vec if r != 0), Rat(1))
            if first < 0:
                for idx in range(d): vec[idx] = -vec[idx]
                for idx in range(d): w_orig[idx] = -w_orig[idx]
        pulled.append((u_orig, v_orig, w_orig))

    z3_ok, nc_ok, req_p, gsum = verify_algorithm_z3_and_noncomm(spec, pulled)
    raw_adds, cse_adds = _count_additions_and_cse(pulled, d)
    nnz = sum(sum(1 for x in vec if x != 0) for t in pulled for vec in t)
    mode_tag = "int" if not req_p else ("dyadic" if req_p == [2] else "rat")
    return DiscoveredAlgorithm(
        name=f"{spec.name}_peirce",
        title=f"{spec.title.replace('Pure Z', 'Peirce Z[1/2]')}",
        mode=mode_tag, du=d, dv=d, dw=d, init_rank=spec.naive_rank, final_rank=len(pulled),
        init_nnz=len(spec.entries) * 3, final_nnz=nnz, steps_searched=0, elapsed_ms=elapsed_ms,
        terms=pulled, z3_proved=z3_ok, noncomm_matrix_safe=nc_ok, required_primes_invertible=req_p,
        guard_summary=gsum, literature_best=spec.literature_best,
        additions_count=raw_adds, cse_additions_count=cse_adds,
    )


def f2_lift_search(spec: BilinearSpec, target_rank: int, steps: int = 1_500_000, top_k: int = 48, seed: int = 9100):
    lines = [
        f"name {spec.name}", f"dims {spec.du} {spec.dv} {spec.dw}",
        f"target_rank {target_rank}", f"steps {steps}", "workers 10", f"top_k {top_k}", f"seed {seed}",
    ]
    for i, j, k, c in spec.entries:
        lines.append(f"e {i} {j} {k} {c.numerator}")
    proc = subprocess.run([str(F2_BIN)], input="\n".join(lines) + "\n", text=True, capture_output=True, check=True)
    res = json.loads(proc.stdout.strip())
    for sol in res["solutions"]:
        f2_t = [(t[0], t[1], t[2]) for t in sol["terms"]]
        if len(f2_t) > target_rank:
            continue
        lifted = z3_sign_lift(spec, f2_t, timeout_ms=2500)
        if lifted is not None:
            return lifted, res
    return None, res


def main() -> None:
    t0 = time.perf_counter()
    specs = {s.name: s for s in build_frontier_specs(fast_mode=False)}
    wins: Dict[str, Any] = {}

    print("=" * 124)
    print("GRAND SLAM 1: PEIRCE BASIS -> F_2 BITMASK FLIP-GRAPH -> Z3 PB-SAT EXACT LIFT -> PULLBACK -> Z3 PROOF!")
    print("=" * 124)
    for sname, try_ranks, mat_n in [
        ("biquaternion_pauli_int", [21, 20], 512),
        ("split_octonion_int",     [21, 20], 384),
    ]:
        spec = copy.deepcopy(specs[sname])
        e1, bdims, P, P_inv, eff_scale, p_spec = build_peirce_transform(spec)
        for tr in try_ranks:
            t1 = time.perf_counter()
            lifted, res = f2_lift_search(p_spec, target_rank=tr, steps=1_800_000, top_k=48, seed=9200 + tr)
            dt_ms = (time.perf_counter() - t1) * 1000.0
            if lifted is not None:
                alg = pullback_and_certify(spec, lifted, P, P_inv, eff_scale, dt_ms)
                blas = benchmark_matrix_algebra(alg, spec.entries, mat_n=mat_n, repeats=7) if (alg.z3_proved and alg.noncomm_matrix_safe) else None
                print(
                    f"  BOOM!! {sname:24s} PEIRCE+F2LIFT: {alg.init_rank} -> {alg.final_rank} (-{100*(1-alg.final_rank/alg.init_rank):.1f}%) "
                    f"in {dt_ms/1000:.2f}s | Z3={alg.z3_proved} | MatSafe={alg.noncomm_matrix_safe} | {alg.guard_summary}"
                )
                if blas:
                    print(f"    -> REAL APPLE SILICON BLAS ({blas['matrix_size']}): {blas['schoolbook_ms']}ms -> {blas['discovered_ms']}ms ({blas['real_blas_speedup']}x REAL speedup!)")
                wins[f"{sname}_peirce_r{alg.final_rank}"] = {
                    "algorithm": alg.to_dict(),
                    "peirce_meta": {"discovered_idempotent": [str(x) for x in e1], "peirce_block_dims": bdims, "peirce_tensor_nnz": len(p_spec.entries)},
                    "blas": blas,
                }
            else:
                print(
                    f"  {sname:24s} Peirce @ target {tr:2d} (best F_2={res['best_f2_rank']:2d}, {len(res['solutions'])} skeletons, {dt_ms/1000:.2f}s): no Z-lift"
                )

    print("\n" + "=" * 124)
    print("GRAND SLAM 2: AUTO-SYMMETRIC TOOM-3 BN254 F_{p^3} (9 -> 5) -> REAL BN254 F_{p^12} (144 -> 45 R1CS!)")
    print("=" * 124)
    p2_spec = copy.deepcopy(specs["poly2_fp3_rat"])
    alg_toom3 = synthesize_continuous_exact(
        p2_spec, target_rank=5, lattice_max=2, max_denom=12, restarts=64, workers=8, max_nfev=260, base_seed=5678
    )
    if alg_toom3 is not None:
        print(
            f"  BOOM!! poly2_fp3_rat: 9 -> {alg_toom3.final_rank} (-{100*(1-alg_toom3.final_rank/9):.1f}%) in {alg_toom3.elapsed_ms/1000:.2f}s | "
            f"Z3={alg_toom3.z3_proved} | MatSafe={alg_toom3.noncomm_matrix_safe} | {alg_toom3.guard_summary}"
        )
        alg_fp2 = discover_algorithm(specs["complex_fp2"])
        zk_toom3 = benchmark_bn254_zk_tower(alg_fp2, alg_toom3, trials=200)
        print(
            f"    -> REAL ETHEREUM BN254 TOOM-3 TOWER: F_p^2: {zk_toom3['fp2_r1cs']} | F_p^6: {zk_toom3['fp6_r1cs']} | "
            f"F_p^12: {zk_toom3['fp12_r1cs_schoolbook']} -> {zk_toom3['fp12_r1cs_discovered']} (-{zk_toom3['fp12_r1cs_reduction_pct']}%!) | "
            f"254-bit bit-exact={zk_toom3['trials_bit_exact']}"
        )
        wins["poly2_fp3_rat"] = {"algorithm": alg_toom3.to_dict(), "bn254_zk_toom3": zk_toom3}
    else:
        print("  poly2_fp3_rat: no rank-5 snap in 64 restarts")

    print("\n" + "=" * 124)
    print("GRAND SLAM 3: MULTI-SKELETON (48 DIVERSE) F_2 -> Z3 PB-SAT LIFTING ON OCTONIONS / CROSS7D / DUAL-QUAT")
    print("=" * 124)
    for sname, try_ranks in [
        ("octonion_int",        [29, 28]),
        ("cross7d_int",         [22, 21, 20]),
        ("dual_quaternion_int", [23, 22]),
    ]:
        spec = specs[sname]
        for tr in try_ranks:
            t1 = time.perf_counter()
            lifted, res = f2_lift_search(spec, target_rank=tr, steps=1_000_000, top_k=48, seed=9400 + tr)
            dt_ms = (time.perf_counter() - t1) * 1000.0
            if lifted is not None:
                z3_ok, nc_ok, req_p, gsum = verify_algorithm_z3_and_noncomm(spec, lifted)
                print(
                    f"  BOOM!! {sname:24s} PURE {{-1,0,+1}} Z LIFT: {spec.naive_rank} -> {len(lifted)} in {dt_ms/1000:.2f}s | "
                    f"Z3={z3_ok} | MatSafe={nc_ok} | {gsum}"
                )
                if z3_ok:
                    wins[f"{sname}_f2lift_r{len(lifted)}"] = {
                        "name": sname, "final_rank": len(lifted), "z3_proved": z3_ok,
                        "noncomm_matrix_safe": nc_ok, "guard": gsum, "elapsed_ms": dt_ms,
                        "terms": [
                            {"u": [[x.numerator, 1] for x in u], "v": [[x.numerator, 1] for x in v], "w": [[x.numerator, 1] for x in w]}
                            for u, v, w in lifted
                        ],
                    }
            else:
                print(f"  {sname:24s} @ target {tr:2d} (best F_2={res['best_f2_rank']:2d}, {len(res['solutions'])} skeletons, {dt_ms/1000:.2f}s): no lift")

    out_p = RESULTS_DIR / "grand_slam_results.json"
    with open(out_p, "w") as f:
        json.dump(wins, f, indent=2)
    print(f"\nGrand Slam finished in {time.perf_counter() - t0:.2f}s -> {out_p}")


if __name__ == "__main__":
    main()
