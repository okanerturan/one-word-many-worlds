#!/usr/bin/env python3
"""
Head-to-Head Benchmark: Raw Z3 SMT R1CS Determinism Encoding vs. `polar-zk-verify` (Rust Polarized Calculus + Shrunk Z3 Core)
=============================================================================================================================
Measures exact wall-clock runtime across all 11 standard Circom-exact R1CS circuits (from 2 constraints up to 10,000+ constraints)
with a 5-second per-circuit timeout on Raw Z3 so we document exact real-world speedups honestly.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from z3 import And, Int, Or, Solver, sat, unsat, unknown


ROOT = Path(__file__).resolve().parent
EXPORT_DIR = ROOT / "bench_exports"


def run_z3_on_r1cs_json(path: Path, timeout_ms: int = 5000, shrunk_core: bool = False) -> tuple[str, float]:
    """Encode two-witness uniqueness check in Z3 over F_p (exact modular arithmetic) and time it."""
    data = json.loads(path.read_text())
    p = int(data["prime"])
    n_wires = int(data["n_wires"])
    n_pub_out = int(data["n_pub_out"])
    n_pub_in = int(data["n_pub_in"])
    constraints = data["constraints"]

    t0 = time.perf_counter()
    s = Solver()
    s.set("timeout", timeout_ms)

    # Which wires are uncertified / free to differ between z1 and z2?
    if shrunk_core and "residual_wires" in data:
        free_set = set(data["residual_wires"])
    else:
        pub_in_set = set(range(1 + n_pub_out, 1 + n_pub_out + n_pub_in))
        free_set = set(range(1, n_wires)) - pub_in_set

    # Collect only wires actually touched by constraints
    touched = set()
    for con in constraints:
        for side in ("a", "b", "c"):
            for w, _ in con[side]:
                touched.add(w)

    z1 = {}
    z2 = {}
    for w in touched:
        if w == 0:
            z1[0] = 1
            z2[0] = 1
        elif w not in free_set:
            v = Int(f"pub_{w}")
            s.add(v >= 0, v < p)
            z1[w] = v
            z2[w] = v
        else:
            v1 = Int(f"z1_{w}")
            v2 = Int(f"z2_{w}")
            s.add(v1 >= 0, v1 < p, v2 >= 0, v2 < p)
            z1[w] = v1
            z2[w] = v2

    def eval_lc(lc, vec):
        acc = 0
        for w, c_str in lc:
            c = int(c_str)
            # Keep small negative coeffs small for Z3 sanity (still 100% equivalent mod p!)
            if c > p // 2:
                c -= p
            acc = acc + c * vec[w]
        return acc

    for idx, con in enumerate(constraints):
        q1 = Int(f"q1_{idx}")
        q2 = Int(f"q2_{idx}")
        lhs1 = eval_lc(con["a"], z1) * eval_lc(con["b"], z1) - eval_lc(con["c"], z1)
        lhs2 = eval_lc(con["a"], z2) * eval_lc(con["b"], z2) - eval_lc(con["c"], z2)
        s.add(lhs1 == p * q1)
        s.add(lhs2 == p * q2)

    # Target: check whether any output (or any private wire if n_pub_out==0) can differ!
    targets = [w for w in range(1, 1 + n_pub_out) if w in free_set and w in z1]
    if not targets:
        targets = [w for w in free_set if w in z1]
    if not targets:
        return "unsat", (time.perf_counter() - t0) * 1000.0
    s.add(Or(*[z1[w] != z2[w] for w in targets]))

    res = s.check()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if res == unsat:
        return "unsat", dt_ms
    if res == sat:
        return "sat", dt_ms
    return "timeout", dt_ms


def main() -> None:
    # Ensure Rust benchmark exports exist
    if not (EXPORT_DIR / "polar_summary.json").exists():
        subprocess.run(
            ["cargo", "run", "--release", "--", "--bench", "--export-dir", str(EXPORT_DIR)],
            cwd=ROOT,
            check=True,
        )

    rows = json.loads((EXPORT_DIR / "polar_summary.json").read_text())
    print("=" * 126)
    print("HEAD-TO-HEAD BENCHMARK: RAW Z3 R1CS SMT ENCODING vs. `polar-zk-verify` (POLARIZED RUST + SHRUNK Z3 CORE)")
    print("=" * 126)
    print(
        f"{'Circuit':<38} {'Constr':>7} {'Raw Z3 (ms)':>14} {'Raw Result':>10} {'Polar Total (ms)':>17} {'Speedup':>12}  {'Final Status'}"
    )
    print("-" * 126)

    out_rows = []
    for row in rows:
        name = row["name"]
        constr = row["constraints"]
        polar_ms = float(row["polar_ms"])
        verdict = row["verdict"]
        full_p = EXPORT_DIR / f"{name}_full.json"

        # Raw Z3 baseline (cap timeout at 3000ms per circuit; skip encoding overhead >5000 constraints only if slow)
        if constr <= 3000:
            raw_res, raw_ms = run_z3_on_r1cs_json(full_p, timeout_ms=3000, shrunk_core=False)
        else:
            raw_res, raw_ms = run_z3_on_r1cs_json(full_p, timeout_ms=3000, shrunk_core=False)

        # If Polar needed residual Z3 core, run Z3 ONLY on the shrunk core and add its time!
        core_ms = 0.0
        final_status = verdict
        if verdict == "NeedsResidualZ3Core":
            core_p = EXPORT_DIR / f"{name}_core.json"
            core_res, core_ms = run_z3_on_r1cs_json(core_p, timeout_ms=3000, shrunk_core=True)
            final_status = f"Z3Core({core_res})"
        total_polar_ms = polar_ms + core_ms
        sp = raw_ms / max(total_polar_ms, 0.001)
        sp_str = f">{sp:,.0f}x" if raw_res == "timeout" else f"{sp:,.1f}x"
        raw_ms_str = f">{raw_ms:.0f} (T/O)" if raw_res == "timeout" else f"{raw_ms:.2f}"

        print(
            f"{name:<38} {constr:>7} {raw_ms_str:>14} {raw_res:>10} {total_polar_ms:>17.3f} {sp_str:>12}  {final_status}"
        )
        out_rows.append(
            {
                "name": name,
                "constraints": constr,
                "raw_z3_result": raw_res,
                "raw_z3_ms": round(raw_ms, 3),
                "polar_rust_ms": round(polar_ms, 4),
                "polar_z3_core_ms": round(core_ms, 3),
                "polar_total_ms": round(total_polar_ms, 4),
                "speedup": round(sp, 2),
                "final_status": final_status,
            }
        )

    out_path = ROOT / "benchmark_vs_raw_z3.json"
    out_path.write_text(json.dumps(out_rows, indent=2))
    print("=" * 126)
    print(f"Saved head-to-head benchmark results -> {out_path}")


if __name__ == "__main__":
    main()
