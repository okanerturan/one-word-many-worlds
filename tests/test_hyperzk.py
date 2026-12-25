"""
End-to-end verification tests for `hyperzk`:
  1. Z3 SMT meta-proofs of the Polarized Midpoint-Difference (mu, delta) R1CS Calculus
  2. Rust `polar-zk-verify` unit tests, 11-circuit suite, AND real binary iden3/Circom `.r1cs` v1 parser round-trip
  3. Bit-exact Apple M5 Metal 4 GPU `m5_hyperzk_engine` (1M NTT + 262k Poseidon2 Merkle) & `m5_pairing_fp12_gpu` (65k BN254 & BLS12-381 Fp12)
"""

from __future__ import annotations

import json
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
POLAR_DIR = ROOT / "hyperzk" / "polar_verify"
METAL_DIR = ROOT / "hyperzk" / "metal_prover"


def write_sample_circom_r1cs_v1(path: Path) -> None:
    """Write a valid official iden3/Circom `.r1cs` v1 binary for `IsZero` (safe) on BN254 F_r."""
    p = 21888242871839275222246405745257275088548364400416034343698204186575808495617
    p_bytes = p.to_bytes(32, "little")
    one = (1).to_bytes(32, "little")
    neg1 = (p - 1).to_bytes(32, "little")

    # Wires: 0=ONE, 1=pub_out(out), 2=pub_in(x), 3=inv
    # Gate 1: (-x) * inv = out - 1
    # Gate 2: x * out = 0
    sec1 = (
        struct.pack("<I", 32)
        + p_bytes
        + struct.pack("<IIIIIIQ", 4, 1, 1, 0, 4, 2, 0)[:28]
    )
    # Exact iden3 section 1: fs(4) + prime(32) + nWires(4) + nPubOut(4) + nPubIn(4) + nPrvIn(4) + nLabels(8) + mConstraints(4)
    sec1 = (
        struct.pack("<I", 32)
        + p_bytes
        + struct.pack("<IIIIQI", 4, 1, 1, 0, 4, 2)
    )

    def enc_lc(terms):
        b = struct.pack("<I", len(terms))
        for wid, val in terms:
            b += struct.pack("<I", wid) + val
        return b

    sec2 = (
        enc_lc([(2, neg1)]) + enc_lc([(3, one)]) + enc_lc([(0, neg1), (1, one)])
        + enc_lc([(2, one)]) + enc_lc([(1, one)]) + enc_lc([])
    )

    blob = (
        b"r1cs"
        + struct.pack("<II", 1, 2)
        + struct.pack("<IQ", 1, len(sec1)) + sec1
        + struct.pack("<IQ", 2, len(sec2)) + sec2
    )
    path.write_bytes(blob)


class TestHyperZkPlatform(unittest.TestCase):
    def test_polarization_z3_meta_proofs(self):
        r = subprocess.run(
            ["python3", str(POLAR_DIR / "prove_polarization_theorems.py")],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("ALL 5 POLARIZATION META-THEOREMS FORMALLY PROVED `unsat`", r.stdout)
        meta = json.loads((POLAR_DIR / "polarization_meta_proofs.json").read_text())
        self.assertTrue(all(meta.values()))

    def test_polar_rust_tests_and_real_circom_r1cs_binary(self):
        r_test = subprocess.run(
            ["cargo", "test", "--release"],
            cwd=POLAR_DIR,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("test result: ok.", r_test.stdout)

        # Verify real iden3/Circom binary `.r1cs` v1 parsing + formal output determinism certification!
        with tempfile.TemporaryDirectory() as td:
            r1cs_path = Path(td) / "iszero_safe.r1cs"
            write_sample_circom_r1cs_v1(r1cs_path)
            bin_path = POLAR_DIR / "target" / "release" / "polar-zk-verify"
            r_cli = subprocess.run([str(bin_path), str(r1cs_path)], capture_output=True, text=True, check=True)
            self.assertIn("CertifiedOutputDeterministic", r_cli.stdout)

    def test_metal_prover_binaries_bit_exact(self):
        import platform
        if platform.system() != "Darwin":
            self.skipTest("Apple Silicon Metal GPU tests require macOS")
        b1 = METAL_DIR / "m5_hyperzk_engine"
        b2 = METAL_DIR / "m5_pairing_fp12_gpu"
        if not b1.exists():
            subprocess.run(
                ["clang++", "-O3", "-std=c++20", "-fobjc-arc", "-framework", "Metal", "-framework", "Foundation",
                 str(METAL_DIR / "m5_hyperzk_engine.mm"), "-o", str(b1)],
                check=True,
            )
        if not b2.exists():
            subprocess.run(
                ["clang++", "-O3", "-std=c++20", "-fobjc-arc", "-framework", "Metal", "-framework", "Foundation",
                 str(METAL_DIR / "m5_pairing_fp12_gpu.mm"), "-o", str(b2)],
                check=True,
            )
        r1 = subprocess.run([str(b1)], capture_output=True, text=True, check=True)
        self.assertIn("BIT-EXACT 1M/1M", r1.stdout)
        self.assertIn("END-TO-END SPEEDUP!", r1.stdout)
        r2 = subprocess.run([str(b2)], capture_output=True, text=True, check=True)
        self.assertIn("100% BIT-EXACT!", r2.stdout)
        self.assertIn("BLS12-381", r2.stdout)

    def test_hyperzk_paper_and_benchmark_artifacts_present(self):
        for rel in (
            "hyperzk/README.md",
            "hyperzk/polar_verify/benchmark_vs_raw_z3.json",
        ):
            p = ROOT / rel
            self.assertTrue(p.exists() and p.stat().st_size > 200, f"Missing {rel}")


if __name__ == "__main__":
    unittest.main()
