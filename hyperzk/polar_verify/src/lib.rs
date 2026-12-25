pub mod fp256;
pub mod polar;
pub mod r1cs;

#[cfg(test)]
mod tests {
    use super::fp256::{FpCtx, U256};
    use super::polar::{verify_r1cs, Verdict};
    use super::r1cs::build_benchmark_suite;

    #[test]
    fn test_fp256_exact_arithmetic() {
        let fp = FpCtx::new(U256::BN254_FR);
        let a = U256::from_dec_str("123456789012345678901234567890123456789");
        let b = U256::from_dec_str("987654321098765432109876543210987654321");
        let inv_a = fp.inv(a);
        assert_eq!(fp.mul(a, inv_a), U256::ONE);
        let ab = fp.mul(a, b);
        assert_eq!(fp.mul(ab, inv_a), b);
        let half_b = fp.div2(b);
        assert_eq!(fp.add(half_b, half_b), b);
    }

    #[test]
    fn test_polarized_verifier_accuracy_on_entire_suite() {
        let suite = build_benchmark_suite();
        for (sys, expected_safe) in suite {
            let rep = verify_r1cs(&sys);
            let proved_safe = matches!(
                rep.verdict,
                Verdict::CertifiedFullyDeterministic | Verdict::CertifiedOutputDeterministic
            );
            assert_eq!(
                proved_safe, expected_safe,
                "Circuit {} mismatch: verdict={:?}, diag={}",
                sys.name, rep.verdict, rep.diagnostic_recommendation
            );
        }
    }
}
