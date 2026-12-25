//! `polar-zk-verify` CLI — Fast Defensive Formal R1CS Determinism Verifier
//!
//! Usage:
//!   polar-zk-verify --bench [--export-dir <dir>]
//!   polar-zk-verify <circuit.r1cs> [--export-core <out.json>]

use polar_zk_verify::polar::{export_circuit_json, verify_r1cs, Verdict};
use polar_zk_verify::r1cs::{build_benchmark_suite, R1csSystem};
use std::env;
use std::fs;
use std::path::Path;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() >= 2 && args[1] == "--bench" {
        let export_dir = if args.len() >= 4 && args[2] == "--export-dir" {
            Some(Path::new(&args[3]))
        } else {
            None
        };
        if let Some(d) = export_dir {
            fs::create_dir_all(d).expect("create export dir");
        }

        let suite = build_benchmark_suite();
        println!("===========================================================================================================================");
        println!("POLAR-ZK-VERIFY — EXACT POLARIZED (mu, delta) FORMAL R1CS VERIFIER BENCHMARK SUITE (256-BIT BN254 F_r, ZERO FLOAT TRUST)");
        println!("===========================================================================================================================");
        println!(
            "{:<38} {:>7} {:>7} {:>10} {:>10} {:>9}  {}",
            "Circuit", "Wires", "Constr", "Residual", "Time (ms)", "Accuracy", "Verdict"
        );
        println!("---------------------------------------------------------------------------------------------------------------------------");

        let mut json_rows = Vec::new();
        let mut all_ok = true;
        for (sys, expected_safe) in &suite {
            // Warmup + median of 5 runs for clean microsecond timing
            let mut rep = verify_r1cs(sys);
            let mut times = Vec::with_capacity(5);
            for _ in 0..5 {
                let r = verify_r1cs(sys);
                times.push(r.stats.elapsed_us);
                rep = r;
            }
            times.sort();
            let med_us = times[times.len() / 2];
            rep.stats.elapsed_us = med_us;

            let proved_safe = matches!(
                rep.verdict,
                Verdict::CertifiedFullyDeterministic | Verdict::CertifiedOutputDeterministic
            );
            let ok = proved_safe == *expected_safe;
            all_ok &= ok;

            println!(
                "{:<38} {:>7} {:>7} {:>4}w/{:<4}c {:>10.3} {:>9}  {:?}",
                rep.circuit_name,
                rep.stats.total_wires,
                rep.stats.total_constraints,
                rep.stats.residual_wires,
                rep.stats.residual_constraints,
                (med_us as f64) / 1000.0,
                if ok { "EXACT" } else { "MISMATCH" },
                rep.verdict
            );
            if !proved_safe {
                println!("    -> {}", rep.diagnostic_recommendation);
            }

            if let Some(d) = export_dir {
                let full_p = d.join(format!("{}_full.json", sys.name));
                fs::write(full_p, export_circuit_json(sys, None, None)).unwrap();
                if rep.verdict == Verdict::NeedsResidualZ3Core {
                    let core_p = d.join(format!("{}_core.json", sys.name));
                    fs::write(
                        core_p,
                        export_circuit_json(
                            sys,
                            Some(&rep.residual_constraint_ids),
                            Some(&rep.residual_wire_ids),
                        ),
                    )
                    .unwrap();
                }
            }

            json_rows.push(format!(
                "  {{\"name\": \"{}\", \"wires\": {}, \"constraints\": {}, \"residual_wires\": {}, \"residual_constraints\": {}, \"polar_ms\": {:.4}, \"verdict\": \"{:?}\", \"expected_safe\": {}}}",
                rep.circuit_name,
                rep.stats.total_wires,
                rep.stats.total_constraints,
                rep.stats.residual_wires,
                rep.stats.residual_constraints,
                (med_us as f64) / 1000.0,
                rep.verdict,
                expected_safe
            ));
        }

        if let Some(d) = export_dir {
            let summary = format!("[\n{}\n]\n", json_rows.join(",\n"));
            fs::write(d.join("polar_summary.json"), summary).unwrap();
        }
        assert!(all_ok, "One or more benchmark circuits mismatched expected verdict!");
        println!("===========================================================================================================================");
        println!("ALL {} BENCHMARK CIRCUITS VERIFIED WITH 100% ACCURACY!", suite.len());
        return;
    }

    if args.len() >= 2 {
        let p = Path::new(&args[1]);
        let sys = R1csSystem::from_circom_r1cs_file(p).unwrap_or_else(|e| {
            eprintln!("Error loading {:?}: {}", p, e);
            std::process::exit(1);
        });
        let rep = verify_r1cs(&sys);
        println!("Circuit:     {}", rep.circuit_name);
        println!("Wires/Cons:  {} wires, {} constraints", rep.stats.total_wires, rep.stats.total_constraints);
        println!(
            "Certified:   {} / {} wires (linear={}, bilinear={}, balbin={}, iszero={}, inv={})",
            rep.stats.certified_wires,
            rep.stats.total_wires,
            rep.stats.by_linear_echelon,
            rep.stats.by_bilinear_cascade,
            rep.stats.by_balanced_binary,
            rep.stats.by_iszero_rule,
            rep.stats.by_inverse_rule
        );
        println!("Residual:    {} wires, {} constraints", rep.stats.residual_wires, rep.stats.residual_constraints);
        println!("Time:        {:.3} ms", (rep.stats.elapsed_us as f64) / 1000.0);
        println!("Verdict:     {:?}", rep.verdict);
        println!("Guidance:    {}", rep.diagnostic_recommendation);
        if args.len() >= 4 && args[2] == "--export-core" {
            let json = export_circuit_json(
                &sys,
                Some(&rep.residual_constraint_ids),
                Some(&rep.residual_wire_ids),
            );
            fs::write(&args[3], json).expect("write core json");
        }
        return;
    }

    eprintln!("Usage:\n  polar-zk-verify --bench [--export-dir <dir>]\n  polar-zk-verify <circuit.r1cs> [--export-core <out.json>]");
    std::process::exit(2);
}
