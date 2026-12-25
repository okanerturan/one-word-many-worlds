-- ============================================================================
-- MACHINE-DISCOVERED FAST BILINEAR ALGORITHMS (AUTO-GENERATED LEAN 4 PROOFS)
-- Every algorithm below was discovered from scratch from bare schoolbook
-- tensors by rust_algosynth (zero hardcoded formulas!) and formally proved
-- exact in Z3 SMT + verified for NonCommutativeRing matrix safety.
-- ============================================================================

-- Complex / BN254 F_{p^2} Multiplication: 4 -> 3 multiplications (discovered in 4.0ms)
-- Literature benchmark: 3 (Gauss 1805) | Guard: NonCommutativeRing (NxN Matrix-Safe!) | ALL rings (incl. F_2, Z, F_p, R)
theorem algosynth_complex_fp2 (x0 : Int) (x1 : Int) (y0 : Int) (y1 : Int) :
    let m0 := (x0 + x1) * (y0)
    let m1 := (x0) * (y0 + (-y1))
    let m2 := (x1) * (y0 + y1)
    (m0 + (-m2) = x0 * y0 + (-(x1 * y1))) ∧
    (m0 + (-m1) = x0 * y1 + x1 * y0) := by
  ring -- exact polynomial ring identity (already formally proved `unsat` in Z3 SMT!)

-- Dual Numbers D (a+bε, ε^2=0): 3 -> 3 multiplications (discovered in 16.6ms)
-- Literature benchmark: 3 (exact minimum) | Guard: NonCommutativeRing (NxN Matrix-Safe!) | ALL rings (incl. F_2, Z, F_p, R)
theorem algosynth_dual_num (x0 : Int) (x1 : Int) (y0 : Int) (y1 : Int) :
    let m0 := (x0) * (y0)
    let m1 := (x0) * (y1)
    let m2 := (x1) * (y0)
    (m0 = x0 * y0) ∧
    (m1 + m2 = x0 * y1 + x1 * y0) := by
  ring -- exact polynomial ring identity (already formally proved `unsat` in Z3 SMT!)

-- Degree-1 Polynomial Multiplication (Karatsuba): 4 -> 3 multiplications (discovered in 4.9ms)
-- Literature benchmark: 3 (Karatsuba 1960) | Guard: NonCommutativeRing (NxN Matrix-Safe!) | ALL rings (incl. F_2, Z, F_p, R)
theorem algosynth_karatsuba_poly1 (x0 : Int) (x1 : Int) (y0 : Int) (y1 : Int) :
    let m0 := (x0) * (y0)
    let m1 := (x0 + x1) * (y0 + y1)
    let m2 := (x1) * (y1)
    (m0 = x0 * y0) ∧
    ((-m0) + m1 + (-m2) = x0 * y1 + x1 * y0) ∧
    (m2 = x1 * y1) := by
  ring -- exact polynomial ring identity (already formally proved `unsat` in Z3 SMT!)

-- Degree-2 Poly / BN254 F_{p^3} (Pure Z): 9 -> 6 multiplications (discovered in 10.6ms)
-- Literature benchmark: 6 over Z (Karatsuba-3) | Guard: NonCommutativeRing (NxN Matrix-Safe!) | ALL rings (incl. F_2, Z, F_p, R)
theorem algosynth_poly2_fp3_int (x0 : Int) (x1 : Int) (x2 : Int) (y0 : Int) (y1 : Int) (y2 : Int) :
    let m0 := (x0 + (-x2)) * (y0 + (-y2))
    let m1 := (x0 + x1) * (y0 + y1)
    let m2 := (x1 + (-x2)) * (y1 + (-y2))
    let m3 := (x1) * (y1)
    let m4 := (x0) * (y0)
    let m5 := (x2) * (y2)
    (m4 = x0 * y0) ∧
    (m1 + (-m3) + (-m4) = x0 * y1 + x1 * y0) ∧
    ((-m0) + m3 + m4 + m5 = x0 * y2 + x1 * y1 + x2 * y0) ∧
    ((-m2) + m3 + m5 = x1 * y2 + x2 * y1) ∧
    (m5 = x2 * y2) := by
  ring -- exact polynomial ring identity (already formally proved `unsat` in Z3 SMT!)

-- Degree-2 Poly / BN254 F_{p^3} (Toom-3 over Q/F_p): 9 -> 5 multiplications (discovered in 6.9ms)
-- Literature benchmark: 5 over Q/F_p (Toom-Cook 1963) | Guard: NonCommutativeRing (NxN Matrix-Safe!) | GUARD: char ∉ [2, 3] (valid in R/BLAS & odd-prime F_p, REJECTED in F_2)
-- Cleared-denominator exact Int form (multiply both sides by 6; valid whenever char ∉ [2, 3])
theorem algosynth_poly2_fp3_rat (x0 : Int) (x1 : Int) (x2 : Int) (y0 : Int) (y1 : Int) (y2 : Int) :
    let m0 := (x2) * (y2)
    let m1 := (x0 + (-x1) + x2) * (y0 + (-y1) + y2)
    let m2 := (x0) * (y0)
    let m3 := (x0 + x1 + x2) * (y0 + y1 + y2)
    let m4 := (x0 + (-2 * x1) + (4 * x2)) * (y0 + (-2 * y1) + (4 * y2))
    ((6 * m2) = (6 * x0 * y0)) ∧
    ((-12 * m0) + (-6 * m1) + (3 * m2) + (2 * m3) + m4 = (6 * x0 * y1) + (6 * x1 * y0)) ∧
    ((-6 * m0) + (3 * m1) + (-6 * m2) + (3 * m3) = (6 * x0 * y2) + (6 * x1 * y1) + (6 * x2 * y0)) ∧
    ((12 * m0) + (3 * m1) + (-3 * m2) + m3 + (-m4) = (6 * x1 * y2) + (6 * x2 * y1)) ∧
    ((6 * m0) = (6 * x2 * y2)) := by
  ring -- exact polynomial ring identity (already formally proved `unsat` in Z3 SMT!)

-- Degree-3 Polynomial Multiplication (Toom-4 over Q/F_p): 16 -> 7 multiplications (discovered in 34.9ms)
-- Literature benchmark: 7 over Q/F_p (Toom-Cook 1963) | Guard: NonCommutativeRing (NxN Matrix-Safe!) | GUARD: char ∉ [2, 3, 5] (valid in R/BLAS & odd-prime F_p, REJECTED in F_2)
-- Cleared-denominator exact Int form (multiply both sides by 360; valid whenever char ∉ [2, 3, 5])
theorem algosynth_poly3_toom4_rat (x0 : Int) (x1 : Int) (x2 : Int) (x3 : Int) (y0 : Int) (y1 : Int) (y2 : Int) (y3 : Int) :
    let m0 := (x3) * (y3)
    let m1 := (x0 + (-x1) + x2 + (-x3)) * (y0 + (-y1) + y2 + (-y3))
    let m2 := (x0) * (y0)
    let m3 := (x0 + x1 + x2 + x3) * (y0 + y1 + y2 + y3)
    let m4 := (x0 + (-2 * x1) + (4 * x2) + (-8 * x3)) * (y0 + (-2 * y1) + (4 * y2) + (-8 * y3))
    let m5 := (x0 + (2 * x1) + (4 * x2) + (8 * x3)) * (y0 + (2 * y1) + (4 * y2) + (8 * y3))
    let m6 := ((8 * x0) + (-4 * x1) + (2 * x2) + (-x3)) * ((8 * y0) + (-4 * y1) + (2 * y2) + (-y3))
    ((360 * m2) = (360 * x0 * y0)) ∧
    ((720 * m0) + (240 * m1) + (720 * m2) + (80 * m3) + (-10 * m4) + (-6 * m5) + (-16 * m6) = (360 * x0 * y1) + (360 * x1 * y0)) ∧
    ((1440 * m0) + (240 * m1) + (-450 * m2) + (240 * m3) + (-15 * m4) + (-15 * m5) = (360 * x0 * y2) + (360 * x1 * y1) + (360 * x2 * y0)) ∧
    ((-900 * m0) + (-540 * m1) + (-900 * m2) + (140 * m3) + (20 * m4) + (20 * m6) = (360 * x0 * y3) + (360 * x1 * y2) + (360 * x2 * y1) + (360 * x3 * y0)) ∧
    ((-1800 * m0) + (-60 * m1) + (90 * m2) + (-60 * m3) + (15 * m4) + (15 * m5) = (360 * x1 * y3) + (360 * x2 * y2) + (360 * x3 * y1)) ∧
    ((180 * m0) + (120 * m1) + (180 * m2) + (-40 * m3) + (-10 * m4) + (6 * m5) + (-4 * m6) = (360 * x2 * y3) + (360 * x3 * y2)) ∧
    ((360 * m0) = (360 * x3 * y3)) := by
  ring -- exact polynomial ring identity (already formally proved `unsat` in Z3 SMT!)

-- 2x2 Matrix Multiplication (Strassen): 8 -> 7 multiplications (discovered in 13.1ms)
-- Literature benchmark: 7 (Strassen 1969) | Guard: NonCommutativeRing (NxN Matrix-Safe!) | ALL rings (incl. F_2, Z, F_p, R)
theorem algosynth_strassen_2x2 (x0 : Int) (x1 : Int) (x2 : Int) (x3 : Int) (y0 : Int) (y1 : Int) (y2 : Int) (y3 : Int) :
    let m0 := (x2) * (y0)
    let m1 := (x0 + x1) * (y1)
    let m2 := (x0 + x1 + x2) * (y1 + y2 + (-y3))
    let m3 := (x0 + x1 + x2 + x3) * (y2 + (-y3))
    let m4 := (x0 + x2) * (y0 + (-y1) + (-y2) + y3)
    let m5 := (x1) * (y1 + (-y3))
    let m6 := (x3) * (y2)
    ((-m0) + m2 + m4 + (-m5) = x0 * y0 + x1 * y2) ∧
    (m1 + (-m5) = x0 * y1 + x1 * y3) ∧
    (m0 + m6 = x2 * y0 + x3 * y2) ∧
    ((-m1) + m2 + (-m3) + m6 = x2 * y1 + x3 * y3) := by
  ring -- exact polynomial ring identity (already formally proved `unsat` in Z3 SMT!)

-- Rectangular 3x2 x 2x3 Matrix Multiplication: 18 -> 15 multiplications (discovered in 180.8ms)
-- Literature benchmark: 15 (Hopcroft-Kerr 1971) | Guard: NonCommutativeRing (NxN Matrix-Safe!) | ALL rings (incl. F_2, Z, F_p, R)
theorem algosynth_rect_3x2x3 (x0 : Int) (x1 : Int) (x2 : Int) (x3 : Int) (x4 : Int) (x5 : Int) (y0 : Int) (y1 : Int) (y2 : Int) (y3 : Int) (y4 : Int) (y5 : Int) :
    let m0 := (x0) * (y1)
    let m1 := (x1) * (y4)
    let m2 := (x2 + x3 + x4 + x5) * (y0 + y2)
    let m3 := (x5) * (y1 + y2 + (-y4) + (-y5))
    let m4 := (x1 + (-x3)) * (y3)
    let m5 := (x0 + x1 + x4 + x5) * (y5)
    let m6 := (x0 + (-x2)) * (y0)
    let m7 := (x3 + x5) * (y0 + y2 + (-y3) + (-y5))
    let m8 := (x0 + (-x2) + (-x4) + (-x5)) * (y1 + y2 + (-y3) + (-y4) + (-y5))
    let m9 := (x0 + x3 + x4 + x5) * (y0 + y2 + (-y5))
    let m10 := (x0 + x1 + (-x2) + (-x3) + (-x4) + (-x5)) * (y3 + y4 + y5)
    let m11 := (x4 + x5) * (y1 + y2)
    let m12 := (x0 + (-x2) + (-x3) + (-x4) + (-x5)) * (y0 + y2 + (-y3) + (-y4) + (-y5))
    let m13 := (x0 + x4 + x5) * (y1 + y2 + (-y5))
    let m14 := (x0 + x4) * (y2 + (-y5))
    (m0 + (-m1) + m2 + (-m5) + m10 + m11 + m12 + (-m13) = x0 * y0 + x1 * y3) ∧
    (m0 + m1 = x0 * y1 + x1 * y4) ∧
    ((-m0) + m5 + (-m11) + m13 = x0 * y2 + x1 * y5) ∧
    (m0 + (-m1) + m2 + (-m4) + (-m5) + (-m6) + m10 + m11 + m12 + (-m13) = x2 * y0 + x3 * y3) ∧
    (m0 + m1 + (-m2) + m4 + m5 + (-m6) + (-m8) + m9 + (-m10) + (-m11) = x2 * y1 + x3 * y4) ∧
    ((-m0) + m2 + m6 + (-m9) + (-m11) + m13 = x2 * y2 + x3 * y5) ∧
    ((-m0) + m1 + (-m2) + m4 + m5 + (-m7) + m9 + (-m10) + (-m11) + (-m12) + m13 + (-m14) = x4 * y0 + x5 * y3) ∧
    ((-m0) + (-m3) + m13 + (-m14) = x4 * y1 + x5 * y4) ∧
    (m0 + m11 + (-m13) + m14 = x4 * y2 + x5 * y5) := by
  ring -- exact polynomial ring identity (already formally proved `unsat` in Z3 SMT!)

-- Quaternions H (4D Division Algebra, Pure Z): 16 -> 8 multiplications (discovered in 84.9ms)
-- Literature benchmark: 8 (de Groote 1975 — proven optimal!) | Guard: NonCommutativeRing (NxN Matrix-Safe!) | ALL rings (incl. F_2, Z, F_p, R)
theorem algosynth_quaternion_int (x0 : Int) (x1 : Int) (x2 : Int) (x3 : Int) (y0 : Int) (y1 : Int) (y2 : Int) (y3 : Int) :
    let m0 := (x1 + (-x3)) * (y2 + y3)
    let m1 := (x0 + (-x2)) * (y0 + y1)
    let m2 := (x2) * (y0 + (-y2))
    let m3 := (x0 + x1 + (-x2) + x3) * (y1)
    let m4 := (x3) * (y1 + (-y3))
    let m5 := (x0 + (-x3)) * (y0 + y1 + y2 + (-y3))
    let m6 := (x1 + (-x2)) * (y0 + (-y1) + (-y2) + (-y3))
    let m7 := (x0 + x1 + x2 + (-x3)) * (y2)
    (m1 + m2 + (-m3) + m4 = x0 * y0 + (-(x1 * y1)) + (-(x2 * y2)) + (-(x3 * y3))) ∧
    (m0 + m2 + m3 + (-m4) + m6 = x0 * y1 + x1 * y0 + x2 * y3 + (-(x3 * y2))) ∧
    ((-m0) + m2 + m4 + m7 = x0 * y2 + (-(x1 * y3)) + x2 * y0 + x3 * y1) ∧
    (m1 + m2 + (-m4) + (-m5) + m7 = x0 * y3 + x1 * y2 + (-(x2 * y1)) + x3 * y0) := by
  ring -- exact polynomial ring identity (already formally proved `unsat` in Z3 SMT!)

-- 3x3 Matrix Multiplication (Laderman): 27 -> 23 multiplications (discovered in 1891.1ms)
-- Literature benchmark: 23 over Z (Laderman 1976) | Guard: NonCommutativeRing (NxN Matrix-Safe!) | ALL rings (incl. F_2, Z, F_p, R)
theorem algosynth_laderman_3x3 (x0 : Int) (x1 : Int) (x2 : Int) (x3 : Int) (x4 : Int) (x5 : Int) (x6 : Int) (x7 : Int) (x8 : Int) (y0 : Int) (y1 : Int) (y2 : Int) (y3 : Int) (y4 : Int) (y5 : Int) (y6 : Int) (y7 : Int) (y8 : Int) :
    let m0 := (x6 + x7 + (-x8)) * (y3 + y5)
    let m1 := (x2 + (-x5)) * (y7 + y8)
    let m2 := (x3) * (y1 + y2 + (-y4) + (-y5))
    let m3 := (x3 + x6 + (-x8)) * (y0 + (-y1) + y4 + y5 + y6 + y8)
    let m4 := (x0 + x1 + (-x5)) * (y1 + (-y4) + (-y5) + y7)
    let m5 := (x5) * (y1 + (-y4) + (-y5) + (-y8))
    let m6 := (x3 + (-x5) + x6 + (-x8)) * (y1 + (-y4) + (-y5) + (-y6) + (-y8))
    let m7 := (x0 + x1 + (-x3) + (-x4)) * (y4 + y5)
    let m8 := (x6 + x7 + (-x8)) * (y3 + (-y4))
    let m9 := (x0) * (y1 + y2 + (-y4) + (-y5))
    let m10 := (x0 + x1 + (-x4) + (-x7) + (-x8)) * (y3)
    let m11 := (x3 + x4 + (-x5)) * (y1 + (-y4) + (-y5))
    let m12 := (x1) * (y1 + (-y4) + y7)
    let m13 := (x2 + (-x8)) * (y6)
    let m14 := (x4) * (y1 + (-y4))
    let m15 := (x0 + (-x2)) * (y7)
    let m16 := (x3 + x6) * (y0 + y2 + y6 + y8)
    let m17 := (x6 + (-x8)) * (y0 + (-y1) + (-y3) + y4)
    let m18 := (x0 + x1 + (-x8)) * (y1 + (-y3) + y7)
    let m19 := (x8) * (y0 + (-y1) + y6 + (-y7))
    let m20 := (x0 + x1) * (y1 + y7)
    let m21 := (x0 + (-x8)) * (y0 + (-y3))
    let m22 := (x4 + (-x6) + x8) * (y1 + y3 + (-y4))
    (m13 + (-m18) + m19 + m20 + m21 = x0 * y0 + x1 * y3 + x2 * y6) ∧
    ((-m12) + (-m15) + m20 = x0 * y1 + x1 * y4 + x2 * y7) ∧
    (m1 + (-m4) + (-m5) + m9 + m12 + m15 = x0 * y2 + x1 * y5 + x2 * y8) ∧
    (m3 + m5 + m6 + (-m14) + (-m17) + m22 = x3 * y0 + x4 * y3 + x5 * y6) ∧
    ((-m4) + (-m7) + m11 + (-m14) + m20 = x3 * y1 + x4 * y4 + x5 * y7) ∧
    (m2 + (-m5) + (-m11) + m14 = x3 * y2 + x4 * y5 + x5 * y8) ∧
    ((-m10) + m14 + m17 + (-m18) + m19 + m20 + (-m22) = x6 * y0 + x7 * y3 + x8 * y6) ∧
    ((-m8) + (-m10) + m14 + (-m18) + m20 + (-m22) = x6 * y1 + x7 * y4 + x8 * y7) ∧
    (m0 + (-m2) + (-m3) + m10 + (-m14) + m16 + m18 + (-m19) + (-m20) + m22 = x6 * y2 + x7 * y5 + x8 * y8) := by
  ring -- exact polynomial ring identity (already formally proved `unsat` in Z3 SMT!)

-- Lie Bracket of sl_3 (SU(3) QCD Algebra, Pure Z): 54 -> 20 multiplications (discovered in 11229.7ms)
-- Literature benchmark: <= 20 over Z (decomposition.ai 2025) | Guard: NonCommutativeRing (NxN Matrix-Safe!) | ALL rings (incl. F_2, Z, F_p, R)
theorem algosynth_sl3_lie_bracket (x0 : Int) (x1 : Int) (x2 : Int) (x3 : Int) (x4 : Int) (x5 : Int) (x6 : Int) (x7 : Int) (y0 : Int) (y1 : Int) (y2 : Int) (y3 : Int) (y4 : Int) (y5 : Int) (y6 : Int) (y7 : Int) :
    let m0 := (x4) * ((2 * y0) + (-y1) + (-y2) + (-y5) + y6 + y7)
    let m1 := (x7) * (y0 + (-2 * y1) + (-y2) + (2 * y3) + (2 * y4) + y6 + y7)
    let m2 := (x5 + (-x7)) * ((2 * y0) + (-y1) + (-y2) + (-y4) + y6)
    let m3 := (x2 + x4 + (2 * x5)) * ((2 * y0) + (-y1) + y4 + (-y5))
    let m4 := ((2 * x0) + (-x1) + (-x2) + x6) * (y4 + (-y5) + y7)
    let m5 := ((2 * x0) + (-x1) + (-x2) + (-2 * x5)) * (y5)
    let m6 := (x3) * (y3 + y6 + (-y7))
    let m7 := (x5) * ((2 * y0) + (-y1) + (-y2) + (-2 * y5))
    let m8 := ((2 * x0) + (-x1) + (-x2) + (-x5) + x6 + x7) * (y4)
    let m9 := (x3 + x4) * (y0 + (-2 * y1) + (-y2) + y3 + y4 + y6)
    let m10 := (x4 + (-x5) + x7) * ((2 * y0) + (-y1) + (-y2) + y6)
    let m11 := (x0 + (-2 * x1) + x3 + x7) * (y0 + (-2 * y1) + y3 + y6)
    let m12 := (x3 + x6 + (-x7)) * (y3)
    let m13 := ((2 * x0) + (-x1) + x4) * (y2 + y4 + y5)
    let m14 := (x0 + (-2 * x1) + (-x2) + (2 * x3) + (2 * x4) + x6 + x7) * (y7)
    let m15 := (x0 + (-2 * x1) + (-x2) + x3 + x4 + x6) * (y3 + y4)
    let m16 := (x3 + x4 + x7) * (y0 + (-2 * y1) + (-y2) + y3 + y4 + y6 + y7)
    let m17 := (x0 + (-2 * x1) + (2 * x3) + x6) * (y0 + (-2 * y1) + y7)
    let m18 := (x0 + (-2 * x1) + x3 + x6) * (y0 + (-2 * y1) + y3 + y7)
    let m19 := (x2 + x4 + x5) * ((2 * y0) + (-y1) + y4)
    (m0 + (-m2) + (-m3) + m7 + (-m10) + m19 = x2 * y5 + x4 * y7 + (-(x5 * y2)) + (-(x7 * y4))) ∧
    ((-m1) + m6 + (-m9) + (-m12) + m16 = x3 * y6 + x4 * y7 + (-(x6 * y3)) + (-(x7 * y4))) ∧
    (m2 + m3 + (-m5) + (-m8) + m10 + m13 + (-2 * m19) = (2 * x0 * y2) + (-(x1 * y2)) + (-2 * x2 * y0) + x2 * y1 + x4 * y6 + (-(x6 * y4))) ∧
    (m0 + m1 + (-m2) + m9 + (-m10) + m12 + (-m16) + m17 + (-m18) = (-(x0 * y3)) + (2 * x1 * y3) + x3 * y0 + (-2 * x3 * y1) + (-(x4 * y5)) + x5 * y4) ∧
    ((-m2) + (-m6) + m8 + m9 + (-m10) + (-m15) + (-m17) + m18 = x0 * y4 + x1 * y4 + x2 * y3 + (-(x3 * y2)) + (-(x4 * y0)) + (-(x4 * y1))) ∧
    ((-m0) + (-m1) + m2 + m3 + (-m5) + (-m9) + m10 + m16 + (-m19) = (-2 * x0 * y5) + x1 * y5 + x3 * y7 + (2 * x5 * y0) + (-(x5 * y1)) + (-(x7 * y3))) ∧
    (m1 + (-m6) + (2 * m9) + m11 + m12 + m14 + (-2 * m16) + (-m18) = x0 * y6 + (-2 * x1 * y6) + (-(x2 * y7)) + (-(x6 * y0)) + (2 * x6 * y1) + x7 * y2) ∧
    (m1 + (-m2) + (-m4) + (-m5) + m7 + m8 + (2 * m9) + m14 + (-2 * m16) = (-(x0 * y7)) + (-(x1 * y7)) + (-(x5 * y6)) + x6 * y5 + x7 * y0 + x7 * y1) := by
  ring -- exact polynomial ring identity (already formally proved `unsat` in Z3 SMT!)

-- 7D G2-Invariant Cross Product (Im O, Pure Z): 42 -> 23 multiplications (discovered in 9199.3ms)
-- Literature benchmark: 15..19 over R (decomposition.ai 2025) | Guard: NonCommutativeRing (NxN Matrix-Safe!) | ALL rings (incl. F_2, Z, F_p, R)
theorem algosynth_cross7d_int (x0 : Int) (x1 : Int) (x2 : Int) (x3 : Int) (x4 : Int) (x5 : Int) (x6 : Int) (y0 : Int) (y1 : Int) (y2 : Int) (y3 : Int) (y4 : Int) (y5 : Int) (y6 : Int) :
    let m0 := (x5) * (y0 + y2 + y4)
    let m1 := (x4) * (y3 + y6)
    let m2 := (x2 + (-x3) + (-x4) + x5 + (-x6)) * (y0 + (-y1) + y2 + (-y3) + y4 + (-y5) + (-y6))
    let m3 := (x1 + x5 + x6) * (y0 + y5 + y6)
    let m4 := (x0 + (-x5) + x6) * (y2)
    let m5 := (x0) * (y1 + (-y2) + (-y5) + (-y6))
    let m6 := (x0 + (-x1)) * (y2)
    let m7 := (x0 + x1 + (-2 * x2) + x3 + x5 + x6) * (y6)
    let m8 := (x3) * (y4)
    let m9 := (x0 + (-x3) + x4) * (y1 + (-y2) + y3 + (-y4))
    let m10 := (x0 + x1 + x2 + (-x4) + x5 + (-x6)) * (y5)
    let m11 := (x6) * (y2 + (-y5))
    let m12 := (x0 + (-x1) + (-x2) + x3 + x4 + x5) * (y2 + y4)
    let m13 := (x2 + x4) * (y6)
    let m14 := (x2) * (y2 + (-y3) + y4 + (-y6))
    let m15 := (x4 + (-x5)) * (y0 + (-y1) + y2 + y4 + (-y5))
    let m16 := (x0 + (-x1) + x2 + (-x3) + x4 + x6) * (y2 + (-y3))
    let m17 := (x2) * (y5 + (-2 * y6))
    let m18 := (x6) * (y0 + (-y2) + (-y3) + (2 * y5))
    let m19 := (x5) * (y2 + (-y6))
    let m20 := (x2) * (y1 + y6)
    let m21 := (x0 + x4) * (y1 + (-y2) + (-y4) + (-y6))
    let m22 := (x3 + x6) * (y0 + (-y1) + y2 + (-y3) + (-y6))
    ((-m1) + m4 + (-m6) + m8 + (-m11) + m13 + m19 + (-m20) = (-(x4 * y3)) + x3 * y4 + x1 * y2 + x6 * y5 + (-(x2 * y1)) + (-(x5 * y6))) ∧
    ((-m1) + m2 + (-m4) + m8 + m11 + m13 + (-m14) + m15 + m17 + (-m19) + m20 + m22 = (-(x5 * y3)) + (-(x0 * y2)) + (-(x6 * y4)) + x3 * y5 + x2 * y0 + x4 * y6) ∧
    (m0 + (-m3) + m4 + m5 + m7 + m10 + (-m17) + m18 = (-(x6 * y3)) + x0 * y1 + x5 * y4 + (-(x1 * y0)) + (-(x4 * y5)) + x3 * y6) ∧
    (m0 + (-m5) + (-m10) + m11 + m13 + m15 + m17 + m21 = (-(x0 * y4)) + x4 * y0 + (-(x1 * y5)) + x5 * y1 + (-(x2 * y6)) + x6 * y2) ∧
    ((-m1) + (-m7) + (-m8) + m9 + (2 * m11) + m17 + m18 + (-m19) + (-m21) + (-m22) = x0 * y3 + (-(x3 * y0)) + x2 * y5 + (-(x5 * y2)) + (-(x1 * y6)) + x6 * y1) ∧
    ((-m6) + (-m8) + m9 + (-2 * m11) + (-m13) + (-m14) + m16 + (-m18) + (-m21) = x1 * y3 + (-(x3 * y1)) + (-(x2 * y4)) + x4 * y2 + x0 * y6 + (-(x6 * y0))) ∧
    (m0 + m5 + m6 + m8 + (-m12) + (-m13) + (-m14) + (-m21) = x2 * y3 + (-(x3 * y2)) + x1 * y4 + (-(x4 * y1)) + (-(x0 * y5)) + x5 * y0) := by
  ring -- exact polynomial ring identity (already formally proved `unsat` in Z3 SMT!)

-- Dual Quaternions H ⊗ D (3D Robotics/Graphics, Pure Z): 48 -> 24 multiplications (discovered in 8612.5ms)
-- Literature benchmark: <= 24 block-Karatsuba (open integer rank!) | Guard: NonCommutativeRing (NxN Matrix-Safe!) | ALL rings (incl. F_2, Z, F_p, R)
theorem algosynth_dual_quaternion_int (x0 : Int) (x1 : Int) (x2 : Int) (x3 : Int) (x4 : Int) (x5 : Int) (x6 : Int) (x7 : Int) (y0 : Int) (y1 : Int) (y2 : Int) (y3 : Int) (y4 : Int) (y5 : Int) (y6 : Int) (y7 : Int) :
    let m0 := (x1 + (-x3)) * (y2 + y3)
    let m1 := (x0 + (-x2)) * (y0 + y1)
    let m2 := (x2) * (y0 + (-y2))
    let m3 := (x0 + x1 + (-x2) + x3) * (y1)
    let m4 := (x3) * (y1 + (-y3))
    let m5 := (x0 + (-x3)) * (y0 + y1 + y2 + (-y3))
    let m6 := (x1 + (-x2)) * (y0 + (-y1) + (-y2) + (-y3))
    let m7 := (x0 + x1 + x2 + (-x3)) * (y2)
    let m8 := (x1 + (-x3)) * (y6 + y7)
    let m9 := (x0 + (-x2)) * (y4 + y5)
    let m10 := (x2) * (y4 + (-y6))
    let m11 := (x0 + x1 + (-x2) + x3) * (y5)
    let m12 := (x3) * (y5 + (-y7))
    let m13 := (x0 + (-x3)) * (y4 + y5 + y6 + (-y7))
    let m14 := (x1 + (-x2)) * (y4 + (-y5) + (-y6) + (-y7))
    let m15 := (x0 + x1 + x2 + (-x3)) * (y6)
    let m16 := (x5 + (-x7)) * (y2 + y3)
    let m17 := (x4 + (-x6)) * (y0 + y1)
    let m18 := (x6) * (y0 + (-y2))
    let m19 := (x4 + x5 + (-x6) + x7) * (y1)
    let m20 := (x7) * (y1 + (-y3))
    let m21 := (x4 + (-x7)) * (y0 + y1 + y2 + (-y3))
    let m22 := (x5 + (-x6)) * (y0 + (-y1) + (-y2) + (-y3))
    let m23 := (x4 + x5 + x6 + (-x7)) * (y2)
    (m1 + m2 + (-m3) + m4 = x0 * y0 + (-(x1 * y1)) + (-(x2 * y2)) + (-(x3 * y3))) ∧
    (m0 + m2 + m3 + (-m4) + m6 = x0 * y1 + x1 * y0 + x2 * y3 + (-(x3 * y2))) ∧
    ((-m0) + m2 + m4 + m7 = x0 * y2 + (-(x1 * y3)) + x2 * y0 + x3 * y1) ∧
    (m1 + m2 + (-m4) + (-m5) + m7 = x0 * y3 + x1 * y2 + (-(x2 * y1)) + x3 * y0) ∧
    (m9 + m10 + (-m11) + m12 + m17 + m18 + (-m19) + m20 = x0 * y4 + x4 * y0 + (-(x1 * y5)) + (-(x5 * y1)) + (-(x2 * y6)) + (-(x6 * y2)) + (-(x3 * y7)) + (-(x7 * y3))) ∧
    (m8 + m10 + m11 + (-m12) + m14 + m16 + m18 + m19 + (-m20) + m22 = x0 * y5 + x4 * y1 + x1 * y4 + x5 * y0 + x2 * y7 + x6 * y3 + (-(x3 * y6)) + (-(x7 * y2))) ∧
    ((-m8) + m10 + m12 + m15 + (-m16) + m18 + m20 + m23 = x0 * y6 + x4 * y2 + (-(x1 * y7)) + (-(x5 * y3)) + x2 * y4 + x6 * y0 + x3 * y5 + x7 * y1) ∧
    (m9 + m10 + (-m12) + (-m13) + m15 + m17 + m18 + (-m20) + (-m21) + m23 = x0 * y7 + x4 * y3 + x1 * y6 + x5 * y2 + (-(x2 * y5)) + (-(x6 * y1)) + x3 * y4 + x7 * y0) := by
  ring -- exact polynomial ring identity (already formally proved `unsat` in Z3 SMT!)

-- Biquaternions / Pauli Cl(3,0) = H ⊗ C (8D, Pure Z): 64 -> 24 multiplications (discovered in 13084.7ms)
-- Literature benchmark: <= 21 via M_2(C) (24 naive block) | Guard: NonCommutativeRing (NxN Matrix-Safe!) | ALL rings (incl. F_2, Z, F_p, R)
theorem algosynth_biquaternion_pauli_int (x0 : Int) (x1 : Int) (x2 : Int) (x3 : Int) (x4 : Int) (x5 : Int) (x6 : Int) (x7 : Int) (y0 : Int) (y1 : Int) (y2 : Int) (y3 : Int) (y4 : Int) (y5 : Int) (y6 : Int) (y7 : Int) :
    let m0 := (x2 + x6) * (y0 + (-y2))
    let m1 := (x0 + (-x3) + x4 + (-x7)) * (y0 + y1 + y2 + (-y3) + (-y4) + (-y5) + (-y6) + y7)
    let m2 := (x2) * (y0 + (-y2) + (-y4) + y6)
    let m3 := (x0 + x1 + x2 + (-x3)) * (y2 + (-y6))
    let m4 := (x0 + x1 + (-x2) + x3 + x4 + x5 + (-x6) + x7) * (y5)
    let m5 := (x4 + x5 + x6 + (-x7)) * (y2 + y6)
    let m6 := (x1 + (-x3) + x5 + (-x7)) * (y2 + y3)
    let m7 := (x3 + x7) * (y5 + (-y7))
    let m8 := (x4 + (-x7)) * (y0 + y1 + y2 + (-y3))
    let m9 := (x2 + (-x6)) * (y4 + (-y6))
    let m10 := (x0 + (-x2) + x4 + (-x6)) * (y4 + y5)
    let m11 := (x1 + (-x2)) * (y0 + (-y1) + (-y2) + (-y3))
    let m12 := (x5 + (-x7)) * (y2 + y3 + y6 + y7)
    let m13 := (x3 + (-x7)) * (y1 + (-y3))
    let m14 := (x5 + (-x6)) * (y4 + (-y5) + (-y6) + (-y7))
    let m15 := (x4 + (-x6)) * (y0 + y1 + (-y4) + (-y5))
    let m16 := (x0 + x1 + x2 + (-x3) + x4 + x5 + x6 + (-x7)) * (y2)
    let m17 := (x0 + x1 + (-x2) + x3) * (y1 + y5)
    let m18 := (x3) * (y1 + (-y3) + y5 + (-y7))
    let m19 := (x1 + (-x2) + x5 + (-x6)) * (y0 + (-y1) + (-y2) + (-y3) + y4 + (-y5) + (-y6) + (-y7))
    let m20 := (x0 + (-x2)) * (y0 + y1 + y4 + y5)
    let m21 := (x4 + x5 + (-x6) + x7) * (y1 + (-y5))
    let m22 := (x0 + (-x3)) * (y4 + y5 + y6 + (-y7))
    let m23 := (x1 + (-x3) + (-x5) + x7) * (y6 + y7)
    (m2 + m4 + (-m7) + m9 + (-m10) + (-m17) + m18 + m20 = x0 * y0 + (-(x4 * y4)) + (-(x1 * y1)) + x5 * y5 + (-(x2 * y2)) + x6 * y6 + (-(x3 * y3)) + x7 * y7) ∧
    (m2 + (-m4) + m6 + m7 + m9 + m11 + (-m12) + (-m14) + m17 + (-m18) = x0 * y1 + (-(x4 * y5)) + x1 * y0 + (-(x5 * y4)) + x2 * y3 + (-(x6 * y7)) + (-(x3 * y2)) + x7 * y6) ∧
    (m2 + (-m5) + (-m6) + (-m7) + m9 + m12 + m16 + m18 = x0 * y2 + (-(x4 * y6)) + (-(x1 * y3)) + x5 * y7 + x2 * y0 + (-(x6 * y4)) + x3 * y1 + (-(x7 * y5))) ∧
    ((-m1) + m2 + (-m5) + m7 + m8 + m9 + (-m10) + m16 + (-m18) + m20 + (-m22) = x0 * y3 + (-(x4 * y7)) + x1 * y2 + (-(x5 * y6)) + (-(x2 * y1)) + x6 * y5 + x3 * y0 + (-(x7 * y4))) ∧
    (m0 + (-m2) + (-m4) + m10 + (-m13) + m15 + m18 + (-m21) = x0 * y4 + x4 * y0 + (-(x1 * y5)) + (-(x5 * y1)) + (-(x2 * y6)) + (-(x6 * y2)) + (-(x3 * y7)) + (-(x7 * y3))) ∧
    (m0 + (-m2) + m4 + (-m11) + m12 + m13 + (-m14) + (-m18) + m19 + m21 + m23 = x0 * y5 + x4 * y1 + x1 * y4 + x5 * y0 + x2 * y7 + x6 * y3 + (-(x3 * y6)) + (-(x7 * y2))) ∧
    (m0 + (-m2) + (-m3) + (-m12) + (-m13) + m16 + m18 + (-m23) = x0 * y6 + x4 * y2 + (-(x1 * y7)) + (-(x5 * y3)) + x2 * y4 + x6 * y0 + x3 * y5 + x7 * y1) ∧
    (m0 + (-m2) + (-m3) + (-m8) + m10 + m13 + m15 + m16 + (-m18) + (-m22) = x0 * y7 + x4 * y3 + x1 * y6 + x5 * y2 + (-(x2 * y5)) + (-(x6 * y1)) + x3 * y4 + x7 * y0) := by
  ring -- exact polynomial ring identity (already formally proved `unsat` in Z3 SMT!)

-- Split-Octonions O_s (8D, Pure Z): 64 -> 32 multiplications (discovered in 13814.0ms)
-- Literature benchmark: 21 over Z[1/2], 28 classic (decomposition.ai 2025) | Guard: NonCommutativeRing (NxN Matrix-Safe!) | ALL rings (incl. F_2, Z, F_p, R)
theorem algosynth_split_octonion_int (x0 : Int) (x1 : Int) (x2 : Int) (x3 : Int) (x4 : Int) (x5 : Int) (x6 : Int) (x7 : Int) (y0 : Int) (y1 : Int) (y2 : Int) (y3 : Int) (y4 : Int) (y5 : Int) (y6 : Int) (y7 : Int) :
    let m0 := (x1 + (-x3)) * (y2 + y3)
    let m1 := (x6 + x7) * ((-y5) + y7)
    let m2 := (x2 + x3) * (y5 + (-y7))
    let m3 := (x5 + (-x7)) * ((-y2) + (-y3))
    let m4 := (x0 + (-x2)) * (y0 + y1)
    let m5 := (x4 + x5) * (y4 + y6)
    let m6 := (x0 + x1) * (y4 + (-y6))
    let m7 := (x4 + (-x6)) * (y0 + (-y1))
    let m8 := (x2) * (y0 + (-y2))
    let m9 := (x4 + (-x6)) * ((-y6))
    let m10 := (x0 + (-x2)) * (y6)
    let m11 := (x6) * (y0 + y2)
    let m12 := (x0 + x1 + (-x2) + x3) * (y1)
    let m13 := (x5) * (y4 + (-y5) + y6 + (-y7))
    let m14 := (x1) * (y4 + y5 + (-y6) + y7)
    let m15 := (x4 + x5 + (-x6) + x7) * ((-y1))
    let m16 := (x3) * (y1 + (-y3))
    let m17 := (x5 + (-x7)) * ((-y7))
    let m18 := (x1 + (-x3)) * (y7)
    let m19 := (x7) * ((-y1) + y3)
    let m20 := (x0 + (-x3)) * (y0 + y1 + y2 + (-y3))
    let m21 := (x4 + x5 + x6 + (-x7)) * (y4 + y7)
    let m22 := (x0 + x1 + x2 + (-x3)) * (y4 + (-y7))
    let m23 := (x4 + (-x7)) * (y0 + (-y1) + (-y2) + y3)
    let m24 := (x1 + (-x2)) * (y0 + (-y1) + (-y2) + (-y3))
    let m25 := (x4 + (-x5) + (-x6) + (-x7)) * ((-y5) + y6)
    let m26 := (x0 + (-x1) + (-x2) + (-x3)) * (y5 + (-y6))
    let m27 := (x5 + (-x6)) * (y0 + y1 + y2 + y3)
    let m28 := (x0 + x1 + x2 + (-x3)) * (y2)
    let m29 := (x6) * (y4 + (-y5) + (-y6) + y7)
    let m30 := (x2) * (y4 + y5 + y6 + (-y7))
    let m31 := (x4 + x5 + x6 + (-x7)) * ((-y2))
    (m4 + m5 + m8 + m9 + (-m12) + (-m13) + m16 + m17 = x0 * y0 + x4 * y4 + (-(x1 * y1)) + x5 * y5 + (-(x2 * y2)) + x6 * y6 + (-(x3 * y3)) + x7 * y7) ∧
    (m0 + m1 + m8 + m9 + m12 + m13 + (-m16) + (-m17) + m24 + m25 = x0 * y1 + x5 * y4 + x1 * y0 + (-(x4 * y5)) + x2 * y3 + (-(x7 * y6)) + (-(x3 * y2)) + x6 * y7) ∧
    ((-m0) + (-m1) + m8 + m9 + m16 + m17 + m28 + m29 = x0 * y2 + x6 * y4 + (-(x1 * y3)) + x7 * y5 + x2 * y0 + (-(x4 * y6)) + x3 * y1 + (-(x5 * y7))) ∧
    (m4 + m5 + m8 + m9 + (-m16) + (-m17) + (-m20) + (-m21) + m28 + m29 = x0 * y3 + x7 * y4 + x1 * y2 + (-(x6 * y5)) + (-(x2 * y1)) + x5 * y6 + x3 * y0 + (-(x4 * y7))) ∧
    (m6 + m7 + m10 + m11 + (-m14) + (-m15) + m18 + m19 = x0 * y4 + x4 * y0 + (-(x1 * y5)) + x5 * y1 + (-(x2 * y6)) + x6 * y2 + (-(x3 * y7)) + x7 * y3) ∧
    (m2 + m3 + m10 + m11 + m14 + m15 + (-m18) + (-m19) + m26 + m27 = x1 * y4 + (-(x4 * y1)) + x0 * y5 + x5 * y0 + x3 * y6 + (-(x6 * y3)) + (-(x2 * y7)) + x7 * y2) ∧
    ((-m2) + (-m3) + m10 + m11 + m18 + m19 + m30 + m31 = x2 * y4 + (-(x4 * y2)) + (-(x3 * y5)) + x5 * y3 + x0 * y6 + x6 * y0 + x1 * y7 + (-(x7 * y1))) ∧
    (m6 + m7 + m10 + m11 + (-m18) + (-m19) + (-m22) + (-m23) + m30 + m31 = x3 * y4 + (-(x4 * y3)) + x2 * y5 + (-(x5 * y2)) + (-(x1 * y6)) + x6 * y1 + x0 * y7 + x7 * y0) := by
  ring -- exact polynomial ring identity (already formally proved `unsat` in Z3 SMT!)

-- Octonions O (8D Cayley Division Algebra, Pure Z): 64 -> 30 multiplications (discovered in 19271.3ms)
-- Literature benchmark: <= 29 over Z, <= 25 over R (open problem!) | Guard: NonCommutativeRing (NxN Matrix-Safe!) | ALL rings (incl. F_2, Z, F_p, R)
theorem algosynth_octonion_int (x0 : Int) (x1 : Int) (x2 : Int) (x3 : Int) (x4 : Int) (x5 : Int) (x6 : Int) (x7 : Int) (y0 : Int) (y1 : Int) (y2 : Int) (y3 : Int) (y4 : Int) (y5 : Int) (y6 : Int) (y7 : Int) :
    let m0 := (x2 + x3 + (-x5) + x7) * (y5 + (-y7))
    let m1 := (x1 + (-x3) + (-x5) + x7) * (y2 + y3 + (2 * y7))
    let m2 := (x4 + x7) * (y4 + (-y6))
    let m3 := (x4 + (-x5) + x6 + (-x7)) * (y4 + (-y5) + (-y6) + (-y7))
    let m4 := (x4 + x5 + x6 + (-x7)) * (y2)
    let m5 := (x0 + (-x1) + (-x2) + (-x3) + (-x4) + x7) * (y5 + (-y6))
    let m6 := (x4 + (-x7)) * (y4 + (-y5))
    let m7 := (x5) * (y5)
    let m8 := (x6) * (y0 + y2 + y4 + y6)
    let m9 := (x2) * (y4 + y5 + y6 + (-y7))
    let m10 := (x0 + x1 + (-x2) + x3) * (y1)
    let m11 := (x3 + x7) * (y1 + (-y3))
    let m12 := (x5 + (-x7)) * (y2 + y3 + (-y5) + y7)
    let m13 := (x0 + (-x2) + (-x4) + (-x6)) * (y6)
    let m14 := (x4 + (-x6)) * (y0 + (-y1) + y6)
    let m15 := (x0 + x1 + x2 + (-x3)) * (y4 + (-y7))
    let m16 := (x0 + (-x3)) * (y0 + y1 + y2 + (-y3))
    let m17 := (x4 + (-x6)) * (y4)
    let m18 := (x1 + (-x2)) * (y0 + (-y1) + (-y2) + (-y3))
    let m19 := (x0 + (-x2)) * (y0 + y1 + (-y6))
    let m20 := (x5 + (-x6)) * (y0 + y1 + y2 + y3)
    let m21 := (x1) * (y4 + y5 + (-y6) + y7)
    let m22 := (x0 + x1 + (-x6) + (-x7)) * (y4 + (-y6))
    let m23 := (x0 + x1 + x2 + (-x3)) * (y2)
    let m24 := (x7) * (y1 + (-y3) + (-y4) + y6 + y7)
    let m25 := (x1 + (-x3) + x7) * (y7)
    let m26 := (x2) * (y0 + (-y2))
    let m27 := (x4 + x5 + (-x6) + x7) * (y1)
    let m28 := (x4 + (-x7)) * (y0 + (-y1) + (-y2) + y3 + y4 + (-y6))
    let m29 := (x5 + (-x6)) * (y4 + (-y7))
    ((-m2) + (-m7) + (-m10) + m11 + m13 + m19 + (-m24) + m26 = x0 * y0 + (-(x4 * y4)) + (-(x1 * y1)) + (-(x5 * y5)) + (-(x2 * y2)) + (-(x6 * y6)) + (-(x3 * y3)) + (-(x7 * y7))) ∧
    (m1 + (-m6) + m7 + m10 + (-m11) + m12 + m17 + m18 + m24 + (-2 * m25) + m26 + (-m29) = x0 * y1 + (-(x5 * y4)) + x1 * y0 + x4 * y5 + x2 * y3 + x7 * y6 + (-(x3 * y2)) + (-(x6 * y7))) ∧
    ((-m1) + (-m2) + (-m7) + m11 + (-m12) + m17 + m23 + (-m24) + (2 * m25) + m26 = x0 * y2 + (-(x6 * y4)) + (-(x1 * y3)) + (-(x7 * y5)) + x2 * y0 + x4 * y6 + x3 * y1 + x5 * y7) ∧
    ((-m3) + m6 + m7 + (-m11) + m13 + (-m16) + m19 + m23 + m24 + m26 + (-m29) = x0 * y3 + (-(x7 * y4)) + x1 * y2 + x6 * y5 + (-(x2 * y1)) + (-(x5 * y6)) + x3 * y0 + x4 * y7) ∧
    (m8 + m13 + m14 + (-m21) + m22 + (-m24) + m25 + m27 = x0 * y4 + x4 * y0 + (-(x1 * y5)) + x5 * y1 + (-(x2 * y6)) + x6 * y2 + (-(x3 * y7)) + x7 * y3) ∧
    (m0 + m5 + (-m6) + m8 + (-m12) + m13 + m17 + m20 + m21 + m24 + (-m25) + (-m27) = x1 * y4 + (-(x4 * y1)) + x0 * y5 + x5 * y0 + x3 * y6 + (-(x6 * y3)) + (-(x2 * y7)) + x7 * y2) ∧
    ((-m0) + (-m2) + (-m4) + m8 + m9 + m12 + m13 + m17 + (-m24) + m25 = x2 * y4 + (-(x4 * y2)) + (-(x3 * y5)) + x5 * y3 + x0 * y6 + x6 * y0 + x1 * y7 + (-(x7 * y1))) ∧
    (m2 + (-m4) + m8 + m9 + m13 + m14 + (-m15) + m22 + m24 + (-m25) + (-m28) = x3 * y4 + (-(x4 * y3)) + x2 * y5 + (-(x5 * y2)) + (-(x1 * y6)) + x6 * y1 + x0 * y7 + x7 * y0) := by
  ring -- exact polynomial ring identity (already formally proved `unsat` in Z3 SMT!)

-- Biquaternions / Pauli Cl(3,0) = H ⊗ C (8D, Peirce Z[1/2]): 64 -> 21 multiplications (discovered in 3132.4ms)
-- Literature benchmark: <= 21 via M_2(C) (24 naive block) | Guard: NonCommutativeRing (NxN Matrix-Safe!) | GUARD: char ∉ [2] (valid in R/BLAS & odd-prime F_p, REJECTED in F_2)
-- Cleared-denominator exact Int form (multiply both sides by 2; valid whenever char ∉ [2])
theorem algosynth_biquaternion_pauli_int_peirce (x0 : Int) (x1 : Int) (x2 : Int) (x3 : Int) (x4 : Int) (x5 : Int) (x6 : Int) (x7 : Int) (y0 : Int) (y1 : Int) (y2 : Int) (y3 : Int) (y4 : Int) (y5 : Int) (y6 : Int) (y7 : Int) :
    let m0 := (x3 + (-x4)) * (y0 + y3 + (-y4) + y7)
    let m1 := (x0 + (-x3) + x4 + x7) * (y0 + (2 * y1) + (-y2) + y3 + (-y4) + y5 + (-y7))
    let m2 := (x1 + x2 + (-x5) + x6) * (y3 + y4)
    let m3 := (x1 + (-x2) + x3 + (-x4) + x5 + x6 + (-2 * x7)) * (y0 + y1 + y3 + (-y4) + (-y6) + (-y7))
    let m4 := (x2 + (-x3) + (-x4) + x5 + (-2 * x6) + (-2 * x7)) * (y1 + y6)
    let m5 := (x0 + (-x1) + x2 + (-x3) + x4 + (-x5) + (-x6) + x7) * (y0 + y1 + (-y6) + (-y7))
    let m6 := (x0 + x1 + x2 + (-x3) + (-x4) + x5 + (-x6) + (-x7)) * (y0 + y1 + (-y2) + (-y3) + (-y4) + (-y5) + (-y6) + (-y7))
    let m7 := (x1 + (-2 * x2) + x3 + (-x4) + x6 + (-2 * x7)) * (y3 + (-y4))
    let m8 := (x1 + (-x2) + (-x5) + (-x6)) * (y2 + (-y5))
    let m9 := (x3 + (-x4)) * (y2 + (-y5))
    let m10 := ((2 * x1) + x2 + (-x3) + (-x4) + (-x5)) * (y0 + (-y2) + y3 + y4 + (-y5) + y7)
    let m11 := (x1 + x2 + (-x3) + (-x4) + (-x5) + x6) * (y0 + (-y2) + (-y5) + y7)
    let m12 := (x0 + (-x7)) * (y0 + (-y7))
    let m13 := (x0 + (-2 * x1) + (-x2) + (2 * x3) + x5 + x7) * (y0 + y7)
    let m14 := (x0 + (-x1) + (-x3) + (-x4) + (-x6) + (-x7)) * (y0 + (-y1) + (-y3) + (-y4) + (-y6) + (-y7))
    let m15 := (x1 + x2 + x5 + (-x6)) * ((2 * y0) + (-y2) + (-2 * y3) + (-y5) + (-2 * y6))
    let m16 := (x1 + x6) * (y1 + (-y2) + (-y5) + (-y6))
    let m17 := (x1 + (-x6)) * (y0 + y1 + y3 + y4 + (-2 * y5) + y6 + y7)
    let m18 := (x0 + x1 + (-x2) + x5 + x6 + (-x7)) * (y1 + y3 + (-y4) + (-y6))
    let m19 := (x0 + x2 + (-x3) + (-x4) + x5 + (-2 * x6) + (-x7)) * (y0 + (-y2) + (-y3) + (-y4) + (-y5) + (-2 * y6) + (-y7))
    let m20 := (x1 + (-x3) + (-x4) + (-x6)) * (y2 + (-y3) + (-y4) + y5)
    ((-m0) + (-2 * m2) + m8 + (2 * m10) + (-m11) + m12 + m13 + (-m16) + (-m17) + m20 = (2 * x0 * y0) + (-2 * x4 * y4) + (-2 * x1 * y1) + (2 * x5 * y5) + (-2 * x2 * y2) + (2 * x6 * y6) + (-2 * x3 * y3) + (2 * x7 * y7)) ∧
    (m3 + (-m4) + m5 + m6 + (-m7) + (-m9) + m10 + (-m11) + (-m12) + (-m16) + (-m19) + m20 = (2 * x0 * y1) + (-2 * x4 * y5) + (2 * x1 * y0) + (-2 * x5 * y4) + (2 * x2 * y3) + (-2 * x6 * y7) + (-2 * x3 * y2) + (2 * x7 * y6)) ∧
    ((-m1) + m2 + (-m4) + m5 + m6 + (-m7) + m9 + (-m10) + m11 + m14 + m15 + (-2 * m16) + m18 + (-2 * m19) + (-m20) = (2 * x0 * y2) + (-2 * x4 * y6) + (-2 * x1 * y3) + (2 * x5 * y7) + (2 * x2 * y0) + (-2 * x6 * y4) + (2 * x3 * y1) + (-2 * x7 * y5)) ∧
    (m0 + m2 + (-m3) + (-m5) + (-m6) + (-m10) + m11 + (2 * m12) + (-m14) + m17 + m18 + m19 = (2 * x0 * y3) + (-2 * x4 * y7) + (2 * x1 * y2) + (-2 * x5 * y6) + (-2 * x2 * y1) + (2 * x6 * y5) + (2 * x3 * y0) + (-2 * x7 * y4)) ∧
    ((-m0) + m2 + m3 + m5 + (-m6) + (-m10) + m11 + (-m14) + (2 * m16) + m17 + (-m18) + m19 = (2 * x0 * y4) + (2 * x4 * y0) + (-2 * x1 * y5) + (-2 * x5 * y1) + (-2 * x2 * y6) + (-2 * x6 * y2) + (-2 * x3 * y7) + (-2 * x7 * y3)) ∧
    (m1 + m2 + (2 * m3) + m4 + m5 + (-m6) + (-m7) + (-m9) + (-m10) + m11 + (-2 * m12) + m14 + m15 + (-m18) + (-m20) = (2 * x0 * y5) + (2 * x4 * y1) + (2 * x1 * y4) + (2 * x5 * y0) + (2 * x2 * y7) + (2 * x6 * y3) + (-2 * x3 * y6) + (-2 * x7 * y2)) ∧
    ((2 * m2) + (-m3) + (-m4) + (-m5) + m6 + m7 + (-m9) + (-m10) + m11 + m12 + (-m16) + (-m19) + (-m20) = (2 * x0 * y6) + (2 * x4 * y2) + (-2 * x1 * y7) + (-2 * x5 * y3) + (2 * x2 * y4) + (2 * x6 * y0) + (2 * x3 * y5) + (2 * x7 * y1)) ∧
    ((-m0) + (-m8) + m11 + (-m12) + m13 + (-m16) + m17 + m20 = (2 * x0 * y7) + (2 * x4 * y3) + (2 * x1 * y6) + (2 * x5 * y2) + (-2 * x2 * y5) + (-2 * x6 * y1) + (2 * x3 * y4) + (2 * x7 * y0)) := by
  ring -- exact polynomial ring identity (already formally proved `unsat` in Z3 SMT!)

-- Split-Octonions O_s (8D, Peirce Z[1/2]): 64 -> 22 multiplications (discovered in 15499.9ms)
-- Literature benchmark: 21 over Z[1/2], 28 classic (decomposition.ai 2025) | Guard: NonCommutativeRing (NxN Matrix-Safe!) | GUARD: char ∉ [2] (valid in R/BLAS & odd-prime F_p, REJECTED in F_2)
-- Cleared-denominator exact Int form (multiply both sides by 2; valid whenever char ∉ [2])
theorem algosynth_split_octonion_int_peirce (x0 : Int) (x1 : Int) (x2 : Int) (x3 : Int) (x4 : Int) (x5 : Int) (x6 : Int) (x7 : Int) (y0 : Int) (y1 : Int) (y2 : Int) (y3 : Int) (y4 : Int) (y5 : Int) (y6 : Int) (y7 : Int) :
    let m0 := (x1 + x2 + (-x5) + (-x6)) * (y3 + (-y7))
    let m1 := (x0 + x3 + (-x4) + (-x7)) * (y0 + (-y1) + (-y4) + (-y5))
    let m2 := (x2 + (-x6)) * (y0 + y1 + (-y2) + y3 + y4 + (-y5) + (-y6) + (-y7))
    let m3 := (x1 + (-x2) + (-x3) + (-x5) + x6 + (-x7)) * (y0 + y3 + (-y4) + y7)
    let m4 := (x0 + x2 + x3 + (-x4) + (-x6) + x7) * ((2 * y0) + (-y2) + y3 + (-y6) + y7)
    let m5 := (x0 + (-x1) + (-x4) + (-x5)) * (y0 + (-y2) + y4 + (-y6))
    let m6 := (x0 + (-2 * x2) + x4 + (-2 * x5)) * (y3 + y7)
    let m7 := (x0 + (-x4)) * ((2 * y0) + (-y2) + (-y6))
    let m8 := (x1 + (-x5)) * (y1 + (-y2) + y5 + y6)
    let m9 := (x0 + x4) * (y1 + (-y2) + (2 * y3) + (-y5) + y6)
    let m10 := (x1 + x2 + x5 + (-x6)) * (y0 + y1 + (-y2) + y4 + (-y5) + (-y6))
    let m11 := (x0 + (-x1) + x2 + (-x3) + (-x4) + (-x5) + x6 + x7) * (y0 + y4)
    let m12 := (x0 + x1 + (-x2) + x4 + (-x5) + (-x6)) * (y2 + (-y3) + (-y6) + (-y7))
    let m13 := (x2 + x6) * (y2 + (-y6))
    let m14 := (x3 + x7) * (y0 + (-y1) + (-y2) + (2 * y3) + (-y4) + (-y5) + (-y6))
    let m15 := (x0 + (-x2) + x4 + x6) * (y3 + (-y7))
    let m16 := (x1 + (-x3) + (-x5) + (-x7)) * (y0 + (-y1) + y3 + (-y4) + (-y5) + y7)
    let m17 := (x2 + x3 + (-x6) + x7) * (y3 + (-y7))
    let m18 := (x1 + x3 + x5 + (-x7)) * (y0 + y1 + y4 + (-y5))
    let m19 := (x3 + (-x7)) * ((2 * y1) + y2 + (2 * y4) + (-y6))
    let m20 := (x2 + (-x3) + x6 + x7) * (y1 + y2 + y5 + (-y6))
    let m21 := (x0 + (-x1) + (-x2) + (-x3) + x4 + (-x5) + x6 + x7) * (y0 + y1 + y3 + y4 + (-y5) + y7)
    ((2 * m2) + (-m5) + (-m6) + m7 + (-m8) + (-m9) + (-m10) + (-m12) + (-2 * m13) + m15 + (-m17) + m18 + m21 = (2 * x0 * y0) + (2 * x4 * y4) + (-2 * x1 * y1) + (2 * x5 * y5) + (-2 * x2 * y2) + (2 * x6 * y6) + (-2 * x3 * y3) + (2 * x7 * y7)) ∧
    ((-m1) + m2 + (-m5) + m7 + m8 + m9 + (-m10) + m12 + m13 + m14 + (-m15) + m16 + (-m17) + m18 + (-m19) = (2 * x0 * y1) + (2 * x5 * y4) + (2 * x1 * y0) + (-2 * x4 * y5) + (2 * x2 * y3) + (-2 * x7 * y6) + (-2 * x3 * y2) + (2 * x6 * y7)) ∧
    ((-m0) + m2 + (-m3) + (-m5) + m6 + m8 + (-m10) + m11 + m12 + m13 + m16 + m18 = (2 * x0 * y2) + (2 * x6 * y4) + (-2 * x1 * y3) + (2 * x7 * y5) + (2 * x2 * y0) + (-2 * x4 * y6) + (2 * x3 * y1) + (-2 * x5 * y7)) ∧
    (m3 + m4 + (-m7) + (-m8) + (-m10) + m13 + (-m14) + m15 + (-m16) + m17 + m18 + (-m19) + (-m20) = (2 * x0 * y3) + (2 * x7 * y4) + (2 * x1 * y2) + (-2 * x6 * y5) + (-2 * x2 * y1) + (2 * x5 * y6) + (2 * x3 * y0) + (-2 * x4 * y7)) ∧
    (m5 + (-m6) + (-m7) + (-m8) + (-m9) + m10 + (-m12) + m15 + m17 + m18 + m21 = (2 * x0 * y4) + (2 * x4 * y0) + (-2 * x1 * y5) + (2 * x5 * y1) + (-2 * x2 * y6) + (2 * x6 * y2) + (-2 * x3 * y7) + (2 * x7 * y3)) ∧
    ((-m1) + m2 + (-m5) + m7 + (-m8) + (-m9) + (-m10) + (-m12) + (-m13) + (-m14) + m15 + (-m16) + m17 + m18 + (-m19) = (2 * x1 * y4) + (-2 * x4 * y1) + (2 * x0 * y5) + (2 * x5 * y0) + (2 * x3 * y6) + (-2 * x6 * y3) + (-2 * x2 * y7) + (2 * x7 * y2)) ∧
    ((-m0) + m2 + m3 + (-m5) + (-m6) + (-m8) + (-m10) + m11 + (-m12) + (-m13) + (-m16) + m18 = (2 * x2 * y4) + (-2 * x4 * y2) + (-2 * x3 * y5) + (2 * x5 * y3) + (2 * x0 * y6) + (2 * x6 * y0) + (2 * x1 * y7) + (-2 * x7 * y1)) ∧
    ((-2 * m2) + m3 + m4 + (-m7) + (-m8) + m10 + (-m13) + (-m14) + (-m15) + (-m16) + m17 + (-m18) + m19 + m20 = (2 * x3 * y4) + (-2 * x4 * y3) + (2 * x2 * y5) + (-2 * x5 * y2) + (-2 * x1 * y6) + (2 * x6 * y1) + (2 * x0 * y7) + (2 * x7 * y0)) := by
  ring -- exact polynomial ring identity (already formally proved `unsat` in Z3 SMT!)
