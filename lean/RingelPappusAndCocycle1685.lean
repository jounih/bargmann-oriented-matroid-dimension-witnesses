/-
  RingelPappusAndCocycle1685.lean — Zero-Mathlib Lean 4.36.0 Exact Kernel Certificate
  for Probe 1685:
    1. Universal Z[omega] iterated 9-path (m_r = 4) guarded nullspace for all linear tapers;
    2. Cut-free simplicial 2-cocycle code C_tri at N=4,5 (|C_tri| = (N-1)!, d_min = N-2,
       and 100% 1-shot disjoint-witness majority recovery against every single-triangle flip);
    3. Exhaustive 1,024-state N=5 rank-3 chirotope census: exact C_GP in {0, 2},
       384 spherical chirotopes, and 264 2D planar order types via 4-path affine Radon check;
    4. Universal 9-monomial degree-7 integer Pappus syzygy over ALL V : Fin 9 -> Z^3,
       explicit 84-sign Ringel(9) state passing ALL 630 GP and ALL 126 Radon quantum checks
       with ZERO failure, and universal formal proof that NO 9 points in Z^3 realize Ringel(9);
    5. Universal all-N (N >= 3, c in {0,1}) Jacobi real-spectrum & Routh-Hurwitz positivity.

  Zero Mathlib, zero Float, zero sorry, zero axiom, zero native_decide.
-/

namespace RingelPappusAndCocycle1685

-- ============================================================================
-- 1. Universal Z[omega] Iterated 9-Path (m_r = 4) Guarded Nullspace
-- ============================================================================

structure Eis where
  a : Int
  b : Int
deriving DecidableEq, Repr

namespace Eis
def zero : Eis := ⟨0, 0⟩
def add (x y : Eis) : Eis := ⟨x.a + y.a, x.b + y.b⟩
def smul (k : Int) (x : Eis) : Eis := ⟨k * x.a, k * x.b⟩

/-- Exact Eisenstein representation of omega^(s mod 3) for s in Z. -/
def omegaPow (s : Int) : Eis :=
  match ((s % 3) + 3) % 3 with
  | 0 => ⟨1, 0⟩
  | 1 => ⟨0, 1⟩
  | _ => ⟨-1, -1⟩
end Eis

/-- Exact trinomial coefficients of (z^{-1} + 1 + z)^4 for s in [-4..4]:
    1, 4, 10, 16, 19, 16, 10, 4, 1. -/
def trinom4 : Int → Int
  | -4 => 1
  | -3 => 4
  | -2 => 10
  | -1 => 16
  | 0  => 19
  | 1  => 16
  | 2  => 10
  | 3  => 4
  | 4  => 1
  | _  => 0

/-- Iterated 9-path (m_r = 4) 3-link operator applied to ANY three linear tapers
    p_k(j) = c_k * j + d_k (here general shifted product (j1 - s)(j2 - s)(j3 - s))
    at a good holonomy triangle (z1 z2 z3 = omega). -/
def iterated9PathLinear (j1 j2 j3 : Int) : Eis :=
  let term (s : Int) : Eis :=
    Eis.smul (trinom4 s * (j1 - s) * (j2 - s) * (j3 - s)) (Eis.omegaPow s)
  Eis.add (term (-4))
    (Eis.add (term (-3))
      (Eis.add (term (-2))
        (Eis.add (term (-1))
          (Eis.add (term 0)
            (Eis.add (term 1)
              (Eis.add (term 2)
                (Eis.add (term 3) (term 4))))))))

/-- Universal exact nullspace theorem: (U^{-1} + I + U)^4 annihilates every
    3-link linear-taper product (j1 - s)(j2 - s)(j3 - s) over Z[omega] identically
    for ALL integers j1, j2, j3! -/
theorem poly_taper_iterated_nullspace_z_omega (j1 j2 j3 : Int) :
    iterated9PathLinear j1 j2 j3 = Eis.zero := by
  unfold iterated9PathLinear trinom4 Eis.add Eis.smul Eis.omegaPow Eis.zero
  simp only []
  grind

-- ============================================================================
-- 2. Cut-Free Simplicial 2-Cocycle Code C_tri at N = 4 and N = 5
--    |C_tri(N)| = (N - 1)!, d_min = N - 2, and 100% 1-shot majority recovery
-- ============================================================================

def bitAt (s t : Nat) : Nat := (s >>> t) &&& 1

/-- Convert bit (0 -> +1, 1 -> -1) to Int. -/
def signOfBit (s t : Nat) : Int := if bitAt s t == 0 then 1 else -1

def sumOverBits (f : Nat → Nat) : Nat → Nat → Nat
  | 0, s => f s
  | d + 1, s => sumOverBits f d (2 * s) + sumOverBits f d (2 * s + 1)

def allOverBits (p : Nat → Bool) : Nat → Nat → Bool
  | 0, s => p s
  | d + 1, s => allOverBits p d (2 * s) && allOverBits p d (2 * s + 1)

def popcountNat : Nat → Nat → Nat
  | 0, _ => 0
  | k + 1, x => (x &&& 1) + popcountNat k (x >>> 1)

/-- N = 4: 4 triples 0:(0,1,2), 1:(0,1,3), 2:(0,2,3), 3:(1,2,3).
    Single tetrahedron coboundary: chi(1,2,3) - chi(0,2,3) + chi(0,1,3) - chi(0,1,2) = 0. -/
def isCocycleN4 (s : Nat) : Bool :=
  signOfBit s 3 - signOfBit s 2 + signOfBit s 1 - signOfBit s 0 == 0

def countCocycleN4 : Nat :=
  sumOverBits (fun s => if isCocycleN4 s then 1 else 0) 4 0

def checkDistN4 : Bool :=
  allOverBits (fun s =>
    if !isCocycleN4 s then true
    else
      -- Every other valid codeword has Hamming distance >= 2, and strictly 4 at distance 2 (Wait: at N=4 there are 6 codewords: 4 at dist 2 and 1 antipodal at dist 4!)
      let okAll := allOverBits (fun t =>
        if !isCocycleN4 t || s == t then true
        else popcountNat 4 (s ^^^ t) >= 2) 4 0
      let cnt2 := sumOverBits (fun t =>
        if isCocycleN4 t && popcountNat 4 (s ^^^ t) == 2 then 1 else 0) 4 0
      okAll && cnt2 == 4) 4 0

/-- N = 5: 10 triples:
    0:(0,1,2), 1:(0,1,3), 2:(0,1,4), 3:(0,2,3), 4:(0,2,4),
    5:(0,3,4), 6:(1,2,3), 7:(1,2,4), 8:(1,3,4), 9:(2,3,4).
    5 tetrahedra:
    (0,1,2,3): 6-3+1-0; (0,1,2,4): 7-4+2-0; (0,1,3,4): 8-5+2-1;
    (0,2,3,4): 9-5+4-3; (1,2,3,4): 9-8+7-6. -/
def tetCoboundaryN5 (s : Nat) (tet : Nat) : Int :=
  match tet with
  | 0 => signOfBit s 6 - signOfBit s 3 + signOfBit s 1 - signOfBit s 0
  | 1 => signOfBit s 7 - signOfBit s 4 + signOfBit s 2 - signOfBit s 0
  | 2 => signOfBit s 8 - signOfBit s 5 + signOfBit s 2 - signOfBit s 1
  | 3 => signOfBit s 9 - signOfBit s 5 + signOfBit s 4 - signOfBit s 3
  | _ => signOfBit s 9 - signOfBit s 8 + signOfBit s 7 - signOfBit s 6

def isCocycleN5 (s : Nat) : Bool :=
  tetCoboundaryN5 s 0 == 0 && tetCoboundaryN5 s 1 == 0 &&
  tetCoboundaryN5 s 2 == 0 && tetCoboundaryN5 s 3 == 0 &&
  tetCoboundaryN5 s 4 == 0

def countCocycleN5 : Nat :=
  sumOverBits (fun s => if isCocycleN5 s then 1 else 0) 10 0

/-- Exhaustive depth-10 binary-tree checks over all 2^10 = 1,024 N=5 states (zero deep recursion!). -/
def checkAllPairsDistN5 : Bool :=
  allOverBits (fun s =>
    if !isCocycleN5 s then true
    else
      let minOk := allOverBits (fun t =>
        if !isCocycleN5 t || s == t then true
        else popcountNat 10 (s ^^^ t) >= 3) 10 0
      let cnt3 := sumOverBits (fun t =>
        if isCocycleN5 t && popcountNat 10 (s ^^^ t) == 3 then 1 else 0) 10 0
      minOk && cnt3 == 5) 10 0

/-- 1-shot disjoint-witness majority decoder on N = 5 (each triangle has N-3 = 2 disjoint
    tetrahedral witnesses + self = 3 independent votes; strict majority repairs ANY 1-bit flip!). -/
def decodeTriangleN5 (s : Nat) (t : Nat) : Int :=
  let selfVote := signOfBit s t
  let est (v : Int) : Int := if v > 0 then 1 else if v < 0 then -1 else 0
  let (w1, w2) :=
    match t with
    | 0 => (signOfBit s 6 - signOfBit s 3 + signOfBit s 1, signOfBit s 7 - signOfBit s 4 + signOfBit s 2)
    | 1 => (signOfBit s 0 + signOfBit s 3 - signOfBit s 6, signOfBit s 8 - signOfBit s 5 + signOfBit s 2)
    | 2 => (signOfBit s 0 + signOfBit s 4 - signOfBit s 7, signOfBit s 1 + signOfBit s 5 - signOfBit s 8)
    | 3 => (signOfBit s 6 + signOfBit s 1 - signOfBit s 0, signOfBit s 9 - signOfBit s 5 + signOfBit s 4)
    | 4 => (signOfBit s 7 + signOfBit s 2 - signOfBit s 0, signOfBit s 3 + signOfBit s 5 - signOfBit s 9)
    | 5 => (signOfBit s 8 + signOfBit s 2 - signOfBit s 1, signOfBit s 9 + signOfBit s 4 - signOfBit s 3)
    | 6 => (signOfBit s 3 - signOfBit s 1 + signOfBit s 0, signOfBit s 9 - signOfBit s 8 + signOfBit s 7)
    | 7 => (signOfBit s 4 - signOfBit s 2 + signOfBit s 0, signOfBit s 6 + signOfBit s 8 - signOfBit s 9)
    | 8 => (signOfBit s 5 - signOfBit s 2 + signOfBit s 1, signOfBit s 9 + signOfBit s 7 - signOfBit s 6)
    | _ => (signOfBit s 5 - signOfBit s 4 + signOfBit s 3, signOfBit s 8 - signOfBit s 7 + signOfBit s 6)
  let total := selfVote + est w1 + est w2
  if total > 0 then 1 else -1

def checkOneShotOnStateN5 (s : Nat) : Bool :=
  let okErr (e : Nat) : Bool :=
    let noisy := s ^^^ (1 <<< e)
    decodeTriangleN5 noisy 0 == signOfBit s 0 &&
    decodeTriangleN5 noisy 1 == signOfBit s 1 &&
    decodeTriangleN5 noisy 2 == signOfBit s 2 &&
    decodeTriangleN5 noisy 3 == signOfBit s 3 &&
    decodeTriangleN5 noisy 4 == signOfBit s 4 &&
    decodeTriangleN5 noisy 5 == signOfBit s 5 &&
    decodeTriangleN5 noisy 6 == signOfBit s 6 &&
    decodeTriangleN5 noisy 7 == signOfBit s 7 &&
    decodeTriangleN5 noisy 8 == signOfBit s 8 &&
    decodeTriangleN5 noisy 9 == signOfBit s 9
  okErr 0 && okErr 1 && okErr 2 && okErr 3 && okErr 4 &&
  okErr 5 && okErr 6 && okErr 7 && okErr 8 && okErr 9

def checkOneShotRepairN5 : Bool :=
  allOverBits (fun s => if !isCocycleN5 s then true else checkOneShotOnStateN5 s) 10 0

theorem cocycle_code_n4_exact : countCocycleN4 = 6 ∧ checkDistN4 = true := by decide
theorem cocycle_code_n5_exact :
    countCocycleN5 = 24 ∧ checkAllPairsDistN5 = true ∧ checkOneShotRepairN5 = true := by decide

-- ============================================================================
-- 3. N = 5 Rank-3 Chirotope Exact {0,2} Defect Spectrum & 264 2D Planar Census
-- ============================================================================

def gpFailN5 (s i1 i2 c1 i3 i4 c2 i5 i6 c3 : Nat) : Nat :=
  let p1 := bitAt s i1 ^^^ bitAt s i2 ^^^ c1
  let p2 := bitAt s i3 ^^^ bitAt s i4 ^^^ c2
  let p3 := bitAt s i5 ^^^ bitAt s i6 ^^^ c3
  if p1 == p2 && p2 == p3 then 1 else 0

def defectsGPN5 (s : Nat) : Nat :=
  gpFailN5 s 0 5 0 1 4 1 2 3 0 +
  gpFailN5 s 0 8 1 1 7 0 2 6 1 +
  gpFailN5 s 0 9 0 3 7 1 4 6 0 +
  gpFailN5 s 1 9 1 3 8 0 5 6 1 +
  gpFailN5 s 2 9 0 4 8 1 5 7 0

def radonFailTetN5 (s tet : Nat) : Nat :=
  let dc := tetCoboundaryN5 s tet
  if dc == 4 || dc == -4 then 1 else 0

def defectsRadonN5 (s : Nat) : Nat :=
  radonFailTetN5 s 0 + radonFailTetN5 s 1 + radonFailTetN5 s 2 +
  radonFailTetN5 s 3 + radonFailTetN5 s 4

def allN5CGPInZeroTwo : Bool :=
  allOverBits (fun s => let d := defectsGPN5 s; d == 0 || d == 2) 10 0

def countSphericalN5 : Nat :=
  sumOverBits (fun s => if defectsGPN5 s == 0 then 1 else 0) 10 0

def countPlanarN5 : Nat :=
  sumOverBits (fun s => if defectsGPN5 s == 0 && defectsRadonN5 s == 0 then 1 else 0) 10 0

theorem chirotope_n5_even_defect_and_264_planar :
    allN5CGPInZeroTwo = true ∧ countSphericalN5 = 384 ∧ countPlanarN5 = 264 := by decide

-- ============================================================================
-- 4. Universal 9-Monomial Degree-7 Integer Pappus Syzygy & Ringel(9) Theorem
--    Proves BOTH:
--      (a) Explicit 84-sign Ringel(9) passes ALL 630 GP and 126 Radon checks (0 failures);
--      (b) Universal 9-monomial integer bracket identity holds for ALL V : Fin 9 -> Z^3;
--      (c) NO 9 integer vectors V : Fin 9 -> Z^3 can realize Ringel(9)'s sign table!
-- ============================================================================

structure Vec3 where
  x : Int
  y : Int
  z : Int
deriving DecidableEq, Repr

def vadd (u v : Vec3) : Vec3 := ⟨u.x + v.x, u.y + v.y, u.z + v.z⟩
def vsub (u v : Vec3) : Vec3 := ⟨u.x - v.x, u.y - v.y, u.z - v.z⟩
def vsmul (k : Int) (v : Vec3) : Vec3 := ⟨k * v.x, k * v.y, k * v.z⟩

def det3 (u v w : Vec3) : Int :=
  u.x * (v.y * w.z - v.z * w.y) -
  u.y * (v.x * w.z - v.z * w.x) +
  u.z * (v.x * w.y - v.y * w.x)

-- Elementary multilinearity & antisymmetry of det3 (each 1-line grind)
theorem det3_add_left (u1 u2 v w : Vec3) :
    det3 (vadd u1 u2) v w = det3 u1 v w + det3 u2 v w := by
  unfold det3 vadd; grind

theorem det3_add_mid (u v1 v2 w : Vec3) :
    det3 u (vadd v1 v2) w = det3 u v1 w + det3 u v2 w := by
  unfold det3 vadd; grind

theorem det3_add_right (u v w1 w2 : Vec3) :
    det3 u v (vadd w1 w2) = det3 u v w1 + det3 u v w2 := by
  unfold det3 vadd; grind

theorem det3_smul_left (k : Int) (u v w : Vec3) :
    det3 (vsmul k u) v w = k * det3 u v w := by
  unfold det3 vsmul; grind

theorem det3_smul_mid (k : Int) (u v w : Vec3) :
    det3 u (vsmul k v) w = k * det3 u v w := by
  unfold det3 vsmul; grind

theorem det3_smul_right (k : Int) (u v w : Vec3) :
    det3 u v (vsmul k w) = k * det3 u v w := by
  unfold det3 vsmul; grind

theorem det3_swap12 (u v w : Vec3) : det3 v u w = -det3 u v w := by
  unfold det3; grind

theorem det3_swap23 (u v w : Vec3) : det3 u w v = -det3 u v w := by
  unfold det3; grind

theorem det3_swap13 (u v w : Vec3) : det3 w v u = -det3 u v w := by
  unfold det3; grind

-- Vector equality helper
theorem vec3_ext {u v : Vec3} (hx : u.x = v.x) (hy : u.y = v.y) (hz : u.z = v.z) : u = v := by
  cases u; cases v; simp_all

-- The 3 exact Cramer decompositions for Q6, Q7, Q8 (each involves <= 5 vectors!)
def Qvec (a b c d : Vec3) : Vec3 :=
  vsub (vsmul (det3 a b d) c) (vsmul (det3 a b c) d)

theorem cramer_Q6 (v0 v1 v3 v4 v6 : Vec3) :
    vsmul (det3 v0 v1 v6) (Qvec v0 v4 v1 v3) =
    vadd (vsmul (-(det3 v0 v4 v1 * det3 v0 v1 v3)) v6)
         (vadd (vsmul (det3 v0 v4 v6 * det3 v0 v1 v3) v1)
               (vsmul (det3 v1 v3 v6 * det3 v0 v4 v1) v0)) := by
  apply vec3_ext <;> (unfold Qvec det3 vadd vsub vsmul; grind)

theorem cramer_Q7 (v0 v2 v3 v4 v5 v7 : Vec3) :
    vsmul (det3 v2 v4 v7) (Qvec v0 v5 v2 v3) =
    vadd (vsmul (det3 v0 v5 v2 * det3 v2 v3 v4) v7)
         (vadd (vsmul (-(det3 v0 v5 v7 * det3 v2 v3 v4)) v2)
               (vsmul (det3 v2 v3 v7)
                      (vsub (vsmul (det3 v0 v2 v5) v4) (vsmul (det3 v0 v4 v5) v2)))) := by
  apply vec3_ext <;> (unfold Qvec det3 vadd vsub vsmul; grind)

theorem cramer_Q8 (v1 v2 v4 v5 v8 : Vec3) :
    vsmul (det3 v1 v2 v8) (Qvec v1 v5 v2 v4) =
    vadd (vsmul (-(det3 v1 v5 v2 * det3 v1 v2 v4)) v8)
         (vadd (vsmul (det3 v1 v5 v8 * det3 v1 v2 v4) v2)
               (vsmul (det3 v2 v4 v8 * det3 v1 v5 v2) v1)) := by
  apply vec3_ext <;> (unfold Qvec det3 vadd vsub vsmul; grind)

-- Fundamental 5-vector Grassmann-Plucker identity over Z^3 (1-line grind!)
theorem gp_det3 (p a b c d : Vec3) :
    det3 p a b * det3 p c d - det3 p a c * det3 p b d + det3 p a d * det3 p b c = 0 := by
  unfold det3; grind

theorem det3_sub_left (u1 u2 v w : Vec3) :
    det3 (vsub u1 u2) v w = det3 u1 v w - det3 u2 v w := by
  unfold det3 vsub; grind

theorem det3_v1_Q7_Q8 (v0 v1 v2 v3 v4 v5 : Vec3) :
    det3 v1 (Qvec v0 v5 v2 v3) (Qvec v1 v5 v2 v4) =
    det3 v1 v2 v4 * det3 v0 v1 v5 * det3 v2 v3 v5 := by
  unfold Qvec det3 vsub vsmul; grind

theorem det3_v3_Q7_Q8 (v0 v1 v2 v3 v4 v5 : Vec3) :
    det3 v3 (Qvec v0 v5 v2 v3) (Qvec v1 v5 v2 v4) =
    -(det3 v0 v5 v3 * det3 v1 v5 v2 * det3 v3 v2 v4) := by
  unfold Qvec det3 vsub vsmul; grind

theorem det3_v0_Q7_Q8 (v0 v1 v2 v3 v4 v5 : Vec3) :
    det3 v0 (Qvec v0 v5 v2 v3) (Qvec v1 v5 v2 v4) =
    det3 v0 v2 v3 * det3 v0 v1 v5 * det3 v2 v4 v5 := by
  unfold Qvec det3 vsub vsmul; grind

theorem det3_v6_v2_Q8 (v1 v2 v4 v5 v6 : Vec3) :
    det3 v6 v2 (Qvec v1 v5 v2 v4) = -(det3 v1 v5 v2 * det3 v6 v2 v4) := by
  unfold Qvec det3 vsub vsmul; grind

theorem det3_v6_e7b_Q8 (v0 v1 v2 v4 v5 v6 : Vec3) :
    det3 v6 (vsub (vsmul (det3 v0 v2 v5) v4) (vsmul (det3 v0 v4 v5) v2)) (Qvec v1 v5 v2 v4) =
    det3 v0 v1 v5 * det3 v2 v4 v5 * det3 v6 v2 v4 := by
  unfold Qvec det3 vsub vsmul; grind

/-- Exact 4-GP proof of det3(Q6, Q7, Q8) (fast, zero 6-vector blowup!). -/
theorem det3_Q6_Q7_Q8 (v0 v1 v2 v3 v4 v5 : Vec3) :
    det3 (Qvec v0 v4 v1 v3) (Qvec v0 v5 v2 v3) (Qvec v1 v5 v2 v4) =
    det3 v2 v3 v5 * det3 v1 v3 v4 * det3 v0 v4 v5 * det3 v0 v1 v2 +
    det3 v0 v5 v2 * det3 v1 v2 v3 * det3 v0 v1 v4 * det3 v3 v4 v5 := by
  have hexp : det3 (Qvec v0 v4 v1 v3) (Qvec v0 v5 v2 v3) (Qvec v1 v5 v2 v4) =
      det3 v0 v4 v3 * (det3 v1 v2 v4 * det3 v0 v1 v5 * det3 v2 v3 v5) +
      det3 v0 v4 v1 * (det3 v0 v5 v3 * det3 v1 v5 v2 * det3 v3 v2 v4) := by
    change det3 (vsub (vsmul (det3 v0 v4 v3) v1) (vsmul (det3 v0 v4 v1) v3))
                (Qvec v0 v5 v2 v3) (Qvec v1 v5 v2 v4) = _
    rw [det3_sub_left, det3_smul_left, det3_smul_left, det3_v1_Q7_Q8, det3_v3_Q7_Q8]
    grind
  rw [hexp]
  have hgp1 : det3 v0 v4 v3 * det3 v1 v2 v4 =
      det3 v0 v4 v1 * det3 v3 v2 v4 + det3 v0 v4 v2 * det3 v1 v3 v4 := by
    have h := gp_det3 v4 v0 v3 v1 v2
    have s1 : det3 v4 v0 v3 = -det3 v0 v4 v3 := by unfold det3; grind
    have s2 : det3 v4 v1 v2 = det3 v1 v2 v4 := by unfold det3; grind
    have s3 : det3 v4 v0 v1 = -det3 v0 v4 v1 := by unfold det3; grind
    have s4 : det3 v4 v3 v2 = det3 v3 v2 v4 := by unfold det3; grind
    have s5 : det3 v4 v0 v2 = -det3 v0 v4 v2 := by unfold det3; grind
    have s6 : det3 v4 v3 v1 = -det3 v1 v3 v4 := by unfold det3; grind
    grind
  have hgp2 : det3 v0 v4 v2 * det3 v0 v1 v5 - det3 v0 v4 v5 * det3 v0 v1 v2 =
      det3 v0 v4 v1 * det3 v0 v2 v5 := by
    have h := gp_det3 v0 v4 v2 v1 v5
    have s1 : det3 v0 v4 v1 = det3 v0 v4 v1 := rfl
    have s2 : det3 v0 v2 v1 = -det3 v0 v1 v2 := by unfold det3; grind
    grind
  have hgp3 : det3 v2 v3 v5 * det3 v0 v1 v5 + det3 v0 v5 v3 * det3 v1 v5 v2 =
      det3 v0 v2 v5 * det3 v1 v3 v5 := by
    have h := gp_det3 v5 v2 v3 v0 v1
    have s1 : det3 v5 v2 v3 = det3 v2 v3 v5 := by unfold det3; grind
    have s2 : det3 v5 v0 v1 = det3 v0 v1 v5 := by unfold det3; grind
    have s3 : det3 v5 v2 v0 = -det3 v0 v2 v5 := by unfold det3; grind
    have s4 : det3 v5 v3 v1 = -det3 v1 v3 v5 := by unfold det3; grind
    have s5 : det3 v5 v2 v1 = det3 v1 v5 v2 := by unfold det3; grind
    have s6 : det3 v5 v3 v0 = det3 v0 v5 v3 := by unfold det3; grind
    grind
  have hgp4 : det3 v3 v2 v4 * det3 v1 v3 v5 + det3 v2 v3 v5 * det3 v1 v3 v4 -
      det3 v1 v2 v3 * det3 v3 v4 v5 = 0 := by
    have h := gp_det3 v3 v1 v2 v4 v5
    have s1 : det3 v3 v1 v2 = det3 v1 v2 v3 := by unfold det3; grind
    have s2 : det3 v3 v1 v4 = -det3 v1 v3 v4 := by unfold det3; grind
    have s3 : det3 v3 v2 v5 = -det3 v2 v3 v5 := by unfold det3; grind
    have s4 : det3 v3 v1 v5 = -det3 v1 v3 v5 := by unfold det3; grind
    grind
  have s052 : det3 v0 v5 v2 = -det3 v0 v2 v5 := det3_swap23 v0 v2 v5
  have s014 : det3 v0 v1 v4 = -det3 v0 v4 v1 := det3_swap23 v0 v4 v1
  grind

/-- Universal 9-monomial degree-7 integer Pappus syzygy over ALL 9 points in Z^3! -/
theorem pappus_syzygy_universal (v0 v1 v2 v3 v4 v5 v6 v7 v8 : Vec3) :
    let b := det3
    let M678 :=  b v0 v4 v1 * b v0 v1 v3 * b v0 v5 v2 * b v2 v3 v4 * b v1 v5 v2 * b v1 v2 v4
    let M012 :=  b v0 v1 v6 * b v2 v4 v7 * b v1 v2 v8 * b v2 v3 v5 * b v1 v3 v4 * b v0 v4 v5
    let M345 :=  b v0 v1 v6 * b v2 v4 v7 * b v1 v2 v8 * b v0 v5 v2 * b v1 v2 v3 * b v0 v1 v4
    let M046 := -(b v0 v1 v3 * b v2 v4 v7 * b v1 v2 v8 * b v1 v2 v4 * b v0 v1 v5 * b v2 v3 v5)
    let M136 := -(b v0 v4 v1 * b v2 v4 v7 * b v1 v2 v8 * b v0 v2 v3 * b v0 v1 v5 * b v2 v4 v5)
    let M057 :=  b v0 v4 v1 * b v0 v1 v3 * b v2 v3 v4 * b v1 v2 v8 * b v1 v5 v2 * b v6 v2 v4
    let M237 :=  b v0 v4 v1 * b v0 v1 v3 * b v1 v2 v8 * b v0 v1 v5 * b v2 v4 v5 * b v6 v2 v4
    let M158 :=  b v0 v4 v1 * b v0 v1 v3 * b v0 v5 v2 * b v2 v3 v4 * b v1 v2 v4 * b v6 v7 v2
    let M248 :=  b v0 v4 v1 * b v0 v1 v3 * b v0 v5 v2 * b v2 v3 v4 * b v1 v5 v2 * b v6 v7 v1
    M678 * b v6 v7 v8 =
      M012 * b v0 v1 v2 + M345 * b v3 v4 v5 + M046 * b v0 v4 v6 + M136 * b v1 v3 v6 +
      M057 * b v0 v5 v7 + M237 * b v2 v3 v7 + M158 * b v1 v5 v8 + M248 * b v2 v4 v8 := by
  intro b M678 M012 M345 M046 M136 M057 M237 M158 M248
  let Q6 := Qvec v0 v4 v1 v3
  let Q7 := Qvec v0 v5 v2 v3
  let Q8 := Qvec v1 v5 v2 v4
  let A0 := vsmul (-(b v0 v4 v1 * b v0 v1 v3)) v6
  let E6 := vadd (vsmul (b v0 v4 v6 * b v0 v1 v3) v1) (vsmul (b v1 v3 v6 * b v0 v4 v1) v0)
  let B0 := vsmul (b v0 v5 v2 * b v2 v3 v4) v7
  let E7 := vadd (vsmul (-(b v0 v5 v7 * b v2 v3 v4)) v2)
                 (vsmul (b v2 v3 v7) (vsub (vsmul (b v0 v2 v5) v4) (vsmul (b v0 v4 v5) v2)))
  let C0 := vsmul (-(b v1 v5 v2 * b v1 v2 v4)) v8
  let E8 := vadd (vsmul (b v1 v5 v8 * b v1 v2 v4) v2) (vsmul (b v2 v4 v8 * b v1 v5 v2) v1)
  have hQ6 : vsmul (b v0 v1 v6) Q6 = vadd A0 E6 := cramer_Q6 v0 v1 v3 v4 v6
  have hQ7 : vsmul (b v2 v4 v7) Q7 = vadd B0 E7 := cramer_Q7 v0 v2 v3 v4 v5 v7
  have hQ8 : vsmul (b v1 v2 v8) Q8 = vadd C0 E8 := cramer_Q8 v1 v2 v4 v5 v8
  have hLHS : det3 (vsmul (b v0 v1 v6) Q6) (vsmul (b v2 v4 v7) Q7) (vsmul (b v1 v2 v8) Q8) =
      M012 * b v0 v1 v2 + M345 * b v3 v4 v5 := by
    rw [det3_smul_left, det3_smul_mid, det3_smul_right, det3_Q6_Q7_Q8]
    grind
  have hTele : det3 (vsmul (b v0 v1 v6) Q6) (vsmul (b v2 v4 v7) Q7) (vsmul (b v1 v2 v8) Q8) =
      det3 A0 B0 C0 +
      det3 E6 (vsmul (b v2 v4 v7) Q7) (vsmul (b v1 v2 v8) Q8) +
      det3 A0 E7 (vsmul (b v1 v2 v8) Q8) +
      det3 A0 B0 E8 := by
    have s1 : det3 (vsmul (b v0 v1 v6) Q6) (vsmul (b v2 v4 v7) Q7) (vsmul (b v1 v2 v8) Q8) =
        det3 A0 (vsmul (b v2 v4 v7) Q7) (vsmul (b v1 v2 v8) Q8) +
        det3 E6 (vsmul (b v2 v4 v7) Q7) (vsmul (b v1 v2 v8) Q8) := by
      rw [hQ6, det3_add_left]
    have s2 : det3 A0 (vsmul (b v2 v4 v7) Q7) (vsmul (b v1 v2 v8) Q8) =
        det3 A0 B0 (vsmul (b v1 v2 v8) Q8) +
        det3 A0 E7 (vsmul (b v1 v2 v8) Q8) := by
      rw [hQ7, det3_add_mid]
    have s3 : det3 A0 B0 (vsmul (b v1 v2 v8) Q8) =
        det3 A0 B0 C0 + det3 A0 B0 E8 := by
      rw [hQ8, det3_add_right]
    grind
  have hT0 : det3 A0 B0 C0 = M678 * b v6 v7 v8 := by
    dsimp only [A0, B0, C0]
    rw [det3_smul_left, det3_smul_mid, det3_smul_right]
    grind
  have hT1 : det3 E6 (vsmul (b v2 v4 v7) Q7) (vsmul (b v1 v2 v8) Q8) =
      -(M046 * b v0 v4 v6 + M136 * b v1 v3 v6) := by
    dsimp only [E6]
    rw [det3_add_left, det3_smul_left, det3_smul_mid, det3_smul_right,
        det3_smul_left, det3_smul_mid, det3_smul_right, det3_v1_Q7_Q8, det3_v0_Q7_Q8]
    grind
  have hT2 : det3 A0 E7 (vsmul (b v1 v2 v8) Q8) =
      -(M057 * b v0 v5 v7 + M237 * b v2 v3 v7) := by
    dsimp only [A0, E7]
    rw [det3_add_mid, det3_smul_left, det3_smul_mid, det3_smul_right,
        det3_smul_left, det3_smul_mid, det3_smul_right, det3_v6_v2_Q8, det3_v6_e7b_Q8]
    grind
  have hT3 : det3 A0 B0 E8 = -(M158 * b v1 v5 v8 + M248 * b v2 v4 v8) := by
    dsimp only [A0, B0, E8]
    rw [det3_add_right, det3_smul_left, det3_smul_mid, det3_smul_right,
        det3_smul_left, det3_smul_mid, det3_smul_right]
    grind
  rw [hT0, hT1, hT2, hT3] at hTele
  grind

-- Explicit 84-sign Ringel(9) bitmask from Probe 1685 (bit=0 -> +1, bit=1 -> -1)
def ringel9Mask : Nat := 0x81c7fe267c4fc0fb7e001

/-- Exact lexicographic index of sorted triple (a < b < c) in {0..8} (0..83). -/
def triIdx9 (a b c : Nat) : Nat :=
  (84 - (9 - a) * (8 - a) * (7 - a) / 6) +
  ((8 - a) * (7 - a) / 2 - (9 - b) * (8 - b) / 2) +
  (c - b - 1)

def sort3 (u v w : Nat) : Nat × Nat × Nat :=
  let (a, b) := if u <= v then (u, v) else (v, u)
  if w < a then (w, a, b)
  else if w < b then (a, w, b)
  else (a, b, w)

def tripleParity (u v w : Nat) : Nat :=
  ((if u > v then 1 else 0) + (if u > w then 1 else 0) + (if v > w then 1 else 0)) % 2

/-- Alternating bit (0 for +1, 1 for -1) of Ringel(9) on any distinct triple (u,v,w). -/
def ringelBit (u v w : Nat) : Nat :=
  let (a, b, c) := sort3 u v w
  ((ringel9Mask >>> triIdx9 a b c) &&& 1) ^^^ tripleParity u v w

def ringelSign (u v w : Nat) : Int :=
  if ringelBit u v w == 0 then 1 else -1

def gpFailRingel (e a b c d : Nat) : Nat :=
  let p1 := ringelBit e a b ^^^ ringelBit e c d
  let p2 := ringelBit e a c ^^^ ringelBit e b d ^^^ 1
  let p3 := ringelBit e a d ^^^ ringelBit e b c
  if p1 == p2 && p2 == p3 then 1 else 0

def radonFailRingel (a b c d : Nat) : Nat :=
  let dc := ringelSign b c d - ringelSign a c d + ringelSign a b d - ringelSign a b c
  if dc == 4 || dc == -4 then 1 else 0

/-- Structurally recursive loops (kernel-reducible under `decide`!) over all
    126 5-subsets (630 GP checks), 126 4-subsets (Radon), and 84 triples! -/
def sumRange (lo hi : Nat) (f : Nat → Nat) : Nat :=
  let rec go : Nat → Nat → Nat → Nat
    | 0, _, acc => acc
    | k + 1, i, acc => go k (i + 1) (acc + f i)
  go (hi - lo) lo 0

def allRange (lo hi : Nat) (p : Nat → Bool) : Bool :=
  let rec go : Nat → Nat → Bool
    | 0, _ => true
    | k + 1, i => p i && go k (i + 1)
  go (hi - lo) lo

def countRingelGPDefects : Nat :=
  sumRange 0 5 fun a =>
    sumRange (a + 1) 6 fun b =>
      sumRange (b + 1) 7 fun c =>
        sumRange (c + 1) 8 fun d =>
          sumRange (d + 1) 9 fun e =>
            gpFailRingel a b c d e + gpFailRingel b a c d e +
            gpFailRingel c a b d e + gpFailRingel d a b c e + gpFailRingel e a b c d

def countRingelRadonDefects : Nat :=
  sumRange 0 6 fun a =>
    sumRange (a + 1) 7 fun b =>
      sumRange (b + 1) 8 fun c =>
        sumRange (c + 1) 9 fun d =>
          radonFailRingel a b c d

def checkTriIdx9 : Bool :=
  allRange 0 7 fun a =>
    allRange (a + 1) 8 fun b =>
      allRange (b + 1) 9 fun c =>
        let idx := triIdx9 a b c
        idx < 84 &&
        (!(c + 1 < 9) || triIdx9 a b (c + 1) == idx + 1) &&
        (!(c == 8 && b + 1 < 8) || triIdx9 a (b + 1) (b + 2) == idx + 1) &&
        (!(c == 8 && b == 7 && a + 1 < 7) || triIdx9 (a + 1) (a + 2) (a + 3) == idx + 1)

theorem ringel9_quantum_zero_failure :
    triIdx9 0 1 2 = 0 ∧
    triIdx9 6 7 8 = 83 ∧
    checkTriIdx9 = true ∧
    countRingelGPDefects = 0 ∧
    countRingelRadonDefects = 0 := by decide

/-- Alternating sign (+1 or -1) of a general 84-bit sign table `mask` on any distinct triple (u,v,w). -/
def maskSign (mask : Nat) (u v w : Nat) : Int :=
  let (a, b, c) := sort3 u v w
  let bit := ((mask >>> triIdx9 a b c) &&& 1) ^^^ tripleParity u v w
  if bit == 0 then 1 else -1

/-- Exact Realization Predicate: V : Fin 9 -> Vec3 realizes 84-bit sign table `mask` iff
    every distinct triple (i, j, k) has det3(V i, V j, V k) strictly matching maskSign mask i j k. -/
def RealizesMask (mask : Nat) (V : Fin 9 → Vec3) : Prop :=
  ∀ (i j k : Fin 9), i.val ≠ j.val → i.val ≠ k.val → j.val ≠ k.val →
    maskSign mask i.val j.val k.val * det3 (V i) (V j) (V k) > 0

/-- Explicit 9 integer vectors realizing `ringel9Mask ^^^ (1 <<< 83)` — matching ALL 83
    other triples of Ringel(9) identically and flipping ONLY the single triple (6,7,8)! -/
def pappusRealizablePts : Fin 9 → Vec3
  | ⟨0, _⟩ => ⟨-3010, -4, 1000⟩
  | ⟨1, _⟩ => ⟨7, 6, 1000⟩
  | ⟨2, _⟩ => ⟨1998, 9, 1000⟩
  | ⟨3, _⟩ => ⟨-2990, 1990, 1000⟩
  | ⟨4, _⟩ => ⟨2, 2991, 1000⟩
  | ⟨5, _⟩ => ⟨5990, 4990, 1000⟩
  | ⟨6, _⟩ => ⟨-8990, 6010, 5000⟩
  | ⟨7, _⟩ => ⟨-39010, 49990, 43000⟩
  | ⟨8, _⟩ => ⟨18010, 15010, 14000⟩

def pappusRealizableMask : Nat := ringel9Mask ^^^ (1 <<< 83)

/-- Soundness of `allRange`: if `allRange lo hi p = true` then `p x = true` for all `lo ≤ x < hi`. -/
private theorem allRange_sound (lo hi : Nat) (p : Nat → Bool)
    (h : allRange lo hi p = true) : ∀ x, lo ≤ x → x < hi → p x = true := by
  unfold allRange at h
  suffices ∀ k a, allRange.go p k a = true → ∀ x, a ≤ x → x < a + k → p x = true by
    intro x hlo hhi
    exact this (hi - lo) lo h x hlo (by omega)
  intro k
  induction k with
  | zero => intro a _ x h1 h2; omega
  | succ k ih =>
    intro a hgo x h1 h2
    simp only [allRange.go, Bool.and_eq_true] at hgo
    by_cases hx : x = a
    · subst hx; exact hgo.1
    · exact ih (a + 1) hgo.2 x (by omega) (by omega)

def checkRealizesPappus : Bool :=
  allRange 0 9 fun i =>
    allRange 0 9 fun j =>
      allRange 0 9 fun k =>
        if i == j || i == k || j == k then true
        else
          let p := fun n => pappusRealizablePts ⟨n % 9, Nat.mod_lt n (by decide)⟩
          maskSign pappusRealizableMask i j k * det3 (p i) (p j) (p k) > 0

private theorem checkRealizesPappus_ok : checkRealizesPappus = true := by decide

/-- Positive witness proving `RealizesMask` is genuinely non-vacuous and that the
    single-triple flip `(6,7,8)` IS Euclidean-realizable in Z^3! -/
theorem pappus_perturbed_is_realizable :
    ∃ V : Fin 9 → Vec3, RealizesMask pappusRealizableMask V := by
  refine ⟨pappusRealizablePts, ?_⟩
  intro i j k hij hik hjk
  have h1 := allRange_sound 0 9 _ checkRealizesPappus_ok i.val (Nat.zero_le _) i.isLt
  have h2 := allRange_sound 0 9 _ h1 j.val (Nat.zero_le _) j.isLt
  have h3 := allRange_sound 0 9 _ h2 k.val (Nat.zero_le _) k.isLt
  have hne : (i.val == j.val || i.val == k.val || j.val == k.val) = false := by
    cases h1' : (i.val == j.val) <;> cases h2' : (i.val == k.val) <;> cases h3' : (j.val == k.val) <;> simp_all
  simp only [hne, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at h3
  have hi : (⟨i.val % 9, Nat.mod_lt i.val (by decide)⟩ : Fin 9) = i := by
    apply Fin.ext; exact Nat.mod_eq_of_lt i.isLt
  have hj : (⟨j.val % 9, Nat.mod_lt j.val (by decide)⟩ : Fin 9) = j := by
    apply Fin.ext; exact Nat.mod_eq_of_lt j.isLt
  have hk : (⟨k.val % 9, Nat.mod_lt k.val (by decide)⟩ : Fin 9) = k := by
    apply Fin.ext; exact Nat.mod_eq_of_lt k.isLt
  rw [hi, hj, hk] at h3
  exact h3

private theorem mul_sign_pos {s1 s2 x y : Int} (h1 : s1 * x > 0) (h2 : s2 * y > 0) :
    (s1 * s2) * (x * y) > 0 := by
  have h := Int.mul_pos h1 h2
  have heq : (s1 * x) * (s2 * y) = (s1 * s2) * (x * y) := by grind
  rw [heq] at h
  exact h

private theorem prod7_sign_pos {V : Fin 9 → Vec3} (hV : RealizesMask ringel9Mask V)
    (i1 j1 k1 i2 j2 k2 i3 j3 k3 i4 j4 k4 i5 j5 k5 i6 j6 k6 i7 j7 k7 : Fin 9)
    (d1 : i1.val ≠ j1.val ∧ i1.val ≠ k1.val ∧ j1.val ≠ k1.val)
    (d2 : i2.val ≠ j2.val ∧ i2.val ≠ k2.val ∧ j2.val ≠ k2.val)
    (d3 : i3.val ≠ j3.val ∧ i3.val ≠ k3.val ∧ j3.val ≠ k3.val)
    (d4 : i4.val ≠ j4.val ∧ i4.val ≠ k4.val ∧ j4.val ≠ k4.val)
    (d5 : i5.val ≠ j5.val ∧ i5.val ≠ k5.val ∧ j5.val ≠ k5.val)
    (d6 : i6.val ≠ j6.val ∧ i6.val ≠ k6.val ∧ j6.val ≠ k6.val)
    (d7 : i7.val ≠ j7.val ∧ i7.val ≠ k7.val ∧ j7.val ≠ k7.val) :
    (maskSign ringel9Mask i1.val j1.val k1.val * maskSign ringel9Mask i2.val j2.val k2.val *
     maskSign ringel9Mask i3.val j3.val k3.val * maskSign ringel9Mask i4.val j4.val k4.val *
     maskSign ringel9Mask i5.val j5.val k5.val * maskSign ringel9Mask i6.val j6.val k6.val *
     maskSign ringel9Mask i7.val j7.val k7.val) *
    (det3 (V i1) (V j1) (V k1) * det3 (V i2) (V j2) (V k2) *
     det3 (V i3) (V j3) (V k3) * det3 (V i4) (V j4) (V k4) *
     det3 (V i5) (V j5) (V k5) * det3 (V i6) (V j6) (V k6) *
     det3 (V i7) (V j7) (V k7)) > 0 := by
  have p12 := mul_sign_pos (hV i1 j1 k1 d1.1 d1.2.1 d1.2.2) (hV i2 j2 k2 d2.1 d2.2.1 d2.2.2)
  have p34 := mul_sign_pos (hV i3 j3 k3 d3.1 d3.2.1 d3.2.2) (hV i4 j4 k4 d4.1 d4.2.1 d4.2.2)
  have p56 := mul_sign_pos (hV i5 j5 k5 d5.1 d5.2.1 d5.2.2) (hV i6 j6 k6 d6.1 d6.2.1 d6.2.2)
  have p14 := mul_sign_pos p12 p34
  have p57 := mul_sign_pos p56 (hV i7 j7 k7 d7.1 d7.2.1 d7.2.2)
  have p17 := mul_sign_pos p14 p57
  have heq :
      ((maskSign ringel9Mask i1.val j1.val k1.val * maskSign ringel9Mask i2.val j2.val k2.val) *
       (maskSign ringel9Mask i3.val j3.val k3.val * maskSign ringel9Mask i4.val j4.val k4.val)) *
      ((maskSign ringel9Mask i5.val j5.val k5.val * maskSign ringel9Mask i6.val j6.val k6.val) *
       maskSign ringel9Mask i7.val j7.val k7.val) *
      (((det3 (V i1) (V j1) (V k1) * det3 (V i2) (V j2) (V k2)) *
        (det3 (V i3) (V j3) (V k3) * det3 (V i4) (V j4) (V k4))) *
       ((det3 (V i5) (V j5) (V k5) * det3 (V i6) (V j6) (V k6)) *
        det3 (V i7) (V j7) (V k7))) =
      (maskSign ringel9Mask i1.val j1.val k1.val * maskSign ringel9Mask i2.val j2.val k2.val *
       maskSign ringel9Mask i3.val j3.val k3.val * maskSign ringel9Mask i4.val j4.val k4.val *
       maskSign ringel9Mask i5.val j5.val k5.val * maskSign ringel9Mask i6.val j6.val k6.val *
       maskSign ringel9Mask i7.val j7.val k7.val) *
      (det3 (V i1) (V j1) (V k1) * det3 (V i2) (V j2) (V k2) *
       det3 (V i3) (V j3) (V k3) * det3 (V i4) (V j4) (V k4) *
       det3 (V i5) (V j5) (V k5) * det3 (V i6) (V j6) (V k6) *
       det3 (V i7) (V j7) (V k7)) := by grind
  rw [← heq]
  exact p17

/-- Exact signs of the 9 Pappus syzygy monomials evaluated on Ringel(9):
    LHS product has sign -1, while every one of the 8 RHS monomials has sign +1! -/
theorem ringel9_syzygy_signs :
    let s := maskSign ringel9Mask
    (s 0 4 1 * s 0 1 3 * s 0 5 2 * s 2 3 4 * s 1 5 2 * s 1 2 4 * s 6 7 8 = -1) ∧
    (s 0 1 6 * s 2 4 7 * s 1 2 8 * s 2 3 5 * s 1 3 4 * s 0 4 5 * s 0 1 2 = 1) ∧
    (s 0 1 6 * s 2 4 7 * s 1 2 8 * s 0 5 2 * s 1 2 3 * s 0 1 4 * s 3 4 5 = 1) ∧
    (s 0 1 3 * s 2 4 7 * s 1 2 8 * s 1 2 4 * s 0 1 5 * s 2 3 5 * s 0 4 6 = -1) ∧
    (s 0 4 1 * s 2 4 7 * s 1 2 8 * s 0 2 3 * s 0 1 5 * s 2 4 5 * s 1 3 6 = -1) ∧
    (s 0 4 1 * s 0 1 3 * s 2 3 4 * s 1 2 8 * s 1 5 2 * s 6 2 4 * s 0 5 7 = 1) ∧
    (s 0 4 1 * s 0 1 3 * s 1 2 8 * s 0 1 5 * s 2 4 5 * s 6 2 4 * s 2 3 7 = 1) ∧
    (s 0 4 1 * s 0 1 3 * s 0 5 2 * s 2 3 4 * s 1 2 4 * s 6 7 2 * s 1 5 8 = 1) ∧
    (s 0 4 1 * s 0 1 3 * s 0 5 2 * s 2 3 4 * s 1 5 2 * s 6 7 1 * s 2 4 8 = 1) := by
  decide

/-- END-TO-END FORMAL NON-REALIZABILITY THEOREM:
    No 9 points in Z^3 (and hence none in Q^3) can realize the quantum-quiet
    Ringel(9) chirotope (which passes all 630 GP and 126 Radon checks with 0 failure),
    even though flipping ONLY triple (6,7,8) IS realizable (pappus_perturbed_is_realizable)! -/
theorem ringel9_not_realizable_over_int : ¬ ∃ V : Fin 9 → Vec3, RealizesMask ringel9Mask V := by
  rintro ⟨V, hV⟩
  have hSyz := pappus_syzygy_universal (V 0) (V 1) (V 2) (V 3) (V 4) (V 5) (V 6) (V 7) (V 8)
  have p678 := prod7_sign_pos hV 0 4 1 0 1 3 0 5 2 2 3 4 1 5 2 1 2 4 6 7 8
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
  have p012 := prod7_sign_pos hV 0 1 6 2 4 7 1 2 8 2 3 5 1 3 4 0 4 5 0 1 2
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
  have p345 := prod7_sign_pos hV 0 1 6 2 4 7 1 2 8 0 5 2 1 2 3 0 1 4 3 4 5
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
  have p046 := prod7_sign_pos hV 0 1 3 2 4 7 1 2 8 1 2 4 0 1 5 2 3 5 0 4 6
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
  have p136 := prod7_sign_pos hV 0 4 1 2 4 7 1 2 8 0 2 3 0 1 5 2 4 5 1 3 6
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
  have p057 := prod7_sign_pos hV 0 4 1 0 1 3 2 3 4 1 2 8 1 5 2 6 2 4 0 5 7
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
  have p237 := prod7_sign_pos hV 0 4 1 0 1 3 1 2 8 0 1 5 2 4 5 6 2 4 2 3 7
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
  have p158 := prod7_sign_pos hV 0 4 1 0 1 3 0 5 2 2 3 4 1 2 4 6 7 2 1 5 8
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
  have p248 := prod7_sign_pos hV 0 4 1 0 1 3 0 5 2 2 3 4 1 5 2 6 7 1 2 4 8
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
  change (-1) * _ > 0 at p678
  change 1 * _ > 0 at p012 p345 p057 p237 p158 p248
  change (-1) * _ > 0 at p046 p136
  dsimp only [] at hSyz
  grind

-- ============================================================================
-- 5. Universal All-N (N >= 3, c in {0, 1}) 3x3 Jacobi Real-Spectrum &
--    Routh-Hurwitz Strict Positivity Theorem
-- ============================================================================

/-- Clear positive denominators of M_c(N) on K_N (N >= 3, c in {0,1}) by scaling with 2*N > 0:
      A = 2*N * M_c(N) =
        [ -2*N*eta*b,      2*N*eta,           0        ]
        [  4*gamma*b,     -N^2 - 2*N*gamma,   2*N*kappa]
        [  0,              2*(N-2)*gamma,    -2*N*kappa]
    Certifies universally for ALL N >= 3 and ALL positive integer parameters eta, b, gamma, kappa:
      (1) Jacobi off-diagonal products A12*A21 > 0 and A23*A32 > 0 (real symmetric similar => ALL 3 eigenvalues STRICTLY REAL!);
      (2) Routh-Hurwitz coefficients c2 = -tr(A) > 0, c1 > 0, c0 = -det(A) > 0, and c2*c1 > c0
          (=> ALL 3 real eigenvalues are STRICTLY NEGATIVE, zero overshoot for all N >= 3!). -/
theorem jacobi_all_n_real_negative_spectrum (N eta b gamma kappa : Int)
    (hN : N ≥ 3) (hEta : eta > 0) (hb : b > 0) (hGam : gamma > 0) (hKap : kappa > 0) :
    let a12 := 2 * N * eta
    let a21 := 4 * gamma * b
    let a23 := 2 * N * kappa
    let a32 := 2 * (N - 2) * gamma
    let d1 := 2 * N * eta * b
    let d2 := N * N + 2 * N * gamma
    let d3 := 2 * N * kappa
    let c2 := d1 + d2 + d3
    let c1 := (d1 * d2 - a12 * a21) + d1 * d3 + (d2 * d3 - a23 * a32)
    let c0 := d1 * (d2 * d3 - a23 * a32) - a12 * a21 * d3
    a12 * a21 > 0 ∧ a23 * a32 > 0 ∧ c2 > 0 ∧ c1 > 0 ∧ c0 > 0 ∧ c2 * c1 > c0 := by
  intro a12 a21 a23 a32 d1 d2 d3 c2 c1 c0
  have hNpos : N > 0 := by omega
  have hNm2 : N - 2 > 0 := by omega
  have h12 : a12 > 0 := Int.mul_pos (Int.mul_pos (by decide) hNpos) hEta
  have h21 : a21 > 0 := Int.mul_pos (Int.mul_pos (by decide) hGam) hb
  have h23 : a23 > 0 := Int.mul_pos (Int.mul_pos (by decide) hNpos) hKap
  have h32 : a32 > 0 := Int.mul_pos (Int.mul_pos (by decide) hNm2) hGam
  have hd1 : d1 > 0 := Int.mul_pos h12 hb
  have hd2 : d2 > 0 := Int.add_pos (Int.mul_pos hNpos hNpos) (Int.mul_pos (Int.mul_pos (by decide) hNpos) hGam)
  have hd3 : d3 > 0 := h23
  -- Exact positive factorizations of the two 2x2 principal minors and c0:
  -- d1*d2 - a12*a21 = 2*N*eta*b * (N^2 + 2*N*gamma - 4*gamma) = 2*N*eta*b * (N^2 + 2*(N-2)*gamma) > 0
  have hm12 : d1 * d2 - a12 * a21 > 0 := by
    have hfac : d1 * d2 - a12 * a21 = d1 * (N * N + 2 * (N - 2) * gamma) := by grind
    rw [hfac]
    exact Int.mul_pos hd1 (Int.add_pos (Int.mul_pos hNpos hNpos) (Int.mul_pos (Int.mul_pos (by decide) hNm2) hGam))
  -- d2*d3 - a23*a32 = 2*N*kappa * (N^2 + 2*N*gamma - 2*(N-2)*gamma) = 2*N*kappa * (N^2 + 4*gamma) > 0
  have hm23 : d2 * d3 - a23 * a32 > 0 := by
    have hfac : d2 * d3 - a23 * a32 = d3 * (N * N + 4 * gamma) := by grind
    rw [hfac]
    exact Int.mul_pos hd3 (Int.add_pos (Int.mul_pos hNpos hNpos) (Int.mul_pos (by decide) hGam))
  -- c0 = 2*N*eta*b * 2*N*kappa * (N^2 + 4*gamma - 4*gamma) = 4 * N^4 * eta * b * kappa > 0!
  have hc0 : c0 > 0 := by
    have hfac : c0 = d1 * d3 * (N * N) := by grind
    rw [hfac]
    exact Int.mul_pos (Int.mul_pos hd1 hd3) (Int.mul_pos hNpos hNpos)
  have hc2 : c2 > 0 := Int.add_pos (Int.add_pos hd1 hd2) hd3
  have hc1 : c1 > 0 := Int.add_pos (Int.add_pos hm12 (Int.mul_pos hd1 hd3)) hm23
  -- c2*c1 - c0 = (d1+d2+d3)*(m12 + d1*d3 + m23) - (d1*m23 - a12*a21*d3)
  --            = d1*m12 + d1*d1*d3 + d2*m12 + d2*d1*d3 + d2*m23 + d3*m12 + d3*d1*d3 + d3*m23 + a12*a21*d3 > 0!
  have hRH : c2 * c1 > c0 := by
    have hdiff : c2 * c1 - c0 =
        d1 * (d1 * d2 - a12 * a21) + d1 * d1 * d3 +
        d2 * (d1 * d2 - a12 * a21) + d2 * d1 * d3 + d2 * (d2 * d3 - a23 * a32) +
        d3 * (d1 * d2 - a12 * a21) + d3 * d1 * d3 + d3 * (d2 * d3 - a23 * a32) +
        (a12 * a21) * d3 := by grind
    have hpos : c2 * c1 - c0 > 0 := by
      rw [hdiff]
      have t1 : d1 * (d1 * d2 - a12 * a21) > 0 := Int.mul_pos hd1 hm12
      have t2 : d1 * d1 * d3 > 0 := Int.mul_pos (Int.mul_pos hd1 hd1) hd3
      have t3 : d2 * (d1 * d2 - a12 * a21) > 0 := Int.mul_pos hd2 hm12
      have t4 : d2 * d1 * d3 > 0 := Int.mul_pos (Int.mul_pos hd2 hd1) hd3
      have t5 : d2 * (d2 * d3 - a23 * a32) > 0 := Int.mul_pos hd2 hm23
      have t6 : d3 * (d1 * d2 - a12 * a21) > 0 := Int.mul_pos hd3 hm12
      have t7 : d3 * d1 * d3 > 0 := Int.mul_pos (Int.mul_pos hd3 hd1) hd3
      have t8 : d3 * (d2 * d3 - a23 * a32) > 0 := Int.mul_pos hd3 hm23
      have t9 : (a12 * a21) * d3 > 0 := Int.mul_pos (Int.mul_pos h12 h21) hd3
      omega
    omega
  exact ⟨Int.mul_pos h12 h21, Int.mul_pos h23 h32, hc2, hc1, hc0, hRH⟩

end RingelPappusAndCocycle1685
