import Platonic.Types

/-!
# Constructive Stiefel Orthogonality Defect & Cauchy–Schwarz Halfspace Transfer (`Platonic.StiefelCert`)

Defines exact integer-scaled Stiefel frame orthogonality defects and the pair alignment residual
`‖Pᵀ z₁ - Qᵀ z₂‖₂²` for two integer matrices `P`, `Q`, and proves an arbitrary-dimension integer
Cauchy–Schwarz inequality (`cauchy_schwarz_int`) and a square-root-free conditional halfspace
transfer from `Pᵀ z₁` to `Qᵀ z₂` (`transported_halfspace_safe`), using `Init` only with zero
`Classical.choice`.

The transfer theorem has two hypotheses: the margin `⟨h, Pᵀ z₁⟩ - τ` is non-negative, and `‖h‖₂²`
times the pair alignment residual is at most the squared margin. The second involves both
vectors. `P` and `Q` are arbitrary integer matrices with the same number of columns `k`; no
orthogonality is assumed of either.
-/

namespace Platonic.StiefelCert

open Platonic

/-- Squared Frobenius norm of an integer matrix `A : Mat m n`. -/
def frobNormSq {m n : Nat} (A : Mat m n) : Int :=
  finSum m (fun i => finSum n (fun j => (A i j) * (A i j)))

/-- Exact integer squared Frobenius orthogonality defect `‖Pᵀ P - s² I_k‖_F²`
    for an integer-scaled Stiefel frame `P : Mat d k` at scale `s`. -/
def ScaledStiefelDefectSq {d k : Nat} (s : Int) (P : Mat d k) : Int :=
  frobNormSq (matSub (matMul (transpose P) P) (matScale (s * s) (eye k)))

/-- Exact integer squared Euclidean alignment residual `‖Pᵀ z₁ - Qᵀ z₂‖₂²`
    in the shared `k`-dimensional concept subspace across ambient dimensions `d₁, d₂`. -/
def AlignmentResidualSq {d1 d2 k : Nat} (P : Mat d1 k) (Q : Mat d2 k)
    (z1 : Vec d1) (z2 : Vec d2) : Int :=
  normSq (vecSub (matVec (transpose P) z1) (matVec (transpose Q) z2))

private theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  if h : 0 ≤ x then
    exact Int.mul_nonneg h h
  else
    have hneg : 0 ≤ -x := by omega
    have hprod : 0 ≤ (-x) * (-x) := Int.mul_nonneg hneg hneg
    rw [Int.neg_mul_neg] at hprod
    exact hprod

private theorem int_eq_zero_of_sq_eq_zero (x : Int) (h : x * x = 0) : x = 0 := by
  if hpos : 0 < x then
    have hsq : 0 < x * x := Int.mul_pos hpos hpos
    exact absurd h (by omega)
  else if hneg : x < 0 then
    have hpos' : 0 < -x := by omega
    have hsq : 0 < (-x) * (-x) := Int.mul_pos hpos' hpos'
    rw [Int.neg_mul_neg] at hsq
    exact absurd h (by omega)
  else
    omega

private theorem finSum_nonneg {d : Nat} (f : Fin d → Int) (hf : ∀ i, 0 ≤ f i) :
    0 ≤ finSum d f := by
  induction d with
  | zero =>
    unfold finSum
    omega
  | succ n ih =>
    unfold finSum
    have h0 : 0 ≤ f ⟨0, Nat.zero_lt_succ n⟩ := hf ⟨0, Nat.zero_lt_succ n⟩
    have htail : 0 ≤ finSum n (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) :=
      ih (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
        (fun i => hf ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
    exact Int.add_nonneg h0 htail

private theorem finSum_eq_zero_of_nonneg {d : Nat} (f : Fin d → Int)
    (hf : ∀ i, 0 ≤ f i) (hsum : finSum d f = 0) : ∀ i, f i = 0 := by
  induction d with
  | zero =>
    intro i
    exact absurd i.isLt (Nat.not_lt_zero i.val)
  | succ n ih =>
    unfold finSum at hsum
    have h0_nonneg : 0 ≤ f ⟨0, Nat.zero_lt_succ n⟩ := hf ⟨0, Nat.zero_lt_succ n⟩
    have htail_nonneg : 0 ≤ finSum n (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) :=
      finSum_nonneg (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
        (fun i => hf ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
    have h0 : f ⟨0, Nat.zero_lt_succ n⟩ = 0 := by
      have _ := h0_nonneg
      have _ := htail_nonneg
      omega
    have htail : finSum n (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) = 0 := by
      have _ := h0_nonneg
      have _ := htail_nonneg
      omega
    intro i
    rcases i with ⟨val, isLt⟩
    cases val with
    | zero => exact h0
    | succ k =>
      exact ih (fun j => f ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩)
        (fun j => hf ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩) htail
        ⟨k, Nat.lt_of_succ_lt_succ isLt⟩

private theorem finSum_zero (d : Nat) : finSum d (fun _ => 0) = 0 := by
  induction d with
  | zero => rfl
  | succ n ih =>
    unfold finSum
    rw [ih]
    rfl

private theorem finSum_congr {d : Nat} {f g : Fin d → Int} (h : ∀ i, f i = g i) :
    finSum d f = finSum d g :=
  congrArg (finSum d) (funext h)

private theorem finSum_add {d : Nat} (f g : Fin d → Int) :
    finSum d (fun i => f i + g i) = finSum d f + finSum d g := by
  induction d with
  | zero => rfl
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
           (fun i => g ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)]
    omega

private theorem finSum_sub {d : Nat} (f g : Fin d → Int) :
    finSum d (fun i => f i - g i) = finSum d f - finSum d g := by
  induction d with
  | zero => rfl
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
           (fun i => g ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)]
    omega

private theorem finSum_mul_left {d : Nat} (c : Int) (f : Fin d → Int) :
    finSum d (fun i => c * f i) = c * finSum d f := by
  induction d with
  | zero =>
    unfold finSum
    exact (Int.mul_zero c).symm
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩), ← Int.mul_add]

private theorem dot_sub_right_local {d : Nat} (h x y : Vec d) :
    dot h (vecSub x y) = dot h x - dot h y := by
  unfold dot vecSub
  rw [finSum_congr (fun i => Int.mul_sub (h i) (x i) (y i)), finSum_sub]

private theorem sq_linear_comb (B C x y : Int) :
    (B * x - C * y) * (B * x - C * y) =
      (B * B) * (x * x) - (2 * B * C) * (x * y) + (C * C) * (y * y) := by
  have h1 : (B * x - C * y) * (B * x - C * y) =
      (B * x) * (B * x) - (B * x) * (C * y) - (C * y) * (B * x) + (C * y) * (C * y) := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    omega
  have hxx : (B * x) * (B * x) = (B * B) * (x * x) := by
    rw [Int.mul_assoc B x (B * x), ← Int.mul_assoc x B x, Int.mul_comm x B,
        Int.mul_assoc B x x, ← Int.mul_assoc B B (x * x)]
  have hxy1 : (B * x) * (C * y) = (B * C) * (x * y) := by
    rw [Int.mul_assoc B x (C * y), ← Int.mul_assoc x C y, Int.mul_comm x C,
        Int.mul_assoc C x y, ← Int.mul_assoc B C (x * y)]
  have hxy2 : (C * y) * (B * x) = (B * C) * (x * y) := by
    rw [Int.mul_comm (C * y) (B * x)]
    exact hxy1
  have hyy : (C * y) * (C * y) = (C * C) * (y * y) := by
    rw [Int.mul_assoc C y (C * y), ← Int.mul_assoc y C y, Int.mul_comm y C,
        Int.mul_assoc C y y, ← Int.mul_assoc C C (y * y)]
  have h2bc : (2 * B * C) * (x * y) = (B * C) * (x * y) + (B * C) * (x * y) := by
    have htwo : 2 * B * C = B * C + B * C := by
      rw [Int.mul_assoc 2 B C, show (2 : Int) = 1 + 1 from rfl, Int.add_mul, Int.one_mul]
    rw [htwo, Int.add_mul]
  rw [h1, hxx, hxy1, hxy2, hyy, h2bc]
  omega

private theorem normSq_linear_comb {d : Nat} (B C : Int) (u v : Vec d) :
    normSq (vecSub (vecScale B u) (vecScale C v)) =
      (B * B) * normSq u - (2 * B * C) * dot u v + (C * C) * normSq v := by
  unfold normSq dot vecSub vecScale
  rw [finSum_congr (fun i => sq_linear_comb B C (u i) (v i))]
  rw [finSum_add, finSum_sub,
      finSum_mul_left (B * B) (fun i => u i * u i),
      finSum_mul_left (2 * B * C) (fun i => u i * v i),
      finSum_mul_left (C * C) (fun i => v i * v i)]

private theorem nonneg_of_pos_mul_nonneg {B D : Int} (hB : 0 < B) (hprod : 0 ≤ B * D) :
    0 ≤ D := by
  if hD : 0 ≤ D then
    exact hD
  else
    have hneg : 0 < -D := by omega
    have hp : 0 < B * (-D) := Int.mul_pos hB hneg
    rw [Int.mul_neg] at hp
    exact absurd hprod (by omega)

private theorem int_le_of_sq_le_sq {a m : Int} (hm : 0 ≤ m) (hsq : a * a ≤ m * m) :
    a ≤ m := by
  if hle : a ≤ m then
    exact hle
  else
    have hsub : 0 < a - m := by omega
    have hadd : 0 < a + m := by
      have _ := hm
      omega
    have hprod : 0 < (a - m) * (a + m) := Int.mul_pos hsub hadd
    have hdiff : (a - m) * (a + m) = a * a - m * m := by
      rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm m a]
      omega
    rw [hdiff] at hprod
    exact absurd hsq (by omega)

/-- Squared Euclidean norm on `Vec d` is non-negative for every dimension `d`. -/
theorem normSq_nonneg {d : Nat} (u : Vec d) : 0 ≤ normSq u :=
  finSum_nonneg (fun i => u i * u i) (fun i => int_sq_nonneg (u i))

/-- Squared Frobenius norm on `Mat m n` is non-negative for all dimensions `m, n`. -/
theorem frobNormSq_nonneg {m n : Nat} (A : Mat m n) : 0 ≤ frobNormSq A :=
  finSum_nonneg (fun i => finSum n (fun j => A i j * A i j))
    (fun i => finSum_nonneg (fun j => A i j * A i j)
      (fun j => int_sq_nonneg (A i j)))

/-- Scaled Stiefel orthogonality defect `‖Pᵀ P - s² I_k‖_F²` is non-negative. -/
theorem scaledStiefelDefectSq_nonneg {d k : Nat} (s : Int) (P : Mat d k) :
    0 ≤ ScaledStiefelDefectSq s P :=
  frobNormSq_nonneg (matSub (matMul (transpose P) P) (matScale (s * s) (eye k)))

/-- **Headline (`cauchy_schwarz_int`):**
    Constructive arbitrary-dimension integer Cauchy–Schwarz inequality:
    `(dot u v)² ≤ normSq u · normSq v` for all `d : Nat` and `u, v : Vec d`. -/
theorem cauchy_schwarz_int {d : Nat} (u v : Vec d) :
    (dot u v) * (dot u v) ≤ normSq u * normSq v := by
  if hB0 : normSq v = 0 then
    have hv0 : ∀ i, v i * v i = 0 :=
      finSum_eq_zero_of_nonneg (fun i => v i * v i)
        (fun i => int_sq_nonneg (v i)) hB0
    have hv_zero : ∀ i, v i = 0 :=
      fun i => int_eq_zero_of_sq_eq_zero (v i) (hv0 i)
    have hC0 : dot u v = 0 := by
      unfold dot
      rw [finSum_congr (fun i => by rw [hv_zero i, Int.mul_zero])]
      exact finSum_zero d
    rw [hC0, hB0, Int.mul_zero]
    omega
  else
    have hB_pos : 0 < normSq v := by
      have _ := normSq_nonneg v
      omega
    have hw_nonneg : 0 ≤ normSq (vecSub (vecScale (normSq v) u) (vecScale (dot u v) v)) :=
      normSq_nonneg (vecSub (vecScale (normSq v) u) (vecScale (dot u v) v))
    rw [normSq_linear_comb (normSq v) (dot u v) u v] at hw_nonneg
    have hfact :
        (normSq v * normSq v) * normSq u - (2 * normSq v * dot u v) * dot u v +
          (dot u v * dot u v) * normSq v =
          normSq v * (normSq v * normSq u - dot u v * dot u v) := by
      have h1 : (normSq v * normSq v) * normSq u = normSq v * (normSq v * normSq u) :=
        Int.mul_assoc (normSq v) (normSq v) (normSq u)
      have h2 : (2 * normSq v * dot u v) * dot u v = 2 * (normSq v * (dot u v * dot u v)) := by
        rw [Int.mul_assoc (2 * normSq v) (dot u v) (dot u v),
            Int.mul_assoc 2 (normSq v) (dot u v * dot u v)]
      have h3 : (dot u v * dot u v) * normSq v = normSq v * (dot u v * dot u v) :=
        Int.mul_comm (dot u v * dot u v) (normSq v)
      have h4 :
          normSq v * (normSq v * normSq u) - 2 * (normSq v * (dot u v * dot u v)) +
            normSq v * (dot u v * dot u v) =
          normSq v * (normSq v * normSq u) - normSq v * (dot u v * dot u v) := by omega
      rw [h1, h2, h3, h4, ← Int.mul_sub]
    rw [hfact] at hw_nonneg
    have hdiff : 0 ≤ normSq v * normSq u - dot u v * dot u v :=
      nonneg_of_pos_mul_nonneg hB_pos hw_nonneg
    rw [Int.mul_comm (normSq v) (normSq u)] at hdiff
    omega

/-- **Headline (`transported_halfspace_safe`):**
    Halfspace transfer from `Pᵀ z₁` to `Qᵀ z₂`, for any integer matrices `P : Mat d1 k` and
    `Q : Mat d2 k`:
    if `u₁ := Pᵀ z₁` satisfies linear safety margin `m := ⟨h, u₁⟩ - τ ≥ 0` and
    `‖h‖₂² · AlignmentResidualSq P Q z1 z2 ≤ m²`, then `u₂ := Qᵀ z₂` satisfies `τ ≤ ⟨h, u₂⟩`
    for arbitrary dimensions `d₁, d₂, k` without square roots or exact Stiefel assumptions. -/
theorem transported_halfspace_safe {d1 d2 k : Nat}
    (P : Mat d1 k) (Q : Mat d2 k) (h : Vec k) (tau : Int)
    (z1 : Vec d1) (z2 : Vec d2)
    (hm_nonneg : 0 ≤ dot h (matVec (transpose P) z1) - tau)
    (hcert : normSq h * AlignmentResidualSq P Q z1 z2 ≤
      (dot h (matVec (transpose P) z1) - tau) * (dot h (matVec (transpose P) z1) - tau)) :
    tau ≤ dot h (matVec (transpose Q) z2) := by
  have hcs :
      (dot h (vecSub (matVec (transpose P) z1) (matVec (transpose Q) z2))) *
        (dot h (vecSub (matVec (transpose P) z1) (matVec (transpose Q) z2))) ≤
      normSq h * AlignmentResidualSq P Q z1 z2 :=
    cauchy_schwarz_int h (vecSub (matVec (transpose P) z1) (matVec (transpose Q) z2))
  have hsq :
      (dot h (vecSub (matVec (transpose P) z1) (matVec (transpose Q) z2))) *
        (dot h (vecSub (matVec (transpose P) z1) (matVec (transpose Q) z2))) ≤
      (dot h (matVec (transpose P) z1) - tau) * (dot h (matVec (transpose P) z1) - tau) :=
    Int.le_trans hcs hcert
  have hle :
      dot h (vecSub (matVec (transpose P) z1) (matVec (transpose Q) z2)) ≤
      dot h (matVec (transpose P) z1) - tau :=
    int_le_of_sq_le_sq hm_nonneg hsq
  rw [dot_sub_right_local] at hle
  omega

/-- Concrete `d₁ = 3, d₂ = 4, k = 2` non-vacuity witness with strictly positive Stiefel defect
    (`ScaledStiefelDefectSq > 0`) where `transported_halfspace_safe` premises and target halfspace
    safety both hold. -/
def defectWitnessP : Mat 3 2 :=
  fun i j =>
    if i.val == 0 then (if j.val == 0 then 10 else 1)
    else if i.val == 1 then (if j.val == 1 then 10 else 0)
    else 0

def defectWitnessQ : Mat 4 2 :=
  fun i j =>
    if i.val == 0 then (if j.val == 0 then 10 else 0)
    else if i.val == 1 then (if j.val == 1 then 10 else 0)
    else 0

def defectWitnessH : Vec 2 :=
  fun j => if j.val == 0 then 2 else 1

def defectWitnessZ1 : Vec 3 :=
  fun i => if i.val == 0 then 4 else if i.val == 1 then 3 else 5

def defectWitnessZ2 : Vec 4 :=
  fun i => if i.val == 0 then 4 else if i.val == 1 then 3 else 0

theorem stiefel_transport_defect_witness :
    0 < ScaledStiefelDefectSq 10 defectWitnessP ∧
    0 ≤ dot defectWitnessH (matVec (transpose defectWitnessP) defectWitnessZ1) - 100 ∧
    normSq defectWitnessH *
        AlignmentResidualSq defectWitnessP defectWitnessQ defectWitnessZ1 defectWitnessZ2 ≤
      (dot defectWitnessH (matVec (transpose defectWitnessP) defectWitnessZ1) - 100) *
      (dot defectWitnessH (matVec (transpose defectWitnessP) defectWitnessZ1) - 100) ∧
    100 ≤ dot defectWitnessH (matVec (transpose defectWitnessQ) defectWitnessZ2) := by
  decide

end Platonic.StiefelCert

namespace Platonic
abbrev frobNormSq {m n : Nat} := @Platonic.StiefelCert.frobNormSq m n
abbrev ScaledStiefelDefectSq {d k : Nat} := @Platonic.StiefelCert.ScaledStiefelDefectSq d k
abbrev AlignmentResidualSq {d1 d2 k : Nat} := @Platonic.StiefelCert.AlignmentResidualSq d1 d2 k
end Platonic
