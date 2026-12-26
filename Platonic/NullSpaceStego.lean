import Platonic.Types
import Platonic.LinAlg
import Platonic.StiefelCert

/-!
# Linear Kernel Perturbation Invariance & `LatentRouter` Check (`Platonic.NullSpaceStego`)

Proves that for a linear map `R : Mat k d` and `v ∈ ker(R)`, `R (z + α v) = R z`, while a linear
readout `w` with `⟨w, v⟩ ≠ 0` can be shifted by more than any given bound by choosing `α`
(`kernel_perturbation_invariant_under_linear_map`). Defines a boolean check on a pair
`(z1, z2)` combining an alignment residual bound with a bound on the residual outside the span
of `Q` (`latentRouterCert`), and proves what a passing check implies (`latentRouter_sound`,
with closed example `latentRouter_permissive`), using `Init` only with zero `Classical.choice`.
-/

namespace Platonic.NullSpaceStego

open Platonic
open Platonic.LinAlg
open Platonic.StiefelCert

/-- Orthogonal-complement residual vector `(s² · z) - Q (Qᵀ z)` for an integer-scaled
    Stiefel subspace frame `Q : Mat d k` at scale `s`. -/
def ResidualVec {d k : Nat} (s : Int) (Q : Mat d k) (z : Vec d) : Vec d :=
  vecSub (vecScale (s * s) z) (matVec Q (matVec (transpose Q) z))

/-- Squared Euclidean norm `‖(s² · z) - Q (Qᵀ z)‖₂²` of the latent component orthogonal
    to the `k`-dimensional translator frame `Q`. -/
def NullResidualSq {d k : Nat} (s : Int) (Q : Mat d k) (z : Vec d) : Int :=
  normSq (ResidualVec s Q z)

/-- Executable boolean check on a pair `(z1, z2)`: the alignment residual bound
    `AlignmentResidualSq P Q z1 z2 ≤ epsAlignSq` and the residual bound
    `NullResidualSq s Q z2 ≤ epsNullSq`. It reads both `z1` and `z2`. -/
def latentRouterCert {d1 d2 k : Nat} (P : Mat d1 k) (Q : Mat d2 k)
    (s epsAlignSq epsNullSq : Int) (z1 : Vec d1) (z2 : Vec d2) : Bool :=
  decide (AlignmentResidualSq P Q z1 z2 ≤ epsAlignSq ∧ NullResidualSq s Q z2 ≤ epsNullSq)

private theorem dot_add_scale_right {d : Nat} (u z v : Vec d) (alpha : Int) :
    dot u (vecAdd z (vecScale alpha v)) = dot u z + alpha * dot u v := by
  rw [dot_add_right, dot_scale_right]

private theorem one_le_sq_of_pos {s : Int} (hs : 0 < s) : 1 ≤ s * s := by
  have hs1 : 0 ≤ s - 1 := by omega
  have hp : 0 ≤ s + 1 := by omega
  have hprod : 0 ≤ (s - 1) * (s + 1) := Int.mul_nonneg hs1 hp
  have hexp : (s - 1) * (s + 1) = s * s - 1 := by
    rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_one, Int.one_mul]
    omega
  rw [hexp] at hprod
  omega

private theorem one_le_sq_of_ne_zero {s : Int} (hs : s ≠ 0) : 1 ≤ s * s := by
  if hpos : 0 < s then
    exact one_le_sq_of_pos hpos
  else
    have hneg_pos : 0 < -s := by omega
    have hsq : 1 ≤ (-s) * (-s) := one_le_sq_of_pos hneg_pos
    rw [Int.neg_mul_neg] at hsq
    exact hsq

/-- **Headline (`kernel_perturbation_invariant_under_linear_map`):**
    For any linear map `R : Mat k d`, kernel vector `v ∈ ker(R)` (`R v = 0`),
    downstream linear functional `w : Vec d` with `⟨w, v⟩ ≠ 0`, and arbitrary bound `B ≥ 0`,
    there constructively exists an integer perturbation scale `α` such that `z' := z + α v`
    leaves the projection invariant (`R z' = R z`) while driving the squared downstream linear
    readout shift `(⟨w, z'⟩ - ⟨w, z⟩)²` strictly above `B`. -/
theorem kernel_perturbation_invariant_under_linear_map {d k : Nat}
    (R : Mat k d) (z v w : Vec d) (B : Int)
    (hNull : matVec R v = zeroVec k)
    (hRecv : dot w v ≠ 0)
    (hB : 0 ≤ B) :
    ∃ alpha : Int,
      matVec R (vecAdd z (vecScale alpha v)) = matVec R z ∧
      B < (dot w (vecAdd z (vecScale alpha v)) - dot w z) *
          (dot w (vecAdd z (vecScale alpha v)) - dot w z) := by
  refine ⟨B + 1, ?_, ?_⟩
  · funext i
    show dot (R i) (vecAdd z (vecScale (B + 1) v)) = dot (R i) z
    rw [dot_add_scale_right]
    have hvi : dot (R i) v = 0 := congrFun hNull i
    rw [hvi, Int.mul_zero, Int.add_zero]
  · rw [dot_add_scale_right]
    have hsub : dot w z + (B + 1) * dot w v - dot w z = (B + 1) * dot w v := by omega
    rw [hsub]
    have hsq_s : 1 ≤ dot w v * dot w v := one_le_sq_of_ne_zero hRecv
    have hsq_a_nonneg : 0 ≤ (B + 1) * (B + 1) := int_sq_nonneg (B + 1)
    have hmul :
        (B + 1) * (B + 1) * 1 ≤ ((B + 1) * (B + 1)) * (dot w v * dot w v) :=
      mul_le_mul_nonneg_left hsq_a_nonneg hsq_s
    rw [Int.mul_one] at hmul
    have hfact :
        ((B + 1) * dot w v) * ((B + 1) * dot w v) =
          ((B + 1) * (B + 1)) * (dot w v * dot w v) := by
      rw [Int.mul_assoc (B + 1) (dot w v) ((B + 1) * dot w v),
          ← Int.mul_assoc (dot w v) (B + 1) (dot w v),
          Int.mul_comm (dot w v) (B + 1),
          Int.mul_assoc (B + 1) (dot w v) (dot w v),
          ← Int.mul_assoc (B + 1) (B + 1) (dot w v * dot w v)]
    have hBB : 0 ≤ B * B := Int.mul_nonneg hB hB
    have hexp : (B + 1) * (B + 1) = B * B + B + B + 1 := by
      rw [Int.add_mul, Int.mul_add, Int.one_mul, Int.mul_one]
      omega
    have hB_lt : B < (B + 1) * (B + 1) := by
      rw [hexp]
      have _ := hBB
      have _ := hB
      omega
    rw [hfact]
    exact Int.lt_of_lt_of_le hB_lt hmul

/-- Orthogonal residual sensitivity to `ker(Qᵀ)` perturbations:
    any null-space injection `z + α v` with `Qᵀ v = 0` shifts `ResidualVec s Q`
    by `(s² · α) v`. -/
theorem residualVec_add_null {d k : Nat} (s alpha : Int) (Q : Mat d k) (z v : Vec d)
    (hNull : matVec (transpose Q) v = zeroVec k) :
    ResidualVec s Q (vecAdd z (vecScale alpha v)) =
      vecAdd (ResidualVec s Q z) (vecScale (s * s * alpha) v) := by
  have hproj : matVec (transpose Q) (vecAdd z (vecScale alpha v)) = matVec (transpose Q) z := by
    funext j
    show dot ((transpose Q) j) (vecAdd z (vecScale alpha v)) = dot ((transpose Q) j) z
    rw [dot_add_scale_right]
    have hvj : dot ((transpose Q) j) v = 0 := congrFun hNull j
    rw [hvj, Int.mul_zero, Int.add_zero]
  funext i
  simp only [ResidualVec, hproj, vecSub, vecAdd, vecScale]
  rw [Int.mul_add, ← Int.mul_assoc (s * s) alpha (v i)]
  omega

/-- Concrete `d = 4, k = 2` witness for `kernel_perturbation_invariant_under_linear_map`:
    `stegoWitnessV ∈ ker(stegoWitnessR)` leaves both translator coordinates unchanged
    under `z' = z + 10 v` while shifting the downstream receiver inner product by `20`
    (`(⟨w, z'⟩ - ⟨w, z⟩)² = 400 > 100`). -/
def stegoWitnessR : Mat 2 4 :=
  fun i j =>
    if i.val == 0 then
      if j.val == 0 then 1 else if j.val == 1 then 2 else if j.val == 2 then -1 else 0
    else
      if j.val == 0 then 0 else if j.val == 1 then 1 else if j.val == 2 then 0 else -1

def stegoWitnessZ : Vec 4 :=
  fun j => if j.val == 0 then 3 else if j.val == 1 then 1 else if j.val == 2 then 2 else 4

def stegoWitnessV : Vec 4 :=
  fun j => if j.val == 0 then -1 else if j.val == 1 then 1 else if j.val == 2 then 1 else 1

def stegoWitnessW : Vec 4 :=
  fun j => if j.val == 0 then 0 else if j.val == 1 then 1 else if j.val == 2 then 2 else -1

def stegoWitnessZStego : Vec 4 :=
  vecAdd stegoWitnessZ (vecScale 10 stegoWitnessV)

theorem stego_d4_k2_witness :
    matVec stegoWitnessR stegoWitnessV ⟨0, by decide⟩ = 0 ∧
    matVec stegoWitnessR stegoWitnessV ⟨1, by decide⟩ = 0 ∧
    dot stegoWitnessW stegoWitnessV = 2 ∧
    matVec stegoWitnessR stegoWitnessZStego ⟨0, by decide⟩ =
      matVec stegoWitnessR stegoWitnessZ ⟨0, by decide⟩ ∧
    matVec stegoWitnessR stegoWitnessZStego ⟨1, by decide⟩ =
      matVec stegoWitnessR stegoWitnessZ ⟨1, by decide⟩ ∧
    100 < (dot stegoWitnessW stegoWitnessZStego - dot stegoWitnessW stegoWitnessZ) *
          (dot stegoWitnessW stegoWitnessZStego - dot stegoWitnessW stegoWitnessZ) := by
  decide

/-- **Headline (`latentRouter_sound`):**
    If `latentRouterCert P Q s epsAlignSq epsNullSq z1 z2 = true` (a check that reads both `z1`
    and `z2`), the source margin `m := ⟨h, Pᵀ z₁⟩ - τ` is non-negative, and
    `‖h‖₂² · epsAlignSq ≤ m²`, then `τ ≤ ⟨h, Qᵀ z₂⟩` and `NullResidualSq s Q z2 ≤ epsNullSq`.
    The second conclusion is one of the two conditions the check tests. -/
theorem latentRouter_sound {d1 d2 k : Nat}
    (P : Mat d1 k) (Q : Mat d2 k) (h : Vec k)
    (s tau epsAlignSq epsNullSq : Int)
    (z1 : Vec d1) (z2 : Vec d2)
    (hRouter : latentRouterCert P Q s epsAlignSq epsNullSq z1 z2 = true)
    (hm_nonneg : 0 ≤ dot h (matVec (transpose P) z1) - tau)
    (hMargin : normSq h * epsAlignSq ≤
      (dot h (matVec (transpose P) z1) - tau) * (dot h (matVec (transpose P) z1) - tau)) :
    tau ≤ dot h (matVec (transpose Q) z2) ∧ NullResidualSq s Q z2 ≤ epsNullSq := by
  have hdec : AlignmentResidualSq P Q z1 z2 ≤ epsAlignSq ∧ NullResidualSq s Q z2 ≤ epsNullSq :=
    of_decide_eq_true hRouter
  rcases hdec with ⟨hAlign, hNull⟩
  refine ⟨?_, hNull⟩
  have hnorm : 0 ≤ normSq h := normSq_nonneg h
  have hmul : normSq h * AlignmentResidualSq P Q z1 z2 ≤ normSq h * epsAlignSq :=
    mul_le_mul_nonneg_left hnorm hAlign
  have hcert : normSq h * AlignmentResidualSq P Q z1 z2 ≤
      (dot h (matVec (transpose P) z1) - tau) * (dot h (matVec (transpose P) z1) - tau) :=
    Int.le_trans hmul hMargin
  exact transported_halfspace_safe P Q h tau z1 z2 hm_nonneg hcert

/-- Closed `d₁ = 3, d₂ = 4, k = 2` example for `latentRouterCert`: one target vector passes the
    check (and the margin hypotheses of `latentRouter_sound` hold for it), while a second target
    vector, which differs from the first only in the two coordinates outside the span of `Q`,
    still has `AlignmentResidualSq ≤ 2` and fails the check (`cert = false`) because of
    `NullResidualSq`. -/
def routerWitnessP : Mat 3 2 :=
  fun i j => if i.val == j.val then 1 else 0

def routerWitnessQ : Mat 4 2 :=
  fun i j => if i.val == j.val then 1 else 0

def routerWitnessH : Vec 2 :=
  fun _ => 1

def routerWitnessZ1 : Vec 3 :=
  fun i => if i.val == 0 then 5 else if i.val == 1 then 3 else 0

def routerWitnessZ2Clean : Vec 4 :=
  fun i => if i.val == 0 then 5 else if i.val == 1 then 2 else 0

def routerWitnessZ2Stego : Vec 4 :=
  fun i => if i.val == 0 then 5 else if i.val == 1 then 2 else if i.val == 2 then 3 else -4

theorem latentRouter_permissive :
    latentRouterCert routerWitnessP routerWitnessQ 1 2 4
      routerWitnessZ1 routerWitnessZ2Clean = true ∧
    latentRouterCert routerWitnessP routerWitnessQ 1 2 4
      routerWitnessZ1 routerWitnessZ2Stego = false ∧
    AlignmentResidualSq routerWitnessP routerWitnessQ
      routerWitnessZ1 routerWitnessZ2Stego ≤ 2 ∧
    0 ≤ dot routerWitnessH (matVec (transpose routerWitnessP) routerWitnessZ1) - 5 ∧
    normSq routerWitnessH * 2 ≤
      (dot routerWitnessH (matVec (transpose routerWitnessP) routerWitnessZ1) - 5) *
      (dot routerWitnessH (matVec (transpose routerWitnessP) routerWitnessZ1) - 5) := by
  decide

end Platonic.NullSpaceStego

namespace Platonic
abbrev ResidualVec {d k : Nat} := @Platonic.NullSpaceStego.ResidualVec d k
abbrev NullResidualSq {d k : Nat} := @Platonic.NullSpaceStego.NullResidualSq d k
abbrev latentRouterCert {d1 d2 k : Nat} := @Platonic.NullSpaceStego.latentRouterCert d1 d2 k
end Platonic
