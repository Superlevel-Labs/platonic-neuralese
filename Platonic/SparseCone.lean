import Platonic.Types
import Platonic.LinAlg
import Platonic.StiefelCert
import Platonic.CausalGeometry
import Platonic.JacobianCausal
import Platonic.PolyhedralCert
import Platonic.MahalanobisCert
import Platonic.DualShiftFirewall
import Platonic.TaylorPullback
import Platonic.FastEval

/-!
# Active-Support Sparse SAE Cone Transport & Compositional 2-Stage Taylor Bounds (`Platonic.SparseCone`)

Two conditional results, one for `m`-facet Sparse Autoencoder (SAE) cones with an active/dead
partition of the facets and one for a composition of two maps, using `Init` only with strictly
zero `Classical.choice` and no dependency on `Platonic.OnlineConformal`:

1. **Active-support sparse cone check (`sparseActiveConeCert`,
   `sparse_active_mahalanobis_cone_sound`):**
   Facets are partitioned by `activeMask : Fin m → Bool`, with separate whitened residual
   thresholds for active facets (`epsActiveMahSq`) and inactive facets (`epsDeadMahSq`). If
   the check accepts `z₂` and the per-facet whitened pair residual bounds and the isotropic
   pair residual bound hold (hypotheses about `z₁` and `z₂` that the check cannot establish),
   then for all `j : Fin m`:
   - `tau j ≤ ⟨H j, Pᵀ z₁⟩` whenever `activeMask j = true`, and
   - `⟨H j, Pᵀ z₁⟩ ≤ tau j` and `saeReLU (⟨H j, Pᵀ z₁⟩ - tau j) = 0` whenever
     `activeMask j = false`.
   How the thresholds are calibrated, and how a single shared threshold would behave, is not
   formalized in this module.
2. **Compositional 2-stage remainder bound (`compositional_two_stage_remainder_identity`,
   `compositional_two_stage_taylor_remainder_bound`, `two_stage_taylor_certified_target_gain`):**
   For maps `f₁ : Vec d₀ → Vec d₁` and `f₂ : Vec d₁ → Vec d₂` and any integer matrices `J₁`,
   `J₂`, proves the identity
   `nonlinearRemainder (f₂ ∘ f₁) (J₂ J₁) z₀ δ₀ = J₂ r₁ + r₂` and, assuming a squared-norm bound
   on each stage remainder, a quadratic and a square-root-free two-term (`twoTermSqrtFreeCert`)
   bound on the readout of the composite remainder. The stage bounds are hypotheses.
3. **`List` evaluator and reflection (`fastSparseActiveConeCert`,
   `fastSparseActiveConeCert_eq`, `fastSparseActiveConeCert_sound`):**
   computes `u₂ = Qᵀ z₂` once via chained 8-column pure-`Nat` blocks (`ScM8N`) and traverses
   the facets with a binary-tree loop, written so that closed instances can be checked by
   `decide`.
-/

namespace Platonic.SparseCone

open Platonic
open Platonic.StiefelCert
open Platonic.CausalGeometry
open Platonic.JacobianCausal
open Platonic.PolyhedralCert
open Platonic.MahalanobisCert
open Platonic.DualShiftFirewall
open Platonic.TaylorPullback
open Platonic.FastEval

/-! ## 1. Canonical Active-Support Sparse SAE Cone Definitions & Soundness -/

/-- Exact integer ReLU activation `max(0, x)` for Sparse Autoencoder (SAE) feature cones. -/
abbrev saeReLU (x : Int) : Int := intRelu x

/-- Single-facet active/dead boolean check given the projected target `u₂ = Qᵀ z₂`:
    - When `isActive = true`: checks the margin of `tauj ≤ ⟨hj, u₂⟩` against `epsActSq`.
    - When `isActive = false`: checks the margin of `⟨hj, u₂⟩ ≤ tauj` against `epsDeadSq`.
    The check reads `u₂` only; conclusions about `Pᵀ z₁` need the pair residual hypotheses of
    `sparse_active_mahalanobis_cone_sound`. -/
def sparseActiveFacetCert {rF k : Nat}
    (isActive : Bool) (Wj : Mat rF k) (hj : Vec k) (gj : Vec rF)
    (sMah tauj epsActSq epsDeadSq epsIsoSq : Int) (u2 : Vec k) : Bool :=
  let rHj := dualDecompResidual sMah Wj hj gj
  let marginSigned := if isActive then dot hj u2 - tauj else tauj - dot hj u2
  let epsj := if isActive then epsActSq else epsDeadSq
  decide (0 ≤ marginSigned) &&
    twoTermSqrtFreeCert (normSq gj * epsj) (normSq rHj * epsIsoSq) (sMah * marginSigned)

/-- Single-pass `m`-facet Active-Support Sparse SAE Mahalanobis Cone certificate evaluated solely
    on target activation `z₂ : Vec d₂` (`0 < sMah` is checked first). -/
def sparseActiveConeCert {d2 m rF k : Nat}
    (activeMask : Fin m → Bool)
    (Q : Mat d2 k)
    (Wfacets : Fin m → Mat rF k)
    (H : Mat m k)
    (Gfacets : Fin m → Vec rF)
    (sMah : Int)
    (tau epsActiveMahSq epsDeadMahSq : Vec m)
    (epsIsoSq : Int)
    (z2 : Vec d2) : Bool :=
  let u2 := matVec (transpose Q) z2
  decide (0 < sMah) &&
    finAll m (fun j =>
      sparseActiveFacetCert (activeMask j) (Wfacets j) (H j) (Gfacets j)
        sMah (tau j) (epsActiveMahSq j) (epsDeadMahSq j) epsIsoSq u2)

/-- Heterogeneous per-facet rank (`rF : Fin m → Nat`) generalization of `sparseActiveConeCert`. -/
def sparseActiveConeVarRankCert {d2 m k : Nat}
    (rF : Fin m → Nat)
    (activeMask : Fin m → Bool)
    (Q : Mat d2 k)
    (Wfacets : (j : Fin m) → Mat (rF j) k)
    (H : Mat m k)
    (Gfacets : (j : Fin m) → Vec (rF j))
    (sMah : Int)
    (tau epsActiveMahSq epsDeadMahSq : Vec m)
    (epsIsoSq : Int)
    (z2 : Vec d2) : Bool :=
  let u2 := matVec (transpose Q) z2
  decide (0 < sMah) &&
    finAll m (fun j =>
      sparseActiveFacetCert (activeMask j) (Wfacets j) (H j) (Gfacets j)
        sMah (tau j) (epsActiveMahSq j) (epsDeadMahSq j) epsIsoSq u2)

/-- Predicate on a source projection `u1` (instantiated with `Pᵀ z₁` in the soundness theorems):
    - Active facets (`activeMask j = true`) satisfy `tau j ≤ ⟨H j, u1⟩`.
    - Inactive facets (`activeMask j = false`) satisfy `⟨H j, u1⟩ ≤ tau j` and
      `saeReLU (⟨H j, u1⟩ - tau j) = 0`. -/
def SparseConeSafe {m k : Nat}
    (activeMask : Fin m → Bool) (H : Mat m k) (tau : Vec m) (u1 : Vec k) : Prop :=
  ∀ j : Fin m,
    (activeMask j = true → tau j ≤ dot (H j) u1) ∧
    (activeMask j = false →
      dot (H j) u1 ≤ tau j ∧ saeReLU (dot (H j) u1 - tau j) = 0)

private theorem mul_le_mul_nonneg_left_sc {a b c : Int} (hc : 0 ≤ c) (hab : a ≤ b) :
    c * a ≤ c * b := by
  have hdiff : 0 ≤ b - a := by omega
  have hprod : 0 ≤ c * (b - a) := Int.mul_nonneg hc hdiff
  rw [Int.mul_sub] at hprod
  omega

private theorem nonneg_of_pos_mul_nonneg_sc {s d : Int} (hs : 0 < s) (hprod : 0 ≤ s * d) :
    0 ≤ d := by
  if hd : 0 ≤ d then
    exact hd
  else
    have hneg : 0 < -d := by omega
    have hp : 0 < s * (-d) := Int.mul_pos hs hneg
    rw [Int.mul_neg] at hp
    exact absurd hprod (by omega)

private theorem saeReLU_eq_zero_of_nonpos {x : Int} (hx : x ≤ 0) : saeReLU x = 0 := by
  unfold saeReLU intRelu
  split
  · next hpos => omega
  · rfl

private theorem finAll_elim_sc :
    ∀ {m : Nat} {p : Fin m → Bool}, finAll m p = true → ∀ j : Fin m, p j = true
  | 0, _, _, j => absurd j.isLt (Nat.not_lt_zero j.val)
  | n + 1, p, hAll, ⟨0, _⟩ => by
    unfold finAll at hAll
    rw [Bool.and_eq_true] at hAll
    exact hAll.1
  | n + 1, p, hAll, ⟨j + 1, isLt⟩ => by
    unfold finAll at hAll
    rw [Bool.and_eq_true] at hAll
    exact finAll_elim_sc hAll.2 ⟨j, Nat.lt_of_succ_lt_succ isLt⟩

private theorem ite_pos_sc {α : Type} {c : Prop} [inst : Decidable c] {t e : α} (hc : c) :
    (if c then t else e) = t := by
  cases inst with
  | isTrue _ => rfl
  | isFalse hn => exact absurd hc hn

private theorem ite_neg_sc {α : Type} {c : Prop} [inst : Decidable c] {t e : α} (hnc : ¬ c) :
    (if c then t else e) = e := by
  cases inst with
  | isTrue hc => exact absurd hc hnc
  | isFalse _ => rfl

private theorem sparseActiveFacetCert_sound {d1 d2 rF k : Nat}
    (isActive : Bool) (P : Mat d1 k) (Q : Mat d2 k)
    (Wj : Mat rF k) (hj : Vec k) (gj : Vec rF)
    (sMah tauj epsActSq epsDeadSq epsIsoSq : Int)
    (z1 : Vec d1) (z2 : Vec d2)
    (hsMah : 0 < sMah)
    (hMah : WhitenedResidualSq Wj P Q z1 z2 ≤ (if isActive then epsActSq else epsDeadSq))
    (hIso : AlignmentResidualSq P Q z1 z2 ≤ epsIsoSq)
    (hCert :
      sparseActiveFacetCert isActive Wj hj gj sMah tauj epsActSq epsDeadSq epsIsoSq
        (matVec (transpose Q) z2) = true) :
    (isActive = true → tauj ≤ dot hj (matVec (transpose P) z1)) ∧
    (isActive = false →
      dot hj (matVec (transpose P) z1) ≤ tauj ∧
      saeReLU (dot hj (matVec (transpose P) z1) - tauj) = 0) := by
  unfold sparseActiveFacetCert at hCert
  dsimp only at hCert
  rw [Bool.and_eq_true, decide_eq_true_eq] at hCert
  rcases hCert with ⟨_, hTwo⟩
  let u1 := matVec (transpose P) z1
  let u2 := matVec (transpose Q) z2
  let du := vecSub u1 u2
  let rHj := dualDecompResidual sMah Wj hj gj
  let a := dot gj (matVec Wj du)
  let b := dot rHj du
  let epsj := if isActive then epsActSq else epsDeadSq
  have haSq : a * a ≤ normSq gj * epsj := by
    have hCS := cauchy_schwarz_int gj (matVec Wj du)
    have hStep : normSq gj * WhitenedResidualSq Wj P Q z1 z2 ≤ normSq gj * epsj :=
      mul_le_mul_nonneg_left_sc (normSq_nonneg gj) hMah
    exact Int.le_trans hCS hStep
  have hbSq : b * b ≤ normSq rHj * epsIsoSq := by
    have hCS := cauchy_schwarz_int rHj du
    have hStep : normSq rHj * AlignmentResidualSq P Q z1 z2 ≤ normSq rHj * epsIsoSq :=
      mul_le_mul_nonneg_left_sc (normSq_nonneg rHj) hIso
    exact Int.le_trans hCS hStep
  have hDecomp : sMah * (dot hj u1 - dot hj u2) = a + b := by
    have hSub : dot hj du = dot hj u1 - dot hj u2 := dot_sub_right hj u1 u2
    rw [← hSub]
    exact scaled_dot_eq_whitened_plus_residual sMah Wj hj du gj
  rcases two_term_sqrt_free_sound a b
      (normSq gj * epsj) (normSq rHj * epsIsoSq)
      (sMah * (if isActive then dot hj u2 - tauj else tauj - dot hj u2))
      haSq hbSq hTwo with ⟨hPosBound, hNegBound⟩
  cases isActive with
  | true =>
    simp only [ite_true] at hNegBound
    rw [← hDecomp] at hNegBound
    have hScaled : 0 ≤ sMah * (dot hj u1 - tauj) := by
      have hd1 := Int.mul_sub sMah (dot hj u1) (dot hj u2)
      have hd2 := Int.mul_sub sMah (dot hj u2) tauj
      have hd3 := Int.mul_sub sMah (dot hj u1) tauj
      omega
    have hDiff : 0 ≤ dot hj u1 - tauj := nonneg_of_pos_mul_nonneg_sc hsMah hScaled
    dsimp only [u1] at hDiff
    refine ⟨?_, (fun hf => by nomatch hf)⟩
    intro _
    omega
  | false =>
    have hIfFalse :
        (if (false = true) then dot hj u2 - tauj else tauj - dot hj u2) = tauj - dot hj u2 := rfl
    rw [hIfFalse, ← hDecomp] at hPosBound
    have hScaled : 0 ≤ sMah * (tauj - dot hj u1) := by
      have hd1 := Int.mul_sub sMah (dot hj u1) (dot hj u2)
      have hd2 := Int.mul_sub sMah tauj (dot hj u2)
      have hd3 := Int.mul_sub sMah tauj (dot hj u1)
      omega
    have hDiff : 0 ≤ tauj - dot hj u1 := nonneg_of_pos_mul_nonneg_sc hsMah hScaled
    dsimp only [u1] at hDiff
    have hCeil : dot hj (matVec (transpose P) z1) ≤ tauj := by omega
    refine ⟨(fun ht => by nomatch ht), ?_⟩
    intro _
    exact ⟨hCeil, saeReLU_eq_zero_of_nonpos (by omega)⟩

/-- Soundness of heterogeneous-rank `sparseActiveConeVarRankCert`. -/
theorem sparse_active_mahalanobis_varRank_cone_sound {d1 d2 m k : Nat}
    (rF : Fin m → Nat)
    (activeMask : Fin m → Bool)
    (P : Mat d1 k) (Q : Mat d2 k)
    (Wfacets : (j : Fin m) → Mat (rF j) k)
    (H : Mat m k)
    (Gfacets : (j : Fin m) → Vec (rF j))
    (sMah : Int)
    (tau epsActiveMahSq epsDeadMahSq : Vec m)
    (epsIsoSq : Int)
    (z1 : Vec d1) (z2 : Vec d2)
    (hFacetMah :
      ∀ j : Fin m,
        WhitenedResidualSq (Wfacets j) P Q z1 z2 ≤
          (if activeMask j then epsActiveMahSq j else epsDeadMahSq j))
    (hIso : AlignmentResidualSq P Q z1 z2 ≤ epsIsoSq)
    (hCert :
      sparseActiveConeVarRankCert rF activeMask Q Wfacets H Gfacets
        sMah tau epsActiveMahSq epsDeadMahSq epsIsoSq z2 = true) :
    0 < sMah ∧ SparseConeSafe activeMask H tau (matVec (transpose P) z1) := by
  unfold sparseActiveConeVarRankCert at hCert
  dsimp only at hCert
  rw [Bool.and_eq_true, decide_eq_true_eq] at hCert
  rcases hCert with ⟨hsMah, hAll⟩
  refine ⟨hsMah, ?_⟩
  intro j
  exact sparseActiveFacetCert_sound
    (activeMask j) P Q (Wfacets j) (H j) (Gfacets j)
    sMah (tau j) (epsActiveMahSq j) (epsDeadMahSq j) epsIsoSq z1 z2
    hsMah (hFacetMah j) hIso (finAll_elim_sc hAll j)

/-- **Headline (`sparse_active_mahalanobis_cone_sound`):**
    If `sparseActiveConeCert ... z₂ = true`, `AlignmentResidualSq P Q z₁ z₂ ≤ epsIsoSq`, and each
    facet's whitened pair residual is at most its active (`epsActiveMahSq j`) or inactive
    (`epsDeadMahSq j`) threshold (`hFacetMah`), then every active facet (`activeMask j = true`)
    satisfies `tau j ≤ ⟨H j, Pᵀ z₁⟩` and every inactive facet (`activeMask j = false`) satisfies
    `⟨H j, Pᵀ z₁⟩ ≤ tau j` and `saeReLU (⟨H j, Pᵀ z₁⟩ - tau j) = 0`.
    The check reads `z₂` only; the two residual bounds are hypotheses about the pair
    `(z₁, z₂)` that the check cannot establish. -/
theorem sparse_active_mahalanobis_cone_sound {d1 d2 m rF k : Nat}
    (activeMask : Fin m → Bool)
    (P : Mat d1 k) (Q : Mat d2 k)
    (Wfacets : Fin m → Mat rF k)
    (H : Mat m k)
    (Gfacets : Fin m → Vec rF)
    (sMah : Int)
    (tau epsActiveMahSq epsDeadMahSq : Vec m)
    (epsIsoSq : Int)
    (z1 : Vec d1) (z2 : Vec d2)
    (hFacetMah :
      ∀ j : Fin m,
        WhitenedResidualSq (Wfacets j) P Q z1 z2 ≤
          (if activeMask j then epsActiveMahSq j else epsDeadMahSq j))
    (hIso : AlignmentResidualSq P Q z1 z2 ≤ epsIsoSq)
    (hCert :
      sparseActiveConeCert activeMask Q Wfacets H Gfacets
        sMah tau epsActiveMahSq epsDeadMahSq epsIsoSq z2 = true) :
    ∀ j : Fin m,
      (activeMask j = true → tau j ≤ dot (H j) (matVec (transpose P) z1)) ∧
      (activeMask j = false →
        dot (H j) (matVec (transpose P) z1) ≤ tau j ∧
        saeReLU (dot (H j) (matVec (transpose P) z1) - tau j) = 0) :=
  (sparse_active_mahalanobis_varRank_cone_sound
    (fun _ => rF) activeMask P Q Wfacets H Gfacets
    sMah tau epsActiveMahSq epsDeadMahSq epsIsoSq z1 z2 hFacetMah hIso hCert).2

/-- Direct `saeEncode` corollary connecting `sparseActiveConeCert` to `PolyhedralCert.saeEncode`
    (`saeEncode H bias u j = intRelu ((H u) j - bias j)`): with
    `tau j := if activeMask j then bias j + lb j else bias j`, every active feature achieves
    `lb j ≤ saeEncode H bias (Pᵀ z₁) j` and every dead feature satisfies
    `saeEncode H bias (Pᵀ z₁) j = 0`. -/
theorem sparse_active_sae_encode_sound {d1 d2 m rF k : Nat}
    (activeMask : Fin m → Bool)
    (P : Mat d1 k) (Q : Mat d2 k)
    (Wfacets : Fin m → Mat rF k)
    (H : Mat m k)
    (Gfacets : Fin m → Vec rF)
    (sMah : Int)
    (bias lb epsActiveMahSq epsDeadMahSq : Vec m)
    (epsIsoSq : Int)
    (z1 : Vec d1) (z2 : Vec d2)
    (hFacetMah :
      ∀ j : Fin m,
        WhitenedResidualSq (Wfacets j) P Q z1 z2 ≤
          (if activeMask j then epsActiveMahSq j else epsDeadMahSq j))
    (hIso : AlignmentResidualSq P Q z1 z2 ≤ epsIsoSq)
    (hCert :
      sparseActiveConeCert activeMask Q Wfacets H Gfacets sMah
        (fun j => if activeMask j then bias j + lb j else bias j)
        epsActiveMahSq epsDeadMahSq epsIsoSq z2 = true) :
    ∀ j : Fin m,
      (activeMask j = true → lb j ≤ saeEncode H bias (matVec (transpose P) z1) j) ∧
      (activeMask j = false → saeEncode H bias (matVec (transpose P) z1) j = 0) := by
  have hSound :=
    sparse_active_mahalanobis_cone_sound activeMask P Q Wfacets H Gfacets sMah
      (fun j => if activeMask j then bias j + lb j else bias j)
      epsActiveMahSq epsDeadMahSq epsIsoSq z1 z2 hFacetMah hIso hCert
  intro j
  rcases hSound j with ⟨hAct, hDead⟩
  have hMatVecJ :
      (matVec H (matVec (transpose P) z1)) j = dot (H j) (matVec (transpose P) z1) := rfl
  refine ⟨?_, ?_⟩
  · intro hTrue
    have hFloor := hAct hTrue
    rw [hTrue] at hFloor
    simp only [ite_true] at hFloor
    unfold saeEncode intRelu
    rw [hMatVecJ]
    split <;> omega
  · intro hFalse
    rcases hDead hFalse with ⟨hCeil, _⟩
    rw [hFalse] at hCeil
    have hIfF : (if (false = true) then bias j + lb j else bias j) = bias j := rfl
    rw [hIfF] at hCeil
    unfold saeEncode intRelu
    rw [hMatVecJ]
    split <;> omega

/-! ## 2. Compositional 2-Stage Nonlinear Taylor Remainder & Downstream Readout Bounds -/

/-- Exact 2-stage compositional Taylor remainder identity across stacked nonlinear blocks
    `f₁ : Vec d₀ → Vec d₁` (`J₁`) and `f₂ : Vec d₁ → Vec d₂` (`J₂`):
    `nonlinearRemainder (f₂ ∘ f₁) (J₂ J₁) z₀ δ₀ = J₂ r₁ + r₂`, where
    `r₁ := nonlinearRemainder f₁ J₁ z₀ δ₀` and
    `r₂ := nonlinearRemainder f₂ J₂ (f₁ z₀) (f₁(z₀ + δ₀) - f₁(z₀))`. -/
theorem compositional_two_stage_remainder_identity {d0 d1 d2 : Nat}
    (f1 : Vec d0 → Vec d1) (f2 : Vec d1 → Vec d2)
    (J1 : Mat d1 d0) (J2 : Mat d2 d1)
    (z0 delta0 : Vec d0) :
    let delta1 := vecSub (f1 (vecAdd z0 delta0)) (f1 z0)
    let r1 := nonlinearRemainder f1 J1 z0 delta0
    let r2 := nonlinearRemainder f2 J2 (f1 z0) delta1
    nonlinearRemainder (fun z => f2 (f1 z)) (matMul J2 J1) z0 delta0 =
      vecAdd (matVec J2 r1) r2 := by
  dsimp only
  let delta1 := vecSub (f1 (vecAdd z0 delta0)) (f1 z0)
  let r1 := nonlinearRemainder f1 J1 z0 delta0
  have hDelta1 : delta1 = vecAdd (matVec J1 delta0) r1 := by
    funext i
    dsimp only [r1, delta1]
    unfold nonlinearRemainder vecAdd vecSub
    omega
  have hJ2Delta1 :
      matVec J2 delta1 = vecAdd (matVec (matMul J2 J1) delta0) (matVec J2 r1) := by
    rw [hDelta1, matVec_add, matVec_matMul]
  have hf1Step :
      vecAdd (f1 z0) delta1 = f1 (vecAdd z0 delta0) := by
    funext idx
    dsimp only [delta1]
    unfold vecAdd vecSub
    omega
  funext i
  have hCoord :
      (matVec J2 delta1) i = (matVec (matMul J2 J1) delta0) i + (matVec J2 r1) i :=
    congrFun hJ2Delta1 i
  change
    f2 (f1 (vecAdd z0 delta0)) i - f2 (f1 z0) i - (matVec (matMul J2 J1) delta0) i =
      (matVec J2 r1) i +
        (f2 (vecAdd (f1 z0) delta1) i - f2 (f1 z0) i - (matVec J2 delta1) i)
  rw [hf1Step]
  omega

private theorem sum_sq_le_two_mul_add_sq (a b : Int) :
    (a + b) * (a + b) ≤ 2 * (a * a + b * b) := by
  have hDiffSq : 0 ≤ (a - b) * (a - b) := by
    if h : 0 ≤ a - b then
      exact Int.mul_nonneg h h
    else
      have hn : 0 ≤ -(a - b) := by omega
      have hp : 0 ≤ (-(a - b)) * (-(a - b)) := Int.mul_nonneg hn hn
      rw [Int.neg_mul_neg] at hp
      exact hp
  have hParallelogram :
      (a + b) * (a + b) + (a - b) * (a - b) = 2 * (a * a + b * b) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add,
        Int.sub_mul, Int.mul_sub, Int.mul_sub,
        Int.mul_comm b a]
    omega
  omega

/-- Executable square-root-free 2-stage Taylor target margin certificate using `twoTermSqrtFreeCert`
    to bound `|⟨J₂ᵀ γ_W, sRem · r₁⟩| + |⟨γ_W, sRem · r₂⟩| ≤ sRem · mPredicted` with zero square roots. -/
def twoStageTaylorMarginCert {d0 d1 d2 : Nat}
    (Mpull : Mat d0 d0) (J1 : Mat d1 d0) (J2 : Mat d2 d1)
    (gammaW : Vec d2)
    (sRem alpha baseReadout tauOut epsRem1Sq epsRem2Sq : Int) : Bool :=
  let vMid := pullbackProbe J2 gammaW
  let vHook := pullbackProbe J1 vMid
  let linGain := alpha * dot vHook (matVec Mpull vHook)
  let mScaled := sRem * (baseReadout + linGain - tauOut)
  decide (0 < sRem) &&
    twoTermSqrtFreeCert (normSq vMid * epsRem1Sq) (normSq gammaW * epsRem2Sq) mScaled

/-- **Headline (`compositional_two_stage_taylor_remainder_bound`):**
    For maps `f₁ : Vec d₀ → Vec d₁`, `f₂ : Vec d₁ → Vec d₂` and integer matrices `J₁`, `J₂`
    (nothing relates `Jᵢ` to `fᵢ` beyond the hypotheses), assume the stage remainder bounds
    `QuadraticRemainderSqBound sRem f₁ J₁ z₀ δ₀ epsRem1Sq` and
    `QuadraticRemainderSqBound sRem f₂ J₂ (f₁ z₀) (f₁(z₀ + δ₀) - f₁(z₀)) epsRem2Sq`. Then:
    1. `r_comp = J₂ r₁ + r₂` (this identity does not use the two bounds),
    2. `(sRem · ⟨γ, r_comp⟩)² ≤ 2 · (‖J₂ᵀ γ‖₂² · epsRem1Sq + ‖γ‖₂² · epsRem2Sq)`, and
    3. `|sRem · ⟨γ, r_comp⟩| ≤ mBound` whenever
       `twoTermSqrtFreeCert (‖J₂ᵀ γ‖₂² · epsRem1Sq) (‖γ‖₂² · epsRem2Sq) mBound = true`.
    Items 2 and 3 are conditional on the two stage bounds, which are assumed and not derived
    for any particular maps. -/
theorem compositional_two_stage_taylor_remainder_bound {d0 d1 d2 : Nat}
    (f1 : Vec d0 → Vec d1) (f2 : Vec d1 → Vec d2)
    (J1 : Mat d1 d0) (J2 : Mat d2 d1)
    (gamma : Vec d2)
    (z0 delta0 : Vec d0)
    (sRem epsRem1Sq epsRem2Sq : Int)
    (hRem1 : QuadraticRemainderSqBound sRem f1 J1 z0 delta0 epsRem1Sq)
    (hRem2 :
      QuadraticRemainderSqBound sRem f2 J2
        (f1 z0) (vecSub (f1 (vecAdd z0 delta0)) (f1 z0)) epsRem2Sq) :
    let delta1 := vecSub (f1 (vecAdd z0 delta0)) (f1 z0)
    let r1 := nonlinearRemainder f1 J1 z0 delta0
    let r2 := nonlinearRemainder f2 J2 (f1 z0) delta1
    let rComp := nonlinearRemainder (fun z => f2 (f1 z)) (matMul J2 J1) z0 delta0
    let vMid := pullbackProbe J2 gamma
    rComp = vecAdd (matVec J2 r1) r2 ∧
    (sRem * dot gamma rComp) * (sRem * dot gamma rComp) ≤
      2 * (normSq vMid * epsRem1Sq + normSq gamma * epsRem2Sq) ∧
    (∀ mBound : Int,
      twoTermSqrtFreeCert (normSq vMid * epsRem1Sq) (normSq gamma * epsRem2Sq) mBound = true →
      sRem * dot gamma rComp ≤ mBound ∧ -(sRem * dot gamma rComp) ≤ mBound) := by
  dsimp only
  let delta1 := vecSub (f1 (vecAdd z0 delta0)) (f1 z0)
  let r1 := nonlinearRemainder f1 J1 z0 delta0
  let r2 := nonlinearRemainder f2 J2 (f1 z0) delta1
  let rComp := nonlinearRemainder (fun z => f2 (f1 z)) (matMul J2 J1) z0 delta0
  let vMid := pullbackProbe J2 gamma
  have hId : rComp = vecAdd (matVec J2 r1) r2 :=
    compositional_two_stage_remainder_identity f1 f2 J1 J2 z0 delta0
  let a := dot vMid (vecScale sRem r1)
  let b := dot gamma (vecScale sRem r2)
  have hDotEq : sRem * dot gamma rComp = a + b := by
    change sRem * dot gamma rComp =
      dot (pullbackProbe J2 gamma) (vecScale sRem r1) + dot gamma (vecScale sRem r2)
    rw [hId, dot_add_right, Int.mul_add]
    have hAdj : dot gamma (matVec J2 r1) = dot (pullbackProbe J2 gamma) r1 := by
      unfold pullbackProbe
      rw [dot_comm gamma (matVec J2 r1), dot_transpose_matVec J2 r1 gamma,
          dot_comm r1 (matVec (transpose J2) gamma)]
    rw [hAdj, dot_scale_right, dot_scale_right]
  have haSq : a * a ≤ normSq vMid * epsRem1Sq := by
    have hCS := cauchy_schwarz_int vMid (vecScale sRem r1)
    have hStep :
        normSq vMid * normSq (vecScale sRem r1) ≤ normSq vMid * epsRem1Sq :=
      mul_le_mul_nonneg_left_sc (normSq_nonneg vMid) hRem1
    exact Int.le_trans hCS hStep
  have hbSq : b * b ≤ normSq gamma * epsRem2Sq := by
    have hCS := cauchy_schwarz_int gamma (vecScale sRem r2)
    have hStep :
        normSq gamma * normSq (vecScale sRem r2) ≤ normSq gamma * epsRem2Sq :=
      mul_le_mul_nonneg_left_sc (normSq_nonneg gamma) hRem2
    exact Int.le_trans hCS hStep
  refine ⟨hId, ?_, ?_⟩
  · rw [hDotEq]
    have hQuad := sum_sq_le_two_mul_add_sq a b
    have hSumLe : a * a + b * b ≤ normSq vMid * epsRem1Sq + normSq gamma * epsRem2Sq :=
      Int.add_le_add haSq hbSq
    have hMul2 :
        2 * (a * a + b * b) ≤ 2 * (normSq vMid * epsRem1Sq + normSq gamma * epsRem2Sq) :=
      mul_le_mul_nonneg_left_sc (by decide : (0 : Int) ≤ 2) hSumLe
    exact Int.le_trans hQuad hMul2
  · intro mBound hTwo
    rw [hDotEq]
    exact two_term_sqrt_free_sound a b
      (normSq vMid * epsRem1Sq) (normSq gamma * epsRem2Sq) mBound haSq hbSq hTwo

/-- Two-stage compositional target readout certification using `pullbackProbe_comp` and
    `twoStageTaylorMarginCert`. -/
theorem two_stage_taylor_certified_target_gain {d0 d1 d2 : Nat}
    (f1 : Vec d0 → Vec d1) (f2 : Vec d1 → Vec d2)
    (Mpull : Mat d0 d0) (J1 : Mat d1 d0) (J2 : Mat d2 d1)
    (gammaW : Vec d2) (z0 : Vec d0)
    (sRem alpha baseReadout tauOut epsRem1Sq epsRem2Sq : Int)
    (hBase : baseReadout ≤ dot gammaW (f2 (f1 z0)))
    (hRem1 :
      QuadraticRemainderSqBound sRem f1 J1 z0
        (vecScale alpha (matVec Mpull (pullbackProbe (matMul J2 J1) gammaW))) epsRem1Sq)
    (hRem2 :
      let delta0 := vecScale alpha (matVec Mpull (pullbackProbe (matMul J2 J1) gammaW))
      QuadraticRemainderSqBound sRem f2 J2
        (f1 z0) (vecSub (f1 (vecAdd z0 delta0)) (f1 z0)) epsRem2Sq)
    (hCert :
      twoStageTaylorMarginCert Mpull J1 J2 gammaW
        sRem alpha baseReadout tauOut epsRem1Sq epsRem2Sq = true) :
    tauOut ≤ dot gammaW (f2 (f1 (pullbackSteer Mpull (matMul J2 J1) gammaW alpha z0))) := by
  unfold twoStageTaylorMarginCert at hCert
  dsimp only at hCert
  rw [Bool.and_eq_true, decide_eq_true_eq] at hCert
  rcases hCert with ⟨hsRem, hTwo⟩
  let vComp := pullbackProbe (matMul J2 J1) gammaW
  let delta0 := vecScale alpha (matVec Mpull vComp)
  have hSteerEq : pullbackSteer Mpull (matMul J2 J1) gammaW alpha z0 = vecAdd z0 delta0 := rfl
  rw [hSteerEq]
  have hChain : vComp = pullbackProbe J1 (pullbackProbe J2 gammaW) :=
    pullbackProbe_comp J2 J1 gammaW
  rw [← hChain] at hTwo
  rcases compositional_two_stage_taylor_remainder_bound
      f1 f2 J1 J2 gammaW z0 delta0 sRem epsRem1Sq epsRem2Sq hRem1 hRem2 with
    ⟨_, _, hBoundFn⟩
  let linGain := alpha * dot vComp (matVec Mpull vComp)
  let mScaled := sRem * (baseReadout + linGain - tauOut)
  rcases hBoundFn mScaled hTwo with ⟨_, hNegLe⟩
  have hRead := taylor_readout_decomp (fun z => f2 (f1 z)) (matMul J2 J1) gammaW z0 delta0
  have hLinEq : dot vComp delta0 = linGain :=
    dot_scale_right alpha vComp (matVec Mpull vComp)
  have hsRem_nn : 0 ≤ sRem := by omega
  have hBaseMul : sRem * baseReadout ≤ sRem * dot gammaW (f2 (f1 z0)) :=
    mul_le_mul_nonneg_left_sc hsRem_nn hBase
  have hScaledFinal : 0 ≤ sRem * (dot gammaW (f2 (f1 (vecAdd z0 delta0))) - tauOut) := by
    have hExp1 :
        sRem * (dot gammaW (f2 (f1 (vecAdd z0 delta0))) - tauOut) =
          sRem * dot gammaW (f2 (f1 z0)) + sRem * linGain - sRem * tauOut +
            sRem * dot gammaW (nonlinearRemainder (fun z => f2 (f1 z)) (matMul J2 J1) z0 delta0) := by
      change sRem * (dot gammaW ((fun z => f2 (f1 z)) (vecAdd z0 delta0)) - tauOut) = _
      rw [hRead, hLinEq, Int.mul_sub, Int.mul_add, Int.mul_add]
      omega
    have hExp2 : mScaled = sRem * baseReadout + sRem * linGain - sRem * tauOut := by
      change sRem * (baseReadout + linGain - tauOut) = _
      rw [Int.mul_sub, Int.mul_add]
    rw [hExp1]
    have _ := hExp2
    have _ := hBaseMul
    have _ := hNegLe
    omega
  have hDiff : 0 ≤ dot gammaW (f2 (f1 (vecAdd z0 delta0))) - tauOut :=
    nonneg_of_pos_mul_nonneg_sc hsRem hScaledFinal
  omega

/-! ## 3. Zero-Axiom (`collectAxioms == []`) Pure-`Nat` + Binary-Tree `FastEval` Reflection -/

/-- Zero-axiom (`[]`) structural indexing into `List Bool` with `false` out-of-bounds fallback. -/
def listGetBool (bs : List Bool) (idx : Nat) : Bool :=
  match bs with
  | [] => false
  | b :: bs' =>
    match idx with
    | 0 => b
    | Nat.succ idx' => listGetBool bs' idx'
termination_by structural bs

/-- Canonical `Fin m → Bool` mask view of `bs : List Bool`. -/
def boolMaskOfList (m : Nat) (bs : List Bool) : Fin m → Bool :=
  fun j => listGetBool bs j.val

/-- Canonical `Mat rF k` per-facet whitener view of `wFacets : List (List (List Int))`. -/
def matFacetsOfLists (m rF k : Nat) (wFacets : List (List (List Int))) : Fin m → Mat rF k :=
  fun j => matOfRows rF k (listGetMat wFacets j.val)

private def strictNatSc {α : Type} (v : Nat) (k : Nat → α) : α :=
  Nat.casesOn v (k 0) (fun m => k (Nat.succ m))

private def withStrictScVec {α : Type} (xs : List Int) (k : List Int → α) : α :=
  let forced := forceShortVec xs
  List.casesOn forced (k []) (fun x xs' => k (x :: xs'))

private def scDotSlow (xs ys : List Int) (acc : Int) : Int :=
  match xs with
  | [] => acc
  | x :: xs' =>
    match ys with
    | [] => acc
    | y :: ys' => scDotSlow xs' ys' (Int.add acc (Int.mul x y))
termination_by structural xs

private def scSlowProj (z : List Int) (cols : List (List Int)) : List Int :=
  match cols with
  | [] => []
  | c :: cs => scDotSlow c z 0 :: scSlowProj z cs
termination_by structural cols

private inductive ScM8N where
  | mk (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
       (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)

private def mkStrictScM8N (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (v0 w0 v1 w1 v2 w2 v3 w3 v4 w4 v5 w5 v6 w6 v7 w7 : Nat) : ScM8N :=
  strictNatSc v0 fun p0 => strictNatSc w0 fun n0 =>
  strictNatSc v1 fun p1 => strictNatSc w1 fun n1 =>
  strictNatSc v2 fun p2 => strictNatSc w2 fun n2 =>
  strictNatSc v3 fun p3 => strictNatSc w3 fun n3 =>
  strictNatSc v4 fun p4 => strictNatSc w4 fun n4 =>
  strictNatSc v5 fun p5 => strictNatSc w5 fun n5 =>
  strictNatSc v6 fun p6 => strictNatSc w6 fun n6 =>
  strictNatSc v7 fun p7 => strictNatSc w7 fun n7 =>
    ScM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7

private def stepPosScM8 (az : Nat) (q : Int) (p n : Nat) (k : Nat → Nat → ScM8N) : ScM8N :=
  Int.casesOn q
    (fun aq => k (Nat.add p (Nat.mul az aq)) n)
    (fun aq => k p (Nat.add n (Nat.mul az (Nat.succ aq))))

private def stepNegScM8 (az1 : Nat) (q : Int) (p n : Nat) (k : Nat → Nat → ScM8N) : ScM8N :=
  Int.casesOn q
    (fun aq => k p (Nat.add n (Nat.mul az1 aq)))
    (fun aq => k (Nat.add p (Nat.mul az1 (Nat.succ aq))) n)

private def scM8NStep1Raw (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → ScM8N) : ScM8N :=
  List.casesOn z
    (mkStrictScM8N [] c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
    fun zv zn =>
  List.casesOn c0
    (mkStrictScM8N (zv :: zn) [] c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
    fun q0 c0n =>
  List.casesOn c1
    (mkStrictScM8N (zv :: zn) (q0 :: c0n) [] c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
    fun q1 c1n =>
  List.casesOn c2
    (mkStrictScM8N (zv :: zn) (q0 :: c0n) (q1 :: c1n) [] c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
    fun q2 c2n =>
  List.casesOn c3
    (mkStrictScM8N (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) [] c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
    fun q3 c3n =>
  List.casesOn c4
    (mkStrictScM8N (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) [] c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
    fun q4 c4n =>
  List.casesOn c5
    (mkStrictScM8N (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) [] c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
    fun q5 c5n =>
  List.casesOn c6
    (mkStrictScM8N (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) [] c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
    fun q6 c6n =>
  List.casesOn c7
    (mkStrictScM8N (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) [] p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
    fun q7 c7n =>
  Int.casesOn zv
    (fun az =>
      stepPosScM8 az q0 p0 n0 fun p0 n0 =>
      stepPosScM8 az q1 p1 n1 fun p1 n1 =>
      stepPosScM8 az q2 p2 n2 fun p2 n2 =>
      stepPosScM8 az q3 p3 n3 fun p3 n3 =>
      stepPosScM8 az q4 p4 n4 fun p4 n4 =>
      stepPosScM8 az q5 p5 n5 fun p5 n5 =>
      stepPosScM8 az q6 p6 n6 fun p6 n6 =>
      stepPosScM8 az q7 p7 n7 fun p7 n7 =>
        k zn c0n c1n c2n c3n c4n c5n c6n c7n p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
    (fun az =>
      let az1 := Nat.succ az
      stepNegScM8 az1 q0 p0 n0 fun p0 n0 =>
      stepNegScM8 az1 q1 p1 n1 fun p1 n1 =>
      stepNegScM8 az1 q2 p2 n2 fun p2 n2 =>
      stepNegScM8 az1 q3 p3 n3 fun p3 n3 =>
      stepNegScM8 az1 q4 p4 n4 fun p4 n4 =>
      stepNegScM8 az1 q5 p5 n5 fun p5 n5 =>
      stepNegScM8 az1 q6 p6 n6 fun p6 n6 =>
      stepNegScM8 az1 q7 p7 n7 fun p7 n7 =>
        k zn c0n c1n c2n c3n c4n c5n c6n c7n p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)

private def scM8NStep2Raw (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → ScM8N) : ScM8N :=
  scM8NStep1Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7
    fun z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
      scM8NStep1Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 k

private def scM8NStep4Raw (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → ScM8N) : ScM8N :=
  scM8NStep2Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7
    fun z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
      scM8NStep2Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 k

private def scM8NStep8 (st : ScM8N) : ScM8N :=
  ScM8N.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
    scM8NStep4Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7
      fun z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
        scM8NStep4Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7
          mkStrictScM8N

private def chainScM8N (f g : ScM8N → ScM8N) (st : ScM8N) : ScM8N :=
  ScM8N.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
    List.casesOn z
      (ScM8N.mk [] c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
      fun zv zn =>
        ScM8N.casesOn
          (f (ScM8N.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7))
          fun zm d0 d1 d2 d3 d4 d5 d6 d7 q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7 =>
            List.casesOn zm
              (ScM8N.mk [] d0 d1 d2 d3 d4 d5 d6 d7 q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7)
              fun zv2 zmn =>
                List.casesOn d0
                  (ScM8N.mk (zv2 :: zmn) [] d1 d2 d3 d4 d5 d6 d7 q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7)
                  fun x0 d0n =>
                    g (ScM8N.mk (zv2 :: zmn) (x0 :: d0n) d1 d2 d3 d4 d5 d6 d7 q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7)

private def scM8NRun16 (st : ScM8N) : ScM8N := chainScM8N scM8NStep8 scM8NStep8 st
private def scM8NRun32 (st : ScM8N) : ScM8N := chainScM8N scM8NRun16 scM8NRun16 st
private def scM8NRun64 (st : ScM8N) : ScM8N := chainScM8N scM8NRun32 scM8NRun32 st
private def scM8NRun128 (st : ScM8N) : ScM8N := chainScM8N scM8NRun64 scM8NRun64 st
private def scM8NRun256 (st : ScM8N) : ScM8N := chainScM8N scM8NRun128 scM8NRun128 st
private def scM8NRun512 (st : ScM8N) : ScM8N := chainScM8N scM8NRun256 scM8NRun256 st
private def scM8NRun1024 (st : ScM8N) : ScM8N := chainScM8N scM8NRun512 scM8NRun512 st
private def scM8NRun2048 (st : ScM8N) : ScM8N := chainScM8N scM8NRun1024 scM8NRun1024 st
private def scM8NRun4096 (st : ScM8N) : ScM8N := chainScM8N scM8NRun2048 scM8NRun2048 st

private def evalSc8Cols (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (tail : List Int) : List Int :=
  ScM8N.casesOn
    (scM8NRun4096 (ScM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0))
    fun zRem d0 d1 d2 d3 d4 d5 d6 d7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
      scDotSlow d0 zRem (Int.subNatNat p0 n0) ::
      scDotSlow d1 zRem (Int.subNatNat p1 n1) ::
      scDotSlow d2 zRem (Int.subNatNat p2 n2) ::
      scDotSlow d3 zRem (Int.subNatNat p3 n3) ::
      scDotSlow d4 zRem (Int.subNatNat p4 n4) ::
      scDotSlow d5 zRem (Int.subNatNat p5 n5) ::
      scDotSlow d6 zRem (Int.subNatNat p6 n6) ::
      scDotSlow d7 zRem (Int.subNatNat p7 n7) :: tail

private def scProjColsBlock8 (z : List Int) (cols : List (List Int))
    (cont : List (List Int) → List Int) : List Int :=
  List.casesOn cols [] fun c0 r1 =>
  List.casesOn r1 (scSlowProj z cols) fun c1 r2 =>
  List.casesOn r2 (scSlowProj z cols) fun c2 r3 =>
  List.casesOn r3 (scSlowProj z cols) fun c3 r4 =>
  List.casesOn r4 (scSlowProj z cols) fun c4 r5 =>
  List.casesOn r5 (scSlowProj z cols) fun c5 r6 =>
  List.casesOn r6 (scSlowProj z cols) fun c6 r7 =>
  List.casesOn r7 (scSlowProj z cols) fun c7 r8 =>
    evalSc8Cols z c0 c1 c2 c3 c4 c5 c6 c7 (cont r8)

/-- Pure-`Nat` 8-column-block subspace projector `Qᵀ z₂` handling up to `k = 64` in zero-`brecOn`
    CPS passes (`4` passes for `k = 32`), with exact `scSlowProj` tail fallback for `k > 64`. -/
private def scProjCols (cols : List (List Int)) (z : List Int) : List Int :=
  forceShortVec (
    scProjColsBlock8 z cols fun r8 =>
    scProjColsBlock8 z r8 fun r16 =>
    scProjColsBlock8 z r16 fun r24 =>
    scProjColsBlock8 z r24 fun r32 =>
    scProjColsBlock8 z r32 fun r40 =>
    scProjColsBlock8 z r40 fun r48 =>
    scProjColsBlock8 z r48 fun r56 =>
    scProjColsBlock8 z r56 fun r64 =>
      scSlowProj z r64)

/-- Zero-`brecOn` unrolled 8-element dot-product block for short subspace vectors (`k = 32`). -/
private def scDotBlock8 (xs ys : List Int) (acc : Int)
    (cont : List Int → List Int → Int → Int) : Int :=
  List.casesOn xs acc fun x0 xs1 =>
  List.casesOn ys acc fun y0 ys1 =>
  List.casesOn xs1 (Int.add acc (Int.mul x0 y0)) fun x1 xs2 =>
  List.casesOn ys1 (Int.add acc (Int.mul x0 y0)) fun y1 ys2 =>
  List.casesOn xs2 (Int.add (Int.add acc (Int.mul x0 y0)) (Int.mul x1 y1)) fun x2 xs3 =>
  List.casesOn ys2 (Int.add (Int.add acc (Int.mul x0 y0)) (Int.mul x1 y1)) fun y2 ys3 =>
  List.casesOn xs3
    (Int.add (Int.add (Int.add acc (Int.mul x0 y0)) (Int.mul x1 y1)) (Int.mul x2 y2))
    fun x3 xs4 =>
  List.casesOn ys3
    (Int.add (Int.add (Int.add acc (Int.mul x0 y0)) (Int.mul x1 y1)) (Int.mul x2 y2))
    fun y3 ys4 =>
  let a4 := Int.add (Int.add (Int.add (Int.add acc (Int.mul x0 y0)) (Int.mul x1 y1)) (Int.mul x2 y2)) (Int.mul x3 y3)
  List.casesOn xs4 a4 fun x4 xs5 =>
  List.casesOn ys4 a4 fun y4 ys5 =>
  let a5 := Int.add a4 (Int.mul x4 y4)
  List.casesOn xs5 a5 fun x5 xs6 =>
  List.casesOn ys5 a5 fun y5 ys6 =>
  let a6 := Int.add a5 (Int.mul x5 y5)
  List.casesOn xs6 a6 fun x6 xs7 =>
  List.casesOn ys6 a6 fun y6 ys7 =>
  let a7 := Int.add a6 (Int.mul x6 y6)
  List.casesOn xs7 a7 fun x7 xs8 =>
  List.casesOn ys7 a7 fun y7 ys8 =>
  strictInt (Int.add a7 (Int.mul x7 y7)) fun a8 =>
    cont xs8 ys8 a8

private def scShortDot (xs ys : List Int) : Int :=
  scDotBlock8 xs ys 0 fun xs8 ys8 a8 =>
  scDotBlock8 xs8 ys8 a8 fun xs16 ys16 a16 =>
  scDotBlock8 xs16 ys16 a16 fun xs24 ys24 a24 =>
  scDotBlock8 xs24 ys24 a24 fun xs32 ys32 a32 =>
  scDotBlock8 xs32 ys32 a32 fun xs40 ys40 a40 =>
  scDotBlock8 xs40 ys40 a40 fun xs48 ys48 a48 =>
    scDotSlow xs48 ys48 a48

private def scShortNormSq (xs : List Int) : Int :=
  List.casesOn xs 0 fun x0 xs1 =>
  List.casesOn xs1 (Int.mul x0 x0) fun x1 xs2 =>
  List.casesOn xs2 (Int.add (Int.mul x0 x0) (Int.mul x1 x1)) fun _ _ =>
    listNormSq xs

private def scRank1ResSqSlow (sMah g0 : Int) (hs ws : List Int) (acc : Int) : Int :=
  match hs with
  | [] => acc
  | h0 :: hs' =>
    match ws with
    | [] => acc
    | w0 :: ws' =>
      let r := Int.sub (Int.mul sMah h0) (Int.mul w0 g0)
      scRank1ResSqSlow sMah g0 hs' ws' (Int.add acc (Int.mul r r))
termination_by structural hs

private def scRank1ResSqBlock8 (sMah g0 : Int) (hs ws : List Int) (acc : Int)
    (cont : List Int → List Int → Int → Int) : Int :=
  List.casesOn hs acc fun h0 hs1 =>
  List.casesOn ws acc fun w0 ws1 =>
  let r0 := Int.sub (Int.mul sMah h0) (Int.mul w0 g0)
  let a1 := Int.add acc (Int.mul r0 r0)
  List.casesOn hs1 a1 fun h1 hs2 =>
  List.casesOn ws1 a1 fun w1 ws2 =>
  let r1 := Int.sub (Int.mul sMah h1) (Int.mul w1 g0)
  let a2 := Int.add a1 (Int.mul r1 r1)
  List.casesOn hs2 a2 fun h2 hs3 =>
  List.casesOn ws2 a2 fun w2 ws3 =>
  let r2 := Int.sub (Int.mul sMah h2) (Int.mul w2 g0)
  let a3 := Int.add a2 (Int.mul r2 r2)
  List.casesOn hs3 a3 fun h3 hs4 =>
  List.casesOn ws3 a3 fun w3 ws4 =>
  let r3 := Int.sub (Int.mul sMah h3) (Int.mul w3 g0)
  let a4 := Int.add a3 (Int.mul r3 r3)
  List.casesOn hs4 a4 fun h4 hs5 =>
  List.casesOn ws4 a4 fun w4 ws5 =>
  let r4 := Int.sub (Int.mul sMah h4) (Int.mul w4 g0)
  let a5 := Int.add a4 (Int.mul r4 r4)
  List.casesOn hs5 a5 fun h5 hs6 =>
  List.casesOn ws5 a5 fun w5 ws6 =>
  let r5 := Int.sub (Int.mul sMah h5) (Int.mul w5 g0)
  let a6 := Int.add a5 (Int.mul r5 r5)
  List.casesOn hs6 a6 fun h6 hs7 =>
  List.casesOn ws6 a6 fun w6 ws7 =>
  let r6 := Int.sub (Int.mul sMah h6) (Int.mul w6 g0)
  let a7 := Int.add a6 (Int.mul r6 r6)
  List.casesOn hs7 a7 fun h7 hs8 =>
  List.casesOn ws7 a7 fun w7 ws8 =>
  let r7 := Int.sub (Int.mul sMah h7) (Int.mul w7 g0)
  strictInt (Int.add a7 (Int.mul r7 r7)) fun a8 =>
    cont hs8 ws8 a8

private def scRank1ResSqFast (sMah g0 : Int) (hs ws : List Int) : Int :=
  scRank1ResSqBlock8 sMah g0 hs ws 0 fun hs8 ws8 a8 =>
  scRank1ResSqBlock8 sMah g0 hs8 ws8 a8 fun hs16 ws16 a16 =>
  scRank1ResSqBlock8 sMah g0 hs16 ws16 a16 fun hs24 ws24 a24 =>
  scRank1ResSqBlock8 sMah g0 hs24 ws24 a24 fun hs32 ws32 a32 =>
  scRank1ResSqBlock8 sMah g0 hs32 ws32 a32 fun hs40 ws40 a40 =>
  scRank1ResSqBlock8 sMah g0 hs40 ws40 a40 fun hs48 ws48 a48 =>
    scRank1ResSqSlow sMah g0 hs48 ws48 a48

/-- Fused zero-allocation `‖sMah · h - Wᵀ g‖₂²` kernel for rank-1 per-facet whiteners (`r_f = 1`),
    with exact `listNormSq (fastDualDecompResidual ...)` fallback for arbitrary `r_f ≠ 1`. -/
private def scDualResidualNormSq
    (sMah : Int) (wRows : List (List Int)) (h g : List Int) : Int :=
  List.casesOn wRows (listNormSq (fastDualDecompResidual sMah wRows h g)) fun w0 wRest =>
  List.casesOn wRest
    (List.casesOn g (listNormSq (fastDualDecompResidual sMah wRows h g)) fun g0 gRest =>
     List.casesOn gRest
       (scRank1ResSqFast sMah g0 h w0)
       (fun _ _ => listNormSq (fastDualDecompResidual sMah wRows h g)))
    (fun _ _ => listNormSq (fastDualDecompResidual sMah wRows h g))

/-- Zero-axiom (`[]`) single-facet active/dead check given pre-projected `u₂ = Qᵀ z₂`. -/
def fastSparseFacetGivenU2
    (isActive : Bool) (u2 : List Int) (wRows : List (List Int)) (h g : List Int)
    (sMah tauj epsActSq epsDeadSq epsIsoSq : Int) : Bool :=
  strictInt (scShortDot h u2) fun dotHU2 =>
  let marginSigned := if isActive then Int.sub dotHU2 tauj else Int.sub tauj dotHU2
  if ¬ (0 ≤ marginSigned) then
    false
  else
    let epsj := if isActive then epsActSq else epsDeadSq
    strictInt (Int.mul (scShortNormSq g) epsj) fun xSq =>
    strictInt (Int.mul (scDualResidualNormSq sMah wRows h g) epsIsoSq) fun ySq =>
    strictInt (Int.mul sMah marginSigned) fun mBound =>
      fastTwoTermSqrtFreeCert xSq ySq mBound

private def sparseAllEmpty
    (ws : List (List (List Int))) (hs gs : List (List Int))
    (ts eas eds : List Int) : Bool :=
  List.casesOn ws
    (List.casesOn hs
      (List.casesOn gs
        (List.casesOn ts
          (List.casesOn eas
            (List.casesOn eds true (fun _ _ => false))
            (fun _ _ => false))
          (fun _ _ => false))
        (fun _ _ => false))
      (fun _ _ => false))
    (fun _ _ => false)

private def sparseSlowLoop
    (u2 : List Int) (sMah epsIsoSq : Int)
    (ms : List Bool) :
    List (List (List Int)) → List (List Int) → List (List Int) →
    List Int → List Int → List Int → Bool :=
  match ms with
  | [] => fun ws hs gs ts eas eds => sparseAllEmpty ws hs gs ts eas eds
  | m0 :: ms' => fun ws hs gs ts eas eds =>
    List.casesOn ws false fun w0 ws' =>
    List.casesOn hs false fun h0 hs' =>
    List.casesOn gs false fun g0 gs' =>
    List.casesOn ts false fun t0 ts' =>
    List.casesOn eas false fun ea0 eas' =>
    List.casesOn eds false fun ed0 eds' =>
      fastSparseFacetGivenU2 m0 u2 w0 h0 g0 sMah t0 ea0 ed0 epsIsoSq &&
        sparseSlowLoop u2 sMah epsIsoSq ms' ws' hs' gs' ts' eas' eds'
termination_by structural ms

private inductive SparseLoopState where
  | mk (ok : Bool)
       (ms : List Bool)
       (ws : List (List (List Int)))
       (hs gs : List (List Int))
       (ts eas eds : List Int)

private def sparseFailState : SparseLoopState :=
  SparseLoopState.mk false [] [] [] [] [] [] []

private def sparseStep1 (u2 : List Int) (sMah epsIsoSq : Int) (st : SparseLoopState) :
    SparseLoopState :=
  SparseLoopState.casesOn st fun ok ms ws hs gs ts eas eds =>
    Bool.casesOn ok sparseFailState
      (List.casesOn ms (SparseLoopState.mk true [] ws hs gs ts eas eds) fun m0 ms' =>
       List.casesOn ws sparseFailState fun w0 ws' =>
       List.casesOn hs sparseFailState fun h0 hs' =>
       List.casesOn gs sparseFailState fun g0 gs' =>
       List.casesOn ts sparseFailState fun t0 ts' =>
       List.casesOn eas sparseFailState fun ea0 eas' =>
       List.casesOn eds sparseFailState fun ed0 eds' =>
         Bool.casesOn
           (fastSparseFacetGivenU2 m0 u2 w0 h0 g0 sMah t0 ea0 ed0 epsIsoSq)
           sparseFailState
           (SparseLoopState.mk true ms' ws' hs' gs' ts' eas' eds'))

private def chainSparse (f g : SparseLoopState → SparseLoopState) (st : SparseLoopState) :
    SparseLoopState :=
  SparseLoopState.casesOn st fun ok ms ws hs gs ts eas eds =>
    Bool.casesOn ok sparseFailState
      (List.casesOn ms (SparseLoopState.mk true [] ws hs gs ts eas eds) fun m0 ms' =>
        SparseLoopState.casesOn (f (SparseLoopState.mk true (m0 :: ms') ws hs gs ts eas eds))
          fun okMid msMid wsMid hsMid gsMid tsMid easMid edsMid =>
            Bool.casesOn okMid sparseFailState
              (List.casesOn msMid
                (SparseLoopState.mk true [] wsMid hsMid gsMid tsMid easMid edsMid)
                fun m1 msMid' =>
                  g (SparseLoopState.mk true (m1 :: msMid') wsMid hsMid gsMid tsMid easMid edsMid)))

private def sparseRun2 (u2 : List Int) (sMah epsIsoSq : Int) (st : SparseLoopState) : SparseLoopState :=
  chainSparse (sparseStep1 u2 sMah epsIsoSq) (sparseStep1 u2 sMah epsIsoSq) st
private def sparseRun4 (u2 : List Int) (sMah epsIsoSq : Int) (st : SparseLoopState) : SparseLoopState :=
  chainSparse (sparseRun2 u2 sMah epsIsoSq) (sparseRun2 u2 sMah epsIsoSq) st
private def sparseRun8 (u2 : List Int) (sMah epsIsoSq : Int) (st : SparseLoopState) : SparseLoopState :=
  chainSparse (sparseRun4 u2 sMah epsIsoSq) (sparseRun4 u2 sMah epsIsoSq) st
private def sparseRun16 (u2 : List Int) (sMah epsIsoSq : Int) (st : SparseLoopState) : SparseLoopState :=
  chainSparse (sparseRun8 u2 sMah epsIsoSq) (sparseRun8 u2 sMah epsIsoSq) st
private def sparseRun32 (u2 : List Int) (sMah epsIsoSq : Int) (st : SparseLoopState) : SparseLoopState :=
  chainSparse (sparseRun16 u2 sMah epsIsoSq) (sparseRun16 u2 sMah epsIsoSq) st
private def sparseRun64 (u2 : List Int) (sMah epsIsoSq : Int) (st : SparseLoopState) : SparseLoopState :=
  chainSparse (sparseRun32 u2 sMah epsIsoSq) (sparseRun32 u2 sMah epsIsoSq) st
private def sparseRun128 (u2 : List Int) (sMah epsIsoSq : Int) (st : SparseLoopState) : SparseLoopState :=
  chainSparse (sparseRun64 u2 sMah epsIsoSq) (sparseRun64 u2 sMah epsIsoSq) st
private def sparseRun256 (u2 : List Int) (sMah epsIsoSq : Int) (st : SparseLoopState) : SparseLoopState :=
  chainSparse (sparseRun128 u2 sMah epsIsoSq) (sparseRun128 u2 sMah epsIsoSq) st
private def sparseRun512 (u2 : List Int) (sMah epsIsoSq : Int) (st : SparseLoopState) : SparseLoopState :=
  chainSparse (sparseRun256 u2 sMah epsIsoSq) (sparseRun256 u2 sMah epsIsoSq) st
private def sparseRun1024 (u2 : List Int) (sMah epsIsoSq : Int) (st : SparseLoopState) : SparseLoopState :=
  chainSparse (sparseRun512 u2 sMah epsIsoSq) (sparseRun512 u2 sMah epsIsoSq) st

/-- Zero-axiom (`[]`) bounded-depth `FastEval` Active-Support Sparse SAE Cone evaluator over an
    ambient `z2 : List Int` (returns `false` on `sMah ≤ 0` or any facet-list length
    mismatch). -/
def fastSparseActiveConeCert
    (activeMaskList : List Bool)
    (qCols : List (List Int))
    (wFacets : List (List (List Int)))
    (hRows gFacets : List (List Int))
    (sMah : Int)
    (tauList epsActiveMahSqList epsDeadMahSqList : List Int)
    (epsIsoSq : Int)
    (z2 : List Int) : Bool :=
  if ¬ (0 < sMah) then
    false
  else
    withStrictScVec (scProjCols qCols z2) fun u2 =>
      SparseLoopState.casesOn
        (sparseRun1024 u2 sMah epsIsoSq
          (SparseLoopState.mk true activeMaskList wFacets hRows gFacets
            tauList epsActiveMahSqList epsDeadMahSqList))
        fun ok ms ws hs gs ts eas eds =>
          Bool.casesOn ok false
            (sparseSlowLoop u2 sMah epsIsoSq ms ws hs gs ts eas eds)

/-- Zero-axiom (`[]`) active/dead per-facet whitened residual verifier on `(z1, z2)` computing
    `Δu = Pᵀ z₁ - Qᵀ z₂` strictly once via `scProjCols`. -/
private def fastSparseWhitenedSlow
    (delta : List Int)
    (ms : List Bool) :
    List (List (List Int)) → List Int → List Int → Bool :=
  match ms with
  | [] => fun ws eas eds =>
    List.casesOn ws
      (List.casesOn eas
        (List.casesOn eds true (fun _ _ => false))
        (fun _ _ => false))
      (fun _ _ => false)
  | m0 :: ms' => fun ws eas eds =>
    List.casesOn ws false fun w0 ws' =>
    List.casesOn eas false fun ea0 eas' =>
    List.casesOn eds false fun ed0 eds' =>
      let epsj := if m0 then ea0 else ed0
      decide (listNormSq (rowMatVec w0 delta) ≤ epsj) &&
        fastSparseWhitenedSlow delta ms' ws' eas' eds'
termination_by structural ms

def fastSparsePerFacetWhitenedCheck
    (activeMaskList : List Bool)
    (wFacets : List (List (List Int)))
    (pCols qCols : List (List Int))
    (epsActiveMahSqList epsDeadMahSqList : List Int)
    (z1 z2 : List Int) : Bool :=
  withStrictScVec (scProjCols pCols z1) fun u1 =>
  withStrictScVec (scProjCols qCols z2) fun u2 =>
  withStrictScVec (listSub u1 u2) fun delta =>
    fastSparseWhitenedSlow delta activeMaskList wFacets epsActiveMahSqList epsDeadMahSqList

/-! ## 4. Reflection & Soundness Proofs for `fastSparseActiveConeCert` -/

private theorem strictNatSc_eq {α : Type} (v : Nat) (k : Nat → α) :
    strictNatSc v k = k v := by
  cases v <;> rfl

private theorem strictInt_eq_sc {α : Type} (v : Int) (k : Int → α) :
    strictInt v k = k v := by
  cases v with
  | ofNat n => cases n <;> rfl
  | negSucc n => cases n <;> rfl

private theorem withStrictScVec_eq {α : Type} (xs : List Int) (k : List Int → α) :
    withStrictScVec xs k = k xs := by
  unfold withStrictScVec
  dsimp only
  rw [forceShortVec_eq]
  cases xs <;> rfl

private theorem subNatNat_eq_sub_sc (p n : Nat) :
    Int.subNatNat p n = (p : Int) - (n : Int) := by
  unfold Int.subNatNat
  generalize hd : n - p = d
  cases d with
  | zero =>
    dsimp only
    change ((p - n : Nat) : Int) = (p : Int) - (n : Int)
    omega
  | succ m =>
    dsimp only
    change Int.negSucc m = (p : Int) - (n : Int)
    omega

private theorem scDotSlow_add (xs ys : List Int) (acc : Int) :
    scDotSlow xs ys acc = acc + scDotSlow xs ys 0 := by
  induction xs generalizing ys acc with
  | nil =>
    unfold scDotSlow
    exact (Int.add_zero acc).symm
  | cons x xs' ih =>
    cases ys with
    | nil =>
      unfold scDotSlow
      exact (Int.add_zero acc).symm
    | cons y ys' =>
      change scDotSlow xs' ys' (acc + x * y) = acc + scDotSlow xs' ys' (0 + x * y)
      rw [ih ys' (acc + x * y), ih ys' (0 + x * y)]
      omega

private theorem scDotSlow_eq_dot {d : Nat} (xs ys : List Int)
    (hxs : xs.length = d) (hys : ys.length = d) :
    scDotSlow xs ys 0 = dot (vecOfList d xs) (vecOfList d ys) := by
  induction d generalizing xs ys with
  | zero =>
    cases xs with
    | nil => rfl
    | cons _ _ => nomatch hxs
  | succ n ih =>
    cases xs with
    | nil => nomatch hxs
    | cons x xs' =>
      cases ys with
      | nil => nomatch hys
      | cons y ys' =>
        change scDotSlow xs' ys' (0 + x * y) = x * y + dot (vecOfList n xs') (vecOfList n ys')
        rw [scDotSlow_add, Int.zero_add, ih xs' ys' (Nat.succ.inj hxs) (Nat.succ.inj hys)]

private def scM8NEval (tail : List Int) (st : ScM8N) : List Int :=
  ScM8N.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
    scDotSlow c0 z (Int.subNatNat p0 n0) ::
    scDotSlow c1 z (Int.subNatNat p1 n1) ::
    scDotSlow c2 z (Int.subNatNat p2 n2) ::
    scDotSlow c3 z (Int.subNatNat p3 n3) ::
    scDotSlow c4 z (Int.subNatNat p4 n4) ::
    scDotSlow c5 z (Int.subNatNat p5 n5) ::
    scDotSlow c6 z (Int.subNatNat p6 n6) ::
    scDotSlow c7 z (Int.subNatNat p7 n7) :: tail

private theorem mkStrictScM8N_eq (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat) :
    mkStrictScM8N z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =
      ScM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 := by
  unfold mkStrictScM8N
  simp only [strictNatSc_eq]

private theorem stepPosScM8_spec {R : ScM8N → Prop} (az : Nat) (q : Int) (p n : Nat)
    (k : Nat → Nat → ScM8N)
    (hk : ∀ p' n',
      Int.subNatNat p' n' = Int.add (Int.subNatNat p n) (Int.mul q (Int.ofNat az)) →
      R (k p' n')) :
    R (stepPosScM8 az q p n k) := by
  cases q with
  | ofNat aq =>
    unfold stepPosScM8; dsimp only; apply hk
    rw [subNatNat_eq_sub_sc, subNatNat_eq_sub_sc]
    change ((p + az * aq : Nat) : Int) - (n : Int) = (p : Int) - (n : Int) + (aq : Int) * (az : Int)
    rw [Int.natCast_add, Int.natCast_mul, Int.mul_comm (az : Int) (aq : Int)]
    omega
  | negSucc aq =>
    unfold stepPosScM8; dsimp only; apply hk
    rw [subNatNat_eq_sub_sc, subNatNat_eq_sub_sc]
    have hq : Int.mul (Int.negSucc aq) (Int.ofNat az) = -(((aq + 1 : Nat) : Int) * (az : Int)) := by
      change (-(((aq + 1 : Nat) : Int))) * (az : Int) = _
      exact Int.neg_mul ((aq + 1 : Nat) : Int) (az : Int)
    rw [hq]
    change (p : Int) - ((n + az * (aq + 1) : Nat) : Int) =
      (p : Int) - (n : Int) + -(((aq + 1 : Nat) : Int) * (az : Int))
    rw [Int.natCast_add, Int.natCast_mul, Int.mul_comm (az : Int) ((aq + 1 : Nat) : Int)]
    omega

private theorem stepNegScM8_spec {R : ScM8N → Prop} (az : Nat) (q : Int) (p n : Nat)
    (k : Nat → Nat → ScM8N)
    (hk : ∀ p' n',
      Int.subNatNat p' n' = Int.add (Int.subNatNat p n) (Int.mul q (Int.negSucc az)) →
      R (k p' n')) :
    R (stepNegScM8 (Nat.succ az) q p n k) := by
  cases q with
  | ofNat aq =>
    unfold stepNegScM8; dsimp only; apply hk
    rw [subNatNat_eq_sub_sc, subNatNat_eq_sub_sc]
    have hq : Int.mul (Int.ofNat aq) (Int.negSucc az) = -((aq : Int) * ((az + 1 : Nat) : Int)) := by
      change (aq : Int) * (-(((az + 1 : Nat) : Int))) = _
      exact Int.mul_neg (aq : Int) ((az + 1 : Nat) : Int)
    rw [hq]
    change (p : Int) - ((n + (az + 1) * aq : Nat) : Int) =
      (p : Int) - (n : Int) + -((aq : Int) * ((az + 1 : Nat) : Int))
    rw [Int.natCast_add, Int.natCast_mul, Int.mul_comm ((az + 1 : Nat) : Int) (aq : Int)]
    omega
  | negSucc aq =>
    unfold stepNegScM8; dsimp only; apply hk
    rw [subNatNat_eq_sub_sc, subNatNat_eq_sub_sc]
    have hq : Int.mul (Int.negSucc aq) (Int.negSucc az) =
        ((aq + 1 : Nat) : Int) * ((az + 1 : Nat) : Int) := by
      change (-(((aq + 1 : Nat) : Int))) * (-(((az + 1 : Nat) : Int))) = _
      exact Int.neg_mul_neg ((aq + 1 : Nat) : Int) ((az + 1 : Nat) : Int)
    rw [hq]
    change ((p + (az + 1) * (aq + 1) : Nat) : Int) - (n : Int) =
      (p : Int) - (n : Int) + ((aq + 1 : Nat) : Int) * ((az + 1 : Nat) : Int)
    rw [Int.natCast_add, Int.natCast_mul,
        Int.mul_comm ((az + 1 : Nat) : Int) ((aq + 1 : Nat) : Int)]
    omega

private theorem scM8NStep1Raw_eval (tail : List Int) (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → ScM8N)
    (hk : ∀ z' c0' c1' c2' c3' c4' c5' c6' c7'
            p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7',
      scM8NEval tail (k z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7') =
        scM8NEval tail (ScM8N.mk z' c0' c1' c2' c3' c4' c5' c6' c7'
          p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7')) :
    scM8NEval tail (scM8NStep1Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 k) =
      scM8NEval tail (ScM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7) := by
  cases z with
  | nil => unfold scM8NStep1Raw; dsimp only; rw [mkStrictScM8N_eq]
  | cons zv zn =>
    cases c0 with | nil => unfold scM8NStep1Raw; dsimp only; rw [mkStrictScM8N_eq] | cons q0 c0n =>
    cases c1 with | nil => unfold scM8NStep1Raw; dsimp only; rw [mkStrictScM8N_eq] | cons q1 c1n =>
    cases c2 with | nil => unfold scM8NStep1Raw; dsimp only; rw [mkStrictScM8N_eq] | cons q2 c2n =>
    cases c3 with | nil => unfold scM8NStep1Raw; dsimp only; rw [mkStrictScM8N_eq] | cons q3 c3n =>
    cases c4 with | nil => unfold scM8NStep1Raw; dsimp only; rw [mkStrictScM8N_eq] | cons q4 c4n =>
    cases c5 with | nil => unfold scM8NStep1Raw; dsimp only; rw [mkStrictScM8N_eq] | cons q5 c5n =>
    cases c6 with | nil => unfold scM8NStep1Raw; dsimp only; rw [mkStrictScM8N_eq] | cons q6 c6n =>
    cases c7 with | nil => unfold scM8NStep1Raw; dsimp only; rw [mkStrictScM8N_eq] | cons q7 c7n =>
    cases zv with
    | ofNat az =>
      unfold scM8NStep1Raw; dsimp only
      let R (st : ScM8N) : Prop :=
        scM8NEval tail st =
          scM8NEval tail (ScM8N.mk (Int.ofNat az :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n)
            (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n)
            p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
      change R _
      apply stepPosScM8_spec; intro p0' n0' hp0
      apply stepPosScM8_spec; intro p1' n1' hp1
      apply stepPosScM8_spec; intro p2' n2' hp2
      apply stepPosScM8_spec; intro p3' n3' hp3
      apply stepPosScM8_spec; intro p4' n4' hp4
      apply stepPosScM8_spec; intro p5' n5' hp5
      apply stepPosScM8_spec; intro p6' n6' hp6
      apply stepPosScM8_spec; intro p7' n7' hp7
      dsimp only [R]
      rw [hk]; dsimp only [scM8NEval]; rw [hp0, hp1, hp2, hp3, hp4, hp5, hp6, hp7]; rfl
    | negSucc az =>
      unfold scM8NStep1Raw; dsimp only
      let R (st : ScM8N) : Prop :=
        scM8NEval tail st =
          scM8NEval tail (ScM8N.mk (Int.negSucc az :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n)
            (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n)
            p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
      change R _
      apply stepNegScM8_spec; intro p0' n0' hp0
      apply stepNegScM8_spec; intro p1' n1' hp1
      apply stepNegScM8_spec; intro p2' n2' hp2
      apply stepNegScM8_spec; intro p3' n3' hp3
      apply stepNegScM8_spec; intro p4' n4' hp4
      apply stepNegScM8_spec; intro p5' n5' hp5
      apply stepNegScM8_spec; intro p6' n6' hp6
      apply stepNegScM8_spec; intro p7' n7' hp7
      dsimp only [R]
      rw [hk]; dsimp only [scM8NEval]; rw [hp0, hp1, hp2, hp3, hp4, hp5, hp6, hp7]; rfl

private theorem scM8NStep2Raw_eval (tail : List Int) (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → ScM8N)
    (hk : ∀ z' c0' c1' c2' c3' c4' c5' c6' c7'
            p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7',
      scM8NEval tail (k z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7') =
        scM8NEval tail (ScM8N.mk z' c0' c1' c2' c3' c4' c5' c6' c7'
          p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7')) :
    scM8NEval tail (scM8NStep2Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 k) =
      scM8NEval tail (ScM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7) :=
  scM8NStep1Raw_eval tail z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 _
    fun z' c0' c1' c2' c3' c4' c5' c6' c7' p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7' =>
      scM8NStep1Raw_eval tail z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7' k hk

private theorem scM8NStep4Raw_eval (tail : List Int) (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → ScM8N)
    (hk : ∀ z' c0' c1' c2' c3' c4' c5' c6' c7'
            p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7',
      scM8NEval tail (k z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7') =
        scM8NEval tail (ScM8N.mk z' c0' c1' c2' c3' c4' c5' c6' c7'
          p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7')) :
    scM8NEval tail (scM8NStep4Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 k) =
      scM8NEval tail (ScM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7) :=
  scM8NStep2Raw_eval tail z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 _
    fun z' c0' c1' c2' c3' c4' c5' c6' c7' p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7' =>
      scM8NStep2Raw_eval tail z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7' k hk

private theorem scM8NStep8_eval (tail : List Int) (st : ScM8N) :
    scM8NEval tail (scM8NStep8 st) = scM8NEval tail st := by
  cases st with
  | mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
    exact scM8NStep4Raw_eval tail z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 _
      fun z' c0' c1' c2' c3' c4' c5' c6' c7' p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7' =>
        scM8NStep4Raw_eval tail z' c0' c1' c2' c3' c4' c5' c6' c7'
          p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7' mkStrictScM8N
          fun z'' c0'' c1'' c2'' c3'' c4'' c5'' c6'' c7''
              p0'' n0'' p1'' n1'' p2'' n2'' p3'' n3'' p4'' n4'' p5'' n5'' p6'' n6'' p7'' n7'' => by
            rw [mkStrictScM8N_eq]

private theorem chainScM8N_eval (tail : List Int) (f g : ScM8N → ScM8N)
    (hf : ∀ s, scM8NEval tail (f s) = scM8NEval tail s)
    (hg : ∀ s, scM8NEval tail (g s) = scM8NEval tail s)
    (st : ScM8N) :
    scM8NEval tail (chainScM8N f g st) = scM8NEval tail st := by
  cases st with
  | mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
    cases z with
    | nil => rfl
    | cons zv zn =>
      unfold chainScM8N; dsimp only
      have hf1 := hf (ScM8N.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
      cases hfm : f (ScM8N.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7) with
      | mk zm d0 d1 d2 d3 d4 d5 d6 d7 q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7 =>
        rw [hfm] at hf1
        dsimp only at hf1 ⊢
        cases zm with
        | nil => exact hf1
        | cons zv2 zmn =>
          dsimp only
          cases d0 with
          | nil => exact hf1
          | cons x0 d0n =>
            dsimp only
            exact Eq.trans
              (hg (ScM8N.mk (zv2 :: zmn) (x0 :: d0n) d1 d2 d3 d4 d5 d6 d7 q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7))
              hf1

private theorem evalSc8Cols_eq (z c0 c1 c2 c3 c4 c5 c6 c7 tail : List Int) :
    evalSc8Cols z c0 c1 c2 c3 c4 c5 c6 c7 tail =
      scDotSlow c0 z 0 :: scDotSlow c1 z 0 :: scDotSlow c2 z 0 :: scDotSlow c3 z 0 ::
      scDotSlow c4 z 0 :: scDotSlow c5 z 0 :: scDotSlow c6 z 0 :: scDotSlow c7 z 0 :: tail := by
  have h8 := scM8NStep8_eval tail
  have h16 := chainScM8N_eval tail scM8NStep8 scM8NStep8 h8 h8
  have h32 := chainScM8N_eval tail scM8NRun16 scM8NRun16 h16 h16
  have h64 := chainScM8N_eval tail scM8NRun32 scM8NRun32 h32 h32
  have h128 := chainScM8N_eval tail scM8NRun64 scM8NRun64 h64 h64
  have h256 := chainScM8N_eval tail scM8NRun128 scM8NRun128 h128 h128
  have h512 := chainScM8N_eval tail scM8NRun256 scM8NRun256 h256 h256
  have h1024 := chainScM8N_eval tail scM8NRun512 scM8NRun512 h512 h512
  have h2048 := chainScM8N_eval tail scM8NRun1024 scM8NRun1024 h1024 h1024
  have h4096 := chainScM8N_eval tail scM8NRun2048 scM8NRun2048 h2048 h2048
  have hRun := h4096 (ScM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0)
  change
    scM8NEval tail
      (scM8NRun4096 (ScM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0)) =
      scM8NEval tail (ScM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0) at hRun
  unfold evalSc8Cols
  cases hr : scM8NRun4096 (ScM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0) with
  | mk zRem d0 d1 d2 d3 d4 d5 d6 d7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
    rw [hr] at hRun
    dsimp only [scM8NEval] at hRun ⊢
    exact hRun

private theorem scProjColsBlock8_eq (z : List Int) (cols : List (List Int))
    (cont : List (List Int) → List Int)
    (hCont : ∀ r, cont r = scSlowProj z r) :
    scProjColsBlock8 z cols cont = scSlowProj z cols := by
  unfold scProjColsBlock8
  cases cols with | nil => rfl | cons c0 r1 =>
  cases r1 with | nil => rfl | cons c1 r2 =>
  cases r2 with | nil => rfl | cons c2 r3 =>
  cases r3 with | nil => rfl | cons c3 r4 =>
  cases r4 with | nil => rfl | cons c4 r5 =>
  cases r5 with | nil => rfl | cons c5 r6 =>
  cases r6 with | nil => rfl | cons c6 r7 =>
  cases r7 with | nil => rfl | cons c7 r8 =>
  dsimp only
  rw [evalSc8Cols_eq, hCont r8]
  rfl

private theorem scProjCols_eq_scSlowProj (cols : List (List Int)) (z : List Int) :
    scProjCols cols z = scSlowProj z cols := by
  unfold scProjCols
  rw [forceShortVec_eq]
  apply scProjColsBlock8_eq; intro r8
  apply scProjColsBlock8_eq; intro r16
  apply scProjColsBlock8_eq; intro r24
  apply scProjColsBlock8_eq; intro r32
  apply scProjColsBlock8_eq; intro r40
  apply scProjColsBlock8_eq; intro r48
  apply scProjColsBlock8_eq; intro r56
  apply scProjColsBlock8_eq; intro r64
  rfl

private theorem scSlowProj_length (z : List Int) (cols : List (List Int)) :
    (scSlowProj z cols).length = cols.length := by
  induction cols with
  | nil => rfl
  | cons _ cs ih =>
    unfold scSlowProj
    exact congrArg Nat.succ ih

private theorem scSlowProj_eq_matVec_transpose {d k : Nat}
    (cols : List (List Int)) (z : List Int)
    (hColsLen : cols.length = k)
    (hColD : ∀ col ∈ cols, col.length = d)
    (hz : z.length = d) :
    vecOfList k (scSlowProj z cols) =
      matVec (transpose (matOfCols d k cols)) (vecOfList d z) := by
  induction k generalizing cols with
  | zero =>
    funext i
    exact absurd i.isLt (Nat.not_lt_zero i.val)
  | succ n ih =>
    cases cols with
    | nil => nomatch hColsLen
    | cons c cs =>
      have hc : c.length = d := hColD c (List.Mem.head cs)
      have hTail :=
        ih cs (Nat.succ.inj hColsLen) (fun c' hc' => hColD c' (List.Mem.tail c hc'))
      funext ⟨idx, isLt⟩
      cases idx with
      | zero =>
        change scDotSlow c z 0 = dot (vecOfList d c) (vecOfList d z)
        exact scDotSlow_eq_dot c z hc hz
      | succ j =>
        exact congrFun hTail ⟨j, Nat.lt_of_succ_lt_succ isLt⟩

private theorem scDotBlock8_eq (xs ys : List Int) (acc : Int)
    (cont : List Int → List Int → Int → Int)
    (hCont : ∀ xr yr ar, cont xr yr ar = scDotSlow xr yr ar) :
    scDotBlock8 xs ys acc cont = scDotSlow xs ys acc := by
  unfold scDotBlock8
  cases xs with | nil => rfl | cons x0 xs1 =>
  cases ys with | nil => rfl | cons y0 ys1 =>
  cases xs1 with | nil => rfl | cons x1 xs2 =>
  cases ys1 with | nil => rfl | cons y1 ys2 =>
  cases xs2 with | nil => rfl | cons x2 xs3 =>
  cases ys2 with | nil => rfl | cons y2 ys3 =>
  cases xs3 with | nil => rfl | cons x3 xs4 =>
  cases ys3 with | nil => rfl | cons y3 ys4 =>
  cases xs4 with | nil => rfl | cons x4 xs5 =>
  cases ys4 with | nil => rfl | cons y4 ys5 =>
  cases xs5 with | nil => rfl | cons x5 xs6 =>
  cases ys5 with | nil => rfl | cons y5 ys6 =>
  cases xs6 with | nil => rfl | cons x6 xs7 =>
  cases ys6 with | nil => rfl | cons y6 ys7 =>
  cases xs7 with | nil => rfl | cons x7 xs8 =>
  cases ys7 with | nil => rfl | cons y7 ys8 =>
  dsimp only
  rw [strictInt_eq_sc, hCont]
  rfl

private theorem scShortDot_eq_dot {k : Nat} (xs ys : List Int)
    (hxs : xs.length = k) (hys : ys.length = k) :
    scShortDot xs ys = dot (vecOfList k xs) (vecOfList k ys) := by
  have hSlow : scShortDot xs ys = scDotSlow xs ys 0 := by
    unfold scShortDot
    apply scDotBlock8_eq; intro xs8 ys8 a8
    apply scDotBlock8_eq; intro xs16 ys16 a16
    apply scDotBlock8_eq; intro xs24 ys24 a24
    apply scDotBlock8_eq; intro xs32 ys32 a32
    apply scDotBlock8_eq; intro xs40 ys40 a40
    apply scDotBlock8_eq; intro xs48 ys48 a48
    rfl
  rw [hSlow]
  exact scDotSlow_eq_dot xs ys hxs hys

private theorem scShortNormSq_eq_normSq {r : Nat} (xs : List Int) (hxs : xs.length = r) :
    scShortNormSq xs = normSq (vecOfList r xs) := by
  cases xs with
  | nil =>
    cases hxs
    rfl
  | cons x0 xs1 =>
    cases xs1 with
    | nil =>
      cases hxs
      change x0 * x0 = x0 * x0 + 0
      omega
    | cons x1 xs2 =>
      cases xs2 with
      | nil =>
        cases hxs
        change x0 * x0 + x1 * x1 = x0 * x0 + (x1 * x1 + 0)
        omega
      | cons x2 xs3 =>
        unfold scShortNormSq
        dsimp only
        exact listNormSq_eq_normSq (x0 :: x1 :: x2 :: xs3) hxs

private theorem scRank1ResSqSlow_add (sMah g0 : Int) (hs ws : List Int) (acc : Int) :
    scRank1ResSqSlow sMah g0 hs ws acc = acc + scRank1ResSqSlow sMah g0 hs ws 0 := by
  induction hs generalizing ws acc with
  | nil =>
    unfold scRank1ResSqSlow
    exact (Int.add_zero acc).symm
  | cons h0 hs' ih =>
    cases ws with
    | nil =>
      unfold scRank1ResSqSlow
      exact (Int.add_zero acc).symm
    | cons w0 ws' =>
      let r := sMah * h0 - w0 * g0
      change scRank1ResSqSlow sMah g0 hs' ws' (acc + r * r) =
        acc + scRank1ResSqSlow sMah g0 hs' ws' (0 + r * r)
      rw [ih ws' (acc + r * r), ih ws' (0 + r * r)]
      omega

private theorem scRank1ResSqBlock8_eq (sMah g0 : Int) (hs ws : List Int) (acc : Int)
    (cont : List Int → List Int → Int → Int)
    (hCont : ∀ hr wr ar, cont hr wr ar = scRank1ResSqSlow sMah g0 hr wr ar) :
    scRank1ResSqBlock8 sMah g0 hs ws acc cont = scRank1ResSqSlow sMah g0 hs ws acc := by
  unfold scRank1ResSqBlock8
  cases hs with | nil => rfl | cons h0 hs1 =>
  cases ws with | nil => rfl | cons w0 ws1 =>
  cases hs1 with | nil => rfl | cons h1 hs2 =>
  cases ws1 with | nil => rfl | cons w1 ws2 =>
  cases hs2 with | nil => rfl | cons h2 hs3 =>
  cases ws2 with | nil => rfl | cons w2 ws3 =>
  cases hs3 with | nil => rfl | cons h3 hs4 =>
  cases ws3 with | nil => rfl | cons w3 ws4 =>
  cases hs4 with | nil => rfl | cons h4 hs5 =>
  cases ws4 with | nil => rfl | cons w4 ws5 =>
  cases hs5 with | nil => rfl | cons h5 hs6 =>
  cases ws5 with | nil => rfl | cons w5 ws6 =>
  cases hs6 with | nil => rfl | cons h6 hs7 =>
  cases ws6 with | nil => rfl | cons w6 ws7 =>
  cases hs7 with | nil => rfl | cons h7 hs8 =>
  cases ws7 with | nil => rfl | cons w7 ws8 =>
  dsimp only
  rw [strictInt_eq_sc, hCont]
  rfl

private theorem scRank1ResSqFast_eq_slow (sMah g0 : Int) (hs ws : List Int) :
    scRank1ResSqFast sMah g0 hs ws = scRank1ResSqSlow sMah g0 hs ws 0 := by
  unfold scRank1ResSqFast
  apply scRank1ResSqBlock8_eq; intro hs8 ws8 a8
  apply scRank1ResSqBlock8_eq; intro hs16 ws16 a16
  apply scRank1ResSqBlock8_eq; intro hs24 ws24 a24
  apply scRank1ResSqBlock8_eq; intro hs32 ws32 a32
  apply scRank1ResSqBlock8_eq; intro hs40 ws40 a40
  apply scRank1ResSqBlock8_eq; intro hs48 ws48 a48
  rfl

private theorem scRank1ResSqSlow_eq_normSq {k : Nat}
    (sMah g0 : Int) (h w0 : List Int)
    (hh : h.length = k) (hw0 : w0.length = k) :
    scRank1ResSqSlow sMah g0 h w0 0 =
      normSq (dualDecompResidual sMah (matOfRows 1 k [w0]) (vecOfList k h) (vecOfList 1 [g0])) := by
  induction k generalizing h w0 with
  | zero =>
    cases h with
    | nil => rfl
    | cons _ _ => nomatch hh
  | succ n ih =>
    cases h with
    | nil => nomatch hh
    | cons hHead hTail =>
      cases w0 with
      | nil => nomatch hw0
      | cons wHead wTail =>
        let rFast := sMah * hHead - wHead * g0
        let rCanon := sMah * hHead - (wHead * g0 + 0)
        let tailCanon :=
          normSq
            (dualDecompResidual sMah (matOfRows 1 n [wTail]) (vecOfList n hTail) (vecOfList 1 [g0]))
        change scRank1ResSqSlow sMah g0 hTail wTail (0 + rFast * rFast) =
          rCanon * rCanon + tailCanon
        rw [scRank1ResSqSlow_add, Int.zero_add,
            ih hTail wTail (Nat.succ.inj hh) (Nat.succ.inj hw0)]
        have hEqR : rFast = rCanon := by
          dsimp only [rFast, rCanon]
          omega
        rw [hEqR]

private theorem listSubScaled_len_sc {d : Nat} (acc col : List Int) (c : Int)
    (hAcc : acc.length = d) (hCol : col.length = d) :
    (listSubScaled acc col c).length = d := by
  induction d generalizing acc col with
  | zero =>
    cases acc with
    | nil => rfl
    | cons _ _ => nomatch hAcc
  | succ n ih =>
    cases acc with
    | nil => nomatch hAcc
    | cons _ acc' =>
      cases col with
      | nil => nomatch hCol
      | cons _ col' =>
        unfold listSubScaled
        exact congrArg Nat.succ (ih acc' col' (Nat.succ.inj hAcc) (Nat.succ.inj hCol))

private theorem listSubScaled_eq_sc {d : Nat} (acc col : List Int) (c : Int)
    (hAcc : acc.length = d) (hCol : col.length = d) :
    vecOfList d (listSubScaled acc col c) =
      vecSub (vecOfList d acc) (vecScale c (vecOfList d col)) := by
  induction d generalizing acc col with
  | zero =>
    funext i
    exact absurd i.isLt (Nat.not_lt_zero i.val)
  | succ n ih =>
    cases acc with
    | nil => nomatch hAcc
    | cons _ acc' =>
      cases col with
      | nil => nomatch hCol
      | cons _ col' =>
        funext ⟨idx, isLt⟩
        cases idx with
        | zero => rfl
        | succ j =>
          exact congrFun
            (ih acc' col' (Nat.succ.inj hAcc) (Nat.succ.inj hCol))
            ⟨j, Nat.lt_of_succ_lt_succ isLt⟩

private theorem subColsScaled_len_sc {d k : Nat} (cols : List (List Int)) (u acc : List Int)
    (hColsLen : cols.length = k) (hColD : ∀ col ∈ cols, col.length = d)
    (hu : u.length = k) (hAcc : acc.length = d) :
    (subColsScaled cols u acc).length = d := by
  induction k generalizing cols u acc with
  | zero =>
    cases cols with
    | nil => exact hAcc
    | cons _ _ => nomatch hColsLen
  | succ n ih =>
    cases cols with
    | nil => nomatch hColsLen
    | cons col cols' =>
      cases u with
      | nil => nomatch hu
      | cons c u' =>
        unfold subColsScaled; dsimp only
        exact ih cols' u' (listSubScaled acc col c)
          (Nat.succ.inj hColsLen)
          (fun c' hc' => hColD c' (List.Mem.tail col hc'))
          (Nat.succ.inj hu)
          (listSubScaled_len_sc acc col c hAcc (hColD col (List.Mem.head cols')))

private theorem subColsScaled_eq_sc {d k : Nat} (cols : List (List Int)) (u acc : List Int)
    (hColsLen : cols.length = k) (hColD : ∀ col ∈ cols, col.length = d)
    (hu : u.length = k) (hAcc : acc.length = d) :
    vecOfList d (subColsScaled cols u acc) =
      vecSub (vecOfList d acc) (matVec (matOfCols d k cols) (vecOfList k u)) := by
  induction k generalizing cols u acc with
  | zero =>
    cases cols with
    | nil =>
      funext i
      change listGetInt acc i.val = listGetInt acc i.val - 0
      omega
    | cons _ _ => nomatch hColsLen
  | succ n ih =>
    cases cols with
    | nil => nomatch hColsLen
    | cons col cols' =>
      cases u with
      | nil => nomatch hu
      | cons c u' =>
        unfold subColsScaled; dsimp only
        have hCol : col.length = d := hColD col (List.Mem.head cols')
        have hNextLen : (listSubScaled acc col c).length = d :=
          listSubScaled_len_sc acc col c hAcc hCol
        rw [ih cols' u' (listSubScaled acc col c)
              (Nat.succ.inj hColsLen)
              (fun c' hc' => hColD c' (List.Mem.tail col hc'))
              (Nat.succ.inj hu) hNextLen,
            listSubScaled_eq_sc acc col c hAcc hCol]
        funext i
        change (listGetInt acc i.val - c * listGetInt col i.val) -
            (matVec (matOfCols d n cols') (vecOfList n u')) i =
          listGetInt acc i.val -
            (listGetInt col i.val * c + (matVec (matOfCols d n cols') (vecOfList n u')) i)
        rw [Int.mul_comm c (listGetInt col i.val)]
        omega

private theorem fastDualDecompResidual_normSq_eq_sc {r k : Nat}
    (s : Int) (wRows : List (List Int)) (h g : List Int)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hh : h.length = k) (hg : g.length = r) :
    listNormSq (fastDualDecompResidual s wRows h g) =
      normSq (dualDecompResidual s (matOfRows r k wRows) (vecOfList k h) (vecOfList r g)) := by
  have hBase : (listScale s h).length = k := by rw [listScale_length]; exact hh
  have hrLen : (fastDualDecompResidual s wRows h g).length = k := by
    unfold fastDualDecompResidual
    rw [forceShortVec_eq]
    exact subColsScaled_len_sc wRows g (listScale s h) hwLen hwK hg hBase
  rw [listNormSq_eq_normSq _ hrLen]
  apply congrArg normSq
  unfold fastDualDecompResidual dualDecompResidual
  rw [forceShortVec_eq, subColsScaled_eq_sc wRows g (listScale s h) hwLen hwK hg hBase,
      listScale_eq_vecScale s h hh]
  rfl

private theorem scDualResidualNormSq_eq {r k : Nat}
    (sMah : Int) (wRows : List (List Int)) (h g : List Int)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hh : h.length = k) (hg : g.length = r) :
    scDualResidualNormSq sMah wRows h g =
      normSq (dualDecompResidual sMah (matOfRows r k wRows) (vecOfList k h) (vecOfList r g)) := by
  cases wRows with
  | nil =>
    exact fastDualDecompResidual_normSq_eq_sc sMah [] h g hwLen hwK hh hg
  | cons w0 wRest =>
    cases wRest with
    | cons w1 ws =>
      exact fastDualDecompResidual_normSq_eq_sc sMah (w0 :: w1 :: ws) h g hwLen hwK hh hg
    | nil =>
      cases g with
      | nil =>
        exact fastDualDecompResidual_normSq_eq_sc sMah [w0] h [] hwLen hwK hh hg
      | cons g0 gRest =>
        cases gRest with
        | cons g1 gs =>
          exact fastDualDecompResidual_normSq_eq_sc sMah [w0] h (g0 :: g1 :: gs) hwLen hwK hh hg
        | nil =>
          cases hwLen
          unfold scDualResidualNormSq
          dsimp only
          rw [scRank1ResSqFast_eq_slow]
          exact scRank1ResSqSlow_eq_normSq sMah g0 h w0 hh (hwK w0 (List.Mem.head []))

private theorem fastSparseFacetGivenU2_eq {rF k : Nat}
    (isActive : Bool) (u2 : List Int) (wRows : List (List Int)) (h g : List Int)
    (sMah tauj epsActSq epsDeadSq epsIsoSq : Int)
    (hu2 : u2.length = k)
    (hwLen : wRows.length = rF) (hwK : ∀ row ∈ wRows, row.length = k)
    (hh : h.length = k) (hg : g.length = rF) :
    fastSparseFacetGivenU2 isActive u2 wRows h g sMah tauj epsActSq epsDeadSq epsIsoSq =
      sparseActiveFacetCert isActive
        (matOfRows rF k wRows) (vecOfList k h) (vecOfList rF g)
        sMah tauj epsActSq epsDeadSq epsIsoSq (vecOfList k u2) := by
  unfold fastSparseFacetGivenU2 sparseActiveFacetCert
  dsimp only
  simp only [strictInt_eq_sc]
  have hSubDef : ∀ a b : Int, Int.sub a b = a - b := fun _ _ => rfl
  have hMulDef : ∀ a b : Int, Int.mul a b = a * b := fun _ _ => rfl
  have hTwoDef : ∀ a b c : Int, fastTwoTermSqrtFreeCert a b c = twoTermSqrtFreeCert a b c :=
    fun _ _ => fun _ => rfl
  simp only [hSubDef, hMulDef, hTwoDef]
  rw [scShortDot_eq_dot h u2 hh hu2,
      scShortNormSq_eq_normSq g hg,
      scDualResidualNormSq_eq sMah wRows h g hwLen hwK hh hg]
  let marginSigned :=
    if isActive then dot (vecOfList k h) (vecOfList k u2) - tauj
    else tauj - dot (vecOfList k h) (vecOfList k u2)
  change
    (if ¬ (0 ≤ marginSigned) then false
     else twoTermSqrtFreeCert _ _ _) =
    (decide (0 ≤ marginSigned) && twoTermSqrtFreeCert _ _ _)
  if hm : 0 ≤ marginSigned then
    have hNotNeg : ¬ (¬ (0 ≤ marginSigned)) := fun hn => hn hm
    have hDec : decide (0 ≤ marginSigned) = true := decide_eq_true hm
    rw [ite_neg_sc hNotNeg, hDec, Bool.true_and]
  else
    have hDec : decide (0 ≤ marginSigned) = false := decide_eq_false hm
    rw [ite_pos_sc hm, hDec, Bool.false_and]

private def sparseEval (u2 : List Int) (sMah epsIsoSq : Int) (st : SparseLoopState) : Bool :=
  SparseLoopState.casesOn st fun ok ms ws hs gs ts eas eds =>
    ok && sparseSlowLoop u2 sMah epsIsoSq ms ws hs gs ts eas eds

private theorem sparseStep1_eval (u2 : List Int) (sMah epsIsoSq : Int) (st : SparseLoopState) :
    sparseEval u2 sMah epsIsoSq (sparseStep1 u2 sMah epsIsoSq st) =
      sparseEval u2 sMah epsIsoSq st := by
  cases st with
  | mk ok ms ws hs gs ts eas eds =>
    cases ok with
    | false => rfl
    | true =>
      cases ms with
      | nil => rfl
      | cons m0 ms' =>
        cases ws with | nil => rfl | cons w0 ws' =>
        cases hs with | nil => rfl | cons h0 hs' =>
        cases gs with | nil => rfl | cons g0 gs' =>
        cases ts with | nil => rfl | cons t0 ts' =>
        cases eas with | nil => rfl | cons ea0 eas' =>
        cases eds with | nil => rfl | cons ed0 eds' =>
        change
          sparseEval u2 sMah epsIsoSq
            (Bool.casesOn
              (fastSparseFacetGivenU2 m0 u2 w0 h0 g0 sMah t0 ea0 ed0 epsIsoSq)
              sparseFailState
              (SparseLoopState.mk true ms' ws' hs' gs' ts' eas' eds')) =
          (true &&
            (fastSparseFacetGivenU2 m0 u2 w0 h0 g0 sMah t0 ea0 ed0 epsIsoSq &&
              sparseSlowLoop u2 sMah epsIsoSq ms' ws' hs' gs' ts' eas' eds'))
        cases fastSparseFacetGivenU2 m0 u2 w0 h0 g0 sMah t0 ea0 ed0 epsIsoSq <;> rfl

private theorem chainSparse_eval (u2 : List Int) (sMah epsIsoSq : Int)
    (f g : SparseLoopState → SparseLoopState)
    (hf : ∀ s, sparseEval u2 sMah epsIsoSq (f s) = sparseEval u2 sMah epsIsoSq s)
    (hg : ∀ s, sparseEval u2 sMah epsIsoSq (g s) = sparseEval u2 sMah epsIsoSq s)
    (st : SparseLoopState) :
    sparseEval u2 sMah epsIsoSq (chainSparse f g st) = sparseEval u2 sMah epsIsoSq st := by
  cases st with
  | mk ok ms ws hs gs ts eas eds =>
    cases ok with
    | false => rfl
    | true =>
      cases ms with
      | nil => rfl
      | cons m0 ms' =>
        unfold chainSparse; dsimp only
        have hf1 := hf (SparseLoopState.mk true (m0 :: ms') ws hs gs ts eas eds)
        cases hfm : f (SparseLoopState.mk true (m0 :: ms') ws hs gs ts eas eds) with
        | mk okMid msMid wsMid hsMid gsMid tsMid easMid edsMid =>
          rw [hfm] at hf1
          cases okMid with
          | false =>
            dsimp only [sparseEval] at hf1 ⊢
            exact hf1
          | true =>
            cases msMid with
            | nil =>
              dsimp only [sparseEval] at hf1 ⊢
              exact hf1
            | cons m1 msMid' =>
              dsimp only
              exact Eq.trans
                (hg (SparseLoopState.mk true (m1 :: msMid') wsMid hsMid gsMid tsMid easMid edsMid))
                hf1

private theorem sparseRun1024_eq_slow (u2 : List Int) (sMah epsIsoSq : Int)
    (ms : List Bool) (ws : List (List (List Int))) (hs gs : List (List Int))
    (ts eas eds : List Int) :
    (SparseLoopState.casesOn
      (sparseRun1024 u2 sMah epsIsoSq (SparseLoopState.mk true ms ws hs gs ts eas eds))
      fun ok msR wsR hsR gsR tsR easR edsR =>
        Bool.casesOn ok false (sparseSlowLoop u2 sMah epsIsoSq msR wsR hsR gsR tsR easR edsR)) =
      sparseSlowLoop u2 sMah epsIsoSq ms ws hs gs ts eas eds := by
  have h1 := sparseStep1_eval u2 sMah epsIsoSq
  have h2 := chainSparse_eval u2 sMah epsIsoSq _ _ h1 h1
  have h4 := chainSparse_eval u2 sMah epsIsoSq _ _ h2 h2
  have h8 := chainSparse_eval u2 sMah epsIsoSq _ _ h4 h4
  have h16 := chainSparse_eval u2 sMah epsIsoSq _ _ h8 h8
  have h32 := chainSparse_eval u2 sMah epsIsoSq _ _ h16 h16
  have h64 := chainSparse_eval u2 sMah epsIsoSq _ _ h32 h32
  have h128 := chainSparse_eval u2 sMah epsIsoSq _ _ h64 h64
  have h256 := chainSparse_eval u2 sMah epsIsoSq _ _ h128 h128
  have h512 := chainSparse_eval u2 sMah epsIsoSq _ _ h256 h256
  have h1024 := chainSparse_eval u2 sMah epsIsoSq _ _ h512 h512
  have hRun := h1024 (SparseLoopState.mk true ms ws hs gs ts eas eds)
  change
    sparseEval u2 sMah epsIsoSq
      (sparseRun1024 u2 sMah epsIsoSq (SparseLoopState.mk true ms ws hs gs ts eas eds)) =
      sparseEval u2 sMah epsIsoSq (SparseLoopState.mk true ms ws hs gs ts eas eds) at hRun
  cases hr : sparseRun1024 u2 sMah epsIsoSq (SparseLoopState.mk true ms ws hs gs ts eas eds) with
  | mk ok msR wsR hsR gsR tsR easR edsR =>
    rw [hr] at hRun
    dsimp only [sparseEval] at hRun ⊢
    cases ok <;> exact hRun

private theorem sparseSlowLoop_eq_finAll {k : Nat} :
    ∀ (m : Nat) (rF : Fin m → Nat)
      (u2 : List Int) (sMah epsIsoSq : Int)
      (ms : List Bool) (ws : List (List (List Int))) (hs gs : List (List Int))
      (ts eas eds : List Int),
      u2.length = k →
      ms.length = m →
      ws.length = m →
      (∀ j : Fin m, (listGetMat ws j.val).length = rF j) →
      (∀ wMat ∈ ws, ∀ row ∈ wMat, row.length = k) →
      hs.length = m →
      (∀ row ∈ hs, row.length = k) →
      gs.length = m →
      (∀ j : Fin m, (listGetRow gs j.val).length = rF j) →
      ts.length = m →
      eas.length = m →
      eds.length = m →
      sparseSlowLoop u2 sMah epsIsoSq ms ws hs gs ts eas eds =
        finAll m (fun j =>
          sparseActiveFacetCert
            (boolMaskOfList m ms j)
            (matOfRows (rF j) k (listGetMat ws j.val))
            (matOfRows m k hs j)
            (vecOfList (rF j) (listGetRow gs j.val))
            sMah
            (vecOfList m ts j)
            (vecOfList m eas j)
            (vecOfList m eds j)
            epsIsoSq
            (vecOfList k u2))
  | 0, _, _, _, _, ms, ws, hs, gs, ts, eas, eds,
      _, hms, hws, _, _, hhs, _, hgs, _, hts, heas, heds => by
    cases ms with | cons _ _ => nomatch hms | nil =>
    cases ws with | cons _ _ => nomatch hws | nil =>
    cases hs with | cons _ _ => nomatch hhs | nil =>
    cases gs with | cons _ _ => nomatch hgs | nil =>
    cases ts with | cons _ _ => nomatch hts | nil =>
    cases eas with | cons _ _ => nomatch heas | nil =>
    cases eds with | cons _ _ => nomatch heds | nil =>
    rfl
  | n + 1, rF, u2, sMah, epsIsoSq, ms, ws, hs, gs, ts, eas, eds,
      hu2, hms, hws, hwR, hwK, hhs, hhK, hgs, hgR, hts, heas, heds => by
    cases ms with | nil => nomatch hms | cons m0 ms' =>
    cases ws with | nil => nomatch hws | cons w0 ws' =>
    cases hs with | nil => nomatch hhs | cons h0 hs' =>
    cases gs with | nil => nomatch hgs | cons g0 gs' =>
    cases ts with | nil => nomatch hts | cons t0 ts' =>
    cases eas with | nil => nomatch heas | cons ea0 eas' =>
    cases eds with | nil => nomatch heds | cons ed0 eds' =>
    unfold sparseSlowLoop finAll
    dsimp only
    let j0 : Fin (n + 1) := ⟨0, Nat.zero_lt_succ n⟩
    have hw0Len : w0.length = rF j0 := hwR j0
    have hw0K : ∀ row ∈ w0, row.length = k := hwK w0 (List.Mem.head ws')
    have hh0 : h0.length = k := hhK h0 (List.Mem.head hs')
    have hg0 : g0.length = rF j0 := hgR j0
    have hHeadEq :
        fastSparseFacetGivenU2 m0 u2 w0 h0 g0 sMah t0 ea0 ed0 epsIsoSq =
          sparseActiveFacetCert m0
            (matOfRows (rF j0) k w0) (vecOfList k h0) (vecOfList (rF j0) g0)
            sMah t0 ea0 ed0 epsIsoSq (vecOfList k u2) :=
      fastSparseFacetGivenU2_eq m0 u2 w0 h0 g0 sMah t0 ea0 ed0 epsIsoSq
        hu2 hw0Len hw0K hh0 hg0
    have hTailEq :=
      @sparseSlowLoop_eq_finAll k n (fun j => rF ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩)
        u2 sMah epsIsoSq ms' ws' hs' gs' ts' eas' eds'
        hu2
        (Nat.succ.inj hms)
        (Nat.succ.inj hws)
        (fun j => hwR ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩)
        (fun wm hwm => hwK wm (List.Mem.tail w0 hwm))
        (Nat.succ.inj hhs)
        (fun r hr => hhK r (List.Mem.tail h0 hr))
        (Nat.succ.inj hgs)
        (fun j => hgR ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩)
        (Nat.succ.inj hts)
        (Nat.succ.inj heas)
        (Nat.succ.inj heds)
    rw [hHeadEq, hTailEq]
    rfl

/-- Variable-rank reflection theorem connecting `fastSparseActiveConeCert` to
    `sparseActiveConeVarRankCert`. -/
theorem fastSparseActiveConeCert_varRank_eq {d2 m k : Nat}
    (rF : Fin m → Nat)
    (activeMaskList : List Bool)
    (qCols : List (List Int))
    (wFacets : List (List (List Int)))
    (hRows gFacets : List (List Int))
    (sMah : Int)
    (tauList epsActiveMahSqList epsDeadMahSqList : List Int)
    (epsIsoSq : Int)
    (z2 : List Int)
    (hms : activeMaskList.length = m)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hws : wFacets.length = m)
    (hwR : ∀ j : Fin m, (listGetMat wFacets j.val).length = rF j)
    (hwK : ∀ wMat ∈ wFacets, ∀ row ∈ wMat, row.length = k)
    (hhs : hRows.length = m) (hhK : ∀ row ∈ hRows, row.length = k)
    (hgs : gFacets.length = m)
    (hgR : ∀ j : Fin m, (listGetRow gFacets j.val).length = rF j)
    (hts : tauList.length = m)
    (heas : epsActiveMahSqList.length = m)
    (heds : epsDeadMahSqList.length = m)
    (hz2 : z2.length = d2) :
    fastSparseActiveConeCert activeMaskList qCols wFacets hRows gFacets
        sMah tauList epsActiveMahSqList epsDeadMahSqList epsIsoSq z2 =
      sparseActiveConeVarRankCert rF
        (boolMaskOfList m activeMaskList)
        (matOfCols d2 k qCols)
        (fun j => matOfRows (rF j) k (listGetMat wFacets j.val))
        (matOfRows m k hRows)
        (fun j => vecOfList (rF j) (listGetRow gFacets j.val))
        sMah
        (vecOfList m tauList)
        (vecOfList m epsActiveMahSqList)
        (vecOfList m epsDeadMahSqList)
        epsIsoSq
        (vecOfList d2 z2) := by
  unfold fastSparseActiveConeCert sparseActiveConeVarRankCert
  if hs : 0 < sMah then
    have hNotNeg : ¬ (¬ (0 < sMah)) := fun hn => hn hs
    have hDec : decide (0 < sMah) = true := decide_eq_true hs
    rw [ite_neg_sc hNotNeg, hDec, Bool.true_and, withStrictScVec_eq,
        sparseRun1024_eq_slow, scProjCols_eq_scSlowProj]
    have hu2Len : (scSlowProj z2 qCols).length = k := by
      rw [scSlowProj_length]; exact hqLen
    rw [sparseSlowLoop_eq_finAll m rF (scSlowProj z2 qCols) sMah epsIsoSq
          activeMaskList wFacets hRows gFacets tauList epsActiveMahSqList epsDeadMahSqList
          hu2Len hms hws hwR hwK hhs hhK hgs hgR hts heas heds,
        scSlowProj_eq_matVec_transpose qCols z2 hqLen hqD2 hz2]
  else
    have hDec : decide (0 < sMah) = false := decide_eq_false hs
    rw [ite_pos_sc hs, hDec, Bool.false_and]

/-- Exact boolean decision equivalence between `fastSparseActiveConeCert` (`List Int`) and
    canonical `sparseActiveConeCert` (`Vec` / `Mat`). -/
theorem fastSparseActiveConeCert_eq {d2 m rF k : Nat}
    (activeMaskList : List Bool)
    (qCols : List (List Int))
    (wFacets : List (List (List Int)))
    (hRows gFacets : List (List Int))
    (sMah : Int)
    (tauList epsActiveMahSqList epsDeadMahSqList : List Int)
    (epsIsoSq : Int)
    (z2 : List Int)
    (hms : activeMaskList.length = m)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hws : wFacets.length = m)
    (hwR : ∀ wMat ∈ wFacets, wMat.length = rF)
    (hwK : ∀ wMat ∈ wFacets, ∀ row ∈ wMat, row.length = k)
    (hhs : hRows.length = m) (hhK : ∀ row ∈ hRows, row.length = k)
    (hgs : gFacets.length = m) (hgR : ∀ g ∈ gFacets, g.length = rF)
    (hts : tauList.length = m)
    (heas : epsActiveMahSqList.length = m)
    (heds : epsDeadMahSqList.length = m)
    (hz2 : z2.length = d2) :
    fastSparseActiveConeCert activeMaskList qCols wFacets hRows gFacets
        sMah tauList epsActiveMahSqList epsDeadMahSqList epsIsoSq z2 =
      sparseActiveConeCert
        (boolMaskOfList m activeMaskList)
        (matOfCols d2 k qCols)
        (matFacetsOfLists m rF k wFacets)
        (matOfRows m k hRows)
        (fun j => vecOfList rF (listGetRow gFacets j.val))
        sMah
        (vecOfList m tauList)
        (vecOfList m epsActiveMahSqList)
        (vecOfList m epsDeadMahSqList)
        epsIsoSq
        (vecOfList d2 z2) := by
  have hGetMatLen :
      ∀ {n : Nat} (ws : List (List (List Int))),
        ws.length = n → (∀ wm ∈ ws, wm.length = rF) →
        ∀ j : Fin n, (listGetMat ws j.val).length = rF := by
    intro n
    induction n with
    | zero =>
      intro _ _ _ j
      exact absurd j.isLt (Nat.not_lt_zero j.val)
    | succ n' ih =>
      intro ws hLen hMem ⟨idx, isLt⟩
      cases ws with
      | nil => nomatch hLen
      | cons w0 ws' =>
        cases idx with
        | zero => exact hMem w0 (List.Mem.head ws')
        | succ j' =>
          exact ih ws' (Nat.succ.inj hLen) (fun wm hwm => hMem wm (List.Mem.tail w0 hwm))
            ⟨j', Nat.lt_of_succ_lt_succ isLt⟩
  have hGetRowLen :
      ∀ {n : Nat} (gs : List (List Int)),
        gs.length = n → (∀ g ∈ gs, g.length = rF) →
        ∀ j : Fin n, (listGetRow gs j.val).length = rF := by
    intro n
    induction n with
    | zero =>
      intro _ _ _ j
      exact absurd j.isLt (Nat.not_lt_zero j.val)
    | succ n' ih =>
      intro gs hLen hMem ⟨idx, isLt⟩
      cases gs with
      | nil => nomatch hLen
      | cons g0 gs' =>
        cases idx with
        | zero => exact hMem g0 (List.Mem.head gs')
        | succ j' =>
          exact ih gs' (Nat.succ.inj hLen) (fun g hg => hMem g (List.Mem.tail g0 hg))
            ⟨j', Nat.lt_of_succ_lt_succ isLt⟩
  exact fastSparseActiveConeCert_varRank_eq (fun _ => rF)
    activeMaskList qCols wFacets hRows gFacets sMah
    tauList epsActiveMahSqList epsDeadMahSqList epsIsoSq z2
    hms hqLen hqD2 hws (hGetMatLen wFacets hws hwR) hwK
    hhs hhK hgs (hGetRowLen gFacets hgs hgR) hts heas heds hz2

/-- Soundness of `fastSparsePerFacetWhitenedCheck` across all `m` active and dead facets. -/
theorem fastSparsePerFacetWhitenedCheck_sound {d1 d2 m k : Nat}
    (rF : Fin m → Nat)
    (activeMaskList : List Bool)
    (wFacets : List (List (List Int)))
    (pCols qCols : List (List Int))
    (epsActiveMahSqList epsDeadMahSqList : List Int)
    (z1 z2 : List Int)
    (hms : activeMaskList.length = m)
    (hws : wFacets.length = m)
    (hwR : ∀ j : Fin m, (listGetMat wFacets j.val).length = rF j)
    (hwK : ∀ wMat ∈ wFacets, ∀ row ∈ wMat, row.length = k)
    (hpLen : pCols.length = k) (hpD1 : ∀ col ∈ pCols, col.length = d1)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (heas : epsActiveMahSqList.length = m)
    (heds : epsDeadMahSqList.length = m)
    (hz1 : z1.length = d1) (hz2 : z2.length = d2)
    (hCheck :
      fastSparsePerFacetWhitenedCheck
        activeMaskList wFacets pCols qCols epsActiveMahSqList epsDeadMahSqList z1 z2 = true) :
    ∀ j : Fin m,
      WhitenedResidualSq
        (matOfRows (rF j) k (listGetMat wFacets j.val))
        (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1) (vecOfList d2 z2) ≤
        (if boolMaskOfList m activeMaskList j then
          vecOfList m epsActiveMahSqList j
        else
          vecOfList m epsDeadMahSqList j) := by
  unfold fastSparsePerFacetWhitenedCheck at hCheck
  simp only [withStrictScVec_eq] at hCheck
  rw [scProjCols_eq_scSlowProj, scProjCols_eq_scSlowProj] at hCheck
  have hu1Len : (scSlowProj z1 pCols).length = k := by
    rw [scSlowProj_length]; exact hpLen
  have hu2Len : (scSlowProj z2 qCols).length = k := by
    rw [scSlowProj_length]; exact hqLen
  let delta := listSub (scSlowProj z1 pCols) (scSlowProj z2 qCols)
  have hDeltaLen : delta.length = k := listSub_length _ _ hu1Len hu2Len
  have hDeltaEq :
      vecOfList k delta =
        vecSub
          (matVec (transpose (matOfCols d1 k pCols)) (vecOfList d1 z1))
          (matVec (transpose (matOfCols d2 k qCols)) (vecOfList d2 z2)) := by
    rw [listSub_eq_vecSub _ _ hu1Len hu2Len,
        scSlowProj_eq_matVec_transpose pCols z1 hpLen hpD1 hz1,
        scSlowProj_eq_matVec_transpose qCols z2 hqLen hqD2 hz2]
  have hLoop :
      ∀ (n : Nat) (rFn : Fin n → Nat)
        (ms : List Bool) (ws : List (List (List Int))) (eas eds : List Int),
        ms.length = n → ws.length = n →
        (∀ j : Fin n, (listGetMat ws j.val).length = rFn j) →
        (∀ wMat ∈ ws, ∀ row ∈ wMat, row.length = k) →
        eas.length = n → eds.length = n →
        fastSparseWhitenedSlow delta ms ws eas eds = true →
        ∀ j : Fin n,
          normSq (matVec (matOfRows (rFn j) k (listGetMat ws j.val)) (vecOfList k delta)) ≤
            (if boolMaskOfList n ms j then vecOfList n eas j else vecOfList n eds j) := by
    intro n
    induction n with
    | zero =>
      intro _ _ _ _ _ _ _ _ _ _ _ _ j
      exact absurd j.isLt (Nat.not_lt_zero j.val)
    | succ n' ih =>
      intro rFn ms ws eas eds hmL hwL hwRn hwKn heaL hedL hOk ⟨idx, isLt⟩
      cases ms with | nil => nomatch hmL | cons m0 ms' =>
      cases ws with | nil => nomatch hwL | cons w0 ws' =>
      cases eas with | nil => nomatch heaL | cons ea0 eas' =>
      cases eds with | nil => nomatch hedL | cons ed0 eds' =>
      unfold fastSparseWhitenedSlow at hOk
      dsimp only at hOk
      rw [Bool.and_eq_true, decide_eq_true_eq] at hOk
      rcases hOk with ⟨h0, hRest⟩
      cases idx with
      | zero =>
        let j0 : Fin (n' + 1) := ⟨0, Nat.zero_lt_succ n'⟩
        have hw0R : w0.length = rFn j0 := hwRn j0
        have hw0K : ∀ row ∈ w0, row.length = k := hwKn w0 (List.Mem.head ws')
        have hRowLen : (rowMatVec w0 delta).length = rFn j0 := by
          rw [rowMatVec_length]; exact hw0R
        rw [listNormSq_eq_normSq _ hRowLen,
            rowMatVec_eq_matVec w0 delta hw0R hw0K hDeltaLen] at h0
        exact h0
      | succ j' =>
        exact ih
          (fun j => rFn ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩)
          ms' ws' eas' eds'
          (Nat.succ.inj hmL) (Nat.succ.inj hwL)
          (fun j => hwRn ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩)
          (fun wm hwm => hwKn wm (List.Mem.tail w0 hwm))
          (Nat.succ.inj heaL) (Nat.succ.inj hedL)
          hRest
          ⟨j', Nat.lt_of_succ_lt_succ isLt⟩
  intro j
  have hBound :=
    hLoop m rF activeMaskList wFacets epsActiveMahSqList epsDeadMahSqList
      hms hws hwR hwK heas heds hCheck j
  rw [hDeltaEq] at hBound
  exact hBound

/-- **Headline (`fastSparseActiveConeCert_sound`):**
    List form of `sparse_active_mahalanobis_cone_sound`, for every `d1 d2 m rF k` and lists of
    the stated lengths. If `fastSparseActiveConeCert ... z2 = true`, the per-facet whitened
    pair residual bounds hold (`hFacetMah`) and `AlignmentResidualSq ≤ epsIsoSq` holds
    (`hIso`), then `SparseConeSafe` holds for `Pᵀ z₁`: active facets satisfy
    `tau j ≤ ⟨H j, Pᵀ z₁⟩`, and inactive facets satisfy `⟨H j, Pᵀ z₁⟩ ≤ tau j` and
    `saeReLU (⟨H j, Pᵀ z₁⟩ - tau j) = 0`. The evaluator reads `z2` only; the two residual
    bounds are hypotheses about the pair. -/
theorem fastSparseActiveConeCert_sound {d1 d2 m rF k : Nat}
    (activeMaskList : List Bool)
    (pCols qCols : List (List Int))
    (wFacets : List (List (List Int)))
    (hRows gFacets : List (List Int))
    (sMah : Int)
    (tauList epsActiveMahSqList epsDeadMahSqList : List Int)
    (epsIsoSq : Int)
    (z1 z2 : List Int)
    (hms : activeMaskList.length = m)
    (_hpLen : pCols.length = k) (_hpD1 : ∀ col ∈ pCols, col.length = d1)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hws : wFacets.length = m)
    (hwR : ∀ wMat ∈ wFacets, wMat.length = rF)
    (hwK : ∀ wMat ∈ wFacets, ∀ row ∈ wMat, row.length = k)
    (hhs : hRows.length = m) (hhK : ∀ row ∈ hRows, row.length = k)
    (hgs : gFacets.length = m) (hgR : ∀ g ∈ gFacets, g.length = rF)
    (hts : tauList.length = m)
    (heas : epsActiveMahSqList.length = m)
    (heds : epsDeadMahSqList.length = m)
    (_hz1 : z1.length = d1) (hz2 : z2.length = d2)
    (hFacetMah :
      ∀ j : Fin m,
        WhitenedResidualSq
          (matFacetsOfLists m rF k wFacets j)
          (matOfCols d1 k pCols) (matOfCols d2 k qCols)
          (vecOfList d1 z1) (vecOfList d2 z2) ≤
          (if boolMaskOfList m activeMaskList j then
            vecOfList m epsActiveMahSqList j
          else
            vecOfList m epsDeadMahSqList j))
    (hIso :
      AlignmentResidualSq
        (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1) (vecOfList d2 z2) ≤ epsIsoSq)
    (hCert :
      fastSparseActiveConeCert activeMaskList qCols wFacets hRows gFacets
        sMah tauList epsActiveMahSqList epsDeadMahSqList epsIsoSq z2 = true) :
    SparseConeSafe
      (boolMaskOfList m activeMaskList)
      (matOfRows m k hRows)
      (vecOfList m tauList)
      (matVec (transpose (matOfCols d1 k pCols)) (vecOfList d1 z1)) := by
  rw [fastSparseActiveConeCert_eq activeMaskList qCols wFacets hRows gFacets
        sMah tauList epsActiveMahSqList epsDeadMahSqList epsIsoSq z2
        hms hqLen hqD2 hws hwR hwK hhs hhK hgs hgR hts heas heds hz2] at hCert
  exact sparse_active_mahalanobis_cone_sound
    (boolMaskOfList m activeMaskList)
    (matOfCols d1 k pCols) (matOfCols d2 k qCols)
    (matFacetsOfLists m rF k wFacets)
    (matOfRows m k hRows)
    (fun j => vecOfList rF (listGetRow gFacets j.val))
    sMah
    (vecOfList m tauList)
    (vecOfList m epsActiveMahSqList)
    (vecOfList m epsDeadMahSqList)
    epsIsoSq
    (vecOfList d1 z1) (vecOfList d2 z2)
    hFacetMah hIso hCert

/-! ## 5. Closed Zero-Axiom (`collectAxioms == []`) `m = 12` Sparse SAE Cone Example -/

private def scWitPCols : List (List Int) :=
  [[10, 0, 0, 0, 1], [0, 10, 0, 0, 0], [0, 0, 10, 0, 0], [0, 0, 0, 10, 0]]

private def scWitQCols : List (List Int) :=
  [[10, 0, 0, 0, 1, 0], [0, 10, 0, 0, 0, 1], [0, 0, 10, 0, 0, 0], [0, 0, 0, 10, 0, 0]]

private def scWitMask : List Bool :=
  [true, true, false, false, false, false, false, false, false, false, false, false]

private def scWitHRows : List (List Int) :=
  [
    [10, 0, 0, 0], [0, 10, 0, 0], [0, 0, 10, 0], [0, 0, 0, 10],
    [10, 0, 0, 0], [0, 10, 0, 0], [0, 0, 10, 0], [0, 0, 0, 10],
    [10, 0, 0, 0], [0, 10, 0, 0], [0, 0, 10, 0], [0, 0, 0, 10]
  ]

private def scWitSignedHRows : List (List Int) :=
  [
    [10, 0, 0, 0], [0, 10, 0, 0], [0, 0, -10, 0], [0, 0, 0, -10],
    [-10, 0, 0, 0], [0, -10, 0, 0], [0, 0, -10, 0], [0, 0, 0, -10],
    [-10, 0, 0, 0], [0, -10, 0, 0], [0, 0, -10, 0], [0, 0, 0, -10]
  ]

private def scWitWFacets : List (List (List Int)) :=
  [
    [[99, 0, 0, 0]], [[0, 99, 0, 0]], [[0, 0, 99, 0]], [[0, 0, 0, 99]],
    [[99, 0, 0, 0]], [[0, 99, 0, 0]], [[0, 0, 99, 0]], [[0, 0, 0, 99]],
    [[99, 0, 0, 0]], [[0, 99, 0, 0]], [[0, 0, 99, 0]], [[0, 0, 0, 99]]
  ]

private def scWitGFacets : List (List Int) :=
  [[1], [1], [1], [1], [1], [1], [1], [1], [1], [1], [1], [1]]

private def scWitSignedGFacets : List (List Int) :=
  [[1], [1], [-1], [-1], [-1], [-1], [-1], [-1], [-1], [-1], [-1], [-1]]

private def scWitTaus : List Int :=
  [600, 600, 2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000]

private def scWitSignedTaus : List Int :=
  [600, 600, -2000, -2000, -2000, -2000, -2000, -2000, -2000, -2000, -2000, -2000]

private def scWitEpsActive : List Int :=
  [10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000]

private def scWitEpsDead : List Int :=
  [9000000, 9000000, 9000000, 9000000, 9000000, 9000000,
   9000000, 9000000, 9000000, 9000000, 9000000, 9000000]

private def scWitEpsUniform : List Int :=
  [9000000, 9000000, 9000000, 9000000, 9000000, 9000000,
   9000000, 9000000, 9000000, 9000000, 9000000, 9000000]

private def scWitZ1Clean : List Int := [8, 8, 2, 2, 0]
private def scWitZ2Clean : List Int := [8, 8, 2, 2, 1, 1]
private def scWitZ2Unsafe : List Int := [4, 8, 2, 2, 0, 0]

/-- **Headline (`wide_m12_sparse_cone_beats_uniform_union_witness`):**
    One hand-built closed example, checked by `decide` (`collectAxioms == []`), with
    `m = 12, k = 4`, `d₁ = 5, d₂ = 6`:
    1. `(scWitZ1Clean, scWitZ2Clean)` satisfies the isotropic residual bound (`≤ 100`) and the
       per-facet active/inactive whitened bounds (`fastSparsePerFacetWhitenedCheck = true`), and
       one sample dual decomposition residual is non-zero.
    2. The per-facet check with one shared threshold list `scWitEpsUniform`
       (`fastPerFacetMahalanobisCert`) returns `false` on `scWitZ2Clean`.
    3. `fastSparseActiveConeCert` returns `true` on `scWitZ2Clean` and `false` on
       `scWitZ2Unsafe`.
    4. The source projection `Pᵀ z₁` of the clean pair satisfies two active floors (`≥ 600`,
       on the readouts `[10, 0, 0, 0]` and `[0, 10, 0, 0]`) and has
       `saeReLU (· - 2000) = 0` on the readouts `[0, 0, 10, 0]` and `[10, 0, 0, 0]`; the
       second of these is also the readout of the first floor.
    The example shows that the two checks can disagree on one input with these chosen
    thresholds; it is not a comparison of calibration procedures. -/
theorem wide_m12_sparse_cone_beats_uniform_union_witness :
    decide (fastAlignmentResidualSq scWitPCols scWitQCols scWitZ1Clean scWitZ2Clean ≤ 100) = true ∧
    fastSparsePerFacetWhitenedCheck
      scWitMask scWitWFacets scWitPCols scWitQCols scWitEpsActive scWitEpsDead
      scWitZ1Clean scWitZ2Clean = true ∧
    decide (0 < listNormSq (fastDualDecompResidual 10 [[99, 0, 0, 0]] [10, 0, 0, 0] [1])) = true ∧
    fastPerFacetMahalanobisCert
      scWitQCols scWitWFacets scWitSignedHRows scWitSignedGFacets
      10 scWitSignedTaus scWitEpsUniform 100 scWitZ2Clean = false ∧
    fastSparseActiveConeCert
      scWitMask scWitQCols scWitWFacets scWitHRows scWitGFacets
      10 scWitTaus scWitEpsActive scWitEpsDead 100 scWitZ2Clean = true ∧
    fastSparseActiveConeCert
      scWitMask scWitQCols scWitWFacets scWitHRows scWitGFacets
      10 scWitTaus scWitEpsActive scWitEpsDead 100 scWitZ2Unsafe = false ∧
    decide
      (let u1 := colMatTransposeVec scWitPCols scWitZ1Clean
       600 ≤ listDot [10, 0, 0, 0] u1 ∧
       600 ≤ listDot [0, 10, 0, 0] u1 ∧
       saeReLU (listDot [0, 0, 10, 0] u1 - 2000) = 0 ∧
       saeReLU (listDot [10, 0, 0, 0] u1 - 2000) = 0) = true := by
  decide

end Platonic.SparseCone

namespace Platonic.FastEval

abbrev fastSparseFacetGivenU2 := Platonic.SparseCone.fastSparseFacetGivenU2
abbrev fastSparseActiveConeCert := Platonic.SparseCone.fastSparseActiveConeCert
abbrev fastSparsePerFacetWhitenedCheck := Platonic.SparseCone.fastSparsePerFacetWhitenedCheck
abbrev fastSparseActiveConeCert_varRank_eq := @Platonic.SparseCone.fastSparseActiveConeCert_varRank_eq
abbrev fastSparseActiveConeCert_eq := @Platonic.SparseCone.fastSparseActiveConeCert_eq
abbrev fastSparsePerFacetWhitenedCheck_sound := @Platonic.SparseCone.fastSparsePerFacetWhitenedCheck_sound
abbrev fastSparseActiveConeCert_sound := @Platonic.SparseCone.fastSparseActiveConeCert_sound

end Platonic.FastEval

namespace Platonic

export Platonic.SparseCone
  (saeReLU
   sparseActiveFacetCert
   sparseActiveConeCert
   sparseActiveConeVarRankCert
   SparseConeSafe
   sparse_active_mahalanobis_varRank_cone_sound
   sparse_active_mahalanobis_cone_sound
   sparse_active_sae_encode_sound
   compositional_two_stage_remainder_identity
   twoStageTaylorMarginCert
   compositional_two_stage_taylor_remainder_bound
   two_stage_taylor_certified_target_gain
   listGetBool
   boolMaskOfList
   matFacetsOfLists
   fastSparseFacetGivenU2
   fastSparseActiveConeCert
   fastSparsePerFacetWhitenedCheck
   fastSparseActiveConeCert_varRank_eq
   fastSparseActiveConeCert_eq
   fastSparsePerFacetWhitenedCheck_sound
   fastSparseActiveConeCert_sound
   wide_m12_sparse_cone_beats_uniform_union_witness)

end Platonic
