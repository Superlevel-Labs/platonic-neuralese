import Platonic.Types
import Platonic.LinAlg
import Platonic.StiefelCert
import Platonic.NullSpaceStego
import Platonic.PolyhedralCert
import Platonic.CausalGeometry
import Platonic.JacobianCausal
import Platonic.MahalanobisCert
import Platonic.TaylorPullback
import Platonic.DualShiftFirewall
import Platonic.SparseCone
import Platonic.FastEval

/-!
# Single-Coordinate Outlier Clipping & Piecewise Sparse `MoE` Router Cells (`Platonic.OutlierMoE`)

Two groups of conditional statements, one about a single large coordinate in the target
vector and one about a mixture-of-experts (`MoE`) map inside one router cell, using `Init`
only with strictly zero `Classical.choice` and no dependency on `Platonic.HubSwitchboard`.
No model, model size or measured activation statistic is formalized here.

1. **Single-coordinate spike and coordinate clipping
   (`single_massive_outlier_inflates_isotropic_residual`, `outlierGatedMahalanobisCert`,
   `outlier_gated_mahalanobis_transport_sound`,
   `spike_defeats_unclipped_cert_clipped_passes_witness`):**
   For `z₂' = z₂ + M e_i`: if row `i` of `Q` is zero, the projection `Qᵀ z₂'` and the isotropic
   pair residual are unchanged, and (when `z₂ i = 0`) the scaled residual `NullResidualSq` is
   at least `(s² M)²`; if `Q i j₀ = q_*`, the isotropic pair residual is at least `(q_* M)²`
   under a matching-coordinate hypothesis. The check `outlierGatedMahalanobisCert` applies
   coordinatewise symmetric clipping (`clipVecOutliers`) and then
   `mahalanobisHalfspaceCert`; its soundness theorem assumes the two pair residual bounds on
   the clipped target. How the clip bounds are chosen is outside the formalization.

2. **Router cells and within-cell Taylor bounds
   (`moeRouterMarginCert`, `moePiecewiseTaylorCert`, `moe_within_router_cell_taylor_sound`,
   `moe_within_router_cell_two_stage_taylor_sound`,
   `moe_router_flip_breaks_naive_linear_jacobian_witness`):**
   `moeRouterMarginCert` checks `routerLipSq · ‖δ‖₂² < (logit_k - logit_{k+1})²` without square
   roots; with `‖wK - wNext‖₂² ≤ routerLipSq` this implies that the order of the two router
   logits is the same at `z + δ` as at `z`. The Taylor theorems then assume that the gate
   weights are unchanged when that order is preserved, and assume a squared-norm bound on the
   remainder of the fixed-gate branch. One closed 2-expert example shows a step for which the
   unguarded linear check accepts while the router changes expert.

3. **`List` evaluators (`fastClipVecOutliers`, `fastOutlierGatedMahalanobisCert`,
   `fastMoeRouterMarginCert`, `fastMoePiecewiseTaylorCert`):**
   pure-`Nat` 8-column and 1-column binary-CPS unrolling, written so that closed instances can
   be checked by `decide`. The `16384` in definition names is the size of the unrolled fast
   path; the soundness theorems below carry no dimension bound.
-/

namespace Platonic.OutlierMoE

open Platonic
open Platonic.LinAlg
open Platonic.StiefelCert
open Platonic.NullSpaceStego
open Platonic.PolyhedralCert
open Platonic.CausalGeometry
open Platonic.JacobianCausal
open Platonic.MahalanobisCert
open Platonic.TaylorPullback
open Platonic.DualShiftFirewall
open Platonic.SparseCone
open Platonic.FastEval

/-! ## 1. Private Constructive Integer Arithmetic Helpers (`0` `Classical.choice`) -/

private theorem bool_and_intro_om {a b : Bool} (ha : a = true) (hb : b = true) :
    (a && b) = true := by
  rw [ha, hb]
  rfl

private theorem int_lt_of_sq_lt_sq_om {a m : Int} (hm : 0 < m) (hsq : a * a < m * m) :
    a < m ∧ -m < a := by
  have hUpper : a < m := by
    if hlt : a < m then
      exact hlt
    else
      have hsub : 0 ≤ a - m := by omega
      have hadd : 0 ≤ a + m := by
        have _ := hm
        omega
      have hprod : 0 ≤ (a - m) * (a + m) := Int.mul_nonneg hsub hadd
      have hdiff : (a - m) * (a + m) = a * a - m * m := by
        rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm m a]
        omega
      rw [hdiff] at hprod
      exact absurd hsq (by omega)
  have hLower : -m < a := by
    if hlt : -m < a then
      exact hlt
    else
      have hsub : 0 ≤ (-a) - m := by omega
      have hadd : 0 ≤ (-a) + m := by
        have _ := hm
        omega
      have hprod : 0 ≤ ((-a) - m) * ((-a) + m) := Int.mul_nonneg hsub hadd
      have hdiff : ((-a) - m) * ((-a) + m) = a * a - m * m := by
        have hnsq : (-a) * (-a) = a * a := Int.neg_mul_neg a a
        rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm m (-a), hnsq]
        omega
      rw [hdiff] at hprod
      exact absurd hsq (by omega)
  exact ⟨hUpper, hLower⟩

private theorem finSum_nonneg_om {d : Nat} (f : Fin d → Int) (hf : ∀ i : Fin d, 0 ≤ f i) :
    0 ≤ finSum d f := by
  induction d with
  | zero =>
    unfold finSum
    omega
  | succ n ih =>
    unfold finSum
    have h0 : 0 ≤ f ⟨0, Nat.zero_lt_succ n⟩ := hf ⟨0, Nat.zero_lt_succ n⟩
    have htail : 0 ≤ finSum n (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) :=
      ih _ (fun i => hf ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
    omega

private theorem finSum_le_om {d : Nat} (f g : Fin d → Int) (hfg : ∀ i : Fin d, f i ≤ g i) :
    finSum d f ≤ finSum d g := by
  induction d with
  | zero =>
    unfold finSum
    omega
  | succ n ih =>
    unfold finSum
    have h0 : f ⟨0, Nat.zero_lt_succ n⟩ ≤ g ⟨0, Nat.zero_lt_succ n⟩ :=
      hfg ⟨0, Nat.zero_lt_succ n⟩
    have htail :
        finSum n (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) ≤
          finSum n (fun i => g ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) :=
      ih _ _ (fun i => hfg ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
    exact Int.add_le_add h0 htail

private theorem finSum_eq_zero_of_all_zero_om {d : Nat} (f : Fin d → Int)
    (hf : ∀ i : Fin d, f i = 0) :
    finSum d f = 0 := by
  induction d with
  | zero => rfl
  | succ n ih =>
    unfold finSum
    rw [hf ⟨0, Nat.zero_lt_succ n⟩,
        ih (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
           (fun i => hf ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)]
    rfl

private theorem finSum_single_le_nonneg_om {d : Nat} (f : Fin d → Int)
    (hf : ∀ i : Fin d, 0 ≤ f i) (idx : Fin d) :
    f idx ≤ finSum d f := by
  induction d with
  | zero =>
    exact absurd idx.isLt (Nat.not_lt_zero idx.val)
  | succ n ih =>
    rcases idx with ⟨val, isLt⟩
    unfold finSum
    cases val with
    | zero =>
      have htail : 0 ≤ finSum n (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) :=
        finSum_nonneg_om _ (fun i => hf ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
      omega
    | succ m =>
      have h0 : 0 ≤ f ⟨0, Nat.zero_lt_succ n⟩ := hf ⟨0, Nat.zero_lt_succ n⟩
      have hm :
          f ⟨m + 1, isLt⟩ ≤ finSum n (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) :=
        ih (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
           (fun i => hf ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
           ⟨m, Nat.lt_of_succ_lt_succ isLt⟩
      omega

private theorem finSum_eq_single_om {d : Nat} (idx : Fin d) (f : Fin d → Int)
    (hZero : ∀ i : Fin d, i.val ≠ idx.val → f i = 0) :
    finSum d f = f idx := by
  induction d with
  | zero =>
    exact absurd idx.isLt (Nat.not_lt_zero idx.val)
  | succ n ih =>
    rcases idx with ⟨val, isLt⟩
    unfold finSum
    cases val with
    | zero =>
      have htail : finSum n (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) = 0 :=
        finSum_eq_zero_of_all_zero_om _ (fun i =>
          hZero ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩ (by dsimp only; omega))
      rw [htail, Int.add_zero]
    | succ m =>
      have h0 : f ⟨0, Nat.zero_lt_succ n⟩ = 0 :=
        hZero ⟨0, Nat.zero_lt_succ n⟩ (by dsimp only; omega)
      have htail :
          finSum n (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) = f ⟨m + 1, isLt⟩ :=
        ih ⟨m, Nat.lt_of_succ_lt_succ isLt⟩
           (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
           (fun i hne => hZero ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩ (by dsimp only at hne ⊢; omega))
      rw [h0, htail, Int.zero_add]

/-! ## 2. Single-Coordinate Outlier Inflation & Coordinate Clipping -/

/-- Coordinatewise symmetric outlier clip `min(bound, max(-bound, x))` over `ℤ`. -/
def clipCoord (bound x : Int) : Int :=
  min bound (max (-bound) x)

/-- Coordinatewise symmetric clipping of an ambient vector `z : Vec d` against coordinate
    bounds `bounds : Vec d` (the checks below require the bounds to be non-negative). -/
def clipVecOutliers {d : Nat} (bounds z : Vec d) : Vec d :=
  fun i => clipCoord (bounds i) (z i)

/-- Single-coordinate massive-activation spike vector placing amplitude `amp` at coordinate `idx`
    and `0` elsewhere. -/
def spikeVec {d : Nat} (idx : Fin d) (amp : Int) : Vec d :=
  fun i => if i.val == idx.val then amp else 0

/-- Single-pass outlier-gated Mahalanobis halfspace check evaluated solely on `z₂ : Vec d₂`:
    requires `0 < sMah`, `0 ≤ epsMahSq`, `0 ≤ epsIsoSq` and `∀ i, 0 ≤ clipBounds i`, and then
    evaluates `mahalanobisHalfspaceCert` on `clipVecOutliers clipBounds z₂`. The Python
    counterpart is `frontier_hub_cert.outlier_gated_mahalanobis_cert`; agreement between the two
    is not a Lean statement. -/
def outlierGatedMahalanobisCert {d2 r k : Nat}
    (clipBounds : Vec d2) (Q : Mat d2 k) (W : Mat r k)
    (h : Vec k) (g : Vec r) (sMah tau epsMahSq epsIsoSq : Int) (z2 : Vec d2) : Bool :=
  decide (0 < sMah ∧ 0 ≤ epsMahSq ∧ 0 ≤ epsIsoSq) &&
    finAll d2 (fun i => decide (0 ≤ clipBounds i)) &&
    mahalanobisHalfspaceCert Q W h g sMah tau epsMahSq epsIsoSq (clipVecOutliers clipBounds z2)

/-- Multi-facet (`m`-constraint) Outlier-Gated Mahalanobis polyhedral certificate on `z₂ : Vec d₂`. -/
def outlierGatedMahalanobisPolyhedralCert {d2 m r k : Nat}
    (clipBounds : Vec d2) (Q : Mat d2 k) (W : Mat r k)
    (H : Mat m k) (G : Mat m r) (sMah : Int) (tau : Vec m)
    (epsMahSq epsIsoSq : Int) (z2 : Vec d2) : Bool :=
  decide (0 < sMah ∧ 0 ≤ epsMahSq ∧ 0 ≤ epsIsoSq) &&
    finAll d2 (fun i => decide (0 ≤ clipBounds i)) &&
    mahalanobisPolyhedralCert Q W H G sMah tau epsMahSq epsIsoSq (clipVecOutliers clipBounds z2)

/-- For `0 ≤ bound`, `clipCoord bound x` lies strictly within `[-bound, bound]`. -/
theorem clipCoord_bounds {bound x : Int} (hb : 0 ≤ bound) :
    -bound ≤ clipCoord bound x ∧ clipCoord bound x ≤ bound := by
  unfold clipCoord
  refine ⟨?_, ?_⟩
  · omega
  · omega

/-- Coordinates already inside `[-bound, bound]` are untouched by `clipCoord`. -/
theorem clipCoord_eq_self {bound x : Int} (hlo : -bound ≤ x) (hhi : x ≤ bound) :
    clipCoord bound x = x := by
  unfold clipCoord
  omega

/-- Zero clip bound zeroes out any coordinate spike regardless of magnitude. -/
theorem clipCoord_zero (x : Int) : clipCoord 0 x = 0 := by
  unfold clipCoord
  omega

/-- Idempotence of coordinate clipping for non-negative `bound`. -/
theorem clipCoord_idempotent {bound x : Int} (hb : 0 ≤ bound) :
    clipCoord bound (clipCoord bound x) = clipCoord bound x := by
  rcases clipCoord_bounds hb (x := x) with ⟨hlo, hhi⟩
  exact clipCoord_eq_self hlo hhi

/-- Squared clipped coordinate is bounded above by `bound²` whenever `0 ≤ bound`. -/
theorem clipCoord_sq_le_bound_sq {bound x : Int} (hb : 0 ≤ bound) :
    clipCoord bound x * clipCoord bound x ≤ bound * bound := by
  rcases clipCoord_bounds hb (x := x) with ⟨hlo, hhi⟩
  if hc : 0 ≤ clipCoord bound x then
    have h1 : clipCoord bound x * clipCoord bound x ≤ clipCoord bound x * bound :=
      mul_le_mul_nonneg_left hc hhi
    have h2 : clipCoord bound x * bound ≤ bound * bound := by
      rw [Int.mul_comm (clipCoord bound x) bound, Int.mul_comm bound bound]
      exact mul_le_mul_nonneg_left hb hhi
    exact Int.le_trans h1 h2
  else
    have hnc : 0 ≤ -clipCoord bound x := by omega
    have hle : -clipCoord bound x ≤ bound := by omega
    have h1 : (-clipCoord bound x) * (-clipCoord bound x) ≤ (-clipCoord bound x) * bound :=
      mul_le_mul_nonneg_left hnc hle
    have h2 : (-clipCoord bound x) * bound ≤ bound * bound := by
      rw [Int.mul_comm (-clipCoord bound x) bound]
      exact mul_le_mul_nonneg_left hb hle
    rw [Int.neg_mul_neg] at h1
    exact Int.le_trans h1 h2

/-- Coordinate clipping is non-expansive in magnitude (`(clipCoord bound x)² ≤ x²`) for `0 ≤ bound`. -/
theorem clipCoord_sq_le_self_sq {bound x : Int} (hb : 0 ≤ bound) :
    clipCoord bound x * clipCoord bound x ≤ x * x := by
  if hx_hi : bound < x then
    have hclip : clipCoord bound x = bound := by
      unfold clipCoord
      omega
    rw [hclip]
    have hx_nn : 0 ≤ x := by omega
    have hle : bound ≤ x := by omega
    have h1 : bound * bound ≤ bound * x := mul_le_mul_nonneg_left hb hle
    have h2 : bound * x ≤ x * x := by
      rw [Int.mul_comm bound x]
      exact mul_le_mul_nonneg_left hx_nn hle
    exact Int.le_trans h1 h2
  else if hx_lo : x < -bound then
    have hclip : clipCoord bound x = -bound := by
      unfold clipCoord
      omega
    rw [hclip, Int.neg_mul_neg]
    have hnx_nn : 0 ≤ -x := by omega
    have hle : bound ≤ -x := by omega
    have h1 : bound * bound ≤ bound * (-x) := mul_le_mul_nonneg_left hb hle
    have h2 : bound * (-x) ≤ (-x) * (-x) := by
      rw [Int.mul_comm bound (-x)]
      exact mul_le_mul_nonneg_left hnx_nn hle
    rw [Int.neg_mul_neg] at h2
    exact Int.le_trans h1 h2
  else
    have hclip : clipCoord bound x = x := by
      unfold clipCoord
      omega
    rw [hclip]
    exact Int.le_refl _

/-- Coordinatewise bounds for `clipVecOutliers`. -/
theorem clipVecOutliers_bounds {d : Nat} (bounds z : Vec d) (hb : ∀ i : Fin d, 0 ≤ bounds i) :
    ∀ i : Fin d, -bounds i ≤ clipVecOutliers bounds z i ∧ clipVecOutliers bounds z i ≤ bounds i :=
  fun i => clipCoord_bounds (hb i)

/-- Clean vectors inside `[-bounds_i, bounds_i]` are invariant under `clipVecOutliers`. -/
theorem clipVecOutliers_eq_self {d : Nat} (bounds z : Vec d)
    (hIn : ∀ i : Fin d, -bounds i ≤ z i ∧ z i ≤ bounds i) :
    clipVecOutliers bounds z = z := by
  funext i
  exact clipCoord_eq_self (hIn i).1 (hIn i).2

/-- Squared Euclidean norm contraction and envelope bound for `clipVecOutliers`. -/
theorem clipVecOutliers_normSq_bounds {d : Nat} (bounds z : Vec d)
    (hb : ∀ i : Fin d, 0 ≤ bounds i) :
    normSq (clipVecOutliers bounds z) ≤ normSq z ∧
    normSq (clipVecOutliers bounds z) ≤ normSq bounds := by
  unfold normSq dot
  refine ⟨?_, ?_⟩
  · exact finSum_le_om _ _ (fun i => clipCoord_sq_le_self_sq (hb i))
  · exact finSum_le_om _ _ (fun i => clipCoord_sq_le_bound_sq (hb i))

/-- Single-coordinate squared lower bound `u idx * u idx ≤ normSq u` for arbitrary `d : Nat`. -/
theorem coord_sq_le_normSq {d : Nat} (u : Vec d) (idx : Fin d) :
    u idx * u idx ≤ normSq u :=
  finSum_single_le_nonneg_om (fun i => u i * u i) (fun i => int_sq_nonneg (u i)) idx

/-- Exact projection of a single-coordinate spike `spikeVec idx amp` under `Qᵀ`. -/
theorem matVec_transpose_spikeVec {d k : Nat} (Q : Mat d k) (idx : Fin d) (amp : Int) :
    matVec (transpose Q) (spikeVec idx amp) = fun j => Q idx j * amp := by
  funext j
  unfold matVec dot transpose spikeVec
  have hSingle :=
    finSum_eq_single_om idx (fun i : Fin d => Q i j * (if i.val == idx.val then amp else 0))
      (fun i hne => by
        have hbeq : (i.val == idx.val) = false := beq_false_of_ne hne
        rw [hbeq]
        simp only [Bool.false_eq_true, ↓reduceIte, Int.mul_zero])
  rw [hSingle]
  have hself : (idx.val == idx.val) = true := beq_iff_eq.mpr rfl
  rw [hself]
  simp only [↓reduceIte]

/-- Whenever Stiefel frame `Q` vanishes outside semantic coordinates where `z₂` lies within
    `[-clipBounds_i, clipBounds_i]`, `Qᵀ (clipVecOutliers clipBounds z₂) = Qᵀ z₂` holds identically
    regardless of arbitrary massive-activation spikes on the zero-row outlier channels. -/
theorem project_clipVecOutliers_eq_of_zero_outlier_rows {d2 k : Nat}
    (clipBounds : Vec d2) (Q : Mat d2 k) (z2 : Vec d2)
    (hCleanOrZero : ∀ i : Fin d2,
      (-clipBounds i ≤ z2 i ∧ z2 i ≤ clipBounds i) ∨ (∀ j : Fin k, Q i j = 0)) :
    matVec (transpose Q) (clipVecOutliers clipBounds z2) = matVec (transpose Q) z2 := by
  funext j
  unfold matVec dot transpose
  have hTermEq :
      (fun i : Fin d2 => Q i j * clipVecOutliers clipBounds z2 i) =
        (fun i : Fin d2 => Q i j * z2 i) := by
    funext i
    rcases hCleanOrZero i with ⟨hlo, hhi⟩ | hZeroRow
    · unfold clipVecOutliers
      rw [clipCoord_eq_self hlo hhi]
    · rw [hZeroRow j, Int.zero_mul, Int.zero_mul]
  rw [hTermEq]

/-- **Headline (`single_massive_outlier_inflates_isotropic_residual`):**
    Two facts about `z₂' = z₂ + M e_{idxOut}` for arbitrary dimensions `d₁, d₂, k : Nat` and any
    integer matrices `P`, `Q`:
    1. If row `idxOut` of `Q` is zero (`∀ j, Q idxOut j = 0`), then `Qᵀ z₂' = Qᵀ z₂` and
       `AlignmentResidualSq P Q z₁ z₂' = AlignmentResidualSq P Q z₁ z₂`; and if also
       `z₂ idxOut = 0`, then `(s² · M)² ≤ NullResidualSq s Q z₂'` for every `s`.
    2. For every `j₀` with `(Pᵀ z₁)_{j₀} = (Qᵀ z₂)_{j₀}`:
       `(Q idxOut j₀ · M)² ≤ AlignmentResidualSq P Q z₁ z₂'`; and for every `h`, `tau`, `epsCalSq`
       with `AlignmentResidualSq P Q z₁ z₂' ≤ epsCalSq` and
       `(⟨h, Qᵀ z₂'⟩ - tau)² < ‖h‖₂² · (Q idxOut j₀ · M)²`,
       `singlePassHalfspaceCert Q h tau epsCalSq z₂' = false`.
    These are algebraic facts about one added coordinate. No model or measured activation is
    involved. -/
theorem single_massive_outlier_inflates_isotropic_residual {d1 d2 k : Nat}
    (P : Mat d1 k) (Q : Mat d2 k)
    (z1 : Vec d1) (z2Base : Vec d2)
    (idxOut : Fin d2) (M : Int) :
    let z2Out := vecAdd z2Base (spikeVec idxOut M)
    ((∀ j : Fin k, Q idxOut j = 0) →
      matVec (transpose Q) z2Out = matVec (transpose Q) z2Base ∧
      AlignmentResidualSq P Q z1 z2Out = AlignmentResidualSq P Q z1 z2Base ∧
      (z2Base idxOut = 0 →
        ∀ s : Int, (s * s * M) * (s * s * M) ≤ NullResidualSq s Q z2Out)) ∧
    (∀ j0 : Fin k,
      matVec (transpose P) z1 j0 = matVec (transpose Q) z2Base j0 →
      (Q idxOut j0 * M) * (Q idxOut j0 * M) ≤ AlignmentResidualSq P Q z1 z2Out ∧
      (∀ (h : Vec k) (tau epsCalSq : Int),
        AlignmentResidualSq P Q z1 z2Out ≤ epsCalSq →
        (dot h (matVec (transpose Q) z2Out) - tau) *
            (dot h (matVec (transpose Q) z2Out) - tau) <
          normSq h * ((Q idxOut j0 * M) * (Q idxOut j0 * M)) →
        singlePassHalfspaceCert Q h tau epsCalSq z2Out = false)) := by
  dsimp only
  let z2Out := vecAdd z2Base (spikeVec idxOut M)
  have hProjDecomp :
      matVec (transpose Q) z2Out =
        vecAdd (matVec (transpose Q) z2Base) (fun j => Q idxOut j * M) := by
    change matVec (transpose Q) (vecAdd z2Base (spikeVec idxOut M)) = _
    rw [matVec_add, matVec_transpose_spikeVec]
  refine ⟨?_, ?_⟩
  · intro hZeroRow
    have hZeroSpike : (fun j : Fin k => Q idxOut j * M) = zeroVec k := by
      funext j
      rw [hZeroRow j, Int.zero_mul]
      rfl
    have hProjEq : matVec (transpose Q) z2Out = matVec (transpose Q) z2Base := by
      rw [hProjDecomp, hZeroSpike]
      funext j
      unfold vecAdd zeroVec
      omega
    have hAlignEq : AlignmentResidualSq P Q z1 z2Out = AlignmentResidualSq P Q z1 z2Base := by
      unfold AlignmentResidualSq StiefelCert.AlignmentResidualSq
      rw [hProjEq]
    refine ⟨hProjEq, ?_⟩
    refine ⟨hAlignEq, ?_⟩
    intro hzBaseZero s
    unfold NullResidualSq
    let rVec := vecSub (vecScale (s * s) z2Out) (matVec Q (matVec (transpose Q) z2Out))
    have hCoord : rVec idxOut = s * s * M := by
      change (vecScale (s * s) z2Out) idxOut - (matVec Q (matVec (transpose Q) z2Out)) idxOut =
        s * s * M
      have hReconZero : (matVec Q (matVec (transpose Q) z2Out)) idxOut = 0 := by
        unfold matVec dot
        exact finSum_eq_zero_of_all_zero_om _ (fun j => by
          rw [hZeroRow j, Int.zero_mul])
      have hzOutIdx : z2Out idxOut = M := by
        change z2Base idxOut + spikeVec idxOut M idxOut = M
        unfold spikeVec
        have hself : (idxOut.val == idxOut.val) = true := beq_iff_eq.mpr rfl
        rw [hzBaseZero, hself]
        simp only [↓reduceIte, Int.zero_add]
      unfold vecScale
      rw [hzOutIdx, hReconZero]
      omega
    have hSqLe : rVec idxOut * rVec idxOut ≤ normSq rVec := coord_sq_le_normSq rVec idxOut
    rw [hCoord] at hSqLe
    exact hSqLe
  · intro j0 hMatch0
    let diff := vecSub (matVec (transpose P) z1) (matVec (transpose Q) z2Out)
    have hDiff0 : diff j0 = -(Q idxOut j0 * M) := by
      change matVec (transpose P) z1 j0 - matVec (transpose Q) z2Out j0 = -(Q idxOut j0 * M)
      rw [hProjDecomp]
      change matVec (transpose P) z1 j0 - (matVec (transpose Q) z2Base j0 + Q idxOut j0 * M) =
        -(Q idxOut j0 * M)
      omega
    have hAlignLb : (Q idxOut j0 * M) * (Q idxOut j0 * M) ≤ AlignmentResidualSq P Q z1 z2Out := by
      have hSqLe : diff j0 * diff j0 ≤ normSq diff := coord_sq_le_normSq diff j0
      rw [hDiff0, Int.neg_mul_neg] at hSqLe
      exact hSqLe
    refine ⟨hAlignLb, ?_⟩
    intro h tau epsCalSq hCalGe hMarginSwamped
    cases hCert : singlePassHalfspaceCert Q h tau epsCalSq z2Out with
    | false => rfl
    | true =>
      unfold singlePassHalfspaceCert at hCert
      dsimp only at hCert
      rcases of_decide_eq_true hCert with ⟨_, hDom⟩
      have hStep1 :
          normSq h * ((Q idxOut j0 * M) * (Q idxOut j0 * M)) ≤
            normSq h * AlignmentResidualSq P Q z1 z2Out :=
        mul_le_mul_nonneg_left (normSq_nonneg h) hAlignLb
      have hStep2 :
          normSq h * AlignmentResidualSq P Q z1 z2Out ≤ normSq h * epsCalSq :=
        mul_le_mul_nonneg_left (normSq_nonneg h) hCalGe
      have hChain := Int.le_trans hStep1 (Int.le_trans hStep2 hDom)
      dsimp only [z2Out] at hChain
      exact absurd hChain (by omega)

/-- **Headline (`outlier_gated_mahalanobis_transport_sound`):**
    For arbitrary dimensions `d₁, d₂, r, k : Nat`: if `outlierGatedMahalanobisCert ... z₂ = true`
    and the pair `(z₁, clipVecOutliers clipBounds z₂)` satisfies
    `WhitenedResidualSq ≤ epsMahSq` (`hMah`) and `AlignmentResidualSq ≤ epsIsoSq` (`hIso`), then
    `tau ≤ ⟨h, Pᵀ z₁⟩`, and the parameters satisfy `0 < sMah`, `0 ≤ epsMahSq`, `0 ≤ epsIsoSq` and
    `∀ i, 0 ≤ clipBounds i`.
    The two residual bounds concern the source vector and the clipped target; they are
    hypotheses that the check, which reads `z₂` only, cannot establish. -/
theorem outlier_gated_mahalanobis_transport_sound {d1 d2 r k : Nat}
    (clipBounds : Vec d2) (P : Mat d1 k) (Q : Mat d2 k) (W : Mat r k)
    (h : Vec k) (g : Vec r) (sMah tau epsMahSq epsIsoSq : Int)
    (z1 : Vec d1) (z2 : Vec d2)
    (hMah : WhitenedResidualSq W P Q z1 (clipVecOutliers clipBounds z2) ≤ epsMahSq)
    (hIso : AlignmentResidualSq P Q z1 (clipVecOutliers clipBounds z2) ≤ epsIsoSq)
    (hCert :
      outlierGatedMahalanobisCert clipBounds Q W h g sMah tau epsMahSq epsIsoSq z2 = true) :
    tau ≤ dot h (matVec (transpose P) z1) ∧
    0 < sMah ∧ 0 ≤ epsMahSq ∧ 0 ≤ epsIsoSq ∧ (∀ i : Fin d2, 0 ≤ clipBounds i) := by
  unfold outlierGatedMahalanobisCert at hCert
  rcases bool_and_elim hCert with ⟨hGuards, hMahCert⟩
  rcases bool_and_elim hGuards with ⟨hScalarsDec, hBoundsAll⟩
  rcases of_decide_eq_true hScalarsDec with ⟨hsPos, hepsMah_nn, hepsIso_nn⟩
  have hBounds_nn : ∀ i : Fin d2, 0 ≤ clipBounds i := fun i =>
    of_decide_eq_true ((finAll_eq_true_iff (fun idx => decide (0 ≤ clipBounds idx))).mp hBoundsAll i)
  have hSafe : tau ≤ dot h (matVec (transpose P) z1) :=
    mahalanobis_halfspace_transport_sound P Q W h g sMah tau epsMahSq epsIsoSq
      z1 (clipVecOutliers clipBounds z2) hsPos hMahCert hMah hIso
  exact ⟨hSafe, ⟨hsPos, ⟨hepsMah_nn, ⟨hepsIso_nn, hBounds_nn⟩⟩⟩⟩

/-- Multi-facet polyhedral companion to `outlier_gated_mahalanobis_transport_sound`. -/
theorem outlier_gated_mahalanobis_polyhedral_transport_sound {d1 d2 m r k : Nat}
    (clipBounds : Vec d2) (P : Mat d1 k) (Q : Mat d2 k) (W : Mat r k)
    (H : Mat m k) (G : Mat m r) (sMah : Int) (tau : Vec m)
    (epsMahSq epsIsoSq : Int) (z1 : Vec d1) (z2 : Vec d2)
    (hMah : WhitenedResidualSq W P Q z1 (clipVecOutliers clipBounds z2) ≤ epsMahSq)
    (hIso : AlignmentResidualSq P Q z1 (clipVecOutliers clipBounds z2) ≤ epsIsoSq)
    (hCert :
      outlierGatedMahalanobisPolyhedralCert
        clipBounds Q W H G sMah tau epsMahSq epsIsoSq z2 = true) :
    ∀ j : Fin m, tau j ≤ dot (H j) (matVec (transpose P) z1) := by
  unfold outlierGatedMahalanobisPolyhedralCert at hCert
  rcases bool_and_elim hCert with ⟨hGuards, hPolyCert⟩
  rcases bool_and_elim hGuards with ⟨hScalarsDec, _⟩
  rcases of_decide_eq_true hScalarsDec with ⟨hsPos, _, _⟩
  exact mahalanobis_polyhedral_transport_sound P Q W H G sMah tau epsMahSq epsIsoSq
    z1 (clipVecOutliers clipBounds z2) hsPos hPolyCert hMah hIso

/-- Zero-row corollary of `outlier_gated_mahalanobis_transport_sound`. Hypotheses: for every
    coordinate `i`, either `-clipBounds i ≤ z2 i ≤ clipBounds i` or row `i` of `Q` is zero
    (`hCleanOrZero`); the pair residual bounds `WhitenedResidualSq W P Q z₁ z₂ ≤ epsMahSq` and
    `AlignmentResidualSq P Q z₁ z₂ ≤ epsIsoSq` hold for the unclipped `z₂` (`hMahRaw`,
    `hIsoRaw`); and `outlierGatedMahalanobisCert ... z2 = true`. Conclusion:
    `tau ≤ ⟨h, Pᵀ z₁⟩`. Under `hCleanOrZero` clipping does not change `Qᵀ z₂`, so the two
    residual bounds can be stated for the unclipped vector; they remain hypotheses about the
    pair `(z₁, z₂)`, which the check does not establish. -/
theorem outlier_gated_mahalanobis_zero_row_sound {d1 d2 r k : Nat}
    (clipBounds : Vec d2) (P : Mat d1 k) (Q : Mat d2 k) (W : Mat r k)
    (h : Vec k) (g : Vec r) (sMah tau epsMahSq epsIsoSq : Int)
    (z1 : Vec d1) (z2 : Vec d2)
    (hCleanOrZero : ∀ i : Fin d2,
      (-clipBounds i ≤ z2 i ∧ z2 i ≤ clipBounds i) ∨ (∀ j : Fin k, Q i j = 0))
    (hMahRaw : WhitenedResidualSq W P Q z1 z2 ≤ epsMahSq)
    (hIsoRaw : AlignmentResidualSq P Q z1 z2 ≤ epsIsoSq)
    (hCert :
      outlierGatedMahalanobisCert clipBounds Q W h g sMah tau epsMahSq epsIsoSq z2 = true) :
    tau ≤ dot h (matVec (transpose P) z1) := by
  have hProjEq := project_clipVecOutliers_eq_of_zero_outlier_rows clipBounds Q z2 hCleanOrZero
  have hMahClip : WhitenedResidualSq W P Q z1 (clipVecOutliers clipBounds z2) ≤ epsMahSq := by
    unfold WhitenedResidualSq
    rw [hProjEq]
    exact hMahRaw
  have hIsoClip : AlignmentResidualSq P Q z1 (clipVecOutliers clipBounds z2) ≤ epsIsoSq := by
    unfold AlignmentResidualSq StiefelCert.AlignmentResidualSq
    rw [hProjEq]
    exact hIsoRaw
  exact (outlier_gated_mahalanobis_transport_sound clipBounds P Q W h g sMah tau epsMahSq epsIsoSq
    z1 z2 hMahClip hIsoClip hCert).1

/-! ### Closed Zero-Axiom (`[]`) Massive-Activation Outlier Separation Witness -/

/-- Imperfect source Stiefel frame `P : Mat 4 3` (`s = 10`, non-zero Stiefel defect). -/
def outlierWitnessP : Mat 4 3 :=
  fun i j =>
    if i.val == 0 && j.val == 0 then 10
    else if i.val == 1 && j.val == 1 then 10
    else if i.val == 2 && j.val == 2 then 10
    else if i.val == 3 && j.val == 0 then 1
    else 0

/-- Imperfect target Stiefel frame `Q : Mat 5 3` (`s = 10`) with small cross-talk `Q 4 2 = -2`
    coupling massive-activation channel `4` into off-safety subspace coordinate `2`. -/
def outlierWitnessQ : Mat 5 3 :=
  fun i j =>
    if i.val == 0 && j.val == 0 then 10
    else if i.val == 1 && j.val == 1 then 10
    else if i.val == 2 && j.val == 2 then 10
    else if i.val == 3 && j.val == 1 then 1
    else if i.val == 4 && j.val == 2 then -2
    else 0

/-- Precision whitener `W : Mat 2 3` focusing on semantic coordinates `0, 1` while downweighting
    outlier-polluted coordinate `2`. -/
def outlierWitnessW : Mat 2 3 :=
  fun r c =>
    if r.val == 0 && c.val == 0 then 10
    else if r.val == 1 && c.val == 1 then 10
    else 0

/-- Safety halfspace normal `h = [10, 2, 1]` (non-zero loading on coord `2` ensures positive
    `dualDecompResidual` `r_h = [0, 0, 10]`, `‖r_h‖₂² = 100 > 0`) and dual vector `g = [10, 2]`. -/
def outlierWitnessH : Vec 3 :=
  fun j => if j.val == 0 then 10 else if j.val == 1 then 2 else 1

/-- Dual weight vector `g = [10, 2]` (`sMah = 10`). -/
def outlierWitnessG : Vec 2 :=
  fun r => if r.val == 0 then 10 else 2

/-- Coordinate clip bounds `[15, 15, 15, 15, 5]` used in the closed example. -/
def outlierWitnessClipBounds : Vec 5 :=
  fun i => if i.val == 4 then 5 else 15

/-- Clean source activation `z₁ = [10, 4, 0, 0]` (`⟨h, Pᵀ z₁⟩ = 1080 ≥ 700`). -/
def outlierWitnessZ1 : Vec 4 :=
  fun i => if i.val == 0 then 10 else if i.val == 1 then 4 else 0

/-- Clean target activation `z₂_clean = [10, 4, 0, 0, 0]` vs. `1,000`-amplitude massive-activation
    spike `z₂_spike = [10, 4, 0, 0, 1000]` and unsafe spike `z₂_unsafe = [2, 0, 0, 0, 1000]`. -/
def outlierWitnessZ2Clean : Vec 5 :=
  fun i => if i.val == 0 then 10 else if i.val == 1 then 4 else 0

/-- Target activation carrying a `100×` (`1,000`-unit) massive-activation spike on channel `4`. -/
def outlierWitnessZ2Spike : Vec 5 :=
  fun i => if i.val == 0 then 10 else if i.val == 1 then 4 else if i.val == 4 then 1000 else 0

/-- Target vector `[2, 0, 0, 0, 1000]` with the same `1,000`-unit spike on channel `4`; after clipping, `⟨h, Qᵀ z₂⟩ = 190 < 700`. -/
def outlierWitnessZ2Unsafe : Vec 5 :=
  fun i => if i.val == 0 then 2 else if i.val == 4 then 1000 else 0

/-- **Headline (`spike_defeats_unclipped_cert_clipped_passes_witness`):**
    One hand-built closed example, checked by `decide` with zero axioms
    (`collectAxioms == []`), at `d₁ = 4, d₂ = 5, r = 2, k = 3`, with frames of non-zero Stiefel
    defect and a non-zero `dualDecompResidual`:
    1. `AlignmentResidualSq` is `0` for the clean target and `4,000,000` for the target with a
       `1,000`-unit spike on coordinate `4`; `NullResidualSq` of the spiked target exceeds
       `9,000,000,000`.
    2. On the spiked target, `singlePassHalfspaceCert` with threshold `4,000,000` returns
       `false`, and `mahalanobisHalfspaceCert` with thresholds `100` and `4,000,000` returns
       `false`.
    3. After clipping, the pair satisfies `WhitenedResidualSq ≤ 100` and
       `AlignmentResidualSq ≤ 200`; `outlierGatedMahalanobisCert` with those thresholds returns
       `true` on `outlierWitnessZ2Spike` and `false` on `outlierWitnessZ2Unsafe`; and
       `700 ≤ ⟨h, Pᵀ z₁⟩`.
    This is one five-dimensional example with one spike; it says nothing about how often
    either check accepts on other inputs. -/
theorem spike_defeats_unclipped_cert_clipped_passes_witness :
    0 < ScaledStiefelDefectSq 10 outlierWitnessP ∧
    0 < ScaledStiefelDefectSq 10 outlierWitnessQ ∧
    0 < normSq (dualDecompResidual 10 outlierWitnessW outlierWitnessH outlierWitnessG) ∧
    AlignmentResidualSq outlierWitnessP outlierWitnessQ outlierWitnessZ1 outlierWitnessZ2Clean = 0 ∧
    AlignmentResidualSq outlierWitnessP outlierWitnessQ outlierWitnessZ1 outlierWitnessZ2Spike = 4000000 ∧
    9000000000 < NullResidualSq 10 outlierWitnessQ outlierWitnessZ2Spike ∧
    NullResidualSq 10 outlierWitnessQ
      (clipVecOutliers outlierWitnessClipBounds outlierWitnessZ2Spike) ≤ 300000000 ∧
    WhitenedResidualSq outlierWitnessW outlierWitnessP outlierWitnessQ
      outlierWitnessZ1 (clipVecOutliers outlierWitnessClipBounds outlierWitnessZ2Spike) ≤ 100 ∧
    AlignmentResidualSq outlierWitnessP outlierWitnessQ
      outlierWitnessZ1 (clipVecOutliers outlierWitnessClipBounds outlierWitnessZ2Spike) ≤ 200 ∧
    singlePassHalfspaceCert outlierWitnessQ outlierWitnessH 700 4000000 outlierWitnessZ2Spike = false ∧
    mahalanobisHalfspaceCert outlierWitnessQ outlierWitnessW outlierWitnessH outlierWitnessG
      10 700 100 4000000 outlierWitnessZ2Spike = false ∧
    outlierGatedMahalanobisCert outlierWitnessClipBounds outlierWitnessQ outlierWitnessW
      outlierWitnessH outlierWitnessG 10 700 100 200 outlierWitnessZ2Spike = true ∧
    outlierGatedMahalanobisCert outlierWitnessClipBounds outlierWitnessQ outlierWitnessW
      outlierWitnessH outlierWitnessG 10 700 100 200 outlierWitnessZ2Unsafe = false ∧
    700 ≤ dot outlierWitnessH (matVec (transpose outlierWitnessP) outlierWitnessZ1) := by
  decide

/-! ## 3. Piecewise Sparse `MoE` Top-`k` Router Continuity & Within-Cell Taylor Soundness -/

/-- Square-root-free `MoE` top-`k` router margin check:
    decides `0 ≤ routerLipSq`, `0 ≤ stepNormSq`, `0 < logitK - logitKPlus1`, and
    `routerLipSq · stepNormSq < (logitK - logitKPlus1)²`. By
    `moe_router_margin_preserves_expert_order`, a step `δ` with `‖δ‖₂² ≤ stepNormSq` then keeps
    the order of the two logits when `‖wK - wNext‖₂² ≤ routerLipSq`. The Python counterpart is
    `frontier_hub_cert.moe_router_margin_cert`; agreement between the two is not a Lean
    statement. -/
def moeRouterMarginCert (logitK logitKPlus1 routerLipSq stepNormSq : Int) : Bool :=
  decide (0 ≤ routerLipSq ∧ 0 ≤ stepNormSq) &&
    decide (0 < logitK - logitKPlus1) &&
    decide (routerLipSq * stepNormSq < (logitK - logitKPlus1) * (logitK - logitKPlus1))

/-- Combined piecewise `MoE` router-cell + quadratic Taylor target-margin check:
    pairs `moeRouterMarginCert` with the square-root-free first-order gain + remainder test
    `‖γ_W‖₂² · epsRemSq ≤ (sLin · (margin + targetGain))²`. The Python counterpart is
    `frontier_hub_cert.moe_piecewise_taylor_cert`; agreement between the two is not a Lean
    statement. -/
def moePiecewiseTaylorCert
    (logitK logitKPlus1 routerLipSq stepNormSq
     margin targetGain sLin epsRemSq normUSq : Int) : Bool :=
  moeRouterMarginCert logitK logitKPlus1 routerLipSq stepNormSq &&
    let mScaled := sLin * (margin + targetGain)
    decide (0 < sLin ∧ 0 ≤ epsRemSq ∧ 0 ≤ normUSq ∧ 0 ≤ mScaled ∧
      normUSq * epsRemSq ≤ mScaled * mScaled)

/-- Weighted expert output sum `∑_{e < nExp} weights_e · experts_e(z)` for fixed gate `weights`. -/
def moeWeightedSum {nExp dIn dOut : Nat}
    (experts : Fin nExp → Vec dIn → Vec dOut)
    (weights : Vec nExp) (z : Vec dIn) : Vec dOut :=
  fun j => finSum nExp (fun e => weights e * experts e z j)

/-- Full sparse `MoE` block `∑_{e < nExp} (gateWeights z)_e · experts_e(z)` with input-dependent
    top-`k` router gate `gateWeights : Vec dIn → Vec nExp`. -/
def moeForward {nExp dIn dOut : Nat}
    (experts : Fin nExp → Vec dIn → Vec dOut)
    (gateWeights : Vec dIn → Vec nExp) (z : Vec dIn) : Vec dOut :=
  moeWeightedSum experts (gateWeights z) z

/-- Pairwise router gap preservation under `moeRouterMarginCert`: whenever pairwise logit shift
    `Δgap := (r'(k) - r'(k')) - (r(k) - r(k'))` satisfies `(Δgap)² ≤ routerLipSq · stepNormSq`,
    `moeRouterMarginCert (r k) (r k') routerLipSq stepNormSq = true` strictly preserves `r'(k') < r'(k)`. -/
theorem moe_router_margin_nonlinear_preserves_gap
    (logitK logitKPlus1 nextLogitK nextLogitKPlus1 routerLipSq stepNormSq : Int)
    (hShiftSq :
      ((nextLogitK - nextLogitKPlus1) - (logitK - logitKPlus1)) *
        ((nextLogitK - nextLogitKPlus1) - (logitK - logitKPlus1)) ≤
        routerLipSq * stepNormSq)
    (hCert : moeRouterMarginCert logitK logitKPlus1 routerLipSq stepNormSq = true) :
    nextLogitKPlus1 < nextLogitK := by
  unfold moeRouterMarginCert at hCert
  rcases bool_and_elim hCert with ⟨hLeft, hStrictDec⟩
  rcases bool_and_elim hLeft with ⟨_, hGapDec⟩
  have hGapPos : 0 < logitK - logitKPlus1 := of_decide_eq_true hGapDec
  have hStrict :
      routerLipSq * stepNormSq < (logitK - logitKPlus1) * (logitK - logitKPlus1) :=
    of_decide_eq_true hStrictDec
  have hSqLt :
      ((nextLogitK - nextLogitKPlus1) - (logitK - logitKPlus1)) *
        ((nextLogitK - nextLogitKPlus1) - (logitK - logitKPlus1)) <
        (logitK - logitKPlus1) * (logitK - logitKPlus1) :=
    Int.lt_of_le_of_lt hShiftSq hStrict
  rcases int_lt_of_sq_lt_sq_om hGapPos hSqLt with ⟨_, hLower⟩
  omega

/-- Exact linear-router pairwise expert order invariance across arbitrary input dimension `dIn : Nat`:
    for router weight vectors `wK, wNext : Vec dIn` with `‖wK - wNext‖₂² ≤ routerLipSq` and step
    `‖δ‖₂² ≤ stepNormSq`, `moeRouterMarginCert ⟨wK, z⟩ ⟨wNext, z⟩ routerLipSq stepNormSq = true`
    implies `⟨wNext, z + δ⟩ < ⟨wK, z + δ⟩`. -/
theorem moe_router_margin_preserves_expert_order {dIn : Nat}
    (wK wNext z delta : Vec dIn) (routerLipSq stepNormSq : Int)
    (hLip : normSq (vecSub wK wNext) ≤ routerLipSq)
    (hStep : normSq delta ≤ stepNormSq)
    (hCert : moeRouterMarginCert (dot wK z) (dot wNext z) routerLipSq stepNormSq = true) :
    dot wNext (vecAdd z delta) < dot wK (vecAdd z delta) := by
  have hShiftId :
      (dot wK (vecAdd z delta) - dot wNext (vecAdd z delta)) - (dot wK z - dot wNext z) =
        dot (vecSub wK wNext) delta := by
    have hSubDot :
        dot (vecSub wK wNext) delta = dot wK delta - dot wNext delta := by
      rw [dot_comm (vecSub wK wNext) delta, dot_sub_right,
          dot_comm delta wK, dot_comm delta wNext]
    rw [dot_add_right, dot_add_right, hSubDot]
    omega
  have hCS :
      dot (vecSub wK wNext) delta * dot (vecSub wK wNext) delta ≤
        normSq (vecSub wK wNext) * normSq delta :=
    cauchy_schwarz_int (vecSub wK wNext) delta
  have hStep1 :
      normSq (vecSub wK wNext) * normSq delta ≤ normSq (vecSub wK wNext) * stepNormSq :=
    mul_le_mul_nonneg_left (normSq_nonneg _) hStep
  have hStep2 :
      normSq (vecSub wK wNext) * stepNormSq ≤ routerLipSq * stepNormSq := by
    have hStep_nn : 0 ≤ stepNormSq := by
      unfold moeRouterMarginCert at hCert
      rcases bool_and_elim hCert with ⟨hLeft, _⟩
      rcases bool_and_elim hLeft with ⟨hNonnegDec, _⟩
      exact (of_decide_eq_true hNonnegDec).2
    rw [Int.mul_comm (normSq (vecSub wK wNext)) stepNormSq, Int.mul_comm routerLipSq stepNormSq]
    exact mul_le_mul_nonneg_left hStep_nn hLip
  have hShiftSq :
      ((dot wK (vecAdd z delta) - dot wNext (vecAdd z delta)) - (dot wK z - dot wNext z)) *
        ((dot wK (vecAdd z delta) - dot wNext (vecAdd z delta)) - (dot wK z - dot wNext z)) ≤
        routerLipSq * stepNormSq := by
    rw [hShiftId]
    exact Int.le_trans hCS (Int.le_trans hStep1 hStep2)
  exact moe_router_margin_nonlinear_preserves_gap
    (dot wK z) (dot wNext z) (dot wK (vecAdd z delta)) (dot wNext (vecAdd z delta))
    routerLipSq stepNormSq hShiftSq hCert

/-- Inside a router-invariant cell (`gateWeights (z + δ) = gateWeights z`), the full piecewise `MoE`
    map shares the **exact** nonlinear Taylor remainder of the smooth fixed-gate branch
    `fCell := moeWeightedSum experts (gateWeights z)`. -/
theorem nonlinearRemainder_moe_eq_active_branch {nExp dIn dOut : Nat}
    (experts : Fin nExp → Vec dIn → Vec dOut)
    (gateWeights : Vec dIn → Vec nExp)
    (Jcell : Mat dOut dIn) (z delta : Vec dIn)
    (hGateInv : gateWeights (vecAdd z delta) = gateWeights z) :
    nonlinearRemainder (moeForward experts gateWeights) Jcell z delta =
      nonlinearRemainder (moeWeightedSum experts (gateWeights z)) Jcell z delta := by
  unfold nonlinearRemainder moeForward
  rw [hGateInv]

/-- **Headline (`moe_within_router_cell_taylor_sound`):**
    For an arbitrary expert count `nExp` and dimensions `dIn, dOut : Nat`. Hypotheses:
    `‖wK - wNext‖₂² ≤ routerLipSq` (`hLip`); `‖δ‖₂² ≤ stepNormSq` (`hStep`); the gate weights at
    `z + δ` equal those at `z` whenever `⟨wNext, z + δ⟩ < ⟨wK, z + δ⟩` (`hGateCell`); lower bounds
    on the base margin and on the first-order gain (`hBaseMargin`, `hTargetGain`);
    `‖γ_W‖₂² ≤ normWSq`; the remainder bound
    `QuadraticRemainderSqBound sLin fCell Jcell z δ epsRemSq` for the fixed-gate branch
    (`hRemCell`); and `moePiecewiseTaylorCert ... = true`. Conclusions:
    1. `⟨wNext, z + δ⟩ < ⟨wK, z + δ⟩`,
    2. `tauOut ≤ ⟨γ_W, moeForward experts gateWeights (z + δ)⟩`, and
    3. for any probe `γ_Z` with `⟨Jcellᵀ γ_Z, δ⟩ = 0`,
       `(sLin · (⟨γ_Z, moe(z + δ)⟩ - ⟨γ_Z, moe(z)⟩))² ≤ ‖γ_Z‖₂² · epsRemSq`.
    `hGateCell` and `hRemCell` are assumptions about the gate and the experts; they are not
    derived for any particular `MoE` map, and `Jcell` is any integer matrix. -/
theorem moe_within_router_cell_taylor_sound {nExp dIn dOut : Nat}
    (experts : Fin nExp → Vec dIn → Vec dOut)
    (gateWeights : Vec dIn → Vec nExp)
    (wK wNext : Vec dIn)
    (Jcell : Mat dOut dIn)
    (gammaW gammaZ : Vec dOut)
    (z delta : Vec dIn)
    (routerLipSq stepNormSq baseMargin targetGain sLin tauOut epsRemSq normWSq : Int)
    (hLip : normSq (vecSub wK wNext) ≤ routerLipSq)
    (hStep : normSq delta ≤ stepNormSq)
    (hGateCell :
      dot wNext (vecAdd z delta) < dot wK (vecAdd z delta) →
        gateWeights (vecAdd z delta) = gateWeights z)
    (hBaseMargin : baseMargin ≤ dot gammaW (moeForward experts gateWeights z) - tauOut)
    (hTargetGain : targetGain ≤ dot (pullbackProbe Jcell gammaW) delta)
    (hNormW : normSq gammaW ≤ normWSq)
    (hRemCell :
      QuadraticRemainderSqBound sLin (moeWeightedSum experts (gateWeights z)) Jcell z delta epsRemSq)
    (hCert :
      moePiecewiseTaylorCert
        (dot wK z) (dot wNext z) routerLipSq stepNormSq
        baseMargin targetGain sLin epsRemSq normWSq = true) :
    dot wNext (vecAdd z delta) < dot wK (vecAdd z delta) ∧
    tauOut ≤ dot gammaW (moeForward experts gateWeights (vecAdd z delta)) ∧
    (dot (pullbackProbe Jcell gammaZ) delta = 0 →
      (sLin *
          (dot gammaZ (moeForward experts gateWeights (vecAdd z delta)) -
            dot gammaZ (moeForward experts gateWeights z))) *
        (sLin *
          (dot gammaZ (moeForward experts gateWeights (vecAdd z delta)) -
            dot gammaZ (moeForward experts gateWeights z))) ≤
        normSq gammaZ * epsRemSq) := by
  unfold moePiecewiseTaylorCert at hCert
  rcases bool_and_elim hCert with ⟨hRouterCert, hTaylorDec⟩
  rcases of_decide_eq_true hTaylorDec with ⟨hsLin, hepsRem_nn, _, hmScaled_nn, hDom⟩
  have hOrder : dot wNext (vecAdd z delta) < dot wK (vecAdd z delta) :=
    moe_router_margin_preserves_expert_order wK wNext z delta routerLipSq stepNormSq
      hLip hStep hRouterCert
  have hGateInv : gateWeights (vecAdd z delta) = gateWeights z := hGateCell hOrder
  have hRemEq :
      nonlinearRemainder (moeForward experts gateWeights) Jcell z delta =
        nonlinearRemainder (moeWeightedSum experts (gateWeights z)) Jcell z delta :=
    nonlinearRemainder_moe_eq_active_branch experts gateWeights Jcell z delta hGateInv
  have hRemMoe : QuadraticRemainderSqBound sLin (moeForward experts gateWeights) Jcell z delta epsRemSq := by
    unfold QuadraticRemainderSqBound
    rw [hRemEq]
    exact hRemCell
  refine ⟨hOrder, ?_⟩
  refine ⟨?_, ?_⟩
  · let rem := nonlinearRemainder (moeForward experts gateWeights) Jcell z delta
    let mScaled := sLin * (baseMargin + targetGain)
    have hCS :
        dot gammaW (vecScale sLin rem) * dot gammaW (vecScale sLin rem) ≤
          normSq gammaW * normSq (vecScale sLin rem) :=
      cauchy_schwarz_int gammaW (vecScale sLin rem)
    have hStep1 :
        normSq gammaW * normSq (vecScale sLin rem) ≤ normSq gammaW * epsRemSq :=
      mul_le_mul_nonneg_left (normSq_nonneg gammaW) hRemMoe
    have hStep2 : normSq gammaW * epsRemSq ≤ normWSq * epsRemSq := by
      rw [Int.mul_comm (normSq gammaW) epsRemSq, Int.mul_comm normWSq epsRemSq]
      exact mul_le_mul_nonneg_left hepsRem_nn hNormW
    have hNegSq :
        (-(dot gammaW (vecScale sLin rem))) * (-(dot gammaW (vecScale sLin rem))) ≤
          mScaled * mScaled := by
      rw [Int.neg_mul_neg]
      exact Int.le_trans hCS (Int.le_trans hStep1 (Int.le_trans hStep2 hDom))
    have hNegLe : -(dot gammaW (vecScale sLin rem)) ≤ mScaled :=
      int_le_of_sq_le_sq hmScaled_nn hNegSq
    have hScaleRem : dot gammaW (vecScale sLin rem) = sLin * dot gammaW rem :=
      dot_scale_right sLin gammaW rem
    rw [hScaleRem] at hNegLe
    have hRead := taylor_readout_decomp (moeForward experts gateWeights) Jcell gammaW z delta
    have hsLin_nn : 0 ≤ sLin := by omega
    have hSumLe :
        baseMargin + targetGain ≤
          (dot gammaW (moeForward experts gateWeights z) - tauOut) +
            dot (pullbackProbe Jcell gammaW) delta :=
      Int.add_le_add hBaseMargin hTargetGain
    have hMulSum :
        mScaled ≤
          sLin *
            ((dot gammaW (moeForward experts gateWeights z) - tauOut) +
              dot (pullbackProbe Jcell gammaW) delta) :=
      mul_le_mul_nonneg_left hsLin_nn hSumLe
    have hScaledFinal :
        0 ≤ sLin * (dot gammaW (moeForward experts gateWeights (vecAdd z delta)) - tauOut) := by
      have hExp :
          sLin * (dot gammaW (moeForward experts gateWeights (vecAdd z delta)) - tauOut) =
            sLin *
                ((dot gammaW (moeForward experts gateWeights z) - tauOut) +
                  dot (pullbackProbe Jcell gammaW) delta) +
              sLin * dot gammaW rem := by
        change sLin * (dot gammaW (moeForward experts gateWeights (vecAdd z delta)) - tauOut) =
          sLin *
              ((dot gammaW (moeForward experts gateWeights z) - tauOut) +
                dot (pullbackProbe Jcell gammaW) delta) +
            sLin * dot gammaW (nonlinearRemainder (moeForward experts gateWeights) Jcell z delta)
        rw [hRead, Int.mul_sub, Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_sub]
        omega
      rw [hExp]
      omega
    have hDiff_nn :
        0 ≤ dot gammaW (moeForward experts gateWeights (vecAdd z delta)) - tauOut :=
      nonneg_of_pos_mul_nonneg hsLin hScaledFinal
    omega
  · intro hOrthZ
    let rem := nonlinearRemainder (moeForward experts gateWeights) Jcell z delta
    have hReadZ := taylor_readout_decomp (moeForward experts gateWeights) Jcell gammaZ z delta
    have hDriftEq :
        sLin *
            (dot gammaZ (moeForward experts gateWeights (vecAdd z delta)) -
              dot gammaZ (moeForward experts gateWeights z)) =
          dot gammaZ (vecScale sLin rem) := by
      change sLin *
          (dot gammaZ (moeForward experts gateWeights (vecAdd z delta)) -
            dot gammaZ (moeForward experts gateWeights z)) =
        dot gammaZ (vecScale sLin (nonlinearRemainder (moeForward experts gateWeights) Jcell z delta))
      have hSubZ :
          dot gammaZ (moeForward experts gateWeights z) + 0 +
              dot gammaZ (nonlinearRemainder (moeForward experts gateWeights) Jcell z delta) -
            dot gammaZ (moeForward experts gateWeights z) =
          dot gammaZ (nonlinearRemainder (moeForward experts gateWeights) Jcell z delta) := by
        omega
      rw [hReadZ, hOrthZ, dot_scale_right, hSubZ]
    rw [hDriftEq]
    have hCS :
        dot gammaZ (vecScale sLin rem) * dot gammaZ (vecScale sLin rem) ≤
          normSq gammaZ * normSq (vecScale sLin rem) :=
      cauchy_schwarz_int gammaZ (vecScale sLin rem)
    have hStep :
        normSq gammaZ * normSq (vecScale sLin rem) ≤ normSq gammaZ * epsRemSq :=
      mul_le_mul_nonneg_left (normSq_nonneg gammaZ) hRemMoe
    exact Int.le_trans hCS hStep

/-- Compositional 2-stage companion chaining an `MoE` stage (`moeForward experts gateWeights`) into
    a downstream nonlinear stage `f₂` under `moeRouterMarginCert` and `twoStageTaylorMarginCert`. -/
theorem moe_within_router_cell_two_stage_taylor_sound {nExp d0 d1 d2 : Nat}
    (experts : Fin nExp → Vec d0 → Vec d1)
    (gateWeights : Vec d0 → Vec nExp)
    (f2 : Vec d1 → Vec d2)
    (wK wNext : Vec d0)
    (Mpull : Mat d0 d0) (J1cell : Mat d1 d0) (J2 : Mat d2 d1)
    (gammaW : Vec d2) (z0 : Vec d0)
    (routerLipSq stepNormSq sRem alpha baseReadout tauOut epsRem1Sq epsRem2Sq : Int)
    (hLip : normSq (vecSub wK wNext) ≤ routerLipSq)
    (hStep :
      normSq (vecScale alpha (matVec Mpull (pullbackProbe J1cell (pullbackProbe J2 gammaW)))) ≤
        stepNormSq)
    (hGateCell :
      dot wNext (pullbackSteer Mpull (matMul J2 J1cell) gammaW alpha z0) <
          dot wK (pullbackSteer Mpull (matMul J2 J1cell) gammaW alpha z0) →
        gateWeights (pullbackSteer Mpull (matMul J2 J1cell) gammaW alpha z0) = gateWeights z0)
    (hBase : baseReadout ≤ dot gammaW (f2 (moeForward experts gateWeights z0)))
    (hRem1Cell :
      QuadraticRemainderSqBound sRem (moeWeightedSum experts (gateWeights z0)) J1cell z0
        (vecScale alpha (matVec Mpull (pullbackProbe J1cell (pullbackProbe J2 gammaW))))
        epsRem1Sq)
    (hRem2 :
      QuadraticRemainderSqBound sRem f2 J2
        (moeForward experts gateWeights z0)
        (vecSub
          (moeForward experts gateWeights
            (pullbackSteer Mpull (matMul J2 J1cell) gammaW alpha z0))
          (moeForward experts gateWeights z0))
        epsRem2Sq)
    (hRouterCert :
      moeRouterMarginCert (dot wK z0) (dot wNext z0) routerLipSq stepNormSq = true)
    (hTwoStageCert :
      twoStageTaylorMarginCert Mpull J1cell J2 gammaW
        sRem alpha baseReadout tauOut epsRem1Sq epsRem2Sq = true) :
    tauOut ≤
      dot gammaW
        (f2
          (moeForward experts gateWeights
            (pullbackSteer Mpull (matMul J2 J1cell) gammaW alpha z0))) := by
  let delta0 := vecScale alpha (matVec Mpull (pullbackProbe (matMul J2 J1cell) gammaW))
  have hProbeChain :
      pullbackProbe (matMul J2 J1cell) gammaW =
        pullbackProbe J1cell (pullbackProbe J2 gammaW) := by
    unfold pullbackProbe
    have hTr : transpose (matMul J2 J1cell) = matMul (transpose J1cell) (transpose J2) := by
      funext i j
      unfold transpose matMul
      exact congrArg (finSum d1) (funext fun r => Int.mul_comm (J2 j r) (J1cell r i))
    rw [hTr, matVec_matMul]
  have hDeltaEq :
      delta0 = vecScale alpha (matVec Mpull (pullbackProbe J1cell (pullbackProbe J2 gammaW))) := by
    dsimp only [delta0]
    rw [hProbeChain]
  have hStepDelta : normSq delta0 ≤ stepNormSq := by
    rw [hDeltaEq]
    exact hStep
  have hSteerEq :
      pullbackSteer Mpull (matMul J2 J1cell) gammaW alpha z0 = vecAdd z0 delta0 := rfl
  have hOrder : dot wNext (vecAdd z0 delta0) < dot wK (vecAdd z0 delta0) :=
    moe_router_margin_preserves_expert_order wK wNext z0 delta0 routerLipSq stepNormSq
      hLip hStepDelta hRouterCert
  rw [← hSteerEq] at hOrder
  have hGateInv := hGateCell hOrder
  rw [hSteerEq] at hGateInv
  have hRem1Moe :
      QuadraticRemainderSqBound sRem (moeForward experts gateWeights) J1cell z0
        (vecScale alpha (matVec Mpull (pullbackProbe (matMul J2 J1cell) gammaW)))
        epsRem1Sq := by
    change QuadraticRemainderSqBound sRem (moeForward experts gateWeights) J1cell z0 delta0 epsRem1Sq
    rw [← hDeltaEq] at hRem1Cell
    unfold QuadraticRemainderSqBound
    rw [nonlinearRemainder_moe_eq_active_branch experts gateWeights J1cell z0 delta0 hGateInv]
    exact hRem1Cell
  exact two_stage_taylor_certified_target_gain
    (moeForward experts gateWeights) f2 Mpull J1cell J2 gammaW z0
    sRem alpha baseReadout tauOut epsRem1Sq epsRem2Sq
    hBase hRem1Moe hRem2 hTwoStageCert

/-! ### Closed Zero-Axiom (`[]`) `MoE` Router-Flip Discontinuity Witness -/

/-- Two-expert top-`1` router gates on `Vec 2`: Expert `0` wins when `5 - z₀ ≥ z₀` (`z₀ ≤ 2`),
    switching discontinuously to Expert `1` when `z₀ ≥ 3`. -/
def moeWitnessGateWeights (z : Vec 2) : Vec 2 :=
  let r0 := 5 - z ⟨0, by decide⟩
  let r1 := z ⟨0, by decide⟩
  fun e =>
    if r1 ≤ r0 then
      (if e.val == 0 then 1 else 0)
    else
      (if e.val == 1 then 1 else 0)

/-- Two affine experts `f₀(z) = [2 + 2 z₀, 3 z₁]` (diagonal Jacobian `J₀ = [[2, 0], [0, 3]]`) and
    `f₁(z) = [10 - 3 z₀, 5 z₀ + 3 z₁]` (opposite target slope `-3` and strong cross-coupling `5 z₀`). -/
def moeWitnessExperts (e : Fin 2) (z : Vec 2) : Vec 2 :=
  let z0 := z ⟨0, by decide⟩
  let z1 := z ⟨1, by decide⟩
  if e.val == 0 then
    fun j => if j.val == 0 then 2 + 2 * z0 else 3 * z1
  else
    fun j => if j.val == 0 then 10 - 3 * z0 else 5 * z0 + 3 * z1

/-- Exact local Jacobian `J₀ = [[2, 0], [0, 3]]` inside Expert `0`'s active cell. -/
def moeWitnessJ0 : Mat 2 2 :=
  fun i j =>
    if i.val == 0 && j.val == 0 then 2
    else if i.val == 1 && j.val == 1 then 3
    else 0

/-- Target concept probe `γ_W = [1, 0]` and off-target concept probe `γ_Z = [0, 1]`. -/
def moeWitnessGammaW : Vec 2 := fun j => if j.val == 0 then 1 else 0

/-- Off-target concept probe `γ_Z = [0, 1]`. -/
def moeWitnessGammaZ : Vec 2 := fun j => if j.val == 1 then 1 else 0

/-- Base state `z₀ = [0, 0]` (`r₀ = 5 > r₁ = 0`, `⟨γ_W, moe(z₀)⟩ = 2 < 4`, `⟨γ_Z, moe(z₀)⟩ = 0`). -/
def moeWitnessZ0 : Vec 2 := zeroVec 2

/-- **Headline (`moe_router_flip_breaks_naive_linear_jacobian_witness`):**
    One hand-built closed example, checked by `decide` with zero axioms
    (`collectAxioms == []`), on a 2-expert top-1 `MoE` (`Vec 2 → Vec 2`), comparing two steering
    steps from the same base point:
    1. The pulled-back probes satisfy `⟨J₀ᵀ γ_Z, eye 2 (J₀ᵀ γ_W)⟩ = 0`; at the base point the
       target readout is `2` and the off-target readout is `0`.
    2. For step size `1`, `moePiecewiseTaylorCert = true`, Expert `0` stays selected, the target
       readout is at least `4`, and the off-target readout stays `0`.
    3. For step size `2`, the unguarded `taylorSteerMarginCert` returns `true`, but the stepped
       point selects Expert `1`, the target readout is below `4`, and the off-target readout is
       `20`; `moeRouterMarginCert` and `moePiecewiseTaylorCert` both return `false` for this
       step.
    The example shows that the unguarded linear check can accept a step across a router
    boundary in this one construction. -/
theorem moe_router_flip_breaks_naive_linear_jacobian_witness :
    let moe := moeForward moeWitnessExperts moeWitnessGateWeights
    let z1 := pullbackSteer (eye 2) moeWitnessJ0 moeWitnessGammaW 1 moeWitnessZ0
    let z2 := pullbackSteer (eye 2) moeWitnessJ0 moeWitnessGammaW 2 moeWitnessZ0
    dot (pullbackProbe moeWitnessJ0 moeWitnessGammaZ)
      (matVec (eye 2) (pullbackProbe moeWitnessJ0 moeWitnessGammaW)) = 0 ∧
    dot moeWitnessGammaW (moe moeWitnessZ0) = 2 ∧
    dot moeWitnessGammaZ (moe moeWitnessZ0) = 0 ∧
    moePiecewiseTaylorCert 5 0 4 4 (-2) 4 1 0 1 = true ∧
    moeWitnessGateWeights z1 ⟨0, by decide⟩ = 1 ∧
    4 ≤ dot moeWitnessGammaW (moe z1) ∧
    dot moeWitnessGammaZ (moe z1) = 0 ∧
    taylorSteerMarginCert (eye 2) moeWitnessJ0 moeWitnessGammaW 1 2 2 4 0 = true ∧
    moeRouterMarginCert 5 0 4 16 = false ∧
    moePiecewiseTaylorCert 5 0 4 16 (-2) 8 1 0 1 = false ∧
    moeWitnessGateWeights z2 ⟨1, by decide⟩ = 1 ∧
    dot moeWitnessGammaW (moe z2) < 4 ∧
    dot moeWitnessGammaZ (moe z2) = 20 := by
  decide

/-! ## 4. Zero-Axiom (`collectAxioms == []`) Binary-CPS `FastEval` Kernels (fast path up to `16,384` coordinates) -/

/-- Pure-`Nat` constructor-normalized coordinate clip (`collectAxioms == []`), avoiding `Decidable`
    and `Int.neg` overhead in `whnf` on long vectors. -/
def clipCoordFast (bound x : Int) : Int :=
  Int.casesOn bound
    (fun b =>
      Nat.casesOn b
        (Int.ofNat 0)
        (fun bPred =>
          Int.casesOn x
            (fun n =>
              Bool.casesOn (Nat.ble n (Nat.succ bPred))
                (Int.ofNat (Nat.succ bPred))
                (Int.ofNat n))
            (fun m =>
              Bool.casesOn (Nat.ble m bPred)
                (Int.negSucc bPred)
                (Int.negSucc m))))
    (fun bNeg => Int.negSucc bNeg)

private theorem int_ofNat_coe_om (k : Nat) : Int.ofNat k = (k : Int) := rfl

/-- Exact unconditional equivalence between `clipCoordFast` and `clipCoord` across all `ℤ`. -/
theorem clipCoordFast_eq (bound x : Int) : clipCoordFast bound x = clipCoord bound x := by
  cases bound with
  | ofNat b =>
    cases b with
    | zero =>
      change (0 : Int) = min (0 : Int) (max (-(0 : Int)) x)
      omega
    | succ bPred =>
      cases x with
      | ofNat n =>
        unfold clipCoordFast clipCoord
        dsimp only
        cases hble : Nat.ble n (Nat.succ bPred) with
        | false =>
          have hnotle : ¬ n ≤ Nat.succ bPred := by
            intro hle
            have ht : Nat.ble n (Nat.succ bPred) = true := Nat.ble_eq.mpr hle
            rw [hble] at ht
            exact Bool.noConfusion ht
          dsimp only
          simp only [int_ofNat_coe_om, Nat.succ_eq_add_one] at hnotle ⊢
          omega
        | true =>
          have hle : n ≤ Nat.succ bPred := Nat.ble_eq.mp hble
          dsimp only
          simp only [int_ofNat_coe_om, Nat.succ_eq_add_one] at hle ⊢
          omega
      | negSucc m =>
        unfold clipCoordFast clipCoord
        dsimp only
        cases hble : Nat.ble m bPred with
        | false =>
          have hnotle : ¬ m ≤ bPred := by
            intro hle
            have ht : Nat.ble m bPred = true := Nat.ble_eq.mpr hle
            rw [hble] at ht
            exact Bool.noConfusion ht
          dsimp only
          simp only [int_ofNat_coe_om]
          omega
        | true =>
          have hle : m ≤ bPred := Nat.ble_eq.mp hble
          dsimp only
          simp only [int_ofNat_coe_om]
          omega
  | negSucc bNeg =>
    unfold clipCoordFast clipCoord
    dsimp only
    omega

private def intPosBoolOm (x : Int) : Bool :=
  Int.casesOn x (fun n => Nat.casesOn n false (fun _ => true)) (fun _ => false)

private def intNonnegBoolOm (x : Int) : Bool :=
  Int.casesOn x (fun _ => true) (fun _ => false)

private theorem intPosBoolOm_eq (x : Int) : intPosBoolOm x = decide (0 < x) := by
  cases x with
  | ofNat n =>
    cases n with
    | zero => rfl
    | succ m =>
      change true = decide (0 < ((m + 1 : Nat) : Int))
      symm
      exact decide_eq_true (by omega)
  | negSucc n =>
    change false = decide (0 < Int.negSucc n)
    symm
    exact decide_eq_false (by omega)

private theorem intNonnegBoolOm_eq (x : Int) : intNonnegBoolOm x = decide (0 ≤ x) := by
  cases x with
  | ofNat n =>
    change true = decide (0 ≤ (n : Int))
    symm
    exact decide_eq_true (by omega)
  | negSucc n =>
    change false = decide (0 ≤ Int.negSucc n)
    symm
    exact decide_eq_false (by omega)

private def strictNatOm {α : Type} (v : Nat) (k : Nat → α) : α :=
  Nat.casesOn v (k 0) (fun m => k (Nat.succ m))

private theorem strictNatOm_eq {α : Type} (v : Nat) (k : Nat → α) :
    strictNatOm v k = k v := by
  cases v <;> rfl

/-! ### 4.1 Binary-CPS Non-Negativity Check (`omAllNonneg16384`, fast path up to `16,384` coordinates) -/

private inductive OmNonnegState where
  | mk (xs : List Int) (ok : Bool)

private def omNonnegStep1 (st : OmNonnegState) : OmNonnegState :=
  OmNonnegState.casesOn st fun xs ok =>
    Bool.casesOn ok
      (OmNonnegState.mk [] false)
      (List.casesOn xs
        (OmNonnegState.mk [] true)
        (fun x xs1 =>
          Bool.casesOn (intNonnegBoolOm x)
            (OmNonnegState.mk [] false)
            (OmNonnegState.mk xs1 true)))

private def chainOmNonneg (f g : OmNonnegState → OmNonnegState) (st : OmNonnegState) :
    OmNonnegState :=
  OmNonnegState.casesOn st fun xs ok =>
    Bool.casesOn ok
      (OmNonnegState.mk [] false)
      (List.casesOn xs
        (OmNonnegState.mk [] true)
        (fun x xs1 =>
          OmNonnegState.casesOn (f (OmNonnegState.mk (x :: xs1) true)) fun xsMid okMid =>
            Bool.casesOn okMid
              (OmNonnegState.mk [] false)
              (List.casesOn xsMid
                (OmNonnegState.mk [] true)
                (fun xm xsMid1 => g (OmNonnegState.mk (xm :: xsMid1) true)))))

private def omNonnegRun2 (st : OmNonnegState) : OmNonnegState := chainOmNonneg omNonnegStep1 omNonnegStep1 st
private def omNonnegRun4 (st : OmNonnegState) : OmNonnegState := chainOmNonneg omNonnegRun2 omNonnegRun2 st
private def omNonnegRun8 (st : OmNonnegState) : OmNonnegState := chainOmNonneg omNonnegRun4 omNonnegRun4 st
private def omNonnegRun16 (st : OmNonnegState) : OmNonnegState := chainOmNonneg omNonnegRun8 omNonnegRun8 st
private def omNonnegRun32 (st : OmNonnegState) : OmNonnegState := chainOmNonneg omNonnegRun16 omNonnegRun16 st
private def omNonnegRun64 (st : OmNonnegState) : OmNonnegState := chainOmNonneg omNonnegRun32 omNonnegRun32 st
private def omNonnegRun128 (st : OmNonnegState) : OmNonnegState := chainOmNonneg omNonnegRun64 omNonnegRun64 st
private def omNonnegRun256 (st : OmNonnegState) : OmNonnegState := chainOmNonneg omNonnegRun128 omNonnegRun128 st
private def omNonnegRun512 (st : OmNonnegState) : OmNonnegState := chainOmNonneg omNonnegRun256 omNonnegRun256 st
private def omNonnegRun1024 (st : OmNonnegState) : OmNonnegState := chainOmNonneg omNonnegRun512 omNonnegRun512 st
private def omNonnegRun2048 (st : OmNonnegState) : OmNonnegState := chainOmNonneg omNonnegRun1024 omNonnegRun1024 st
private def omNonnegRun4096 (st : OmNonnegState) : OmNonnegState := chainOmNonneg omNonnegRun2048 omNonnegRun2048 st
private def omNonnegRun8192 (st : OmNonnegState) : OmNonnegState := chainOmNonneg omNonnegRun4096 omNonnegRun4096 st
private def omNonnegRun16384 (st : OmNonnegState) : OmNonnegState := chainOmNonneg omNonnegRun8192 omNonnegRun8192 st

private def omNonnegSlow (xs : List Int) (ok : Bool) : Bool :=
  match xs with
  | [] => ok
  | x :: xs' =>
    Bool.casesOn ok
      false
      (Bool.casesOn (intNonnegBoolOm x)
        false
        (omNonnegSlow xs' true))
termination_by structural xs

private def omAllNonneg16384 (xs : List Int) : Bool :=
  OmNonnegState.casesOn (omNonnegRun16384 (OmNonnegState.mk xs true)) fun xsRem okMid =>
    omNonnegSlow xsRem okMid

private def omNonnegEval (st : OmNonnegState) : Bool :=
  OmNonnegState.casesOn st fun xs ok => omNonnegSlow xs ok

private theorem omNonnegSlow_false (xs : List Int) : omNonnegSlow xs false = false := by
  cases xs <;> rfl

private theorem omNonnegStep1_eval (st : OmNonnegState) :
    omNonnegEval (omNonnegStep1 st) = omNonnegEval st := by
  cases st with
  | mk xs ok =>
    cases ok with
    | false =>
      change omNonnegSlow [] false = omNonnegSlow xs false
      rw [omNonnegSlow_false, omNonnegSlow_false]
    | true =>
      cases xs with
      | nil => rfl
      | cons x xs1 =>
        unfold omNonnegStep1 omNonnegEval
        dsimp only
        cases h : intNonnegBoolOm x with
        | false =>
          change omNonnegSlow [] false =
            Bool.casesOn (intNonnegBoolOm x) false (omNonnegSlow xs1 true)
          rw [h]
          rfl
        | true =>
          change omNonnegSlow xs1 true =
            Bool.casesOn (intNonnegBoolOm x) false (omNonnegSlow xs1 true)
          rw [h]

private theorem chainOmNonneg_eval (f g : OmNonnegState → OmNonnegState)
    (hf : ∀ s, omNonnegEval (f s) = omNonnegEval s)
    (hg : ∀ s, omNonnegEval (g s) = omNonnegEval s)
    (st : OmNonnegState) :
    omNonnegEval (chainOmNonneg f g st) = omNonnegEval st := by
  cases st with
  | mk xs ok =>
    cases ok with
    | false =>
      change omNonnegSlow [] false = omNonnegSlow xs false
      rw [omNonnegSlow_false, omNonnegSlow_false]
    | true =>
      cases xs with
      | nil => rfl
      | cons x xs1 =>
        unfold chainOmNonneg
        dsimp only
        have hf1 := hf (OmNonnegState.mk (x :: xs1) true)
        cases hfm : f (OmNonnegState.mk (x :: xs1) true) with
        | mk xsMid okMid =>
          rw [hfm] at hf1
          dsimp only [omNonnegEval] at hf1
          cases okMid with
          | false =>
            dsimp only [omNonnegEval]
            rw [omNonnegSlow_false] at hf1
            exact hf1
          | true =>
            cases xsMid with
            | nil => exact hf1
            | cons xm xsMid1 =>
              dsimp only
              exact (hg (OmNonnegState.mk (xm :: xsMid1) true)).trans hf1

private theorem omAllNonneg16384_eq_slow (xs : List Int) :
    omAllNonneg16384 xs = omNonnegSlow xs true := by
  have h2 := chainOmNonneg_eval omNonnegStep1 omNonnegStep1 omNonnegStep1_eval omNonnegStep1_eval
  have h4 := chainOmNonneg_eval omNonnegRun2 omNonnegRun2 h2 h2
  have h8 := chainOmNonneg_eval omNonnegRun4 omNonnegRun4 h4 h4
  have h16 := chainOmNonneg_eval omNonnegRun8 omNonnegRun8 h8 h8
  have h32 := chainOmNonneg_eval omNonnegRun16 omNonnegRun16 h16 h16
  have h64 := chainOmNonneg_eval omNonnegRun32 omNonnegRun32 h32 h32
  have h128 := chainOmNonneg_eval omNonnegRun64 omNonnegRun64 h64 h64
  have h256 := chainOmNonneg_eval omNonnegRun128 omNonnegRun128 h128 h128
  have h512 := chainOmNonneg_eval omNonnegRun256 omNonnegRun256 h256 h256
  have h1024 := chainOmNonneg_eval omNonnegRun512 omNonnegRun512 h512 h512
  have h2048 := chainOmNonneg_eval omNonnegRun1024 omNonnegRun1024 h1024 h1024
  have h4096 := chainOmNonneg_eval omNonnegRun2048 omNonnegRun2048 h2048 h2048
  have h8192 := chainOmNonneg_eval omNonnegRun4096 omNonnegRun4096 h4096 h4096
  have h16384 := chainOmNonneg_eval omNonnegRun8192 omNonnegRun8192 h8192 h8192
  have hRun :
      omNonnegEval (omNonnegRun16384 (OmNonnegState.mk xs true)) =
        omNonnegEval (OmNonnegState.mk xs true) :=
    h16384 (OmNonnegState.mk xs true)
  unfold omAllNonneg16384
  cases hr : omNonnegRun16384 (OmNonnegState.mk xs true) with
  | mk xsRem okMid =>
    rw [hr] at hRun
    dsimp only [omNonnegEval] at hRun ⊢
    exact hRun

private theorem omAllNonneg16384_eq_finAll {d : Nat} (xs : List Int) (hxs : xs.length = d) :
    omAllNonneg16384 xs = finAll d (fun i => decide (0 ≤ (vecOfList d xs) i)) := by
  rw [omAllNonneg16384_eq_slow]
  induction d generalizing xs with
  | zero =>
    cases xs with
    | nil => rfl
    | cons _ _ => nomatch hxs
  | succ n ih =>
    cases xs with
    | nil => nomatch hxs
    | cons x xs' =>
      unfold omNonnegSlow finAll
      dsimp only
      have hHead : intNonnegBoolOm x = decide (0 ≤ (vecOfList (n + 1) (x :: xs')) ⟨0, Nat.zero_lt_succ n⟩) :=
        intNonnegBoolOm_eq x
      have hTail :
          omNonnegSlow xs' true =
            finAll n (fun i => decide (0 ≤ (vecOfList n xs') i)) :=
        ih xs' (Nat.succ.inj hxs)
      cases hBool : intNonnegBoolOm x with
      | false =>
        rw [hBool] at hHead
        rw [← hHead]
        rfl
      | true =>
        rw [hBool] at hHead
        rw [← hHead, Bool.true_and, hTail]
        rfl

/-! ### 4.2 Binary-CPS Coordinate Outlier Clipper (`fastClipVecOutliers`, fast path up to `16,384` coordinates) -/

private inductive OmClipState where
  | mk (bs xs revAcc : List Int)

private def omClipStep1 (st : OmClipState) : OmClipState :=
  OmClipState.casesOn st fun bs xs revAcc =>
    List.casesOn bs
      (OmClipState.mk [] [] revAcc)
      (fun b bs1 =>
        List.casesOn xs
          (OmClipState.mk [] [] revAcc)
          (fun x xs1 => OmClipState.mk bs1 xs1 (clipCoordFast b x :: revAcc)))

private def chainOmClip (f g : OmClipState → OmClipState) (st : OmClipState) : OmClipState :=
  OmClipState.casesOn st fun bs xs revAcc =>
    List.casesOn bs
      (OmClipState.mk [] [] revAcc)
      (fun b bs1 =>
        List.casesOn xs
          (OmClipState.mk [] [] revAcc)
          (fun x xs1 =>
            OmClipState.casesOn (f (OmClipState.mk (b :: bs1) (x :: xs1) revAcc))
              fun bsMid xsMid revMid =>
                List.casesOn bsMid
                  (OmClipState.mk [] [] revMid)
                  (fun bm bsMid1 =>
                    List.casesOn xsMid
                      (OmClipState.mk [] [] revMid)
                      (fun xm xsMid1 => g (OmClipState.mk (bm :: bsMid1) (xm :: xsMid1) revMid)))))

private def omClipRun2 (st : OmClipState) : OmClipState := chainOmClip omClipStep1 omClipStep1 st
private def omClipRun4 (st : OmClipState) : OmClipState := chainOmClip omClipRun2 omClipRun2 st
private def omClipRun8 (st : OmClipState) : OmClipState := chainOmClip omClipRun4 omClipRun4 st
private def omClipRun16 (st : OmClipState) : OmClipState := chainOmClip omClipRun8 omClipRun8 st
private def omClipRun32 (st : OmClipState) : OmClipState := chainOmClip omClipRun16 omClipRun16 st
private def omClipRun64 (st : OmClipState) : OmClipState := chainOmClip omClipRun32 omClipRun32 st
private def omClipRun128 (st : OmClipState) : OmClipState := chainOmClip omClipRun64 omClipRun64 st
private def omClipRun256 (st : OmClipState) : OmClipState := chainOmClip omClipRun128 omClipRun128 st
private def omClipRun512 (st : OmClipState) : OmClipState := chainOmClip omClipRun256 omClipRun256 st
private def omClipRun1024 (st : OmClipState) : OmClipState := chainOmClip omClipRun512 omClipRun512 st
private def omClipRun2048 (st : OmClipState) : OmClipState := chainOmClip omClipRun1024 omClipRun1024 st
private def omClipRun4096 (st : OmClipState) : OmClipState := chainOmClip omClipRun2048 omClipRun2048 st
private def omClipRun8192 (st : OmClipState) : OmClipState := chainOmClip omClipRun4096 omClipRun4096 st
private def omClipRun16384 (st : OmClipState) : OmClipState := chainOmClip omClipRun8192 omClipRun8192 st

private def omClipRevSlow (bs : List Int) : List Int → List Int → List Int :=
  match bs with
  | [] => fun _ acc => acc
  | b :: bs' => fun xs acc =>
    match xs with
    | [] => acc
    | x :: xs' => omClipRevSlow bs' xs' (clipCoordFast b x :: acc)
termination_by structural bs

private inductive OmRevState where
  | mk (src dst : List Int)

private def omRevStep1 (st : OmRevState) : OmRevState :=
  OmRevState.casesOn st fun src dst =>
    List.casesOn src (OmRevState.mk [] dst) fun x xs => OmRevState.mk xs (x :: dst)

private def chainOmRev (f g : OmRevState → OmRevState) (st : OmRevState) : OmRevState :=
  OmRevState.casesOn st fun src dst =>
    List.casesOn src
      (OmRevState.mk [] dst)
      (fun x xs =>
        OmRevState.casesOn (f (OmRevState.mk (x :: xs) dst)) fun srcMid dstMid =>
          List.casesOn srcMid
            (OmRevState.mk [] dstMid)
            (fun xm xsMid => g (OmRevState.mk (xm :: xsMid) dstMid)))

private def omRevRun2 (st : OmRevState) : OmRevState := chainOmRev omRevStep1 omRevStep1 st
private def omRevRun4 (st : OmRevState) : OmRevState := chainOmRev omRevRun2 omRevRun2 st
private def omRevRun8 (st : OmRevState) : OmRevState := chainOmRev omRevRun4 omRevRun4 st
private def omRevRun16 (st : OmRevState) : OmRevState := chainOmRev omRevRun8 omRevRun8 st
private def omRevRun32 (st : OmRevState) : OmRevState := chainOmRev omRevRun16 omRevRun16 st
private def omRevRun64 (st : OmRevState) : OmRevState := chainOmRev omRevRun32 omRevRun32 st
private def omRevRun128 (st : OmRevState) : OmRevState := chainOmRev omRevRun64 omRevRun64 st
private def omRevRun256 (st : OmRevState) : OmRevState := chainOmRev omRevRun128 omRevRun128 st
private def omRevRun512 (st : OmRevState) : OmRevState := chainOmRev omRevRun256 omRevRun256 st
private def omRevRun1024 (st : OmRevState) : OmRevState := chainOmRev omRevRun512 omRevRun512 st
private def omRevRun2048 (st : OmRevState) : OmRevState := chainOmRev omRevRun1024 omRevRun1024 st
private def omRevRun4096 (st : OmRevState) : OmRevState := chainOmRev omRevRun2048 omRevRun2048 st
private def omRevRun8192 (st : OmRevState) : OmRevState := chainOmRev omRevRun4096 omRevRun4096 st
private def omRevRun16384 (st : OmRevState) : OmRevState := chainOmRev omRevRun8192 omRevRun8192 st

private def omRevSlow (src : List Int) : List Int → List Int :=
  match src with
  | [] => fun dst => dst
  | x :: xs => fun dst => omRevSlow xs (x :: dst)
termination_by structural src

private def omReverse16384 (xs : List Int) : List Int :=
  OmRevState.casesOn (omRevRun16384 (OmRevState.mk xs [])) fun srcRem dstMid =>
    omRevSlow srcRem dstMid

/-- Coordinatewise outlier clipper over `List Int` (`collectAxioms == []`): a fast path up to
    `16,384` coordinates, then structural recursion on what is left. -/
def fastClipVecOutliers (clipBounds z2 : List Int) : List Int :=
  OmClipState.casesOn (omClipRun16384 (OmClipState.mk clipBounds z2 []))
    fun bsRem xsRem revMid =>
      omReverse16384 (omClipRevSlow bsRem xsRem revMid)

private def omClipEval (st : OmClipState) : List Int :=
  OmClipState.casesOn st fun bs xs revAcc => omClipRevSlow bs xs revAcc

private theorem omClipStep1_eval (st : OmClipState) :
    omClipEval (omClipStep1 st) = omClipEval st := by
  cases st with
  | mk bs xs revAcc =>
    cases bs with
    | nil => rfl
    | cons b bs1 =>
      cases xs <;> rfl

private theorem chainOmClip_eval (f g : OmClipState → OmClipState)
    (hf : ∀ s, omClipEval (f s) = omClipEval s)
    (hg : ∀ s, omClipEval (g s) = omClipEval s)
    (st : OmClipState) :
    omClipEval (chainOmClip f g st) = omClipEval st := by
  cases st with
  | mk bs xs revAcc =>
    cases bs with
    | nil => rfl
    | cons b bs1 =>
      cases xs with
      | nil => rfl
      | cons x xs1 =>
        unfold chainOmClip
        dsimp only
        have hf1 := hf (OmClipState.mk (b :: bs1) (x :: xs1) revAcc)
        cases hfm : f (OmClipState.mk (b :: bs1) (x :: xs1) revAcc) with
        | mk bsMid xsMid revMid =>
          rw [hfm] at hf1
          dsimp only [omClipEval] at hf1
          cases bsMid with
          | nil => exact hf1
          | cons bm bsMid1 =>
            cases xsMid with
            | nil => exact hf1
            | cons xm xsMid1 =>
              dsimp only
              exact (hg (OmClipState.mk (bm :: bsMid1) (xm :: xsMid1) revMid)).trans hf1

private def omRevEval (st : OmRevState) : List Int :=
  OmRevState.casesOn st fun src dst => omRevSlow src dst

private theorem omRevStep1_eval (st : OmRevState) :
    omRevEval (omRevStep1 st) = omRevEval st := by
  cases st with
  | mk src dst =>
    cases src <;> rfl

private theorem chainOmRev_eval (f g : OmRevState → OmRevState)
    (hf : ∀ s, omRevEval (f s) = omRevEval s)
    (hg : ∀ s, omRevEval (g s) = omRevEval s)
    (st : OmRevState) :
    omRevEval (chainOmRev f g st) = omRevEval st := by
  cases st with
  | mk src dst =>
    cases src with
    | nil => rfl
    | cons x xs =>
      unfold chainOmRev
      dsimp only
      have hf1 := hf (OmRevState.mk (x :: xs) dst)
      cases hfm : f (OmRevState.mk (x :: xs) dst) with
      | mk srcMid dstMid =>
        rw [hfm] at hf1
        dsimp only [omRevEval] at hf1
        cases srcMid with
        | nil => exact hf1
        | cons xm xsMid =>
          dsimp only
          exact (hg (OmRevState.mk (xm :: xsMid) dstMid)).trans hf1

private theorem omReverse16384_eq_slow (xs : List Int) :
    omReverse16384 xs = omRevSlow xs [] := by
  have h2 := chainOmRev_eval omRevStep1 omRevStep1 omRevStep1_eval omRevStep1_eval
  have h4 := chainOmRev_eval omRevRun2 omRevRun2 h2 h2
  have h8 := chainOmRev_eval omRevRun4 omRevRun4 h4 h4
  have h16 := chainOmRev_eval omRevRun8 omRevRun8 h8 h8
  have h32 := chainOmRev_eval omRevRun16 omRevRun16 h16 h16
  have h64 := chainOmRev_eval omRevRun32 omRevRun32 h32 h32
  have h128 := chainOmRev_eval omRevRun64 omRevRun64 h64 h64
  have h256 := chainOmRev_eval omRevRun128 omRevRun128 h128 h128
  have h512 := chainOmRev_eval omRevRun256 omRevRun256 h256 h256
  have h1024 := chainOmRev_eval omRevRun512 omRevRun512 h512 h512
  have h2048 := chainOmRev_eval omRevRun1024 omRevRun1024 h1024 h1024
  have h4096 := chainOmRev_eval omRevRun2048 omRevRun2048 h2048 h2048
  have h8192 := chainOmRev_eval omRevRun4096 omRevRun4096 h4096 h4096
  have h16384 := chainOmRev_eval omRevRun8192 omRevRun8192 h8192 h8192
  have hRun :
      omRevEval (omRevRun16384 (OmRevState.mk xs [])) =
        omRevEval (OmRevState.mk xs []) :=
    h16384 (OmRevState.mk xs [])
  unfold omReverse16384
  cases hr : omRevRun16384 (OmRevState.mk xs []) with
  | mk srcRem dstMid =>
    rw [hr] at hRun
    dsimp only [omRevEval] at hRun ⊢
    exact hRun

private def omClipSlowDirect (bs : List Int) : List Int → List Int :=
  match bs with
  | [] => fun _ => []
  | b :: bs' => fun xs =>
    match xs with
    | [] => []
    | x :: xs' => clipCoordFast b x :: omClipSlowDirect bs' xs'
termination_by structural bs

private theorem omRevSlow_clipRevSlow (bs xs acc tail : List Int) :
    omRevSlow (omClipRevSlow bs xs acc) tail =
      omRevSlow acc (omClipSlowDirect bs xs ++ tail) := by
  induction bs generalizing xs acc tail with
  | nil =>
    simp only [omClipRevSlow, omClipSlowDirect, List.nil_append]
  | cons b bs' ih =>
    cases xs with
    | nil =>
      simp only [omClipRevSlow, omClipSlowDirect, List.nil_append]
    | cons x xs' =>
      simp only [omClipRevSlow, omClipSlowDirect, List.cons_append]
      rw [ih xs' (clipCoordFast b x :: acc) tail]
      rfl

private theorem fastClipVecOutliers_eq_direct (clipBounds z2 : List Int) :
    fastClipVecOutliers clipBounds z2 = omClipSlowDirect clipBounds z2 := by
  have h2 := chainOmClip_eval omClipStep1 omClipStep1 omClipStep1_eval omClipStep1_eval
  have h4 := chainOmClip_eval omClipRun2 omClipRun2 h2 h2
  have h8 := chainOmClip_eval omClipRun4 omClipRun4 h4 h4
  have h16 := chainOmClip_eval omClipRun8 omClipRun8 h8 h8
  have h32 := chainOmClip_eval omClipRun16 omClipRun16 h16 h16
  have h64 := chainOmClip_eval omClipRun32 omClipRun32 h32 h32
  have h128 := chainOmClip_eval omClipRun64 omClipRun64 h64 h64
  have h256 := chainOmClip_eval omClipRun128 omClipRun128 h128 h128
  have h512 := chainOmClip_eval omClipRun256 omClipRun256 h256 h256
  have h1024 := chainOmClip_eval omClipRun512 omClipRun512 h512 h512
  have h2048 := chainOmClip_eval omClipRun1024 omClipRun1024 h1024 h1024
  have h4096 := chainOmClip_eval omClipRun2048 omClipRun2048 h2048 h2048
  have h8192 := chainOmClip_eval omClipRun4096 omClipRun4096 h4096 h4096
  have h16384 := chainOmClip_eval omClipRun8192 omClipRun8192 h8192 h8192
  have hRun :
      omClipEval (omClipRun16384 (OmClipState.mk clipBounds z2 [])) =
        omClipEval (OmClipState.mk clipBounds z2 []) :=
    h16384 (OmClipState.mk clipBounds z2 [])
  unfold fastClipVecOutliers
  cases hr : omClipRun16384 (OmClipState.mk clipBounds z2 []) with
  | mk bsRem xsRem revMid =>
    rw [hr] at hRun
    dsimp only [omClipEval] at hRun ⊢
    rw [hRun, omReverse16384_eq_slow, omRevSlow_clipRevSlow clipBounds z2 [] [], List.append_nil]
    rfl

/-- Length preservation for `fastClipVecOutliers`. -/
theorem fastClipVecOutliers_length {d2 : Nat} (clipBounds z2 : List Int)
    (hb : clipBounds.length = d2) (hz2 : z2.length = d2) :
    (fastClipVecOutliers clipBounds z2).length = d2 := by
  rw [fastClipVecOutliers_eq_direct]
  induction d2 generalizing clipBounds z2 with
  | zero =>
    cases clipBounds with
    | nil => rfl
    | cons _ _ => nomatch hb
  | succ n ih =>
    cases clipBounds with
    | nil => nomatch hb
    | cons b bs =>
      cases z2 with
      | nil => nomatch hz2
      | cons x xs =>
        unfold omClipSlowDirect
        exact congrArg Nat.succ (ih bs xs (Nat.succ.inj hb) (Nat.succ.inj hz2))

/-- Reflection of `fastClipVecOutliers` onto canonical `clipVecOutliers`. -/
theorem fastClipVecOutliers_eq {d2 : Nat} (clipBounds z2 : List Int)
    (hb : clipBounds.length = d2) (hz2 : z2.length = d2) :
    vecOfList d2 (fastClipVecOutliers clipBounds z2) =
      clipVecOutliers (vecOfList d2 clipBounds) (vecOfList d2 z2) := by
  rw [fastClipVecOutliers_eq_direct]
  induction d2 generalizing clipBounds z2 with
  | zero =>
    funext i
    exact absurd i.isLt (Nat.not_lt_zero i.val)
  | succ n ih =>
    cases clipBounds with
    | nil => nomatch hb
    | cons b bs =>
      cases z2 with
      | nil => nomatch hz2
      | cons x xs =>
        funext ⟨idx, isLt⟩
        cases idx with
        | zero =>
          change clipCoordFast b x = clipCoord b x
          exact clipCoordFast_eq b x
        | succ j =>
          exact congrFun
            (ih bs xs (Nat.succ.inj hb) (Nat.succ.inj hz2))
            ⟨j, Nat.lt_of_succ_lt_succ isLt⟩

/-! ### 4.3 Pure-`Nat` 1-Column & 8-Column Binary-CPS Projections (`omProjCols16384`, fast path up to `16,384` coordinates) -/

private def omDotSlow (xs : List Int) : List Int → Int → Int :=
  match xs with
  | [] => fun _ acc => acc
  | x :: xs' => fun ys acc =>
    match ys with
    | [] => acc
    | y :: ys' => omDotSlow xs' ys' (Int.add acc (Int.mul x y))
termination_by structural xs

private theorem omDotSlow_acc (xs ys : List Int) (acc : Int) :
    omDotSlow xs ys acc = acc + omDotSlow xs ys 0 := by
  induction xs generalizing ys acc with
  | nil =>
    unfold omDotSlow
    exact (Int.add_zero acc).symm
  | cons x xs' ih =>
    cases ys with
    | nil =>
      unfold omDotSlow
      exact (Int.add_zero acc).symm
    | cons y ys' =>
      change omDotSlow xs' ys' (acc + x * y) = acc + omDotSlow xs' ys' (0 + x * y)
      rw [ih ys' (acc + x * y), ih ys' (0 + x * y)]
      omega

private inductive OmDotN where
  | mk (xs ys : List Int) (p n : Nat)

private def mkStrictOmDotN (xs ys : List Int) (v w : Nat) : OmDotN :=
  strictNatOm v fun p => strictNatOm w fun n => OmDotN.mk xs ys p n

private def stepPosOm1 (ax : Nat) (y : Int) (p n : Nat) (k : Nat → Nat → OmDotN) : OmDotN :=
  Int.casesOn y
    (fun ay => k (Nat.add p (Nat.mul ax ay)) n)
    (fun ay => k p (Nat.add n (Nat.mul ax (Nat.succ ay))))

private def stepNegOm1 (ax1 : Nat) (y : Int) (p n : Nat) (k : Nat → Nat → OmDotN) : OmDotN :=
  Int.casesOn y
    (fun ay => k p (Nat.add n (Nat.mul ax1 ay)))
    (fun ay => k (Nat.add p (Nat.mul ax1 (Nat.succ ay))) n)

private def omDotNStep1Raw (xs ys : List Int) (p n : Nat)
    (k : List Int → List Int → Nat → Nat → OmDotN) : OmDotN :=
  List.casesOn xs (mkStrictOmDotN [] ys p n) fun xv xsn =>
  List.casesOn ys (mkStrictOmDotN (xv :: xsn) [] p n) fun yv ysn =>
  Int.casesOn xv
    (fun ax => stepPosOm1 ax yv p n fun p1 n1 => k xsn ysn p1 n1)
    (fun ax => stepNegOm1 (Nat.succ ax) yv p n fun p1 n1 => k xsn ysn p1 n1)

private def omDotNStep2Raw (xs ys : List Int) (p n : Nat)
    (k : List Int → List Int → Nat → Nat → OmDotN) : OmDotN :=
  omDotNStep1Raw xs ys p n fun xs ys p n => omDotNStep1Raw xs ys p n k

private def omDotNStep4Raw (xs ys : List Int) (p n : Nat)
    (k : List Int → List Int → Nat → Nat → OmDotN) : OmDotN :=
  omDotNStep2Raw xs ys p n fun xs ys p n => omDotNStep2Raw xs ys p n k

private def omDotNStep8 (st : OmDotN) : OmDotN :=
  OmDotN.casesOn st fun xs ys p n =>
    omDotNStep4Raw xs ys p n fun xs ys p n =>
      omDotNStep4Raw xs ys p n mkStrictOmDotN

private def chainOmDotN (f g : OmDotN → OmDotN) (st : OmDotN) : OmDotN :=
  OmDotN.casesOn st fun xs ys p n =>
    List.casesOn xs (OmDotN.mk [] ys p n) fun xv xsn =>
      List.casesOn ys (OmDotN.mk (xv :: xsn) [] p n) fun yv ysn =>
        OmDotN.casesOn (f (OmDotN.mk (xv :: xsn) (yv :: ysn) p n)) fun xm ym pm nm =>
          List.casesOn xm (OmDotN.mk [] ym pm nm) fun xv2 xmn =>
            List.casesOn ym (OmDotN.mk (xv2 :: xmn) [] pm nm) fun yv2 ymn =>
              g (OmDotN.mk (xv2 :: xmn) (yv2 :: ymn) pm nm)

private def omDotNRun16 (st : OmDotN) : OmDotN := chainOmDotN omDotNStep8 omDotNStep8 st
private def omDotNRun32 (st : OmDotN) : OmDotN := chainOmDotN omDotNRun16 omDotNRun16 st
private def omDotNRun64 (st : OmDotN) : OmDotN := chainOmDotN omDotNRun32 omDotNRun32 st
private def omDotNRun128 (st : OmDotN) : OmDotN := chainOmDotN omDotNRun64 omDotNRun64 st
private def omDotNRun256 (st : OmDotN) : OmDotN := chainOmDotN omDotNRun128 omDotNRun128 st
private def omDotNRun512 (st : OmDotN) : OmDotN := chainOmDotN omDotNRun256 omDotNRun256 st
private def omDotNRun1024 (st : OmDotN) : OmDotN := chainOmDotN omDotNRun512 omDotNRun512 st
private def omDotNRun2048 (st : OmDotN) : OmDotN := chainOmDotN omDotNRun1024 omDotNRun1024 st
private def omDotNRun4096 (st : OmDotN) : OmDotN := chainOmDotN omDotNRun2048 omDotNRun2048 st
private def omDotNRun8192 (st : OmDotN) : OmDotN := chainOmDotN omDotNRun4096 omDotNRun4096 st
private def omDotNRun16384 (st : OmDotN) : OmDotN := chainOmDotN omDotNRun8192 omDotNRun8192 st

private def omDot16384 (xs ys : List Int) : Int :=
  OmDotN.casesOn (omDotNRun16384 (OmDotN.mk xs ys 0 0)) fun xsRem ysRem p n =>
    omDotSlow xsRem ysRem (Int.subNatNat p n)

private def omNormSq16384 (xs : List Int) : Int :=
  omDot16384 xs xs

private theorem subNatNat_eq_sub_om (p n : Nat) :
    Int.subNatNat p n = (p : Int) - (n : Int) :=
  Int.subNatNat_eq_coe

private theorem step_pos_int_om (az : Nat) (q : Int) (p n : Nat) :
    (match q with
      | Int.ofNat aq => Int.subNatNat (Nat.add p (Nat.mul az aq)) n
      | Int.negSucc aq => Int.subNatNat p (Nat.add n (Nat.mul az (Nat.succ aq)))) =
      Int.add (Int.subNatNat p n) (Int.mul (Int.ofNat az) q) := by
  cases q with
  | ofNat aq =>
    simp only [subNatNat_eq_sub_om]
    change ((p + az * aq : Nat) : Int) - (n : Int) = ((p : Int) - (n : Int)) + (az : Int) * (aq : Int)
    rw [Int.natCast_add, Int.natCast_mul]
    omega
  | negSucc aq =>
    simp only [subNatNat_eq_sub_om]
    have hmul : Int.mul (Int.ofNat az) (Int.negSucc aq) = -((az : Int) * ((aq + 1 : Nat) : Int)) := by
      change (az : Int) * (-(((aq + 1 : Nat) : Int))) = _
      exact Int.mul_neg (az : Int) ((aq + 1 : Nat) : Int)
    rw [hmul]
    change (p : Int) - ((n + az * (aq + 1) : Nat) : Int) =
      ((p : Int) - (n : Int)) + -((az : Int) * ((aq + 1 : Nat) : Int))
    rw [Int.natCast_add, Int.natCast_mul]
    omega

private theorem step_neg_int_om (az : Nat) (q : Int) (p n : Nat) :
    (match q with
      | Int.ofNat aq => Int.subNatNat p (Nat.add n (Nat.mul (Nat.succ az) aq))
      | Int.negSucc aq => Int.subNatNat (Nat.add p (Nat.mul (Nat.succ az) (Nat.succ aq))) n) =
      Int.add (Int.subNatNat p n) (Int.mul (Int.negSucc az) q) := by
  cases q with
  | ofNat aq =>
    simp only [subNatNat_eq_sub_om]
    have hmul : Int.mul (Int.negSucc az) (Int.ofNat aq) = -(((az + 1 : Nat) : Int) * (aq : Int)) := by
      change (-(((az + 1 : Nat) : Int))) * (aq : Int) = _
      exact Int.neg_mul ((az + 1 : Nat) : Int) (aq : Int)
    rw [hmul]
    change (p : Int) - ((n + (az + 1) * aq : Nat) : Int) =
      ((p : Int) - (n : Int)) + -(((az + 1 : Nat) : Int) * (aq : Int))
    rw [Int.natCast_add, Int.natCast_mul]
    omega
  | negSucc aq =>
    simp only [subNatNat_eq_sub_om]
    have hmul : Int.mul (Int.negSucc az) (Int.negSucc aq) =
        ((az + 1 : Nat) : Int) * ((aq + 1 : Nat) : Int) := by
      change (-(((az + 1 : Nat) : Int))) * (-(((aq + 1 : Nat) : Int))) = _
      exact Int.neg_mul_neg ((az + 1 : Nat) : Int) ((aq + 1 : Nat) : Int)
    rw [hmul]
    change ((p + (az + 1) * (aq + 1) : Nat) : Int) - (n : Int) =
      ((p : Int) - (n : Int)) + ((az + 1 : Nat) : Int) * ((aq + 1 : Nat) : Int)
    rw [Int.natCast_add, Int.natCast_mul]
    omega

private def omDotNEval (st : OmDotN) : Int :=
  OmDotN.casesOn st fun xs ys p n => omDotSlow xs ys (Int.subNatNat p n)

private theorem mkStrictOmDotN_eval (xs ys : List Int) (p n : Nat) :
    omDotNEval (mkStrictOmDotN xs ys p n) = omDotNEval (OmDotN.mk xs ys p n) := by
  unfold mkStrictOmDotN
  rw [strictNatOm_eq, strictNatOm_eq]

private theorem omDotNStep1Raw_eval (xs ys : List Int) (p n : Nat)
    (k : List Int → List Int → Nat → Nat → OmDotN)
    (hk : ∀ xs' ys' p' n', omDotNEval (k xs' ys' p' n') = omDotNEval (OmDotN.mk xs' ys' p' n')) :
    omDotNEval (omDotNStep1Raw xs ys p n k) = omDotNEval (OmDotN.mk xs ys p n) := by
  cases xs with
  | nil =>
    unfold omDotNStep1Raw
    dsimp only
    exact mkStrictOmDotN_eval [] ys p n
  | cons xv xsn =>
    cases ys with
    | nil =>
      unfold omDotNStep1Raw
      dsimp only
      exact mkStrictOmDotN_eval (xv :: xsn) [] p n
    | cons yv ysn =>
      cases xv with
      | ofNat ax =>
        cases yv with
        | ofNat ay =>
          unfold omDotNStep1Raw stepPosOm1
          dsimp only
          rw [hk]
          dsimp only [omDotNEval, omDotSlow]
          have hStep := step_pos_int_om ax (Int.ofNat ay) p n
          dsimp only at hStep
          rw [hStep]
        | negSucc ay =>
          unfold omDotNStep1Raw stepPosOm1
          dsimp only
          rw [hk]
          dsimp only [omDotNEval, omDotSlow]
          have hStep := step_pos_int_om ax (Int.negSucc ay) p n
          dsimp only at hStep
          rw [hStep]
      | negSucc ax =>
        cases yv with
        | ofNat ay =>
          unfold omDotNStep1Raw stepNegOm1
          dsimp only
          rw [hk]
          dsimp only [omDotNEval, omDotSlow]
          have hStep := step_neg_int_om ax (Int.ofNat ay) p n
          dsimp only at hStep
          rw [hStep]
        | negSucc ay =>
          unfold omDotNStep1Raw stepNegOm1
          dsimp only
          rw [hk]
          dsimp only [omDotNEval, omDotSlow]
          have hStep := step_neg_int_om ax (Int.negSucc ay) p n
          dsimp only at hStep
          rw [hStep]

private theorem omDotNStep2Raw_eval (xs ys : List Int) (p n : Nat)
    (k : List Int → List Int → Nat → Nat → OmDotN)
    (hk : ∀ xs' ys' p' n', omDotNEval (k xs' ys' p' n') = omDotNEval (OmDotN.mk xs' ys' p' n')) :
    omDotNEval (omDotNStep2Raw xs ys p n k) = omDotNEval (OmDotN.mk xs ys p n) :=
  omDotNStep1Raw_eval xs ys p n _ fun xs' ys' p' n' =>
    omDotNStep1Raw_eval xs' ys' p' n' k hk

private theorem omDotNStep4Raw_eval (xs ys : List Int) (p n : Nat)
    (k : List Int → List Int → Nat → Nat → OmDotN)
    (hk : ∀ xs' ys' p' n', omDotNEval (k xs' ys' p' n') = omDotNEval (OmDotN.mk xs' ys' p' n')) :
    omDotNEval (omDotNStep4Raw xs ys p n k) = omDotNEval (OmDotN.mk xs ys p n) :=
  omDotNStep2Raw_eval xs ys p n _ fun xs' ys' p' n' =>
    omDotNStep2Raw_eval xs' ys' p' n' k hk

private theorem omDotNStep8_eval (st : OmDotN) :
    omDotNEval (omDotNStep8 st) = omDotNEval st := by
  cases st with
  | mk xs ys p n =>
    exact omDotNStep4Raw_eval xs ys p n _ fun xs' ys' p' n' =>
      omDotNStep4Raw_eval xs' ys' p' n' mkStrictOmDotN mkStrictOmDotN_eval

private theorem chainOmDotN_eval (f g : OmDotN → OmDotN)
    (hf : ∀ s, omDotNEval (f s) = omDotNEval s)
    (hg : ∀ s, omDotNEval (g s) = omDotNEval s)
    (st : OmDotN) :
    omDotNEval (chainOmDotN f g st) = omDotNEval st := by
  cases st with
  | mk xs ys p n =>
    cases xs with
    | nil => rfl
    | cons xv xsn =>
      cases ys with
      | nil => rfl
      | cons yv ysn =>
        unfold chainOmDotN
        dsimp only
        have hf1 := hf (OmDotN.mk (xv :: xsn) (yv :: ysn) p n)
        cases hfm : f (OmDotN.mk (xv :: xsn) (yv :: ysn) p n) with
        | mk xm ym pm nm =>
          rw [hfm] at hf1
          dsimp only [omDotNEval] at hf1
          cases xm with
          | nil => exact hf1
          | cons xv2 xmn =>
            cases ym with
            | nil => exact hf1
            | cons yv2 ymn =>
              dsimp only
              exact (hg (OmDotN.mk (xv2 :: xmn) (yv2 :: ymn) pm nm)).trans hf1

private theorem omDot16384_eq_slow (xs ys : List Int) :
    omDot16384 xs ys = omDotSlow xs ys 0 := by
  have h16 := chainOmDotN_eval omDotNStep8 omDotNStep8 omDotNStep8_eval omDotNStep8_eval
  have h32 := chainOmDotN_eval omDotNRun16 omDotNRun16 h16 h16
  have h64 := chainOmDotN_eval omDotNRun32 omDotNRun32 h32 h32
  have h128 := chainOmDotN_eval omDotNRun64 omDotNRun64 h64 h64
  have h256 := chainOmDotN_eval omDotNRun128 omDotNRun128 h128 h128
  have h512 := chainOmDotN_eval omDotNRun256 omDotNRun256 h256 h256
  have h1024 := chainOmDotN_eval omDotNRun512 omDotNRun512 h512 h512
  have h2048 := chainOmDotN_eval omDotNRun1024 omDotNRun1024 h1024 h1024
  have h4096 := chainOmDotN_eval omDotNRun2048 omDotNRun2048 h2048 h2048
  have h8192 := chainOmDotN_eval omDotNRun4096 omDotNRun4096 h4096 h4096
  have h16384 := chainOmDotN_eval omDotNRun8192 omDotNRun8192 h8192 h8192
  have hRun :
      omDotNEval (omDotNRun16384 (OmDotN.mk xs ys 0 0)) =
        omDotNEval (OmDotN.mk xs ys 0 0) :=
    h16384 (OmDotN.mk xs ys 0 0)
  unfold omDot16384
  cases hr : omDotNRun16384 (OmDotN.mk xs ys 0 0) with
  | mk xsRem ysRem p n =>
    rw [hr] at hRun
    dsimp only [omDotNEval] at hRun ⊢
    exact hRun

private theorem omDotSlow_eq_dot {d : Nat} (xs ys : List Int)
    (hxs : xs.length = d) (hys : ys.length = d) :
    omDotSlow xs ys 0 = dot (vecOfList d xs) (vecOfList d ys) := by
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
        change omDotSlow xs' ys' (0 + x * y) = x * y + dot (vecOfList n xs') (vecOfList n ys')
        rw [omDotSlow_acc, Int.zero_add, ih xs' ys' (Nat.succ.inj hxs) (Nat.succ.inj hys)]

private theorem omDot16384_eq_dot {d : Nat} (xs ys : List Int)
    (hxs : xs.length = d) (hys : ys.length = d) :
    omDot16384 xs ys = dot (vecOfList d xs) (vecOfList d ys) := by
  rw [omDot16384_eq_slow]
  exact omDotSlow_eq_dot xs ys hxs hys

private theorem omNormSq16384_eq_normSq {d : Nat} (xs : List Int) (hxs : xs.length = d) :
    omNormSq16384 xs = normSq (vecOfList d xs) :=
  omDot16384_eq_dot xs xs hxs hxs

/-! ### 8-Column Fused Pure-`Nat` Binary-CPS Pass up to `16,384` Coordinates (`OmM8N`) -/

private inductive OmM8N where
  | mk (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
       (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)

private def mkStrictOmM8N (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (v0 w0 v1 w1 v2 w2 v3 w3 v4 w4 v5 w5 v6 w6 v7 w7 : Nat) : OmM8N :=
  strictNatOm v0 fun p0 => strictNatOm w0 fun n0 =>
  strictNatOm v1 fun p1 => strictNatOm w1 fun n1 =>
  strictNatOm v2 fun p2 => strictNatOm w2 fun n2 =>
  strictNatOm v3 fun p3 => strictNatOm w3 fun n3 =>
  strictNatOm v4 fun p4 => strictNatOm w4 fun n4 =>
  strictNatOm v5 fun p5 => strictNatOm w5 fun n5 =>
  strictNatOm v6 fun p6 => strictNatOm w6 fun n6 =>
  strictNatOm v7 fun p7 => strictNatOm w7 fun n7 =>
    OmM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7

private def stepPosOmM8 (az : Nat) (q : Int) (p n : Nat) (k : Nat → Nat → OmM8N) : OmM8N :=
  Int.casesOn q
    (fun aq => k (Nat.add p (Nat.mul az aq)) n)
    (fun aq => k p (Nat.add n (Nat.mul az (Nat.succ aq))))

private def stepNegOmM8 (az1 : Nat) (q : Int) (p n : Nat) (k : Nat → Nat → OmM8N) : OmM8N :=
  Int.casesOn q
    (fun aq => k p (Nat.add n (Nat.mul az1 aq)))
    (fun aq => k (Nat.add p (Nat.mul az1 (Nat.succ aq))) n)

private def omM8NStep1Raw (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → OmM8N) : OmM8N :=
  List.casesOn z
    (mkStrictOmM8N [] c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
    fun zv zn =>
  List.casesOn c0
    (mkStrictOmM8N (zv :: zn) [] c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
    fun q0 c0n =>
  List.casesOn c1
    (mkStrictOmM8N (zv :: zn) (q0 :: c0n) [] c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
    fun q1 c1n =>
  List.casesOn c2
    (mkStrictOmM8N (zv :: zn) (q0 :: c0n) (q1 :: c1n) [] c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
    fun q2 c2n =>
  List.casesOn c3
    (mkStrictOmM8N (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) [] c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
    fun q3 c3n =>
  List.casesOn c4
    (mkStrictOmM8N (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) [] c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
    fun q4 c4n =>
  List.casesOn c5
    (mkStrictOmM8N (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) [] c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
    fun q5 c5n =>
  List.casesOn c6
    (mkStrictOmM8N (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) [] c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
    fun q6 c6n =>
  List.casesOn c7
    (mkStrictOmM8N (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) [] p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
    fun q7 c7n =>
  Int.casesOn zv
    (fun az =>
      stepPosOmM8 az q0 p0 n0 fun p0 n0 =>
      stepPosOmM8 az q1 p1 n1 fun p1 n1 =>
      stepPosOmM8 az q2 p2 n2 fun p2 n2 =>
      stepPosOmM8 az q3 p3 n3 fun p3 n3 =>
      stepPosOmM8 az q4 p4 n4 fun p4 n4 =>
      stepPosOmM8 az q5 p5 n5 fun p5 n5 =>
      stepPosOmM8 az q6 p6 n6 fun p6 n6 =>
      stepPosOmM8 az q7 p7 n7 fun p7 n7 =>
        k zn c0n c1n c2n c3n c4n c5n c6n c7n p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
    (fun az =>
      let az1 := Nat.succ az
      stepNegOmM8 az1 q0 p0 n0 fun p0 n0 =>
      stepNegOmM8 az1 q1 p1 n1 fun p1 n1 =>
      stepNegOmM8 az1 q2 p2 n2 fun p2 n2 =>
      stepNegOmM8 az1 q3 p3 n3 fun p3 n3 =>
      stepNegOmM8 az1 q4 p4 n4 fun p4 n4 =>
      stepNegOmM8 az1 q5 p5 n5 fun p5 n5 =>
      stepNegOmM8 az1 q6 p6 n6 fun p6 n6 =>
      stepNegOmM8 az1 q7 p7 n7 fun p7 n7 =>
        k zn c0n c1n c2n c3n c4n c5n c6n c7n p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)

private def omM8NStep2Raw (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → OmM8N) : OmM8N :=
  omM8NStep1Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7
    fun z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
      omM8NStep1Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 k

private def omM8NStep4Raw (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → OmM8N) : OmM8N :=
  omM8NStep2Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7
    fun z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
      omM8NStep2Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 k

private def omM8NStep8 (st : OmM8N) : OmM8N :=
  OmM8N.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
    omM8NStep4Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7
      fun z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
        omM8NStep4Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7
          mkStrictOmM8N

private def chainOmM8N (f g : OmM8N → OmM8N) (st : OmM8N) : OmM8N :=
  OmM8N.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
    List.casesOn z
      (OmM8N.mk [] c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
      fun zv zn =>
        OmM8N.casesOn
          (f (OmM8N.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7))
          fun zm d0 d1 d2 d3 d4 d5 d6 d7 q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7 =>
            List.casesOn zm
              (OmM8N.mk [] d0 d1 d2 d3 d4 d5 d6 d7 q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7)
              fun zv2 zmn =>
                List.casesOn d0
                  (OmM8N.mk (zv2 :: zmn) [] d1 d2 d3 d4 d5 d6 d7 q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7)
                  fun x0 d0n =>
                    g (OmM8N.mk (zv2 :: zmn) (x0 :: d0n) d1 d2 d3 d4 d5 d6 d7 q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7)

private def omM8NRun16 (st : OmM8N) : OmM8N := chainOmM8N omM8NStep8 omM8NStep8 st
private def omM8NRun32 (st : OmM8N) : OmM8N := chainOmM8N omM8NRun16 omM8NRun16 st
private def omM8NRun64 (st : OmM8N) : OmM8N := chainOmM8N omM8NRun32 omM8NRun32 st
private def omM8NRun128 (st : OmM8N) : OmM8N := chainOmM8N omM8NRun64 omM8NRun64 st
private def omM8NRun256 (st : OmM8N) : OmM8N := chainOmM8N omM8NRun128 omM8NRun128 st
private def omM8NRun512 (st : OmM8N) : OmM8N := chainOmM8N omM8NRun256 omM8NRun256 st
private def omM8NRun1024 (st : OmM8N) : OmM8N := chainOmM8N omM8NRun512 omM8NRun512 st
private def omM8NRun2048 (st : OmM8N) : OmM8N := chainOmM8N omM8NRun1024 omM8NRun1024 st
private def omM8NRun4096 (st : OmM8N) : OmM8N := chainOmM8N omM8NRun2048 omM8NRun2048 st
private def omM8NRun8192 (st : OmM8N) : OmM8N := chainOmM8N omM8NRun4096 omM8NRun4096 st
private def omM8NRun16384 (st : OmM8N) : OmM8N := chainOmM8N omM8NRun8192 omM8NRun8192 st

private def evalOm8Cols16384 (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (tail : List Int) : List Int :=
  OmM8N.casesOn
    (omM8NRun16384 (OmM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0))
    fun zRem d0 d1 d2 d3 d4 d5 d6 d7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
      omDotSlow d0 zRem (Int.subNatNat p0 n0) ::
      omDotSlow d1 zRem (Int.subNatNat p1 n1) ::
      omDotSlow d2 zRem (Int.subNatNat p2 n2) ::
      omDotSlow d3 zRem (Int.subNatNat p3 n3) ::
      omDotSlow d4 zRem (Int.subNatNat p4 n4) ::
      omDotSlow d5 zRem (Int.subNatNat p5 n5) ::
      omDotSlow d6 zRem (Int.subNatNat p6 n6) ::
      omDotSlow d7 zRem (Int.subNatNat p7 n7) :: tail

private def omProjColsTail16384 (z : List Int) (cols : List (List Int)) : List Int :=
  match cols with
  | [] => []
  | c :: cs => omDot16384 c z :: omProjColsTail16384 z cs
termination_by structural cols

private def omProjColsBlock8 (z : List Int) (cols : List (List Int))
    (cont : List (List Int) → List Int) : List Int :=
  List.casesOn cols [] fun c0 r1 =>
  List.casesOn r1 (omProjColsTail16384 z cols) fun c1 r2 =>
  List.casesOn r2 (omProjColsTail16384 z cols) fun c2 r3 =>
  List.casesOn r3 (omProjColsTail16384 z cols) fun c3 r4 =>
  List.casesOn r4 (omProjColsTail16384 z cols) fun c4 r5 =>
  List.casesOn r5 (omProjColsTail16384 z cols) fun c5 r6 =>
  List.casesOn r6 (omProjColsTail16384 z cols) fun c6 r7 =>
  List.casesOn r7 (omProjColsTail16384 z cols) fun c7 r8 =>
    evalOm8Cols16384 z c0 c1 c2 c3 c4 c5 c6 c7 (cont r8)

private def omProjCols16384 (cols : List (List Int)) (z : List Int) : List Int :=
  forceShortVec (
    omProjColsBlock8 z cols fun r8 =>
    omProjColsBlock8 z r8 fun r16 =>
    omProjColsBlock8 z r16 fun r24 =>
    omProjColsBlock8 z r24 fun r32 =>
      omProjColsTail16384 z r32)

private def omM8NEval (tail : List Int) (st : OmM8N) : List Int :=
  OmM8N.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
    omDotSlow c0 z (Int.subNatNat p0 n0) ::
    omDotSlow c1 z (Int.subNatNat p1 n1) ::
    omDotSlow c2 z (Int.subNatNat p2 n2) ::
    omDotSlow c3 z (Int.subNatNat p3 n3) ::
    omDotSlow c4 z (Int.subNatNat p4 n4) ::
    omDotSlow c5 z (Int.subNatNat p5 n5) ::
    omDotSlow c6 z (Int.subNatNat p6 n6) ::
    omDotSlow c7 z (Int.subNatNat p7 n7) :: tail

private theorem mkStrictOmM8N_eq (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (v0 w0 v1 w1 v2 w2 v3 w3 v4 w4 v5 w5 v6 w6 v7 w7 : Nat) :
    mkStrictOmM8N z c0 c1 c2 c3 c4 c5 c6 c7 v0 w0 v1 w1 v2 w2 v3 w3 v4 w4 v5 w5 v6 w6 v7 w7 =
      OmM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 v0 w0 v1 w1 v2 w2 v3 w3 v4 w4 v5 w5 v6 w6 v7 w7 := by
  unfold mkStrictOmM8N
  simp only [strictNatOm_eq]

private theorem stepPosOmM8_spec {R : OmM8N → Prop} (az : Nat) (q : Int) (p n : Nat)
    (k : Nat → Nat → OmM8N)
    (hk : ∀ p' n',
      Int.subNatNat p' n' = Int.add (Int.subNatNat p n) (Int.mul q (Int.ofNat az)) →
      R (k p' n')) :
    R (stepPosOmM8 az q p n k) := by
  cases q with
  | ofNat aq =>
    unfold stepPosOmM8; dsimp only; apply hk
    rw [subNatNat_eq_sub_om, subNatNat_eq_sub_om]
    change ((p + az * aq : Nat) : Int) - (n : Int) = (p : Int) - (n : Int) + (aq : Int) * (az : Int)
    rw [Int.natCast_add, Int.natCast_mul, Int.mul_comm (az : Int) (aq : Int)]
    omega
  | negSucc aq =>
    unfold stepPosOmM8; dsimp only; apply hk
    rw [subNatNat_eq_sub_om, subNatNat_eq_sub_om]
    have hq : Int.mul (Int.negSucc aq) (Int.ofNat az) = -(((aq + 1 : Nat) : Int) * (az : Int)) := by
      change (-(((aq + 1 : Nat) : Int))) * (az : Int) = _
      exact Int.neg_mul ((aq + 1 : Nat) : Int) (az : Int)
    rw [hq]
    change (p : Int) - ((n + az * (aq + 1) : Nat) : Int) =
      (p : Int) - (n : Int) + -(((aq + 1 : Nat) : Int) * (az : Int))
    rw [Int.natCast_add, Int.natCast_mul, Int.mul_comm (az : Int) ((aq + 1 : Nat) : Int)]
    omega

private theorem stepNegOmM8_spec {R : OmM8N → Prop} (az : Nat) (q : Int) (p n : Nat)
    (k : Nat → Nat → OmM8N)
    (hk : ∀ p' n',
      Int.subNatNat p' n' = Int.add (Int.subNatNat p n) (Int.mul q (Int.negSucc az)) →
      R (k p' n')) :
    R (stepNegOmM8 (Nat.succ az) q p n k) := by
  cases q with
  | ofNat aq =>
    unfold stepNegOmM8; dsimp only; apply hk
    rw [subNatNat_eq_sub_om, subNatNat_eq_sub_om]
    have hq : Int.mul (Int.ofNat aq) (Int.negSucc az) = -((aq : Int) * ((az + 1 : Nat) : Int)) := by
      change (aq : Int) * (-(((az + 1 : Nat) : Int))) = _
      exact Int.mul_neg (aq : Int) ((az + 1 : Nat) : Int)
    rw [hq]
    change (p : Int) - ((n + (az + 1) * aq : Nat) : Int) =
      (p : Int) - (n : Int) + -((aq : Int) * ((az + 1 : Nat) : Int))
    rw [Int.natCast_add, Int.natCast_mul, Int.mul_comm ((az + 1 : Nat) : Int) (aq : Int)]
    omega
  | negSucc aq =>
    unfold stepNegOmM8; dsimp only; apply hk
    rw [subNatNat_eq_sub_om, subNatNat_eq_sub_om]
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

private theorem omM8NStep1Raw_eval (tail : List Int) (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → OmM8N)
    (hk : ∀ z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7,
      omM8NEval tail (k z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7) =
        omM8NEval tail (OmM8N.mk z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7)) :
    omM8NEval tail
      (omM8NStep1Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 k) =
    omM8NEval tail
      (OmM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7) := by
  cases z with
  | nil => unfold omM8NStep1Raw; dsimp only; rw [mkStrictOmM8N_eq]
  | cons zv zn =>
    cases c0 with | nil => unfold omM8NStep1Raw; dsimp only; rw [mkStrictOmM8N_eq] | cons q0 c0n =>
    cases c1 with | nil => unfold omM8NStep1Raw; dsimp only; rw [mkStrictOmM8N_eq] | cons q1 c1n =>
    cases c2 with | nil => unfold omM8NStep1Raw; dsimp only; rw [mkStrictOmM8N_eq] | cons q2 c2n =>
    cases c3 with | nil => unfold omM8NStep1Raw; dsimp only; rw [mkStrictOmM8N_eq] | cons q3 c3n =>
    cases c4 with | nil => unfold omM8NStep1Raw; dsimp only; rw [mkStrictOmM8N_eq] | cons q4 c4n =>
    cases c5 with | nil => unfold omM8NStep1Raw; dsimp only; rw [mkStrictOmM8N_eq] | cons q5 c5n =>
    cases c6 with | nil => unfold omM8NStep1Raw; dsimp only; rw [mkStrictOmM8N_eq] | cons q6 c6n =>
    cases c7 with | nil => unfold omM8NStep1Raw; dsimp only; rw [mkStrictOmM8N_eq] | cons q7 c7n =>
    cases zv with
    | ofNat az =>
      unfold omM8NStep1Raw; dsimp only
      let R (st : OmM8N) : Prop :=
        omM8NEval tail st =
          omM8NEval tail (OmM8N.mk (Int.ofNat az :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n)
            (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n)
            p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
      change R _
      apply stepPosOmM8_spec; intro p0' n0' hp0
      apply stepPosOmM8_spec; intro p1' n1' hp1
      apply stepPosOmM8_spec; intro p2' n2' hp2
      apply stepPosOmM8_spec; intro p3' n3' hp3
      apply stepPosOmM8_spec; intro p4' n4' hp4
      apply stepPosOmM8_spec; intro p5' n5' hp5
      apply stepPosOmM8_spec; intro p6' n6' hp6
      apply stepPosOmM8_spec; intro p7' n7' hp7
      dsimp only [R]
      rw [hk]; dsimp only [omM8NEval]; rw [hp0, hp1, hp2, hp3, hp4, hp5, hp6, hp7]; rfl
    | negSucc az =>
      unfold omM8NStep1Raw; dsimp only
      let R (st : OmM8N) : Prop :=
        omM8NEval tail st =
          omM8NEval tail (OmM8N.mk (Int.negSucc az :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n)
            (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n)
            p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
      change R _
      apply stepNegOmM8_spec; intro p0' n0' hp0
      apply stepNegOmM8_spec; intro p1' n1' hp1
      apply stepNegOmM8_spec; intro p2' n2' hp2
      apply stepNegOmM8_spec; intro p3' n3' hp3
      apply stepNegOmM8_spec; intro p4' n4' hp4
      apply stepNegOmM8_spec; intro p5' n5' hp5
      apply stepNegOmM8_spec; intro p6' n6' hp6
      apply stepNegOmM8_spec; intro p7' n7' hp7
      dsimp only [R]
      rw [hk]; dsimp only [omM8NEval]; rw [hp0, hp1, hp2, hp3, hp4, hp5, hp6, hp7]; rfl

private theorem omM8NStep2Raw_eval (tail : List Int) (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → OmM8N)
    (hk : ∀ z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7,
      omM8NEval tail (k z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7) =
        omM8NEval tail (OmM8N.mk z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7)) :
    omM8NEval tail (omM8NStep2Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 k) =
      omM8NEval tail (OmM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7) :=
  omM8NStep1Raw_eval tail z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 _
    fun z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7 =>
      omM8NStep1Raw_eval tail z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7 k hk

private theorem omM8NStep4Raw_eval (tail : List Int) (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → OmM8N)
    (hk : ∀ z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7,
      omM8NEval tail (k z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7) =
        omM8NEval tail (OmM8N.mk z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7)) :
    omM8NEval tail (omM8NStep4Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 k) =
      omM8NEval tail (OmM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7) :=
  omM8NStep2Raw_eval tail z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 _
    fun z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7 =>
      omM8NStep2Raw_eval tail z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7 k hk

private theorem omM8NStep8_eval (tail : List Int) (st : OmM8N) :
    omM8NEval tail (omM8NStep8 st) = omM8NEval tail st := by
  cases st with
  | mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
    exact omM8NStep4Raw_eval tail z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 _
      fun z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7 =>
        omM8NStep4Raw_eval tail z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7
          mkStrictOmM8N
          (fun z'' d0 d1 d2 d3 d4 d5 d6 d7 a0 b0 a1 b1 a2 b2 a3 b3 a4 b4 a5 b5 a6 b6 a7 b7 =>
            congrArg (omM8NEval tail)
              (mkStrictOmM8N_eq z'' d0 d1 d2 d3 d4 d5 d6 d7 a0 b0 a1 b1 a2 b2 a3 b3 a4 b4 a5 b5 a6 b6 a7 b7))

private theorem omDotSlow_nil_right (c : List Int) (acc : Int) :
    omDotSlow c [] acc = acc := by
  cases c <;> rfl

private theorem chainOmM8N_eval (tail : List Int) (f g : OmM8N → OmM8N)
    (hf : ∀ s, omM8NEval tail (f s) = omM8NEval tail s)
    (hg : ∀ s, omM8NEval tail (g s) = omM8NEval tail s)
    (st : OmM8N) :
    omM8NEval tail (chainOmM8N f g st) = omM8NEval tail st := by
  cases st with
  | mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
    cases z with
    | nil => rfl
    | cons zv zn =>
      unfold chainOmM8N
      dsimp only
      have hf1 := hf (OmM8N.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
      cases hfm : f (OmM8N.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7) with
      | mk zm d0 d1 d2 d3 d4 d5 d6 d7 q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7 =>
        rw [hfm] at hf1
        dsimp only at hf1 ⊢
        cases zm with
        | nil => exact hf1
        | cons zv2 zmn =>
          cases d0 with
          | nil => exact hf1
          | cons x0 d0n =>
            exact (hg (OmM8N.mk (zv2 :: zmn) (x0 :: d0n) d1 d2 d3 d4 d5 d6 d7 q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7)).trans hf1

private theorem evalOm8Cols16384_eq (z c0 c1 c2 c3 c4 c5 c6 c7 tail : List Int) :
    evalOm8Cols16384 z c0 c1 c2 c3 c4 c5 c6 c7 tail =
      omDot16384 c0 z :: omDot16384 c1 z :: omDot16384 c2 z :: omDot16384 c3 z ::
      omDot16384 c4 z :: omDot16384 c5 z :: omDot16384 c6 z :: omDot16384 c7 z :: tail := by
  have h16 := chainOmM8N_eval tail omM8NStep8 omM8NStep8 (omM8NStep8_eval tail) (omM8NStep8_eval tail)
  have h32 := chainOmM8N_eval tail omM8NRun16 omM8NRun16 h16 h16
  have h64 := chainOmM8N_eval tail omM8NRun32 omM8NRun32 h32 h32
  have h128 := chainOmM8N_eval tail omM8NRun64 omM8NRun64 h64 h64
  have h256 := chainOmM8N_eval tail omM8NRun128 omM8NRun128 h128 h128
  have h512 := chainOmM8N_eval tail omM8NRun256 omM8NRun256 h256 h256
  have h1024 := chainOmM8N_eval tail omM8NRun512 omM8NRun512 h512 h512
  have h2048 := chainOmM8N_eval tail omM8NRun1024 omM8NRun1024 h1024 h1024
  have h4096 := chainOmM8N_eval tail omM8NRun2048 omM8NRun2048 h2048 h2048
  have h8192 := chainOmM8N_eval tail omM8NRun4096 omM8NRun4096 h4096 h4096
  have h16384 := chainOmM8N_eval tail omM8NRun8192 omM8NRun8192 h8192 h8192
  have hRun :
      omM8NEval tail
          (omM8NRun16384 (OmM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0)) =
        omM8NEval tail (OmM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0) :=
    h16384 (OmM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0)
  unfold evalOm8Cols16384
  cases hr : omM8NRun16384 (OmM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0) with
  | mk zRem d0 d1 d2 d3 d4 d5 d6 d7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
    rw [hr] at hRun
    dsimp only [omM8NEval] at hRun ⊢
    rw [hRun]
    iterate 8 rw [omDot16384_eq_slow]
    rfl

private theorem omProjColsBlock8_eq (z : List Int) (cols : List (List Int))
    (cont : List (List Int) → List Int)
    (hCont : ∀ r, cont r = omProjColsTail16384 z r) :
    omProjColsBlock8 z cols cont = omProjColsTail16384 z cols := by
  cases cols with | nil => rfl | cons c0 r1 =>
  cases r1 with | nil => rfl | cons c1 r2 =>
  cases r2 with | nil => rfl | cons c2 r3 =>
  cases r3 with | nil => rfl | cons c3 r4 =>
  cases r4 with | nil => rfl | cons c4 r5 =>
  cases r5 with | nil => rfl | cons c5 r6 =>
  cases r6 with | nil => rfl | cons c6 r7 =>
  cases r7 with
  | nil => rfl
  | cons c7 r8 =>
    unfold omProjColsBlock8
    dsimp only
    rw [evalOm8Cols16384_eq, hCont r8]
    rfl

private theorem forceShortVec_eq_om (xs : List Int) : forceShortVec xs = xs :=
  Platonic.FastEval.forceShortVec_eq xs

private theorem omProjCols16384_eq_tail (cols : List (List Int)) (z : List Int) :
    omProjCols16384 cols z = omProjColsTail16384 z cols := by
  unfold omProjCols16384
  rw [forceShortVec_eq_om]
  exact omProjColsBlock8_eq z cols _ fun r8 =>
    omProjColsBlock8_eq z r8 _ fun r16 =>
    omProjColsBlock8_eq z r16 _ fun r24 =>
    omProjColsBlock8_eq z r24 _ fun r32 => rfl

private theorem omProjCols16384_length {k : Nat} (cols : List (List Int)) (z : List Int)
    (hLen : cols.length = k) :
    (omProjCols16384 cols z).length = k := by
  rw [omProjCols16384_eq_tail]
  induction k generalizing cols with
  | zero =>
    cases cols with
    | nil => rfl
    | cons _ _ => nomatch hLen
  | succ n ih =>
    cases cols with
    | nil => nomatch hLen
    | cons c cs =>
      unfold omProjColsTail16384
      exact congrArg Nat.succ (ih cs (Nat.succ.inj hLen))

private theorem omProjCols16384_eq_matVec {d k : Nat} (cols : List (List Int)) (z : List Int)
    (hColsLen : cols.length = k)
    (hColD : ∀ col ∈ cols, col.length = d)
    (hz : z.length = d) :
    vecOfList k (omProjCols16384 cols z) =
      matVec (transpose (matOfCols d k cols)) (vecOfList d z) := by
  rw [omProjCols16384_eq_tail]
  induction k generalizing cols with
  | zero =>
    funext i
    exact absurd i.isLt (Nat.not_lt_zero i.val)
  | succ n ih =>
    cases cols with
    | nil => nomatch hColsLen
    | cons col cols' =>
      funext ⟨idx, isLt⟩
      cases idx with
      | zero =>
        change omDot16384 col z = dot (vecOfList d col) (vecOfList d z)
        exact omDot16384_eq_dot col z (hColD col (List.Mem.head cols')) hz
      | succ j =>
        exact congrFun
          (ih cols' (Nat.succ.inj hColsLen) (fun c hc => hColD c (List.Mem.tail col hc)))
          ⟨j, Nat.lt_of_succ_lt_succ isLt⟩

/-! ### 4.4 Self-Contained Dual Residual Reflection & Fast Certificate Evaluators -/

private theorem listSubScaled_length_om {k : Nat} (acc col : List Int) (c : Int)
    (hAcc : acc.length = k) (hCol : col.length = k) :
    (listSubScaled acc col c).length = k := by
  induction k generalizing acc col with
  | zero =>
    cases acc with
    | nil => rfl
    | cons _ _ => nomatch hAcc
  | succ n ih =>
    cases acc with
    | nil => nomatch hAcc
    | cons a acc' =>
      cases col with
      | nil => nomatch hCol
      | cons q col' =>
        unfold listSubScaled
        exact congrArg Nat.succ (ih acc' col' (Nat.succ.inj hAcc) (Nat.succ.inj hCol))

private theorem listSubScaled_eq_om {k : Nat} (acc col : List Int) (c : Int)
    (hAcc : acc.length = k) (hCol : col.length = k) :
    vecOfList k (listSubScaled acc col c) =
      vecSub (vecOfList k acc) (vecScale c (vecOfList k col)) := by
  induction k generalizing acc col with
  | zero =>
    funext i
    exact absurd i.isLt (Nat.not_lt_zero i.val)
  | succ n ih =>
    cases acc with
    | nil => nomatch hAcc
    | cons a acc' =>
      cases col with
      | nil => nomatch hCol
      | cons q col' =>
        funext ⟨idx, isLt⟩
        cases idx with
        | zero => rfl
        | succ j =>
          exact congrFun
            (ih acc' col' (Nat.succ.inj hAcc) (Nat.succ.inj hCol))
            ⟨j, Nat.lt_of_succ_lt_succ isLt⟩

private theorem subColsScaled_length_om {k r : Nat} (wRows : List (List Int)) (g acc : List Int)
    (hwLen : wRows.length = r)
    (hwK : ∀ row ∈ wRows, row.length = k)
    (hg : g.length = r)
    (hAcc : acc.length = k) :
    (subColsScaled wRows g acc).length = k := by
  induction r generalizing wRows g acc with
  | zero =>
    cases wRows with
    | nil => exact hAcc
    | cons _ _ => nomatch hwLen
  | succ n ih =>
    cases wRows with
    | nil => nomatch hwLen
    | cons row wRows' =>
      cases g with
      | nil => nomatch hg
      | cons gv g' =>
        unfold subColsScaled
        dsimp only
        have hRow : row.length = k := hwK row (List.Mem.head wRows')
        exact ih wRows' g' (listSubScaled acc row gv)
          (Nat.succ.inj hwLen)
          (fun rw hrw => hwK rw (List.Mem.tail row hrw))
          (Nat.succ.inj hg)
          (listSubScaled_length_om acc row gv hAcc hRow)

private theorem subColsScaled_eq_om {k r : Nat} (wRows : List (List Int)) (g acc : List Int)
    (hwLen : wRows.length = r)
    (hwK : ∀ row ∈ wRows, row.length = k)
    (hg : g.length = r)
    (hAcc : acc.length = k) :
    vecOfList k (subColsScaled wRows g acc) =
      vecSub (vecOfList k acc) (matVec (transpose (matOfRows r k wRows)) (vecOfList r g)) := by
  induction r generalizing wRows g acc with
  | zero =>
    cases wRows with
    | nil =>
      funext i
      change listGetInt acc i.val = listGetInt acc i.val - 0
      omega
    | cons _ _ => nomatch hwLen
  | succ n ih =>
    cases wRows with
    | nil => nomatch hwLen
    | cons row wRows' =>
      cases g with
      | nil => nomatch hg
      | cons gv g' =>
        unfold subColsScaled
        dsimp only
        have hRow : row.length = k := hwK row (List.Mem.head wRows')
        have hNextLen : (listSubScaled acc row gv).length = k :=
          listSubScaled_length_om acc row gv hAcc hRow
        rw [ih wRows' g' (listSubScaled acc row gv)
              (Nat.succ.inj hwLen)
              (fun rw hrw => hwK rw (List.Mem.tail row hrw))
              (Nat.succ.inj hg)
              hNextLen,
            listSubScaled_eq_om acc row gv hAcc hRow]
        funext i
        change (listGetInt acc i.val - gv * listGetInt row i.val) -
            (matVec (transpose (matOfRows n k wRows')) (vecOfList n g')) i =
          listGetInt acc i.val -
            (listGetInt row i.val * gv +
              (matVec (transpose (matOfRows n k wRows')) (vecOfList n g')) i)
        rw [Int.mul_comm gv (listGetInt row i.val)]
        omega

/-- Zero-axiom (`collectAxioms == []`) Outlier-Gated Mahalanobis halfspace
    evaluator over `List Int` and column-major `qCols : List (List Int)`. -/
def fastOutlierGatedMahalanobisCert
    (clipBounds : List Int) (qCols wRows : List (List Int))
    (h g : List Int) (sMah tau epsMahSq epsIsoSq : Int) (z2 : List Int) : Bool :=
  (intPosBoolOm sMah && (intNonnegBoolOm epsMahSq && intNonnegBoolOm epsIsoSq)) &&
    omAllNonneg16384 clipBounds &&
    let zClip := fastClipVecOutliers clipBounds z2
    let u2 := omProjCols16384 qCols zClip
    let m2 := listDot h u2 - tau
    let rH := fastDualDecompResidual sMah wRows h g
    intNonnegBoolOm m2 &&
      fastTwoTermSqrtFreeCert (listNormSq g * epsMahSq) (listNormSq rH * epsIsoSq) (sMah * m2)

/-- Exact reflection of `fastOutlierGatedMahalanobisCert` onto `outlierGatedMahalanobisCert`. -/
theorem fastOutlierGatedMahalanobisCert_eq {d2 r k : Nat}
    (clipBounds : List Int) (qCols wRows : List (List Int))
    (h g : List Int) (sMah tau epsMahSq epsIsoSq : Int) (z2 : List Int)
    (hClipLen : clipBounds.length = d2)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hhLen : h.length = k) (hgLen : g.length = r) (hz2Len : z2.length = d2) :
    fastOutlierGatedMahalanobisCert clipBounds qCols wRows h g sMah tau epsMahSq epsIsoSq z2 =
      outlierGatedMahalanobisCert
        (vecOfList d2 clipBounds) (matOfCols d2 k qCols) (matOfRows r k wRows)
        (vecOfList k h) (vecOfList r g) sMah tau epsMahSq epsIsoSq (vecOfList d2 z2) := by
  unfold fastOutlierGatedMahalanobisCert outlierGatedMahalanobisCert mahalanobisHalfspaceCert
  have hScalarsEq :
      (intPosBoolOm sMah && (intNonnegBoolOm epsMahSq && intNonnegBoolOm epsIsoSq)) =
        decide (0 < sMah ∧ 0 ≤ epsMahSq ∧ 0 ≤ epsIsoSq) := by
    rw [intPosBoolOm_eq, intNonnegBoolOm_eq, intNonnegBoolOm_eq]
    if h1 : 0 < sMah then
      if h2 : 0 ≤ epsMahSq then
        if h3 : 0 ≤ epsIsoSq then simp [h1, h2, h3] else simp [h1, h2, h3]
      else
        if h3 : 0 ≤ epsIsoSq then simp [h1, h2, h3] else simp [h1, h2, h3]
    else
      if h2 : 0 ≤ epsMahSq then
        if h3 : 0 ≤ epsIsoSq then simp [h1, h2, h3] else simp [h1, h2, h3]
      else
        if h3 : 0 ≤ epsIsoSq then simp [h1, h2, h3] else simp [h1, h2, h3]
  rw [hScalarsEq, omAllNonneg16384_eq_finAll clipBounds hClipLen]
  have hzClipLen : (fastClipVecOutliers clipBounds z2).length = d2 :=
    fastClipVecOutliers_length clipBounds z2 hClipLen hz2Len
  have hu2Len : (omProjCols16384 qCols (fastClipVecOutliers clipBounds z2)).length = k :=
    omProjCols16384_length qCols _ hqLen
  have hu2Eq :
      vecOfList k (omProjCols16384 qCols (fastClipVecOutliers clipBounds z2)) =
        matVec (transpose (matOfCols d2 k qCols))
          (clipVecOutliers (vecOfList d2 clipBounds) (vecOfList d2 z2)) := by
    rw [omProjCols16384_eq_matVec qCols _ hqLen hqD2 hzClipLen,
        fastClipVecOutliers_eq clipBounds z2 hClipLen hz2Len]
  have hm2Eq :
      listDot h (omProjCols16384 qCols (fastClipVecOutliers clipBounds z2)) - tau =
        dot (vecOfList k h)
          (matVec (transpose (matOfCols d2 k qCols))
            (clipVecOutliers (vecOfList d2 clipBounds) (vecOfList d2 z2))) - tau := by
    rw [listDot_eq_dot h _ hhLen hu2Len, hu2Eq]
  have hrHLen : (fastDualDecompResidual sMah wRows h g).length = k := by
    unfold fastDualDecompResidual
    rw [forceShortVec_eq_om]
    have hShLen : (listScale sMah h).length = k := by
      rw [listScale_length]
      exact hhLen
    exact subColsScaled_length_om wRows g (listScale sMah h) hwLen hwK hgLen hShLen
  have hrHEq :
      vecOfList k (fastDualDecompResidual sMah wRows h g) =
        dualDecompResidual sMah (matOfRows r k wRows) (vecOfList k h) (vecOfList r g) := by
    unfold fastDualDecompResidual dualDecompResidual
    rw [forceShortVec_eq_om]
    have hShLen : (listScale sMah h).length = k := by
      rw [listScale_length]
      exact hhLen
    rw [subColsScaled_eq_om wRows g (listScale sMah h) hwLen hwK hgLen hShLen,
        listScale_eq_vecScale sMah h hhLen]
  dsimp only
  rw [intNonnegBoolOm_eq, hm2Eq, listNormSq_eq_normSq g hgLen,
      listNormSq_eq_normSq (fastDualDecompResidual sMah wRows h g) hrHLen, hrHEq]
  rfl

/-- **Headline (`fastOutlierGatedMahalanobisCert_sound`):**
    List form of `outlier_gated_mahalanobis_transport_sound`: if
    `fastOutlierGatedMahalanobisCert ... z2 = true` on lists of the stated lengths and the two
    pair residual bounds on `(z₁, clipped z₂)` hold (`hMah`, `hIso`), then `tau ≤ ⟨h, Pᵀ z₁⟩`.
    The statement has no dimension bound; the residual bounds are hypotheses. -/
theorem fastOutlierGatedMahalanobisCert_sound {d1 d2 r k : Nat}
    (clipBounds : List Int) (pCols qCols wRows : List (List Int))
    (h g : List Int) (sMah tau epsMahSq epsIsoSq : Int) (z1 z2 : List Int)
    (hClipLen : clipBounds.length = d2)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hhLen : h.length = k) (hgLen : g.length = r) (hz2Len : z2.length = d2)
    (hMah :
      WhitenedResidualSq
        (matOfRows r k wRows) (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1)
        (clipVecOutliers (vecOfList d2 clipBounds) (vecOfList d2 z2)) ≤ epsMahSq)
    (hIso :
      AlignmentResidualSq
        (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1)
        (clipVecOutliers (vecOfList d2 clipBounds) (vecOfList d2 z2)) ≤ epsIsoSq)
    (hCert :
      fastOutlierGatedMahalanobisCert
        clipBounds qCols wRows h g sMah tau epsMahSq epsIsoSq z2 = true) :
    tau ≤ dot (vecOfList k h) (matVec (transpose (matOfCols d1 k pCols)) (vecOfList d1 z1)) := by
  rw [fastOutlierGatedMahalanobisCert_eq
        clipBounds qCols wRows h g sMah tau epsMahSq epsIsoSq z2
        hClipLen hqLen hqD2 hwLen hwK hhLen hgLen hz2Len] at hCert
  exact (outlier_gated_mahalanobis_transport_sound
    (vecOfList d2 clipBounds) (matOfCols d1 k pCols) (matOfCols d2 k qCols) (matOfRows r k wRows)
    (vecOfList k h) (vecOfList r g) sMah tau epsMahSq epsIsoSq
    (vecOfList d1 z1) (vecOfList d2 z2) hMah hIso hCert).1

/-- Short alias for `fastClipVecOutliers`. -/
abbrev fastClipVec := fastClipVecOutliers

/-- Decidable dimension and rectangularity guard for
    `fast_outlier_gated_mahalanobis_transport_sound` (`collectAxioms == []`; fast path up to
    `16,384` coordinates; the dimensions are not bounded). -/
def fastOutlierMahalanobisDimsOk (d1 d2 r k : Nat)
    (clipBounds : List Int) (pCols qCols wRows : List (List Int))
    (h g z1 z2 : List Int) : Bool :=
  (fastLen16384 clipBounds == d2) &&
  (pCols.length == k) && fastAllRowsLen16384 d1 pCols &&
  (qCols.length == k) && fastAllRowsLen16384 d2 qCols &&
  (wRows.length == r) && fastAllRowsLen16384 k wRows &&
  (fastLen16384 h == k) &&
  (fastLen16384 g == r) &&
  (fastLen16384 z1 == d1) &&
  (fastLen16384 z2 == d2)

/-- **Headline (`fast_outlier_gated_mahalanobis_transport_sound`):**
    Wrapper around `fastOutlierGatedMahalanobisCert_sound` in which every hypothesis is a
    computation on lists: the boolean dimension check `hDim`, the target check
    `hCert : fastOutlierGatedMahalanobisCert ... z2 = true`, and the list residual bounds
    `hMah : fastWhitenedResidualSq wRows pCols qCols z1 (fastClipVec clipBounds z2) ≤ epsMahSq`
    and `hIso : fastAlignmentResidualSq pCols qCols z1 (fastClipVec clipBounds z2) ≤ epsIsoSq`.
    Conclusion: `tau ≤ ⟨h, Pᵀ z₁⟩`. The two residual bounds read the source list `z1` as well as
    the target; a caller who knows only `z2` cannot evaluate them
    (`[propext, Quot.sound]`, `0` `Classical.choice`). -/
theorem fast_outlier_gated_mahalanobis_transport_sound {d1 d2 r k : Nat}
    (clipBounds : List Int) (pCols qCols wRows : List (List Int))
    (h g : List Int) (sMah tau epsMahSq epsIsoSq : Int) (z1 z2 : List Int)
    (hDim :
      fastOutlierMahalanobisDimsOk d1 d2 r k
        clipBounds pCols qCols wRows h g z1 z2 = true)
    (hCert :
      fastOutlierGatedMahalanobisCert
        clipBounds qCols wRows h g sMah tau epsMahSq epsIsoSq z2 = true)
    (hMah :
      fastWhitenedResidualSq wRows pCols qCols z1 (fastClipVec clipBounds z2) ≤ epsMahSq)
    (hIso :
      fastAlignmentResidualSq pCols qCols z1 (fastClipVec clipBounds z2) ≤ epsIsoSq) :
    tau ≤ dot (vecOfList k h) (matVec (transpose (matOfCols d1 k pCols)) (vecOfList d1 z1)) := by
  unfold fastOutlierMahalanobisDimsOk at hDim
  rcases bool_and_elim hDim with ⟨hL10, hbz2Len⟩
  rcases bool_and_elim hL10 with ⟨hL9, hbz1Len⟩
  rcases bool_and_elim hL9 with ⟨hL8, hbgLen⟩
  rcases bool_and_elim hL8 with ⟨hL7, hbhLen⟩
  rcases bool_and_elim hL7 with ⟨hL6, hbwRows⟩
  rcases bool_and_elim hL6 with ⟨hL5, hbwLen⟩
  rcases bool_and_elim hL5 with ⟨hL4, hbqRows⟩
  rcases bool_and_elim hL4 with ⟨hL3, hbqLen⟩
  rcases bool_and_elim hL3 with ⟨hL2, hbpRows⟩
  rcases bool_and_elim hL2 with ⟨hbClip, hbpLen⟩
  have hClipLen : clipBounds.length = d2 := by
    rw [← fastLen16384_eq_length clipBounds]
    exact beq_iff_eq.mp hbClip
  have hpLen : pCols.length = k := beq_iff_eq.mp hbpLen
  have hpD1 : ∀ col ∈ pCols, col.length = d1 :=
    (fastAllRowsLen16384_eq_true_iff d1 pCols).mp hbpRows
  have hqLen : qCols.length = k := beq_iff_eq.mp hbqLen
  have hqD2 : ∀ col ∈ qCols, col.length = d2 :=
    (fastAllRowsLen16384_eq_true_iff d2 qCols).mp hbqRows
  have hwLen : wRows.length = r := beq_iff_eq.mp hbwLen
  have hwK : ∀ row ∈ wRows, row.length = k :=
    (fastAllRowsLen16384_eq_true_iff k wRows).mp hbwRows
  have hhLen : h.length = k := by
    rw [← fastLen16384_eq_length h]
    exact beq_iff_eq.mp hbhLen
  have hgLen : g.length = r := by
    rw [← fastLen16384_eq_length g]
    exact beq_iff_eq.mp hbgLen
  have hz1Len : z1.length = d1 := by
    rw [← fastLen16384_eq_length z1]
    exact beq_iff_eq.mp hbz1Len
  have hz2Len : z2.length = d2 := by
    rw [← fastLen16384_eq_length z2]
    exact beq_iff_eq.mp hbz2Len
  have hzClipLen : (fastClipVec clipBounds z2).length = d2 :=
    fastClipVecOutliers_length clipBounds z2 hClipLen hz2Len
  rw [fastWhitenedResidualSq_eq_WhitenedResidualSq
        wRows pCols qCols z1 (fastClipVec clipBounds z2)
        hwLen hwK hpLen hpD1 hqLen hqD2 hz1Len hzClipLen,
      fastClipVecOutliers_eq clipBounds z2 hClipLen hz2Len] at hMah
  rw [fastAlignmentResidualSq_eq_AlignmentResidualSq
        pCols qCols z1 (fastClipVec clipBounds z2)
        hpLen hpD1 hqLen hqD2 hz1Len hzClipLen,
      fastClipVecOutliers_eq clipBounds z2 hClipLen hz2Len] at hIso
  exact fastOutlierGatedMahalanobisCert_sound
    clipBounds pCols qCols wRows h g sMah tau epsMahSq epsIsoSq z1 z2
    hClipLen hqLen hqD2 hwLen hwK hhLen hgLen hz2Len hMah hIso hCert

example :
    10 ≤
      dot (vecOfList 2 [1, 0])
        (matVec (transpose (matOfCols 3 2 [[1, 0, 0], [0, 1, 0]]))
          (vecOfList 3 [12, 5, 0])) :=
  fast_outlier_gated_mahalanobis_transport_sound (d2 := 4) (r := 1)
    [20, 20, 0, 0] [[1, 0, 0], [0, 1, 0]] [[1, 0, 0, 0], [0, 1, 0, 0]] [[1, 0]]
    [1, 0] [1] 1 10 4 4 [12, 5, 0] [12, 5, 10000, -10000]
    (by decide) (by decide) (by decide) (by decide)

/-- Zero-axiom (`collectAxioms == []`) `List Int` evaluator for `moeRouterMarginCert` (fast path up to `16,384` coordinates). -/
def fastMoeRouterMarginCert
    (logitK logitKPlus1 routerLipSq : Int) (delta : List Int) : Bool :=
  let stepNormSq := omNormSq16384 delta
  let gap := logitK - logitKPlus1
  (intNonnegBoolOm routerLipSq && intNonnegBoolOm stepNormSq) &&
    intPosBoolOm gap &&
    intPosBoolOm (gap * gap - routerLipSq * stepNormSq)

/-- Reflection of `fastMoeRouterMarginCert` onto `moeRouterMarginCert`. -/
theorem fastMoeRouterMarginCert_eq {dIn : Nat}
    (logitK logitKPlus1 routerLipSq : Int) (delta : List Int)
    (hDeltaLen : delta.length = dIn) :
    fastMoeRouterMarginCert logitK logitKPlus1 routerLipSq delta =
      moeRouterMarginCert logitK logitKPlus1 routerLipSq (normSq (vecOfList dIn delta)) := by
  unfold fastMoeRouterMarginCert moeRouterMarginCert
  dsimp only
  rw [omNormSq16384_eq_normSq delta hDeltaLen,
      intNonnegBoolOm_eq, intNonnegBoolOm_eq, intPosBoolOm_eq, intPosBoolOm_eq]
  have hCmp :
      decide (0 < (logitK - logitKPlus1) * (logitK - logitKPlus1) -
          routerLipSq * normSq (vecOfList dIn delta)) =
        decide (routerLipSq * normSq (vecOfList dIn delta) <
          (logitK - logitKPlus1) * (logitK - logitKPlus1)) := by
    if hlt :
        routerLipSq * normSq (vecOfList dIn delta) <
          (logitK - logitKPlus1) * (logitK - logitKPlus1) then
      rw [decide_eq_true hlt]
      exact decide_eq_true (by omega)
    else
      rw [decide_eq_false hlt]
      exact decide_eq_false (by omega)
  rw [hCmp]
  if h1 : 0 ≤ routerLipSq then
    if h2 : 0 ≤ normSq (vecOfList dIn delta) then simp [h1, h2] else simp [h1, h2]
  else
    if h2 : 0 ≤ normSq (vecOfList dIn delta) then simp [h1, h2] else simp [h1, h2]

/-- Zero-axiom (`collectAxioms == []`) `List Int` evaluator for `moePiecewiseTaylorCert` (fast path up to `16,384` coordinates). -/
def fastMoePiecewiseTaylorCert
    (logitK logitKPlus1 routerLipSq margin targetGain sLin epsRemSq : Int)
    (delta gammaW : List Int) : Bool :=
  fastMoeRouterMarginCert logitK logitKPlus1 routerLipSq delta &&
    let normWSq := omNormSq16384 gammaW
    let mScaled := sLin * (margin + targetGain)
    intPosBoolOm sLin &&
      intNonnegBoolOm epsRemSq &&
      intNonnegBoolOm normWSq &&
      intNonnegBoolOm mScaled &&
      intNonnegBoolOm (mScaled * mScaled - normWSq * epsRemSq)

/-- Reflection of `fastMoePiecewiseTaylorCert` onto `moePiecewiseTaylorCert`. -/
theorem fastMoePiecewiseTaylorCert_eq {dIn dOut : Nat}
    (logitK logitKPlus1 routerLipSq margin targetGain sLin epsRemSq : Int)
    (delta gammaW : List Int)
    (hDeltaLen : delta.length = dIn)
    (hGammaLen : gammaW.length = dOut) :
    fastMoePiecewiseTaylorCert
        logitK logitKPlus1 routerLipSq margin targetGain sLin epsRemSq delta gammaW =
      moePiecewiseTaylorCert
        logitK logitKPlus1 routerLipSq (normSq (vecOfList dIn delta))
        margin targetGain sLin epsRemSq (normSq (vecOfList dOut gammaW)) := by
  unfold fastMoePiecewiseTaylorCert moePiecewiseTaylorCert
  dsimp only
  rw [fastMoeRouterMarginCert_eq logitK logitKPlus1 routerLipSq delta hDeltaLen,
      omNormSq16384_eq_normSq gammaW hGammaLen]
  let nw := normSq (vecOfList dOut gammaW)
  let ms := sLin * (margin + targetGain)
  have hRhs :
      (intPosBoolOm sLin &&
        intNonnegBoolOm epsRemSq &&
        intNonnegBoolOm nw &&
        intNonnegBoolOm ms &&
        intNonnegBoolOm (ms * ms - nw * epsRemSq)) =
      decide (0 < sLin ∧ 0 ≤ epsRemSq ∧ 0 ≤ nw ∧ 0 ≤ ms ∧ nw * epsRemSq ≤ ms * ms) := by
    rw [intPosBoolOm_eq, intNonnegBoolOm_eq, intNonnegBoolOm_eq,
        intNonnegBoolOm_eq, intNonnegBoolOm_eq]
    have hLe : decide (0 ≤ ms * ms - nw * epsRemSq) = decide (nw * epsRemSq ≤ ms * ms) := by
      if h : nw * epsRemSq ≤ ms * ms then
        rw [decide_eq_true h]
        exact decide_eq_true (by omega)
      else
        rw [decide_eq_false h]
        exact decide_eq_false (by omega)
    rw [hLe]
    simp only [Bool.decide_and, Bool.and_assoc]
  dsimp only [nw, ms] at hRhs
  rw [hRhs]

/-- **Headline (`fastMoePiecewiseTaylorCert_sound`):**
    List form of the target-readout part of `moe_within_router_cell_taylor_sound`: under the
    same hypotheses on the router weights, the gate (`hGateCell`), the margins and the branch
    remainder (`hRemCell`), if `fastMoePiecewiseTaylorCert ... delta gammaW = true` then
    `tauOut ≤ ⟨γ_W, moeForward experts gateWeights (z + δ)⟩`. The gate invariance and the
    remainder bound are assumptions. -/
theorem fastMoePiecewiseTaylorCert_sound {nExp dIn dOut : Nat}
    (experts : Fin nExp → Vec dIn → Vec dOut)
    (gateWeights : Vec dIn → Vec nExp)
    (wK wNext : Vec dIn)
    (Jcell : Mat dOut dIn)
    (gammaZ : Vec dOut)
    (z : Vec dIn)
    (delta gammaW : List Int)
    (routerLipSq baseMargin targetGain sLin tauOut epsRemSq : Int)
    (hDeltaLen : delta.length = dIn)
    (hGammaLen : gammaW.length = dOut)
    (hLip : normSq (vecSub wK wNext) ≤ routerLipSq)
    (hGateCell :
      dot wNext (vecAdd z (vecOfList dIn delta)) < dot wK (vecAdd z (vecOfList dIn delta)) →
        gateWeights (vecAdd z (vecOfList dIn delta)) = gateWeights z)
    (hBaseMargin :
      baseMargin ≤ dot (vecOfList dOut gammaW) (moeForward experts gateWeights z) - tauOut)
    (hTargetGain :
      targetGain ≤ dot (pullbackProbe Jcell (vecOfList dOut gammaW)) (vecOfList dIn delta))
    (hRemCell :
      QuadraticRemainderSqBound sLin (moeWeightedSum experts (gateWeights z))
        Jcell z (vecOfList dIn delta) epsRemSq)
    (hCert :
      fastMoePiecewiseTaylorCert
        (dot wK z) (dot wNext z) routerLipSq baseMargin targetGain sLin epsRemSq delta gammaW = true) :
    tauOut ≤ dot (vecOfList dOut gammaW) (moeForward experts gateWeights (vecAdd z (vecOfList dIn delta))) := by
  rw [fastMoePiecewiseTaylorCert_eq
        (dot wK z) (dot wNext z) routerLipSq baseMargin targetGain sLin epsRemSq
        delta gammaW hDeltaLen hGammaLen] at hCert
  exact (moe_within_router_cell_taylor_sound
    experts gateWeights wK wNext Jcell (vecOfList dOut gammaW) gammaZ
    z (vecOfList dIn delta)
    routerLipSq (normSq (vecOfList dIn delta)) baseMargin targetGain sLin tauOut epsRemSq
    (normSq (vecOfList dOut gammaW))
    hLip (Int.le_refl _) hGateCell hBaseMargin hTargetGain (Int.le_refl _) hRemCell hCert).2.1

end Platonic.OutlierMoE

namespace Platonic

export Platonic.OutlierMoE (
  clipCoord
  clipVecOutliers
  spikeVec
  outlierGatedMahalanobisCert
  outlierGatedMahalanobisPolyhedralCert
  moeRouterMarginCert
  moePiecewiseTaylorCert
  moeWeightedSum
  moeForward
  single_massive_outlier_inflates_isotropic_residual
  outlier_gated_mahalanobis_transport_sound
  outlier_gated_mahalanobis_polyhedral_transport_sound
  outlier_gated_mahalanobis_zero_row_sound
  spike_defeats_unclipped_cert_clipped_passes_witness
  moe_router_margin_preserves_expert_order
  moe_within_router_cell_taylor_sound
  moe_within_router_cell_two_stage_taylor_sound
  moe_router_flip_breaks_naive_linear_jacobian_witness
  fastClipVec
  fastClipVecOutliers
  fastOutlierMahalanobisDimsOk
  fastOutlierGatedMahalanobisCert
  fast_outlier_gated_mahalanobis_transport_sound
)

end Platonic

namespace Platonic.FastEval

export Platonic.OutlierMoE (
  clipCoordFast
  fastClipVec
  fastClipVecOutliers
  fastClipVecOutliers_length
  fastClipVecOutliers_eq
  fastOutlierMahalanobisDimsOk
  fastOutlierGatedMahalanobisCert
  fastOutlierGatedMahalanobisCert_eq
  fastOutlierGatedMahalanobisCert_sound
  fast_outlier_gated_mahalanobis_transport_sound
  fastMoeRouterMarginCert
  fastMoeRouterMarginCert_eq
  fastMoePiecewiseTaylorCert
  fastMoePiecewiseTaylorCert_eq
  fastMoePiecewiseTaylorCert_sound
)

end Platonic.FastEval
