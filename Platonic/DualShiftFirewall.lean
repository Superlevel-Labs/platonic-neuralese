import Platonic.Types
import Platonic.LinAlg
import Platonic.Bisimulation
import Platonic.StiefelCert
import Platonic.PolyhedralCert
import Platonic.NullSpaceStego
import Platonic.QuantizedFirewall
import Platonic.MahalanobisCert
import Platonic.FastEval

/-!
# 4-Regime Dual-Shift Concept-Subspace Firewall & Per-Facet Wide Cone Transport (`Platonic.DualShiftFirewall`)

Adds two things to `Platonic.QuantizedFirewall` and `Platonic.MahalanobisCert`, using `Init`
only with strictly zero `Classical.choice`:

1. **In-span shift test (`InSpanShiftSq`, `DualFirewallDecision`, `evaluateDualFirewall`):**
   `in_span_shift_invisible_to_null_residual` proves that if `Q : Mat d2 k` is an exact
   `s`-scaled Stiefel frame (`Qᵀ Q = s² I_k`), a shift `z₂' := z₂ + Q δ` leaves
   `NullResidualSq s Q z₂'` unchanged, so under that hypothesis a test on `NullResidualSq`
   alone cannot distinguish `z₂` from `z₂'`. `evaluateDualFirewall` tests `NullResidualSq`
   (`RejectNullAnomaly`), a whitened distance `InSpanShiftSq` from a reference point `muSpan`
   (`RejectInSpanShift`), and a quantized margin (`PassQuantized` / `AbstainMargin`). What a
   `PassQuantized` outcome implies is stated in `evaluateDualFirewall_sound`.
2. **Per-facet whitened cone check (`perFacetMahalanobisCert`):**
   uses a separate whitening matrix per facet in place of one shared matrix
   (`per_facet_mahalanobis_polyhedral_sound`).
   `wide_cone_full_rank_dilution_refuted_by_per_facet` is one closed example in which the
   shared-matrix checks return `false` and the per-facet check returns `true`.
3. **`List Int` evaluators (`fastInSpanShiftSq`, `fastEvaluateDualFirewall`, `fastPerFacetMahalanobisCert`):**
   list versions that compute `u₂ = Qᵀ z₂` once and reuse it across all `m` facets, with
   reflection and soundness theorems, written so that closed instances can be checked by
   `decide`.
-/

namespace Platonic.DualShiftFirewall

open Platonic
open Platonic.LinAlg
open Platonic.PolyhedralCert (finAll_elim normSq_vecSub_comm)
open Platonic.MahalanobisCert
  (scaled_dot_eq_whitened_plus_residual two_term_sqrt_free_sound
   mahalanobis_halfspace_transport_sound mahalanobis_polyhedral_transport_sound
   whitenedResidualSq_symm)
open Platonic.QuantizedFirewall
  (quantized_reconstruction_error_lt_step vecEqBool_eq_true_iff)
open Platonic.FastEval

/-! ## Canonical 4-Regime Dual-Shift Firewall & Per-Facet Cone Evaluators -/

/-- Outcome type of `evaluateDualFirewall`, which reads the target vector `z₂` only:
    - `PassQuantized code`: `NullResidualSq s Q z2 ≤ epsNullSq` and
      `InSpanShiftSq Wspan muSpan sSpan Q z2 ≤ epsSpanSq` both hold, and the margin test on the
      quantized projection `code = ⌊(Qᵀ z₂) / q⌋` holds. This outcome alone states nothing
      about a source vector: `evaluateDualFirewall_sound` needs two pair residual hypotheses
      to conclude a source halfspace inequality.
    - `AbstainMargin`: both bounds hold, but the margin test on the quantized projection fails.
    - `RejectNullAnomaly`: `NullResidualSq s Q z2` exceeds `epsNullSq`.
    - `RejectInSpanShift`: the first bound holds and `InSpanShiftSq Wspan muSpan sSpan Q z2`
      exceeds `epsSpanSq`. -/
inductive DualFirewallDecision (k : Nat) where
  | PassQuantized (code : Vec k)
  | AbstainMargin
  | RejectNullAnomaly
  | RejectInSpanShift
  deriving DecidableEq, Repr

/-- Zero-axiom (`[]`) structural boolean equality on `DualFirewallDecision k` avoiding
    `funext`/`propext` inside closed `decide` witnesses. -/
def dualFirewallDecisionEqBool {k : Nat} (d1 d2 : DualFirewallDecision k) : Bool :=
  DualFirewallDecision.casesOn d1
    (fun c1 => DualFirewallDecision.casesOn d2 (fun c2 => vecEqBool c1 c2) false false false)
    (DualFirewallDecision.casesOn d2 (fun _ => false) true false false)
    (DualFirewallDecision.casesOn d2 (fun _ => false) false true false)
    (DualFirewallDecision.casesOn d2 (fun _ => false) false false true)

/-- Precision-whitened in-subspace Mahalanobis covariate-shift energy
    `‖W_span (s_span · (Qᵀ z₂) - μ_span)‖₂²` measuring target distribution shift strictly inside `span(Q)`. -/
def InSpanShiftSq {d2 rSpan k : Nat}
    (Wspan : Mat rSpan k) (muSpan : Vec k) (sSpan : Int)
    (Q : Mat d2 k) (z2 : Vec d2) : Int :=
  normSq (matVec Wspan (vecSub (vecScale sSpan (projectSubspace Q z2)) muSpan))

/-- Executable 4-regime Dual-Shift Concept-Subspace Firewall on target activation `z₂ : Vec d₂`
    with deterministic priority `RejectNullAnomaly` → `RejectInSpanShift` → `PassQuantized` / `AbstainMargin`. -/
def evaluateDualFirewall {d2 r rSpan k : Nat}
    (Q : Mat d2 k) (W : Mat r k) (Wspan : Mat rSpan k)
    (muSpan : Vec k) (h : Vec k) (g : Vec r)
    (s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z2 : Vec d2) : DualFirewallDecision k :=
  if ¬ (NullResidualSq s Q z2 ≤ epsNullSq) then
    DualFirewallDecision.RejectNullAnomaly
  else if ¬ (InSpanShiftSq Wspan muSpan sSpan Q z2 ≤ epsSpanSq) then
    DualFirewallDecision.RejectInSpanShift
  else
    let u2 := projectSubspace Q z2
    let code := quantizeVec q u2
    let mEff := dot h (vecScale q code) - q * l1Norm h - tau
    let rH := dualDecompResidual sMah W h g
    if 0 < q ∧ 0 ≤ mEff ∧
        twoTermSqrtFreeCert (normSq g * epsMahSq) (normSq rH * epsIsoSq) (sMah * mEff) = true then
      DualFirewallDecision.PassQuantized code
    else
      DualFirewallDecision.AbstainMargin

/-- Single-pass `m`-facet per-facet low-rank Mahalanobis polyhedral cone certificate on `z₂ : Vec d₂`:
    each facet `j : Fin m` uses its own rank-`rF` whitener `Wfacets j : Mat rF k`, dual weight
    `Gfacets j : Vec rF`, threshold `tau j`, and local whitened drift budget `epsFacetMahSq j`. -/
def perFacetMahalanobisCert {d2 m rF k : Nat}
    (Q : Mat d2 k) (Wfacets : Fin m → Mat rF k)
    (H : Mat m k) (Gfacets : Fin m → Vec rF)
    (sMah : Int) (tau epsFacetMahSq : Vec m) (epsIsoSq : Int)
    (z2 : Vec d2) : Bool :=
  finAll m (fun j =>
    mahalanobisHalfspaceCert Q (Wfacets j) (H j) (Gfacets j)
      sMah (tau j) (epsFacetMahSq j) epsIsoSq z2)

/-! ## Constructive Algebraic Helpers (`0` `Classical.choice`) -/

private theorem intAbs_bounds_local (x : Int) : -intAbs x ≤ x ∧ x ≤ intAbs x := by
  unfold Platonic.intAbs Platonic.Bisimulation.intAbs
  refine ⟨?_, ?_⟩
  · (repeat split) <;> omega
  · (repeat split) <;> omega

private theorem mul_le_mul_intAbs_local (a d q : Int) (hd : intAbs d ≤ q) :
    a * d ≤ q * intAbs a := by
  rcases intAbs_bounds_local d with ⟨hd_lo, hd_hi⟩
  unfold Platonic.intAbs Platonic.Bisimulation.intAbs
  split
  · next ha =>
    have hd_le_q : d ≤ q := by omega
    have hmul : a * d ≤ a * q := mul_le_mul_nonneg_left ha hd_le_q
    rw [Int.mul_comm q a]
    exact hmul
  · next ha =>
    have hna : 0 ≤ -a := by omega
    have hnd_le_q : -d ≤ q := by omega
    have hmul : (-a) * (-d) ≤ (-a) * q := mul_le_mul_nonneg_left hna hnd_le_q
    rw [Int.neg_mul_neg, Int.mul_comm (-a) q] at hmul
    exact hmul

private theorem finSum_le_local {d : Nat} (f g : Fin d → Int) (h : ∀ i, f i ≤ g i) :
    finSum d f ≤ finSum d g := by
  induction d with
  | zero =>
    unfold finSum
    omega
  | succ n ih =>
    unfold finSum
    have h0 : f ⟨0, Nat.zero_lt_succ n⟩ ≤ g ⟨0, Nat.zero_lt_succ n⟩ :=
      h ⟨0, Nat.zero_lt_succ n⟩
    have htail :
        finSum n (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) ≤
        finSum n (fun i => g ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) :=
      ih (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
         (fun i => g ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
         (fun i => h ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
    exact Int.add_le_add h0 htail

private theorem finSum_nonneg_of_nonneg {d : Nat} (f : Fin d → Int) (hf : ∀ i, 0 ≤ f i) :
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

private theorem finSum_eq_zero_of_nonneg {d : Nat} (f : Fin d → Int)
    (hf : ∀ i, 0 ≤ f i) (hZero : finSum d f = 0) :
    ∀ i : Fin d, f i = 0 := by
  induction d with
  | zero =>
    intro i
    exact absurd i.isLt (Nat.not_lt_zero i.val)
  | succ n ih =>
    unfold finSum at hZero
    have h0_nn : 0 ≤ f ⟨0, Nat.zero_lt_succ n⟩ := hf ⟨0, Nat.zero_lt_succ n⟩
    have htail_nn : 0 ≤ finSum n (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) :=
      finSum_nonneg_of_nonneg _ (fun i => hf ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
    have h0_eq : f ⟨0, Nat.zero_lt_succ n⟩ = 0 := by omega
    have htail_eq : finSum n (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) = 0 := by omega
    intro ⟨idx, isLt⟩
    cases idx with
    | zero => exact h0_eq
    | succ j =>
      exact ih
        (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
        (fun i => hf ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
        htail_eq
        ⟨j, Nat.lt_of_succ_lt_succ isLt⟩

private theorem int_eq_zero_of_sq_eq_zero {x : Int} (h : x * x = 0) : x = 0 := by
  if hx : x = 0 then
    exact hx
  else if hpos : 0 < x then
    have hp : 0 < x * x := Int.mul_pos hpos hpos
    exact absurd h (by omega)
  else
    have hneg : 0 < -x := by omega
    have hp : 0 < (-x) * (-x) := Int.mul_pos hneg hneg
    rw [Int.neg_mul_neg] at hp
    exact absurd h (by omega)

/-- `InSpanShiftSq` is non-negative for all frames, reference means, and target activations. -/
theorem inSpanShiftSq_nonneg {d2 rSpan k : Nat}
    (Wspan : Mat rSpan k) (muSpan : Vec k) (sSpan : Int)
    (Q : Mat d2 k) (z2 : Vec d2) :
    0 ≤ InSpanShiftSq Wspan muSpan sSpan Q z2 :=
  Platonic.StiefelCert.normSq_nonneg _

/-- Equivalence between `dualFirewallDecisionEqBool` and propositional equality. -/
theorem dualFirewallDecisionEqBool_eq_true_iff {k : Nat}
    (d1 d2 : DualFirewallDecision k) :
    dualFirewallDecisionEqBool d1 d2 = true ↔ d1 = d2 := by
  cases d1 <;> cases d2
  · simp only [dualFirewallDecisionEqBool]
    refine ⟨?_, ?_⟩
    · intro h
      exact congrArg DualFirewallDecision.PassQuantized ((vecEqBool_eq_true_iff _ _).mp h)
    · intro h
      injection h with hc
      exact (vecEqBool_eq_true_iff _ _).mpr hc
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun _ => rfl), (fun _ => rfl)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun _ => rfl), (fun _ => rfl)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun _ => rfl), (fun _ => rfl)⟩

/-- Zero Frobenius Stiefel defect `ScaledStiefelDefectSq s Q = 0` implies exact Gram identity
    `Qᵀ Q = s² · I_k`. -/
theorem stiefel_gram_of_defect_zero {d2 k : Nat} (s : Int) (Q : Mat d2 k)
    (hDef : ScaledStiefelDefectSq s Q = 0) :
    matMul (transpose Q) Q = matScale (s * s) (eye k) := by
  unfold Platonic.ScaledStiefelDefectSq Platonic.StiefelCert.ScaledStiefelDefectSq
    Platonic.StiefelCert.frobNormSq at hDef
  let D := matSub (matMul (transpose Q) Q) (matScale (s * s) (eye k))
  have hRowNN : ∀ i : Fin k, 0 ≤ finSum k (fun j => D i j * D i j) :=
    fun i => finSum_nonneg_of_nonneg _ (fun j => int_sq_nonneg (D i j))
  have hRowsZero : ∀ i : Fin k, finSum k (fun j => D i j * D i j) = 0 :=
    finSum_eq_zero_of_nonneg _ hRowNN hDef
  funext i j
  have hEntrySq : D i j * D i j = 0 :=
    finSum_eq_zero_of_nonneg
      (fun c => D i c * D i c)
      (fun c => int_sq_nonneg (D i c))
      (hRowsZero i)
      j
  have hDiffZero : D i j = 0 := int_eq_zero_of_sq_eq_zero hEntrySq
  change (matMul (transpose Q) Q) i j - (matScale (s * s) (eye k)) i j = 0 at hDiffZero
  omega

/-! ## Canonical Soundness & Geometric Separation Theorems -/

/-- **Headline (`in_span_shift_invisible_to_null_residual`):**
    Hypothesis: `Q : Mat d2 k` is an exact `s`-scaled Stiefel frame (`Qᵀ Q = s² · I_k`). Then
    for every `delta : Vec k`, the shift `z₂ ↦ z₂ + Q delta`:
    1. leaves the residual unchanged, `NullResidualSq s Q (z₂ + Q delta) = NullResidualSq s Q z₂`,
    2. translates the projected coordinates by `s² · delta`, and
    3. changes the vector inside `InSpanShiftSq` by `(sSpan · s²) · (Wspan delta)`.
    Item 1 depends on the exact equality `Qᵀ Q = s² · I_k`; nothing is stated for a frame that
    satisfies it only approximately. -/
theorem in_span_shift_invisible_to_null_residual {d2 rSpan k : Nat}
    (s sSpan : Int) (Q : Mat d2 k) (Wspan : Mat rSpan k) (muSpan : Vec k)
    (z2 : Vec d2) (delta : Vec k)
    (hStiefel : matMul (transpose Q) Q = matScale (s * s) (eye k)) :
    NullResidualSq s Q (vecAdd z2 (matVec Q delta)) = NullResidualSq s Q z2 ∧
    projectSubspace Q (vecAdd z2 (matVec Q delta)) =
      vecAdd (projectSubspace Q z2) (vecScale (s * s) delta) ∧
    InSpanShiftSq Wspan muSpan sSpan Q (vecAdd z2 (matVec Q delta)) =
      normSq (vecAdd
        (matVec Wspan (vecSub (vecScale sSpan (projectSubspace Q z2)) muSpan))
        (vecScale (sSpan * (s * s)) (matVec Wspan delta))) := by
  have hGramDelta : matVec (transpose Q) (matVec Q delta) = vecScale (s * s) delta := by
    rw [← matVec_matMul (transpose Q) Q delta, hStiefel, matScale_matVec, matVec_eye]
  have hProj :
      projectSubspace Q (vecAdd z2 (matVec Q delta)) =
        vecAdd (projectSubspace Q z2) (vecScale (s * s) delta) := by
    unfold Platonic.projectSubspace Platonic.QuantizedFirewall.projectSubspace
    rw [matVec_add, hGramDelta]
  have hResVec :
      Platonic.NullSpaceStego.ResidualVec s Q (vecAdd z2 (matVec Q delta)) =
        Platonic.NullSpaceStego.ResidualVec s Q z2 := by
    unfold Platonic.NullSpaceStego.ResidualVec
    rw [vecScale_add, matVec_add (transpose Q) z2 (matVec Q delta), hGramDelta,
        matVec_add Q (matVec (transpose Q) z2) (vecScale (s * s) delta),
        matVec_scale Q (s * s) delta]
    funext i
    unfold vecSub vecAdd vecScale
    omega
  refine ⟨?_, ?_, ?_⟩
  · unfold Platonic.NullResidualSq Platonic.NullSpaceStego.NullResidualSq
    rw [hResVec]
  · exact hProj
  · unfold InSpanShiftSq
    rw [hProj]
    have hSubShift :
        vecSub (vecScale sSpan (vecAdd (projectSubspace Q z2) (vecScale (s * s) delta))) muSpan =
          vecAdd (vecSub (vecScale sSpan (projectSubspace Q z2)) muSpan)
            (vecScale (sSpan * (s * s)) delta) := by
      funext j
      unfold vecSub vecAdd vecScale
      dsimp only
      rw [Int.mul_add, ← Int.mul_assoc sSpan (s * s) (delta j)]
      omega
    rw [hSubShift, matVec_add, matVec_scale]

/-- Corollary of `in_span_shift_invisible_to_null_residual` under `ScaledStiefelDefectSq s Q = 0`. -/
theorem in_span_shift_invisible_of_zero_defect {d2 rSpan k : Nat}
    (s sSpan : Int) (Q : Mat d2 k) (Wspan : Mat rSpan k) (muSpan : Vec k)
    (z2 : Vec d2) (delta : Vec k)
    (hDef : ScaledStiefelDefectSq s Q = 0) :
    NullResidualSq s Q (vecAdd z2 (matVec Q delta)) = NullResidualSq s Q z2 ∧
    projectSubspace Q (vecAdd z2 (matVec Q delta)) =
      vecAdd (projectSubspace Q z2) (vecScale (s * s) delta) := by
  have hFull :=
    in_span_shift_invisible_to_null_residual s sSpan Q Wspan muSpan z2 delta
      (stiefel_gram_of_defect_zero s Q hDef)
  exact ⟨hFull.1, hFull.2.1⟩

/-- **Headline (`evaluateDualFirewall_sound`):**
    Covers the `PassQuantized` outcome only. If `0 < sMah`,
    `evaluateDualFirewall ... z2 = PassQuantized code` (the procedure reads `z2` only), and the
    pair residual bounds `WhitenedResidualSq W P Q z1 z2 ≤ epsMahSq` and
    `AlignmentResidualSq P Q z1 z2 ≤ epsIsoSq` hold (hypotheses about both `z1` and `z2`), then:
    1. `NullResidualSq s Q z2 ≤ epsNullSq`,
    2. `InSpanShiftSq Wspan muSpan sSpan Q z2 ≤ epsSpanSq`,
    3. `code = quantizeVec q (projectSubspace Q z2)`, and
    4. `tau ≤ ⟨h, Pᵀ z₁⟩`.
    Items 1 to 3 restate tests the procedure performed; item 4 uses the two residual
    hypotheses and the rounding slack `q · ‖h‖₁` in the margin test. -/
theorem evaluateDualFirewall_sound {d1 d2 r rSpan k : Nat}
    (P : Mat d1 k) (Q : Mat d2 k) (W : Mat r k) (Wspan : Mat rSpan k)
    (muSpan : Vec k) (h : Vec k) (g : Vec r)
    (s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z1 : Vec d1) (z2 : Vec d2) (code : Vec k)
    (hsMah : 0 < sMah)
    (hEval :
      evaluateDualFirewall Q W Wspan muSpan h g
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2 =
        DualFirewallDecision.PassQuantized code)
    (hMah : WhitenedResidualSq W P Q z1 z2 ≤ epsMahSq)
    (hIso : AlignmentResidualSq P Q z1 z2 ≤ epsIsoSq) :
    NullResidualSq s Q z2 ≤ epsNullSq ∧
    InSpanShiftSq Wspan muSpan sSpan Q z2 ≤ epsSpanSq ∧
    code = quantizeVec q (projectSubspace Q z2) ∧
    tau ≤ dot h (matVec (transpose P) z1) := by
  unfold evaluateDualFirewall at hEval
  split at hEval
  · nomatch hEval
  · next hNotNull =>
    have hNull : NullResidualSq s Q z2 ≤ epsNullSq := by
      if hN : NullResidualSq s Q z2 ≤ epsNullSq then
        exact hN
      else
        exact absurd hN hNotNull
    split at hEval
    · nomatch hEval
    · next hNotSpan =>
      have hSpan : InSpanShiftSq Wspan muSpan sSpan Q z2 ≤ epsSpanSq := by
        if hS : InSpanShiftSq Wspan muSpan sSpan Q z2 ≤ epsSpanSq then
          exact hS
        else
          exact absurd hS hNotSpan
      dsimp only at hEval
      split at hEval
      · next hGate =>
        rcases hGate with ⟨hq, _hmEff_nn, hTwo⟩
        injection hEval with hCodeEq
        refine ⟨hNull, hSpan, hCodeEq.symm, ?_⟩
        let u1 := matVec (transpose P) z1
        let u2 := projectSubspace Q z2
        let c0 := quantizeVec q u2
        let mEff := dot h (vecScale q c0) - q * l1Norm h - tau
        let rH := dualDecompResidual sMah W h g
        let delta := vecSub u2 u1
        have hRoundPt : ∀ i : Fin k, h i * (q * c0 i - u2 i) ≤ q * intAbs (h i) := by
          intro i
          rcases quantized_reconstruction_error_lt_step q (u2 i) hq with ⟨_, _, habs_lt⟩
          exact mul_le_mul_intAbs_local
            (h i) (q * quantizeCoord q (u2 i) - u2 i) q (Int.le_of_lt habs_lt)
        have hRoundSum : dot h (vecSub (vecScale q c0) u2) ≤ q * l1Norm h := by
          unfold dot vecSub vecScale Platonic.l1Norm Platonic.Bisimulation.l1Norm
          rw [← finSum_scale k q (fun i => intAbs (h i))]
          exact finSum_le_local
            (fun i => h i * (q * c0 i - u2 i))
            (fun i => q * intAbs (h i))
            hRoundPt
        rw [dot_sub_right h (vecScale q c0) u2] at hRoundSum
        have hmEff_le_m2 : mEff ≤ dot h u2 - tau := by
          change dot h (vecScale q c0) - q * l1Norm h - tau ≤ dot h u2 - tau
          omega
        have hsMah_mEff : sMah * mEff ≤ sMah * (dot h u2 - tau) :=
          mul_le_mul_nonneg_left (Int.le_of_lt hsMah) hmEff_le_m2
        have hMahRev : normSq (matVec W delta) ≤ epsMahSq := by
          have hSymm : WhitenedResidualSq W Q P z2 z1 ≤ epsMahSq := by
            rw [← whitenedResidualSq_symm W P Q z1 z2]
            exact hMah
          exact hSymm
        have hIsoRev : normSq delta ≤ epsIsoSq := by
          change normSq (vecSub (matVec (transpose Q) z2) u1) ≤ epsIsoSq
          rw [normSq_vecSub_comm (matVec (transpose Q) z2) u1]
          exact hIso
        have hCS1 : (dot g (matVec W delta)) * (dot g (matVec W delta)) ≤ normSq g * epsMahSq :=
          Int.le_trans
            (Platonic.StiefelCert.cauchy_schwarz_int g (matVec W delta))
            (mul_le_mul_nonneg_left (Platonic.StiefelCert.normSq_nonneg g) hMahRev)
        have hCS2 : (dot rH delta) * (dot rH delta) ≤ normSq rH * epsIsoSq :=
          Int.le_trans
            (Platonic.StiefelCert.cauchy_schwarz_int rH delta)
            (mul_le_mul_nonneg_left (Platonic.StiefelCert.normSq_nonneg rH) hIsoRev)
        have hDriftBound :
            dot g (matVec W delta) + dot rH delta ≤ sMah * mEff :=
          (two_term_sqrt_free_sound
            (dot g (matVec W delta)) (dot rH delta)
            (normSq g * epsMahSq) (normSq rH * epsIsoSq)
            (sMah * mEff)
            hCS1 hCS2 hTwo).1
        have hDecomp :
            sMah * (dot h u2 - dot h u1) = dot g (matVec W delta) + dot rH delta := by
          rw [← dot_sub_right h u2 u1]
          exact scaled_dot_eq_whitened_plus_residual sMah W h delta g
        rw [← hDecomp] at hDriftBound
        have hSumTrans : sMah * (dot h u2 - dot h u1) ≤ sMah * (dot h u2 - tau) :=
          Int.le_trans hDriftBound hsMah_mEff
        have hScaledSafe : 0 ≤ sMah * (dot h u1 - tau) := by
          rw [Int.mul_sub, Int.mul_sub] at hSumTrans
          rw [Int.mul_sub]
          omega
        have hMargin1 : 0 ≤ dot h u1 - tau :=
          nonneg_of_pos_mul_nonneg hsMah hScaledSafe
        change tau ≤ dot h u1
        omega
      · nomatch hEval

/-- **Headline (`per_facet_mahalanobis_polyhedral_sound`):**
    Per-facet low-rank Mahalanobis cone transport: if `perFacetMahalanobisCert` passes on target
    activation `z₂` (`0 < sMah`), each facet's whitened residual `WhitenedResidualSq (Wfacets j) P Q z1 z2`
    lies within `epsFacetMahSq j`, and `AlignmentResidualSq P Q z1 z2 ≤ epsIsoSq`, then unobserved
    source concept coordinates `Pᵀ z₁` satisfy `PolyhedralSafe H tau (Pᵀ z₁)` across all `m` facets. -/
theorem per_facet_mahalanobis_polyhedral_sound {d1 d2 m rF k : Nat}
    (P : Mat d1 k) (Q : Mat d2 k)
    (Wfacets : Fin m → Mat rF k)
    (H : Mat m k) (Gfacets : Fin m → Vec rF)
    (sMah : Int) (tau epsFacetMahSq : Vec m) (epsIsoSq : Int)
    (z1 : Vec d1) (z2 : Vec d2)
    (hsMah : 0 < sMah)
    (hCert : perFacetMahalanobisCert Q Wfacets H Gfacets sMah tau epsFacetMahSq epsIsoSq z2 = true)
    (hFacetMah : ∀ j : Fin m, WhitenedResidualSq (Wfacets j) P Q z1 z2 ≤ epsFacetMahSq j)
    (hIso : AlignmentResidualSq P Q z1 z2 ≤ epsIsoSq) :
    PolyhedralSafe H tau (matVec (transpose P) z1) := by
  intro j
  unfold perFacetMahalanobisCert at hCert
  have hj : mahalanobisHalfspaceCert Q (Wfacets j) (H j) (Gfacets j)
      sMah (tau j) (epsFacetMahSq j) epsIsoSq z2 = true :=
    finAll_elim hCert j
  exact mahalanobis_halfspace_transport_sound
    P Q (Wfacets j) (H j) (Gfacets j) sMah (tau j) (epsFacetMahSq j) epsIsoSq
    z1 z2 hsMah hj (hFacetMah j) hIso

/-! ## `FastEval`-Backed Zero-Axiom (`[]`) `List Int` Evaluators & Reflection -/

/-- List-backed 4-regime decision of the Dual-Shift Concept-Subspace Firewall (`[]` axioms). -/
inductive FastDualFirewallDecision where
  | PassQuantized (code : List Int)
  | AbstainMargin
  | RejectNullAnomaly
  | RejectInSpanShift
  deriving DecidableEq, Repr

/-- Zero-axiom (`[]`) structural boolean equality on `FastDualFirewallDecision`, for closed
    `decide` certificates. -/
def fastDualFirewallDecisionEqBool (d1 d2 : FastDualFirewallDecision) : Bool :=
  FastDualFirewallDecision.casesOn d1
    (fun c1 => FastDualFirewallDecision.casesOn d2 (fun c2 => listEqBool c1 c2) false false false)
    (FastDualFirewallDecision.casesOn d2 (fun _ => false) true false false)
    (FastDualFirewallDecision.casesOn d2 (fun _ => false) false true false)
    (FastDualFirewallDecision.casesOn d2 (fun _ => false) false false true)

/-- Converts a `FastDualFirewallDecision` into its canonical `DualFirewallDecision k` counterpart. -/
def dualFirewallDecisionOfFast (k : Nat) (d : FastDualFirewallDecision) : DualFirewallDecision k :=
  match d with
  | .PassQuantized code => .PassQuantized (vecOfList k code)
  | .AbstainMargin => .AbstainMargin
  | .RejectNullAnomaly => .RejectNullAnomaly
  | .RejectInSpanShift => .RejectInSpanShift

/-- Total structural matrix lookup into `List (List (List Int))` returning `[]` out-of-bounds (`[]` axioms). -/
def listGetMat (mats : List (List (List Int))) : Nat → List (List Int) :=
  match mats with
  | [] => fun _ => []
  | m0 :: ms => fun idx =>
    match idx with
    | 0 => m0
    | n + 1 => listGetMat ms n
termination_by structural mats

/-- Canonical `Fin m → Mat rF k` view of `List (List (List Int))`. -/
def matFamilyOfList (m rF k : Nat) (mats : List (List (List Int))) : Fin m → Mat rF k :=
  fun j => matOfRows rF k (listGetMat mats j.val)

/-- Canonical `Fin m → Vec rF` view of `List (List Int)`. -/
def vecFamilyOfList (m rF : Nat) (vecs : List (List Int)) : Fin m → Vec rF :=
  fun j => vecOfList rF (listGetRow vecs j.val)

private def dsfDotSlow (xs : List Int) : List Int → Int → Int :=
  match xs with
  | [] => fun _ acc => acc
  | x :: xs' => fun ys acc =>
    match ys with
    | [] => acc
    | y :: ys' => dsfDotSlow xs' ys' (Int.add acc (Int.mul x y))
termination_by structural xs

private inductive DsfM16State where
  | mk (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 : List Int) (a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 : Int)

private def mkStrictDsfM16 (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 : List Int) (v0 v1 v2 v3 v4 v5 v6 v7 v8 v9 v10 v11 v12 v13 v14 v15 : Int) : DsfM16State :=
  strictInt v0 fun a0 =>
  strictInt v1 fun a1 =>
  strictInt v2 fun a2 =>
  strictInt v3 fun a3 =>
  strictInt v4 fun a4 =>
  strictInt v5 fun a5 =>
  strictInt v6 fun a6 =>
  strictInt v7 fun a7 =>
  strictInt v8 fun a8 =>
  strictInt v9 fun a9 =>
  strictInt v10 fun a10 =>
  strictInt v11 fun a11 =>
  strictInt v12 fun a12 =>
  strictInt v13 fun a13 =>
  strictInt v14 fun a14 =>
  strictInt v15 fun a15 =>
    DsfM16State.mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15

private def dsfM16Step1Raw (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 : List Int) (a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → DsfM16State) : DsfM16State :=
  List.casesOn z (mkStrictDsfM16 [] c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15) fun zv zn =>
  List.casesOn c0 (mkStrictDsfM16 (zv :: zn) [] c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15) fun q0 c0n =>
  List.casesOn c1 (mkStrictDsfM16 (zv :: zn) (q0 :: c0n) [] c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15) fun q1 c1n =>
  List.casesOn c2 (mkStrictDsfM16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) [] c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15) fun q2 c2n =>
  List.casesOn c3 (mkStrictDsfM16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) [] c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15) fun q3 c3n =>
  List.casesOn c4 (mkStrictDsfM16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) [] c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15) fun q4 c4n =>
  List.casesOn c5 (mkStrictDsfM16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) [] c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15) fun q5 c5n =>
  List.casesOn c6 (mkStrictDsfM16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) [] c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15) fun q6 c6n =>
  List.casesOn c7 (mkStrictDsfM16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) [] c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15) fun q7 c7n =>
  List.casesOn c8 (mkStrictDsfM16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) [] c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15) fun q8 c8n =>
  List.casesOn c9 (mkStrictDsfM16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) [] c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15) fun q9 c9n =>
  List.casesOn c10 (mkStrictDsfM16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) [] c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15) fun q10 c10n =>
  List.casesOn c11 (mkStrictDsfM16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) (q10 :: c10n) [] c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15) fun q11 c11n =>
  List.casesOn c12 (mkStrictDsfM16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) (q10 :: c10n) (q11 :: c11n) [] c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15) fun q12 c12n =>
  List.casesOn c13 (mkStrictDsfM16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) (q10 :: c10n) (q11 :: c11n) (q12 :: c12n) [] c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15) fun q13 c13n =>
  List.casesOn c14 (mkStrictDsfM16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) (q10 :: c10n) (q11 :: c11n) (q12 :: c12n) (q13 :: c13n) [] c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15) fun q14 c14n =>
  List.casesOn c15 (mkStrictDsfM16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) (q10 :: c10n) (q11 :: c11n) (q12 :: c12n) (q13 :: c13n) (q14 :: c14n) [] a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15) fun q15 c15n =>
    k zn c0n c1n c2n c3n c4n c5n c6n c7n c8n c9n c10n c11n c12n c13n c14n c15n (Int.add a0 (Int.mul q0 zv)) (Int.add a1 (Int.mul q1 zv)) (Int.add a2 (Int.mul q2 zv)) (Int.add a3 (Int.mul q3 zv)) (Int.add a4 (Int.mul q4 zv)) (Int.add a5 (Int.mul q5 zv)) (Int.add a6 (Int.mul q6 zv)) (Int.add a7 (Int.mul q7 zv)) (Int.add a8 (Int.mul q8 zv)) (Int.add a9 (Int.mul q9 zv)) (Int.add a10 (Int.mul q10 zv)) (Int.add a11 (Int.mul q11 zv)) (Int.add a12 (Int.mul q12 zv)) (Int.add a13 (Int.mul q13 zv)) (Int.add a14 (Int.mul q14 zv)) (Int.add a15 (Int.mul q15 zv))

private def dsfM16Step2Raw (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 : List Int) (a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → DsfM16State) : DsfM16State :=
  dsfM16Step1Raw z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 fun z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 =>
    dsfM16Step1Raw z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 k

private def dsfM16Step4Raw (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 : List Int) (a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → DsfM16State) : DsfM16State :=
  dsfM16Step2Raw z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 fun z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 =>
    dsfM16Step2Raw z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 k

private def dsfM16Step8Raw (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 : List Int) (a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → DsfM16State) : DsfM16State :=
  dsfM16Step4Raw z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 fun z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 =>
    dsfM16Step4Raw z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 k

private def dsfM16Step16 (st : DsfM16State) : DsfM16State :=
  DsfM16State.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 =>
    dsfM16Step8Raw z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 fun z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 =>
      dsfM16Step8Raw z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 mkStrictDsfM16

private def chainDsfM16 (f g : DsfM16State → DsfM16State) (st : DsfM16State) : DsfM16State :=
  DsfM16State.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 =>
    List.casesOn z (DsfM16State.mk [] c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15) fun zv zn =>
      DsfM16State.casesOn (f (DsfM16State.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15))
        fun zm d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 d12 d13 d14 d15 b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 b10 b11 b12 b13 b14 b15 =>
          List.casesOn zm (DsfM16State.mk [] d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 d12 d13 d14 d15 b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 b10 b11 b12 b13 b14 b15) fun zv2 zmn =>
            List.casesOn d0 (DsfM16State.mk (zv2 :: zmn) [] d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 d12 d13 d14 d15 b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 b10 b11 b12 b13 b14 b15) fun q0 d0n =>
              g (DsfM16State.mk (zv2 :: zmn) (q0 :: d0n) d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 d12 d13 d14 d15 b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 b10 b11 b12 b13 b14 b15)

private def dsfM16Run32 (st : DsfM16State) : DsfM16State := chainDsfM16 dsfM16Step16 dsfM16Step16 st
private def dsfM16Run64 (st : DsfM16State) : DsfM16State := chainDsfM16 dsfM16Run32 dsfM16Run32 st
private def dsfM16Run128 (st : DsfM16State) : DsfM16State := chainDsfM16 dsfM16Run64 dsfM16Run64 st
private def dsfM16Run256 (st : DsfM16State) : DsfM16State := chainDsfM16 dsfM16Run128 dsfM16Run128 st
private def dsfM16Run512 (st : DsfM16State) : DsfM16State := chainDsfM16 dsfM16Run256 dsfM16Run256 st
private def dsfM16Run1024 (st : DsfM16State) : DsfM16State := chainDsfM16 dsfM16Run512 dsfM16Run512 st
private def dsfM16Run2048 (st : DsfM16State) : DsfM16State := chainDsfM16 dsfM16Run1024 dsfM16Run1024 st
private def dsfM16Run4096 (st : DsfM16State) : DsfM16State := chainDsfM16 dsfM16Run2048 dsfM16Run2048 st
private def dsfM16Run8192 (st : DsfM16State) : DsfM16State := chainDsfM16 dsfM16Run4096 dsfM16Run4096 st
private def dsfM16Run16384 (st : DsfM16State) : DsfM16State := chainDsfM16 dsfM16Run8192 dsfM16Run8192 st

private def evalDsf16Cols (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 : List Int) (tail : List Int) : List Int :=
  DsfM16State.casesOn (dsfM16Run16384 (DsfM16State.mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0))
    fun zRem d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 d12 d13 d14 d15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 =>
      dsfDotSlow d0 zRem a0 :: dsfDotSlow d1 zRem a1 :: dsfDotSlow d2 zRem a2 :: dsfDotSlow d3 zRem a3 :: dsfDotSlow d4 zRem a4 :: dsfDotSlow d5 zRem a5 :: dsfDotSlow d6 zRem a6 :: dsfDotSlow d7 zRem a7 :: dsfDotSlow d8 zRem a8 :: dsfDotSlow d9 zRem a9 :: dsfDotSlow d10 zRem a10 :: dsfDotSlow d11 zRem a11 :: dsfDotSlow d12 zRem a12 :: dsfDotSlow d13 zRem a13 :: dsfDotSlow d14 zRem a14 :: dsfDotSlow d15 zRem a15 :: tail

private def dsfProjColsBlock16 (z : List Int) (cols : List (List Int))
    (cont : List (List Int) → List Int) : List Int :=
  List.casesOn cols [] fun c0 r1 =>
  List.casesOn r1 (colMatTransposeVec cols z) fun c1 r2 =>
  List.casesOn r2 (colMatTransposeVec cols z) fun c2 r3 =>
  List.casesOn r3 (colMatTransposeVec cols z) fun c3 r4 =>
  List.casesOn r4 (colMatTransposeVec cols z) fun c4 r5 =>
  List.casesOn r5 (colMatTransposeVec cols z) fun c5 r6 =>
  List.casesOn r6 (colMatTransposeVec cols z) fun c6 r7 =>
  List.casesOn r7 (colMatTransposeVec cols z) fun c7 r8 =>
  List.casesOn r8 (colMatTransposeVec cols z) fun c8 r9 =>
  List.casesOn r9 (colMatTransposeVec cols z) fun c9 r10 =>
  List.casesOn r10 (colMatTransposeVec cols z) fun c10 r11 =>
  List.casesOn r11 (colMatTransposeVec cols z) fun c11 r12 =>
  List.casesOn r12 (colMatTransposeVec cols z) fun c12 r13 =>
  List.casesOn r13 (colMatTransposeVec cols z) fun c13 r14 =>
  List.casesOn r14 (colMatTransposeVec cols z) fun c14 r15 =>
  List.casesOn r15 (colMatTransposeVec cols z) fun c15 r16 =>
    evalDsf16Cols z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 (cont r16)

private def dsfProjCols (cols : List (List Int)) (z : List Int) : List Int :=
  forceShortVec (
    dsfProjColsBlock16 z cols fun r16 =>
    dsfProjColsBlock16 z r16 fun r32 =>
    dsfProjColsBlock16 z r32 fun r48 =>
    dsfProjColsBlock16 z r48 fun r64 =>
      colMatTransposeVec r64 z)

private def withStrictList {α : Type} (xs : List Int) (k : List Int → α) : α :=
  List.casesOn xs (k []) fun x xs' => k (x :: xs')

private def fastInSpanShiftSqGivenU2
    (wSpanRows : List (List Int)) (muSpan : List Int) (sSpan : Int) (u2 : List Int) : Int :=
  let diff := forceShortVec (listSub (listScale sSpan u2) muSpan)
  listNormSq (rowMatVec wSpanRows diff)

/-- Fast $O(k (d_2 + r_{\mathrm{span}}))$ precision-whitened in-subspace Mahalanobis shift energy
    `‖W_span (s_span · (Qᵀ z₂) - μ_span)‖₂²` (`[]` axioms). -/
def fastInSpanShiftSq
    (wSpanRows : List (List Int)) (muSpan : List Int) (sSpan : Int)
    (qCols : List (List Int)) (z2 : List Int) : Int :=
  withStrictList (dsfProjCols qCols z2) fun u2 =>
    fastInSpanShiftSqGivenU2 wSpanRows muSpan sSpan u2

/-- Fast $O(k (d_2 + r + r_{\mathrm{span}}))$ 4-regime Dual-Shift Firewall sharing `u₂ = Qᵀ z₂`
    across in-subspace Mahalanobis OOD and lattice margin gates (`[]` axioms). -/
def fastEvaluateDualFirewall
    (qCols wRows wSpanRows : List (List Int))
    (muSpan h g : List Int)
    (s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z2 : List Int) : FastDualFirewallDecision :=
  let nullSq := fastNullResidualSq s qCols z2
  if ¬ (nullSq ≤ epsNullSq) then
    FastDualFirewallDecision.RejectNullAnomaly
  else
    withStrictList (dsfProjCols qCols z2) fun u2 =>
      let spanSq := fastInSpanShiftSqGivenU2 wSpanRows muSpan sSpan u2
      if ¬ (spanSq ≤ epsSpanSq) then
        FastDualFirewallDecision.RejectInSpanShift
      else
        let code := forceShortVec (listQuantize q u2)
        let mEff := listDot h (listScale q code) - q * listL1Norm h - tau
        let rH := fastDualDecompResidual sMah wRows h g
        if 0 < q ∧ 0 ≤ mEff ∧
            fastTwoTermSqrtFreeCert (listNormSq g * epsMahSq) (listNormSq rH * epsIsoSq) (sMah * mEff) = true then
          FastDualFirewallDecision.PassQuantized code
        else
          FastDualFirewallDecision.AbstainMargin

/-- Alias for `fastEvaluateDualFirewall`. -/
abbrev fastDualShiftFirewall := fastEvaluateDualFirewall

/-- Single-facet Mahalanobis check given pre-projected `u2 = Qᵀ z2` (`[]` axioms). -/
def fastMahalanobisFacetGivenU2
    (u2 : List Int) (wRows : List (List Int)) (h g : List Int)
    (sMah tau epsMahSq epsIsoSq : Int) : Bool :=
  let m2 := listDot h u2 - tau
  let rH := fastDualDecompResidual sMah wRows h g
  decide (0 ≤ m2) &&
    fastTwoTermSqrtFreeCert (listNormSq g * epsMahSq) (listNormSq rH * epsIsoSq) (sMah * m2)

private def fastSharedPolyLoop
    (u2 : List Int) (wRows : List (List Int))
    (sMah epsMahSq epsIsoSq : Int)
    (hRows : List (List Int)) : List (List Int) → List Int → Bool :=
  match hRows with
  | [] => fun gRows tauList =>
    match gRows with
    | [] =>
      match tauList with
      | [] => true
      | _ :: _ => false
    | _ :: _ => false
  | h :: hs => fun gRows tauList =>
    match gRows with
    | [] => false
    | g :: gs =>
      match tauList with
      | [] => false
      | t :: ts =>
        fastMahalanobisFacetGivenU2 u2 wRows h g sMah t epsMahSq epsIsoSq &&
          fastSharedPolyLoop u2 wRows sMah epsMahSq epsIsoSq hs gs ts
termination_by structural hRows

/-- Fast $O(k \cdot d_2 + m \cdot r \cdot k)$ shared-whitener `m`-facet Mahalanobis polyhedral
    certificate evaluating `u₂ = Qᵀ z₂` strictly once up front (`[]` axioms; fails closed on length mismatch). -/
def fastMahalanobisPolyhedralCert
    (qCols wRows hRows gRows : List (List Int))
    (sMah : Int) (tauList : List Int)
    (epsMahSq epsIsoSq : Int) (z2 : List Int) : Bool :=
  withStrictList (dsfProjCols qCols z2) fun u2 =>
    fastSharedPolyLoop u2 wRows sMah epsMahSq epsIsoSq hRows gRows tauList

private def fastPerFacetLoop
    (u2 : List Int) (sMah epsIsoSq : Int)
    (hRows : List (List Int)) :
    List (List (List Int)) → List (List Int) → List Int → List Int → Bool :=
  match hRows with
  | [] => fun wFacets gFacets tauList epsList =>
    match wFacets with
    | [] =>
      match gFacets with
      | [] =>
        match tauList with
        | [] =>
          match epsList with
          | [] => true
          | _ :: _ => false
        | _ :: _ => false
      | _ :: _ => false
    | _ :: _ => false
  | h :: hs => fun wFacets gFacets tauList epsList =>
    match wFacets with
    | [] => false
    | w :: ws =>
      match gFacets with
      | [] => false
      | g :: gs =>
        match tauList with
        | [] => false
        | t :: ts =>
          match epsList with
          | [] => false
          | e :: es =>
            fastMahalanobisFacetGivenU2 u2 w h g sMah t e epsIsoSq &&
              fastPerFacetLoop u2 sMah epsIsoSq hs ws gs ts es
termination_by structural hRows

/-- Fast $O(k \cdot d_2 + \sum_j r_j \cdot k)$ per-facet Mahalanobis polyhedral cone certificate
    evaluating `u₂ = Qᵀ z₂` strictly once up front (`[]` axioms; fails closed on length mismatch). -/
def fastPerFacetMahalanobisCert
    (qCols : List (List Int))
    (wFacets : List (List (List Int)))
    (hRows gFacets : List (List Int))
    (sMah : Int) (tauList epsFacetMahSqList : List Int)
    (epsIsoSq : Int) (z2 : List Int) : Bool :=
  withStrictList (dsfProjCols qCols z2) fun u2 =>
    fastPerFacetLoop u2 sMah epsIsoSq hRows wFacets gFacets tauList epsFacetMahSqList

/-! ## `FastEval` <-> Canonical Equivalence & Soundness Proofs -/

private theorem withStrictList_eq {α : Type} (xs : List Int) (k : List Int → α) :
    withStrictList xs k = k xs := by
  cases xs <;> rfl

private theorem strictInt_eq_local {α : Type} (v : Int) (k : Int → α) :
    strictInt v k = k v := by
  cases v with
  | ofNat n => cases n <;> rfl
  | negSucc n => cases n <;> rfl

private def dsfM16Eval (tail : List Int) (st : DsfM16State) : List Int :=
  DsfM16State.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 =>
    dsfDotSlow c0 z a0 :: dsfDotSlow c1 z a1 :: dsfDotSlow c2 z a2 :: dsfDotSlow c3 z a3 :: dsfDotSlow c4 z a4 :: dsfDotSlow c5 z a5 :: dsfDotSlow c6 z a6 :: dsfDotSlow c7 z a7 :: dsfDotSlow c8 z a8 :: dsfDotSlow c9 z a9 :: dsfDotSlow c10 z a10 :: dsfDotSlow c11 z a11 :: dsfDotSlow c12 z a12 :: dsfDotSlow c13 z a13 :: dsfDotSlow c14 z a14 :: dsfDotSlow c15 z a15 :: tail

private theorem mkStrictDsfM16_eval (tail : List Int) (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 : List Int) (v0 v1 v2 v3 v4 v5 v6 v7 v8 v9 v10 v11 v12 v13 v14 v15 : Int) :
    dsfM16Eval tail (mkStrictDsfM16 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 v0 v1 v2 v3 v4 v5 v6 v7 v8 v9 v10 v11 v12 v13 v14 v15) =
      dsfM16Eval tail (DsfM16State.mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 v0 v1 v2 v3 v4 v5 v6 v7 v8 v9 v10 v11 v12 v13 v14 v15) := by
  unfold mkStrictDsfM16
  simp only [strictInt_eq_local]

private theorem dsfM16Step1Raw_eval (tail : List Int) (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 : List Int) (a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → DsfM16State)
    (hk : ∀ z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ a8_ a9_ a10_ a11_ a12_ a13_ a14_ a15_,
      dsfM16Eval tail (k z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ a8_ a9_ a10_ a11_ a12_ a13_ a14_ a15_) =
        dsfM16Eval tail (DsfM16State.mk z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ a8_ a9_ a10_ a11_ a12_ a13_ a14_ a15_)) :
    dsfM16Eval tail (dsfM16Step1Raw z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 k) =
      dsfM16Eval tail (DsfM16State.mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15) := by
  cases z with
  | nil =>
    unfold dsfM16Step1Raw
    dsimp only
    exact mkStrictDsfM16_eval tail [] c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15
  | cons zv zn =>
    cases c0 with
    | nil =>
      unfold dsfM16Step1Raw
      dsimp only
      exact mkStrictDsfM16_eval tail (zv :: zn) [] c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15
    | cons q0 c0n =>
      cases c1 with
      | nil =>
        unfold dsfM16Step1Raw
        dsimp only
        exact mkStrictDsfM16_eval tail (zv :: zn) (q0 :: c0n) [] c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15
      | cons q1 c1n =>
        cases c2 with
        | nil =>
          unfold dsfM16Step1Raw
          dsimp only
          exact mkStrictDsfM16_eval tail (zv :: zn) (q0 :: c0n) (q1 :: c1n) [] c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15
        | cons q2 c2n =>
          cases c3 with
          | nil =>
            unfold dsfM16Step1Raw
            dsimp only
            exact mkStrictDsfM16_eval tail (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) [] c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15
          | cons q3 c3n =>
            cases c4 with
            | nil =>
              unfold dsfM16Step1Raw
              dsimp only
              exact mkStrictDsfM16_eval tail (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) [] c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15
            | cons q4 c4n =>
              cases c5 with
              | nil =>
                unfold dsfM16Step1Raw
                dsimp only
                exact mkStrictDsfM16_eval tail (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) [] c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15
              | cons q5 c5n =>
                cases c6 with
                | nil =>
                  unfold dsfM16Step1Raw
                  dsimp only
                  exact mkStrictDsfM16_eval tail (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) [] c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15
                | cons q6 c6n =>
                  cases c7 with
                  | nil =>
                    unfold dsfM16Step1Raw
                    dsimp only
                    exact mkStrictDsfM16_eval tail (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) [] c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15
                  | cons q7 c7n =>
                    cases c8 with
                    | nil =>
                      unfold dsfM16Step1Raw
                      dsimp only
                      exact mkStrictDsfM16_eval tail (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) [] c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15
                    | cons q8 c8n =>
                      cases c9 with
                      | nil =>
                        unfold dsfM16Step1Raw
                        dsimp only
                        exact mkStrictDsfM16_eval tail (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) [] c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15
                      | cons q9 c9n =>
                        cases c10 with
                        | nil =>
                          unfold dsfM16Step1Raw
                          dsimp only
                          exact mkStrictDsfM16_eval tail (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) [] c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15
                        | cons q10 c10n =>
                          cases c11 with
                          | nil =>
                            unfold dsfM16Step1Raw
                            dsimp only
                            exact mkStrictDsfM16_eval tail (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) (q10 :: c10n) [] c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15
                          | cons q11 c11n =>
                            cases c12 with
                            | nil =>
                              unfold dsfM16Step1Raw
                              dsimp only
                              exact mkStrictDsfM16_eval tail (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) (q10 :: c10n) (q11 :: c11n) [] c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15
                            | cons q12 c12n =>
                              cases c13 with
                              | nil =>
                                unfold dsfM16Step1Raw
                                dsimp only
                                exact mkStrictDsfM16_eval tail (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) (q10 :: c10n) (q11 :: c11n) (q12 :: c12n) [] c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15
                              | cons q13 c13n =>
                                cases c14 with
                                | nil =>
                                  unfold dsfM16Step1Raw
                                  dsimp only
                                  exact mkStrictDsfM16_eval tail (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) (q10 :: c10n) (q11 :: c11n) (q12 :: c12n) (q13 :: c13n) [] c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15
                                | cons q14 c14n =>
                                  cases c15 with
                                  | nil =>
                                    unfold dsfM16Step1Raw
                                    dsimp only
                                    exact mkStrictDsfM16_eval tail (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) (q10 :: c10n) (q11 :: c11n) (q12 :: c12n) (q13 :: c13n) (q14 :: c14n) [] a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15
                                  | cons q15 c15n =>
                                    unfold dsfM16Step1Raw
                                    dsimp only
                                    rw [hk]
                                    rfl

private theorem dsfM16Step2Raw_eval (tail : List Int) (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 : List Int) (a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → DsfM16State)
    (hk : ∀ z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ a8_ a9_ a10_ a11_ a12_ a13_ a14_ a15_,
      dsfM16Eval tail (k z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ a8_ a9_ a10_ a11_ a12_ a13_ a14_ a15_) =
        dsfM16Eval tail (DsfM16State.mk z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ a8_ a9_ a10_ a11_ a12_ a13_ a14_ a15_)) :
    dsfM16Eval tail (dsfM16Step2Raw z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 k) =
      dsfM16Eval tail (DsfM16State.mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15) :=
  dsfM16Step1Raw_eval tail z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 _ fun z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ a8_ a9_ a10_ a11_ a12_ a13_ a14_ a15_ =>
    dsfM16Step1Raw_eval tail z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ a8_ a9_ a10_ a11_ a12_ a13_ a14_ a15_ k hk

private theorem dsfM16Step4Raw_eval (tail : List Int) (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 : List Int) (a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → DsfM16State)
    (hk : ∀ z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ a8_ a9_ a10_ a11_ a12_ a13_ a14_ a15_,
      dsfM16Eval tail (k z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ a8_ a9_ a10_ a11_ a12_ a13_ a14_ a15_) =
        dsfM16Eval tail (DsfM16State.mk z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ a8_ a9_ a10_ a11_ a12_ a13_ a14_ a15_)) :
    dsfM16Eval tail (dsfM16Step4Raw z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 k) =
      dsfM16Eval tail (DsfM16State.mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15) :=
  dsfM16Step2Raw_eval tail z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 _ fun z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ a8_ a9_ a10_ a11_ a12_ a13_ a14_ a15_ =>
    dsfM16Step2Raw_eval tail z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ a8_ a9_ a10_ a11_ a12_ a13_ a14_ a15_ k hk

private theorem dsfM16Step8Raw_eval (tail : List Int) (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 : List Int) (a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → Int → DsfM16State)
    (hk : ∀ z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ a8_ a9_ a10_ a11_ a12_ a13_ a14_ a15_,
      dsfM16Eval tail (k z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ a8_ a9_ a10_ a11_ a12_ a13_ a14_ a15_) =
        dsfM16Eval tail (DsfM16State.mk z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ a8_ a9_ a10_ a11_ a12_ a13_ a14_ a15_)) :
    dsfM16Eval tail (dsfM16Step8Raw z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 k) =
      dsfM16Eval tail (DsfM16State.mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15) :=
  dsfM16Step4Raw_eval tail z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 _ fun z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ a8_ a9_ a10_ a11_ a12_ a13_ a14_ a15_ =>
    dsfM16Step4Raw_eval tail z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ a8_ a9_ a10_ a11_ a12_ a13_ a14_ a15_ k hk

private theorem dsfM16Step16_eval (tail : List Int) (st : DsfM16State) :
    dsfM16Eval tail (dsfM16Step16 st) = dsfM16Eval tail st := by
  cases st with
  | mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 =>
    exact dsfM16Step8Raw_eval tail z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 _ fun z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ a8_ a9_ a10_ a11_ a12_ a13_ a14_ a15_ =>
      dsfM16Step8Raw_eval tail z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ a8_ a9_ a10_ a11_ a12_ a13_ a14_ a15_ mkStrictDsfM16 (mkStrictDsfM16_eval tail)

private theorem chainDsfM16_eval (tail : List Int) (f g : DsfM16State → DsfM16State)
    (hf : ∀ s, dsfM16Eval tail (f s) = dsfM16Eval tail s)
    (hg : ∀ s, dsfM16Eval tail (g s) = dsfM16Eval tail s)
    (st : DsfM16State) : dsfM16Eval tail (chainDsfM16 f g st) = dsfM16Eval tail st := by
  cases st with
  | mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 =>
    cases z with
    | nil => rfl
    | cons zv zn =>
      unfold chainDsfM16
      dsimp only
      have hf1 := hf (DsfM16State.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15)
      cases hfm : f (DsfM16State.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15) with
      | mk zm d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 d12 d13 d14 d15 b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 b10 b11 b12 b13 b14 b15 =>
        rw [hfm] at hf1
        dsimp only at hf1 ⊢
        cases zm with
        | nil => exact hf1
        | cons zv2 zmn =>
          dsimp only
          cases d0 with
          | nil => exact hf1
          | cons q0 d0n =>
            dsimp only
            exact Eq.trans (hg (DsfM16State.mk (zv2 :: zmn) (q0 :: d0n) d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 d12 d13 d14 d15 b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 b10 b11 b12 b13 b14 b15)) hf1

private theorem evalDsf16Cols_eq (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 : List Int) (tail : List Int) :
    evalDsf16Cols z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 tail = dsfDotSlow c0 z 0 :: dsfDotSlow c1 z 0 :: dsfDotSlow c2 z 0 :: dsfDotSlow c3 z 0 :: dsfDotSlow c4 z 0 :: dsfDotSlow c5 z 0 :: dsfDotSlow c6 z 0 :: dsfDotSlow c7 z 0 :: dsfDotSlow c8 z 0 :: dsfDotSlow c9 z 0 :: dsfDotSlow c10 z 0 :: dsfDotSlow c11 z 0 :: dsfDotSlow c12 z 0 :: dsfDotSlow c13 z 0 :: dsfDotSlow c14 z 0 :: dsfDotSlow c15 z 0 :: tail := by
  have h16 := dsfM16Step16_eval tail
  have h32 := chainDsfM16_eval tail dsfM16Step16 dsfM16Step16 h16 h16
  have h64 := chainDsfM16_eval tail dsfM16Run32 dsfM16Run32 h32 h32
  have h128 := chainDsfM16_eval tail dsfM16Run64 dsfM16Run64 h64 h64
  have h256 := chainDsfM16_eval tail dsfM16Run128 dsfM16Run128 h128 h128
  have h512 := chainDsfM16_eval tail dsfM16Run256 dsfM16Run256 h256 h256
  have h1024 := chainDsfM16_eval tail dsfM16Run512 dsfM16Run512 h512 h512
  have h2048 := chainDsfM16_eval tail dsfM16Run1024 dsfM16Run1024 h1024 h1024
  have h4096 := chainDsfM16_eval tail dsfM16Run2048 dsfM16Run2048 h2048 h2048
  have h8192 := chainDsfM16_eval tail dsfM16Run4096 dsfM16Run4096 h4096 h4096
  have h16384 := chainDsfM16_eval tail dsfM16Run8192 dsfM16Run8192 h8192 h8192
  have hRun : dsfM16Eval tail (dsfM16Run16384 (DsfM16State.mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0)) =
      dsfM16Eval tail (DsfM16State.mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0) := h16384 (DsfM16State.mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0)
  unfold evalDsf16Cols
  cases hr : dsfM16Run16384 (DsfM16State.mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0) with
  | mk zRem d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 d12 d13 d14 d15 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 =>
    rw [hr] at hRun
    dsimp only [dsfM16Eval] at hRun ⊢
    exact hRun

private def dsfSlowProj (z : List Int) (cols : List (List Int)) : List Int :=
  match cols with
  | [] => []
  | c :: cs => dsfDotSlow c z 0 :: dsfSlowProj z cs
termination_by structural cols

private theorem dsfDotSlow_add (xs ys : List Int) (acc : Int) :
    dsfDotSlow xs ys acc = acc + dsfDotSlow xs ys 0 := by
  induction xs generalizing ys acc with
  | nil =>
    unfold dsfDotSlow
    exact (Int.add_zero acc).symm
  | cons x xs' ih =>
    cases ys with
    | nil =>
      unfold dsfDotSlow
      exact (Int.add_zero acc).symm
    | cons y ys' =>
      change dsfDotSlow xs' ys' (acc + x * y) = acc + dsfDotSlow xs' ys' (0 + x * y)
      rw [ih ys' (acc + x * y), ih ys' (0 + x * y)]
      omega

private theorem dsfDotSlow_eq_dot {d : Nat} (xs ys : List Int)
    (hxs : xs.length = d) (hys : ys.length = d) :
    dsfDotSlow xs ys 0 = dot (vecOfList d xs) (vecOfList d ys) := by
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
        change dsfDotSlow xs' ys' (0 + x * y) = x * y + dot (vecOfList n xs') (vecOfList n ys')
        rw [dsfDotSlow_add, Int.zero_add, ih xs' ys' (Nat.succ.inj hxs) (Nat.succ.inj hys)]

private theorem dsfSlowProj_length (z : List Int) (cols : List (List Int)) :
    (dsfSlowProj z cols).length = cols.length := by
  induction cols with
  | nil => rfl
  | cons _ cs ih =>
    unfold dsfSlowProj
    exact congrArg Nat.succ ih

private theorem dsfSlowProj_eq_matVec_transpose {d k : Nat}
    (cols : List (List Int)) (z : List Int)
    (hColsLen : cols.length = k)
    (hColD : ∀ col ∈ cols, col.length = d)
    (hz : z.length = d) :
    vecOfList k (dsfSlowProj z cols) =
      matVec (transpose (matOfCols d k cols)) (vecOfList d z) := by
  induction k generalizing cols with
  | zero =>
    funext i
    exact absurd i.isLt (Nat.not_lt_zero i.val)
  | succ n ih =>
    cases cols with
    | nil => nomatch hColsLen
    | cons col cs =>
      funext ⟨idx, isLt⟩
      cases idx with
      | zero =>
        change dsfDotSlow col z 0 = dot (vecOfList d col) (vecOfList d z)
        exact dsfDotSlow_eq_dot col z (hColD col (List.Mem.head cs)) hz
      | succ j =>
        exact congrFun
          (ih cs (Nat.succ.inj hColsLen) (fun c hc => hColD c (List.Mem.tail col hc)))
          ⟨j, Nat.lt_of_succ_lt_succ isLt⟩

private theorem eq_of_vecOfList_eq {k : Nat} (xs ys : List Int)
    (hx : xs.length = k) (hy : ys.length = k)
    (h : vecOfList k xs = vecOfList k ys) : xs = ys := by
  induction k generalizing xs ys with
  | zero =>
    cases xs with
    | nil =>
      cases ys with
      | nil => rfl
      | cons _ _ => nomatch hy
    | cons _ _ => nomatch hx
  | succ n ih =>
    cases xs with
    | nil => nomatch hx
    | cons x xs' =>
      cases ys with
      | nil => nomatch hy
      | cons y ys' =>
        have h0 : x = y := congrFun h ⟨0, Nat.zero_lt_succ n⟩
        have hTail : vecOfList n xs' = vecOfList n ys' := by
          funext ⟨i, hi⟩
          exact congrFun h ⟨i + 1, Nat.succ_lt_succ hi⟩
        rw [h0, ih xs' ys' (Nat.succ.inj hx) (Nat.succ.inj hy) hTail]

private theorem colMatTransposeVec_eq_dsfSlowProj {d : Nat}
    (cols : List (List Int)) (z : List Int)
    (hColD : ∀ col ∈ cols, col.length = d) (hz : z.length = d) :
    colMatTransposeVec cols z = dsfSlowProj z cols := by
  apply eq_of_vecOfList_eq (colMatTransposeVec cols z) (dsfSlowProj z cols)
    (colMatTransposeVec_length cols z) (dsfSlowProj_length z cols)
  rw [colMatTransposeVec_eq_matVec_transpose cols z rfl hColD hz,
      dsfSlowProj_eq_matVec_transpose cols z rfl hColD hz]

private theorem dsfProjColsBlock16_eq {d : Nat}
    (z : List Int) (cols : List (List Int))
    (cont : List (List Int) → List Int)
    (hColD : ∀ col ∈ cols, col.length = d) (hz : z.length = d)
    (hCont : ∀ r, (∀ col ∈ r, col.length = d) → cont r = dsfSlowProj z r) :
    dsfProjColsBlock16 z cols cont = dsfSlowProj z cols := by
  cases cols with
  | nil => rfl
  | cons c0 r1 =>
    cases r1 with
    | nil => exact colMatTransposeVec_eq_dsfSlowProj _ z hColD hz
    | cons c1 r2 =>
      cases r2 with
      | nil => exact colMatTransposeVec_eq_dsfSlowProj _ z hColD hz
      | cons c2 r3 =>
        cases r3 with
        | nil => exact colMatTransposeVec_eq_dsfSlowProj _ z hColD hz
        | cons c3 r4 =>
          cases r4 with
          | nil => exact colMatTransposeVec_eq_dsfSlowProj _ z hColD hz
          | cons c4 r5 =>
            cases r5 with
            | nil => exact colMatTransposeVec_eq_dsfSlowProj _ z hColD hz
            | cons c5 r6 =>
              cases r6 with
              | nil => exact colMatTransposeVec_eq_dsfSlowProj _ z hColD hz
              | cons c6 r7 =>
                cases r7 with
                | nil => exact colMatTransposeVec_eq_dsfSlowProj _ z hColD hz
                | cons c7 r8 =>
                  cases r8 with
                  | nil => exact colMatTransposeVec_eq_dsfSlowProj _ z hColD hz
                  | cons c8 r9 =>
                    cases r9 with
                    | nil => exact colMatTransposeVec_eq_dsfSlowProj _ z hColD hz
                    | cons c9 r10 =>
                      cases r10 with
                      | nil => exact colMatTransposeVec_eq_dsfSlowProj _ z hColD hz
                      | cons c10 r11 =>
                        cases r11 with
                        | nil => exact colMatTransposeVec_eq_dsfSlowProj _ z hColD hz
                        | cons c11 r12 =>
                          cases r12 with
                          | nil => exact colMatTransposeVec_eq_dsfSlowProj _ z hColD hz
                          | cons c12 r13 =>
                            cases r13 with
                            | nil => exact colMatTransposeVec_eq_dsfSlowProj _ z hColD hz
                            | cons c13 r14 =>
                              cases r14 with
                              | nil => exact colMatTransposeVec_eq_dsfSlowProj _ z hColD hz
                              | cons c14 r15 =>
                                cases r15 with
                                | nil => exact colMatTransposeVec_eq_dsfSlowProj _ z hColD hz
                                | cons c15 r16 =>
                                  unfold dsfProjColsBlock16
                                  dsimp only
                                  have hr16 : ∀ col ∈ r16, col.length = d := fun col hc =>
                                    hColD col (List.Mem.tail c0 (List.Mem.tail c1 (List.Mem.tail c2 (List.Mem.tail c3 (List.Mem.tail c4 (List.Mem.tail c5 (List.Mem.tail c6 (List.Mem.tail c7 (List.Mem.tail c8 (List.Mem.tail c9 (List.Mem.tail c10 (List.Mem.tail c11 (List.Mem.tail c12 (List.Mem.tail c13 (List.Mem.tail c14 (List.Mem.tail c15 hc))))))))))))))))
                                  rw [evalDsf16Cols_eq, hCont r16 hr16]
                                  rfl

private theorem dsfProjCols_eq_colMatTransposeVec {d : Nat}
    (cols : List (List Int)) (z : List Int)
    (hColD : ∀ col ∈ cols, col.length = d) (hz : z.length = d) :
    dsfProjCols cols z = colMatTransposeVec cols z := by
  rw [colMatTransposeVec_eq_dsfSlowProj cols z hColD hz]
  unfold dsfProjCols
  rw [forceShortVec_eq]
  exact dsfProjColsBlock16_eq z cols _ hColD hz fun r16 hr16 =>
    dsfProjColsBlock16_eq z r16 _ hr16 hz fun r32 hr32 =>
      dsfProjColsBlock16_eq z r32 _ hr32 hz fun r48 hr48 =>
        dsfProjColsBlock16_eq z r48 _ hr48 hz fun r64 hr64 =>
          colMatTransposeVec_eq_dsfSlowProj r64 z hr64 hz


/-- Equivalence between `fastDualFirewallDecisionEqBool` and propositional equality. -/
theorem fastDualFirewallDecisionEqBool_eq_true_iff (d1 d2 : FastDualFirewallDecision) :
    fastDualFirewallDecisionEqBool d1 d2 = true ↔ d1 = d2 := by
  cases d1 <;> cases d2
  · simp only [fastDualFirewallDecisionEqBool]
    refine ⟨?_, ?_⟩
    · intro h
      exact congrArg FastDualFirewallDecision.PassQuantized ((listEqBool_eq_true_iff _ _).mp h)
    · intro h
      injection h with hc
      exact (listEqBool_eq_true_iff _ _).mpr hc
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun _ => rfl), (fun _ => rfl)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun _ => rfl), (fun _ => rfl)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun _ => rfl), (fun _ => rfl)⟩

private theorem listSubScaled_length_local {d : Nat} (acc col : List Int) (c : Int)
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

private theorem listSubScaled_eq_local {d : Nat} (acc col : List Int) (c : Int)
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

private theorem subColsScaled_length_local {d k : Nat} (cols : List (List Int)) (u acc : List Int)
    (hColsLen : cols.length = k)
    (hColD : ∀ col ∈ cols, col.length = d)
    (hu : u.length = k)
    (hAcc : acc.length = d) :
    (subColsScaled cols u acc).length = d := by
  induction k generalizing cols u acc with
  | zero =>
    cases cols with
    | nil => exact hAcc
    | cons _ _ => nomatch hColsLen
  | succ _ ih =>
    cases cols with
    | nil => nomatch hColsLen
    | cons col cols' =>
      cases u with
      | nil => nomatch hu
      | cons c u' =>
        unfold subColsScaled
        dsimp only
        have hCol : col.length = d := hColD col (List.Mem.head cols')
        have hNext : (listSubScaled acc col c).length = d :=
          listSubScaled_length_local acc col c hAcc hCol
        exact ih cols' u' (listSubScaled acc col c)
          (Nat.succ.inj hColsLen)
          (fun c' hc' => hColD c' (List.Mem.tail col hc'))
          (Nat.succ.inj hu)
          hNext

private theorem subColsScaled_eq_local {d k : Nat} (cols : List (List Int)) (u acc : List Int)
    (hColsLen : cols.length = k)
    (hColD : ∀ col ∈ cols, col.length = d)
    (hu : u.length = k)
    (hAcc : acc.length = d) :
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
        unfold subColsScaled
        dsimp only
        have hCol : col.length = d := hColD col (List.Mem.head cols')
        have hNextLen : (listSubScaled acc col c).length = d :=
          listSubScaled_length_local acc col c hAcc hCol
        rw [ih cols' u' (listSubScaled acc col c)
              (Nat.succ.inj hColsLen)
              (fun c' hc' => hColD c' (List.Mem.tail col hc'))
              (Nat.succ.inj hu)
              hNextLen]
        rw [listSubScaled_eq_local acc col c hAcc hCol]
        funext i
        change (listGetInt acc i.val - c * listGetInt col i.val) -
            (matVec (matOfCols d n cols') (vecOfList n u')) i =
          listGetInt acc i.val -
            (listGetInt col i.val * c + (matVec (matOfCols d n cols') (vecOfList n u')) i)
        rw [Int.mul_comm c (listGetInt col i.val)]
        omega

private theorem fastDualDecompResidual_length_local {r k : Nat}
    (s : Int) (wRows : List (List Int)) (h g : List Int)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hh : h.length = k) (hg : g.length = r) :
    (fastDualDecompResidual s wRows h g).length = k := by
  unfold fastDualDecompResidual
  rw [forceShortVec_eq]
  have hBase : (listScale s h).length = k := by
    rw [listScale_length]
    exact hh
  exact subColsScaled_length_local wRows g (listScale s h) hwLen hwK hg hBase

private theorem fastDualDecompResidual_eq_local {r k : Nat}
    (s : Int) (wRows : List (List Int)) (h g : List Int)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hh : h.length = k) (hg : g.length = r) :
    vecOfList k (fastDualDecompResidual s wRows h g) =
      dualDecompResidual s (matOfRows r k wRows) (vecOfList k h) (vecOfList r g) := by
  unfold fastDualDecompResidual dualDecompResidual
  rw [forceShortVec_eq]
  have hBase : (listScale s h).length = k := by
    rw [listScale_length]
    exact hh
  rw [subColsScaled_eq_local wRows g (listScale s h) hwLen hwK hg hBase,
      listScale_eq_vecScale s h hh]
  rfl

private theorem fastInSpanShiftSqGivenU2_eq {d2 rSpan k : Nat}
    (wSpanRows : List (List Int)) (muSpan : List Int) (sSpan : Int)
    (qCols : List (List Int)) (z2 : List Int)
    (hwSpanLen : wSpanRows.length = rSpan)
    (hwSpanK : ∀ row ∈ wSpanRows, row.length = k)
    (hMu : muSpan.length = k)
    (hqLen : qCols.length = k)
    (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hz2 : z2.length = d2) :
    fastInSpanShiftSqGivenU2 wSpanRows muSpan sSpan (colMatTransposeVec qCols z2) =
      InSpanShiftSq
        (matOfRows rSpan k wSpanRows)
        (vecOfList k muSpan)
        sSpan
        (matOfCols d2 k qCols)
        (vecOfList d2 z2) := by
  unfold fastInSpanShiftSqGivenU2 InSpanShiftSq
  dsimp only
  rw [forceShortVec_eq]
  have hu2Len : (colMatTransposeVec qCols z2).length = k := by
    rw [colMatTransposeVec_length]
    exact hqLen
  have hScaledLen : (listScale sSpan (colMatTransposeVec qCols z2)).length = k := by
    rw [listScale_length]
    exact hu2Len
  have hDiffLen :
      (listSub (listScale sSpan (colMatTransposeVec qCols z2)) muSpan).length = k :=
    listSub_length _ _ hScaledLen hMu
  have hWLen :
      (rowMatVec wSpanRows
        (listSub (listScale sSpan (colMatTransposeVec qCols z2)) muSpan)).length = rSpan := by
    rw [rowMatVec_length]
    exact hwSpanLen
  rw [listNormSq_eq_normSq _ hWLen,
      rowMatVec_eq_matVec wSpanRows _ hwSpanLen hwSpanK hDiffLen,
      listSub_eq_vecSub _ _ hScaledLen hMu,
      listScale_eq_vecScale sSpan _ hu2Len,
      colMatTransposeVec_eq_matVec_transpose qCols z2 hqLen hqD2 hz2]
  rfl

/-- Exact reflection of `fastInSpanShiftSq` onto canonical `InSpanShiftSq`. -/
theorem fastInSpanShiftSq_eq {d2 rSpan k : Nat}
    (wSpanRows : List (List Int)) (muSpan : List Int) (sSpan : Int)
    (qCols : List (List Int)) (z2 : List Int)
    (hwSpanLen : wSpanRows.length = rSpan)
    (hwSpanK : ∀ row ∈ wSpanRows, row.length = k)
    (hMu : muSpan.length = k)
    (hqLen : qCols.length = k)
    (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hz2 : z2.length = d2) :
    fastInSpanShiftSq wSpanRows muSpan sSpan qCols z2 =
      InSpanShiftSq
        (matOfRows rSpan k wSpanRows)
        (vecOfList k muSpan)
        sSpan
        (matOfCols d2 k qCols)
        (vecOfList d2 z2) := by
  unfold fastInSpanShiftSq
  rw [withStrictList_eq, dsfProjCols_eq_colMatTransposeVec qCols z2 hqD2 hz2]
  exact fastInSpanShiftSqGivenU2_eq wSpanRows muSpan sSpan qCols z2
    hwSpanLen hwSpanK hMu hqLen hqD2 hz2

private theorem dualFirewallDecisionOfFast_ite {k : Nat} (P : Prop) [Decidable P]
    (a b : FastDualFirewallDecision) :
    dualFirewallDecisionOfFast k (if P then a else b) =
      if P then dualFirewallDecisionOfFast k a else dualFirewallDecisionOfFast k b := by
  split <;> rfl

/-- Exact decision reflection between `fastEvaluateDualFirewall` (`List Int`) and canonical
    `evaluateDualFirewall` (`Vec` / `Mat`). -/
theorem fastEvaluateDualFirewall_eq {d2 r rSpan k : Nat}
    (qCols wRows wSpanRows : List (List Int))
    (muSpan h g : List Int)
    (s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z2 : List Int)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hwSpanLen : wSpanRows.length = rSpan) (hwSpanK : ∀ row ∈ wSpanRows, row.length = k)
    (hMu : muSpan.length = k) (hh : h.length = k) (hg : g.length = r)
    (hz2 : z2.length = d2) :
    dualFirewallDecisionOfFast k
      (fastEvaluateDualFirewall qCols wRows wSpanRows muSpan h g
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2) =
      evaluateDualFirewall
        (matOfCols d2 k qCols) (matOfRows r k wRows) (matOfRows rSpan k wSpanRows)
        (vecOfList k muSpan) (vecOfList k h) (vecOfList r g)
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq
        (vecOfList d2 z2) := by
  unfold fastEvaluateDualFirewall evaluateDualFirewall
  dsimp only
  rw [fastNullResidualSq_eq s qCols z2 hqLen hqD2 hz2,
      dualFirewallDecisionOfFast_ite]
  split
  · rfl
  · rw [withStrictList_eq,
        dsfProjCols_eq_colMatTransposeVec qCols z2 hqD2 hz2,
        fastInSpanShiftSqGivenU2_eq wSpanRows muSpan sSpan qCols z2
          hwSpanLen hwSpanK hMu hqLen hqD2 hz2,
        dualFirewallDecisionOfFast_ite]
    split
    · rfl
    · rw [forceShortVec_eq]
      have hu2Len : (colMatTransposeVec qCols z2).length = k := by
        rw [colMatTransposeVec_length]
        exact hqLen
      have hu2Eq :
          vecOfList k (colMatTransposeVec qCols z2) =
            projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2) :=
        colMatTransposeVec_eq_matVec_transpose qCols z2 hqLen hqD2 hz2
      have hCodeLen : (listQuantize q (colMatTransposeVec qCols z2)).length = k := by
        rw [listQuantize_length]
        exact hu2Len
      have hCodeEq :
          vecOfList k (listQuantize q (colMatTransposeVec qCols z2)) =
            quantizeVec q (projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2)) := by
        rw [listQuantize_eq_quantizeVec q _ hu2Len, hu2Eq]
      have hScaleLen :
          (listScale q (listQuantize q (colMatTransposeVec qCols z2))).length = k := by
        rw [listScale_length]
        exact hCodeLen
      have hDotEq :
          listDot h (listScale q (listQuantize q (colMatTransposeVec qCols z2))) =
            dot (vecOfList k h)
              (vecScale q
                (quantizeVec q (projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2)))) := by
        rw [listDot_eq_dot h _ hh hScaleLen,
            listScale_eq_vecScale q _ hCodeLen,
            hCodeEq]
      have hrHLen : (fastDualDecompResidual sMah wRows h g).length = k :=
        fastDualDecompResidual_length_local sMah wRows h g hwLen hwK hh hg
      have hrHNormEq :
          listNormSq (fastDualDecompResidual sMah wRows h g) =
            normSq (dualDecompResidual sMah (matOfRows r k wRows) (vecOfList k h) (vecOfList r g)) := by
        rw [listNormSq_eq_normSq _ hrHLen,
            fastDualDecompResidual_eq_local sMah wRows h g hwLen hwK hh hg]
      have hTwoEq :
          fastTwoTermSqrtFreeCert
            (listNormSq g * epsMahSq)
            (listNormSq (fastDualDecompResidual sMah wRows h g) * epsIsoSq)
            (sMah *
              (listDot h (listScale q (listQuantize q (colMatTransposeVec qCols z2))) -
                q * listL1Norm h - tau)) =
            twoTermSqrtFreeCert
              (normSq (vecOfList r g) * epsMahSq)
              (normSq (dualDecompResidual sMah (matOfRows r k wRows) (vecOfList k h) (vecOfList r g)) * epsIsoSq)
              (sMah *
                (dot (vecOfList k h)
                  (vecScale q (quantizeVec q (projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2)))) -
                  q * l1Norm (vecOfList k h) - tau)) := by
        rw [listNormSq_eq_normSq g hg, hrHNormEq, hDotEq, listL1Norm_eq_l1Norm h hh]
        rfl
      rw [hTwoEq, hDotEq, listL1Norm_eq_l1Norm h hh, dualFirewallDecisionOfFast_ite]
      split
      · unfold dualFirewallDecisionOfFast
        exact congrArg DualFirewallDecision.PassQuantized hCodeEq
      · rfl

/-- **Headline (`fastEvaluateDualFirewall_sound`):**
    List form of `evaluateDualFirewall_sound`, for every `d1 d2 r rSpan k` and lists of the
    stated lengths. Covers the `PassQuantized` outcome only: if `0 < sMah`,
    `fastEvaluateDualFirewall ... z2 = PassQuantized code`, and the whitened and isotropic pair
    residuals are at most `epsMahSq` and `epsIsoSq` (hypotheses about both `z1` and `z2`), then
    the `NullResidualSq` and `InSpanShiftSq` bounds hold, `vecOfList k code` equals the
    quantized projection, and `tau ≤ ⟨h, Pᵀ z₁⟩`. -/
theorem fastEvaluateDualFirewall_sound {d1 d2 r rSpan k : Nat}
    (pCols qCols wRows wSpanRows : List (List Int))
    (muSpan h g : List Int)
    (s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z1 z2 code : List Int)
    (hsMah : 0 < sMah)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hwSpanLen : wSpanRows.length = rSpan) (hwSpanK : ∀ row ∈ wSpanRows, row.length = k)
    (hMu : muSpan.length = k) (hh : h.length = k) (hg : g.length = r)
    (hz2 : z2.length = d2)
    (hEval :
      fastEvaluateDualFirewall qCols wRows wSpanRows muSpan h g
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2 =
        FastDualFirewallDecision.PassQuantized code)
    (hMah :
      WhitenedResidualSq
        (matOfRows r k wRows) (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1) (vecOfList d2 z2) ≤ epsMahSq)
    (hIso :
      AlignmentResidualSq
        (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1) (vecOfList d2 z2) ≤ epsIsoSq) :
    NullResidualSq s (matOfCols d2 k qCols) (vecOfList d2 z2) ≤ epsNullSq ∧
    InSpanShiftSq
      (matOfRows rSpan k wSpanRows) (vecOfList k muSpan) sSpan
      (matOfCols d2 k qCols) (vecOfList d2 z2) ≤ epsSpanSq ∧
    vecOfList k code =
      quantizeVec q (projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2)) ∧
    tau ≤ dot (vecOfList k h) (matVec (transpose (matOfCols d1 k pCols)) (vecOfList d1 z1)) := by
  have hCanon :
      evaluateDualFirewall
        (matOfCols d2 k qCols) (matOfRows r k wRows) (matOfRows rSpan k wSpanRows)
        (vecOfList k muSpan) (vecOfList k h) (vecOfList r g)
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq
        (vecOfList d2 z2) =
        DualFirewallDecision.PassQuantized (vecOfList k code) := by
    rw [← fastEvaluateDualFirewall_eq qCols wRows wSpanRows muSpan h g
          s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2
          hqLen hqD2 hwLen hwK hwSpanLen hwSpanK hMu hh hg hz2,
        hEval]
    rfl
  exact evaluateDualFirewall_sound
    (matOfCols d1 k pCols) (matOfCols d2 k qCols)
    (matOfRows r k wRows) (matOfRows rSpan k wSpanRows)
    (vecOfList k muSpan) (vecOfList k h) (vecOfList r g)
    s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq
    (vecOfList d1 z1) (vecOfList d2 z2) (vecOfList k code)
    hsMah hCanon hMah hIso

/-- List-only corollary of `fastEvaluateDualFirewall_sound` whose hypotheses are the boolean
    `fastDualFirewallDecisionEqBool` and bounds on `fastWhitenedResidualSq` and
    `fastAlignmentResidualSq`, so that a closed instance can be checked by `decide`. -/
theorem fastEvaluateDualFirewall_fast_sound {d1 d2 r rSpan k : Nat}
    (pCols qCols wRows wSpanRows : List (List Int))
    (muSpan h g : List Int)
    (s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z1 z2 code : List Int)
    (hsMah : 0 < sMah)
    (hpLen : pCols.length = k) (hpD1 : ∀ col ∈ pCols, col.length = d1)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hwSpanLen : wSpanRows.length = rSpan) (hwSpanK : ∀ row ∈ wSpanRows, row.length = k)
    (hMu : muSpan.length = k) (hh : h.length = k) (hg : g.length = r)
    (hz1 : z1.length = d1) (hz2 : z2.length = d2)
    (hEvalBool :
      fastDualFirewallDecisionEqBool
        (fastEvaluateDualFirewall qCols wRows wSpanRows muSpan h g
          s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2)
        (FastDualFirewallDecision.PassQuantized code) = true)
    (hFastMah : fastWhitenedResidualSq wRows pCols qCols z1 z2 ≤ epsMahSq)
    (hFastIso : fastAlignmentResidualSq pCols qCols z1 z2 ≤ epsIsoSq) :
    NullResidualSq s (matOfCols d2 k qCols) (vecOfList d2 z2) ≤ epsNullSq ∧
    InSpanShiftSq
      (matOfRows rSpan k wSpanRows) (vecOfList k muSpan) sSpan
      (matOfCols d2 k qCols) (vecOfList d2 z2) ≤ epsSpanSq ∧
    vecOfList k code =
      quantizeVec q (projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2)) ∧
    tau ≤ dot (vecOfList k h) (matVec (transpose (matOfCols d1 k pCols)) (vecOfList d1 z1)) := by
  have hEval := (fastDualFirewallDecisionEqBool_eq_true_iff _ _).mp hEvalBool
  have hMah :
      WhitenedResidualSq
        (matOfRows r k wRows) (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1) (vecOfList d2 z2) ≤ epsMahSq := by
    unfold WhitenedResidualSq
    rw [← fastWhitenedResidualSq_eq wRows pCols qCols z1 z2 hwLen hwK hpLen hpD1 hqLen hqD2 hz1 hz2]
    exact hFastMah
  rw [fastAlignmentResidualSq_eq pCols qCols z1 z2 hpLen hpD1 hqLen hqD2 hz1 hz2] at hFastIso
  exact fastEvaluateDualFirewall_sound
    pCols qCols wRows wSpanRows muSpan h g
    s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq
    z1 z2 code hsMah hqLen hqD2 hwLen hwK hwSpanLen hwSpanK hMu hh hg hz2
    hEval hMah hFastIso

/-- Boolean dimension, rectangularity, and scale-positivity check used by
    `fast_dual_shift_firewall_pass_sound` (`collectAxioms == []`). Lengths are computed with
    `fastLen16384`, which returns the length of every list. -/
def fastDualFirewallDimsOk (d1 d2 r rSpan k : Nat)
    (pCols qCols wRows wSpanRows : List (List Int))
    (muSpan h g : List Int) (sMah : Int) (z1 z2 : List Int) : Bool :=
  decide (0 < sMah) &&
  (pCols.length == k) && fastAllRowsLen16384 d1 pCols &&
  (qCols.length == k) && fastAllRowsLen16384 d2 qCols &&
  (wRows.length == r) && fastAllRowsLen16384 k wRows &&
  (wSpanRows.length == rSpan) && fastAllRowsLen16384 k wSpanRows &&
  (fastLen16384 muSpan == k) &&
  (fastLen16384 h == k) &&
  (fastLen16384 g == r) &&
  (fastLen16384 z1 == d1) &&
  (fastLen16384 z2 == d2)

/-- Full 4-clause postcondition wrapper for `fastDualShiftFirewall` taking as hypotheses the boolean
    `fastDualFirewallDimsOk`, `fastDualShiftFirewall ... = PassQuantized code`,
    and bounds on `fastWhitenedResidualSq` and `fastAlignmentResidualSq`. -/
theorem fast_dual_shift_firewall_pass_postcondition_sound {d1 d2 r rSpan k : Nat}
    (pCols qCols wRows wSpanRows : List (List Int))
    (muSpan h g : List Int)
    (s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z1 z2 code : List Int)
    (hDim :
      fastDualFirewallDimsOk d1 d2 r rSpan k
        pCols qCols wRows wSpanRows muSpan h g sMah z1 z2 = true)
    (hPass :
      fastDualShiftFirewall qCols wRows wSpanRows muSpan h g
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2 =
        FastDualFirewallDecision.PassQuantized code)
    (hMah : fastWhitenedResidualSq wRows pCols qCols z1 z2 ≤ epsMahSq)
    (hIso : fastAlignmentResidualSq pCols qCols z1 z2 ≤ epsIsoSq) :
    NullResidualSq s (matOfCols d2 k qCols) (vecOfList d2 z2) ≤ epsNullSq ∧
    InSpanShiftSq
      (matOfRows rSpan k wSpanRows) (vecOfList k muSpan) sSpan
      (matOfCols d2 k qCols) (vecOfList d2 z2) ≤ epsSpanSq ∧
    vecOfList k code =
      quantizeVec q (projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2)) ∧
    tau ≤ dot (vecOfList k h) (matVec (transpose (matOfCols d1 k pCols)) (vecOfList d1 z1)) := by
  unfold fastDualFirewallDimsOk at hDim
  rcases bool_and_elim hDim with ⟨hL13, hbz2Len⟩
  rcases bool_and_elim hL13 with ⟨hL12, hbz1Len⟩
  rcases bool_and_elim hL12 with ⟨hL11, hbgLen⟩
  rcases bool_and_elim hL11 with ⟨hL10, hbhLen⟩
  rcases bool_and_elim hL10 with ⟨hL9, hbMuLen⟩
  rcases bool_and_elim hL9 with ⟨hL8, hbwSpanRows⟩
  rcases bool_and_elim hL8 with ⟨hL7, hbwSpanLen⟩
  rcases bool_and_elim hL7 with ⟨hL6, hbwRows⟩
  rcases bool_and_elim hL6 with ⟨hL5, hbwLen⟩
  rcases bool_and_elim hL5 with ⟨hL4, hbqRows⟩
  rcases bool_and_elim hL4 with ⟨hL3, hbqLen⟩
  rcases bool_and_elim hL3 with ⟨hL2, hbpRows⟩
  rcases bool_and_elim hL2 with ⟨hbsMah, hbpLen⟩
  have hsMah : 0 < sMah := of_decide_eq_true hbsMah
  have hpLen : pCols.length = k := beq_iff_eq.mp hbpLen
  have hpD1 : ∀ col ∈ pCols, col.length = d1 :=
    (fastAllRowsLen16384_eq_true_iff d1 pCols).mp hbpRows
  have hqLen : qCols.length = k := beq_iff_eq.mp hbqLen
  have hqD2 : ∀ col ∈ qCols, col.length = d2 :=
    (fastAllRowsLen16384_eq_true_iff d2 qCols).mp hbqRows
  have hwLen : wRows.length = r := beq_iff_eq.mp hbwLen
  have hwK : ∀ row ∈ wRows, row.length = k :=
    (fastAllRowsLen16384_eq_true_iff k wRows).mp hbwRows
  have hwSpanLen : wSpanRows.length = rSpan := beq_iff_eq.mp hbwSpanLen
  have hwSpanK : ∀ row ∈ wSpanRows, row.length = k :=
    (fastAllRowsLen16384_eq_true_iff k wSpanRows).mp hbwSpanRows
  have hMu : muSpan.length = k := by
    rw [← fastLen16384_eq_length muSpan]
    exact beq_iff_eq.mp hbMuLen
  have hh : h.length = k := by
    rw [← fastLen16384_eq_length h]
    exact beq_iff_eq.mp hbhLen
  have hg : g.length = r := by
    rw [← fastLen16384_eq_length g]
    exact beq_iff_eq.mp hbgLen
  have hz1 : z1.length = d1 := by
    rw [← fastLen16384_eq_length z1]
    exact beq_iff_eq.mp hbz1Len
  have hz2 : z2.length = d2 := by
    rw [← fastLen16384_eq_length z2]
    exact beq_iff_eq.mp hbz2Len
  rw [fastWhitenedResidualSq_eq_WhitenedResidualSq
        wRows pCols qCols z1 z2 hwLen hwK hpLen hpD1 hqLen hqD2 hz1 hz2] at hMah
  rw [fastAlignmentResidualSq_eq_AlignmentResidualSq
        pCols qCols z1 z2 hpLen hpD1 hqLen hqD2 hz1 hz2] at hIso
  exact fastEvaluateDualFirewall_sound
    pCols qCols wRows wSpanRows muSpan h g
    s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq
    z1 z2 code hsMah hqLen hqD2 hwLen hwK hwSpanLen hwSpanK hMu hh hg hz2
    hPass hMah hIso

/-- **Headline (`fast_dual_shift_firewall_pass_sound`):**
    List-only form with boolean hypotheses, so that a closed instance can be checked by
    `decide`. If `fastDualFirewallDimsOk ... = true` (the lengths agree and `0 < sMah`),
    `fastDualShiftFirewall ... z2 = PassQuantized code`, and the pair residual bounds
    `fastWhitenedResidualSq wRows pCols qCols z1 z2 ≤ epsMahSq` and
    `fastAlignmentResidualSq pCols qCols z1 z2 ≤ epsIsoSq` hold (these read both `z1` and `z2`),
    then `tau ≤ ⟨h, Pᵀ z₁⟩`. The dimensions `d1 d2 r rSpan k` are arbitrary: the `16384` in the
    names of the length helpers is the size of an evaluation fast path, not a hypothesis.
    Axioms: `[propext, Quot.sound]`, `0` `Classical.choice`. -/
theorem fast_dual_shift_firewall_pass_sound {d1 d2 r rSpan k : Nat}
    (pCols qCols wRows wSpanRows : List (List Int))
    (muSpan h g : List Int)
    (s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z1 z2 code : List Int)
    (hDim :
      fastDualFirewallDimsOk d1 d2 r rSpan k
        pCols qCols wRows wSpanRows muSpan h g sMah z1 z2 = true)
    (hPass :
      fastDualShiftFirewall qCols wRows wSpanRows muSpan h g
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2 =
        FastDualFirewallDecision.PassQuantized code)
    (hMah : fastWhitenedResidualSq wRows pCols qCols z1 z2 ≤ epsMahSq)
    (hIso : fastAlignmentResidualSq pCols qCols z1 z2 ≤ epsIsoSq) :
    tau ≤ dot (vecOfList k h) (matVec (transpose (matOfCols d1 k pCols)) (vecOfList d1 z1)) :=
  (fast_dual_shift_firewall_pass_postcondition_sound
    pCols qCols wRows wSpanRows muSpan h g
    s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq
    z1 z2 code hDim hPass hMah hIso).2.2.2

example :
    16 ≤
      dot (vecOfList 2 [2, 0])
        (matVec (transpose (matOfCols 3 2 [[1, 0, 0], [0, 1, 0]]))
          (vecOfList 3 [18, -3, 0])) :=
  fast_dual_shift_firewall_pass_sound (d2 := 4) (r := 1) (rSpan := 2)
    [[1, 0, 0], [0, 1, 0]] [[1, 0, 0, 0], [0, 1, 0, 0]] [[2, 0]] [[1, 0], [0, 2]]
    [18, -3] [2, 0] [2] 1 2 1 4 16 4 100 10 25
    [18, -3, 0] [18, -3, 0, 0] [4, -1]
    (by decide) (by decide) (by decide) (by decide)

private theorem fastMahalanobisFacetGivenU2_eq {d2 r k : Nat}
    (qCols wRows : List (List Int)) (h g : List Int)
    (sMah tau epsMahSq epsIsoSq : Int) (z2 : List Int)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hh : h.length = k) (hg : g.length = r) (hz2 : z2.length = d2) :
    fastMahalanobisFacetGivenU2 (colMatTransposeVec qCols z2) wRows h g sMah tau epsMahSq epsIsoSq =
      mahalanobisHalfspaceCert
        (matOfCols d2 k qCols) (matOfRows r k wRows)
        (vecOfList k h) (vecOfList r g)
        sMah tau epsMahSq epsIsoSq (vecOfList d2 z2) := by
  unfold fastMahalanobisFacetGivenU2 mahalanobisHalfspaceCert
  dsimp only
  have hu2Len : (colMatTransposeVec qCols z2).length = k := by
    rw [colMatTransposeVec_length]
    exact hqLen
  have hDotEq :
      listDot h (colMatTransposeVec qCols z2) =
        dot (vecOfList k h) (matVec (transpose (matOfCols d2 k qCols)) (vecOfList d2 z2)) := by
    rw [listDot_eq_dot h _ hh hu2Len,
        colMatTransposeVec_eq_matVec_transpose qCols z2 hqLen hqD2 hz2]
  have hrHLen : (fastDualDecompResidual sMah wRows h g).length = k :=
    fastDualDecompResidual_length_local sMah wRows h g hwLen hwK hh hg
  have hrHNormEq :
      listNormSq (fastDualDecompResidual sMah wRows h g) =
        normSq (dualDecompResidual sMah (matOfRows r k wRows) (vecOfList k h) (vecOfList r g)) := by
    rw [listNormSq_eq_normSq _ hrHLen,
        fastDualDecompResidual_eq_local sMah wRows h g hwLen hwK hh hg]
  rw [hDotEq, listNormSq_eq_normSq g hg, hrHNormEq]
  rfl

private theorem fastSharedPolyLoop_eq {d2 m r k : Nat}
    (qCols wRows hRows gRows : List (List Int))
    (sMah : Int) (tauList : List Int) (epsMahSq epsIsoSq : Int) (z2 : List Int)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hhLen : hRows.length = m) (hhK : ∀ row ∈ hRows, row.length = k)
    (hgLen : gRows.length = m) (hgR : ∀ row ∈ gRows, row.length = r)
    (htLen : tauList.length = m) (hz2 : z2.length = d2) :
    fastSharedPolyLoop (colMatTransposeVec qCols z2) wRows sMah epsMahSq epsIsoSq
      hRows gRows tauList =
      finAll m (fun j =>
        mahalanobisHalfspaceCert
          (matOfCols d2 k qCols) (matOfRows r k wRows)
          (matOfRows m k hRows j) (matOfRows m r gRows j)
          sMah (vecOfList m tauList j) epsMahSq epsIsoSq (vecOfList d2 z2)) := by
  induction m generalizing hRows gRows tauList with
  | zero =>
    cases hRows with
    | cons _ _ => nomatch hhLen
    | nil =>
      cases gRows with
      | cons _ _ => nomatch hgLen
      | nil =>
        cases tauList with
        | cons _ _ => nomatch htLen
        | nil => rfl
  | succ n ih =>
    cases hRows with
    | nil => nomatch hhLen
    | cons h hs =>
      cases gRows with
      | nil => nomatch hgLen
      | cons g gs =>
        cases tauList with
        | nil => nomatch htLen
        | cons t ts =>
          simp only [fastSharedPolyLoop, Platonic.PolyhedralCert.finAll]
          have hh0 : h.length = k := hhK h (List.Mem.head hs)
          have hg0 : g.length = r := hgR g (List.Mem.head gs)
          have hHead :
              fastMahalanobisFacetGivenU2 (colMatTransposeVec qCols z2) wRows h g
                sMah t epsMahSq epsIsoSq =
                mahalanobisHalfspaceCert
                  (matOfCols d2 k qCols) (matOfRows r k wRows)
                  (vecOfList k h) (vecOfList r g)
                  sMah t epsMahSq epsIsoSq (vecOfList d2 z2) :=
            fastMahalanobisFacetGivenU2_eq qCols wRows h g sMah t epsMahSq epsIsoSq z2
              hqLen hqD2 hwLen hwK hh0 hg0 hz2
          have hTail :=
            ih hs gs ts
              (Nat.succ.inj hhLen)
              (fun row hr => hhK row (List.Mem.tail h hr))
              (Nat.succ.inj hgLen)
              (fun row gr => hgR row (List.Mem.tail g gr))
              (Nat.succ.inj htLen)
          rw [hHead, hTail]
          rfl

/-- Exact reflection of `fastMahalanobisPolyhedralCert` onto canonical `mahalanobisPolyhedralCert`. -/
theorem fastMahalanobisPolyhedralCert_eq {d2 m r k : Nat}
    (qCols wRows hRows gRows : List (List Int))
    (sMah : Int) (tauList : List Int) (epsMahSq epsIsoSq : Int) (z2 : List Int)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hhLen : hRows.length = m) (hhK : ∀ row ∈ hRows, row.length = k)
    (hgLen : gRows.length = m) (hgR : ∀ row ∈ gRows, row.length = r)
    (htLen : tauList.length = m) (hz2 : z2.length = d2) :
    fastMahalanobisPolyhedralCert qCols wRows hRows gRows sMah tauList epsMahSq epsIsoSq z2 =
      mahalanobisPolyhedralCert
        (matOfCols d2 k qCols) (matOfRows r k wRows)
        (matOfRows m k hRows) (matOfRows m r gRows)
        sMah (vecOfList m tauList) epsMahSq epsIsoSq (vecOfList d2 z2) := by
  unfold fastMahalanobisPolyhedralCert mahalanobisPolyhedralCert
  rw [withStrictList_eq, dsfProjCols_eq_colMatTransposeVec qCols z2 hqD2 hz2]
  exact fastSharedPolyLoop_eq qCols wRows hRows gRows sMah tauList epsMahSq epsIsoSq z2
    hqLen hqD2 hwLen hwK hhLen hhK hgLen hgR htLen hz2

/-- Reflected soundness of `fastMahalanobisPolyhedralCert`. -/
theorem fastMahalanobisPolyhedralCert_sound {d1 d2 m r k : Nat}
    (pCols qCols wRows hRows gRows : List (List Int))
    (sMah : Int) (tauList : List Int) (epsMahSq epsIsoSq : Int) (z1 z2 : List Int)
    (hsMah : 0 < sMah)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hhLen : hRows.length = m) (hhK : ∀ row ∈ hRows, row.length = k)
    (hgLen : gRows.length = m) (hgR : ∀ row ∈ gRows, row.length = r)
    (htLen : tauList.length = m) (hz2 : z2.length = d2)
    (hCert :
      fastMahalanobisPolyhedralCert qCols wRows hRows gRows sMah tauList epsMahSq epsIsoSq z2 = true)
    (hMah :
      WhitenedResidualSq
        (matOfRows r k wRows) (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1) (vecOfList d2 z2) ≤ epsMahSq)
    (hIso :
      AlignmentResidualSq
        (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1) (vecOfList d2 z2) ≤ epsIsoSq) :
    PolyhedralSafe
      (matOfRows m k hRows) (vecOfList m tauList)
      (matVec (transpose (matOfCols d1 k pCols)) (vecOfList d1 z1)) := by
  rw [fastMahalanobisPolyhedralCert_eq qCols wRows hRows gRows sMah tauList epsMahSq epsIsoSq z2
        hqLen hqD2 hwLen hwK hhLen hhK hgLen hgR htLen hz2] at hCert
  exact mahalanobis_polyhedral_transport_sound
    (matOfCols d1 k pCols) (matOfCols d2 k qCols) (matOfRows r k wRows)
    (matOfRows m k hRows) (matOfRows m r gRows)
    sMah (vecOfList m tauList) epsMahSq epsIsoSq
    (vecOfList d1 z1) (vecOfList d2 z2) hsMah hCert hMah hIso

private theorem fastPerFacetLoop_eq {d2 m rF k : Nat}
    (qCols : List (List Int))
    (wFacets : List (List (List Int)))
    (hRows gFacets : List (List Int))
    (sMah : Int) (tauList epsList : List Int)
    (epsIsoSq : Int) (z2 : List Int)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwFLen : wFacets.length = m)
    (hwFRows : ∀ w ∈ wFacets, w.length = rF)
    (hwFK : ∀ w ∈ wFacets, ∀ row ∈ w, row.length = k)
    (hhLen : hRows.length = m) (hhK : ∀ row ∈ hRows, row.length = k)
    (hgFLen : gFacets.length = m) (hgFR : ∀ g ∈ gFacets, g.length = rF)
    (htLen : tauList.length = m) (heLen : epsList.length = m)
    (hz2 : z2.length = d2) :
    fastPerFacetLoop (colMatTransposeVec qCols z2) sMah epsIsoSq
      hRows wFacets gFacets tauList epsList =
      finAll m (fun j =>
        mahalanobisHalfspaceCert
          (matOfCols d2 k qCols)
          (matFamilyOfList m rF k wFacets j)
          (matOfRows m k hRows j)
          (vecFamilyOfList m rF gFacets j)
          sMah
          (vecOfList m tauList j)
          (vecOfList m epsList j)
          epsIsoSq
          (vecOfList d2 z2)) := by
  induction m generalizing hRows wFacets gFacets tauList epsList with
  | zero =>
    cases hRows with
    | cons _ _ => nomatch hhLen
    | nil =>
      cases wFacets with
      | cons _ _ => nomatch hwFLen
      | nil =>
        cases gFacets with
        | cons _ _ => nomatch hgFLen
        | nil =>
          cases tauList with
          | cons _ _ => nomatch htLen
          | nil =>
            cases epsList with
            | cons _ _ => nomatch heLen
            | nil => rfl
  | succ n ih =>
    cases hRows with
    | nil => nomatch hhLen
    | cons h hs =>
      cases wFacets with
      | nil => nomatch hwFLen
      | cons w ws =>
        cases gFacets with
        | nil => nomatch hgFLen
        | cons g gs =>
          cases tauList with
          | nil => nomatch htLen
          | cons t ts =>
            cases epsList with
            | nil => nomatch heLen
            | cons e es =>
              simp only [fastPerFacetLoop, Platonic.PolyhedralCert.finAll]
              have hw0Len : w.length = rF := hwFRows w (List.Mem.head ws)
              have hw0K : ∀ row ∈ w, row.length = k := hwFK w (List.Mem.head ws)
              have hh0 : h.length = k := hhK h (List.Mem.head hs)
              have hg0 : g.length = rF := hgFR g (List.Mem.head gs)
              have hHead :
                  fastMahalanobisFacetGivenU2 (colMatTransposeVec qCols z2) w h g
                    sMah t e epsIsoSq =
                    mahalanobisHalfspaceCert
                      (matOfCols d2 k qCols) (matOfRows rF k w)
                      (vecOfList k h) (vecOfList rF g)
                      sMah t e epsIsoSq (vecOfList d2 z2) :=
                fastMahalanobisFacetGivenU2_eq qCols w h g sMah t e epsIsoSq z2
                  hqLen hqD2 hw0Len hw0K hh0 hg0 hz2
              have hTail :=
                ih ws hs gs ts es
                  (Nat.succ.inj hwFLen)
                  (fun w' hw' => hwFRows w' (List.Mem.tail w hw'))
                  (fun w' hw' => hwFK w' (List.Mem.tail w hw'))
                  (Nat.succ.inj hhLen)
                  (fun r' hr' => hhK r' (List.Mem.tail h hr'))
                  (Nat.succ.inj hgFLen)
                  (fun g' hg' => hgFR g' (List.Mem.tail g hg'))
                  (Nat.succ.inj htLen)
                  (Nat.succ.inj heLen)
              rw [hHead, hTail]
              rfl

/-- Exact reflection of `fastPerFacetMahalanobisCert` onto canonical `perFacetMahalanobisCert`. -/
theorem fastPerFacetMahalanobisCert_eq {d2 m rF k : Nat}
    (qCols : List (List Int))
    (wFacets : List (List (List Int)))
    (hRows gFacets : List (List Int))
    (sMah : Int) (tauList epsList : List Int)
    (epsIsoSq : Int) (z2 : List Int)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwFLen : wFacets.length = m)
    (hwFRows : ∀ w ∈ wFacets, w.length = rF)
    (hwFK : ∀ w ∈ wFacets, ∀ row ∈ w, row.length = k)
    (hhLen : hRows.length = m) (hhK : ∀ row ∈ hRows, row.length = k)
    (hgFLen : gFacets.length = m) (hgFR : ∀ g ∈ gFacets, g.length = rF)
    (htLen : tauList.length = m) (heLen : epsList.length = m)
    (hz2 : z2.length = d2) :
    fastPerFacetMahalanobisCert qCols wFacets hRows gFacets sMah tauList epsList epsIsoSq z2 =
      perFacetMahalanobisCert
        (matOfCols d2 k qCols)
        (matFamilyOfList m rF k wFacets)
        (matOfRows m k hRows)
        (vecFamilyOfList m rF gFacets)
        sMah
        (vecOfList m tauList)
        (vecOfList m epsList)
        epsIsoSq
        (vecOfList d2 z2) := by
  unfold fastPerFacetMahalanobisCert perFacetMahalanobisCert
  rw [withStrictList_eq, dsfProjCols_eq_colMatTransposeVec qCols z2 hqD2 hz2]
  exact fastPerFacetLoop_eq qCols wFacets hRows gFacets sMah tauList epsList epsIsoSq z2
    hqLen hqD2 hwFLen hwFRows hwFK hhLen hhK hgFLen hgFR htLen heLen hz2

/-- **Headline (`fastPerFacetMahalanobisCert_sound`):**
    List form of `per_facet_mahalanobis_polyhedral_sound`, for every `d1 d2 m rF k` and lists of
    the stated lengths. If `0 < sMah`, `fastPerFacetMahalanobisCert ... z2 = true` (a check that
    reads `z2` only), each facet's whitened pair residual is at most its entry of `epsList`, and
    `AlignmentResidualSq ≤ epsIsoSq` (hypotheses about both `z1` and `z2`), then
    `PolyhedralSafe` holds for `Pᵀ z₁`, that is, all `m` facet inequalities hold. -/
theorem fastPerFacetMahalanobisCert_sound {d1 d2 m rF k : Nat}
    (pCols qCols : List (List Int))
    (wFacets : List (List (List Int)))
    (hRows gFacets : List (List Int))
    (sMah : Int) (tauList epsList : List Int)
    (epsIsoSq : Int) (z1 z2 : List Int)
    (hsMah : 0 < sMah)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwFLen : wFacets.length = m)
    (hwFRows : ∀ w ∈ wFacets, w.length = rF)
    (hwFK : ∀ w ∈ wFacets, ∀ row ∈ w, row.length = k)
    (hhLen : hRows.length = m) (hhK : ∀ row ∈ hRows, row.length = k)
    (hgFLen : gFacets.length = m) (hgFR : ∀ g ∈ gFacets, g.length = rF)
    (htLen : tauList.length = m) (heLen : epsList.length = m)
    (hz2 : z2.length = d2)
    (hCert :
      fastPerFacetMahalanobisCert qCols wFacets hRows gFacets sMah tauList epsList epsIsoSq z2 = true)
    (hFacetMah :
      ∀ j : Fin m,
        WhitenedResidualSq
          (matFamilyOfList m rF k wFacets j)
          (matOfCols d1 k pCols)
          (matOfCols d2 k qCols)
          (vecOfList d1 z1)
          (vecOfList d2 z2) ≤ vecOfList m epsList j)
    (hIso :
      AlignmentResidualSq
        (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1) (vecOfList d2 z2) ≤ epsIsoSq) :
    PolyhedralSafe
      (matOfRows m k hRows) (vecOfList m tauList)
      (matVec (transpose (matOfCols d1 k pCols)) (vecOfList d1 z1)) := by
  rw [fastPerFacetMahalanobisCert_eq qCols wFacets hRows gFacets sMah tauList epsList epsIsoSq z2
        hqLen hqD2 hwFLen hwFRows hwFK hhLen hhK hgFLen hgFR htLen heLen hz2] at hCert
  exact per_facet_mahalanobis_polyhedral_sound
    (matOfCols d1 k pCols) (matOfCols d2 k qCols)
    (matFamilyOfList m rF k wFacets)
    (matOfRows m k hRows)
    (vecFamilyOfList m rF gFacets)
    sMah (vecOfList m tauList) (vecOfList m epsList) epsIsoSq
    (vecOfList d1 z1) (vecOfList d2 z2) hsMah hCert hFacetMah hIso

/-- Variable-rank generalization of `fastPerFacetMahalanobisCert_sound` supporting heterogeneous
    per-facet ranks `r_j := (listGetMat wFacets j.val).length` (e.g., mixed rank-`1..2` whiteners). -/
theorem fastPerFacetMahalanobisCert_varRank_sound {d1 d2 m k : Nat}
    (pCols qCols : List (List Int))
    (wFacets : List (List (List Int)))
    (hRows gFacets : List (List Int))
    (sMah : Int) (tauList epsList : List Int)
    (epsIsoSq : Int) (z1 z2 : List Int)
    (hsMah : 0 < sMah)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwFLen : wFacets.length = m)
    (hwFK : ∀ w ∈ wFacets, ∀ row ∈ w, row.length = k)
    (hhLen : hRows.length = m) (hhK : ∀ row ∈ hRows, row.length = k)
    (hgFLen : gFacets.length = m)
    (hgMatch : ∀ j : Fin m, (listGetRow gFacets j.val).length = (listGetMat wFacets j.val).length)
    (htLen : tauList.length = m) (heLen : epsList.length = m)
    (hz2 : z2.length = d2)
    (hCert :
      fastPerFacetMahalanobisCert qCols wFacets hRows gFacets sMah tauList epsList epsIsoSq z2 = true)
    (hFacetMah :
      ∀ j : Fin m,
        WhitenedResidualSq
          (matOfRows (listGetMat wFacets j.val).length k (listGetMat wFacets j.val))
          (matOfCols d1 k pCols)
          (matOfCols d2 k qCols)
          (vecOfList d1 z1)
          (vecOfList d2 z2) ≤ vecOfList m epsList j)
    (hIso :
      AlignmentResidualSq
        (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1) (vecOfList d2 z2) ≤ epsIsoSq) :
    PolyhedralSafe
      (matOfRows m k hRows) (vecOfList m tauList)
      (matVec (transpose (matOfCols d1 k pCols)) (vecOfList d1 z1)) := by
  unfold fastPerFacetMahalanobisCert at hCert
  rw [withStrictList_eq, dsfProjCols_eq_colMatTransposeVec qCols z2 hqD2 hz2] at hCert
  induction m generalizing hRows wFacets gFacets tauList epsList with
  | zero =>
    intro j
    exact absurd j.isLt (Nat.not_lt_zero j.val)
  | succ n ih =>
    cases hRows with
    | nil => nomatch hhLen
    | cons h hs =>
      cases wFacets with
      | nil => nomatch hwFLen
      | cons w ws =>
        cases gFacets with
        | nil => nomatch hgFLen
        | cons g gs =>
          cases tauList with
          | nil => nomatch htLen
          | cons t ts =>
            cases epsList with
            | nil => nomatch heLen
            | cons e es =>
              unfold fastPerFacetLoop at hCert
              dsimp only at hCert
              rw [Bool.and_eq_true] at hCert
              rcases hCert with ⟨hHead, hTail⟩
              intro ⟨idx, isLt⟩
              cases idx with
              | zero =>
                have hg0 : g.length = w.length := hgMatch ⟨0, Nat.zero_lt_succ n⟩
                have hh0 : h.length = k := hhK h (List.Mem.head hs)
                have hw0K : ∀ row ∈ w, row.length = k := hwFK w (List.Mem.head ws)
                exact fastMahalanobisHalfspaceCert_sound
                  pCols qCols w h g sMah t e epsIsoSq z1 z2
                  hsMah hqLen hqD2 rfl hw0K hh0 hg0 hz2 hHead
                  (hFacetMah ⟨0, Nat.zero_lt_succ n⟩) hIso
              | succ idx' =>
                have hTailSafe :=
                  ih ws hs gs ts es
                    (Nat.succ.inj hwFLen)
                    (fun w' hw' => hwFK w' (List.Mem.tail w hw'))
                    (Nat.succ.inj hhLen)
                    (fun r' hr' => hhK r' (List.Mem.tail h hr'))
                    (Nat.succ.inj hgFLen)
                    (fun j => hgMatch ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩)
                    (Nat.succ.inj htLen)
                    (Nat.succ.inj heLen)
                    hTail
                    (fun j => hFacetMah ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩)
                exact hTailSafe ⟨idx', Nat.lt_of_succ_lt_succ isLt⟩

/-! ## Closed Zero-Axiom (`[]`) Separation Examples (`decide`) -/

/-- Imperfect `7 × 6` source Stiefel frame at scale `s = 10` (`ScaledStiefelDefectSq = 1 > 0`). -/
def wideWitnessP : Mat 7 6 :=
  fun i j =>
    if i.val == j.val then 10
    else if i.val == 6 && j.val == 0 then 1
    else 0

/-- Imperfect `8 × 6` target Stiefel frame at scale `s = 10` (`ScaledStiefelDefectSq = 1 > 0`). -/
def wideWitnessQ : Mat 8 6 :=
  fun i j =>
    if i.val == j.val then 10
    else if i.val == 6 && j.val == 1 then 1
    else 0

/-- Overcomplete `m = 8, k = 6` cone spanning all `6` coordinate axes, with coupled off-axis
    facets `6, 7` generating strictly positive `dualDecompResidual` under rank-`1` whiteners. -/
def wideWitnessH : Mat 8 6 :=
  fun j col =>
    if j.val < 6 then
      if col.val == j.val then 10 else 0
    else if j.val == 6 then
      if col.val == 0 then 10 else if col.val == 1 then 1 else 0
    else
      if col.val == 2 then 10 else if col.val == 3 then 1 else 0

def wideWitnessTau : Vec 8 := fun _ => 1050
def wideWitnessZ1 : Vec 7 := fun i => if i.val < 6 then 16 else 0
def wideWitnessZ2 : Vec 8 := fun i => if i.val < 6 then 14 else 0
def wideWitnessZ2Unsafe : Vec 8 :=
  fun i => if i.val == 0 then 5 else if i.val < 6 then 14 else 0

/-- Shared full-rank `r = 6` whitener `10 · I_6` and exact zero-residual dual weights `G = H`. -/
def wideSharedFullW : Mat 6 6 :=
  fun i j => if i.val == j.val then 10 else 0

def wideSharedFullG : Mat 8 6 := wideWitnessH

/-- Shared rank-`1` whitener keeping only coordinate `0` (dilutes facets `1..5, 7` via `r_h`). -/
def wideSharedRank1W : Mat 1 6 :=
  fun _ col => if col.val == 0 then 10 else 0

def wideSharedRank1G : Mat 8 1 :=
  fun j _ => if j.val == 0 || j.val == 6 then 10 else 0

/-- Per-facet rank-`1` whiteners aligned with each facet's principal coordinate. -/
def wideWfacets : Fin 8 → Mat 1 6 :=
  fun j _ col =>
    if j.val < 6 then
      if col.val == j.val then 10 else 0
    else if j.val == 6 then
      if col.val == 0 then 10 else 0
    else
      if col.val == 2 then 10 else 0

def wideGfacets : Fin 8 → Vec 1 := fun _ _ => 10
def wideEpsFacetMahSq : Vec 8 := fun _ => 40000

/-- **Headline (`wide_cone_full_rank_dilution_refuted_by_per_facet`):**
    One hand-built closed example, checked by `decide` with zero axioms (`[]`), on an
    `m = 8, k = 6` cone (`d₁ = 7, d₂ = 8`) with positive Stiefel defects and non-zero
    `dualDecompResidual`:
    - the isotropic `polyhedralCert` returns `false`,
    - `mahalanobisPolyhedralCert` with one shared full-rank (`r = 6`) matrix returns `false`,
    - `mahalanobisPolyhedralCert` with one shared rank-`1` matrix returns `false`,
    - `perFacetMahalanobisCert` with rank-`1` matrices returns `true` on `wideWitnessZ2` and
      `false` on `wideWitnessZ2Unsafe`, and all `8` facet inequalities hold for `Pᵀ z₁`.
    The example shows that the checks can disagree on one input; it is not a general
    comparison. -/
theorem wide_cone_full_rank_dilution_refuted_by_per_facet :
    0 < ScaledStiefelDefectSq 10 wideWitnessP ∧
    0 < ScaledStiefelDefectSq 10 wideWitnessQ ∧
    0 < normSq (dualDecompResidual 10 (wideWfacets ⟨6, by decide⟩)
          (wideWitnessH ⟨6, by decide⟩) (wideGfacets ⟨6, by decide⟩)) ∧
    AlignmentResidualSq wideWitnessP wideWitnessQ wideWitnessZ1 wideWitnessZ2 ≤ 2400 ∧
    WhitenedResidualSq wideSharedFullW wideWitnessP wideWitnessQ wideWitnessZ1 wideWitnessZ2 ≤ 240000 ∧
    WhitenedResidualSq wideSharedRank1W wideWitnessP wideWitnessQ wideWitnessZ1 wideWitnessZ2 ≤ 40000 ∧
    finAll 8 (fun j =>
      decide (WhitenedResidualSq (wideWfacets j) wideWitnessP wideWitnessQ
                wideWitnessZ1 wideWitnessZ2 ≤ wideEpsFacetMahSq j)) = true ∧
    polyhedralCert wideWitnessQ wideWitnessH wideWitnessTau 2400 wideWitnessZ2 = false ∧
    mahalanobisPolyhedralCert
      wideWitnessQ wideSharedFullW wideWitnessH wideSharedFullG
      10 wideWitnessTau 240000 2400 wideWitnessZ2 = false ∧
    mahalanobisPolyhedralCert
      wideWitnessQ wideSharedRank1W wideWitnessH wideSharedRank1G
      10 wideWitnessTau 40000 2400 wideWitnessZ2 = false ∧
    perFacetMahalanobisCert
      wideWitnessQ wideWfacets wideWitnessH wideGfacets
      10 wideWitnessTau wideEpsFacetMahSq 2400 wideWitnessZ2 = true ∧
    perFacetMahalanobisCert
      wideWitnessQ wideWfacets wideWitnessH wideGfacets
      10 wideWitnessTau wideEpsFacetMahSq 2400 wideWitnessZ2Unsafe = false ∧
    finAll 8 (fun j =>
      decide (wideWitnessTau j ≤
        (matVec wideWitnessH (matVec (transpose wideWitnessP) wideWitnessZ1)) j)) = true := by
  decide

/-- Concrete `d₂ = 4, k = 2` Dual-Shift Firewall witness definitions (`s = 1, q = 4, τ = 16`). -/
def dfwWitnessQ : Mat 4 2 :=
  fun i j => if i.val == j.val then 1 else 0

def dfwWitnessW : Mat 1 2 :=
  fun _ j => if j.val == 0 then 2 else 0

def dfwWitnessWspan : Mat 2 2 :=
  fun i j => if i.val == 0 && j.val == 0 then 1 else if i.val == 1 && j.val == 1 then 2 else 0

def dfwWitnessMuSpan : Vec 2 :=
  fun j => if j.val == 0 then 18 else -3

def dfwWitnessH : Vec 2 :=
  fun j => if j.val == 0 then 2 else 0

def dfwWitnessG : Vec 1 := fun _ => 2

def dfwExpectedCleanCode : Vec 2 :=
  fun j => if j.val == 0 then 4 else -1

def dfwExpectedFalseV03Code : Vec 2 :=
  fun j => if j.val == 0 then 4 else 4

def dfwZ2Clean : Vec 4 :=
  fun i => if i.val == 0 then 18 else if i.val == 1 then -3 else 0

def dfwDeltaInSpan : Vec 2 :=
  fun j => if j.val == 0 then 0 else 20

def dfwZ2InSpanOOD : Vec 4 :=
  vecAdd dfwZ2Clean (matVec dfwWitnessQ dfwDeltaInSpan)

def dfwZ2Abstain : Vec 4 :=
  fun i => if i.val == 0 then 15 else if i.val == 1 then -3 else 0

def dfwZ2NullReject : Vec 4 :=
  fun i => if i.val == 0 then 18 else if i.val == 1 then 17 else if i.val == 2 then 3 else -4

/-- **Headline (`dual_firewall_four_regime_witness`):**
    Closed zero-axiom (`[]`) `decide` example in which four target vectors produce the four
    `DualFirewallDecision` outcomes (`PassQuantized`, `AbstainMargin`, `RejectNullAnomaly`,
    `RejectInSpanShift`). The vector `dfwZ2InSpanOOD` has the same `NullResidualSq` as the clean
    vector and `InSpanShiftSq > 25`: the three-outcome `evaluateFirewall` of
    `Platonic.QuantizedFirewall` returns `PassQuantized` on it, and `evaluateDualFirewall`
    returns `RejectInSpanShift`. The vector `dfwZ2NullReject` exceeds both the residual bound
    and the in-span bound and is reported as `RejectNullAnomaly`. -/
theorem dual_firewall_four_regime_witness :
    dualFirewallDecisionEqBool
      (evaluateDualFirewall dfwWitnessQ dfwWitnessW dfwWitnessWspan
        dfwWitnessMuSpan dfwWitnessH dfwWitnessG
        1 2 1 4 16 4 100 10 25 dfwZ2Clean)
      (DualFirewallDecision.PassQuantized dfwExpectedCleanCode) = true ∧
    NullResidualSq 1 dfwWitnessQ dfwZ2InSpanOOD = NullResidualSq 1 dfwWitnessQ dfwZ2Clean ∧
    25 < InSpanShiftSq dfwWitnessWspan dfwWitnessMuSpan 1 dfwWitnessQ dfwZ2InSpanOOD ∧
    firewallDecisionEqBool
      (evaluateFirewall dfwWitnessQ dfwWitnessH 1 4 16 4 10 dfwZ2InSpanOOD)
      (Platonic.QuantizedFirewall.FirewallDecision.PassQuantized dfwExpectedFalseV03Code) = true ∧
    dualFirewallDecisionEqBool
      (evaluateDualFirewall dfwWitnessQ dfwWitnessW dfwWitnessWspan
        dfwWitnessMuSpan dfwWitnessH dfwWitnessG
        1 2 1 4 16 4 100 10 25 dfwZ2InSpanOOD)
      DualFirewallDecision.RejectInSpanShift = true ∧
    dualFirewallDecisionEqBool
      (evaluateDualFirewall dfwWitnessQ dfwWitnessW dfwWitnessWspan
        dfwWitnessMuSpan dfwWitnessH dfwWitnessG
        1 2 1 4 16 4 100 10 25 dfwZ2Abstain)
      DualFirewallDecision.AbstainMargin = true ∧
    25 < InSpanShiftSq dfwWitnessWspan dfwWitnessMuSpan 1 dfwWitnessQ dfwZ2NullReject ∧
    10 < NullResidualSq 1 dfwWitnessQ dfwZ2NullReject ∧
    dualFirewallDecisionEqBool
      (evaluateDualFirewall dfwWitnessQ dfwWitnessW dfwWitnessWspan
        dfwWitnessMuSpan dfwWitnessH dfwWitnessG
        1 2 1 4 16 4 100 10 25 dfwZ2NullReject)
      DualFirewallDecision.RejectNullAnomaly = true := by
  decide

/-- Closed zero-axiom (`[]`) `decide` smoke witness exercising `fastEvaluateDualFirewall`,
    `fastInSpanShiftSq`, `fastMahalanobisPolyhedralCert`, and `fastPerFacetMahalanobisCert`. -/
theorem fast_dual_firewall_reflection_witness :
    fastDualFirewallDecisionEqBool
      (fastEvaluateDualFirewall
        [[1, 0, 0, 0], [0, 1, 0, 0]] [[2, 0]] [[1, 0], [0, 2]]
        [18, -3] [2, 0] [2] 1 2 1 4 16 4 100 10 25 [18, -3, 0, 0])
      (FastDualFirewallDecision.PassQuantized [4, -1]) = true ∧
    fastDualFirewallDecisionEqBool
      (fastEvaluateDualFirewall
        [[1, 0, 0, 0], [0, 1, 0, 0]] [[2, 0]] [[1, 0], [0, 2]]
        [18, -3] [2, 0] [2] 1 2 1 4 16 4 100 10 25 [18, 17, 0, 0])
      FastDualFirewallDecision.RejectInSpanShift = true ∧
    fastDualFirewallDecisionEqBool
      (fastEvaluateDualFirewall
        [[1, 0, 0, 0], [0, 1, 0, 0]] [[2, 0]] [[1, 0], [0, 2]]
        [18, -3] [2, 0] [2] 1 2 1 4 16 4 100 10 25 [15, -3, 0, 0])
      FastDualFirewallDecision.AbstainMargin = true ∧
    fastDualFirewallDecisionEqBool
      (fastEvaluateDualFirewall
        [[1, 0, 0, 0], [0, 1, 0, 0]] [[2, 0]] [[1, 0], [0, 2]]
        [18, -3] [2, 0] [2] 1 2 1 4 16 4 100 10 25 [18, 17, 3, -4])
      FastDualFirewallDecision.RejectNullAnomaly = true ∧
    fastMahalanobisPolyhedralCert
      [[10, 0, 0], [0, 10, 0]] [[10, 0], [0, 10]] [[10, 0], [0, 10]] [[10, 0], [0, 10]]
      10 [1050, 1050] 240000 800 [14, 14, 0] = false ∧
    fastPerFacetMahalanobisCert
      [[10, 0, 0], [0, 10, 0]] [[[10, 0]], [[0, 10]]] [[10, 0], [0, 10]] [[10], [10]]
      10 [1050, 1050] [40000, 40000] 800 [14, 14, 0] = true := by
  decide

end Platonic.DualShiftFirewall

namespace Platonic.FastEval

/-- Shared-whitener `m`-facet Mahalanobis polyhedral certificate exposed in `Platonic.FastEval`
    (`[]` axioms; definitionally identical to `Platonic.DualShiftFirewall.fastMahalanobisPolyhedralCert`). -/
abbrev fastMahalanobisPolyhedralCert :=
  Platonic.DualShiftFirewall.fastMahalanobisPolyhedralCert

/-- Exact reflection of `Platonic.FastEval.fastMahalanobisPolyhedralCert` onto canonical
    `mahalanobisPolyhedralCert`. -/
abbrev fastMahalanobisPolyhedralCert_eq :=
  @Platonic.DualShiftFirewall.fastMahalanobisPolyhedralCert_eq

/-- Reflected soundness of `Platonic.FastEval.fastMahalanobisPolyhedralCert`. -/
abbrev fastMahalanobisPolyhedralCert_sound :=
  @Platonic.DualShiftFirewall.fastMahalanobisPolyhedralCert_sound

export Platonic.DualShiftFirewall
  (fastDualShiftFirewall fastDualFirewallDimsOk
   fast_dual_shift_firewall_pass_postcondition_sound fast_dual_shift_firewall_pass_sound)

end Platonic.FastEval

namespace Platonic
export Platonic.DualShiftFirewall
  (DualFirewallDecision dualFirewallDecisionEqBool dualFirewallDecisionEqBool_eq_true_iff
   InSpanShiftSq inSpanShiftSq_nonneg
   stiefel_gram_of_defect_zero in_span_shift_invisible_to_null_residual
   in_span_shift_invisible_of_zero_defect
   evaluateDualFirewall evaluateDualFirewall_sound
   perFacetMahalanobisCert per_facet_mahalanobis_polyhedral_sound
   FastDualFirewallDecision fastDualFirewallDecisionEqBool
   fastDualFirewallDecisionEqBool_eq_true_iff dualFirewallDecisionOfFast
   listGetMat matFamilyOfList vecFamilyOfList
   fastInSpanShiftSq fastInSpanShiftSq_eq
   fastEvaluateDualFirewall fastDualShiftFirewall fastEvaluateDualFirewall_eq
   fastEvaluateDualFirewall_sound fastEvaluateDualFirewall_fast_sound
   fastDualFirewallDimsOk fast_dual_shift_firewall_pass_postcondition_sound
   fast_dual_shift_firewall_pass_sound
   fastMahalanobisFacetGivenU2 fastMahalanobisPolyhedralCert
   fastMahalanobisPolyhedralCert_eq fastMahalanobisPolyhedralCert_sound
   fastPerFacetMahalanobisCert fastPerFacetMahalanobisCert_eq
   fastPerFacetMahalanobisCert_sound fastPerFacetMahalanobisCert_varRank_sound
   wide_cone_full_rank_dilution_refuted_by_per_facet
   dual_firewall_four_regime_witness fast_dual_firewall_reflection_witness)
end Platonic
