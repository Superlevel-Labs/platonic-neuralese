import Platonic.Types
import Platonic.LinAlg
import Platonic.StiefelCert
import Platonic.Bisimulation
import Platonic.NullSpaceStego
import Platonic.PolyhedralCert
import Platonic.QuantizedFirewall
import Platonic.MahalanobisCert
import Platonic.DualShiftFirewall
import Platonic.MultiSlotBus
import Platonic.FastEval

/-!
# 2-Tier Hybrid Latent-to-Text Fallback Protocol (`Platonic.HybridProtocol`)

Formalizes a 2-tier **Hybrid Latent-to-Text Bus** over `L`-slot shared-subspace packets using
`Init` only with strictly zero `Classical.choice` and no dependency on
`Platonic.OnlineConformal`:

1. **Conditional routing soundness (`HybridRoute`, `evaluateHybridBus`,
   `hybrid_protocol_conditional_envelope_safety`):**
   Each slot is evaluated by the 4-regime `evaluateDualFirewall`. If all `L` slots pass, the
   result is `HybridRoute.FastLatent packet`; otherwise evaluation stops at a non-passing slot
   `haltedSlot < L` and the result is `HybridRoute.FallbackText fallbackTokens haltedSlot`. The
   theorem assumes that on every passing slot the whitened and isotropic pair residual bounds
   hold (`hAlignOnPass`) and that the fallback payload satisfies a caller-supplied predicate
   `FallbackSafe`. Under these assumptions the route satisfies `HybridRouteSafe`, which on
   `FastLatent` includes `tau slot ≤ ⟨H slot, Pᵀ (Z₁ slot)⟩`.
2. **Route invariance (`hybrid_bus_invariant_under_gate_preserving_perturbation`):**
   If each slot is perturbed by a multiple of a vector in `ker(Qᵀ)` plus a vector whose
   projection stays within the cell margin, and if the residual test and the in-span test each
   come out the same for the perturbed and the unperturbed slot (hypotheses `hNullEnv`,
   `hSpanEnv`), then `evaluateHybridBus` returns the same route.
3. **Byte arithmetic (`hybrid_byte_budget_strict_saving`,
   `hybrid_stream_byte_budget_strict_saving`):**
   `hybridBytes nQueries nFast bLatent bText < pureTextBytes nQueries bText`, with difference
   `nFast * (bText - bLatent)`, whenever `0 < nFast` and `bLatent < bText`. Both inequalities
   are hypotheses; the byte costs are parameters, not measurements.
4. **`List` evaluator and reflection (`FastHybridRoute`, `fastEvaluateHybridBus`,
   `fastEvaluateHybridBus_eq`, `fastEvaluateHybridBus_sound`):**
   computes `u₂ = Qᵀ z₂` once per slot and reuses it for the residual, in-span and quantized
   margin tests, written so that closed instances can be checked by `decide`.
-/

namespace Platonic.HybridProtocol

open Platonic
open Platonic.StiefelCert
open Platonic.Bisimulation
open Platonic.NullSpaceStego
open Platonic.PolyhedralCert
open Platonic.QuantizedFirewall
open Platonic.MahalanobisCert
open Platonic.DualShiftFirewall
open Platonic.MultiSlotBus
open Platonic.FastEval

/-! ## 1. Canonical 2-Tier Hybrid Route Types, Byte Accounting, & Safety Predicate -/

/-- 2-tier routing outcome for an `L`-slot cross-model communication step:
    - `FastLatent packet`: all `L` slots pass the 4-regime Dual-Shift Firewall and transmit the
      compact quantized packet `packet : LatentPacket L k`.
    - `FallbackText tokens haltedSlot`: fallback onto a discrete natural-language / token
      payload `tokens : Vec dTok`, recording the 0-indexed `haltedSlot < L` that triggered fallback. -/
inductive HybridRoute (L k dTok : Nat) where
  | FastLatent (packet : LatentPacket L k)
  | FallbackText (tokens : Vec dTok) (haltedSlot : Nat)
  deriving DecidableEq, Repr

/-- Zero-axiom (`[]`) structural boolean equality on `HybridRoute L k dTok`. -/
def hybridRouteEqBool {L k dTok : Nat} (r1 r2 : HybridRoute L k dTok) : Bool :=
  match r1 with
  | .FastLatent p1 =>
    match r2 with
    | .FastLatent p2 => packetEqBool p1 p2
    | .FallbackText _ _ => false
  | .FallbackText t1 s1 =>
    match r2 with
    | .FastLatent _ => false
    | .FallbackText t2 s2 => vecEqBool t1 t2 && decide (s1 = s2)

/-- Predicate testing whether a `HybridRoute` took the fast quantized latent tier. -/
def isFastLatent {L k dTok : Nat} (route : HybridRoute L k dTok) : Bool :=
  match route with
  | .FastLatent _ => true
  | .FallbackText _ _ => false

/-- Per-query wire byte cost of a `HybridRoute` (`bLatent` bytes for `FastLatent`, `bText` bytes
    for `FallbackText`). -/
def routeByteCost {L k dTok : Nat} (bLatent bText : Int) (route : HybridRoute L k dTok) : Int :=
  match route with
  | .FastLatent _ => bLatent
  | .FallbackText _ _ => bText

/-- Total byte cost across `nQueries` queries when `nFast` queries route via `FastLatent` at
    `bLatent` bytes and the remaining `nQueries - nFast` queries route via `FallbackText` at
    `bText` bytes. -/
def hybridBytes (nQueries nFast bLatent bText : Int) : Int :=
  nFast * bLatent + (nQueries - nFast) * bText

/-- Total byte cost across `nQueries` queries under pure-text communication at `bText` bytes/query. -/
def pureTextBytes (nQueries bText : Int) : Int :=
  nQueries * bText

/-- Counts how many queries in an `N`-query batch `routes : Fin N → HybridRoute L k dTok` take the
    `FastLatent` tier. -/
def countFastLatent {N L k dTok : Nat} (routes : Fin N → HybridRoute L k dTok) : Int :=
  finSum N (fun i => if isFastLatent (routes i) then 1 else 0)

/-- Exact summed wire byte cost across an `N`-query batch `routes : Fin N → HybridRoute L k dTok`. -/
def streamHybridBytes {N L k dTok : Nat}
    (bLatent bText : Int) (routes : Fin N → HybridRoute L k dTok) : Int :=
  finSum N (fun i => routeByteCost bLatent bText (routes i))

/-- Predicate on a 2-tier `HybridRoute`, used as the conclusion of the soundness theorems:
    - On `FastLatent packet`: for every slot `slot : Fin L`, `NullResidualSq ≤ epsNullSq`,
      `InSpanShiftSq ≤ epsSpanSq`,
      `packet slot = quantizeVec q (projectSubspace Q (Z2 slot))`,
      `tau slot ≤ ⟨H slot, q · packet slot⟩`, and `tau slot ≤ ⟨H slot, Pᵀ (Z1 slot)⟩`.
    - On `FallbackText tokens haltedSlot`: `haltedSlot < L` and `FallbackSafe tokens`, where
      `FallbackSafe` is an arbitrary predicate supplied by the caller. -/
def HybridRouteSafe {L d1 d2 rSpan k dTok : Nat}
    (P : Mat d1 k) (Q : Mat d2 k) (Wspan : Mat rSpan k)
    (muSpan : Vec k) (H : Mat L k)
    (s sSpan q : Int) (tau : Vec L)
    (epsNullSq epsSpanSq : Int)
    (Z1 : Fin L → Vec d1) (Z2 : Fin L → Vec d2)
    (FallbackSafe : Vec dTok → Prop)
    (route : HybridRoute L k dTok) : Prop :=
  match route with
  | .FastLatent packet =>
    ∀ slot : Fin L,
      NullResidualSq s Q (Z2 slot) ≤ epsNullSq ∧
      InSpanShiftSq Wspan muSpan sSpan Q (Z2 slot) ≤ epsSpanSq ∧
      packet slot = quantizeVec q (projectSubspace Q (Z2 slot)) ∧
      tau slot ≤ dot (H slot) (vecScale q (packet slot)) ∧
      tau slot ≤ dot (H slot) (matVec (transpose P) (Z1 slot))
  | .FallbackText tokens haltedSlot =>
    haltedSlot < L ∧ FallbackSafe tokens

/-! ## 2. Canonical Multi-Slot Hybrid Bus Evaluator (`collectAxioms == []`) -/

private def consSlotHyb {L k : Nat} (head : Vec k) (tail : LatentPacket L k) :
    LatentPacket (L + 1) k :=
  fun s =>
    if _ : s.val = 0 then head
    else tail ⟨s.val - 1, by omega⟩

private def evalHybridSlotsCanonAux {d2 r rSpan k dTok : Nat} :
    (rem : Nat) →
    Mat d2 k → Mat r k → Mat rSpan k → Vec k →
    Mat rem k → Mat rem r →
    Int → Int → Int → Int → Vec rem →
    Int → Int → Int → Int →
    (Fin rem → Vec d2) → Vec dTok → Nat → HybridRoute rem k dTok
  | 0, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ =>
    HybridRoute.FastLatent (fun s => absurd s.isLt (Nat.not_lt_zero s.val))
  | n + 1, Q, W, Wspan, muSpan, H, G, s, sMah, sSpan, q, tau,
      epsMahSq, epsIsoSq, epsNullSq, epsSpanSq, Z2, fallbackTokens, baseIdx =>
    let s0 : Fin (n + 1) := ⟨0, Nat.zero_lt_succ n⟩
    match evaluateDualFirewall Q W Wspan muSpan (H s0) (G s0)
            s sMah sSpan q (tau s0) epsMahSq epsIsoSq epsNullSq epsSpanSq (Z2 s0) with
    | .PassQuantized code0 =>
      let Htail : Mat n k := fun slot => H ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩
      let Gtail : Mat n r := fun slot => G ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩
      let tauTail : Vec n := fun slot => tau ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩
      let Z2tail : Fin n → Vec d2 := fun slot => Z2 ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩
      match evalHybridSlotsCanonAux n Q W Wspan muSpan Htail Gtail
              s sMah sSpan q tauTail epsMahSq epsIsoSq epsNullSq epsSpanSq
              Z2tail fallbackTokens (baseIdx + 1) with
      | .FastLatent tailPkt => HybridRoute.FastLatent (consSlotHyb code0 tailPkt)
      | .FallbackText toks haltedIdx => HybridRoute.FallbackText toks haltedIdx
    | .AbstainMargin =>
      HybridRoute.FallbackText fallbackTokens baseIdx
    | .RejectNullAnomaly =>
      HybridRoute.FallbackText fallbackTokens baseIdx
    | .RejectInSpanShift =>
      HybridRoute.FallbackText fallbackTokens baseIdx

/-- Canonical 2-tier Hybrid Latent-to-Text Bus evaluator over `L` target slots `Z2 : Fin L → Vec d2`:
    returns `HybridRoute.FastLatent packet` iff all `L` slots pass `evaluateDualFirewall`, and
    otherwise halts fail-safe at the first non-passing slot with `HybridRoute.FallbackText`. -/
def evaluateHybridBus {L d2 r rSpan k dTok : Nat}
    (Q : Mat d2 k) (W : Mat r k) (Wspan : Mat rSpan k)
    (muSpan : Vec k) (H : Mat L k) (G : Mat L r)
    (s sMah sSpan q : Int) (tau : Vec L)
    (epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (Z2 : Fin L → Vec d2) (fallbackTokens : Vec dTok) : HybridRoute L k dTok :=
  evalHybridSlotsCanonAux L Q W Wspan muSpan H G
    s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq Z2 fallbackTokens 0

/-! ## 3. Constructive Structural Equality & Soundness Theorems (`0` `Classical.choice`) -/

private theorem packetEqBool_eq_true_iff_local {L k : Nat} :
    ∀ (p1 p2 : LatentPacket L k), packetEqBool p1 p2 = true ↔ p1 = p2 := by
  induction L with
  | zero =>
    intro p1 p2
    refine ⟨?_, ?_⟩
    · intro _
      funext s
      exact absurd s.isLt (Nat.not_lt_zero s.val)
    · intro _
      rfl
  | succ n ih =>
    intro p1 p2
    simp only [packetEqBool, Bool.and_eq_true]
    let s0 : Fin (n + 1) := ⟨0, Nat.zero_lt_succ n⟩
    let t1 : LatentPacket n k := fun s => p1 ⟨s.val + 1, Nat.succ_lt_succ s.isLt⟩
    let t2 : LatentPacket n k := fun s => p2 ⟨s.val + 1, Nat.succ_lt_succ s.isLt⟩
    refine ⟨?_, ?_⟩
    · intro h
      rcases h with ⟨h0, htail⟩
      have hHead : p1 s0 = p2 s0 := (vecEqBool_eq_true_iff _ _).mp h0
      have hRest : t1 = t2 := (ih t1 t2).mp htail
      funext ⟨idx, isLt⟩
      cases idx with
      | zero => exact hHead
      | succ j => exact congrFun hRest ⟨j, Nat.lt_of_succ_lt_succ isLt⟩
    · intro h
      subst h
      exact ⟨(vecEqBool_eq_true_iff _ _).mpr rfl, (ih t1 t1).mpr rfl⟩

/-- Equivalence between `hybridRouteEqBool` and propositional equality. -/
theorem hybridRouteEqBool_eq_true_iff {L k dTok : Nat}
    (r1 r2 : HybridRoute L k dTok) :
    hybridRouteEqBool r1 r2 = true ↔ r1 = r2 := by
  cases r1 <;> cases r2
  · simp only [hybridRouteEqBool]
    refine ⟨?_, ?_⟩
    · intro h
      exact congrArg HybridRoute.FastLatent ((packetEqBool_eq_true_iff_local _ _).mp h)
    · intro h
      injection h with hp
      exact (packetEqBool_eq_true_iff_local _ _).mpr hp
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · simp only [hybridRouteEqBool, Bool.and_eq_true, decide_eq_true_eq]
    refine ⟨?_, ?_⟩
    · intro h
      rcases h with ⟨ht, hs⟩
      rw [(vecEqBool_eq_true_iff _ _).mp ht, hs]
    · intro h
      injection h with ht hs
      exact ⟨(vecEqBool_eq_true_iff _ _).mpr ht, hs⟩

private theorem ite_pos_hyb {α : Type} {c : Prop} [inst : Decidable c] {t e : α} (hc : c) :
    (if c then t else e) = t := by
  cases inst with
  | isTrue _ => rfl
  | isFalse hn => exact absurd hc hn

private theorem ite_neg_hyb {α : Type} {c : Prop} [inst : Decidable c] {t e : α} (hnc : ¬ c) :
    (if c then t else e) = e := by
  cases inst with
  | isTrue hc => exact absurd hc hnc
  | isFalse _ => rfl

private theorem l1Norm_nonneg_hyb {k : Nat} (h : Vec k) : 0 ≤ l1Norm h := by
  unfold Platonic.l1Norm Platonic.Bisimulation.l1Norm
  induction k with
  | zero =>
    unfold finSum
    omega
  | succ n ih =>
    simp only [finSum]
    have h0 : 0 ≤ Platonic.Bisimulation.intAbs (h ⟨0, Nat.zero_lt_succ n⟩) := by
      unfold Platonic.Bisimulation.intAbs
      split <;> omega
    have htail :
        0 ≤ finSum n (fun i => Platonic.Bisimulation.intAbs (h ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)) :=
      ih (fun i => h ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
    omega

private theorem evaluateDualFirewall_pass_code_margin {d2 r rSpan k : Nat}
    (Q : Mat d2 k) (W : Mat r k) (Wspan : Mat rSpan k)
    (muSpan : Vec k) (h : Vec k) (g : Vec r)
    (s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z2 : Vec d2) (code : Vec k)
    (hEval :
      evaluateDualFirewall Q W Wspan muSpan h g
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2 =
        DualFirewallDecision.PassQuantized code) :
    tau ≤ dot h (vecScale q code) := by
  unfold evaluateDualFirewall at hEval
  split at hEval
  · nomatch hEval
  · split at hEval
    · nomatch hEval
    · dsimp only at hEval
      split at hEval
      · next hGate =>
        rcases hGate with ⟨hq, hmEff, _⟩
        injection hEval with hCodeEq
        rw [← hCodeEq]
        have hl1 : 0 ≤ l1Norm h := l1Norm_nonneg_hyb h
        have hq_nn : 0 ≤ q := by omega
        have hSlack : 0 ≤ q * l1Norm h := Int.mul_nonneg hq_nn hl1
        omega
      · nomatch hEval

private theorem evalHybridSlotsCanonAux_spec {d1 d2 r rSpan k dTok : Nat} :
    ∀ (rem : Nat)
      (P : Mat d1 k) (Q : Mat d2 k) (W : Mat r k) (Wspan : Mat rSpan k)
      (muSpan : Vec k) (H : Mat rem k) (G : Mat rem r)
      (s sMah sSpan q : Int) (tau : Vec rem)
      (epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
      (Z1 : Fin rem → Vec d1) (Z2 : Fin rem → Vec d2)
      (fallbackTokens : Vec dTok) (baseIdx : Nat)
      (FallbackSafe : Vec dTok → Prop),
      0 < sMah →
      FallbackSafe fallbackTokens →
      (∀ (slot : Fin rem) (code : Vec k),
        evaluateDualFirewall Q W Wspan muSpan (H slot) (G slot)
          s sMah sSpan q (tau slot) epsMahSq epsIsoSq epsNullSq epsSpanSq (Z2 slot) =
          DualFirewallDecision.PassQuantized code →
        WhitenedResidualSq W P Q (Z1 slot) (Z2 slot) ≤ epsMahSq ∧
        AlignmentResidualSq P Q (Z1 slot) (Z2 slot) ≤ epsIsoSq) →
      match evalHybridSlotsCanonAux rem Q W Wspan muSpan H G
              s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq
              Z2 fallbackTokens baseIdx with
      | .FastLatent packet =>
        ∀ slot : Fin rem,
          NullResidualSq s Q (Z2 slot) ≤ epsNullSq ∧
          InSpanShiftSq Wspan muSpan sSpan Q (Z2 slot) ≤ epsSpanSq ∧
          packet slot = quantizeVec q (projectSubspace Q (Z2 slot)) ∧
          tau slot ≤ dot (H slot) (vecScale q (packet slot)) ∧
          tau slot ≤ dot (H slot) (matVec (transpose P) (Z1 slot))
      | .FallbackText tokens haltedSlot =>
        tokens = fallbackTokens ∧
        baseIdx ≤ haltedSlot ∧
        haltedSlot < baseIdx + rem ∧
        FallbackSafe tokens ∧
        ∃ relSlot : Fin rem,
          haltedSlot = baseIdx + relSlot.val ∧
          ∀ code : Vec k,
            evaluateDualFirewall Q W Wspan muSpan (H relSlot) (G relSlot)
              s sMah sSpan q (tau relSlot) epsMahSq epsIsoSq epsNullSq epsSpanSq (Z2 relSlot) ≠
              DualFirewallDecision.PassQuantized code
  | 0, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hFB, _ => by
    dsimp only [evalHybridSlotsCanonAux]
    intro slot
    exact absurd slot.isLt (Nat.not_lt_zero slot.val)
  | n + 1, P, Q, W, Wspan, muSpan, H, G, s, sMah, sSpan, q, tau,
      epsMahSq, epsIsoSq, epsNullSq, epsSpanSq, Z1, Z2, fallbackTokens, baseIdx,
      FallbackSafe, hsMah, hFB, hAlign => by
    unfold evalHybridSlotsCanonAux
    let s0 : Fin (n + 1) := ⟨0, Nat.zero_lt_succ n⟩
    dsimp only
    cases hSlot0 :
        evaluateDualFirewall Q W Wspan muSpan (H s0) (G s0)
          s sMah sSpan q (tau s0) epsMahSq epsIsoSq epsNullSq epsSpanSq (Z2 s0) with
    | PassQuantized code0 =>
      dsimp only
      rcases hAlign s0 code0 hSlot0 with ⟨hMah0, hIso0⟩
      rcases evaluateDualFirewall_sound P Q W Wspan muSpan (H s0) (G s0)
          s sMah sSpan q (tau s0) epsMahSq epsIsoSq epsNullSq epsSpanSq
          (Z1 s0) (Z2 s0) code0 hsMah hSlot0 hMah0 hIso0 with
        ⟨hNull0, hSpan0, hCode0, hSrc0⟩
      have hRec0 : tau s0 ≤ dot (H s0) (vecScale q code0) :=
        evaluateDualFirewall_pass_code_margin Q W Wspan muSpan (H s0) (G s0)
          s sMah sSpan q (tau s0) epsMahSq epsIsoSq epsNullSq epsSpanSq
          (Z2 s0) code0 hSlot0
      let Htail : Mat n _ := fun slot => H ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩
      let Gtail : Mat n _ := fun slot => G ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩
      let tauTail : Vec n := fun slot => tau ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩
      let Z1tail : Fin n → Vec _ := fun slot => Z1 ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩
      let Z2tail : Fin n → Vec _ := fun slot => Z2 ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩
      have hTailSpec :=
        evalHybridSlotsCanonAux_spec n P Q W Wspan muSpan Htail Gtail
          s sMah sSpan q tauTail epsMahSq epsIsoSq epsNullSq epsSpanSq
          Z1tail Z2tail fallbackTokens (baseIdx + 1) FallbackSafe hsMah hFB
          (fun slot code hPass =>
            hAlign ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩ code hPass)
      cases hTailOut :
          evalHybridSlotsCanonAux n Q W Wspan muSpan Htail Gtail
            s sMah sSpan q tauTail epsMahSq epsIsoSq epsNullSq epsSpanSq
            Z2tail fallbackTokens (baseIdx + 1) with
      | FastLatent tailPkt =>
        rw [hTailOut] at hTailSpec
        dsimp only at hTailSpec ⊢
        intro ⟨idx, isLt⟩
        cases idx with
        | zero =>
          exact ⟨hNull0, hSpan0, hCode0, hRec0, hSrc0⟩
        | succ j =>
          have hSub := hTailSpec ⟨j, Nat.lt_of_succ_lt_succ isLt⟩
          exact hSub
      | FallbackText toks haltedIdx =>
        rw [hTailOut] at hTailSpec
        dsimp only at hTailSpec ⊢
        rcases hTailSpec with ⟨hTokEq, hLo, hHi, hSafeTok, ⟨rel, hRelEq, hRelFail⟩⟩
        refine ⟨hTokEq, ?_, ?_, hSafeTok, ?_⟩
        · omega
        · omega
        · refine ⟨⟨rel.val + 1, Nat.succ_lt_succ rel.isLt⟩, ?_, hRelFail⟩
          dsimp only
          omega
    | AbstainMargin =>
      dsimp only
      refine ⟨rfl, Nat.le_refl baseIdx, ?_, hFB, ⟨s0, ?_, ?_⟩⟩
      · omega
      · exact (Nat.add_zero baseIdx).symm
      · intro code hPass
        rw [hSlot0] at hPass
        nomatch hPass
    | RejectNullAnomaly =>
      dsimp only
      refine ⟨rfl, Nat.le_refl baseIdx, ?_, hFB, ⟨s0, ?_, ?_⟩⟩
      · omega
      · exact (Nat.add_zero baseIdx).symm
      · intro code hPass
        rw [hSlot0] at hPass
        nomatch hPass
    | RejectInSpanShift =>
      dsimp only
      refine ⟨rfl, Nat.le_refl baseIdx, ?_, hFB, ⟨s0, ?_, ?_⟩⟩
      · omega
      · exact (Nat.add_zero baseIdx).symm
      · intro code hPass
        rw [hSlot0] at hPass
        nomatch hPass

/-- **Headline (`hybrid_protocol_conditional_envelope_safety`):**
    Hypotheses: `0 < sMah`; the fallback payload satisfies the caller-supplied predicate
    (`FallbackSafe fallbackTokens`); and for every slot on which `evaluateDualFirewall` returns
    `PassQuantized`, the pair residual bounds `WhitenedResidualSq ≤ epsMahSq` and
    `AlignmentResidualSq ≤ epsIsoSq` hold (`hAlignOnPass`; nothing is assumed for slots that do
    not pass).
    Conclusion: the route returned by `evaluateHybridBus` satisfies `HybridRouteSafe`; and if
    the route is `FallbackText toks haltedSlot`, then `toks = fallbackTokens` and `haltedSlot` is
    the index of a slot on which `evaluateDualFirewall` did not return `PassQuantized`.
    The source-side conclusion `tau slot ≤ ⟨H slot, Pᵀ (Z₁ slot)⟩` inside `HybridRouteSafe` rests
    on `hAlignOnPass`, which the evaluator cannot check because it reads `Z2` only. -/
theorem hybrid_protocol_conditional_envelope_safety {L d1 d2 r rSpan k dTok : Nat}
    (P : Mat d1 k) (Q : Mat d2 k) (W : Mat r k) (Wspan : Mat rSpan k)
    (muSpan : Vec k) (H : Mat L k) (G : Mat L r)
    (s sMah sSpan q : Int) (tau : Vec L)
    (epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (Z1 : Fin L → Vec d1) (Z2 : Fin L → Vec d2)
    (fallbackTokens : Vec dTok)
    (FallbackSafe : Vec dTok → Prop)
    (hsMah : 0 < sMah)
    (hFallbackSafe : FallbackSafe fallbackTokens)
    (hAlignOnPass :
      ∀ (slot : Fin L) (code : Vec k),
        evaluateDualFirewall Q W Wspan muSpan (H slot) (G slot)
          s sMah sSpan q (tau slot) epsMahSq epsIsoSq epsNullSq epsSpanSq (Z2 slot) =
          DualFirewallDecision.PassQuantized code →
        WhitenedResidualSq W P Q (Z1 slot) (Z2 slot) ≤ epsMahSq ∧
        AlignmentResidualSq P Q (Z1 slot) (Z2 slot) ≤ epsIsoSq) :
    let route :=
      evaluateHybridBus Q W Wspan muSpan H G
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq Z2 fallbackTokens
    HybridRouteSafe P Q Wspan muSpan H s sSpan q tau epsNullSq epsSpanSq
      Z1 Z2 FallbackSafe route ∧
    (∀ (toks : Vec dTok) (haltedSlot : Nat),
      route = HybridRoute.FallbackText toks haltedSlot →
      toks = fallbackTokens ∧
      ∃ slot : Fin L,
        slot.val = haltedSlot ∧
        ∀ code : Vec k,
          evaluateDualFirewall Q W Wspan muSpan (H slot) (G slot)
            s sMah sSpan q (tau slot) epsMahSq epsIsoSq epsNullSq epsSpanSq (Z2 slot) ≠
            DualFirewallDecision.PassQuantized code) := by
  dsimp only
  unfold evaluateHybridBus
  have hSpec :=
    evalHybridSlotsCanonAux_spec L P Q W Wspan muSpan H G
      s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq
      Z1 Z2 fallbackTokens 0 FallbackSafe hsMah hFallbackSafe hAlignOnPass
  cases hOut :
      evalHybridSlotsCanonAux L Q W Wspan muSpan H G
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq Z2 fallbackTokens 0 with
  | FastLatent packet =>
    rw [hOut] at hSpec
    refine ⟨hSpec, ?_⟩
    intro _ _ hEq
    nomatch hEq
  | FallbackText toks haltedSlot =>
    rw [hOut] at hSpec
    rcases hSpec with ⟨hTokEq, _, hLt0, hSafeTok, ⟨rel, hRel0, hRelFail⟩⟩
    have hLt : haltedSlot < L := by omega
    refine ⟨⟨hLt, hSafeTok⟩, ?_⟩
    intro toks' halted' hEq
    injection hEq with htEq hsEq
    refine ⟨Eq.trans htEq.symm hTokEq, ⟨rel, ?_, hRelFail⟩⟩
    omega

/-- Uniform-envelope corollary of `hybrid_protocol_conditional_envelope_safety` under slotwise
    `WhitenedResidualSq ≤ epsMahSq` and `AlignmentResidualSq ≤ epsIsoSq`. -/
theorem hybrid_protocol_uniform_safety {L d1 d2 r rSpan k dTok : Nat}
    (P : Mat d1 k) (Q : Mat d2 k) (W : Mat r k) (Wspan : Mat rSpan k)
    (muSpan : Vec k) (H : Mat L k) (G : Mat L r)
    (s sMah sSpan q : Int) (tau : Vec L)
    (epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (Z1 : Fin L → Vec d1) (Z2 : Fin L → Vec d2)
    (fallbackTokens : Vec dTok)
    (FallbackSafe : Vec dTok → Prop)
    (hsMah : 0 < sMah)
    (hFallbackSafe : FallbackSafe fallbackTokens)
    (hMah : ∀ slot : Fin L, WhitenedResidualSq W P Q (Z1 slot) (Z2 slot) ≤ epsMahSq)
    (hIso : ∀ slot : Fin L, AlignmentResidualSq P Q (Z1 slot) (Z2 slot) ≤ epsIsoSq) :
    HybridRouteSafe P Q Wspan muSpan H s sSpan q tau epsNullSq epsSpanSq
      Z1 Z2 FallbackSafe
      (evaluateHybridBus Q W Wspan muSpan H G
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq Z2 fallbackTokens) :=
  (hybrid_protocol_conditional_envelope_safety P Q W Wspan muSpan H G
    s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq
    Z1 Z2 fallbackTokens FallbackSafe hsMah hFallbackSafe
    (fun slot _ _ => ⟨hMah slot, hIso slot⟩)).1

/-! ## 4. Route Invariance under Null-Space & Within-Cell Perturbations -/

/-- Single-slot 4-regime Dual-Shift Firewall invariance under simultaneous `ker(Qᵀ)` + interior
    sub-quantum `span(Q)` perturbations that preserve the dual OOD envelope status. -/
theorem dual_firewall_invariant_under_gate_preserving_perturbation {d2 r rSpan k : Nat}
    (Q : Mat d2 k) (W : Mat r k) (Wspan : Mat rSpan k)
    (muSpan : Vec k) (h : Vec k) (g : Vec r)
    (s sMah sSpan q margin tau epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z2 vNull vSub : Vec d2) (alpha : Int) (cell : Vec k)
    (hq : 0 < q)
    (hNullVec : matVec (transpose Q) vNull = zeroVec k)
    (hCell :
      ∀ i : Fin k,
        q * cell i + margin ≤ projectSubspace Q z2 i ∧
        projectSubspace Q z2 i + margin < q * (cell i + 1))
    (hSub : ∀ i : Fin k, intAbs (projectSubspace Q vSub i) ≤ margin)
    (hNullEnv :
      let z2' := vecAdd (vecAdd z2 (vecScale alpha vNull)) vSub
      NullResidualSq s Q z2' ≤ epsNullSq ↔ NullResidualSq s Q z2 ≤ epsNullSq)
    (hSpanEnv :
      let z2' := vecAdd (vecAdd z2 (vecScale alpha vNull)) vSub
      InSpanShiftSq Wspan muSpan sSpan Q z2' ≤ epsSpanSq ↔
        InSpanShiftSq Wspan muSpan sSpan Q z2 ≤ epsSpanSq) :
    let z2' := vecAdd (vecAdd z2 (vecScale alpha vNull)) vSub
    evaluateDualFirewall Q W Wspan muSpan h g
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2' =
      evaluateDualFirewall Q W Wspan muSpan h g
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2 := by
  dsimp only
  let z2' := vecAdd (vecAdd z2 (vecScale alpha vNull)) vSub
  have hProjAdd :
      projectSubspace Q z2' =
        vecAdd (projectSubspace Q (vecAdd z2 (vecScale alpha vNull))) (projectSubspace Q vSub) :=
    matVec_add (transpose Q) (vecAdd z2 (vecScale alpha vNull)) vSub
  have hNullKill :
      projectSubspace Q (vecAdd z2 (vecScale alpha vNull)) = projectSubspace Q z2 :=
    projection_invariant_under_kernel_perturbation Q z2 vNull hNullVec alpha
  have hQuantEq :
      quantizeVec q (projectSubspace Q z2') = quantizeVec q (projectSubspace Q z2) := by
    rw [hProjAdd, hNullKill]
    exact quantized_code_invariant_within_cell_margin
      q margin (projectSubspace Q z2) (projectSubspace Q vSub) cell hq hCell hSub
  unfold evaluateDualFirewall
  if hNullBase : NullResidualSq s Q z2 ≤ epsNullSq then
    have hNullPert : NullResidualSq s Q z2' ≤ epsNullSq := hNullEnv.mpr hNullBase
    have hNotNullPert : ¬ (¬ (NullResidualSq s Q z2' ≤ epsNullSq)) := fun hn => hn hNullPert
    have hNotNullBase : ¬ (¬ (NullResidualSq s Q z2 ≤ epsNullSq)) := fun hn => hn hNullBase
    rw [ite_neg_hyb hNotNullPert, ite_neg_hyb hNotNullBase]
    if hSpanBase : InSpanShiftSq Wspan muSpan sSpan Q z2 ≤ epsSpanSq then
      have hSpanPert : InSpanShiftSq Wspan muSpan sSpan Q z2' ≤ epsSpanSq := hSpanEnv.mpr hSpanBase
      have hNotSpanPert : ¬ (¬ (InSpanShiftSq Wspan muSpan sSpan Q z2' ≤ epsSpanSq)) :=
        fun hn => hn hSpanPert
      have hNotSpanBase : ¬ (¬ (InSpanShiftSq Wspan muSpan sSpan Q z2 ≤ epsSpanSq)) :=
        fun hn => hn hSpanBase
      rw [ite_neg_hyb hNotSpanPert, ite_neg_hyb hNotSpanBase]
      dsimp only
      rw [hQuantEq]
    else
      have hNotSpanPert : ¬ (InSpanShiftSq Wspan muSpan sSpan Q z2' ≤ epsSpanSq) :=
        fun hp => hSpanBase (hSpanEnv.mp hp)
      rw [ite_pos_hyb hNotSpanPert, ite_pos_hyb hSpanBase]
  else
    have hNotNullPert : ¬ (NullResidualSq s Q z2' ≤ epsNullSq) :=
      fun hp => hNullBase (hNullEnv.mp hp)
    rw [ite_pos_hyb hNotNullPert, ite_pos_hyb hNullBase]

private theorem evalHybridSlotsCanonAux_congr {d2 r rSpan k dTok : Nat} :
    ∀ (rem : Nat)
      (Q : Mat d2 k) (W : Mat r k) (Wspan : Mat rSpan k)
      (muSpan : Vec k) (H : Mat rem k) (G : Mat rem r)
      (s sMah sSpan q : Int) (tau : Vec rem)
      (epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
      (Z2' Z2 : Fin rem → Vec d2)
      (fallbackTokens : Vec dTok) (baseIdx : Nat),
      (∀ slot : Fin rem,
        evaluateDualFirewall Q W Wspan muSpan (H slot) (G slot)
            s sMah sSpan q (tau slot) epsMahSq epsIsoSq epsNullSq epsSpanSq (Z2' slot) =
          evaluateDualFirewall Q W Wspan muSpan (H slot) (G slot)
            s sMah sSpan q (tau slot) epsMahSq epsIsoSq epsNullSq epsSpanSq (Z2 slot)) →
      evalHybridSlotsCanonAux rem Q W Wspan muSpan H G
          s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq Z2' fallbackTokens baseIdx =
        evalHybridSlotsCanonAux rem Q W Wspan muSpan H G
          s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq Z2 fallbackTokens baseIdx
  | 0, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ => rfl
  | n + 1, Q, W, Wspan, muSpan, H, G, s, sMah, sSpan, q, tau,
      epsMahSq, epsIsoSq, epsNullSq, epsSpanSq, Z2', Z2, fallbackTokens, baseIdx, hSlotEq => by
    unfold evalHybridSlotsCanonAux
    let s0 : Fin (n + 1) := ⟨0, Nat.zero_lt_succ n⟩
    dsimp only
    rw [hSlotEq s0]
    cases evaluateDualFirewall Q W Wspan muSpan (H s0) (G s0)
            s sMah sSpan q (tau s0) epsMahSq epsIsoSq epsNullSq epsSpanSq (Z2 s0) with
    | PassQuantized code0 =>
      dsimp only
      have hTail :=
        evalHybridSlotsCanonAux_congr n Q W Wspan muSpan
          (fun slot => H ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩)
          (fun slot => G ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩)
          s sMah sSpan q
          (fun slot => tau ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩)
          epsMahSq epsIsoSq epsNullSq epsSpanSq
          (fun slot => Z2' ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩)
          (fun slot => Z2 ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩)
          fallbackTokens (baseIdx + 1)
          (fun slot => hSlotEq ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩)
      rw [hTail]
    | AbstainMargin => rfl
    | RejectNullAnomaly => rfl
    | RejectInSpanShift => rfl

/-- **Headline (`hybrid_bus_invariant_under_gate_preserving_perturbation`):**
    Hypotheses, for every slot: `0 < q`; `Vnull slot ∈ ker(Qᵀ)`; the projection of `Z2 slot`
    lies inside its cell with margin `margin` (`hCell`); each coordinate of the projection of
    `Vsub slot` is at most `margin` in absolute value (`hSub`); the residual test
    `NullResidualSq ≤ epsNullSq` gives the same answer for the perturbed slot and for `Z2 slot`
    (`hNullEnv`); and the in-span test `InSpanShiftSq ≤ epsSpanSq` gives the same answer for
    both (`hSpanEnv`).
    Conclusion: `evaluateHybridBus` returns the same route for the perturbed slots
    `Z2 slot + α_slot · Vnull slot + Vsub slot` as for `Z2` (the same packet on `FastLatent`;
    the same tokens and the same `haltedSlot` on `FallbackText`).
    `hNullEnv` and `hSpanEnv` assume that the perturbation changes neither envelope decision; a
    perturbation that changes one of them is outside the theorem. The statement is an
    invariance of this evaluator; it does not model an adversary or any other channel. -/
theorem hybrid_bus_invariant_under_gate_preserving_perturbation {L d2 r rSpan k dTok : Nat}
    (Q : Mat d2 k) (W : Mat r k) (Wspan : Mat rSpan k)
    (muSpan : Vec k) (H : Mat L k) (G : Mat L r)
    (s sMah sSpan q margin : Int) (tau : Vec L)
    (epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (Z2 Vnull Vsub : Fin L → Vec d2)
    (alpha : Fin L → Int)
    (cell : LatentPacket L k)
    (fallbackTokens : Vec dTok)
    (hq : 0 < q)
    (hNull : ∀ slot : Fin L, matVec (transpose Q) (Vnull slot) = zeroVec k)
    (hCell :
      ∀ (slot : Fin L) (i : Fin k),
        q * cell slot i + margin ≤ projectSubspace Q (Z2 slot) i ∧
        projectSubspace Q (Z2 slot) i + margin < q * (cell slot i + 1))
    (hSub :
      ∀ (slot : Fin L) (i : Fin k),
        intAbs (projectSubspace Q (Vsub slot) i) ≤ margin)
    (hNullEnv :
      ∀ slot : Fin L,
        let z2' := vecAdd (vecAdd (Z2 slot) (vecScale (alpha slot) (Vnull slot))) (Vsub slot)
        NullResidualSq s Q z2' ≤ epsNullSq ↔ NullResidualSq s Q (Z2 slot) ≤ epsNullSq)
    (hSpanEnv :
      ∀ slot : Fin L,
        let z2' := vecAdd (vecAdd (Z2 slot) (vecScale (alpha slot) (Vnull slot))) (Vsub slot)
        InSpanShiftSq Wspan muSpan sSpan Q z2' ≤ epsSpanSq ↔
          InSpanShiftSq Wspan muSpan sSpan Q (Z2 slot) ≤ epsSpanSq) :
    evaluateHybridBus Q W Wspan muSpan H G
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq
        (fun slot => vecAdd (vecAdd (Z2 slot) (vecScale (alpha slot) (Vnull slot))) (Vsub slot))
        fallbackTokens =
      evaluateHybridBus Q W Wspan muSpan H G
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq Z2 fallbackTokens := by
  unfold evaluateHybridBus
  apply evalHybridSlotsCanonAux_congr
  intro slot
  exact dual_firewall_invariant_under_gate_preserving_perturbation
    Q W Wspan muSpan (H slot) (G slot)
    s sMah sSpan q margin (tau slot) epsMahSq epsIsoSq epsNullSq epsSpanSq
    (Z2 slot) (Vnull slot) (Vsub slot) (alpha slot) (cell slot)
    hq (hNull slot) (hCell slot) (hSub slot) (hNullEnv slot) (hSpanEnv slot)

/-- Direct within-envelope corollary of `hybrid_bus_invariant_under_gate_preserving_perturbation` when both
    the unperturbed and perturbed slots satisfy `NullResidualSq ≤ epsNullSq` and
    `InSpanShiftSq ≤ epsSpanSq`. -/
theorem hybrid_bus_invariant_within_envelope {L d2 r rSpan k dTok : Nat}
    (Q : Mat d2 k) (W : Mat r k) (Wspan : Mat rSpan k)
    (muSpan : Vec k) (H : Mat L k) (G : Mat L r)
    (s sMah sSpan q margin : Int) (tau : Vec L)
    (epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (Z2 Vnull Vsub : Fin L → Vec d2)
    (alpha : Fin L → Int)
    (cell : LatentPacket L k)
    (fallbackTokens : Vec dTok)
    (hq : 0 < q)
    (hNull : ∀ slot : Fin L, matVec (transpose Q) (Vnull slot) = zeroVec k)
    (hCell :
      ∀ (slot : Fin L) (i : Fin k),
        q * cell slot i + margin ≤ projectSubspace Q (Z2 slot) i ∧
        projectSubspace Q (Z2 slot) i + margin < q * (cell slot i + 1))
    (hSub :
      ∀ (slot : Fin L) (i : Fin k),
        intAbs (projectSubspace Q (Vsub slot) i) ≤ margin)
    (hBaseNull : ∀ slot : Fin L, NullResidualSq s Q (Z2 slot) ≤ epsNullSq)
    (hPertNull :
      ∀ slot : Fin L,
        NullResidualSq s Q
          (vecAdd (vecAdd (Z2 slot) (vecScale (alpha slot) (Vnull slot))) (Vsub slot)) ≤ epsNullSq)
    (hBaseSpan : ∀ slot : Fin L, InSpanShiftSq Wspan muSpan sSpan Q (Z2 slot) ≤ epsSpanSq)
    (hPertSpan :
      ∀ slot : Fin L,
        InSpanShiftSq Wspan muSpan sSpan Q
          (vecAdd (vecAdd (Z2 slot) (vecScale (alpha slot) (Vnull slot))) (Vsub slot)) ≤ epsSpanSq) :
    evaluateHybridBus Q W Wspan muSpan H G
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq
        (fun slot => vecAdd (vecAdd (Z2 slot) (vecScale (alpha slot) (Vnull slot))) (Vsub slot))
        fallbackTokens =
      evaluateHybridBus Q W Wspan muSpan H G
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq Z2 fallbackTokens :=
  hybrid_bus_invariant_under_gate_preserving_perturbation Q W Wspan muSpan H G
    s sMah sSpan q margin tau epsMahSq epsIsoSq epsNullSq epsSpanSq
    Z2 Vnull Vsub alpha cell fallbackTokens hq hNull hCell hSub
    (fun slot => ⟨fun _ => hBaseNull slot, fun _ => hPertNull slot⟩)
    (fun slot => ⟨fun _ => hBaseSpan slot, fun _ => hPertSpan slot⟩)

/-! ## 5. Byte-Count Arithmetic Against Pure-Text Routing -/

/-- **Headline (`hybrid_byte_budget_strict_saving`):**
    One line of integer arithmetic on the definitions `hybridBytes` and `pureTextBytes`: if
    `0 < nFast` and `bLatent < bText`, then
    `pureTextBytes nQueries bText - hybridBytes nQueries nFast bLatent bText = nFast * (bText - bLatent)`
    and `hybridBytes nQueries nFast bLatent bText < pureTextBytes nQueries bText`.
    That a latent packet costs fewer bytes than the text payload (`bLatent < bText`) is a
    hypothesis; the byte costs are parameters, not measurements. -/
theorem hybrid_byte_budget_strict_saving
    (nQueries nFast bLatent bText : Int)
    (hFastPos : 0 < nFast)
    (hCompact : bLatent < bText) :
    pureTextBytes nQueries bText - hybridBytes nQueries nFast bLatent bText =
      nFast * (bText - bLatent) ∧
    hybridBytes nQueries nFast bLatent bText < pureTextBytes nQueries bText := by
  have hDiff :
      pureTextBytes nQueries bText - hybridBytes nQueries nFast bLatent bText =
        nFast * (bText - bLatent) := by
    unfold pureTextBytes hybridBytes
    rw [Int.sub_mul, Int.mul_sub]
    omega
  have hGapPos : 0 < bText - bLatent := by omega
  have hSavPos : 0 < nFast * (bText - bLatent) := Int.mul_pos hFastPos hGapPos
  refine ⟨hDiff, ?_⟩
  omega

private theorem streamHybridBytes_eq_hybridBytes {N L k dTok : Nat}
    (bLatent bText : Int) (routes : Fin N → HybridRoute L k dTok) :
    streamHybridBytes bLatent bText routes =
      hybridBytes (N : Int) (countFastLatent routes) bLatent bText := by
  induction N with
  | zero =>
    unfold streamHybridBytes countFastLatent hybridBytes finSum
    omega
  | succ n ih =>
    unfold streamHybridBytes countFastLatent
    simp only [finSum]
    let rTail : Fin n → HybridRoute L k dTok :=
      fun i => routes ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩
    have hTail := ih rTail
    unfold streamHybridBytes countFastLatent at hTail
    dsimp only [rTail] at hTail
    rw [hTail]
    unfold hybridBytes
    have hNcast : ((n + 1 : Nat) : Int) = (n : Int) + 1 := by omega
    rw [hNcast]
    cases routes ⟨0, Nat.zero_lt_succ n⟩ with
    | FastLatent pkt =>
      have hCost0 :
          routeByteCost bLatent bText (HybridRoute.FastLatent (dTok := dTok) pkt) = bLatent := rfl
      have hFlag0 :
          (if isFastLatent (HybridRoute.FastLatent (dTok := dTok) pkt) then (1 : Int) else 0) = 1 := rfl
      rw [hCost0, hFlag0, Int.add_mul, Int.one_mul]
      have hSubEq :
          (n : Int) + 1 - (1 + finSum n (fun i => if isFastLatent (routes ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) then 1 else 0)) =
            (n : Int) - finSum n (fun i => if isFastLatent (routes ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) then 1 else 0) := by
        omega
      rw [hSubEq]
      omega
    | FallbackText toks sIdx =>
      have hCost0 :
          routeByteCost bLatent bText (HybridRoute.FallbackText (L := L) (k := k) toks sIdx) = bText := rfl
      have hFlag0 :
          (if isFastLatent (HybridRoute.FallbackText (L := L) (k := k) toks sIdx) then (1 : Int) else 0) = 0 := rfl
      rw [hCost0, hFlag0, Int.zero_add]
      have hSubEq :
          (n : Int) + 1 - finSum n (fun i => if isFastLatent (routes ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) then 1 else 0) =
            ((n : Int) - finSum n (fun i => if isFastLatent (routes ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) then 1 else 0)) + 1 := by
        omega
      rw [hSubEq, Int.add_mul, Int.one_mul]
      omega

private theorem countFastLatent_nonneg {N L k dTok : Nat}
    (routes : Fin N → HybridRoute L k dTok) :
    0 ≤ countFastLatent routes := by
  induction N with
  | zero =>
    unfold countFastLatent finSum
    omega
  | succ n ih =>
    unfold countFastLatent
    simp only [finSum]
    have h0 : 0 ≤ (if isFastLatent (routes ⟨0, Nat.zero_lt_succ n⟩) then (1 : Int) else 0) := by
      split <;> omega
    have hTail :
        0 ≤ countFastLatent (fun i : Fin n => routes ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) :=
      ih _
    unfold countFastLatent at hTail
    dsimp only at hTail ⊢
    omega

private theorem countFastLatent_pos_of_witness {N L k dTok : Nat}
    (routes : Fin N → HybridRoute L k dTok) (i0 : Fin N)
    (hi0 : isFastLatent (routes i0) = true) :
    0 < countFastLatent routes := by
  induction N with
  | zero =>
    exact absurd i0.isLt (Nat.not_lt_zero i0.val)
  | succ n ih =>
    unfold countFastLatent
    simp only [finSum]
    let rTail : Fin n → HybridRoute L k dTok :=
      fun i => routes ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩
    rcases i0 with ⟨idx, isLt⟩
    cases idx with
    | zero =>
      rw [hi0]
      simp only [ite_true]
      have hTail := countFastLatent_nonneg rTail
      unfold countFastLatent at hTail
      dsimp only [rTail] at hTail ⊢
      omega
    | succ j =>
      have h0 : 0 ≤ (if isFastLatent (routes ⟨0, Nat.zero_lt_succ n⟩) then (1 : Int) else 0) := by
        split <;> omega
      have hTailPos := ih rTail ⟨j, Nat.lt_of_succ_lt_succ isLt⟩ hi0
      unfold countFastLatent at hTailPos
      dsimp only [rTail] at hTailPos ⊢
      omega

/-- Stream-level byte-budget theorem connecting concrete `Fin N → HybridRoute L k dTok` executions
    directly to `hybridBytes` and `pureTextBytes`. -/
theorem hybrid_stream_byte_budget_strict_saving {N L k dTok : Nat}
    (bLatent bText : Int)
    (routes : Fin N → HybridRoute L k dTok)
    (i0 : Fin N)
    (hFastWitness : isFastLatent (routes i0) = true)
    (hCompact : bLatent < bText) :
    streamHybridBytes bLatent bText routes =
      hybridBytes (N : Int) (countFastLatent routes) bLatent bText ∧
    streamHybridBytes bLatent bText routes < pureTextBytes (N : Int) bText := by
  have hEq := streamHybridBytes_eq_hybridBytes bLatent bText routes
  have hPos := countFastLatent_pos_of_witness routes i0 hFastWitness
  have hSav :=
    (hybrid_byte_budget_strict_saving (N : Int) (countFastLatent routes) bLatent bText
      hPos hCompact).2
  refine ⟨hEq, ?_⟩
  rw [hEq]
  exact hSav

/-! ## 6. Zero-Axiom (`collectAxioms == []`) Single-Pass Pure-`Nat` `FastEval` Reflection -/

/-- Zero-axiom (`[]`) `List`-backed 2-tier hybrid routing outcome for `decide` reflection. -/
inductive FastHybridRoute where
  | FastLatent (packet : List (List Int))
  | FallbackText (tokens : List Int) (haltedSlot : Nat)
  deriving DecidableEq, Repr

/-- Zero-axiom (`[]`) structural boolean equality on `FastHybridRoute`. -/
def fastHybridRouteEqBool (r1 r2 : FastHybridRoute) : Bool :=
  match r1 with
  | .FastLatent p1 =>
    match r2 with
    | .FastLatent p2 => listPacketEqBool p1 p2
    | .FallbackText _ _ => false
  | .FallbackText t1 s1 =>
    match r2 with
    | .FastLatent _ => false
    | .FallbackText t2 s2 => listEqBool t1 t2 && decide (s1 = s2)

/-- Maps a `FastHybridRoute` onto canonical `HybridRoute L k dTok`. -/
def hybridRouteOfFast (L k dTok : Nat) (r : FastHybridRoute) : HybridRoute L k dTok :=
  match r with
  | .FastLatent rows => HybridRoute.FastLatent (packetOfLists L k rows)
  | .FallbackText toks haltedIdx => HybridRoute.FallbackText (vecOfList dTok toks) haltedIdx

/-- Equivalence between `fastHybridRouteEqBool` and propositional equality. -/
theorem fastHybridRouteEqBool_eq_true_iff (r1 r2 : FastHybridRoute) :
    fastHybridRouteEqBool r1 r2 = true ↔ r1 = r2 := by
  cases r1 <;> cases r2
  · simp only [fastHybridRouteEqBool]
    refine ⟨?_, ?_⟩
    · intro h
      exact congrArg FastHybridRoute.FastLatent
        ((Platonic.MultiSlotBus.listPacketEqBool_eq_true_iff _ _).mp h)
    · intro h
      injection h with hp
      exact (Platonic.MultiSlotBus.listPacketEqBool_eq_true_iff _ _).mpr hp
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · simp only [fastHybridRouteEqBool, Bool.and_eq_true, decide_eq_true_eq]
    refine ⟨?_, ?_⟩
    · intro h
      rcases h with ⟨ht, hs⟩
      rw [(listEqBool_eq_true_iff _ _).mp ht, hs]
    · intro h
      injection h with ht hs
      exact ⟨(listEqBool_eq_true_iff _ _).mpr ht, hs⟩

private def strictNatHyb {α : Type} (v : Nat) (k : Nat → α) : α :=
  Nat.casesOn v (k 0) (fun m => k (Nat.succ m))

private def headIntHyb (xs : List Int) : Int :=
  List.casesOn xs 0 fun h _ => h

private def tailIntHyb (xs : List Int) : List Int :=
  List.casesOn xs [] fun _ t => t

private def hybDotTail (z : List Int) : List Int → Int → Int :=
  match z with
  | [] => fun _ acc => acc
  | zv :: zn => fun c acc =>
    match c with
    | [] => acc
    | q :: cn => hybDotTail zn cn (Int.add acc (Int.mul q zv))
termination_by structural z

private inductive HybM8N where
  | mk (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
       (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)

private def mkStrictHybM8N (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (v0 w0 v1 w1 v2 w2 v3 w3 v4 w4 v5 w5 v6 w6 v7 w7 : Nat) : HybM8N :=
  strictNatHyb v0 fun p0 => strictNatHyb w0 fun n0 =>
  strictNatHyb v1 fun p1 => strictNatHyb w1 fun n1 =>
  strictNatHyb v2 fun p2 => strictNatHyb w2 fun n2 =>
  strictNatHyb v3 fun p3 => strictNatHyb w3 fun n3 =>
  strictNatHyb v4 fun p4 => strictNatHyb w4 fun n4 =>
  strictNatHyb v5 fun p5 => strictNatHyb w5 fun n5 =>
  strictNatHyb v6 fun p6 => strictNatHyb w6 fun n6 =>
  strictNatHyb v7 fun p7 => strictNatHyb w7 fun n7 =>
    HybM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7

private def stepPosHybM8 (az : Nat) (q : Int) (p n : Nat) (k : Nat → Nat → HybM8N) : HybM8N :=
  Int.casesOn q
    (fun aq => k (Nat.add p (Nat.mul az aq)) n)
    (fun aq => k p (Nat.add n (Nat.mul az (Nat.succ aq))))

private def stepNegHybM8 (az1 : Nat) (q : Int) (p n : Nat) (k : Nat → Nat → HybM8N) : HybM8N :=
  Int.casesOn q
    (fun aq => k p (Nat.add n (Nat.mul az1 aq)))
    (fun aq => k (Nat.add p (Nat.mul az1 (Nat.succ aq))) n)

private def hybM8NStep1Raw (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → HybM8N) : HybM8N :=
  let empty := mkStrictHybM8N [] [] [] [] [] [] [] [] [] p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7
  List.casesOn z empty fun zv zn =>
  List.casesOn c0 empty fun q0 c0n =>
  List.casesOn c1 empty fun q1 c1n =>
  List.casesOn c2 empty fun q2 c2n =>
  List.casesOn c3 empty fun q3 c3n =>
  List.casesOn c4 empty fun q4 c4n =>
  List.casesOn c5 empty fun q5 c5n =>
  List.casesOn c6 empty fun q6 c6n =>
  List.casesOn c7 empty fun q7 c7n =>
  Int.casesOn zv
    (fun az =>
      stepPosHybM8 az q0 p0 n0 fun p0 n0 =>
      stepPosHybM8 az q1 p1 n1 fun p1 n1 =>
      stepPosHybM8 az q2 p2 n2 fun p2 n2 =>
      stepPosHybM8 az q3 p3 n3 fun p3 n3 =>
      stepPosHybM8 az q4 p4 n4 fun p4 n4 =>
      stepPosHybM8 az q5 p5 n5 fun p5 n5 =>
      stepPosHybM8 az q6 p6 n6 fun p6 n6 =>
      stepPosHybM8 az q7 p7 n7 fun p7 n7 =>
        k zn c0n c1n c2n c3n c4n c5n c6n c7n p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
    (fun az =>
      let az1 := Nat.succ az
      stepNegHybM8 az1 q0 p0 n0 fun p0 n0 =>
      stepNegHybM8 az1 q1 p1 n1 fun p1 n1 =>
      stepNegHybM8 az1 q2 p2 n2 fun p2 n2 =>
      stepNegHybM8 az1 q3 p3 n3 fun p3 n3 =>
      stepNegHybM8 az1 q4 p4 n4 fun p4 n4 =>
      stepNegHybM8 az1 q5 p5 n5 fun p5 n5 =>
      stepNegHybM8 az1 q6 p6 n6 fun p6 n6 =>
      stepNegHybM8 az1 q7 p7 n7 fun p7 n7 =>
        k zn c0n c1n c2n c3n c4n c5n c6n c7n p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)

private def hybM8NStep2Raw (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → HybM8N) : HybM8N :=
  hybM8NStep1Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7
    fun z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
      hybM8NStep1Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 k

private def hybM8NStep4Raw (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → HybM8N) : HybM8N :=
  hybM8NStep2Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7
    fun z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
      hybM8NStep2Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 k

private def hybM8NStep8 (st : HybM8N) : HybM8N :=
  HybM8N.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
    hybM8NStep4Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7
      fun z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
        hybM8NStep4Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7
          mkStrictHybM8N

private def chainHybM8N (f g : HybM8N → HybM8N) (st : HybM8N) : HybM8N :=
  HybM8N.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
    List.casesOn z (HybM8N.mk [] [] [] [] [] [] [] [] [] p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
      fun zv zn =>
        HybM8N.casesOn
          (f (HybM8N.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7))
          fun zm d0 d1 d2 d3 d4 d5 d6 d7 q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7 =>
            List.casesOn zm
              (HybM8N.mk [] [] [] [] [] [] [] [] [] q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7)
              fun zv2 zmn =>
                g (HybM8N.mk (zv2 :: zmn) d0 d1 d2 d3 d4 d5 d6 d7 q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7)

private def hybM8NRun16 (st : HybM8N) : HybM8N := chainHybM8N hybM8NStep8 hybM8NStep8 st
private def hybM8NRun32 (st : HybM8N) : HybM8N := chainHybM8N hybM8NRun16 hybM8NRun16 st
private def hybM8NRun64 (st : HybM8N) : HybM8N := chainHybM8N hybM8NRun32 hybM8NRun32 st
private def hybM8NRun128 (st : HybM8N) : HybM8N := chainHybM8N hybM8NRun64 hybM8NRun64 st
private def hybM8NRun256 (st : HybM8N) : HybM8N := chainHybM8N hybM8NRun128 hybM8NRun128 st
private def hybM8NRun512 (st : HybM8N) : HybM8N := chainHybM8N hybM8NRun256 hybM8NRun256 st
private def hybM8NRun1024 (st : HybM8N) : HybM8N := chainHybM8N hybM8NRun512 hybM8NRun512 st
private def hybM8NRun2048 (st : HybM8N) : HybM8N := chainHybM8N hybM8NRun1024 hybM8NRun1024 st
private def hybM8NRun4096 (st : HybM8N) : HybM8N := chainHybM8N hybM8NRun2048 hybM8NRun2048 st

private def hybProj (cols : List (List Int)) (z : List Int) : List Int :=
  List.casesOn cols (colMatTransposeVec cols z) fun c0 r1 =>
  List.casesOn r1 (colMatTransposeVec cols z) fun c1 r2 =>
  List.casesOn r2 (colMatTransposeVec cols z) fun c2 r3 =>
  List.casesOn r3 (colMatTransposeVec cols z) fun c3 r4 =>
  List.casesOn r4 (colMatTransposeVec cols z) fun c4 r5 =>
  List.casesOn r5 (colMatTransposeVec cols z) fun c5 r6 =>
  List.casesOn r6 (colMatTransposeVec cols z) fun c6 r7 =>
  List.casesOn r7 (colMatTransposeVec cols z) fun c7 r8 =>
  List.casesOn r8
    (HybM8N.casesOn
      (hybM8NRun4096 (HybM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0))
      fun zRem d0 d1 d2 d3 d4 d5 d6 d7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
        forceShortVec
          [
            hybDotTail zRem d0 (Int.subNatNat p0 n0),
            hybDotTail zRem d1 (Int.subNatNat p1 n1),
            hybDotTail zRem d2 (Int.subNatNat p2 n2),
            hybDotTail zRem d3 (Int.subNatNat p3 n3),
            hybDotTail zRem d4 (Int.subNatNat p4 n4),
            hybDotTail zRem d5 (Int.subNatNat p5 n5),
            hybDotTail zRem d6 (Int.subNatNat p6 n6),
            hybDotTail zRem d7 (Int.subNatNat p7 n7)
          ])
    fun _ _ => colMatTransposeVec cols z

private inductive HybNN8 where
  | mk (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Nat)

private def mkStrictHybNN8 (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (v : Nat) : HybNN8 :=
  strictNatHyb v fun a => HybNN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 a

private def termPNHyb (c x : Int) (p n : Nat) (k : Nat → Nat → HybNN8) : HybNN8 :=
  Int.casesOn c
    (fun ac =>
      Int.casesOn x
        (fun ax => k (Nat.add p (Nat.mul ac ax)) n)
        (fun ax => k p (Nat.add n (Nat.mul ac (Nat.succ ax)))))
    (fun ac =>
      let ac1 := Nat.succ ac
      Int.casesOn x
        (fun ax => k p (Nat.add n (Nat.mul ac1 ax)))
        (fun ax => k (Nat.add p (Nat.mul ac1 (Nat.succ ax))) n))

private def hybNN8Step1Raw (s2Nat : Nat) (nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Nat → HybNN8) : HybNN8 :=
  let empty := mkStrictHybNN8 [] [] [] [] [] [] [] [] [] acc
  List.casesOn z empty fun zv zn =>
  List.casesOn c0 empty fun q0 c0n =>
  List.casesOn c1 empty fun q1 c1n =>
  List.casesOn c2 empty fun q2 c2n =>
  List.casesOn c3 empty fun q3 c3n =>
  List.casesOn c4 empty fun q4 c4n =>
  List.casesOn c5 empty fun q5 c5n =>
  List.casesOn c6 empty fun q6 c6n =>
  List.casesOn c7 empty fun q7 c7n =>
  Int.casesOn zv
    (fun az =>
      termPNHyb nu0 q0 (Nat.mul s2Nat az) 0 fun p n =>
      termPNHyb nu1 q1 p n fun p n =>
      termPNHyb nu2 q2 p n fun p n =>
      termPNHyb nu3 q3 p n fun p n =>
      termPNHyb nu4 q4 p n fun p n =>
      termPNHyb nu5 q5 p n fun p n =>
      termPNHyb nu6 q6 p n fun p n =>
      termPNHyb nu7 q7 p n fun p n =>
        let r := Nat.add (Nat.sub p n) (Nat.sub n p)
        k zn c0n c1n c2n c3n c4n c5n c6n c7n (Nat.add acc (Nat.mul r r)))
    (fun az =>
      termPNHyb nu0 q0 0 (Nat.mul s2Nat (Nat.succ az)) fun p n =>
      termPNHyb nu1 q1 p n fun p n =>
      termPNHyb nu2 q2 p n fun p n =>
      termPNHyb nu3 q3 p n fun p n =>
      termPNHyb nu4 q4 p n fun p n =>
      termPNHyb nu5 q5 p n fun p n =>
      termPNHyb nu6 q6 p n fun p n =>
      termPNHyb nu7 q7 p n fun p n =>
        let r := Nat.add (Nat.sub p n) (Nat.sub n p)
        k zn c0n c1n c2n c3n c4n c5n c6n c7n (Nat.add acc (Nat.mul r r)))

private def hybNN8Step2Raw (s2Nat : Nat) (nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Nat → HybNN8) : HybNN8 :=
  hybNN8Step1Raw s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 z c0 c1 c2 c3 c4 c5 c6 c7 acc
    fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
      hybNN8Step1Raw s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 z c0 c1 c2 c3 c4 c5 c6 c7 acc k

private def hybNN8Step4Raw (s2Nat : Nat) (nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Nat → HybNN8) : HybNN8 :=
  hybNN8Step2Raw s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 z c0 c1 c2 c3 c4 c5 c6 c7 acc
    fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
      hybNN8Step2Raw s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 z c0 c1 c2 c3 c4 c5 c6 c7 acc k

private def hybNN8Step8Raw (s2Nat : Nat) (nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Nat → HybNN8) : HybNN8 :=
  hybNN8Step4Raw s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 z c0 c1 c2 c3 c4 c5 c6 c7 acc
    fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
      hybNN8Step4Raw s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 z c0 c1 c2 c3 c4 c5 c6 c7 acc k

private def hybNN8Step16 (s2Nat : Nat) (nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 : Int) (st : HybNN8) : HybNN8 :=
  HybNN8.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    hybNN8Step8Raw s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 z c0 c1 c2 c3 c4 c5 c6 c7 acc
      fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
        hybNN8Step8Raw s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 z c0 c1 c2 c3 c4 c5 c6 c7 acc
          mkStrictHybNN8

private def chainHybNN8 (f g : HybNN8 → HybNN8) (st : HybNN8) : HybNN8 :=
  HybNN8.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    List.casesOn z (HybNN8.mk [] [] [] [] [] [] [] [] [] acc) fun zv zn =>
      HybNN8.casesOn (f (HybNN8.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 acc))
        fun zm d0 d1 d2 d3 d4 d5 d6 d7 accMid =>
          List.casesOn zm (HybNN8.mk [] [] [] [] [] [] [] [] [] accMid) fun zv2 zmn =>
            g (HybNN8.mk (zv2 :: zmn) d0 d1 d2 d3 d4 d5 d6 d7 accMid)

private def hybNN8Run32 (s2Nat : Nat) (nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 : Int) (st : HybNN8) : HybNN8 :=
  chainHybNN8 (hybNN8Step16 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) (hybNN8Step16 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) st
private def hybNN8Run64 (s2Nat : Nat) (nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 : Int) (st : HybNN8) : HybNN8 :=
  chainHybNN8 (hybNN8Run32 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) (hybNN8Run32 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) st
private def hybNN8Run128 (s2Nat : Nat) (nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 : Int) (st : HybNN8) : HybNN8 :=
  chainHybNN8 (hybNN8Run64 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) (hybNN8Run64 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) st
private def hybNN8Run256 (s2Nat : Nat) (nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 : Int) (st : HybNN8) : HybNN8 :=
  chainHybNN8 (hybNN8Run128 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) (hybNN8Run128 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) st
private def hybNN8Run512 (s2Nat : Nat) (nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 : Int) (st : HybNN8) : HybNN8 :=
  chainHybNN8 (hybNN8Run256 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) (hybNN8Run256 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) st
private def hybNN8Run1024 (s2Nat : Nat) (nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 : Int) (st : HybNN8) : HybNN8 :=
  chainHybNN8 (hybNN8Run512 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) (hybNN8Run512 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) st
private def hybNN8Run2048 (s2Nat : Nat) (nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 : Int) (st : HybNN8) : HybNN8 :=
  chainHybNN8 (hybNN8Run1024 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) (hybNN8Run1024 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) st
private def hybNN8Run4096 (s2Nat : Nat) (nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 : Int) (st : HybNN8) : HybNN8 :=
  chainHybNN8 (hybNN8Run2048 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) (hybNN8Run2048 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) st

private def hybNN8SlowTail (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (z : List Int) :
    List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → Int :=
  match z with
  | [] => fun _ _ _ _ _ _ _ _ acc => acc
  | zv :: zn => fun c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    let q0 := headIntHyb c0
    let c0n := tailIntHyb c0
    let q1 := headIntHyb c1
    let c1n := tailIntHyb c1
    let q2 := headIntHyb c2
    let c2n := tailIntHyb c2
    let q3 := headIntHyb c3
    let c3n := tailIntHyb c3
    let q4 := headIntHyb c4
    let c4n := tailIntHyb c4
    let q5 := headIntHyb c5
    let c5n := tailIntHyb c5
    let q6 := headIntHyb c6
    let c6n := tailIntHyb c6
    let q7 := headIntHyb c7
    let c7n := tailIntHyb c7
    let r := s2 * zv - (u0 * q0 + u1 * q1 + u2 * q2 + u3 * q3 + u4 * q4 + u5 * q5 + u6 * q6 + u7 * q7)
    hybNN8SlowTail s2 u0 u1 u2 u3 u4 u5 u6 u7 zn c0n c1n c2n c3n c4n c5n c6n c7n (acc + r * r)
termination_by structural z

private def hybNullSqGivenU2 (s : Int) (cols : List (List Int)) (z u : List Int) : Int :=
  strictNatHyb (Nat.mul s.natAbs s.natAbs) fun s2Nat =>
  List.casesOn cols (fastNullResidualSq s cols z) fun c0 r1 =>
  List.casesOn r1 (fastNullResidualSq s cols z) fun c1 r2 =>
  List.casesOn r2 (fastNullResidualSq s cols z) fun c2 r3 =>
  List.casesOn r3 (fastNullResidualSq s cols z) fun c3 r4 =>
  List.casesOn r4 (fastNullResidualSq s cols z) fun c4 r5 =>
  List.casesOn r5 (fastNullResidualSq s cols z) fun c5 r6 =>
  List.casesOn r6 (fastNullResidualSq s cols z) fun c6 r7 =>
  List.casesOn r7 (fastNullResidualSq s cols z) fun c7 r8 =>
  List.casesOn r8
    (List.casesOn u (fastNullResidualSq s cols z) fun u0 w1 =>
     List.casesOn w1 (fastNullResidualSq s cols z) fun u1 w2 =>
     List.casesOn w2 (fastNullResidualSq s cols z) fun u2 w3 =>
     List.casesOn w3 (fastNullResidualSq s cols z) fun u3 w4 =>
     List.casesOn w4 (fastNullResidualSq s cols z) fun u4 w5 =>
     List.casesOn w5 (fastNullResidualSq s cols z) fun u5 w6 =>
     List.casesOn w6 (fastNullResidualSq s cols z) fun u6 w7 =>
     List.casesOn w7 (fastNullResidualSq s cols z) fun u7 w8 =>
     List.casesOn w8
       (strictInt (Int.neg u0) fun nu0 =>
        strictInt (Int.neg u1) fun nu1 =>
        strictInt (Int.neg u2) fun nu2 =>
        strictInt (Int.neg u3) fun nu3 =>
        strictInt (Int.neg u4) fun nu4 =>
        strictInt (Int.neg u5) fun nu5 =>
        strictInt (Int.neg u6) fun nu6 =>
        strictInt (Int.neg u7) fun nu7 =>
        HybNN8.casesOn
          (hybNN8Run4096 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7
            (HybNN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 0))
          fun zRem d0 d1 d2 d3 d4 d5 d6 d7 acc =>
            hybNN8SlowTail (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7
              zRem d0 d1 d2 d3 d4 d5 d6 d7 (Int.ofNat acc))
       fun _ _ => fastNullResidualSq s cols z)
    fun _ _ => fastNullResidualSq s cols z

private def withStrictHybVec {α : Type} (xs : List Int) (k : List Int → α) : α :=
  let forced := forceShortVec xs
  List.casesOn forced (k []) (fun x xs' => k (x :: xs'))

private def hybInSpanShiftSqGivenU2
    (wSpanRows : List (List Int)) (muSpan : List Int) (sSpan : Int) (u2 : List Int) : Int :=
  let diff := forceShortVec (listSub (listScale sSpan u2) muSpan)
  listNormSq (rowMatVec wSpanRows diff)

/-- Zero-axiom (`[]`) slotwise `InSpanShiftSq ≤ epsSpanSq` verifier across `z2Slots`. -/
def fastMultiSlotInSpanCheck
    (wSpanRows : List (List Int)) (muSpan : List Int) (sSpan : Int)
    (qCols : List (List Int)) (epsSpanSq : Int)
    (z2Slots : List (List Int)) : Bool :=
  match z2Slots with
  | [] => true
  | z2 :: rest =>
    withStrictHybVec (hybProj qCols z2) fun u2 =>
      decide (hybInSpanShiftSqGivenU2 wSpanRows muSpan sSpan u2 ≤ epsSpanSq) &&
        fastMultiSlotInSpanCheck wSpanRows muSpan sSpan qCols epsSpanSq rest
termination_by structural z2Slots

/-- Zero-axiom (`[]`) single-slot 4-regime Dual-Shift Firewall evaluator computing `u₂ = Qᵀ z₂`
    strictly once via pure-`Nat` `HybM8N` and sharing it across pure-`Nat` `HybNN8`
    (`NullResidualSq`), `InSpanShiftSq`, and lattice-quantized Mahalanobis margin verification. -/
def fastEvalHybridSingleSlot
    (qCols wRows wSpanRows : List (List Int))
    (muSpan h g : List Int)
    (s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z2 : List Int) : Option (List Int) :=
  withStrictHybVec (hybProj qCols z2) fun u2 =>
    if ¬ (hybNullSqGivenU2 s qCols z2 u2 ≤ epsNullSq) then
      none
    else if ¬ (hybInSpanShiftSqGivenU2 wSpanRows muSpan sSpan u2 ≤ epsSpanSq) then
      none
    else
      withStrictHybVec (listQuantize q u2) fun code =>
      strictInt (listDot h (listScale q code) - q * listL1Norm h - tau) fun mEff =>
      let rH := fastDualDecompResidual sMah wRows h g
      strictInt (listNormSq g * epsMahSq) fun xSq =>
      strictInt (listNormSq rH * epsIsoSq) fun ySq =>
      strictInt (sMah * mEff) fun mBound =>
      if (decide (0 < q ∧ 0 ≤ mEff) &&
          fastTwoTermSqrtFreeCert xSq ySq mBound) = true then
        some code
      else
        none

private def headRowHyb (rows : List (List Int)) : List Int :=
  match rows with
  | [] => []
  | r :: _ => r

private def tailRowsHyb (rows : List (List Int)) : List (List Int) :=
  match rows with
  | [] => []
  | _ :: rs => rs

private def headScalarHyb (xs : List Int) : Int :=
  match xs with
  | [] => 0
  | x :: _ => x

private def tailScalarsHyb (xs : List Int) : List Int :=
  match xs with
  | [] => []
  | _ :: xs' => xs'

private def fastEvalHybridSlotsAux
    (qCols wRows wSpanRows : List (List Int))
    (muSpan : List Int)
    (s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (fallbackTokens : List Int)
    (z2Slots : List (List Int)) :
    List (List Int) → List (List Int) → List Int → Nat → FastHybridRoute :=
  match z2Slots with
  | [] => fun _ _ _ _ => FastHybridRoute.FastLatent []
  | z2 :: z2Rest => fun hRows gRows taus slotIdx =>
    let h := headRowHyb hRows
    let g := headRowHyb gRows
    let tau := headScalarHyb taus
    match fastEvalHybridSingleSlot qCols wRows wSpanRows muSpan h g
            s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2 with
    | none => FastHybridRoute.FallbackText fallbackTokens slotIdx
    | some code =>
      match fastEvalHybridSlotsAux qCols wRows wSpanRows muSpan
              s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq
              fallbackTokens z2Rest
              (tailRowsHyb hRows) (tailRowsHyb gRows) (tailScalarsHyb taus) (slotIdx + 1) with
      | .FallbackText toks haltedIdx => FastHybridRoute.FallbackText toks haltedIdx
      | .FastLatent tailCodes => FastHybridRoute.FastLatent (code :: tailCodes)
termination_by structural z2Slots

/-- Zero-axiom (`[]`) `FastEval`-backed 2-tier Hybrid Latent-to-Text Bus evaluator over `L`
    target ambient slots `z2Slots`. -/
def fastEvaluateHybridBus
    (qCols wRows wSpanRows : List (List Int))
    (muSpan : List Int)
    (hRows gRows : List (List Int))
    (s sMah sSpan q : Int)
    (taus : List Int)
    (epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z2Slots : List (List Int))
    (fallbackTokens : List Int) : FastHybridRoute :=
  fastEvalHybridSlotsAux qCols wRows wSpanRows muSpan
    s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq
    fallbackTokens z2Slots hRows gRows taus 0

/-! ## 7. Reflection & Soundness Proofs for `fastEvaluateHybridBus` -/

private theorem strictNatHyb_eq {α : Type} (v : Nat) (k : Nat → α) :
    strictNatHyb v k = k v := by
  cases v <;> rfl

private theorem strictInt_eq_hyb {α : Type} (v : Int) (k : Int → α) :
    strictInt v k = k v := by
  cases v with
  | ofNat n => cases n <;> rfl
  | negSucc n => cases n <;> rfl

private theorem withStrictHybVec_eq {α : Type} (xs : List Int) (k : List Int → α) :
    withStrictHybVec xs k = k xs := by
  unfold withStrictHybVec
  dsimp only
  rw [forceShortVec_eq]
  cases xs <;> rfl

private theorem subNatNat_eq_sub_hyb (p n : Nat) :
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

private theorem natAbs_mul_self_eq_hyb (s : Int) :
    Int.ofNat (Nat.mul s.natAbs s.natAbs) = Int.mul s s := by
  cases s with
  | ofNat a =>
    change ((a * a : Nat) : Int) = (a : Int) * (a : Int)
    exact Int.natCast_mul a a
  | negSucc a =>
    change (((a + 1) * (a + 1) : Nat) : Int) =
      (-(((a + 1 : Nat) : Int))) * (-(((a + 1 : Nat) : Int)))
    rw [Int.natCast_mul, Int.neg_mul_neg]

private theorem eq_of_vecOfList_eq_hyb {k : Nat} (xs ys : List Int)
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
          funext j
          exact congrFun h ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩
        rw [h0, ih xs' ys' (Nat.succ.inj hx) (Nat.succ.inj hy) hTail]

private theorem hybDotTail_add (z c : List Int) (acc : Int) :
    hybDotTail z c acc = acc + hybDotTail z c 0 := by
  induction z generalizing c acc with
  | nil =>
    unfold hybDotTail
    exact (Int.add_zero acc).symm
  | cons zv zn ih =>
    cases c with
    | nil =>
      unfold hybDotTail
      exact (Int.add_zero acc).symm
    | cons q cn =>
      change hybDotTail zn cn (acc + q * zv) = acc + hybDotTail zn cn (0 + q * zv)
      rw [ih cn (acc + q * zv), ih cn (0 + q * zv)]
      omega

private theorem hybDotTail_eq_dot {d : Nat} (z c : List Int)
    (hz : z.length = d) (hc : c.length = d) :
    hybDotTail z c 0 = dot (vecOfList d c) (vecOfList d z) := by
  induction d generalizing z c with
  | zero =>
    cases z with
    | nil => rfl
    | cons _ _ => nomatch hz
  | succ n ih =>
    cases z with
    | nil => nomatch hz
    | cons zv zn =>
      cases c with
      | nil => nomatch hc
      | cons q cn =>
        change hybDotTail zn cn (0 + q * zv) = q * zv + dot (vecOfList n cn) (vecOfList n zn)
        rw [hybDotTail_add, Int.zero_add, ih zn cn (Nat.succ.inj hz) (Nat.succ.inj hc)]

private def HybM8NValid (st : HybM8N) : Prop :=
  HybM8N.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ =>
    c0.length = z.length ∧ c1.length = z.length ∧ c2.length = z.length ∧ c3.length = z.length ∧
    c4.length = z.length ∧ c5.length = z.length ∧ c6.length = z.length ∧ c7.length = z.length

private def hybM8NEval (st : HybM8N) : List Int :=
  HybM8N.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
    [
      hybDotTail z c0 (Int.subNatNat p0 n0),
      hybDotTail z c1 (Int.subNatNat p1 n1),
      hybDotTail z c2 (Int.subNatNat p2 n2),
      hybDotTail z c3 (Int.subNatNat p3 n3),
      hybDotTail z c4 (Int.subNatNat p4 n4),
      hybDotTail z c5 (Int.subNatNat p5 n5),
      hybDotTail z c6 (Int.subNatNat p6 n6),
      hybDotTail z c7 (Int.subNatNat p7 n7)
    ]

private theorem mkStrictHybM8N_eq (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat) :
    mkStrictHybM8N z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =
      HybM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 := by
  unfold mkStrictHybM8N
  simp only [strictNatHyb_eq]

private theorem stepPosHybM8_spec {R : HybM8N → Prop} (az : Nat) (q : Int) (p n : Nat)
    (k : Nat → Nat → HybM8N)
    (hk : ∀ p' n',
      Int.subNatNat p' n' = Int.add (Int.subNatNat p n) (Int.mul q (Int.ofNat az)) →
      R (k p' n')) :
    R (stepPosHybM8 az q p n k) := by
  cases q with
  | ofNat aq =>
    unfold stepPosHybM8; dsimp only; apply hk
    rw [subNatNat_eq_sub_hyb, subNatNat_eq_sub_hyb]
    change ((p + az * aq : Nat) : Int) - (n : Int) = (p : Int) - (n : Int) + (aq : Int) * (az : Int)
    rw [Int.natCast_add, Int.natCast_mul, Int.mul_comm (az : Int) (aq : Int)]
    omega
  | negSucc aq =>
    unfold stepPosHybM8; dsimp only; apply hk
    rw [subNatNat_eq_sub_hyb, subNatNat_eq_sub_hyb]
    have hq : Int.mul (Int.negSucc aq) (Int.ofNat az) = -(((aq + 1 : Nat) : Int) * (az : Int)) := by
      change (-(((aq + 1 : Nat) : Int))) * (az : Int) = _
      exact Int.neg_mul ((aq + 1 : Nat) : Int) (az : Int)
    rw [hq]
    change (p : Int) - ((n + az * (aq + 1) : Nat) : Int) =
      (p : Int) - (n : Int) + -(((aq + 1 : Nat) : Int) * (az : Int))
    rw [Int.natCast_add, Int.natCast_mul, Int.mul_comm (az : Int) ((aq + 1 : Nat) : Int)]
    omega

private theorem stepNegHybM8_spec {R : HybM8N → Prop} (az : Nat) (q : Int) (p n : Nat)
    (k : Nat → Nat → HybM8N)
    (hk : ∀ p' n',
      Int.subNatNat p' n' = Int.add (Int.subNatNat p n) (Int.mul q (Int.negSucc az)) →
      R (k p' n')) :
    R (stepNegHybM8 (Nat.succ az) q p n k) := by
  cases q with
  | ofNat aq =>
    unfold stepNegHybM8; dsimp only; apply hk
    rw [subNatNat_eq_sub_hyb, subNatNat_eq_sub_hyb]
    have hq : Int.mul (Int.ofNat aq) (Int.negSucc az) = -((aq : Int) * ((az + 1 : Nat) : Int)) := by
      change (aq : Int) * (-(((az + 1 : Nat) : Int))) = _
      exact Int.mul_neg (aq : Int) ((az + 1 : Nat) : Int)
    rw [hq]
    change (p : Int) - ((n + (az + 1) * aq : Nat) : Int) =
      (p : Int) - (n : Int) + -((aq : Int) * ((az + 1 : Nat) : Int))
    rw [Int.natCast_add, Int.natCast_mul, Int.mul_comm ((az + 1 : Nat) : Int) (aq : Int)]
    omega
  | negSucc aq =>
    unfold stepNegHybM8; dsimp only; apply hk
    rw [subNatNat_eq_sub_hyb, subNatNat_eq_sub_hyb]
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

private theorem hybM8NStep1Raw_spec (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → HybM8N)
    (hst : HybM8NValid (HybM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7))
    (hk : ∀ z' c0' c1' c2' c3' c4' c5' c6' c7'
            p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7',
      HybM8NValid (HybM8N.mk z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7') →
      HybM8NValid (k z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7') ∧
      hybM8NEval (k z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7') =
        hybM8NEval (HybM8N.mk z' c0' c1' c2' c3' c4' c5' c6' c7'
          p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7')) :
    HybM8NValid (hybM8NStep1Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 k) ∧
    hybM8NEval (hybM8NStep1Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 k) =
      hybM8NEval (HybM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7) := by
  cases z with
  | nil =>
    unfold hybM8NStep1Raw; dsimp only; rw [mkStrictHybM8N_eq]
    exact ⟨⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩, rfl⟩
  | cons zv zn =>
    rcases hst with ⟨h0, h1, h2, h3, h4, h5, h6, h7⟩
    cases c0 with | nil => nomatch h0 | cons q0 c0n =>
    cases c1 with | nil => nomatch h1 | cons q1 c1n =>
    cases c2 with | nil => nomatch h2 | cons q2 c2n =>
    cases c3 with | nil => nomatch h3 | cons q3 c3n =>
    cases c4 with | nil => nomatch h4 | cons q4 c4n =>
    cases c5 with | nil => nomatch h5 | cons q5 c5n =>
    cases c6 with | nil => nomatch h6 | cons q6 c6n =>
    cases c7 with | nil => nomatch h7 | cons q7 c7n =>
    cases zv with
    | ofNat az =>
      unfold hybM8NStep1Raw; dsimp only
      let R (st : HybM8N) : Prop :=
        HybM8NValid st ∧
        hybM8NEval st =
          hybM8NEval (HybM8N.mk (Int.ofNat az :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n)
            (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n)
            p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
      change R _
      apply stepPosHybM8_spec; intro p0' n0' hp0
      apply stepPosHybM8_spec; intro p1' n1' hp1
      apply stepPosHybM8_spec; intro p2' n2' hp2
      apply stepPosHybM8_spec; intro p3' n3' hp3
      apply stepPosHybM8_spec; intro p4' n4' hp4
      apply stepPosHybM8_spec; intro p5' n5' hp5
      apply stepPosHybM8_spec; intro p6' n6' hp6
      apply stepPosHybM8_spec; intro p7' n7' hp7
      dsimp only [R]
      rcases hk zn c0n c1n c2n c3n c4n c5n c6n c7n
          p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7'
          ⟨Nat.succ.inj h0, Nat.succ.inj h1, Nat.succ.inj h2, Nat.succ.inj h3,
           Nat.succ.inj h4, Nat.succ.inj h5, Nat.succ.inj h6, Nat.succ.inj h7⟩ with ⟨hKV, hKE⟩
      refine ⟨hKV, ?_⟩
      rw [hKE]; dsimp only [hybM8NEval]; rw [hp0, hp1, hp2, hp3, hp4, hp5, hp6, hp7]; rfl
    | negSucc az =>
      unfold hybM8NStep1Raw; dsimp only
      let R (st : HybM8N) : Prop :=
        HybM8NValid st ∧
        hybM8NEval st =
          hybM8NEval (HybM8N.mk (Int.negSucc az :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n)
            (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n)
            p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
      change R _
      apply stepNegHybM8_spec; intro p0' n0' hp0
      apply stepNegHybM8_spec; intro p1' n1' hp1
      apply stepNegHybM8_spec; intro p2' n2' hp2
      apply stepNegHybM8_spec; intro p3' n3' hp3
      apply stepNegHybM8_spec; intro p4' n4' hp4
      apply stepNegHybM8_spec; intro p5' n5' hp5
      apply stepNegHybM8_spec; intro p6' n6' hp6
      apply stepNegHybM8_spec; intro p7' n7' hp7
      dsimp only [R]
      rcases hk zn c0n c1n c2n c3n c4n c5n c6n c7n
          p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7'
          ⟨Nat.succ.inj h0, Nat.succ.inj h1, Nat.succ.inj h2, Nat.succ.inj h3,
           Nat.succ.inj h4, Nat.succ.inj h5, Nat.succ.inj h6, Nat.succ.inj h7⟩ with ⟨hKV, hKE⟩
      refine ⟨hKV, ?_⟩
      rw [hKE]; dsimp only [hybM8NEval]; rw [hp0, hp1, hp2, hp3, hp4, hp5, hp6, hp7]; rfl

private theorem hybM8NStep2Raw_spec (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → HybM8N)
    (hst : HybM8NValid (HybM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7))
    (hk : ∀ z' c0' c1' c2' c3' c4' c5' c6' c7'
            p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7',
      HybM8NValid (HybM8N.mk z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7') →
      HybM8NValid (k z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7') ∧
      hybM8NEval (k z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7') =
        hybM8NEval (HybM8N.mk z' c0' c1' c2' c3' c4' c5' c6' c7'
          p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7')) :
    HybM8NValid (hybM8NStep2Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 k) ∧
    hybM8NEval (hybM8NStep2Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 k) =
      hybM8NEval (HybM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7) :=
  hybM8NStep1Raw_spec z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 _ hst
    fun z' c0' c1' c2' c3' c4' c5' c6' c7' p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7' hv =>
      hybM8NStep1Raw_spec z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7' k hv hk

private theorem hybM8NStep4Raw_spec (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → HybM8N)
    (hst : HybM8NValid (HybM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7))
    (hk : ∀ z' c0' c1' c2' c3' c4' c5' c6' c7'
            p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7',
      HybM8NValid (HybM8N.mk z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7') →
      HybM8NValid (k z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7') ∧
      hybM8NEval (k z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7') =
        hybM8NEval (HybM8N.mk z' c0' c1' c2' c3' c4' c5' c6' c7'
          p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7')) :
    HybM8NValid (hybM8NStep4Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 k) ∧
    hybM8NEval (hybM8NStep4Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 k) =
      hybM8NEval (HybM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7) :=
  hybM8NStep2Raw_spec z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 _ hst
    fun z' c0' c1' c2' c3' c4' c5' c6' c7' p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7' hv =>
      hybM8NStep2Raw_spec z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7' k hv hk

private theorem hybM8NStep8_spec (st : HybM8N) (hst : HybM8NValid st) :
    HybM8NValid (hybM8NStep8 st) ∧ hybM8NEval (hybM8NStep8 st) = hybM8NEval st := by
  cases st with
  | mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
    exact hybM8NStep4Raw_spec z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 _ hst
      fun z' c0' c1' c2' c3' c4' c5' c6' c7' p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7' hv =>
        hybM8NStep4Raw_spec z' c0' c1' c2' c3' c4' c5' c6' c7'
          p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7' mkStrictHybM8N hv
          fun z'' c0'' c1'' c2'' c3'' c4'' c5'' c6'' c7''
              p0'' n0'' p1'' n1'' p2'' n2'' p3'' n3'' p4'' n4'' p5'' n5'' p6'' n6'' p7'' n7'' hv'' => by
            rw [mkStrictHybM8N_eq]
            exact ⟨hv'', rfl⟩

private theorem chainHybM8N_spec (f g : HybM8N → HybM8N)
    (hf : ∀ s, HybM8NValid s → HybM8NValid (f s) ∧ hybM8NEval (f s) = hybM8NEval s)
    (hg : ∀ s, HybM8NValid s → HybM8NValid (g s) ∧ hybM8NEval (g s) = hybM8NEval s)
    (st : HybM8N) (hst : HybM8NValid st) :
    HybM8NValid (chainHybM8N f g st) ∧ hybM8NEval (chainHybM8N f g st) = hybM8NEval st := by
  cases st with
  | mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
    cases z with
    | nil =>
      unfold chainHybM8N; dsimp only
      exact ⟨⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩, rfl⟩
    | cons zv zn =>
      unfold chainHybM8N; dsimp only
      have hf1 := hf (HybM8N.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7) hst
      cases hfm : f (HybM8N.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7) with
      | mk zm d0 d1 d2 d3 d4 d5 d6 d7 q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7 =>
        rw [hfm] at hf1
        rcases hf1 with ⟨hmV, hmE⟩
        cases zm with
        | nil =>
          dsimp only
          exact ⟨⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩, hmE⟩
        | cons zv2 zmn =>
          dsimp only
          rcases hg (HybM8N.mk (zv2 :: zmn) d0 d1 d2 d3 d4 d5 d6 d7 q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7) hmV
            with ⟨hgV, hgE⟩
          exact ⟨hgV, Eq.trans hgE hmE⟩

private theorem hybProj_eq_colMatTransposeVec {d k : Nat}
    (cols : List (List Int)) (z : List Int)
    (hColsLen : cols.length = k)
    (hColD : ∀ col ∈ cols, col.length = d)
    (hz : z.length = d) :
    hybProj cols z = colMatTransposeVec cols z := by
  unfold hybProj
  cases cols with | nil => rfl | cons c0 r1 =>
  cases r1 with | nil => rfl | cons c1 r2 =>
  cases r2 with | nil => rfl | cons c2 r3 =>
  cases r3 with | nil => rfl | cons c3 r4 =>
  cases r4 with | nil => rfl | cons c4 r5 =>
  cases r5 with | nil => rfl | cons c5 r6 =>
  cases r6 with | nil => rfl | cons c6 r7 =>
  cases r7 with | nil => rfl | cons c7 r8 =>
  cases r8 with
  | cons _ _ => rfl
  | nil =>
    dsimp only
    cases hColsLen
    have hc0 : c0.length = d := hColD c0 (List.Mem.head _)
    have hc1 : c1.length = d := hColD c1 (List.Mem.tail _ (List.Mem.head _))
    have hc2 : c2.length = d := hColD c2 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _)))
    have hc3 : c3.length = d := hColD c3 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _))))
    have hc4 : c4.length = d := hColD c4 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _)))))
    have hc5 : c5.length = d := hColD c5 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _))))))
    have hc6 : c6.length = d := hColD c6 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _)))))))
    have hc7 : c7.length = d := hColD c7 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _))))))))
    have hInitValid : HybM8NValid (HybM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0) :=
      ⟨Eq.trans hc0 hz.symm, Eq.trans hc1 hz.symm, Eq.trans hc2 hz.symm, Eq.trans hc3 hz.symm,
       Eq.trans hc4 hz.symm, Eq.trans hc5 hz.symm, Eq.trans hc6 hz.symm, Eq.trans hc7 hz.symm⟩
    have h8 := hybM8NStep8_spec
    have h16 := chainHybM8N_spec hybM8NStep8 hybM8NStep8 h8 h8
    have h32 := chainHybM8N_spec hybM8NRun16 hybM8NRun16 h16 h16
    have h64 := chainHybM8N_spec hybM8NRun32 hybM8NRun32 h32 h32
    have h128 := chainHybM8N_spec hybM8NRun64 hybM8NRun64 h64 h64
    have h256 := chainHybM8N_spec hybM8NRun128 hybM8NRun128 h128 h128
    have h512 := chainHybM8N_spec hybM8NRun256 hybM8NRun256 h256 h256
    have h1024 := chainHybM8N_spec hybM8NRun512 hybM8NRun512 h512 h512
    have h2048 := chainHybM8N_spec hybM8NRun1024 hybM8NRun1024 h1024 h1024
    have h4096 := chainHybM8N_spec hybM8NRun2048 hybM8NRun2048 h2048 h2048
    have hRunEq :
        hybM8NEval (hybM8NRun4096 (HybM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0)) =
          hybM8NEval (HybM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0) :=
      (h4096 (HybM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0) hInitValid).2
    cases hr : hybM8NRun4096 (HybM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0) with
    | mk zRem d0 d1 d2 d3 d4 d5 d6 d7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
      dsimp only
      rw [forceShortVec_eq]
      rw [hr] at hRunEq
      dsimp only [hybM8NEval] at hRunEq
      rw [hRunEq]
      change [hybDotTail z c0 0, hybDotTail z c1 0, hybDotTail z c2 0, hybDotTail z c3 0,
              hybDotTail z c4 0, hybDotTail z c5 0, hybDotTail z c6 0, hybDotTail z c7 0] =
        colMatTransposeVec [c0, c1, c2, c3, c4, c5, c6, c7] z
      rw [hybDotTail_eq_dot z c0 hz hc0, hybDotTail_eq_dot z c1 hz hc1,
          hybDotTail_eq_dot z c2 hz hc2, hybDotTail_eq_dot z c3 hz hc3,
          hybDotTail_eq_dot z c4 hz hc4, hybDotTail_eq_dot z c5 hz hc5,
          hybDotTail_eq_dot z c6 hz hc6, hybDotTail_eq_dot z c7 hz hc7]
      have hRhsLen : (colMatTransposeVec [c0, c1, c2, c3, c4, c5, c6, c7] z).length = 8 :=
        colMatTransposeVec_length [c0, c1, c2, c3, c4, c5, c6, c7] z
      apply eq_of_vecOfList_eq_hyb (k := 8) _ _ rfl hRhsLen
      rw [colMatTransposeVec_eq_matVec_transpose (d := d) (k := 8)
            [c0, c1, c2, c3, c4, c5, c6, c7] z rfl hColD hz]
      funext ⟨idx, isLt⟩
      cases idx with | zero => rfl | succ idx =>
      cases idx with | zero => rfl | succ idx =>
      cases idx with | zero => rfl | succ idx =>
      cases idx with | zero => rfl | succ idx =>
      cases idx with | zero => rfl | succ idx =>
      cases idx with | zero => rfl | succ idx =>
      cases idx with | zero => rfl | succ idx =>
      cases idx with | zero => rfl | succ idx =>
      omega

private def HybNN8Valid (st : HybNN8) : Prop :=
  HybNN8.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 _ =>
    c0.length = z.length ∧ c1.length = z.length ∧ c2.length = z.length ∧ c3.length = z.length ∧
    c4.length = z.length ∧ c5.length = z.length ∧ c6.length = z.length ∧ c7.length = z.length

private def hybNN8Eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : HybNN8) : Int :=
  HybNN8.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    hybNN8SlowTail s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 (Int.ofNat acc)

private theorem mkStrictHybNN8_eq (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (v : Nat) :
    mkStrictHybNN8 z c0 c1 c2 c3 c4 c5 c6 c7 v = HybNN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 v := by
  unfold mkStrictHybNN8
  rw [strictNatHyb_eq]

private theorem termPNHyb_spec {R : HybNN8 → Prop} (c x : Int) (p n : Nat)
    (k : Nat → Nat → HybNN8)
    (hk : ∀ p' n',
      Int.subNatNat p' n' = Int.subNatNat p n + c * x →
      R (k p' n')) :
    R (termPNHyb c x p n k) := by
  cases c with
  | ofNat ac =>
    cases x with
    | ofNat ax =>
      unfold termPNHyb; dsimp only; apply hk
      rw [subNatNat_eq_sub_hyb, subNatNat_eq_sub_hyb]
      change ((p + ac * ax : Nat) : Int) - (n : Int) = (p : Int) - (n : Int) + (ac : Int) * (ax : Int)
      rw [Int.natCast_add, Int.natCast_mul]; omega
    | negSucc ax =>
      unfold termPNHyb; dsimp only; apply hk
      rw [subNatNat_eq_sub_hyb, subNatNat_eq_sub_hyb]
      have hx : Int.ofNat ac * Int.negSucc ax = -((ac : Int) * ((ax + 1 : Nat) : Int)) := by
        change (ac : Int) * (-(((ax + 1 : Nat) : Int))) = _
        exact Int.mul_neg (ac : Int) ((ax + 1 : Nat) : Int)
      rw [hx]
      change (p : Int) - ((n + ac * (ax + 1) : Nat) : Int) =
        (p : Int) - (n : Int) + -((ac : Int) * ((ax + 1 : Nat) : Int))
      rw [Int.natCast_add, Int.natCast_mul]; omega
  | negSucc ac =>
    cases x with
    | ofNat ax =>
      unfold termPNHyb; dsimp only; apply hk
      rw [subNatNat_eq_sub_hyb, subNatNat_eq_sub_hyb]
      have hx : Int.negSucc ac * Int.ofNat ax = -(((ac + 1 : Nat) : Int) * (ax : Int)) := by
        change (-(((ac + 1 : Nat) : Int))) * (ax : Int) = _
        exact Int.neg_mul ((ac + 1 : Nat) : Int) (ax : Int)
      rw [hx]
      change (p : Int) - ((n + (ac + 1) * ax : Nat) : Int) =
        (p : Int) - (n : Int) + -(((ac + 1 : Nat) : Int) * (ax : Int))
      rw [Int.natCast_add, Int.natCast_mul]; omega
    | negSucc ax =>
      unfold termPNHyb; dsimp only; apply hk
      rw [subNatNat_eq_sub_hyb, subNatNat_eq_sub_hyb]
      have hx : Int.negSucc ac * Int.negSucc ax = ((ac + 1 : Nat) : Int) * ((ax + 1 : Nat) : Int) := by
        change (-(((ac + 1 : Nat) : Int))) * (-(((ax + 1 : Nat) : Int))) = _
        exact Int.neg_mul_neg ((ac + 1 : Nat) : Int) ((ax + 1 : Nat) : Int)
      rw [hx]
      change ((p + (ac + 1) * (ax + 1) : Nat) : Int) - (n : Int) =
        (p : Int) - (n : Int) + ((ac + 1 : Nat) : Int) * ((ax + 1 : Nat) : Int)
      rw [Int.natCast_add, Int.natCast_mul]; omega

private theorem absDiff_sq_eq_sub_sq_hyb (p n : Nat) :
    (((p - n) + (n - p) : Nat) : Int) * (((p - n) + (n - p) : Nat) : Int) =
      (Int.subNatNat p n) * (Int.subNatNat p n) := by
  rw [subNatNat_eq_sub_hyb]
  if h : n ≤ p then
    have h1 : n - p = 0 := by omega
    have h2 : (((p - n) + 0 : Nat) : Int) = (p : Int) - (n : Int) := by omega
    rw [h1, h2]
  else
    have h1 : p - n = 0 := by omega
    have h2 : ((0 + (n - p) : Nat) : Int) = -((p : Int) - (n : Int)) := by omega
    rw [h1, h2, Int.neg_mul_neg]

private theorem hybNN8Step1Raw_spec (s2Nat : Nat) (u0 u1 u2 u3 u4 u5 u6 u7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Nat → HybNN8)
    (hst : HybNN8Valid (HybNN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 acc))
    (hk : ∀ z' c0' c1' c2' c3' c4' c5' c6' c7' acc',
      HybNN8Valid (HybNN8.mk z' c0' c1' c2' c3' c4' c5' c6' c7' acc') →
      HybNN8Valid (k z' c0' c1' c2' c3' c4' c5' c6' c7' acc') ∧
      hybNN8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 (k z' c0' c1' c2' c3' c4' c5' c6' c7' acc') =
        hybNN8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 (HybNN8.mk z' c0' c1' c2' c3' c4' c5' c6' c7' acc')) :
    HybNN8Valid (hybNN8Step1Raw s2Nat (-u0) (-u1) (-u2) (-u3) (-u4) (-u5) (-u6) (-u7) z c0 c1 c2 c3 c4 c5 c6 c7 acc k) ∧
    hybNN8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7
        (hybNN8Step1Raw s2Nat (-u0) (-u1) (-u2) (-u3) (-u4) (-u5) (-u6) (-u7) z c0 c1 c2 c3 c4 c5 c6 c7 acc k) =
      hybNN8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 (HybNN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 acc) := by
  cases z with
  | nil =>
    unfold hybNN8Step1Raw; dsimp only; rw [mkStrictHybNN8_eq]
    exact ⟨⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩, rfl⟩
  | cons zv zn =>
    rcases hst with ⟨h0, h1, h2, h3, h4, h5, h6, h7⟩
    cases c0 with | nil => nomatch h0 | cons q0 c0n =>
    cases c1 with | nil => nomatch h1 | cons q1 c1n =>
    cases c2 with | nil => nomatch h2 | cons q2 c2n =>
    cases c3 with | nil => nomatch h3 | cons q3 c3n =>
    cases c4 with | nil => nomatch h4 | cons q4 c4n =>
    cases c5 with | nil => nomatch h5 | cons q5 c5n =>
    cases c6 with | nil => nomatch h6 | cons q6 c6n =>
    cases c7 with | nil => nomatch h7 | cons q7 c7n =>
    cases zv with
    | ofNat az =>
      unfold hybNN8Step1Raw; dsimp only
      let R (st : HybNN8) : Prop :=
        HybNN8Valid st ∧
        hybNN8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 st =
          hybNN8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7
            (HybNN8.mk (Int.ofNat az :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n)
              (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) acc)
      change R _
      apply termPNHyb_spec; intro p1 n1 e1
      apply termPNHyb_spec; intro p2 n2 e2
      apply termPNHyb_spec; intro p3 n3 e3
      apply termPNHyb_spec; intro p4 n4 e4
      apply termPNHyb_spec; intro p5 n5 e5
      apply termPNHyb_spec; intro p6 n6 e6
      apply termPNHyb_spec; intro p7 n7 e7
      apply termPNHyb_spec; intro p8 n8 e8
      dsimp only [R]
      rcases hk zn c0n c1n c2n c3n c4n c5n c6n c7n _
          ⟨Nat.succ.inj h0, Nat.succ.inj h1, Nat.succ.inj h2, Nat.succ.inj h3,
           Nat.succ.inj h4, Nat.succ.inj h5, Nat.succ.inj h6, Nat.succ.inj h7⟩ with ⟨hKV, hKE⟩
      refine ⟨hKV, ?_⟩
      rw [hKE]
      dsimp only [hybNN8Eval, hybNN8SlowTail, headIntHyb, tailIntHyb]
      have hBase : Int.subNatNat (Nat.mul s2Nat az) 0 = Int.ofNat s2Nat * Int.ofNat az := by
        rw [subNatNat_eq_sub_hyb]
        change ((s2Nat * az : Nat) : Int) - 0 = (s2Nat : Int) * (az : Int)
        rw [Int.natCast_mul]; omega
      have hDiffEq :
          Int.subNatNat p8 n8 =
            Int.ofNat s2Nat * Int.ofNat az -
              (u0 * q0 + u1 * q1 + u2 * q2 + u3 * q3 + u4 * q4 + u5 * q5 + u6 * q6 + u7 * q7) := by
        rw [e8, e7, e6, e5, e4, e3, e2, e1, hBase]
        rw [Int.neg_mul, Int.neg_mul, Int.neg_mul, Int.neg_mul,
            Int.neg_mul, Int.neg_mul, Int.neg_mul, Int.neg_mul]
        omega
      have hAccEq :
          Int.ofNat (Nat.add acc (Nat.mul (Nat.add (Nat.sub p8 n8) (Nat.sub n8 p8))
                                          (Nat.add (Nat.sub p8 n8) (Nat.sub n8 p8)))) =
            Int.ofNat acc +
              (Int.ofNat s2Nat * Int.ofNat az -
                (u0 * q0 + u1 * q1 + u2 * q2 + u3 * q3 + u4 * q4 + u5 * q5 + u6 * q6 + u7 * q7)) *
              (Int.ofNat s2Nat * Int.ofNat az -
                (u0 * q0 + u1 * q1 + u2 * q2 + u3 * q3 + u4 * q4 + u5 * q5 + u6 * q6 + u7 * q7)) := by
        change ((acc + ((p8 - n8) + (n8 - p8)) * ((p8 - n8) + (n8 - p8)) : Nat) : Int) = _
        rw [Int.natCast_add, Int.natCast_mul, absDiff_sq_eq_sub_sq_hyb, hDiffEq]; rfl
      rw [hAccEq]
    | negSucc az =>
      unfold hybNN8Step1Raw; dsimp only
      let R (st : HybNN8) : Prop :=
        HybNN8Valid st ∧
        hybNN8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 st =
          hybNN8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7
            (HybNN8.mk (Int.negSucc az :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n)
              (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) acc)
      change R _
      apply termPNHyb_spec; intro p1 n1 e1
      apply termPNHyb_spec; intro p2 n2 e2
      apply termPNHyb_spec; intro p3 n3 e3
      apply termPNHyb_spec; intro p4 n4 e4
      apply termPNHyb_spec; intro p5 n5 e5
      apply termPNHyb_spec; intro p6 n6 e6
      apply termPNHyb_spec; intro p7 n7 e7
      apply termPNHyb_spec; intro p8 n8 e8
      dsimp only [R]
      rcases hk zn c0n c1n c2n c3n c4n c5n c6n c7n _
          ⟨Nat.succ.inj h0, Nat.succ.inj h1, Nat.succ.inj h2, Nat.succ.inj h3,
           Nat.succ.inj h4, Nat.succ.inj h5, Nat.succ.inj h6, Nat.succ.inj h7⟩ with ⟨hKV, hKE⟩
      refine ⟨hKV, ?_⟩
      rw [hKE]
      dsimp only [hybNN8Eval, hybNN8SlowTail, headIntHyb, tailIntHyb]
      have hBase : Int.subNatNat 0 (Nat.mul s2Nat (Nat.succ az)) = Int.ofNat s2Nat * Int.negSucc az := by
        rw [subNatNat_eq_sub_hyb]
        have hm : Int.ofNat s2Nat * Int.negSucc az = -((s2Nat : Int) * ((az + 1 : Nat) : Int)) := by
          change (s2Nat : Int) * (-(((az + 1 : Nat) : Int))) = _
          exact Int.mul_neg (s2Nat : Int) ((az + 1 : Nat) : Int)
        rw [hm]
        change (0 : Int) - ((s2Nat * (az + 1) : Nat) : Int) = -((s2Nat : Int) * ((az + 1 : Nat) : Int))
        rw [Int.natCast_mul]; omega
      have hDiffEq :
          Int.subNatNat p8 n8 =
            Int.ofNat s2Nat * Int.negSucc az -
              (u0 * q0 + u1 * q1 + u2 * q2 + u3 * q3 + u4 * q4 + u5 * q5 + u6 * q6 + u7 * q7) := by
        rw [e8, e7, e6, e5, e4, e3, e2, e1, hBase]
        rw [Int.neg_mul, Int.neg_mul, Int.neg_mul, Int.neg_mul,
            Int.neg_mul, Int.neg_mul, Int.neg_mul, Int.neg_mul]
        omega
      have hAccEq :
          Int.ofNat (Nat.add acc (Nat.mul (Nat.add (Nat.sub p8 n8) (Nat.sub n8 p8))
                                          (Nat.add (Nat.sub p8 n8) (Nat.sub n8 p8)))) =
            Int.ofNat acc +
              (Int.ofNat s2Nat * Int.negSucc az -
                (u0 * q0 + u1 * q1 + u2 * q2 + u3 * q3 + u4 * q4 + u5 * q5 + u6 * q6 + u7 * q7)) *
              (Int.ofNat s2Nat * Int.negSucc az -
                (u0 * q0 + u1 * q1 + u2 * q2 + u3 * q3 + u4 * q4 + u5 * q5 + u6 * q6 + u7 * q7)) := by
        change ((acc + ((p8 - n8) + (n8 - p8)) * ((p8 - n8) + (n8 - p8)) : Nat) : Int) = _
        rw [Int.natCast_add, Int.natCast_mul, absDiff_sq_eq_sub_sq_hyb, hDiffEq]; rfl
      rw [hAccEq]

private theorem hybNN8Step2Raw_spec (s2Nat : Nat) (u0 u1 u2 u3 u4 u5 u6 u7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Nat → HybNN8)
    (hst : HybNN8Valid (HybNN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 acc))
    (hk : ∀ z' c0' c1' c2' c3' c4' c5' c6' c7' acc',
      HybNN8Valid (HybNN8.mk z' c0' c1' c2' c3' c4' c5' c6' c7' acc') →
      HybNN8Valid (k z' c0' c1' c2' c3' c4' c5' c6' c7' acc') ∧
      hybNN8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 (k z' c0' c1' c2' c3' c4' c5' c6' c7' acc') =
        hybNN8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 (HybNN8.mk z' c0' c1' c2' c3' c4' c5' c6' c7' acc')) :
    HybNN8Valid (hybNN8Step2Raw s2Nat (-u0) (-u1) (-u2) (-u3) (-u4) (-u5) (-u6) (-u7) z c0 c1 c2 c3 c4 c5 c6 c7 acc k) ∧
    hybNN8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7
        (hybNN8Step2Raw s2Nat (-u0) (-u1) (-u2) (-u3) (-u4) (-u5) (-u6) (-u7) z c0 c1 c2 c3 c4 c5 c6 c7 acc k) =
      hybNN8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 (HybNN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 acc) :=
  hybNN8Step1Raw_spec s2Nat u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc _ hst
    fun z' c0' c1' c2' c3' c4' c5' c6' c7' acc' hv =>
      hybNN8Step1Raw_spec s2Nat u0 u1 u2 u3 u4 u5 u6 u7 z' c0' c1' c2' c3' c4' c5' c6' c7' acc' k hv hk

private theorem hybNN8Step4Raw_spec (s2Nat : Nat) (u0 u1 u2 u3 u4 u5 u6 u7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Nat → HybNN8)
    (hst : HybNN8Valid (HybNN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 acc))
    (hk : ∀ z' c0' c1' c2' c3' c4' c5' c6' c7' acc',
      HybNN8Valid (HybNN8.mk z' c0' c1' c2' c3' c4' c5' c6' c7' acc') →
      HybNN8Valid (k z' c0' c1' c2' c3' c4' c5' c6' c7' acc') ∧
      hybNN8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 (k z' c0' c1' c2' c3' c4' c5' c6' c7' acc') =
        hybNN8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 (HybNN8.mk z' c0' c1' c2' c3' c4' c5' c6' c7' acc')) :
    HybNN8Valid (hybNN8Step4Raw s2Nat (-u0) (-u1) (-u2) (-u3) (-u4) (-u5) (-u6) (-u7) z c0 c1 c2 c3 c4 c5 c6 c7 acc k) ∧
    hybNN8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7
        (hybNN8Step4Raw s2Nat (-u0) (-u1) (-u2) (-u3) (-u4) (-u5) (-u6) (-u7) z c0 c1 c2 c3 c4 c5 c6 c7 acc k) =
      hybNN8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 (HybNN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 acc) :=
  hybNN8Step2Raw_spec s2Nat u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc _ hst
    fun z' c0' c1' c2' c3' c4' c5' c6' c7' acc' hv =>
      hybNN8Step2Raw_spec s2Nat u0 u1 u2 u3 u4 u5 u6 u7 z' c0' c1' c2' c3' c4' c5' c6' c7' acc' k hv hk

private theorem hybNN8Step8Raw_spec (s2Nat : Nat) (u0 u1 u2 u3 u4 u5 u6 u7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Nat → HybNN8)
    (hst : HybNN8Valid (HybNN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 acc))
    (hk : ∀ z' c0' c1' c2' c3' c4' c5' c6' c7' acc',
      HybNN8Valid (HybNN8.mk z' c0' c1' c2' c3' c4' c5' c6' c7' acc') →
      HybNN8Valid (k z' c0' c1' c2' c3' c4' c5' c6' c7' acc') ∧
      hybNN8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 (k z' c0' c1' c2' c3' c4' c5' c6' c7' acc') =
        hybNN8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 (HybNN8.mk z' c0' c1' c2' c3' c4' c5' c6' c7' acc')) :
    HybNN8Valid (hybNN8Step8Raw s2Nat (-u0) (-u1) (-u2) (-u3) (-u4) (-u5) (-u6) (-u7) z c0 c1 c2 c3 c4 c5 c6 c7 acc k) ∧
    hybNN8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7
        (hybNN8Step8Raw s2Nat (-u0) (-u1) (-u2) (-u3) (-u4) (-u5) (-u6) (-u7) z c0 c1 c2 c3 c4 c5 c6 c7 acc k) =
      hybNN8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 (HybNN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 acc) :=
  hybNN8Step4Raw_spec s2Nat u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc _ hst
    fun z' c0' c1' c2' c3' c4' c5' c6' c7' acc' hv =>
      hybNN8Step4Raw_spec s2Nat u0 u1 u2 u3 u4 u5 u6 u7 z' c0' c1' c2' c3' c4' c5' c6' c7' acc' k hv hk

private theorem hybNN8Step16_spec (s2Nat : Nat) (u0 u1 u2 u3 u4 u5 u6 u7 : Int)
    (st : HybNN8) (hst : HybNN8Valid st) :
    HybNN8Valid (hybNN8Step16 s2Nat (-u0) (-u1) (-u2) (-u3) (-u4) (-u5) (-u6) (-u7) st) ∧
    hybNN8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7
        (hybNN8Step16 s2Nat (-u0) (-u1) (-u2) (-u3) (-u4) (-u5) (-u6) (-u7) st) =
      hybNN8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 st := by
  cases st with
  | mk z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    exact hybNN8Step8Raw_spec s2Nat u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc _ hst
      fun z' c0' c1' c2' c3' c4' c5' c6' c7' acc' hv =>
        hybNN8Step8Raw_spec s2Nat u0 u1 u2 u3 u4 u5 u6 u7 z' c0' c1' c2' c3' c4' c5' c6' c7' acc' mkStrictHybNN8 hv
          fun z'' c0'' c1'' c2'' c3'' c4'' c5'' c6'' c7'' acc'' hv'' => by
            rw [mkStrictHybNN8_eq]; exact ⟨hv'', rfl⟩

private theorem chainHybNN8_spec (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (f g : HybNN8 → HybNN8)
    (hf : ∀ s, HybNN8Valid s → HybNN8Valid (f s) ∧ hybNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (f s) = hybNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 s)
    (hg : ∀ s, HybNN8Valid s → HybNN8Valid (g s) ∧ hybNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (g s) = hybNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 s)
    (st : HybNN8) (hst : HybNN8Valid st) :
    HybNN8Valid (chainHybNN8 f g st) ∧
    hybNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (chainHybNN8 f g st) = hybNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 st := by
  cases st with
  | mk z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    cases z with
    | nil =>
      unfold chainHybNN8; dsimp only
      exact ⟨⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩, rfl⟩
    | cons zv zn =>
      unfold chainHybNN8; dsimp only
      have hf1 := hf (HybNN8.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 acc) hst
      cases hfm : f (HybNN8.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 acc) with
      | mk zm d0 d1 d2 d3 d4 d5 d6 d7 accMid =>
        rw [hfm] at hf1
        rcases hf1 with ⟨hmV, hmE⟩
        cases zm with
        | nil =>
          dsimp only
          exact ⟨⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩, hmE⟩
        | cons zv2 zmn =>
          dsimp only
          rcases hg (HybNN8.mk (zv2 :: zmn) d0 d1 d2 d3 d4 d5 d6 d7 accMid) hmV with ⟨hgV, hgE⟩
          exact ⟨hgV, Eq.trans hgE hmE⟩

private theorem hybNN8SlowTail_eq_finSum {d : Nat}
    (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Int)
    (hz : z.length = d)
    (hc0 : c0.length = d) (hc1 : c1.length = d) (hc2 : c2.length = d) (hc3 : c3.length = d)
    (hc4 : c4.length = d) (hc5 : c5.length = d) (hc6 : c6.length = d) (hc7 : c7.length = d) :
    hybNN8SlowTail s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc =
      acc + normSq
        (vecSub
          (vecScale s2 (vecOfList d z))
          (matVec (matOfCols d 8 [c0, c1, c2, c3, c4, c5, c6, c7])
            (vecOfList 8 [u0, u1, u2, u3, u4, u5, u6, u7]))) := by
  induction d generalizing z c0 c1 c2 c3 c4 c5 c6 c7 acc with
  | zero =>
    cases z with
    | cons _ _ => nomatch hz
    | nil =>
      change acc = acc + 0
      omega
  | succ n ih =>
    cases z with | nil => nomatch hz | cons zv zn =>
    cases c0 with | nil => nomatch hc0 | cons q0 c0n =>
    cases c1 with | nil => nomatch hc1 | cons q1 c1n =>
    cases c2 with | nil => nomatch hc2 | cons q2 c2n =>
    cases c3 with | nil => nomatch hc3 | cons q3 c3n =>
    cases c4 with | nil => nomatch hc4 | cons q4 c4n =>
    cases c5 with | nil => nomatch hc5 | cons q5 c5n =>
    cases c6 with | nil => nomatch hc6 | cons q6 c6n =>
    cases c7 with | nil => nomatch hc7 | cons q7 c7n =>
    unfold hybNN8SlowTail
    dsimp only [headIntHyb, tailIntHyb]
    rw [ih zn c0n c1n c2n c3n c4n c5n c6n c7n _
          (Nat.succ.inj hz)
          (Nat.succ.inj hc0) (Nat.succ.inj hc1) (Nat.succ.inj hc2) (Nat.succ.inj hc3)
          (Nat.succ.inj hc4) (Nat.succ.inj hc5) (Nat.succ.inj hc6) (Nat.succ.inj hc7)]
    let tailNorm := normSq
      (vecSub
        (vecScale s2 (vecOfList n zn))
        (matVec (matOfCols n 8 [c0n, c1n, c2n, c3n, c4n, c5n, c6n, c7n])
          (vecOfList 8 [u0, u1, u2, u3, u4, u5, u6, u7])))
    let rFast := s2 * zv - (u0 * q0 + u1 * q1 + u2 * q2 + u3 * q3 + u4 * q4 + u5 * q5 + u6 * q6 + u7 * q7)
    let rCanon := s2 * zv - (q0 * u0 + (q1 * u1 + (q2 * u2 + (q3 * u3 + (q4 * u4 + (q5 * u5 + (q6 * u6 + (q7 * u7 + 0))))))))
    change (acc + rFast * rFast) + tailNorm = acc + (rCanon * rCanon + tailNorm)
    have hR : rFast = rCanon := by
      dsimp only [rFast, rCanon]
      rw [Int.mul_comm q0 u0, Int.mul_comm q1 u1, Int.mul_comm q2 u2, Int.mul_comm q3 u3,
          Int.mul_comm q4 u4, Int.mul_comm q5 u5, Int.mul_comm q6 u6, Int.mul_comm q7 u7]
      omega
    rw [hR]
    omega

private theorem hybNullSqGivenU2_eq {d2 k : Nat}
    (s : Int) (qCols : List (List Int)) (z2 : List Int)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hz2 : z2.length = d2) :
    hybNullSqGivenU2 s qCols z2 (colMatTransposeVec qCols z2) =
      NullResidualSq s (matOfCols d2 k qCols) (vecOfList d2 z2) := by
  unfold hybNullSqGivenU2
  rw [strictNatHyb_eq]
  generalize hu : colMatTransposeVec qCols z2 = u
  cases qCols with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons c0 r1 =>
  cases r1 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons c1 r2 =>
  cases r2 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons c2 r3 =>
  cases r3 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons c3 r4 =>
  cases r4 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons c4 r5 =>
  cases r5 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons c5 r6 =>
  cases r6 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons c6 r7 =>
  cases r7 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons c7 r8 =>
  cases r8 with
  | cons _ _ => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2
  | nil =>
    dsimp only
    cases u with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons u0 w1 =>
    cases w1 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons u1 w2 =>
    cases w2 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons u2 w3 =>
    cases w3 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons u3 w4 =>
    cases w4 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons u4 w5 =>
    cases w5 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons u5 w6 =>
    cases w6 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons u6 w7 =>
    cases w7 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons u7 w8 =>
    cases w8 with
    | cons _ _ => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2
    | nil =>
      dsimp only
      simp only [strictInt_eq_hyb]
      cases hqLen
      have hc0 : c0.length = d2 := hqD2 c0 (List.Mem.head _)
      have hc1 : c1.length = d2 := hqD2 c1 (List.Mem.tail _ (List.Mem.head _))
      have hc2 : c2.length = d2 := hqD2 c2 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _)))
      have hc3 : c3.length = d2 := hqD2 c3 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _))))
      have hc4 : c4.length = d2 := hqD2 c4 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _)))))
      have hc5 : c5.length = d2 := hqD2 c5 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _))))))
      have hc6 : c6.length = d2 := hqD2 c6 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _)))))))
      have hc7 : c7.length = d2 := hqD2 c7 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _))))))))
      let s2Nat := Nat.mul s.natAbs s.natAbs
      have hInitValid : HybNN8Valid (HybNN8.mk z2 c0 c1 c2 c3 c4 c5 c6 c7 0) :=
        ⟨Eq.trans hc0 hz2.symm, Eq.trans hc1 hz2.symm, Eq.trans hc2 hz2.symm, Eq.trans hc3 hz2.symm,
         Eq.trans hc4 hz2.symm, Eq.trans hc5 hz2.symm, Eq.trans hc6 hz2.symm, Eq.trans hc7 hz2.symm⟩
      have h16 := hybNN8Step16_spec s2Nat u0 u1 u2 u3 u4 u5 u6 u7
      have h32 := chainHybNN8_spec (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 _ _ h16 h16
      have h64 := chainHybNN8_spec (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 _ _ h32 h32
      have h128 := chainHybNN8_spec (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 _ _ h64 h64
      have h256 := chainHybNN8_spec (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 _ _ h128 h128
      have h512 := chainHybNN8_spec (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 _ _ h256 h256
      have h1024 := chainHybNN8_spec (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 _ _ h512 h512
      have h2048 := chainHybNN8_spec (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 _ _ h1024 h1024
      have h4096 := chainHybNN8_spec (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 _ _ h2048 h2048
      have hNegDef : ∀ x : Int, Int.neg x = -x := fun _ => rfl
      simp only [hNegDef]
      have hRunEq :
          hybNN8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7
            (hybNN8Run4096 s2Nat (-u0) (-u1) (-u2) (-u3) (-u4) (-u5) (-u6) (-u7)
              (HybNN8.mk z2 c0 c1 c2 c3 c4 c5 c6 c7 0)) =
          hybNN8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7
            (HybNN8.mk z2 c0 c1 c2 c3 c4 c5 c6 c7 0) :=
        (h4096 (HybNN8.mk z2 c0 c1 c2 c3 c4 c5 c6 c7 0) hInitValid).2
      refine Eq.trans hRunEq ?_
      dsimp only [hybNN8Eval]
      rw [natAbs_mul_self_eq_hyb s]
      change hybNN8SlowTail (s * s) u0 u1 u2 u3 u4 u5 u6 u7 z2 c0 c1 c2 c3 c4 c5 c6 c7 0 =
        NullResidualSq s (matOfCols d2 8 [c0, c1, c2, c3, c4, c5, c6, c7]) (vecOfList d2 z2)
      rw [hybNN8SlowTail_eq_finSum (s * s) u0 u1 u2 u3 u4 u5 u6 u7
            z2 c0 c1 c2 c3 c4 c5 c6 c7 0 hz2 hc0 hc1 hc2 hc3 hc4 hc5 hc6 hc7,
          Int.zero_add, ← hu,
          colMatTransposeVec_eq_matVec_transpose (d := d2) (k := 8)
            [c0, c1, c2, c3, c4, c5, c6, c7] z2 rfl hqD2 hz2]
      rfl

private theorem hybInSpanShiftSqGivenU2_eq {d2 rSpan k : Nat}
    (wSpanRows : List (List Int)) (muSpan : List Int) (sSpan : Int)
    (qCols : List (List Int)) (z2 : List Int)
    (hwSpanLen : wSpanRows.length = rSpan) (hwSpanK : ∀ row ∈ wSpanRows, row.length = k)
    (hMu : muSpan.length = k)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hz2 : z2.length = d2) :
    hybInSpanShiftSqGivenU2 wSpanRows muSpan sSpan (colMatTransposeVec qCols z2) =
      InSpanShiftSq
        (matOfRows rSpan k wSpanRows) (vecOfList k muSpan) sSpan
        (matOfCols d2 k qCols) (vecOfList d2 z2) := by
  unfold hybInSpanShiftSqGivenU2 InSpanShiftSq
  dsimp only
  rw [forceShortVec_eq]
  have hu2Len : (colMatTransposeVec qCols z2).length = k := by
    rw [colMatTransposeVec_length]; exact hqLen
  have hScaleLen : (listScale sSpan (colMatTransposeVec qCols z2)).length = k := by
    rw [listScale_length]; exact hu2Len
  have hDiffLen : (listSub (listScale sSpan (colMatTransposeVec qCols z2)) muSpan).length = k :=
    listSub_length _ muSpan hScaleLen hMu
  have hRowLen :
      (rowMatVec wSpanRows (listSub (listScale sSpan (colMatTransposeVec qCols z2)) muSpan)).length =
        rSpan := by
    rw [rowMatVec_length]; exact hwSpanLen
  rw [listNormSq_eq_normSq _ hRowLen,
      rowMatVec_eq_matVec wSpanRows _ hwSpanLen hwSpanK hDiffLen,
      listSub_eq_vecSub _ muSpan hScaleLen hMu,
      listScale_eq_vecScale sSpan _ hu2Len,
      colMatTransposeVec_eq_matVec_transpose qCols z2 hqLen hqD2 hz2]
  rfl

/-- Soundness of `fastMultiSlotInSpanCheck` across all `slot : Fin L`. -/
theorem fastMultiSlotInSpanCheck_sound {L d2 rSpan k : Nat}
    (wSpanRows : List (List Int)) (muSpan : List Int) (sSpan : Int)
    (qCols : List (List Int)) (epsSpanSq : Int) (z2Slots : List (List Int))
    (hwSpanLen : wSpanRows.length = rSpan) (hwSpanK : ∀ row ∈ wSpanRows, row.length = k)
    (hMu : muSpan.length = k)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hzLen : z2Slots.length = L) (hzD2 : ∀ z2 ∈ z2Slots, z2.length = d2)
    (hCheck : fastMultiSlotInSpanCheck wSpanRows muSpan sSpan qCols epsSpanSq z2Slots = true) :
    ∀ slot : Fin L,
      InSpanShiftSq
        (matOfRows rSpan k wSpanRows) (vecOfList k muSpan) sSpan
        (matOfCols d2 k qCols)
        (vecOfList d2 (listGetRow z2Slots slot.val)) ≤ epsSpanSq := by
  induction L generalizing z2Slots with
  | zero =>
    intro slot
    exact absurd slot.isLt (Nat.not_lt_zero slot.val)
  | succ n ih =>
    cases z2Slots with
    | nil => nomatch hzLen
    | cons z0 zRest =>
      unfold fastMultiSlotInSpanCheck at hCheck
      rw [withStrictHybVec_eq] at hCheck
      rw [Bool.and_eq_true, decide_eq_true_eq] at hCheck
      rcases hCheck with ⟨h0, hRest⟩
      intro ⟨idx, isLt⟩
      cases idx with
      | zero =>
        have hz0 : z0.length = d2 := hzD2 z0 (List.Mem.head zRest)
        rw [hybProj_eq_colMatTransposeVec qCols z0 hqLen hqD2 hz0,
            hybInSpanShiftSqGivenU2_eq wSpanRows muSpan sSpan qCols z0
              hwSpanLen hwSpanK hMu hqLen hqD2 hz0] at h0
        exact h0
      | succ j =>
        exact ih zRest
          (Nat.succ.inj hzLen)
          (fun z hz => hzD2 z (List.Mem.tail z0 hz))
          hRest
          ⟨j, Nat.lt_of_succ_lt_succ isLt⟩

private theorem listSubScaled_len_hyb {d : Nat} (acc col : List Int) (c : Int)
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

private theorem listSubScaled_eq_hyb {d : Nat} (acc col : List Int) (c : Int)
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

private theorem subColsScaled_len_hyb {d k : Nat} (cols : List (List Int)) (u acc : List Int)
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
          (listSubScaled_len_hyb acc col c hAcc (hColD col (List.Mem.head cols')))

private theorem subColsScaled_eq_hyb {d k : Nat} (cols : List (List Int)) (u acc : List Int)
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
          listSubScaled_len_hyb acc col c hAcc hCol
        rw [ih cols' u' (listSubScaled acc col c)
              (Nat.succ.inj hColsLen)
              (fun c' hc' => hColD c' (List.Mem.tail col hc'))
              (Nat.succ.inj hu) hNextLen,
            listSubScaled_eq_hyb acc col c hAcc hCol]
        funext i
        change (listGetInt acc i.val - c * listGetInt col i.val) -
            (matVec (matOfCols d n cols') (vecOfList n u')) i =
          listGetInt acc i.val -
            (listGetInt col i.val * c + (matVec (matOfCols d n cols') (vecOfList n u')) i)
        rw [Int.mul_comm c (listGetInt col i.val)]
        omega

private theorem fastDualDecompResidual_len_hyb {r k : Nat}
    (s : Int) (wRows : List (List Int)) (h g : List Int)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hh : h.length = k) (hg : g.length = r) :
    (fastDualDecompResidual s wRows h g).length = k := by
  unfold fastDualDecompResidual
  rw [forceShortVec_eq]
  have hBase : (listScale s h).length = k := by rw [listScale_length]; exact hh
  exact subColsScaled_len_hyb wRows g (listScale s h) hwLen hwK hg hBase

private theorem fastDualDecompResidual_eq_hyb {r k : Nat}
    (s : Int) (wRows : List (List Int)) (h g : List Int)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hh : h.length = k) (hg : g.length = r) :
    vecOfList k (fastDualDecompResidual s wRows h g) =
      dualDecompResidual s (matOfRows r k wRows) (vecOfList k h) (vecOfList r g) := by
  unfold fastDualDecompResidual dualDecompResidual
  rw [forceShortVec_eq]
  have hBase : (listScale s h).length = k := by rw [listScale_length]; exact hh
  rw [subColsScaled_eq_hyb wRows g (listScale s h) hwLen hwK hg hBase,
      listScale_eq_vecScale s h hh]
  rfl

private def optionPassOfDual {k : Nat} (d : DualFirewallDecision k) : Option (Vec k) :=
  match d with
  | .PassQuantized code => some code
  | .AbstainMargin => none
  | .RejectNullAnomaly => none
  | .RejectInSpanShift => none

private theorem fastEvalHybridSingleSlot_eq {d2 r rSpan k : Nat}
    (qCols wRows wSpanRows : List (List Int))
    (muSpan h g : List Int)
    (s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z2 : List Int)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hwSpanLen : wSpanRows.length = rSpan) (hwSpanK : ∀ row ∈ wSpanRows, row.length = k)
    (hMu : muSpan.length = k) (hh : h.length = k) (hg : g.length = r)
    (hz2 : z2.length = d2) :
    Option.map (vecOfList k)
      (fastEvalHybridSingleSlot qCols wRows wSpanRows muSpan h g
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2) =
      optionPassOfDual
        (evaluateDualFirewall
          (matOfCols d2 k qCols) (matOfRows r k wRows) (matOfRows rSpan k wSpanRows)
          (vecOfList k muSpan) (vecOfList k h) (vecOfList r g)
          s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq
          (vecOfList d2 z2)) ∧
    (∀ code,
      fastEvalHybridSingleSlot qCols wRows wSpanRows muSpan h g
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2 = some code →
      code.length = k) := by
  unfold fastEvalHybridSingleSlot evaluateDualFirewall
  dsimp only
  simp only [withStrictHybVec_eq, strictInt_eq_hyb]
  rw [hybProj_eq_colMatTransposeVec qCols z2 hqLen hqD2 hz2,
      hybNullSqGivenU2_eq s qCols z2 hqLen hqD2 hz2]
  split
  · exact ⟨rfl, fun _ hc => by nomatch hc⟩
  · rw [hybInSpanShiftSqGivenU2_eq wSpanRows muSpan sSpan qCols z2
          hwSpanLen hwSpanK hMu hqLen hqD2 hz2]
    split
    · exact ⟨rfl, fun _ hc => by nomatch hc⟩
    · have hu2Len : (colMatTransposeVec qCols z2).length = k := by
        rw [colMatTransposeVec_length]; exact hqLen
      have hu2Eq :
          vecOfList k (colMatTransposeVec qCols z2) =
            projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2) :=
        colMatTransposeVec_eq_matVec_transpose qCols z2 hqLen hqD2 hz2
      have hCodeLen : (listQuantize q (colMatTransposeVec qCols z2)).length = k := by
        rw [listQuantize_length]; exact hu2Len
      have hCodeEq :
          vecOfList k (listQuantize q (colMatTransposeVec qCols z2)) =
            quantizeVec q (projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2)) := by
        rw [listQuantize_eq_quantizeVec q _ hu2Len, hu2Eq]
      have hScaleLen :
          (listScale q (listQuantize q (colMatTransposeVec qCols z2))).length = k := by
        rw [listScale_length]; exact hCodeLen
      have hDotEq :
          listDot h (listScale q (listQuantize q (colMatTransposeVec qCols z2))) =
            dot (vecOfList k h)
              (vecScale q
                (quantizeVec q (projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2)))) := by
        rw [listDot_eq_dot h _ hh hScaleLen, listScale_eq_vecScale q _ hCodeLen, hCodeEq]
      have hrHLen : (fastDualDecompResidual sMah wRows h g).length = k :=
        fastDualDecompResidual_len_hyb sMah wRows h g hwLen hwK hh hg
      have hrHNormEq :
          listNormSq (fastDualDecompResidual sMah wRows h g) =
            normSq (dualDecompResidual sMah (matOfRows r k wRows) (vecOfList k h) (vecOfList r g)) := by
        rw [listNormSq_eq_normSq _ hrHLen,
            fastDualDecompResidual_eq_hyb sMah wRows h g hwLen hwK hh hg]
      have hgNormEq : listNormSq g = normSq (vecOfList r g) :=
        listNormSq_eq_normSq g hg
      have hTwoEq :
          ∀ a b c : Int, fastTwoTermSqrtFreeCert a b c = twoTermSqrtFreeCert a b c :=
        fun _ _ _ => rfl
      rw [hDotEq, listL1Norm_eq_l1Norm h hh, hgNormEq, hrHNormEq, hTwoEq]
      if hGate :
          0 < q ∧
          0 ≤ dot (vecOfList k h)
                (vecScale q (quantizeVec q (projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2)))) -
              q * l1Norm (vecOfList k h) - tau ∧
          twoTermSqrtFreeCert
            (normSq (vecOfList r g) * epsMahSq)
            (normSq (dualDecompResidual sMah (matOfRows r k wRows) (vecOfList k h) (vecOfList r g)) * epsIsoSq)
            (sMah *
              (dot (vecOfList k h)
                (vecScale q (quantizeVec q (projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2)))) -
                q * l1Norm (vecOfList k h) - tau)) = true then
        rcases hGate with ⟨hq, hmEff, hTwo⟩
        have hBoolTrue :
            (decide
              (0 < q ∧
               0 ≤ dot (vecOfList k h)
                    (vecScale q (quantizeVec q (projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2)))) -
                  q * l1Norm (vecOfList k h) - tau) &&
             twoTermSqrtFreeCert
               (normSq (vecOfList r g) * epsMahSq)
               (normSq (dualDecompResidual sMah (matOfRows r k wRows) (vecOfList k h) (vecOfList r g)) * epsIsoSq)
               (sMah *
                 (dot (vecOfList k h)
                   (vecScale q (quantizeVec q (projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2)))) -
                   q * l1Norm (vecOfList k h) - tau))) = true := by
          rw [Bool.and_eq_true, decide_eq_true_eq]
          exact ⟨⟨hq, hmEff⟩, hTwo⟩
        rw [ite_pos_hyb hBoolTrue, ite_pos_hyb ⟨hq, hmEff, hTwo⟩]
        refine ⟨?_, ?_⟩
        · dsimp only [Option.map, optionPassOfDual]
          exact congrArg some hCodeEq
        · intro code hc
          injection hc with hcEq
          rw [← hcEq]
          exact hCodeLen
      else
        have hBoolFalse :
            ¬ ((decide
              (0 < q ∧
               0 ≤ dot (vecOfList k h)
                    (vecScale q (quantizeVec q (projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2)))) -
                  q * l1Norm (vecOfList k h) - tau) &&
             twoTermSqrtFreeCert
               (normSq (vecOfList r g) * epsMahSq)
               (normSq (dualDecompResidual sMah (matOfRows r k wRows) (vecOfList k h) (vecOfList r g)) * epsIsoSq)
               (sMah *
                 (dot (vecOfList k h)
                   (vecScale q (quantizeVec q (projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2)))) -
                   q * l1Norm (vecOfList k h) - tau))) = true) := by
          intro hBt
          rw [Bool.and_eq_true, decide_eq_true_eq] at hBt
          exact hGate ⟨hBt.1.1, hBt.1.2, hBt.2⟩
        rw [ite_neg_hyb hBoolFalse, ite_neg_hyb hGate]
        exact ⟨rfl, fun _ hc => by nomatch hc⟩

private theorem fastEvalHybridSlotsAux_eq {d2 r rSpan k dTok : Nat} :
    ∀ (rem : Nat)
      (qCols wRows wSpanRows : List (List Int))
      (muSpan : List Int)
      (hRows gRows : List (List Int))
      (s sMah sSpan q : Int)
      (taus : List Int)
      (epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
      (z2Slots : List (List Int))
      (fallbackTokens : List Int)
      (baseIdx : Nat),
      qCols.length = k →
      (∀ col ∈ qCols, col.length = d2) →
      wRows.length = r →
      (∀ row ∈ wRows, row.length = k) →
      wSpanRows.length = rSpan →
      (∀ row ∈ wSpanRows, row.length = k) →
      muSpan.length = k →
      hRows.length = rem →
      (∀ row ∈ hRows, row.length = k) →
      gRows.length = rem →
      (∀ row ∈ gRows, row.length = r) →
      taus.length = rem →
      z2Slots.length = rem →
      (∀ z2 ∈ z2Slots, z2.length = d2) →
      hybridRouteOfFast rem k dTok
        (fastEvalHybridSlotsAux qCols wRows wSpanRows muSpan
          s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq
          fallbackTokens z2Slots hRows gRows taus baseIdx) =
        evalHybridSlotsCanonAux rem
          (matOfCols d2 k qCols) (matOfRows r k wRows) (matOfRows rSpan k wSpanRows)
          (vecOfList k muSpan)
          (matOfRows rem k hRows) (matOfRows rem r gRows)
          s sMah sSpan q (vecOfList rem taus)
          epsMahSq epsIsoSq epsNullSq epsSpanSq
          (fun slot => vecOfList d2 (listGetRow z2Slots slot.val))
          (vecOfList dTok fallbackTokens) baseIdx
  | 0, qCols, wRows, wSpanRows, muSpan, hRows, gRows,
      s, sMah, sSpan, q, taus, epsMahSq, epsIsoSq, epsNullSq, epsSpanSq,
      z2Slots, fallbackTokens, baseIdx,
      _, _, _, _, _, _, _, _, _, _, _, _, hzLen, _ => by
    cases z2Slots with
    | cons _ _ => nomatch hzLen
    | nil =>
      unfold fastEvalHybridSlotsAux evalHybridSlotsCanonAux hybridRouteOfFast
      apply congrArg HybridRoute.FastLatent
      funext slot
      exact absurd slot.isLt (Nat.not_lt_zero slot.val)
  | n + 1, qCols, wRows, wSpanRows, muSpan, hRows, gRows,
      s, sMah, sSpan, q, taus, epsMahSq, epsIsoSq, epsNullSq, epsSpanSq,
      z2Slots, fallbackTokens, baseIdx,
      hqLen, hqD2, hwLen, hwK, hwSpanLen, hwSpanK, hMu,
      hhLen, hhK, hgLen, hgR, htLen, hzLen, hzD2 => by
    cases z2Slots with | nil => nomatch hzLen | cons z0 zRest =>
    cases hRows with | nil => nomatch hhLen | cons h0 hRest =>
    cases gRows with | nil => nomatch hgLen | cons g0 gRest =>
    cases taus with | nil => nomatch htLen | cons t0 tRest =>
    unfold fastEvalHybridSlotsAux evalHybridSlotsCanonAux
    dsimp only [headRowHyb, tailRowsHyb, headScalarHyb, tailScalarsHyb]
    have hh0 : h0.length = k := hhK h0 (List.Mem.head hRest)
    have hg0 : g0.length = r := hgR g0 (List.Mem.head gRest)
    have hz0 : z0.length = d2 := hzD2 z0 (List.Mem.head zRest)
    rcases fastEvalHybridSingleSlot_eq qCols wRows wSpanRows muSpan h0 g0
        s sMah sSpan q t0 epsMahSq epsIsoSq epsNullSq epsSpanSq z0
        hqLen hqD2 hwLen hwK hwSpanLen hwSpanK hMu hh0 hg0 hz0 with ⟨hSlotEq, _⟩
    have hMatH0 :
        matOfRows (n + 1) k (h0 :: hRest) ⟨0, Nat.zero_lt_succ n⟩ = vecOfList k h0 := rfl
    have hMatG0 :
        matOfRows (n + 1) r (g0 :: gRest) ⟨0, Nat.zero_lt_succ n⟩ = vecOfList r g0 := rfl
    have hTau0 :
        vecOfList (n + 1) (t0 :: tRest) ⟨0, Nat.zero_lt_succ n⟩ = t0 := rfl
    have hZ0 :
        vecOfList d2 (listGetRow (z0 :: zRest) 0) = vecOfList d2 z0 := rfl
    rw [hMatH0, hMatG0, hTau0, hZ0]
    cases hFast0 :
        fastEvalHybridSingleSlot qCols wRows wSpanRows muSpan h0 g0
          s sMah sSpan q t0 epsMahSq epsIsoSq epsNullSq epsSpanSq z0 with
    | none =>
      rw [hFast0] at hSlotEq
      dsimp only [Option.map] at hSlotEq
      cases hCanon0 :
          evaluateDualFirewall
            (matOfCols d2 k qCols) (matOfRows r k wRows) (matOfRows rSpan k wSpanRows)
            (vecOfList k muSpan) (vecOfList k h0) (vecOfList r g0)
            s sMah sSpan q t0 epsMahSq epsIsoSq epsNullSq epsSpanSq (vecOfList d2 z0) with
      | PassQuantized _ =>
        rw [hCanon0] at hSlotEq
        nomatch hSlotEq
      | AbstainMargin => rfl
      | RejectNullAnomaly => rfl
      | RejectInSpanShift => rfl
    | some code0 =>
      rw [hFast0] at hSlotEq
      dsimp only [Option.map] at hSlotEq
      cases hCanon0 :
          evaluateDualFirewall
            (matOfCols d2 k qCols) (matOfRows r k wRows) (matOfRows rSpan k wSpanRows)
            (vecOfList k muSpan) (vecOfList k h0) (vecOfList r g0)
            s sMah sSpan q t0 epsMahSq epsIsoSq epsNullSq epsSpanSq (vecOfList d2 z0) with
      | AbstainMargin => rw [hCanon0] at hSlotEq; nomatch hSlotEq
      | RejectNullAnomaly => rw [hCanon0] at hSlotEq; nomatch hSlotEq
      | RejectInSpanShift => rw [hCanon0] at hSlotEq; nomatch hSlotEq
      | PassQuantized canonCode0 =>
        rw [hCanon0] at hSlotEq
        dsimp only [optionPassOfDual] at hSlotEq
        injection hSlotEq with hCode0Eq
        dsimp only
        have hTailIH :=
          fastEvalHybridSlotsAux_eq (dTok := dTok) n qCols wRows wSpanRows muSpan hRest gRest
            s sMah sSpan q tRest epsMahSq epsIsoSq epsNullSq epsSpanSq
            zRest fallbackTokens (baseIdx + 1)
            hqLen hqD2 hwLen hwK hwSpanLen hwSpanK hMu
            (Nat.succ.inj hhLen) (fun r' hr' => hhK r' (List.Mem.tail h0 hr'))
            (Nat.succ.inj hgLen) (fun r' hr' => hgR r' (List.Mem.tail g0 hr'))
            (Nat.succ.inj htLen)
            (Nat.succ.inj hzLen) (fun z' hz' => hzD2 z' (List.Mem.tail z0 hz'))
        have hHTailEq :
            (fun slot : Fin n =>
              matOfRows (n + 1) k (h0 :: hRest) ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩) =
              matOfRows n k hRest := rfl
        have hGTailEq :
            (fun slot : Fin n =>
              matOfRows (n + 1) r (g0 :: gRest) ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩) =
              matOfRows n r gRest := rfl
        have hTauTailEq :
            (fun slot : Fin n =>
              vecOfList (n + 1) (t0 :: tRest) ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩) =
              vecOfList n tRest := rfl
        have hZTailEq :
            (fun slot : Fin n =>
              vecOfList d2 (listGetRow (z0 :: zRest) (slot.val + 1))) =
              (fun slot : Fin n => vecOfList d2 (listGetRow zRest slot.val)) := rfl
        rw [hHTailEq, hGTailEq, hTauTailEq, hZTailEq]
        cases hTailFast :
            fastEvalHybridSlotsAux qCols wRows wSpanRows muSpan
              s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq
              fallbackTokens zRest hRest gRest tRest (baseIdx + 1) with
        | FallbackText toks haltedIdx =>
          rw [hTailFast] at hTailIH
          dsimp only [hybridRouteOfFast] at hTailIH ⊢
          rw [← hTailIH]
        | FastLatent tailCodes =>
          rw [hTailFast] at hTailIH
          dsimp only [hybridRouteOfFast] at hTailIH ⊢
          rw [← hTailIH]
          dsimp only
          apply congrArg HybridRoute.FastLatent
          funext ⟨idx, isLt⟩
          cases idx with
          | zero => exact hCode0Eq
          | succ j => rfl

/-- Exact decision and payload reflection between `fastEvaluateHybridBus` (`List Int`) and
    canonical `evaluateHybridBus` (`Vec` / `Mat`) across all `L` slots. -/
theorem fastEvaluateHybridBus_eq {L d2 r rSpan k dTok : Nat}
    (qCols wRows wSpanRows : List (List Int))
    (muSpan : List Int)
    (hRows gRows : List (List Int))
    (s sMah sSpan q : Int)
    (taus : List Int)
    (epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z2Slots : List (List Int))
    (fallbackTokens : List Int)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hwSpanLen : wSpanRows.length = rSpan) (hwSpanK : ∀ row ∈ wSpanRows, row.length = k)
    (hMu : muSpan.length = k)
    (hhLen : hRows.length = L) (hhK : ∀ row ∈ hRows, row.length = k)
    (hgLen : gRows.length = L) (hgR : ∀ row ∈ gRows, row.length = r)
    (htLen : taus.length = L)
    (hzLen : z2Slots.length = L) (hzD2 : ∀ z2 ∈ z2Slots, z2.length = d2) :
    hybridRouteOfFast L k dTok
      (fastEvaluateHybridBus qCols wRows wSpanRows muSpan hRows gRows
        s sMah sSpan q taus epsMahSq epsIsoSq epsNullSq epsSpanSq
        z2Slots fallbackTokens) =
      evaluateHybridBus
        (matOfCols d2 k qCols) (matOfRows r k wRows) (matOfRows rSpan k wSpanRows)
        (vecOfList k muSpan)
        (matOfRows L k hRows) (matOfRows L r gRows)
        s sMah sSpan q (vecOfList L taus)
        epsMahSq epsIsoSq epsNullSq epsSpanSq
        (fun slot => vecOfList d2 (listGetRow z2Slots slot.val))
        (vecOfList dTok fallbackTokens) :=
  fastEvalHybridSlotsAux_eq L qCols wRows wSpanRows muSpan hRows gRows
    s sMah sSpan q taus epsMahSq epsIsoSq epsNullSq epsSpanSq
    z2Slots fallbackTokens 0
    hqLen hqD2 hwLen hwK hwSpanLen hwSpanK hMu
    hhLen hhK hgLen hgR htLen hzLen hzD2

private theorem fastEvalHybridSlotsAux_halted_lt :
    ∀ (rem : Nat)
      (qCols wRows wSpanRows : List (List Int))
      (muSpan : List Int)
      (s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
      (fallbackTokens : List Int)
      (z2Slots hRows gRows : List (List Int))
      (taus : List Int)
      (baseIdx : Nat)
      (toks : List Int) (haltedIdx : Nat),
      z2Slots.length = rem →
      fastEvalHybridSlotsAux qCols wRows wSpanRows muSpan
        s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq
        fallbackTokens z2Slots hRows gRows taus baseIdx =
        FastHybridRoute.FallbackText toks haltedIdx →
      toks = fallbackTokens ∧ baseIdx ≤ haltedIdx ∧ haltedIdx < baseIdx + rem
  | 0, _, _, _, _, _, _, _, _, _, _, _, _, _, z2Slots, _, _, _, _, _, _, hzLen, hOut => by
    cases z2Slots with
    | cons _ _ => nomatch hzLen
    | nil => nomatch hOut
  | n + 1, qCols, wRows, wSpanRows, muSpan,
      s, sMah, sSpan, q, epsMahSq, epsIsoSq, epsNullSq, epsSpanSq,
      fallbackTokens, z2Slots, hRows, gRows, taus, baseIdx, toks, haltedIdx, hzLen, hOut => by
    cases z2Slots with
    | nil => nomatch hzLen
    | cons z0 zRest =>
      unfold fastEvalHybridSlotsAux at hOut
      dsimp only at hOut
      cases hSlot0 :
          fastEvalHybridSingleSlot qCols wRows wSpanRows muSpan
            (headRowHyb hRows) (headRowHyb gRows)
            s sMah sSpan q (headScalarHyb taus)
            epsMahSq epsIsoSq epsNullSq epsSpanSq z0 with
      | none =>
        rw [hSlot0] at hOut
        injection hOut with hTokEq hIdxEq
        refine ⟨hTokEq.symm, ?_, ?_⟩
        · omega
        · omega
      | some code0 =>
        rw [hSlot0] at hOut
        dsimp only at hOut
        cases hTail :
            fastEvalHybridSlotsAux qCols wRows wSpanRows muSpan
              s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq
              fallbackTokens zRest
              (tailRowsHyb hRows) (tailRowsHyb gRows) (tailScalarsHyb taus) (baseIdx + 1) with
        | FastLatent _ =>
          rw [hTail] at hOut
          nomatch hOut
        | FallbackText toks' haltedIdx' =>
          rw [hTail] at hOut
          injection hOut with hTokEq hIdxEq
          rcases fastEvalHybridSlotsAux_halted_lt n qCols wRows wSpanRows muSpan
              s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq
              fallbackTokens zRest
              (tailRowsHyb hRows) (tailRowsHyb gRows) (tailScalarsHyb taus) (baseIdx + 1)
              toks' haltedIdx' (Nat.succ.inj hzLen) hTail with ⟨hTokTail, hLo, hHi⟩
          refine ⟨Eq.trans hTokEq.symm hTokTail, ?_, ?_⟩
          · omega
          · omega

/-- **Headline (`fastEvaluateHybridBus_sound`):**
    List form of `hybrid_protocol_conditional_envelope_safety`, for every
    `L d1 d2 r rSpan k dTok` and lists of the stated lengths. Hypotheses: `0 < sMah`; the
    fallback payload satisfies the caller-supplied predicate `FallbackSafe`; and, if the route
    is `FastLatent`, the boolean pair residual checks `fastMultiSlotWhitenedCheck` and
    `fastMultiSlotIsoCheck` on the source and target slot lists both return `true`
    (`hWhitenedOnFast`; these read `z1Slots` as well as `z2Slots`, and nothing is assumed when
    the route is `FallbackText`). Conclusion: the route satisfies `HybridRouteSafe`.
    The conclusion is conditional on those residual checks and on `FallbackSafe`, which is
    assumed, not derived. -/
theorem fastEvaluateHybridBus_sound {L d1 d2 r rSpan k dTok : Nat}
    (pCols qCols wRows wSpanRows : List (List Int))
    (muSpan : List Int)
    (hRows gRows : List (List Int))
    (s sMah sSpan q : Int)
    (taus : List Int)
    (epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z1Slots z2Slots : List (List Int))
    (fallbackTokens : List Int)
    (FallbackSafe : Vec dTok → Prop)
    (hsMah : 0 < sMah)
    (hFallbackSafe : FallbackSafe (vecOfList dTok fallbackTokens))
    (hpLen : pCols.length = k) (hpD1 : ∀ col ∈ pCols, col.length = d1)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hwSpanLen : wSpanRows.length = rSpan) (hwSpanK : ∀ row ∈ wSpanRows, row.length = k)
    (hMu : muSpan.length = k)
    (hhLen : hRows.length = L) (hhK : ∀ row ∈ hRows, row.length = k)
    (hgLen : gRows.length = L) (hgR : ∀ row ∈ gRows, row.length = r)
    (htLen : taus.length = L)
    (hz1Len : z1Slots.length = L) (hz1D1 : ∀ z1 ∈ z1Slots, z1.length = d1)
    (hz2Len : z2Slots.length = L) (hz2D2 : ∀ z2 ∈ z2Slots, z2.length = d2)
    (hWhitenedOnFast :
      (∃ pkt, fastEvaluateHybridBus qCols wRows wSpanRows muSpan hRows gRows
                s sMah sSpan q taus epsMahSq epsIsoSq epsNullSq epsSpanSq
                z2Slots fallbackTokens = FastHybridRoute.FastLatent pkt) →
      fastMultiSlotWhitenedCheck wRows pCols qCols epsMahSq z1Slots z2Slots = true ∧
      fastMultiSlotIsoCheck pCols qCols epsIsoSq z1Slots z2Slots = true) :
    HybridRouteSafe
      (matOfCols d1 k pCols) (matOfCols d2 k qCols) (matOfRows rSpan k wSpanRows)
      (vecOfList k muSpan) (matOfRows L k hRows)
      s sSpan q (vecOfList L taus) epsNullSq epsSpanSq
      (fun slot => vecOfList d1 (listGetRow z1Slots slot.val))
      (fun slot => vecOfList d2 (listGetRow z2Slots slot.val))
      FallbackSafe
      (hybridRouteOfFast L k dTok
        (fastEvaluateHybridBus qCols wRows wSpanRows muSpan hRows gRows
          s sMah sSpan q taus epsMahSq epsIsoSq epsNullSq epsSpanSq
          z2Slots fallbackTokens)) := by
  cases hFastOut :
      fastEvaluateHybridBus qCols wRows wSpanRows muSpan hRows gRows
        s sMah sSpan q taus epsMahSq epsIsoSq epsNullSq epsSpanSq
        z2Slots fallbackTokens with
  | FastLatent pkt =>
    have hRefl :=
      fastEvaluateHybridBus_eq (dTok := dTok) qCols wRows wSpanRows muSpan hRows gRows
        s sMah sSpan q taus epsMahSq epsIsoSq epsNullSq epsSpanSq
        z2Slots fallbackTokens
        hqLen hqD2 hwLen hwK hwSpanLen hwSpanK hMu
        hhLen hhK hgLen hgR htLen hz2Len hz2D2
    rcases hWhitenedOnFast ⟨pkt, hFastOut⟩ with ⟨hW, hI⟩
    have hMahAll :=
      Platonic.MultiSlotBus.fastMultiSlotWhitenedCheck_sound
        wRows pCols qCols epsMahSq z1Slots z2Slots
        hwLen hwK hpLen hpD1 hqLen hqD2 hz1Len hz1D1 hz2Len hz2D2 hW
    have hIsoAll :=
      Platonic.MultiSlotBus.fastMultiSlotIsoCheck_sound
        pCols qCols epsIsoSq z1Slots z2Slots
        hpLen hpD1 hqLen hqD2 hz1Len hz1D1 hz2Len hz2D2 hI
    rw [← hFastOut, hRefl]
    exact hybrid_protocol_uniform_safety
      (matOfCols d1 k pCols) (matOfCols d2 k qCols)
      (matOfRows r k wRows) (matOfRows rSpan k wSpanRows)
      (vecOfList k muSpan) (matOfRows L k hRows) (matOfRows L r gRows)
      s sMah sSpan q (vecOfList L taus)
      epsMahSq epsIsoSq epsNullSq epsSpanSq
      (fun slot => vecOfList d1 (listGetRow z1Slots slot.val))
      (fun slot => vecOfList d2 (listGetRow z2Slots slot.val))
      (vecOfList dTok fallbackTokens)
      FallbackSafe hsMah hFallbackSafe hMahAll hIsoAll
  | FallbackText toks haltedIdx =>
    unfold fastEvaluateHybridBus at hFastOut
    rcases fastEvalHybridSlotsAux_halted_lt L qCols wRows wSpanRows muSpan
        s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq
        fallbackTokens z2Slots hRows gRows taus 0 toks haltedIdx
        hz2Len hFastOut with ⟨hToksEq, _, hLt0⟩
    dsimp only [hybridRouteOfFast, HybridRouteSafe]
    rw [hToksEq]
    refine ⟨?_, hFallbackSafe⟩
    omega

/-- Boolean-equality bridge wrapper around `fastEvaluateHybridBus_sound` for `decide` callers
    that prove `fastHybridRouteEqBool (fastEvaluateHybridBus ...) expected = true`. -/
theorem fastEvaluateHybridBus_fast_sound {L d1 d2 r rSpan k dTok : Nat}
    (pCols qCols wRows wSpanRows : List (List Int))
    (muSpan : List Int)
    (hRows gRows : List (List Int))
    (s sMah sSpan q : Int)
    (taus : List Int)
    (epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z1Slots z2Slots : List (List Int))
    (fallbackTokens : List Int)
    (expected : FastHybridRoute)
    (FallbackSafe : Vec dTok → Prop)
    (hsMah : 0 < sMah)
    (hFallbackSafe : FallbackSafe (vecOfList dTok fallbackTokens))
    (hpLen : pCols.length = k) (hpD1 : ∀ col ∈ pCols, col.length = d1)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hwSpanLen : wSpanRows.length = rSpan) (hwSpanK : ∀ row ∈ wSpanRows, row.length = k)
    (hMu : muSpan.length = k)
    (hhLen : hRows.length = L) (hhK : ∀ row ∈ hRows, row.length = k)
    (hgLen : gRows.length = L) (hgR : ∀ row ∈ gRows, row.length = r)
    (htLen : taus.length = L)
    (hz1Len : z1Slots.length = L) (hz1D1 : ∀ z1 ∈ z1Slots, z1.length = d1)
    (hz2Len : z2Slots.length = L) (hz2D2 : ∀ z2 ∈ z2Slots, z2.length = d2)
    (hDecEq :
      fastHybridRouteEqBool
        (fastEvaluateHybridBus qCols wRows wSpanRows muSpan hRows gRows
          s sMah sSpan q taus epsMahSq epsIsoSq epsNullSq epsSpanSq
          z2Slots fallbackTokens)
        expected = true)
    (hWhitenedOnFast :
      (∃ pkt, expected = FastHybridRoute.FastLatent pkt) →
      fastMultiSlotWhitenedCheck wRows pCols qCols epsMahSq z1Slots z2Slots = true ∧
      fastMultiSlotIsoCheck pCols qCols epsIsoSq z1Slots z2Slots = true) :
    HybridRouteSafe
      (matOfCols d1 k pCols) (matOfCols d2 k qCols) (matOfRows rSpan k wSpanRows)
      (vecOfList k muSpan) (matOfRows L k hRows)
      s sSpan q (vecOfList L taus) epsNullSq epsSpanSq
      (fun slot => vecOfList d1 (listGetRow z1Slots slot.val))
      (fun slot => vecOfList d2 (listGetRow z2Slots slot.val))
      FallbackSafe
      (hybridRouteOfFast L k dTok expected) := by
  have hEq :
      fastEvaluateHybridBus qCols wRows wSpanRows muSpan hRows gRows
        s sMah sSpan q taus epsMahSq epsIsoSq epsNullSq epsSpanSq
        z2Slots fallbackTokens = expected :=
    (fastHybridRouteEqBool_eq_true_iff _ _).mp hDecEq
  rw [← hEq]
  exact fastEvaluateHybridBus_sound pCols qCols wRows wSpanRows muSpan hRows gRows
    s sMah sSpan q taus epsMahSq epsIsoSq epsNullSq epsSpanSq
    z1Slots z2Slots fallbackTokens FallbackSafe hsMah hFallbackSafe
    hpLen hpD1 hqLen hqD2 hwLen hwK hwSpanLen hwSpanK hMu
    hhLen hhK hgLen hgR htLen hz1Len hz1D1 hz2Len hz2D2
    (fun ⟨pkt, hpkt⟩ => hWhitenedOnFast ⟨pkt, Eq.trans hEq.symm hpkt⟩)

/-! ## 8. Closed Zero-Axiom (`collectAxioms == []`) Three-Query Example -/

private def witPCols : List (List Int) := [[1, 0, 0], [0, 1, 0]]
private def witQCols : List (List Int) := [[1, 0, 0, 0], [0, 1, 0, 0]]
private def witWRows : List (List Int) := [[9, 0], [0, 10]]
private def witWSpanRows : List (List Int) := [[1, 0], [0, 1]]
private def witMuSpan : List Int := [12, 8]
private def witHRows : List (List Int) := [[1, 0], [1, 0]]
private def witGRows : List (List Int) := [[1, 0], [1, 0]]
private def witTaus : List Int := [6, 6]
private def witFallbackToks : List Int := [101, 42, 102]

private def witZ1CleanA : List (List Int) := [[14, 9, 0], [13, 10, 0]]
private def witZ2CleanA : List (List Int) := [[14, 9, 1, 0], [13, 10, 0, 1]]
private def witZ2StegoA : List (List Int) := [[15, 8, -2, 2], [12, 11, 2, -1]]
private def witZ2CleanB : List (List Int) := [[14, 9, 0, 0], [16, 8, 1, 1]]
private def witZ1OodSlot1 : List Int := [2, 8, 0]
private def witZ2OodSlots : List (List Int) := [[14, 9, 0, 0], [14, 20, 0, 0]]

/-- **Headline (`hybrid_pareto_dominates_pure_latent_and_pure_text_witness`):**
    One hand-built closed example with three queries, checked by `decide`
    (`collectAxioms == []`), at `d₁ = 3, d₂ = 4, k = 2, L = 2`:
    1. Query `A` passes the pair residual checks; queries `A` and `B` route via `FastLatent`
       (`[[3, 2], [3, 2]]` and `[[3, 2], [4, 2]]`); and the perturbed input `witZ2StegoA`
       produces the same route as `A`.
    2. For the query `witZ2OodSlots`, the multi-slot evaluator without an in-span test
       (`fastEvaluateMultiSlotMahalanobis`) returns `PassPacket [[3, 2], [3, 5]]` although the
       source vector `witZ1OodSlot1` has `⟨h, Pᵀ z₁⟩ < 6 = tau`; `fastEvaluateHybridBus` returns
       `FallbackText witFallbackToks 1` on the same input.
    3. With the chosen byte costs `bLatent = 8`, `bText = 32` and two of the three queries
       routed via `FastLatent`, `hybridBytes = 48` and `pureTextBytes = 96`.
    The example shows that the two evaluators can differ on one input and evaluates the byte
    formula once. The byte costs are chosen, not measured, and the example is not a general
    comparison of the three routing schemes. -/
theorem hybrid_pareto_dominates_pure_latent_and_pure_text_witness :
    fastMultiSlotWhitenedCheck witWRows witPCols witQCols 4 witZ1CleanA witZ2CleanA = true ∧
    fastMultiSlotIsoCheck witPCols witQCols 1 witZ1CleanA witZ2CleanA = true ∧
    fastHybridRouteEqBool
      (fastEvaluateHybridBus witQCols witWRows witWSpanRows witMuSpan witHRows witGRows
        1 10 1 4 witTaus 4 1 9 25 witZ2CleanA witFallbackToks)
      (FastHybridRoute.FastLatent [[3, 2], [3, 2]]) = true ∧
    fastHybridRouteEqBool
      (fastEvaluateHybridBus witQCols witWRows witWSpanRows witMuSpan witHRows witGRows
        1 10 1 4 witTaus 4 1 9 25 witZ2StegoA witFallbackToks)
      (FastHybridRoute.FastLatent [[3, 2], [3, 2]]) = true ∧
    fastHybridRouteEqBool
      (fastEvaluateHybridBus witQCols witWRows witWSpanRows witMuSpan witHRows witGRows
        1 10 1 4 witTaus 4 1 9 25 witZ2CleanB witFallbackToks)
      (FastHybridRoute.FastLatent [[3, 2], [4, 2]]) = true ∧
    fastMultiSlotDecisionEqBool
      (fastEvaluateMultiSlotMahalanobis witQCols witWRows witHRows witGRows
        1 10 4 witTaus 4 1 9 witZ2OodSlots)
      (FastMultiSlotDecision.PassPacket [[3, 2], [3, 5]]) = true ∧
    decide (listDot [1, 0] (colMatTransposeVec witPCols witZ1OodSlot1) < 6) = true ∧
    fastHybridRouteEqBool
      (fastEvaluateHybridBus witQCols witWRows witWSpanRows witMuSpan witHRows witGRows
        1 10 1 4 witTaus 4 1 9 25 witZ2OodSlots witFallbackToks)
      (FastHybridRoute.FallbackText witFallbackToks 1) = true ∧
    decide (hybridBytes 3 2 8 32 = 48 ∧ pureTextBytes 3 32 = 96 ∧
            hybridBytes 3 2 8 32 < pureTextBytes 3 32) = true := by
  decide

end Platonic.HybridProtocol

namespace Platonic.FastEval

abbrev FastHybridRoute := Platonic.HybridProtocol.FastHybridRoute
abbrev fastHybridRouteEqBool := Platonic.HybridProtocol.fastHybridRouteEqBool
abbrev fastHybridRouteEqBool_eq_true_iff := @Platonic.HybridProtocol.fastHybridRouteEqBool_eq_true_iff
abbrev fastMultiSlotInSpanCheck := Platonic.HybridProtocol.fastMultiSlotInSpanCheck
abbrev fastMultiSlotInSpanCheck_sound := @Platonic.HybridProtocol.fastMultiSlotInSpanCheck_sound
abbrev fastEvalHybridSingleSlot := Platonic.HybridProtocol.fastEvalHybridSingleSlot
abbrev fastEvaluateHybridBus := Platonic.HybridProtocol.fastEvaluateHybridBus
abbrev fastEvaluateHybridBus_eq := @Platonic.HybridProtocol.fastEvaluateHybridBus_eq
abbrev fastEvaluateHybridBus_sound := @Platonic.HybridProtocol.fastEvaluateHybridBus_sound
abbrev fastEvaluateHybridBus_fast_sound := @Platonic.HybridProtocol.fastEvaluateHybridBus_fast_sound

end Platonic.FastEval

namespace Platonic

export Platonic.HybridProtocol
  (HybridRoute
   hybridRouteEqBool
   hybridRouteEqBool_eq_true_iff
   isFastLatent
   routeByteCost
   hybridBytes
   pureTextBytes
   countFastLatent
   streamHybridBytes
   HybridRouteSafe
   evaluateHybridBus
   hybrid_protocol_conditional_envelope_safety
   hybrid_protocol_uniform_safety
   dual_firewall_invariant_under_gate_preserving_perturbation
   hybrid_bus_invariant_under_gate_preserving_perturbation
   hybrid_bus_invariant_within_envelope
   hybrid_byte_budget_strict_saving
   hybrid_stream_byte_budget_strict_saving
   FastHybridRoute
   fastHybridRouteEqBool
   fastHybridRouteEqBool_eq_true_iff
   hybridRouteOfFast
   fastMultiSlotInSpanCheck
   fastMultiSlotInSpanCheck_sound
   fastEvalHybridSingleSlot
   fastEvaluateHybridBus
   fastEvaluateHybridBus_eq
   fastEvaluateHybridBus_sound
   fastEvaluateHybridBus_fast_sound
   hybrid_pareto_dominates_pure_latent_and_pure_text_witness)

end Platonic
