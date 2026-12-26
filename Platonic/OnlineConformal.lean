import Platonic.Types
import Platonic.LinAlg
import Platonic.Bisimulation
import Platonic.StiefelCert
import Platonic.PolyhedralCert
import Platonic.NullSpaceStego
import Platonic.QuantizedFirewall
import Platonic.MahalanobisCert
import Platonic.FastEval
import Platonic.DualShiftFirewall

/-!
# Integer Online Conformal Threshold Recursion & Firewall (`Platonic.OnlineConformal`)

Formalizes an integer threshold recursion of the **Adaptive Conformal Inference (`ACI`)** form
and proves bounds on its exceedance counts for arbitrary score sequences (`Init` only,
strictly `0` `Classical.choice`). The statements are deterministic arithmetic facts about the
recursion. No probability space, no coverage probability and no safety property is formalized
here.

1. **Integer ACI recursion (`errInd`, `aciStep`, `aciStepClamped`, `aciThresholdAt`, `aciErrorCount`):**
   with target rate $\alpha = p_\alpha / q_\alpha \in (0, 1)$ (`0 < pAlpha < qAlpha`) and step
   scale `0 < gamma`, in integer arithmetic without division:
   $$\theta_{t+1} = \theta_t + \gamma \bigl(q_\alpha \cdot \mathbf{1}[\theta_t < S_t] - p_\alpha\bigr).$$
2. **Bounds for arbitrary score sequences (no assumption on how the scores are generated):**
   - `aci_telescoping_identity`: the horizon-$T$ identity
     $\theta_T - \theta_0 = \gamma (q_\alpha E_T - p_\alpha T)$ for **every** sequence `scores : Nat → Int`.
   - `aci_adversarial_miscoverage_upper_bound`: for every sequence bounded above by `sMax`,
     $\theta_T \le s_{\max} + \gamma (q_\alpha - p_\alpha)$ and
     $\gamma q_\alpha E_T \le \gamma p_\alpha T + (s_{\max} + \gamma (q_\alpha - p_\alpha) - \theta_0)$.
   - `aci_adversarial_miscoverage_lower_bound`: for every sequence bounded below by `sMin`,
     $s_{\min} - \gamma p_\alpha \le \theta_T$ and a lower bound on the exceedance count.
   - `aci_clamped_adversarial_miscoverage_upper_bound` & `aciClampedThresholdAt_nonneg`: with
     clamping `aciStepClamped thetaMin thetaMax`, the threshold is non-negative when
     `0 ≤ thetaMin ≤ theta0 ≤ thetaMax`, and the same upper bounds hold for the clamped
     recursion whenever `thetaMin ≤ sMax + gamma * (qAlpha - pAlpha) ≤ thetaMax`.
3. **Online 4-regime dual-shift firewall and `List` evaluators:**
   couples `evaluateDualFirewall` with per-step clamped threshold updates of
   `(epsNullSq, epsSpanSq)` (`OnlineDualThresholds`, `stepOnlineDualFirewall`,
   `runOnlineDualFirewallStream`), with binary-CPS `List Int` companions (`fastAciRunList`,
   `fastAciRunClampedList`, `fastStepOnlineDualFirewall`, `fastRunOnlineDualFirewallStream`)
   and one closed `decide` example,
   `static_conformal_fails_under_adversarial_drift_while_aci_recovers`. The whitened-residual
   threshold `epsMahSq` is not updated by the step.
-/

namespace Platonic.OnlineConformal

open Platonic
open Platonic.StiefelCert
open Platonic.Bisimulation
open Platonic.NullSpaceStego
open Platonic.PolyhedralCert
open Platonic.QuantizedFirewall
open Platonic.MahalanobisCert
open Platonic.FastEval
open Platonic.DualShiftFirewall

/-! ## Exact Integer Adaptive Conformal Inference (`ACI`) Primitives (`[]` Axioms) -/

/-- Exact integer miscoverage indicator `1` when observed nonconformity `score` strictly exceeds
    current threshold `theta` (`theta < score`), and `0` otherwise (`score ≤ theta`). -/
def errInd (theta score : Int) : Int :=
  if theta < score then 1 else 0

/-- Exact integer Adaptive Conformal Inference (`ACI`) threshold update for target miscoverage
    rate `pAlpha / qAlpha` and positive integer step scale `gamma`:
    steps upward by `gamma * (qAlpha - pAlpha)` on miscoverage (`theta < score`) and steps downward
    by `gamma * pAlpha` on coverage (`score ≤ theta`). -/
def aciStep (gamma pAlpha qAlpha theta score : Int) : Int :=
  theta + gamma * (qAlpha * errInd theta score - pAlpha)

/-- Operational clamped integer ACI step projecting `aciStep gamma pAlpha qAlpha theta score`
    onto `[thetaMin, thetaMax]` (`0 ≤ thetaMin` prevents squared-norm thresholds from dipping negative). -/
def aciStepClamped (thetaMin thetaMax gamma pAlpha qAlpha theta score : Int) : Int :=
  min thetaMax (max thetaMin (aciStep gamma pAlpha qAlpha theta score))

/-- Unclamped integer ACI threshold trajectory `θ_t` starting at `θ_0 = theta0`. -/
def aciThresholdAt (theta0 gamma pAlpha qAlpha : Int) (scores : Nat → Int) : Nat → Int
  | 0 => theta0
  | t + 1 =>
    aciStep gamma pAlpha qAlpha (aciThresholdAt theta0 gamma pAlpha qAlpha scores t) (scores t)

/-- Cumulative miscoverage error count `E_T = ∑_{t=0}^{T-1} errInd θ_t (scores t)` along `aciThresholdAt`. -/
def aciErrorCount (theta0 gamma pAlpha qAlpha : Int) (scores : Nat → Int) : Nat → Int
  | 0 => 0
  | t + 1 =>
    aciErrorCount theta0 gamma pAlpha qAlpha scores t +
      errInd (aciThresholdAt theta0 gamma pAlpha qAlpha scores t) (scores t)

/-- Clamped integer ACI threshold trajectory `θ̃_t` starting at `θ̃_0 = theta0`. -/
def aciClampedThresholdAt
    (thetaMin thetaMax theta0 gamma pAlpha qAlpha : Int) (scores : Nat → Int) : Nat → Int
  | 0 => theta0
  | t + 1 =>
    aciStepClamped thetaMin thetaMax gamma pAlpha qAlpha
      (aciClampedThresholdAt thetaMin thetaMax theta0 gamma pAlpha qAlpha scores t) (scores t)

/-- Cumulative miscoverage error count `Ẽ_T = ∑_{t=0}^{T-1} errInd θ̃_t (scores t)` along `aciClampedThresholdAt`. -/
def aciClampedErrorCount
    (thetaMin thetaMax theta0 gamma pAlpha qAlpha : Int) (scores : Nat → Int) : Nat → Int
  | 0 => 0
  | t + 1 =>
    aciClampedErrorCount thetaMin thetaMax theta0 gamma pAlpha qAlpha scores t +
      errInd (aciClampedThresholdAt thetaMin thetaMax theta0 gamma pAlpha qAlpha scores t) (scores t)

/-- Cumulative miscoverage error count of a static split-conformal threshold `thetaStatic` over `T` steps. -/
def staticErrorCount (thetaStatic : Int) (scores : Nat → Int) : Nat → Int
  | 0 => 0
  | t + 1 => staticErrorCount thetaStatic scores t + errInd thetaStatic (scores t)

/-! ## Constructive `min` / `max` & Indicator Helpers (`0` `Classical.choice`) -/

private theorem int_min_eq_ite (a b : Int) : min a b = (if a ≤ b then a else b) := rfl

private theorem int_max_eq_ite (a b : Int) : max a b = (if a ≤ b then b else a) := rfl

/-- Pointwise `[0, 1]` range of `errInd`. -/
theorem errInd_bounds (theta score : Int) :
    0 ≤ errInd theta score ∧ errInd theta score ≤ 1 := by
  unfold errInd
  refine ⟨?_, ?_⟩
  · split <;> omega
  · split <;> omega

/-- Cumulative `aciErrorCount` lies in `[0, T]` for every sequence `scores` and horizon `T`. -/
theorem aciErrorCount_bounds
    (theta0 gamma pAlpha qAlpha : Int) (scores : Nat → Int) (T : Nat) :
    0 ≤ aciErrorCount theta0 gamma pAlpha qAlpha scores T ∧
    aciErrorCount theta0 gamma pAlpha qAlpha scores T ≤ Int.ofNat T := by
  refine ⟨?_, ?_⟩
  · induction T with
    | zero =>
      change (0 : Int) ≤ 0
      omega
    | succ t ih =>
      unfold aciErrorCount
      have hE := (errInd_bounds (aciThresholdAt theta0 gamma pAlpha qAlpha scores t) (scores t)).1
      omega
  · induction T with
    | zero =>
      change (0 : Int) ≤ 0
      omega
    | succ t ih =>
      unfold aciErrorCount
      have hE := (errInd_bounds (aciThresholdAt theta0 gamma pAlpha qAlpha scores t) (scores t)).2
      have hNat : Int.ofNat (t + 1) = Int.ofNat t + 1 := rfl
      rw [hNat]
      omega

/-- If every score in the first `T` steps exceeds a fixed threshold
    (`∀ t < T, thetaStatic < scores t`), then the fixed-threshold exceedance count is `T`
    (`staticErrorCount = T`). -/
theorem static_conformal_persistent_miscoverage
    (thetaStatic : Int) (scores : Nat → Int) (T : Nat)
    (hShift : ∀ t, t < T → thetaStatic < scores t) :
    staticErrorCount thetaStatic scores T = Int.ofNat T := by
  induction T with
  | zero => rfl
  | succ t ih =>
    unfold staticErrorCount errInd
    have hPrev : staticErrorCount thetaStatic scores t = Int.ofNat t :=
      ih (fun i hi => hShift i (Nat.lt_succ_of_lt hi))
    have hCur : thetaStatic < scores t := hShift t (Nat.lt_succ_self t)
    rw [hPrev]
    split
    · rfl
    · next hNot => exact absurd hCur hNot

/-! ## Exceedance-Count & Threshold Bounds for Arbitrary Score Sequences -/

/-- **Headline (`aci_telescoping_identity`):**
    Integer telescoping identity for `aciThresholdAt`, for **every** score sequence
    `scores : Nat → Int` and horizon `T : Nat` (an algebraic identity of the recursion; nothing is
    assumed about the scores):
    `aciThresholdAt theta0 gamma pAlpha qAlpha scores T - theta0 = gamma * (qAlpha * E_T - pAlpha * T)`. -/
theorem aci_telescoping_identity
    (theta0 gamma pAlpha qAlpha : Int) (scores : Nat → Int) (T : Nat) :
    aciThresholdAt theta0 gamma pAlpha qAlpha scores T - theta0 =
      gamma * (qAlpha * aciErrorCount theta0 gamma pAlpha qAlpha scores T - pAlpha * Int.ofNat T) := by
  induction T with
  | zero =>
    unfold aciThresholdAt aciErrorCount
    have hZero : Int.ofNat 0 = 0 := rfl
    rw [hZero, Int.mul_zero, Int.mul_zero, Int.sub_zero, Int.mul_zero, Int.sub_self]
  | succ t ih =>
    unfold aciThresholdAt aciErrorCount aciStep
    let e := errInd (aciThresholdAt theta0 gamma pAlpha qAlpha scores t) (scores t)
    let E := aciErrorCount theta0 gamma pAlpha qAlpha scores t
    have hShift :
        aciThresholdAt theta0 gamma pAlpha qAlpha scores t + gamma * (qAlpha * e - pAlpha) - theta0 =
          (aciThresholdAt theta0 gamma pAlpha qAlpha scores t - theta0) + gamma * (qAlpha * e - pAlpha) := by
      omega
    rw [hShift, ih]
    have hNat : Int.ofNat (t + 1) = Int.ofNat t + 1 := rfl
    rw [hNat, Int.mul_add qAlpha E e, Int.mul_add pAlpha (Int.ofNat t) 1, Int.mul_one]
    have hInner :
        qAlpha * E + qAlpha * e - (pAlpha * Int.ofNat t + pAlpha) =
          (qAlpha * E - pAlpha * Int.ofNat t) + (qAlpha * e - pAlpha) := by
      omega
    rw [hInner, Int.mul_add]

/-- Upper bound on the threshold for every score sequence bounded above by `sMax`. -/
theorem aci_threshold_upper_invariant
    (theta0 gamma pAlpha qAlpha sMax : Int) (scores : Nat → Int) (T : Nat)
    (hGamma : 0 < gamma) (hP : 0 < pAlpha) (hPQ : pAlpha < qAlpha)
    (hInit : theta0 ≤ sMax)
    (hScores : ∀ t, t < T → scores t ≤ sMax) :
    aciThresholdAt theta0 gamma pAlpha qAlpha scores T ≤ sMax + gamma * (qAlpha - pAlpha) := by
  induction T with
  | zero =>
    unfold aciThresholdAt
    have hDiffPos : 0 < qAlpha - pAlpha := by omega
    have hStepPos : 0 < gamma * (qAlpha - pAlpha) := Int.mul_pos hGamma hDiffPos
    omega
  | succ t ih =>
    unfold aciThresholdAt aciStep errInd
    have hPrev :
        aciThresholdAt theta0 gamma pAlpha qAlpha scores t ≤ sMax + gamma * (qAlpha - pAlpha) :=
      ih (fun i hi => hScores i (Nat.lt_succ_of_lt hi))
    have hScoreT : scores t ≤ sMax := hScores t (Nat.lt_succ_self t)
    split
    · next hLt =>
      rw [Int.mul_one]
      omega
    · next hNotLt =>
      rw [Int.mul_zero]
      have hZeroSub : (0 : Int) - pAlpha = -pAlpha := by omega
      rw [hZeroSub, Int.mul_neg]
      have hDropPos : 0 < gamma * pAlpha := Int.mul_pos hGamma hP
      omega

/-- **Headline (`aci_adversarial_miscoverage_upper_bound`):**
    For **any** score sequence `scores : Nat → Int` (nothing is assumed about how it is
    generated): if `0 < gamma`, `0 < pAlpha`, `pAlpha < qAlpha`, `theta0 ≤ sMax`, and
    `∀ t < T, scores t ≤ sMax`, then:
    1. `aciThresholdAt ... T ≤ sMax + gamma * (qAlpha - pAlpha)`, and
    2. `gamma * qAlpha * aciErrorCount ... T ≤ gamma * pAlpha * Int.ofNat T + (sMax + gamma * (qAlpha - pAlpha) - theta0)`.
    Dividing item 2 by `gamma * qAlpha * T` bounds the exceedance fraction `E_T / T` by
    `pAlpha / qAlpha` plus a term of order `1 / T`; that division is not carried out in Lean.
    The theorem needs the scores to be bounded above. It counts how often a score exceeds the
    threshold of this recursion; it is not a coverage probability and not a safety statement. -/
theorem aci_adversarial_miscoverage_upper_bound
    (theta0 gamma pAlpha qAlpha sMax : Int) (scores : Nat → Int) (T : Nat)
    (hGamma : 0 < gamma) (hP : 0 < pAlpha) (hPQ : pAlpha < qAlpha)
    (hInit : theta0 ≤ sMax)
    (hScores : ∀ t, t < T → scores t ≤ sMax) :
    aciThresholdAt theta0 gamma pAlpha qAlpha scores T ≤ sMax + gamma * (qAlpha - pAlpha) ∧
    gamma * qAlpha * aciErrorCount theta0 gamma pAlpha qAlpha scores T ≤
      gamma * pAlpha * Int.ofNat T + (sMax + gamma * (qAlpha - pAlpha) - theta0) := by
  have hUpper :
      aciThresholdAt theta0 gamma pAlpha qAlpha scores T ≤ sMax + gamma * (qAlpha - pAlpha) :=
    aci_threshold_upper_invariant theta0 gamma pAlpha qAlpha sMax scores T
      hGamma hP hPQ hInit hScores
  refine ⟨hUpper, ?_⟩
  have hTel := aci_telescoping_identity theta0 gamma pAlpha qAlpha scores T
  rw [Int.mul_sub, ← Int.mul_assoc gamma qAlpha, ← Int.mul_assoc gamma pAlpha] at hTel
  omega

/-- Lower bound on the threshold (`sMin - gamma * pAlpha ≤ θ_T`) for every score sequence
    bounded below by `sMin` (`sMin ≤ scores t`). -/
theorem aci_threshold_lower_invariant
    (theta0 gamma pAlpha qAlpha sMin : Int) (scores : Nat → Int) (T : Nat)
    (hGamma : 0 < gamma) (hP : 0 < pAlpha) (hPQ : pAlpha < qAlpha)
    (hInit : sMin ≤ theta0)
    (hScores : ∀ t, t < T → sMin ≤ scores t) :
    sMin - gamma * pAlpha ≤ aciThresholdAt theta0 gamma pAlpha qAlpha scores T := by
  induction T with
  | zero =>
    unfold aciThresholdAt
    have hDropPos : 0 < gamma * pAlpha := Int.mul_pos hGamma hP
    omega
  | succ t ih =>
    unfold aciThresholdAt aciStep errInd
    have hPrev : sMin - gamma * pAlpha ≤ aciThresholdAt theta0 gamma pAlpha qAlpha scores t :=
      ih (fun i hi => hScores i (Nat.lt_succ_of_lt hi))
    have hScoreT : sMin ≤ scores t := hScores t (Nat.lt_succ_self t)
    split
    · next hLt =>
      rw [Int.mul_one]
      have hDiffPos : 0 < qAlpha - pAlpha := by omega
      have hUpPos : 0 < gamma * (qAlpha - pAlpha) := Int.mul_pos hGamma hDiffPos
      omega
    · next hNotLt =>
      rw [Int.mul_zero]
      have hZeroSub : (0 : Int) - pAlpha = -pAlpha := by omega
      rw [hZeroSub, Int.mul_neg]
      omega

/-- **Headline (`aci_adversarial_miscoverage_lower_bound`):**
    Lower bounds for **every** sequence `scores : Nat → Int` bounded below by `sMin`: if
    `0 < gamma`, `0 < pAlpha`, `pAlpha < qAlpha`, `sMin ≤ theta0`, and `∀ t < T, sMin ≤ scores t`,
    then `sMin - gamma * pAlpha ≤ aciThresholdAt ... T` and
    `gamma * pAlpha * Int.ofNat T - (theta0 - (sMin - gamma * pAlpha)) ≤ gamma * qAlpha * aciErrorCount ... T`.
    So under these hypotheses the threshold stays above `sMin - gamma * pAlpha` and the
    exceedance count has the stated lower bound. -/
theorem aci_adversarial_miscoverage_lower_bound
    (theta0 gamma pAlpha qAlpha sMin : Int) (scores : Nat → Int) (T : Nat)
    (hGamma : 0 < gamma) (hP : 0 < pAlpha) (hPQ : pAlpha < qAlpha)
    (hInit : sMin ≤ theta0)
    (hScores : ∀ t, t < T → sMin ≤ scores t) :
    sMin - gamma * pAlpha ≤ aciThresholdAt theta0 gamma pAlpha qAlpha scores T ∧
    gamma * pAlpha * Int.ofNat T - (theta0 - (sMin - gamma * pAlpha)) ≤
      gamma * qAlpha * aciErrorCount theta0 gamma pAlpha qAlpha scores T := by
  have hLower :
      sMin - gamma * pAlpha ≤ aciThresholdAt theta0 gamma pAlpha qAlpha scores T :=
    aci_threshold_lower_invariant theta0 gamma pAlpha qAlpha sMin scores T
      hGamma hP hPQ hInit hScores
  refine ⟨hLower, ?_⟩
  have hTel := aci_telescoping_identity theta0 gamma pAlpha qAlpha scores T
  rw [Int.mul_sub, ← Int.mul_assoc gamma qAlpha, ← Int.mul_assoc gamma pAlpha] at hTel
  omega

/-! ## Operational Clamping Bounds & Non-Negativity Soundness -/

/-- `aciStepClamped` always lands inside `[thetaMin, thetaMax]` whenever `thetaMin ≤ thetaMax`. -/
theorem aciStepClamped_bounds
    (thetaMin thetaMax gamma pAlpha qAlpha theta score : Int)
    (hBox : thetaMin ≤ thetaMax) :
    thetaMin ≤ aciStepClamped thetaMin thetaMax gamma pAlpha qAlpha theta score ∧
    aciStepClamped thetaMin thetaMax gamma pAlpha qAlpha theta score ≤ thetaMax := by
  unfold aciStepClamped
  rw [int_min_eq_ite, int_max_eq_ite]
  refine ⟨?_, ?_⟩
  · (repeat split) <;> omega
  · (repeat split) <;> omega

/-- Whenever `raw := aciStep gamma pAlpha qAlpha theta score` already lies in `[thetaMin, thetaMax]`,
    `aciStepClamped` equals `aciStep` identically. -/
theorem aciStepClamped_eq_aciStep_of_mem
    (thetaMin thetaMax gamma pAlpha qAlpha theta score : Int)
    (hLo : thetaMin ≤ aciStep gamma pAlpha qAlpha theta score)
    (hHi : aciStep gamma pAlpha qAlpha theta score ≤ thetaMax) :
    aciStepClamped thetaMin thetaMax gamma pAlpha qAlpha theta score =
      aciStep gamma pAlpha qAlpha theta score := by
  unfold aciStepClamped
  rw [int_min_eq_ite, int_max_eq_ite]
  (repeat split) <;> omega

/-- Trajectory-wide box invariant `[thetaMin, thetaMax]` for `aciClampedThresholdAt`. -/
theorem aciClampedThresholdAt_bounds
    (thetaMin thetaMax theta0 gamma pAlpha qAlpha : Int) (scores : Nat → Int) (T : Nat)
    (hInitLo : thetaMin ≤ theta0) (hInitHi : theta0 ≤ thetaMax) :
    thetaMin ≤ aciClampedThresholdAt thetaMin thetaMax theta0 gamma pAlpha qAlpha scores T ∧
    aciClampedThresholdAt thetaMin thetaMax theta0 gamma pAlpha qAlpha scores T ≤ thetaMax := by
  have hBox : thetaMin ≤ thetaMax := Int.le_trans hInitLo hInitHi
  refine ⟨?_, ?_⟩
  · cases T with
    | zero => exact hInitLo
    | succ t =>
      unfold aciClampedThresholdAt
      exact (aciStepClamped_bounds thetaMin thetaMax gamma pAlpha qAlpha _ (scores t) hBox).1
  · cases T with
    | zero => exact hInitHi
    | succ t =>
      unfold aciClampedThresholdAt
      exact (aciStepClamped_bounds thetaMin thetaMax gamma pAlpha qAlpha _ (scores t) hBox).2

/-- Non-negativity of the clamped threshold: if `0 ≤ thetaMin ≤ theta0 ≤ thetaMax`, then
    `0 ≤ aciClampedThresholdAt ... T` for every score sequence and every `T`. -/
theorem aciClampedThresholdAt_nonneg
    (thetaMin thetaMax theta0 gamma pAlpha qAlpha : Int) (scores : Nat → Int) (T : Nat)
    (hNonnegMin : 0 ≤ thetaMin) (hInitLo : thetaMin ≤ theta0) (hInitHi : theta0 ≤ thetaMax) :
    0 ≤ aciClampedThresholdAt thetaMin thetaMax theta0 gamma pAlpha qAlpha scores T :=
  Int.le_trans hNonnegMin
    (aciClampedThresholdAt_bounds thetaMin thetaMax theta0 gamma pAlpha qAlpha scores T
      hInitLo hInitHi).1

private theorem aciStep_le_envelope
    (gamma pAlpha qAlpha sMax theta score : Int)
    (hGamma : 0 < gamma) (hP : 0 < pAlpha)
    (hTheta : theta ≤ sMax + gamma * (qAlpha - pAlpha))
    (hScore : score ≤ sMax) :
    aciStep gamma pAlpha qAlpha theta score ≤ sMax + gamma * (qAlpha - pAlpha) := by
  unfold aciStep errInd
  split
  · next hLt =>
    rw [Int.mul_one]
    omega
  · next hNotLt =>
    rw [Int.mul_zero]
    have hZeroSub : (0 : Int) - pAlpha = -pAlpha := by omega
    rw [hZeroSub, Int.mul_neg]
    have hDropPos : 0 < gamma * pAlpha := Int.mul_pos hGamma hP
    omega

private theorem aciStepClamped_ge_aciStep_of_le_max
    (thetaMin thetaMax gamma pAlpha qAlpha theta score : Int)
    (hMinMax : thetaMin ≤ thetaMax)
    (hRawHi : aciStep gamma pAlpha qAlpha theta score ≤ thetaMax) :
    aciStep gamma pAlpha qAlpha theta score ≤
      aciStepClamped thetaMin thetaMax gamma pAlpha qAlpha theta score := by
  unfold aciStepClamped
  rw [int_min_eq_ite, int_max_eq_ite]
  (repeat split) <;> omega

private theorem aciClampedThresholdAt_upper_invariant
    (thetaMin thetaMax theta0 gamma pAlpha qAlpha sMax : Int) (scores : Nat → Int) (T : Nat)
    (hGamma : 0 < gamma) (hP : 0 < pAlpha) (hPQ : pAlpha < qAlpha)
    (hMinEnv : thetaMin ≤ sMax + gamma * (qAlpha - pAlpha))
    (hInit : theta0 ≤ sMax)
    (hScores : ∀ t, t < T → scores t ≤ sMax) :
    aciClampedThresholdAt thetaMin thetaMax theta0 gamma pAlpha qAlpha scores T ≤
      sMax + gamma * (qAlpha - pAlpha) := by
  induction T with
  | zero =>
    unfold aciClampedThresholdAt
    have hDiffPos : 0 < qAlpha - pAlpha := by omega
    have hUpPos : 0 < gamma * (qAlpha - pAlpha) := Int.mul_pos hGamma hDiffPos
    omega
  | succ t ih =>
    unfold aciClampedThresholdAt
    have hPrev :
        aciClampedThresholdAt thetaMin thetaMax theta0 gamma pAlpha qAlpha scores t ≤
          sMax + gamma * (qAlpha - pAlpha) :=
      ih (fun i hi => hScores i (Nat.lt_succ_of_lt hi))
    have hScoreT : scores t ≤ sMax := hScores t (Nat.lt_succ_self t)
    have hRawEnv :
        aciStep gamma pAlpha qAlpha
          (aciClampedThresholdAt thetaMin thetaMax theta0 gamma pAlpha qAlpha scores t)
          (scores t) ≤ sMax + gamma * (qAlpha - pAlpha) :=
      aciStep_le_envelope gamma pAlpha qAlpha sMax _ (scores t) hGamma hP hPrev hScoreT
    unfold aciStepClamped
    rw [int_min_eq_ite, int_max_eq_ite]
    (repeat split) <;> omega

private theorem aciClamped_telescoping_sub_ineq
    (thetaMin thetaMax theta0 gamma pAlpha qAlpha sMax : Int) (scores : Nat → Int) (T : Nat)
    (hGamma : 0 < gamma) (hP : 0 < pAlpha) (hPQ : pAlpha < qAlpha)
    (hMinEnv : thetaMin ≤ sMax + gamma * (qAlpha - pAlpha))
    (hCap : sMax + gamma * (qAlpha - pAlpha) ≤ thetaMax)
    (hInit : theta0 ≤ sMax)
    (hScores : ∀ t, t < T → scores t ≤ sMax) :
    gamma * (qAlpha * aciClampedErrorCount thetaMin thetaMax theta0 gamma pAlpha qAlpha scores T -
      pAlpha * Int.ofNat T) ≤
      aciClampedThresholdAt thetaMin thetaMax theta0 gamma pAlpha qAlpha scores T - theta0 := by
  induction T with
  | zero =>
    unfold aciClampedThresholdAt aciClampedErrorCount
    have hZero : Int.ofNat 0 = 0 := rfl
    rw [hZero, Int.mul_zero, Int.mul_zero, Int.sub_zero, Int.mul_zero, Int.sub_self]
    omega
  | succ t ih =>
    unfold aciClampedThresholdAt aciClampedErrorCount
    have hSubScores : ∀ i, i < t → scores i ≤ sMax :=
      fun i hi => hScores i (Nat.lt_succ_of_lt hi)
    have hIH := ih hSubScores
    have hPrevEnv :
        aciClampedThresholdAt thetaMin thetaMax theta0 gamma pAlpha qAlpha scores t ≤
          sMax + gamma * (qAlpha - pAlpha) :=
      aciClampedThresholdAt_upper_invariant thetaMin thetaMax theta0 gamma pAlpha qAlpha sMax
        scores t hGamma hP hPQ hMinEnv hInit hSubScores
    have hScoreT : scores t ≤ sMax := hScores t (Nat.lt_succ_self t)
    have hRawEnv :
        aciStep gamma pAlpha qAlpha
          (aciClampedThresholdAt thetaMin thetaMax theta0 gamma pAlpha qAlpha scores t)
          (scores t) ≤ sMax + gamma * (qAlpha - pAlpha) :=
      aciStep_le_envelope gamma pAlpha qAlpha sMax _ (scores t) hGamma hP hPrevEnv hScoreT
    have hRawMax :
        aciStep gamma pAlpha qAlpha
          (aciClampedThresholdAt thetaMin thetaMax theta0 gamma pAlpha qAlpha scores t)
          (scores t) ≤ thetaMax :=
      Int.le_trans hRawEnv hCap
    have hMinMax : thetaMin ≤ thetaMax := Int.le_trans hMinEnv hCap
    have hStepGe :
        aciClampedThresholdAt thetaMin thetaMax theta0 gamma pAlpha qAlpha scores t +
          gamma *
            (qAlpha *
              errInd (aciClampedThresholdAt thetaMin thetaMax theta0 gamma pAlpha qAlpha scores t)
                (scores t) - pAlpha) ≤
          aciStepClamped thetaMin thetaMax gamma pAlpha qAlpha
            (aciClampedThresholdAt thetaMin thetaMax theta0 gamma pAlpha qAlpha scores t)
            (scores t) :=
      aciStepClamped_ge_aciStep_of_le_max thetaMin thetaMax gamma pAlpha qAlpha _ (scores t)
        hMinMax hRawMax
    have hNat : Int.ofNat (t + 1) = Int.ofNat t + 1 := rfl
    rw [hNat,
        Int.mul_add qAlpha
          (aciClampedErrorCount thetaMin thetaMax theta0 gamma pAlpha qAlpha scores t)
          (errInd (aciClampedThresholdAt thetaMin thetaMax theta0 gamma pAlpha qAlpha scores t)
            (scores t)),
        Int.mul_add pAlpha (Int.ofNat t) 1,
        Int.mul_one]
    have hInner :
        qAlpha * aciClampedErrorCount thetaMin thetaMax theta0 gamma pAlpha qAlpha scores t +
          qAlpha *
            errInd (aciClampedThresholdAt thetaMin thetaMax theta0 gamma pAlpha qAlpha scores t)
              (scores t) -
          (pAlpha * Int.ofNat t + pAlpha) =
          (qAlpha * aciClampedErrorCount thetaMin thetaMax theta0 gamma pAlpha qAlpha scores t -
            pAlpha * Int.ofNat t) +
          (qAlpha *
            errInd (aciClampedThresholdAt thetaMin thetaMax theta0 gamma pAlpha qAlpha scores t)
              (scores t) - pAlpha) := by
      omega
    rw [hInner, Int.mul_add]
    omega

/-- Clamped version of `aci_adversarial_miscoverage_upper_bound`: if in addition
    `thetaMin ≤ sMax + gamma * (qAlpha - pAlpha) ≤ thetaMax`, the clamped threshold and the
    clamped exceedance count satisfy the same two upper bounds. -/
theorem aci_clamped_adversarial_miscoverage_upper_bound
    (thetaMin thetaMax theta0 gamma pAlpha qAlpha sMax : Int) (scores : Nat → Int) (T : Nat)
    (hGamma : 0 < gamma) (hP : 0 < pAlpha) (hPQ : pAlpha < qAlpha)
    (hMinEnv : thetaMin ≤ sMax + gamma * (qAlpha - pAlpha))
    (hCap : sMax + gamma * (qAlpha - pAlpha) ≤ thetaMax)
    (hInit : theta0 ≤ sMax)
    (hScores : ∀ t, t < T → scores t ≤ sMax) :
    aciClampedThresholdAt thetaMin thetaMax theta0 gamma pAlpha qAlpha scores T ≤
      sMax + gamma * (qAlpha - pAlpha) ∧
    gamma * qAlpha * aciClampedErrorCount thetaMin thetaMax theta0 gamma pAlpha qAlpha scores T ≤
      gamma * pAlpha * Int.ofNat T + (sMax + gamma * (qAlpha - pAlpha) - theta0) := by
  have hUpper :=
    aciClampedThresholdAt_upper_invariant thetaMin thetaMax theta0 gamma pAlpha qAlpha sMax
      scores T hGamma hP hPQ hMinEnv hInit hScores
  refine ⟨hUpper, ?_⟩
  have hSub :=
    aciClamped_telescoping_sub_ineq thetaMin thetaMax theta0 gamma pAlpha qAlpha sMax
      scores T hGamma hP hPQ hMinEnv hCap hInit hScores
  rw [Int.mul_sub, ← Int.mul_assoc gamma qAlpha, ← Int.mul_assoc gamma pAlpha] at hSub
  omega

private theorem aciClampedThresholdAt_eq_unclamped_aux
    (thetaMin thetaMax theta0 gamma pAlpha qAlpha sMin sMax : Int) (scores : Nat → Int) (T : Nat)
    (hGamma : 0 < gamma) (hP : 0 < pAlpha) (hPQ : pAlpha < qAlpha)
    (hMinBox : thetaMin ≤ sMin - gamma * pAlpha)
    (hMaxBox : sMax + gamma * (qAlpha - pAlpha) ≤ thetaMax)
    (hInitLo : sMin ≤ theta0) (hInitHi : theta0 ≤ sMax)
    (hScoresLo : ∀ t, t < T → sMin ≤ scores t)
    (hScoresHi : ∀ t, t < T → scores t ≤ sMax) :
    aciClampedThresholdAt thetaMin thetaMax theta0 gamma pAlpha qAlpha scores T =
      aciThresholdAt theta0 gamma pAlpha qAlpha scores T := by
  induction T with
  | zero => rfl
  | succ t ih =>
    have hSubLo : ∀ i, i < t → sMin ≤ scores i := fun i hi => hScoresLo i (Nat.lt_succ_of_lt hi)
    have hSubHi : ∀ i, i < t → scores i ≤ sMax := fun i hi => hScoresHi i (Nat.lt_succ_of_lt hi)
    unfold aciClampedThresholdAt aciThresholdAt
    rw [ih hSubLo hSubHi]
    have hStepLo :
        sMin - gamma * pAlpha ≤
          aciThresholdAt theta0 gamma pAlpha qAlpha scores (t + 1) :=
      aci_threshold_lower_invariant theta0 gamma pAlpha qAlpha sMin scores (t + 1)
        hGamma hP hPQ hInitLo hScoresLo
    have hStepHi :
        aciThresholdAt theta0 gamma pAlpha qAlpha scores (t + 1) ≤
          sMax + gamma * (qAlpha - pAlpha) :=
      aci_threshold_upper_invariant theta0 gamma pAlpha qAlpha sMax scores (t + 1)
        hGamma hP hPQ hInitHi hScoresHi
    unfold aciThresholdAt at hStepLo hStepHi
    exact aciStepClamped_eq_aciStep_of_mem thetaMin thetaMax gamma pAlpha qAlpha
      (aciThresholdAt theta0 gamma pAlpha qAlpha scores t) (scores t)
      (Int.le_trans hMinBox hStepLo) (Int.le_trans hStepHi hMaxBox)

/-- Exact trajectory coincidence between clamped and unclamped ACI whenever `[thetaMin, thetaMax]`
    contains `[sMin - gamma * pAlpha, sMax + gamma * (qAlpha - pAlpha)]`. -/
theorem aciClamped_eq_unclamped_on_box
    (thetaMin thetaMax theta0 gamma pAlpha qAlpha sMin sMax : Int) (scores : Nat → Int) (T : Nat)
    (hGamma : 0 < gamma) (hP : 0 < pAlpha) (hPQ : pAlpha < qAlpha)
    (hMinBox : thetaMin ≤ sMin - gamma * pAlpha)
    (hMaxBox : sMax + gamma * (qAlpha - pAlpha) ≤ thetaMax)
    (hInitLo : sMin ≤ theta0) (hInitHi : theta0 ≤ sMax)
    (hScoresLo : ∀ t, t < T → sMin ≤ scores t)
    (hScoresHi : ∀ t, t < T → scores t ≤ sMax) :
    aciClampedThresholdAt thetaMin thetaMax theta0 gamma pAlpha qAlpha scores T =
      aciThresholdAt theta0 gamma pAlpha qAlpha scores T ∧
    aciClampedErrorCount thetaMin thetaMax theta0 gamma pAlpha qAlpha scores T =
      aciErrorCount theta0 gamma pAlpha qAlpha scores T := by
  refine ⟨aciClampedThresholdAt_eq_unclamped_aux thetaMin thetaMax theta0 gamma pAlpha qAlpha
            sMin sMax scores T hGamma hP hPQ hMinBox hMaxBox hInitLo hInitHi hScoresLo hScoresHi, ?_⟩
  induction T with
  | zero => rfl
  | succ t ih =>
    have hSubLo : ∀ i, i < t → sMin ≤ scores i := fun i hi => hScoresLo i (Nat.lt_succ_of_lt hi)
    have hSubHi : ∀ i, i < t → scores i ≤ sMax := fun i hi => hScoresHi i (Nat.lt_succ_of_lt hi)
    have hThPrev :=
      aciClampedThresholdAt_eq_unclamped_aux thetaMin thetaMax theta0 gamma pAlpha qAlpha
        sMin sMax scores t hGamma hP hPQ hMinBox hMaxBox hInitLo hInitHi hSubLo hSubHi
    unfold aciClampedErrorCount aciErrorCount
    rw [ih hSubLo hSubHi, hThPrev]

/-! ## Online 4-Regime Dual-Shift Concept-Subspace Firewall (`Vec` / `Mat`) -/

/-- Dynamic threshold state for the online 4-regime Dual-Shift Concept-Subspace Firewall:
    `epsNullSq` gates orthogonal `ker(Qᵀ)` anomalies, `epsSpanSq` gates precision-whitened
    `span(Q)` covariate shifts, and `epsMahSq` bounds cross-model subspace alignment drift. -/
structure OnlineDualThresholds where
  epsNullSq : Int
  epsSpanSq : Int
  epsMahSq : Int
  deriving DecidableEq, Repr

/-- Zero-axiom (`[]`) structural boolean equality on `OnlineDualThresholds`. -/
def onlineDualThresholdsEqBool (t1 t2 : OnlineDualThresholds) : Bool :=
  decide (t1.epsNullSq = t2.epsNullSq) &&
  decide (t1.epsSpanSq = t2.epsSpanSq) &&
  decide (t1.epsMahSq = t2.epsMahSq)

/-- Equivalence between `onlineDualThresholdsEqBool` and propositional equality. -/
theorem onlineDualThresholdsEqBool_eq_true_iff (t1 t2 : OnlineDualThresholds) :
    onlineDualThresholdsEqBool t1 t2 = true ↔ t1 = t2 := by
  cases t1 with
  | mk n1 s1 m1 =>
    cases t2 with
    | mk n2 s2 m2 =>
      unfold onlineDualThresholdsEqBool
      dsimp only
      refine ⟨?_, ?_⟩
      · intro h
        rw [Bool.and_eq_true, Bool.and_eq_true] at h
        rcases h with ⟨⟨hn, hs⟩, hm⟩
        have hnEq : n1 = n2 := of_decide_eq_true hn
        have hsEq : s1 = s2 := of_decide_eq_true hs
        have hmEq : m1 = m2 := of_decide_eq_true hm
        rw [hnEq, hsEq, hmEq]
      · intro h
        injection h with hnEq hsEq hmEq
        rw [hnEq, hsEq, hmEq]
        simp only [decide_true, Bool.true_and]

/-- Single online step of the 4-regime Dual-Shift Concept-Subspace Firewall:
    1. Evaluates `evaluateDualFirewall` on `z2` at pre-step thresholds `th`,
    2. Observes exact target nonconformity energies `(NullResidualSq s Q z2, InSpanShiftSq Wspan muSpan sSpan Q z2)`,
    3. Adapts `(th.epsNullSq, th.epsSpanSq)` via `aciStepClamped` for step `t + 1`. -/
def stepOnlineDualFirewall {d2 r rSpan k : Nat}
    (Q : Mat d2 k) (W : Mat r k) (Wspan : Mat rSpan k)
    (muSpan : Vec k) (h : Vec k) (g : Vec r)
    (s sMah sSpan q tau epsIsoSq : Int)
    (nullMin nullMax spanMin spanMax gammaNull gammaSpan pAlpha qAlpha : Int)
    (th : OnlineDualThresholds) (z2 : Vec d2) :
    DualFirewallDecision k × OnlineDualThresholds :=
  let dec := evaluateDualFirewall Q W Wspan muSpan h g
    s sMah sSpan q tau th.epsMahSq epsIsoSq th.epsNullSq th.epsSpanSq z2
  let nullSq := NullResidualSq s Q z2
  let spanSq := InSpanShiftSq Wspan muSpan sSpan Q z2
  let th' : OnlineDualThresholds := {
    epsNullSq := aciStepClamped nullMin nullMax gammaNull pAlpha qAlpha th.epsNullSq nullSq
    epsSpanSq := aciStepClamped spanMin spanMax gammaSpan pAlpha qAlpha th.epsSpanSq spanSq
    epsMahSq := th.epsMahSq
  }
  (dec, th')

/-- Runs `stepOnlineDualFirewall` sequentially across a stream `z2Stream : List (Vec d2)`,
    returning the per-step `DualFirewallDecision k` trace and final `OnlineDualThresholds`. -/
def runOnlineDualFirewallStream {d2 r rSpan k : Nat}
    (Q : Mat d2 k) (W : Mat r k) (Wspan : Mat rSpan k)
    (muSpan : Vec k) (h : Vec k) (g : Vec r)
    (s sMah sSpan q tau epsIsoSq : Int)
    (nullMin nullMax spanMin spanMax gammaNull gammaSpan pAlpha qAlpha : Int)
    (th : OnlineDualThresholds) (z2Stream : List (Vec d2)) :
    List (DualFirewallDecision k) × OnlineDualThresholds :=
  match z2Stream with
  | [] => ([], th)
  | z2 :: rest =>
    let stepRes := stepOnlineDualFirewall Q W Wspan muSpan h g
      s sMah sSpan q tau epsIsoSq
      nullMin nullMax spanMin spanMax gammaNull gammaSpan pAlpha qAlpha
      th z2
    let tailRes := runOnlineDualFirewallStream Q W Wspan muSpan h g
      s sMah sSpan q tau epsIsoSq
      nullMin nullMax spanMin spanMax gammaNull gammaSpan pAlpha qAlpha
      stepRes.2 rest
    (stepRes.1 :: tailRes.1, tailRes.2)
termination_by structural z2Stream

/-- Per-step soundness of `stepOnlineDualFirewall` (`Vec` / `Mat` form; the list form is
    `fastStepOnlineDualFirewall_sound`). Hypotheses: `0 < sMah`, `nullMin ≤ nullMax`,
    `spanMin ≤ spanMax`; the step started from thresholds `th` returns
    `(PassQuantized code, th')`; and the pair residual bounds
    `WhitenedResidualSq W P Q z1 z2 ≤ th.epsMahSq` and `AlignmentResidualSq P Q z1 z2 ≤ epsIsoSq`
    hold (`hMah`, `hIso`; they involve the source vector `z₁`, which the step does not read).
    Conclusion: `NullResidualSq s Q z2 ≤ th.epsNullSq`,
    `InSpanShiftSq Wspan muSpan sSpan Q z2 ≤ th.epsSpanSq`, `code = quantizeVec q (Qᵀ z₂)`,
    `tau ≤ ⟨h, Pᵀ z₁⟩`, the updated thresholds lie in `[nullMin, nullMax]` and
    `[spanMin, spanMax]`, and `th'.epsMahSq = th.epsMahSq` (the whitened-residual threshold is
    not updated). -/
theorem stepOnlineDualFirewall_sound {d1 d2 r rSpan k : Nat}
    (P : Mat d1 k) (Q : Mat d2 k) (W : Mat r k) (Wspan : Mat rSpan k)
    (muSpan : Vec k) (h : Vec k) (g : Vec r)
    (s sMah sSpan q tau epsIsoSq : Int)
    (nullMin nullMax spanMin spanMax gammaNull gammaSpan pAlpha qAlpha : Int)
    (th th' : OnlineDualThresholds)
    (z1 : Vec d1) (z2 : Vec d2) (code : Vec k)
    (hsMah : 0 < sMah)
    (hNullBox : nullMin ≤ nullMax) (hSpanBox : spanMin ≤ spanMax)
    (hStep :
      stepOnlineDualFirewall Q W Wspan muSpan h g
        s sMah sSpan q tau epsIsoSq
        nullMin nullMax spanMin spanMax gammaNull gammaSpan pAlpha qAlpha
        th z2 = (DualFirewallDecision.PassQuantized code, th'))
    (hMah : WhitenedResidualSq W P Q z1 z2 ≤ th.epsMahSq)
    (hIso : AlignmentResidualSq P Q z1 z2 ≤ epsIsoSq) :
    NullResidualSq s Q z2 ≤ th.epsNullSq ∧
    InSpanShiftSq Wspan muSpan sSpan Q z2 ≤ th.epsSpanSq ∧
    code = quantizeVec q (projectSubspace Q z2) ∧
    tau ≤ dot h (matVec (transpose P) z1) ∧
    nullMin ≤ th'.epsNullSq ∧ th'.epsNullSq ≤ nullMax ∧
    spanMin ≤ th'.epsSpanSq ∧ th'.epsSpanSq ≤ spanMax ∧
    th'.epsMahSq = th.epsMahSq := by
  unfold stepOnlineDualFirewall at hStep
  dsimp only at hStep
  injection hStep with hDec hTh'
  have hBase :=
    evaluateDualFirewall_sound P Q W Wspan muSpan h g
      s sMah sSpan q tau th.epsMahSq epsIsoSq th.epsNullSq th.epsSpanSq
      z1 z2 code hsMah hDec hMah hIso
  rcases hBase with ⟨hNull, hSpan, hCode, hSafe⟩
  rw [← hTh']
  dsimp only
  have hNBounds :=
    aciStepClamped_bounds nullMin nullMax gammaNull pAlpha qAlpha
      th.epsNullSq (NullResidualSq s Q z2) hNullBox
  have hSBounds :=
    aciStepClamped_bounds spanMin spanMax gammaSpan pAlpha qAlpha
      th.epsSpanSq (InSpanShiftSq Wspan muSpan sSpan Q z2) hSpanBox
  exact ⟨hNull, ⟨hSpan, ⟨hCode, ⟨hSafe, ⟨hNBounds.1, ⟨hNBounds.2, ⟨hSBounds.1, ⟨hSBounds.2, rfl⟩⟩⟩⟩⟩⟩⟩⟩

/-- Canonical `Nat → Vec d` indexing into `List (Vec d)` with `zeroVec d` fallback. -/
def vecStreamGet (d : Nat) (xs : List (Vec d)) (idx : Nat) : Vec d :=
  match xs with
  | [] => zeroVec d
  | x :: xs' =>
    match idx with
    | 0 => x
    | Nat.succ idx' => vecStreamGet d xs' idx'
termination_by structural xs

private theorem aciClampedThresholdAt_cons
    (thetaMin thetaMax theta0 gamma pAlpha qAlpha s0 : Int)
    (tailScores : Nat → Int) (t : Nat) :
    aciClampedThresholdAt thetaMin thetaMax theta0 gamma pAlpha qAlpha
      (fun idx => match idx with | 0 => s0 | Nat.succ idx' => tailScores idx') (t + 1) =
      aciClampedThresholdAt thetaMin thetaMax
        (aciStepClamped thetaMin thetaMax gamma pAlpha qAlpha theta0 s0)
        gamma pAlpha qAlpha tailScores t := by
  induction t with
  | zero => rfl
  | succ n ih =>
    unfold aciClampedThresholdAt
    dsimp only
    rw [ih]

private theorem aciClampedErrorCount_cons
    (thetaMin thetaMax theta0 gamma pAlpha qAlpha s0 : Int)
    (tailScores : Nat → Int) (t : Nat) :
    aciClampedErrorCount thetaMin thetaMax theta0 gamma pAlpha qAlpha
      (fun idx => match idx with | 0 => s0 | Nat.succ idx' => tailScores idx') (t + 1) =
      errInd theta0 s0 +
        aciClampedErrorCount thetaMin thetaMax
          (aciStepClamped thetaMin thetaMax gamma pAlpha qAlpha theta0 s0)
          gamma pAlpha qAlpha tailScores t := by
  induction t with
  | zero =>
    change 0 + errInd theta0 s0 = errInd theta0 s0 + 0
    omega
  | succ n ih =>
    unfold aciClampedErrorCount
    dsimp only
    rw [ih, aciClampedThresholdAt_cons]
    omega

private theorem aciThresholdAt_cons
    (theta0 gamma pAlpha qAlpha s0 : Int)
    (tailScores : Nat → Int) (t : Nat) :
    aciThresholdAt theta0 gamma pAlpha qAlpha
      (fun idx => match idx with | 0 => s0 | Nat.succ idx' => tailScores idx') (t + 1) =
      aciThresholdAt (aciStep gamma pAlpha qAlpha theta0 s0) gamma pAlpha qAlpha tailScores t := by
  induction t with
  | zero => rfl
  | succ n ih =>
    unfold aciThresholdAt
    dsimp only
    rw [ih]

private theorem aciErrorCount_cons
    (theta0 gamma pAlpha qAlpha s0 : Int)
    (tailScores : Nat → Int) (t : Nat) :
    aciErrorCount theta0 gamma pAlpha qAlpha
      (fun idx => match idx with | 0 => s0 | Nat.succ idx' => tailScores idx') (t + 1) =
      errInd theta0 s0 +
        aciErrorCount (aciStep gamma pAlpha qAlpha theta0 s0) gamma pAlpha qAlpha tailScores t := by
  induction t with
  | zero =>
    change 0 + errInd theta0 s0 = errInd theta0 s0 + 0
    omega
  | succ n ih =>
    unfold aciErrorCount
    dsimp only
    rw [ih, aciThresholdAt_cons]
    omega

/-- Exact threshold trajectory bridge connecting `runOnlineDualFirewallStream` over any stream
    `z2Stream : List (Vec d2)` directly to `aciClampedThresholdAt` on the induced orthogonal-null
    and in-subspace Mahalanobis residual streams. -/
theorem runOnlineDualFirewallStream_thresholds_eq {d2 r rSpan k : Nat}
    (Q : Mat d2 k) (W : Mat r k) (Wspan : Mat rSpan k)
    (muSpan : Vec k) (h : Vec k) (g : Vec r)
    (s sMah sSpan q tau epsIsoSq : Int)
    (nullMin nullMax spanMin spanMax gammaNull gammaSpan pAlpha qAlpha : Int)
    (th : OnlineDualThresholds) (z2Stream : List (Vec d2)) :
    (runOnlineDualFirewallStream Q W Wspan muSpan h g
      s sMah sSpan q tau epsIsoSq
      nullMin nullMax spanMin spanMax gammaNull gammaSpan pAlpha qAlpha
      th z2Stream).2 =
      { epsNullSq :=
          aciClampedThresholdAt nullMin nullMax th.epsNullSq gammaNull pAlpha qAlpha
            (fun idx => NullResidualSq s Q (vecStreamGet d2 z2Stream idx)) z2Stream.length
        epsSpanSq :=
          aciClampedThresholdAt spanMin spanMax th.epsSpanSq gammaSpan pAlpha qAlpha
            (fun idx => InSpanShiftSq Wspan muSpan sSpan Q (vecStreamGet d2 z2Stream idx)) z2Stream.length
        epsMahSq := th.epsMahSq } := by
  induction z2Stream generalizing th with
  | nil => rfl
  | cons z2 rest ih =>
    unfold runOnlineDualFirewallStream stepOnlineDualFirewall
    dsimp only
    rw [ih]
    dsimp only
    have hN :=
      (aciClampedThresholdAt_cons nullMin nullMax th.epsNullSq gammaNull pAlpha qAlpha
        (NullResidualSq s Q z2)
        (fun idx => NullResidualSq s Q (vecStreamGet d2 rest idx)) rest.length).symm
    have hS :=
      (aciClampedThresholdAt_cons spanMin spanMax th.epsSpanSq gammaSpan pAlpha qAlpha
        (InSpanShiftSq Wspan muSpan sSpan Q z2)
        (fun idx => InSpanShiftSq Wspan muSpan sSpan Q (vecStreamGet d2 rest idx)) rest.length).symm
    have hNDef :
        (fun idx => NullResidualSq s Q (vecStreamGet d2 (z2 :: rest) idx)) =
          (fun idx => match idx with
            | 0 => NullResidualSq s Q z2
            | Nat.succ idx' => NullResidualSq s Q (vecStreamGet d2 rest idx')) := by
      funext idx
      cases idx <;> rfl
    have hSDef :
        (fun idx => InSpanShiftSq Wspan muSpan sSpan Q (vecStreamGet d2 (z2 :: rest) idx)) =
          (fun idx => match idx with
            | 0 => InSpanShiftSq Wspan muSpan sSpan Q z2
            | Nat.succ idx' => InSpanShiftSq Wspan muSpan sSpan Q (vecStreamGet d2 rest idx')) := by
      funext idx
      cases idx <;> rfl
    rw [hN, hS, ← hNDef, ← hSDef]
    rfl

/-! ## Bounded-Depth Binary-CPS `FastEval` `List Int` Companions (`collectAxioms == []`) -/

private inductive AciRunState where
  | mk (scores : List Int) (theta errCount : Int)

private def mkStrictAciState (scores : List Int) (theta errCount : Int) : AciRunState :=
  strictInt theta fun thN =>
  strictInt errCount fun errN =>
    AciRunState.mk scores thN errN

private def aciClampedStep1
    (thetaMin thetaMax gamma pAlpha qAlpha : Int) (st : AciRunState) : AciRunState :=
  AciRunState.casesOn st fun scores theta errCount =>
    List.casesOn scores (mkStrictAciState [] theta errCount) fun s rest =>
      let e := errInd theta s
      let nextTh := aciStepClamped thetaMin thetaMax gamma pAlpha qAlpha theta s
      mkStrictAciState rest nextTh (Int.add errCount e)

private def aciUnclampedStep1
    (gamma pAlpha qAlpha : Int) (st : AciRunState) : AciRunState :=
  AciRunState.casesOn st fun scores theta errCount =>
    List.casesOn scores (mkStrictAciState [] theta errCount) fun s rest =>
      let e := errInd theta s
      let nextTh := aciStep gamma pAlpha qAlpha theta s
      mkStrictAciState rest nextTh (Int.add errCount e)

private def chainAciRun (f g : AciRunState → AciRunState) (st : AciRunState) : AciRunState :=
  AciRunState.casesOn st fun scores theta errCount =>
    List.casesOn scores (AciRunState.mk [] theta errCount) fun s rest =>
      AciRunState.casesOn (f (AciRunState.mk (s :: rest) theta errCount))
        fun midScores midTheta midErr =>
          List.casesOn midScores (AciRunState.mk [] midTheta midErr) fun sMid restMid =>
            g (AciRunState.mk (sMid :: restMid) midTheta midErr)

private def aciClampedRun2 (a b g p q : Int) : AciRunState → AciRunState :=
  chainAciRun (aciClampedStep1 a b g p q) (aciClampedStep1 a b g p q)
private def aciClampedRun4 (a b g p q : Int) : AciRunState → AciRunState :=
  chainAciRun (aciClampedRun2 a b g p q) (aciClampedRun2 a b g p q)
private def aciClampedRun8 (a b g p q : Int) : AciRunState → AciRunState :=
  chainAciRun (aciClampedRun4 a b g p q) (aciClampedRun4 a b g p q)
private def aciClampedRun16 (a b g p q : Int) : AciRunState → AciRunState :=
  chainAciRun (aciClampedRun8 a b g p q) (aciClampedRun8 a b g p q)
private def aciClampedRun32 (a b g p q : Int) : AciRunState → AciRunState :=
  chainAciRun (aciClampedRun16 a b g p q) (aciClampedRun16 a b g p q)
private def aciClampedRun64 (a b g p q : Int) : AciRunState → AciRunState :=
  chainAciRun (aciClampedRun32 a b g p q) (aciClampedRun32 a b g p q)
private def aciClampedRun128 (a b g p q : Int) : AciRunState → AciRunState :=
  chainAciRun (aciClampedRun64 a b g p q) (aciClampedRun64 a b g p q)
private def aciClampedRun256 (a b g p q : Int) : AciRunState → AciRunState :=
  chainAciRun (aciClampedRun128 a b g p q) (aciClampedRun128 a b g p q)
private def aciClampedRun512 (a b g p q : Int) : AciRunState → AciRunState :=
  chainAciRun (aciClampedRun256 a b g p q) (aciClampedRun256 a b g p q)
private def aciClampedRun1024 (a b g p q : Int) : AciRunState → AciRunState :=
  chainAciRun (aciClampedRun512 a b g p q) (aciClampedRun512 a b g p q)
private def aciClampedRun2048 (a b g p q : Int) : AciRunState → AciRunState :=
  chainAciRun (aciClampedRun1024 a b g p q) (aciClampedRun1024 a b g p q)
private def aciClampedRun4096 (a b g p q : Int) : AciRunState → AciRunState :=
  chainAciRun (aciClampedRun2048 a b g p q) (aciClampedRun2048 a b g p q)

private def aciClampedSlow
    (thetaMin thetaMax gamma pAlpha qAlpha : Int)
    (scores : List Int) : Int → Int → Int × Int :=
  match scores with
  | [] => fun theta errCount => (theta, errCount)
  | s :: rest => fun theta errCount =>
    let e := errInd theta s
    let nextTh := aciStepClamped thetaMin thetaMax gamma pAlpha qAlpha theta s
    strictInt nextTh fun thN =>
    strictInt (Int.add errCount e) fun errN =>
      aciClampedSlow thetaMin thetaMax gamma pAlpha qAlpha rest thN errN
termination_by structural scores

/-- Clamped integer ACI stream evaluator returning `(finalTheta, cumulativeErrors)` (`[]` axioms):
    a fast path of 4,096 steps, then structural recursion on what is left. -/
def fastAciRunClampedList
    (thetaMin thetaMax theta0 gamma pAlpha qAlpha : Int)
    (scores : List Int) : Int × Int :=
  AciRunState.casesOn
    (aciClampedRun4096 thetaMin thetaMax gamma pAlpha qAlpha (mkStrictAciState scores theta0 0))
    fun remScores midTheta midErr =>
      aciClampedSlow thetaMin thetaMax gamma pAlpha qAlpha remScores midTheta midErr

private def aciUnclampedRun2 (g p q : Int) : AciRunState → AciRunState :=
  chainAciRun (aciUnclampedStep1 g p q) (aciUnclampedStep1 g p q)
private def aciUnclampedRun4 (g p q : Int) : AciRunState → AciRunState :=
  chainAciRun (aciUnclampedRun2 g p q) (aciUnclampedRun2 g p q)
private def aciUnclampedRun8 (g p q : Int) : AciRunState → AciRunState :=
  chainAciRun (aciUnclampedRun4 g p q) (aciUnclampedRun4 g p q)
private def aciUnclampedRun16 (g p q : Int) : AciRunState → AciRunState :=
  chainAciRun (aciUnclampedRun8 g p q) (aciUnclampedRun8 g p q)
private def aciUnclampedRun32 (g p q : Int) : AciRunState → AciRunState :=
  chainAciRun (aciUnclampedRun16 g p q) (aciUnclampedRun16 g p q)
private def aciUnclampedRun64 (g p q : Int) : AciRunState → AciRunState :=
  chainAciRun (aciUnclampedRun32 g p q) (aciUnclampedRun32 g p q)
private def aciUnclampedRun128 (g p q : Int) : AciRunState → AciRunState :=
  chainAciRun (aciUnclampedRun64 g p q) (aciUnclampedRun64 g p q)
private def aciUnclampedRun256 (g p q : Int) : AciRunState → AciRunState :=
  chainAciRun (aciUnclampedRun128 g p q) (aciUnclampedRun128 g p q)
private def aciUnclampedRun512 (g p q : Int) : AciRunState → AciRunState :=
  chainAciRun (aciUnclampedRun256 g p q) (aciUnclampedRun256 g p q)
private def aciUnclampedRun1024 (g p q : Int) : AciRunState → AciRunState :=
  chainAciRun (aciUnclampedRun512 g p q) (aciUnclampedRun512 g p q)
private def aciUnclampedRun2048 (g p q : Int) : AciRunState → AciRunState :=
  chainAciRun (aciUnclampedRun1024 g p q) (aciUnclampedRun1024 g p q)
private def aciUnclampedRun4096 (g p q : Int) : AciRunState → AciRunState :=
  chainAciRun (aciUnclampedRun2048 g p q) (aciUnclampedRun2048 g p q)

private def aciUnclampedSlow
    (gamma pAlpha qAlpha : Int)
    (scores : List Int) : Int → Int → Int × Int :=
  match scores with
  | [] => fun theta errCount => (theta, errCount)
  | s :: rest => fun theta errCount =>
    let e := errInd theta s
    let nextTh := aciStep gamma pAlpha qAlpha theta s
    strictInt nextTh fun thN =>
    strictInt (Int.add errCount e) fun errN =>
      aciUnclampedSlow gamma pAlpha qAlpha rest thN errN
termination_by structural scores

/-- Integer ACI stream evaluator returning `(finalTheta, cumulativeErrors)` (`[]` axioms):
    a fast path of 4,096 steps, then structural recursion on what is left. -/
def fastAciRunList
    (theta0 gamma pAlpha qAlpha : Int)
    (scores : List Int) : Int × Int :=
  AciRunState.casesOn
    (aciUnclampedRun4096 gamma pAlpha qAlpha (mkStrictAciState scores theta0 0))
    fun remScores midTheta midErr =>
      aciUnclampedSlow gamma pAlpha qAlpha remScores midTheta midErr

/-- Bounded-depth static split-conformal error counter over `scores : List Int` (`[]` axioms). -/
def fastStaticErrorCountList (thetaStatic : Int) (scores : List Int) : Int :=
  (fastAciRunClampedList thetaStatic thetaStatic thetaStatic 0 0 1 scores).2

/-- Fast $O(k (d_2 + r + r_{\mathrm{span}}))$ single online Dual-Shift Firewall step (`[]` axioms):
    evaluates `fastEvaluateDualFirewall` at `th` and updates `(th.epsNullSq, th.epsSpanSq)` via
    `aciStepClamped` with constructor-normalized `Int` accumulators. -/
def fastStepOnlineDualFirewall
    (qCols wRows wSpanRows : List (List Int))
    (muSpan h g : List Int)
    (s sMah sSpan q tau epsIsoSq : Int)
    (nullMin nullMax spanMin spanMax gammaNull gammaSpan pAlpha qAlpha : Int)
    (th : OnlineDualThresholds) (z2 : List Int) :
    FastDualFirewallDecision × OnlineDualThresholds :=
  let dec := fastEvaluateDualFirewall qCols wRows wSpanRows muSpan h g
    s sMah sSpan q tau th.epsMahSq epsIsoSq th.epsNullSq th.epsSpanSq z2
  let nullSq := fastNullResidualSq s qCols z2
  let spanSq := fastInSpanShiftSq wSpanRows muSpan sSpan qCols z2
  strictInt (aciStepClamped nullMin nullMax gammaNull pAlpha qAlpha th.epsNullSq nullSq) fun epsNullNext =>
  strictInt (aciStepClamped spanMin spanMax gammaSpan pAlpha qAlpha th.epsSpanSq spanSq) fun epsSpanNext =>
    (dec, { epsNullSq := epsNullNext, epsSpanSq := epsSpanNext, epsMahSq := th.epsMahSq })

/-- Sequential online Dual-Shift Firewall stream runner over `z2Stream : List (List Int)` (`[]` axioms). -/
def fastRunOnlineDualFirewallStream
    (qCols wRows wSpanRows : List (List Int))
    (muSpan h g : List Int)
    (s sMah sSpan q tau epsIsoSq : Int)
    (nullMin nullMax spanMin spanMax gammaNull gammaSpan pAlpha qAlpha : Int)
    (th : OnlineDualThresholds) (z2Stream : List (List Int)) :
    List FastDualFirewallDecision × OnlineDualThresholds :=
  match z2Stream with
  | [] => ([], th)
  | z2 :: rest =>
    let stepRes := fastStepOnlineDualFirewall qCols wRows wSpanRows muSpan h g
      s sMah sSpan q tau epsIsoSq
      nullMin nullMax spanMin spanMax gammaNull gammaSpan pAlpha qAlpha
      th z2
    let tailRes := fastRunOnlineDualFirewallStream qCols wRows wSpanRows muSpan h g
      s sMah sSpan q tau epsIsoSq
      nullMin nullMax spanMin spanMax gammaNull gammaSpan pAlpha qAlpha
      stepRes.2 rest
    (stepRes.1 :: tailRes.1, tailRes.2)
termination_by structural z2Stream

/-- Zero-axiom (`[]`) structural boolean equality on `List FastDualFirewallDecision`. -/
def fastDualDecisionListEqBool (xs ys : List FastDualFirewallDecision) : Bool :=
  match xs with
  | [] =>
    match ys with
    | [] => true
    | _ :: _ => false
  | d1 :: r1 =>
    match ys with
    | [] => false
    | d2 :: r2 => fastDualFirewallDecisionEqBool d1 d2 && fastDualDecisionListEqBool r1 r2
termination_by structural xs

/-- Zero-axiom (`[]`) structural boolean equality on `fastRunOnlineDualFirewallStream` outputs. -/
def fastOnlineStreamOutEqBool
    (out1 out2 : List FastDualFirewallDecision × OnlineDualThresholds) : Bool :=
  fastDualDecisionListEqBool out1.1 out2.1 && onlineDualThresholdsEqBool out1.2 out2.2

/-! ## `FastEval` <-> Canonical Equivalence & Soundness Reflection (`0` `Classical.choice`) -/

private theorem strictInt_eq_id {α : Type} (v : Int) (k : Int → α) :
    strictInt v k = k v := by
  cases v with
  | ofNat n => cases n <;> rfl
  | negSucc n => cases n <;> rfl

private def aciClampedEval (a b g p q : Int) (st : AciRunState) : Int × Int :=
  AciRunState.casesOn st fun scores theta errCount =>
    aciClampedSlow a b g p q scores theta errCount

private theorem mkStrictAciState_clamped_eval (a b g p q : Int)
    (scores : List Int) (theta errCount : Int) :
    aciClampedEval a b g p q (mkStrictAciState scores theta errCount) =
      aciClampedEval a b g p q (AciRunState.mk scores theta errCount) := by
  unfold mkStrictAciState
  simp only [strictInt_eq_id]

private theorem aciClampedSlow_cons (a b g p q s : Int) (rest : List Int) (theta errCount : Int) :
    aciClampedSlow a b g p q (s :: rest) theta errCount =
      aciClampedSlow a b g p q rest
        (aciStepClamped a b g p q theta s) (Int.add errCount (errInd theta s)) := by
  conv => lhs; unfold aciClampedSlow
  simp only [strictInt_eq_id]

private theorem aciClampedStep1_eval (a b g p q : Int) (st : AciRunState) :
    aciClampedEval a b g p q (aciClampedStep1 a b g p q st) =
      aciClampedEval a b g p q st := by
  cases st with
  | mk scores theta errCount =>
    cases scores with
    | nil =>
      unfold aciClampedStep1
      dsimp only
      exact mkStrictAciState_clamped_eval a b g p q [] theta errCount
    | cons s rest =>
      unfold aciClampedStep1
      dsimp only
      rw [mkStrictAciState_clamped_eval]
      unfold aciClampedEval
      dsimp only
      exact (aciClampedSlow_cons a b g p q s rest theta errCount).symm

private theorem chainAciRun_clamped_eval (a b g p q : Int)
    (f1 f2 : AciRunState → AciRunState)
    (hf1 : ∀ s, aciClampedEval a b g p q (f1 s) = aciClampedEval a b g p q s)
    (hf2 : ∀ s, aciClampedEval a b g p q (f2 s) = aciClampedEval a b g p q s)
    (st : AciRunState) :
    aciClampedEval a b g p q (chainAciRun f1 f2 st) = aciClampedEval a b g p q st := by
  cases st with
  | mk scores theta errCount =>
    cases scores with
    | nil => rfl
    | cons s rest =>
      unfold chainAciRun
      dsimp only
      have h1 := hf1 (AciRunState.mk (s :: rest) theta errCount)
      cases hfm : f1 (AciRunState.mk (s :: rest) theta errCount) with
      | mk midScores midTheta midErr =>
        rw [hfm] at h1
        dsimp only at h1 ⊢
        cases midScores with
        | nil => exact h1
        | cons sMid restMid =>
          dsimp only
          exact Eq.trans (hf2 (AciRunState.mk (sMid :: restMid) midTheta midErr)) h1

private theorem aciClampedSlow_eq
    (thetaMin thetaMax gamma pAlpha qAlpha : Int)
    (scores : List Int) (theta errCount : Int) :
    aciClampedSlow thetaMin thetaMax gamma pAlpha qAlpha scores theta errCount =
      (aciClampedThresholdAt thetaMin thetaMax theta gamma pAlpha qAlpha
        (listGetInt scores) scores.length,
       errCount +
        aciClampedErrorCount thetaMin thetaMax theta gamma pAlpha qAlpha
          (listGetInt scores) scores.length) := by
  induction scores generalizing theta errCount with
  | nil =>
    unfold aciClampedSlow
    simp only [List.length_nil, aciClampedThresholdAt, aciClampedErrorCount, Int.add_zero]
  | cons s rest ih =>
    rw [aciClampedSlow_cons, ih]
    have hGet :
        (listGetInt (s :: rest)) =
          (fun idx => match idx with | 0 => s | Nat.succ idx' => listGetInt rest idx') := by
      funext idx
      cases idx <;> rfl
    have hTh :=
      (aciClampedThresholdAt_cons thetaMin thetaMax theta gamma pAlpha qAlpha s
        (listGetInt rest) rest.length).symm
    have hErr :=
      (aciClampedErrorCount_cons thetaMin thetaMax theta gamma pAlpha qAlpha s
        (listGetInt rest) rest.length).symm
    have hAdd :
        Int.add errCount (errInd theta s) +
          aciClampedErrorCount thetaMin thetaMax
            (aciStepClamped thetaMin thetaMax gamma pAlpha qAlpha theta s)
            gamma pAlpha qAlpha (listGetInt rest) rest.length =
          errCount +
            (errInd theta s +
              aciClampedErrorCount thetaMin thetaMax
                (aciStepClamped thetaMin thetaMax gamma pAlpha qAlpha theta s)
                gamma pAlpha qAlpha (listGetInt rest) rest.length) := by
      change (errCount + errInd theta s) + _ = errCount + (errInd theta s + _)
      omega
    rw [hAdd, hTh, hErr, ← hGet]
    rfl

/-- Exact reflection between bounded-depth `fastAciRunClampedList` (`List Int`, `[]` axioms) and
    canonical `(aciClampedThresholdAt, aciClampedErrorCount)`. -/
theorem fastAciRunClampedList_eq
    (thetaMin thetaMax theta0 gamma pAlpha qAlpha : Int) (scores : List Int) :
    fastAciRunClampedList thetaMin thetaMax theta0 gamma pAlpha qAlpha scores =
      (aciClampedThresholdAt thetaMin thetaMax theta0 gamma pAlpha qAlpha
        (listGetInt scores) scores.length,
       aciClampedErrorCount thetaMin thetaMax theta0 gamma pAlpha qAlpha
        (listGetInt scores) scores.length) := by
  have h1 := aciClampedStep1_eval thetaMin thetaMax gamma pAlpha qAlpha
  have h2 := chainAciRun_clamped_eval thetaMin thetaMax gamma pAlpha qAlpha _ _ h1 h1
  have h4 := chainAciRun_clamped_eval thetaMin thetaMax gamma pAlpha qAlpha _ _ h2 h2
  have h8 := chainAciRun_clamped_eval thetaMin thetaMax gamma pAlpha qAlpha _ _ h4 h4
  have h16 := chainAciRun_clamped_eval thetaMin thetaMax gamma pAlpha qAlpha _ _ h8 h8
  have h32 := chainAciRun_clamped_eval thetaMin thetaMax gamma pAlpha qAlpha _ _ h16 h16
  have h64 := chainAciRun_clamped_eval thetaMin thetaMax gamma pAlpha qAlpha _ _ h32 h32
  have h128 := chainAciRun_clamped_eval thetaMin thetaMax gamma pAlpha qAlpha _ _ h64 h64
  have h256 := chainAciRun_clamped_eval thetaMin thetaMax gamma pAlpha qAlpha _ _ h128 h128
  have h512 := chainAciRun_clamped_eval thetaMin thetaMax gamma pAlpha qAlpha _ _ h256 h256
  have h1024 := chainAciRun_clamped_eval thetaMin thetaMax gamma pAlpha qAlpha _ _ h512 h512
  have h2048 := chainAciRun_clamped_eval thetaMin thetaMax gamma pAlpha qAlpha _ _ h1024 h1024
  have h4096 := chainAciRun_clamped_eval thetaMin thetaMax gamma pAlpha qAlpha _ _ h2048 h2048
  have hRun :
      aciClampedEval thetaMin thetaMax gamma pAlpha qAlpha
        (aciClampedRun4096 thetaMin thetaMax gamma pAlpha qAlpha (mkStrictAciState scores theta0 0)) =
        aciClampedEval thetaMin thetaMax gamma pAlpha qAlpha (AciRunState.mk scores theta0 0) :=
    Eq.trans (h4096 (mkStrictAciState scores theta0 0))
      (mkStrictAciState_clamped_eval thetaMin thetaMax gamma pAlpha qAlpha scores theta0 0)
  unfold fastAciRunClampedList
  cases hr : aciClampedRun4096 thetaMin thetaMax gamma pAlpha qAlpha (mkStrictAciState scores theta0 0) with
  | mk remScores midTheta midErr =>
    rw [hr] at hRun
    dsimp only [aciClampedEval] at hRun ⊢
    rw [hRun, aciClampedSlow_eq, Int.zero_add]

private def aciUnclampedEval (g p q : Int) (st : AciRunState) : Int × Int :=
  AciRunState.casesOn st fun scores theta errCount =>
    aciUnclampedSlow g p q scores theta errCount

private theorem mkStrictAciState_unclamped_eval (g p q : Int)
    (scores : List Int) (theta errCount : Int) :
    aciUnclampedEval g p q (mkStrictAciState scores theta errCount) =
      aciUnclampedEval g p q (AciRunState.mk scores theta errCount) := by
  unfold mkStrictAciState
  simp only [strictInt_eq_id]

private theorem aciUnclampedSlow_cons (g p q s : Int) (rest : List Int) (theta errCount : Int) :
    aciUnclampedSlow g p q (s :: rest) theta errCount =
      aciUnclampedSlow g p q rest (aciStep g p q theta s) (Int.add errCount (errInd theta s)) := by
  conv => lhs; unfold aciUnclampedSlow
  simp only [strictInt_eq_id]

private theorem aciUnclampedStep1_eval (g p q : Int) (st : AciRunState) :
    aciUnclampedEval g p q (aciUnclampedStep1 g p q st) =
      aciUnclampedEval g p q st := by
  cases st with
  | mk scores theta errCount =>
    cases scores with
    | nil =>
      unfold aciUnclampedStep1
      dsimp only
      exact mkStrictAciState_unclamped_eval g p q [] theta errCount
    | cons s rest =>
      unfold aciUnclampedStep1
      dsimp only
      rw [mkStrictAciState_unclamped_eval]
      unfold aciUnclampedEval
      dsimp only
      exact (aciUnclampedSlow_cons g p q s rest theta errCount).symm

private theorem chainAciRun_unclamped_eval (g p q : Int)
    (f1 f2 : AciRunState → AciRunState)
    (hf1 : ∀ s, aciUnclampedEval g p q (f1 s) = aciUnclampedEval g p q s)
    (hf2 : ∀ s, aciUnclampedEval g p q (f2 s) = aciUnclampedEval g p q s)
    (st : AciRunState) :
    aciUnclampedEval g p q (chainAciRun f1 f2 st) = aciUnclampedEval g p q st := by
  cases st with
  | mk scores theta errCount =>
    cases scores with
    | nil => rfl
    | cons s rest =>
      unfold chainAciRun
      dsimp only
      have h1 := hf1 (AciRunState.mk (s :: rest) theta errCount)
      cases hfm : f1 (AciRunState.mk (s :: rest) theta errCount) with
      | mk midScores midTheta midErr =>
        rw [hfm] at h1
        dsimp only at h1 ⊢
        cases midScores with
        | nil => exact h1
        | cons sMid restMid =>
          dsimp only
          exact Eq.trans (hf2 (AciRunState.mk (sMid :: restMid) midTheta midErr)) h1

private theorem aciUnclampedSlow_eq
    (gamma pAlpha qAlpha : Int)
    (scores : List Int) (theta errCount : Int) :
    aciUnclampedSlow gamma pAlpha qAlpha scores theta errCount =
      (aciThresholdAt theta gamma pAlpha qAlpha (listGetInt scores) scores.length,
       errCount + aciErrorCount theta gamma pAlpha qAlpha (listGetInt scores) scores.length) := by
  induction scores generalizing theta errCount with
  | nil =>
    unfold aciUnclampedSlow
    simp only [List.length_nil, aciThresholdAt, aciErrorCount, Int.add_zero]
  | cons s rest ih =>
    rw [aciUnclampedSlow_cons, ih]
    have hGet :
        (listGetInt (s :: rest)) =
          (fun idx => match idx with | 0 => s | Nat.succ idx' => listGetInt rest idx') := by
      funext idx
      cases idx <;> rfl
    have hTh :=
      (aciThresholdAt_cons theta gamma pAlpha qAlpha s (listGetInt rest) rest.length).symm
    have hErr :=
      (aciErrorCount_cons theta gamma pAlpha qAlpha s (listGetInt rest) rest.length).symm
    have hAdd :
        Int.add errCount (errInd theta s) +
          aciErrorCount (aciStep gamma pAlpha qAlpha theta s)
            gamma pAlpha qAlpha (listGetInt rest) rest.length =
          errCount +
            (errInd theta s +
              aciErrorCount (aciStep gamma pAlpha qAlpha theta s)
                gamma pAlpha qAlpha (listGetInt rest) rest.length) := by
      change (errCount + errInd theta s) + _ = errCount + (errInd theta s + _)
      omega
    rw [hAdd, hTh, hErr, ← hGet]
    rfl

/-- Exact reflection between bounded-depth `fastAciRunList` (`List Int`, `[]` axioms) and canonical
    `(aciThresholdAt, aciErrorCount)`. -/
theorem fastAciRunList_eq
    (theta0 gamma pAlpha qAlpha : Int) (scores : List Int) :
    fastAciRunList theta0 gamma pAlpha qAlpha scores =
      (aciThresholdAt theta0 gamma pAlpha qAlpha (listGetInt scores) scores.length,
       aciErrorCount theta0 gamma pAlpha qAlpha (listGetInt scores) scores.length) := by
  have h1 := aciUnclampedStep1_eval gamma pAlpha qAlpha
  have h2 := chainAciRun_unclamped_eval gamma pAlpha qAlpha _ _ h1 h1
  have h4 := chainAciRun_unclamped_eval gamma pAlpha qAlpha _ _ h2 h2
  have h8 := chainAciRun_unclamped_eval gamma pAlpha qAlpha _ _ h4 h4
  have h16 := chainAciRun_unclamped_eval gamma pAlpha qAlpha _ _ h8 h8
  have h32 := chainAciRun_unclamped_eval gamma pAlpha qAlpha _ _ h16 h16
  have h64 := chainAciRun_unclamped_eval gamma pAlpha qAlpha _ _ h32 h32
  have h128 := chainAciRun_unclamped_eval gamma pAlpha qAlpha _ _ h64 h64
  have h256 := chainAciRun_unclamped_eval gamma pAlpha qAlpha _ _ h128 h128
  have h512 := chainAciRun_unclamped_eval gamma pAlpha qAlpha _ _ h256 h256
  have h1024 := chainAciRun_unclamped_eval gamma pAlpha qAlpha _ _ h512 h512
  have h2048 := chainAciRun_unclamped_eval gamma pAlpha qAlpha _ _ h1024 h1024
  have h4096 := chainAciRun_unclamped_eval gamma pAlpha qAlpha _ _ h2048 h2048
  have hRun :
      aciUnclampedEval gamma pAlpha qAlpha
        (aciUnclampedRun4096 gamma pAlpha qAlpha (mkStrictAciState scores theta0 0)) =
        aciUnclampedEval gamma pAlpha qAlpha (AciRunState.mk scores theta0 0) :=
    Eq.trans (h4096 (mkStrictAciState scores theta0 0))
      (mkStrictAciState_unclamped_eval gamma pAlpha qAlpha scores theta0 0)
  unfold fastAciRunList
  cases hr : aciUnclampedRun4096 gamma pAlpha qAlpha (mkStrictAciState scores theta0 0) with
  | mk remScores midTheta midErr =>
    rw [hr] at hRun
    dsimp only [aciUnclampedEval] at hRun ⊢
    rw [hRun, aciUnclampedSlow_eq, Int.zero_add]

/-- Exact reflection between `fastStaticErrorCountList` and `staticErrorCount`. -/
theorem fastStaticErrorCountList_eq (thetaStatic : Int) (scores : List Int) :
    fastStaticErrorCountList thetaStatic scores =
      staticErrorCount thetaStatic (listGetInt scores) scores.length := by
  unfold fastStaticErrorCountList
  rw [fastAciRunClampedList_eq]
  dsimp only
  have hStepId : ∀ s : Int,
      aciStepClamped thetaStatic thetaStatic 0 0 1 thetaStatic s = thetaStatic := by
    intro s
    have hB := aciStepClamped_bounds thetaStatic thetaStatic 0 0 1 thetaStatic s (Int.le_refl thetaStatic)
    exact Int.le_antisymm hB.2 hB.1
  have hThConst : ∀ n : Nat, ∀ f : Nat → Int,
      aciClampedThresholdAt thetaStatic thetaStatic thetaStatic 0 0 1 f n = thetaStatic := by
    intro n
    induction n with
    | zero => intro _; rfl
    | succ m ih =>
      intro f
      unfold aciClampedThresholdAt
      rw [ih f]
      exact hStepId (f m)
  have hErrEq : ∀ n : Nat, ∀ f : Nat → Int,
      aciClampedErrorCount thetaStatic thetaStatic thetaStatic 0 0 1 f n =
        staticErrorCount thetaStatic f n := by
    intro n
    induction n with
    | zero => intro _; rfl
    | succ m ih =>
      intro f
      unfold aciClampedErrorCount staticErrorCount
      rw [ih f, hThConst m f]
  exact hErrEq scores.length (listGetInt scores)

/-- Exact reflection between `fastStepOnlineDualFirewall` (`List Int`) and canonical
    `stepOnlineDualFirewall` (`Vec` / `Mat`). -/
theorem fastStepOnlineDualFirewall_eq {d2 r rSpan k : Nat}
    (qCols wRows wSpanRows : List (List Int))
    (muSpan h g : List Int)
    (s sMah sSpan q tau epsIsoSq : Int)
    (nullMin nullMax spanMin spanMax gammaNull gammaSpan pAlpha qAlpha : Int)
    (th : OnlineDualThresholds) (z2 : List Int)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hwSpanLen : wSpanRows.length = rSpan) (hwSpanK : ∀ row ∈ wSpanRows, row.length = k)
    (hMu : muSpan.length = k) (hh : h.length = k) (hg : g.length = r)
    (hz2 : z2.length = d2) :
    let res := fastStepOnlineDualFirewall qCols wRows wSpanRows muSpan h g
      s sMah sSpan q tau epsIsoSq
      nullMin nullMax spanMin spanMax gammaNull gammaSpan pAlpha qAlpha th z2
    (dualFirewallDecisionOfFast k res.1, res.2) =
      stepOnlineDualFirewall
        (matOfCols d2 k qCols) (matOfRows r k wRows) (matOfRows rSpan k wSpanRows)
        (vecOfList k muSpan) (vecOfList k h) (vecOfList r g)
        s sMah sSpan q tau epsIsoSq
        nullMin nullMax spanMin spanMax gammaNull gammaSpan pAlpha qAlpha
        th (vecOfList d2 z2) := by
  unfold fastStepOnlineDualFirewall stepOnlineDualFirewall
  dsimp only
  simp only [strictInt_eq_id]
  rw [fastEvaluateDualFirewall_eq qCols wRows wSpanRows muSpan h g
        s sMah sSpan q tau th.epsMahSq epsIsoSq th.epsNullSq th.epsSpanSq z2
        hqLen hqD2 hwLen hwK hwSpanLen hwSpanK hMu hh hg hz2,
      fastNullResidualSq_eq s qCols z2 hqLen hqD2 hz2,
      fastInSpanShiftSq_eq wSpanRows muSpan sSpan qCols z2 hwSpanLen hwSpanK hMu hqLen hqD2 hz2]

/-- **Headline (`fastStepOnlineDualFirewall_sound`):**
    One step of the online procedure in list form, for every `d1 d2 r rSpan k` and lists of the
    stated lengths. If `0 < sMah`, `nullMin ≤ nullMax`, `spanMin ≤ spanMax`, the step started
    from thresholds `th` returns `(PassQuantized code, th')`, and the pair residual bounds
    `WhitenedResidualSq ≤ th.epsMahSq` and `AlignmentResidualSq ≤ epsIsoSq` hold (hypotheses
    about both `z1` and `z2`), then:
    1. the four conclusions of `fastEvaluateDualFirewall_sound` hold at the thresholds `th`
       (residual bound, in-span bound, code identity, and `tau ≤ ⟨h, Pᵀ z₁⟩`);
    2. the updated thresholds satisfy `nullMin ≤ th'.epsNullSq ≤ nullMax` and
       `spanMin ≤ th'.epsSpanSq ≤ spanMax`; and
    3. `th'.epsMahSq = th.epsMahSq`: the whitened-residual threshold is not adapted.
    Nothing is concluded for the other outcomes of the step. -/
theorem fastStepOnlineDualFirewall_sound {d1 d2 r rSpan k : Nat}
    (pCols qCols wRows wSpanRows : List (List Int))
    (muSpan h g : List Int)
    (s sMah sSpan q tau epsIsoSq : Int)
    (nullMin nullMax spanMin spanMax gammaNull gammaSpan pAlpha qAlpha : Int)
    (th th' : OnlineDualThresholds)
    (z1 z2 code : List Int)
    (hsMah : 0 < sMah)
    (hNullBox : nullMin ≤ nullMax) (hSpanBox : spanMin ≤ spanMax)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hwSpanLen : wSpanRows.length = rSpan) (hwSpanK : ∀ row ∈ wSpanRows, row.length = k)
    (hMu : muSpan.length = k) (hh : h.length = k) (hg : g.length = r)
    (hz2 : z2.length = d2)
    (hStep :
      fastStepOnlineDualFirewall qCols wRows wSpanRows muSpan h g
        s sMah sSpan q tau epsIsoSq
        nullMin nullMax spanMin spanMax gammaNull gammaSpan pAlpha qAlpha
        th z2 = (FastDualFirewallDecision.PassQuantized code, th'))
    (hMah :
      WhitenedResidualSq
        (matOfRows r k wRows) (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1) (vecOfList d2 z2) ≤ th.epsMahSq)
    (hIso :
      AlignmentResidualSq
        (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1) (vecOfList d2 z2) ≤ epsIsoSq) :
    NullResidualSq s (matOfCols d2 k qCols) (vecOfList d2 z2) ≤ th.epsNullSq ∧
    InSpanShiftSq
      (matOfRows rSpan k wSpanRows) (vecOfList k muSpan) sSpan
      (matOfCols d2 k qCols) (vecOfList d2 z2) ≤ th.epsSpanSq ∧
    vecOfList k code =
      quantizeVec q (projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2)) ∧
    tau ≤ dot (vecOfList k h) (matVec (transpose (matOfCols d1 k pCols)) (vecOfList d1 z1)) ∧
    nullMin ≤ th'.epsNullSq ∧ th'.epsNullSq ≤ nullMax ∧
    spanMin ≤ th'.epsSpanSq ∧ th'.epsSpanSq ≤ spanMax ∧
    th'.epsMahSq = th.epsMahSq := by
  have hRefl :=
    fastStepOnlineDualFirewall_eq qCols wRows wSpanRows muSpan h g
      s sMah sSpan q tau epsIsoSq
      nullMin nullMax spanMin spanMax gammaNull gammaSpan pAlpha qAlpha
      th z2 hqLen hqD2 hwLen hwK hwSpanLen hwSpanK hMu hh hg hz2
  dsimp only at hRefl
  rw [hStep] at hRefl
  dsimp only [dualFirewallDecisionOfFast] at hRefl
  exact stepOnlineDualFirewall_sound
    (matOfCols d1 k pCols) (matOfCols d2 k qCols)
    (matOfRows r k wRows) (matOfRows rSpan k wSpanRows)
    (vecOfList k muSpan) (vecOfList k h) (vecOfList r g)
    s sMah sSpan q tau epsIsoSq
    nullMin nullMax spanMin spanMax gammaNull gammaSpan pAlpha qAlpha
    th th' (vecOfList d1 z1) (vecOfList d2 z2) (vecOfList k code)
    hsMah hNullBox hSpanBox hRefl.symm hMah hIso

/-- Exact stream-wide reflection between `fastRunOnlineDualFirewallStream` and
    `runOnlineDualFirewallStream`. -/
theorem fastRunOnlineDualFirewallStream_eq {d2 r rSpan k : Nat}
    (qCols wRows wSpanRows : List (List Int))
    (muSpan h g : List Int)
    (s sMah sSpan q tau epsIsoSq : Int)
    (nullMin nullMax spanMin spanMax gammaNull gammaSpan pAlpha qAlpha : Int)
    (th : OnlineDualThresholds) (z2Stream : List (List Int))
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hwSpanLen : wSpanRows.length = rSpan) (hwSpanK : ∀ row ∈ wSpanRows, row.length = k)
    (hMu : muSpan.length = k) (hh : h.length = k) (hg : g.length = r)
    (hzStream : ∀ z2 ∈ z2Stream, z2.length = d2) :
    let res := fastRunOnlineDualFirewallStream qCols wRows wSpanRows muSpan h g
      s sMah sSpan q tau epsIsoSq
      nullMin nullMax spanMin spanMax gammaNull gammaSpan pAlpha qAlpha th z2Stream
    (res.1.map (dualFirewallDecisionOfFast k), res.2) =
      runOnlineDualFirewallStream
        (matOfCols d2 k qCols) (matOfRows r k wRows) (matOfRows rSpan k wSpanRows)
        (vecOfList k muSpan) (vecOfList k h) (vecOfList r g)
        s sMah sSpan q tau epsIsoSq
        nullMin nullMax spanMin spanMax gammaNull gammaSpan pAlpha qAlpha
        th (z2Stream.map (vecOfList d2)) := by
  induction z2Stream generalizing th with
  | nil => rfl
  | cons z2 rest ih =>
    simp only [List.map]
    conv => lhs; unfold fastRunOnlineDualFirewallStream
    conv => rhs; unfold runOnlineDualFirewallStream
    dsimp only
    have hz2 : z2.length = d2 := hzStream z2 (List.Mem.head rest)
    have hRest : ∀ z' ∈ rest, z'.length = d2 := fun z' hz' => hzStream z' (List.Mem.tail z2 hz')
    have hStep :=
      fastStepOnlineDualFirewall_eq qCols wRows wSpanRows muSpan h g
        s sMah sSpan q tau epsIsoSq
        nullMin nullMax spanMin spanMax gammaNull gammaSpan pAlpha qAlpha
        th z2 hqLen hqD2 hwLen hwK hwSpanLen hwSpanK hMu hh hg hz2
    dsimp only at hStep
    have hDecEq := congrArg Prod.fst hStep
    have hThEq := congrArg Prod.snd hStep
    dsimp only at hDecEq hThEq
    have hTail := ih (fastStepOnlineDualFirewall qCols wRows wSpanRows muSpan h g
      s sMah sSpan q tau epsIsoSq
      nullMin nullMax spanMin spanMax gammaNull gammaSpan pAlpha qAlpha th z2).2 hRest
    dsimp only at hTail
    rw [hThEq] at hTail ⊢
    have hListEq := congrArg Prod.fst hTail
    have hFinalThEq := congrArg Prod.snd hTail
    dsimp only at hListEq hFinalThEq
    simp only [List.map]
    rw [hDecEq, hListEq, hFinalThEq]

/-- Equivalence between `fastDualDecisionListEqBool` and propositional list equality. -/
theorem fastDualDecisionListEqBool_eq_true_iff
    (xs ys : List FastDualFirewallDecision) :
    fastDualDecisionListEqBool xs ys = true ↔ xs = ys := by
  induction xs generalizing ys with
  | nil =>
    cases ys with
    | nil => exact ⟨(fun _ => rfl), (fun _ => rfl)⟩
    | cons _ _ => exact ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  | cons x xs' ih =>
    cases ys with
    | nil => exact ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
    | cons y ys' =>
      unfold fastDualDecisionListEqBool
      refine ⟨?_, ?_⟩
      · intro h
        rw [Bool.and_eq_true] at h
        rcases h with ⟨hxy, htail⟩
        rw [(fastDualFirewallDecisionEqBool_eq_true_iff x y).mp hxy, (ih ys').mp htail]
      · intro h
        injection h with hxy htail
        rw [Bool.and_eq_true]
        exact ⟨(fastDualFirewallDecisionEqBool_eq_true_iff x y).mpr hxy,
               (ih ys').mpr htail⟩

/-- Equivalence between `fastOnlineStreamOutEqBool` and propositional equality. -/
theorem fastOnlineStreamOutEqBool_eq_true_iff
    (out1 out2 : List FastDualFirewallDecision × OnlineDualThresholds) :
    fastOnlineStreamOutEqBool out1 out2 = true ↔ out1 = out2 := by
  cases out1 with
  | mk d1 t1 =>
    cases out2 with
    | mk d2 t2 =>
      unfold fastOnlineStreamOutEqBool
      dsimp only
      refine ⟨?_, ?_⟩
      · intro h
        rw [Bool.and_eq_true] at h
        rcases h with ⟨hd, ht⟩
        rw [(fastDualDecisionListEqBool_eq_true_iff d1 d2).mp hd,
            (onlineDualThresholdsEqBool_eq_true_iff t1 t2).mp ht]
      · intro h
        injection h with hd ht
        rw [Bool.and_eq_true]
        exact ⟨(fastDualDecisionListEqBool_eq_true_iff d1 d2).mpr hd,
               (onlineDualThresholdsEqBool_eq_true_iff t1 t2).mpr ht⟩

/-! ## Closed Zero-Axiom (`[]`) Separation Example (`decide`) -/

/-- Target frame columns (`d₂ = 4`, `k = 2`) of the closed online-stream example. -/
def aciWitnessQCols : List (List Int) := [[1, 0, 0, 0], [0, 1, 0, 0]]
def aciWitnessWRows : List (List Int) := [[2, 0]]
def aciWitnessWSpanRows : List (List Int) := [[1, 0], [0, 1]]
def aciWitnessMuSpan : List Int := [20, 0]
def aciWitnessH : List Int := [2, 0]
def aciWitnessG : List Int := [2]

/-- Initial thresholds of the closed example (`epsNullSq = 10`, `epsSpanSq = 14`, `epsMahSq = 4`);
    the first two in-span scores of the stream are `4`. -/
def aciWitnessInitTh : OnlineDualThresholds :=
  { epsNullSq := 10, epsSpanSq := 14, epsMahSq := 4 }

/-- Explicit 12-step target-state stream of the closed example (`List Int` vectors of length 4):
    - Steps 0..1: `[20, 2, 0, 0]` (`InSpanShiftSq = 4`),
    - Steps 2..7: `[20, 6, 0, 0]`, which differs in coordinate 1 only, where `h = [2, 0]` has a
      zero entry (`InSpanShiftSq = 36 > 14`),
    - Steps 8..11: `[20, 2, 0, 0]` again (`InSpanShiftSq = 4`). -/
def aciWitnessZ2Stream : List (List Int) :=
  [[20, 2, 0, 0], [20, 2, 0, 0],
   [20, 6, 0, 0], [20, 6, 0, 0], [20, 6, 0, 0], [20, 6, 0, 0], [20, 6, 0, 0], [20, 6, 0, 0],
   [20, 2, 0, 0], [20, 2, 0, 0], [20, 2, 0, 0], [20, 2, 0, 0]]

/-- Induced 12-step in-subspace Mahalanobis nonconformity score sequence (`[4, 4, 36..36, 4..4]`). -/
def aciWitnessSpanScores : List Int :=
  [4, 4, 36, 36, 36, 36, 36, 36, 4, 4, 4, 4]

/-- Expected 12-step `FastDualFirewallDecision` trace of the closed example
    (`gammaSpan = 5, pAlpha = 1, qAlpha = 5`): `RejectInSpanShift` at steps 2, 3 and 6,
    `PassQuantized` at the other nine steps. -/
def aciWitnessExpectedDecisions : List FastDualFirewallDecision :=
  [FastDualFirewallDecision.PassQuantized [5, 0],
   FastDualFirewallDecision.PassQuantized [5, 0],
   FastDualFirewallDecision.RejectInSpanShift,
   FastDualFirewallDecision.RejectInSpanShift,
   FastDualFirewallDecision.PassQuantized [5, 1],
   FastDualFirewallDecision.PassQuantized [5, 1],
   FastDualFirewallDecision.RejectInSpanShift,
   FastDualFirewallDecision.PassQuantized [5, 1],
   FastDualFirewallDecision.PassQuantized [5, 0],
   FastDualFirewallDecision.PassQuantized [5, 0],
   FastDualFirewallDecision.PassQuantized [5, 0],
   FastDualFirewallDecision.PassQuantized [5, 0]]

/-- **Headline (`static_conformal_fails_under_adversarial_drift_while_aci_recovers`):**
    One hand-built closed example, checked by `decide` with zero axioms (`[]`), on a 12-step
    list of scores and a 5-step list of zeros:
    1. With the fixed threshold `14`, six of the twelve scores exceed the threshold
       (`fastStaticErrorCountList 14 aciWitnessSpanScores = 6`).
    2. The integer recursion with `gamma = 5, pAlpha = 1, qAlpha = 5` started at `14` ends at
       threshold `29` with `3` exceedances, with or without clamping to `[4, 200]`. These
       numbers satisfy the telescoping identity (`29 - 14 = 5 * (5 * 3 - 1 * 12)`) and the
       inequality of `aci_adversarial_miscoverage_upper_bound` with `sMax = 36`.
    3. The online firewall stream run returns the expected decision list and final thresholds,
       and the target state `[8, 6, 0, 0]` evaluates to `AbstainMargin` under
       `fastEvaluateDualFirewall` with in-span threshold `200`.
    4. On the list `[0, 0, 0, 0, 0]`, the unclamped recursion records one exceedance
       (`(14, 1)`), and the recursion clamped at `thetaMin = 0` records none (`(0, 0)`).
    This is one list of scores chosen by hand; it is not evidence about any distribution of
    scores. -/
theorem static_conformal_fails_under_adversarial_drift_while_aci_recovers :
    fastStaticErrorCountList 14 aciWitnessSpanScores = 6 ∧
    fastStaticErrorCountList 14 [36, 36, 36, 36, 36, 36] = 6 ∧
    fastAciRunClampedList 4 200 14 5 1 5 aciWitnessSpanScores = (29, 3) ∧
    fastAciRunList 14 5 1 5 aciWitnessSpanScores = (29, 3) ∧
    (29 - 14 : Int) = 5 * (5 * 3 - 1 * 12) ∧
    (5 * 5 * 3 : Int) ≤ 5 * 1 * 12 + (36 + 5 * (5 - 1) - 14) ∧
    fastOnlineStreamOutEqBool
      (fastRunOnlineDualFirewallStream
        aciWitnessQCols aciWitnessWRows aciWitnessWSpanRows
        aciWitnessMuSpan aciWitnessH aciWitnessG
        1 2 1 4 16 100
        2 100 4 200 2 5 1 5
        aciWitnessInitTh aciWitnessZ2Stream)
      (aciWitnessExpectedDecisions, { epsNullSq := 2, epsSpanSq := 29, epsMahSq := 4 }) = true ∧
    fastDualFirewallDecisionEqBool
      (fastEvaluateDualFirewall
        aciWitnessQCols aciWitnessWRows aciWitnessWSpanRows
        aciWitnessMuSpan aciWitnessH aciWitnessG
        1 2 1 4 16 4 100 10 200 [8, 6, 0, 0])
      FastDualFirewallDecision.AbstainMargin = true ∧
    fastAciRunList 14 5 1 5 [0, 0, 0, 0, 0] = (14, 1) ∧
    fastAciRunClampedList 0 200 14 5 1 5 [0, 0, 0, 0, 0] = (0, 0) := by
  decide

end Platonic.OnlineConformal

namespace Platonic.FastEval

/-- Integer ACI `List Int` stream runner exposed in `Platonic.FastEval` (`[]` axioms). -/
abbrev fastAciRunList :=
  Platonic.OnlineConformal.fastAciRunList

/-- Exact reflection of `Platonic.FastEval.fastAciRunList`. -/
abbrev fastAciRunList_eq :=
  @Platonic.OnlineConformal.fastAciRunList_eq

/-- Clamped integer ACI `List Int` stream runner exposed in `Platonic.FastEval` (`[]` axioms). -/
abbrev fastAciRunClampedList :=
  Platonic.OnlineConformal.fastAciRunClampedList

/-- Exact reflection of `Platonic.FastEval.fastAciRunClampedList`. -/
abbrev fastAciRunClampedList_eq :=
  @Platonic.OnlineConformal.fastAciRunClampedList_eq

/-- Single-step online Dual-Shift Firewall `List Int` evaluator exposed in `Platonic.FastEval` (`[]` axioms). -/
abbrev fastStepOnlineDualFirewall :=
  Platonic.OnlineConformal.fastStepOnlineDualFirewall

/-- Exact reflection of `Platonic.FastEval.fastStepOnlineDualFirewall`. -/
abbrev fastStepOnlineDualFirewall_eq :=
  @Platonic.OnlineConformal.fastStepOnlineDualFirewall_eq

/-- Reflected soundness of `Platonic.FastEval.fastStepOnlineDualFirewall`. -/
abbrev fastStepOnlineDualFirewall_sound :=
  @Platonic.OnlineConformal.fastStepOnlineDualFirewall_sound

/-- Multi-step online Dual-Shift Firewall `List Int` stream evaluator exposed in `Platonic.FastEval` (`[]` axioms). -/
abbrev fastRunOnlineDualFirewallStream :=
  Platonic.OnlineConformal.fastRunOnlineDualFirewallStream

/-- Exact reflection of `Platonic.FastEval.fastRunOnlineDualFirewallStream`. -/
abbrev fastRunOnlineDualFirewallStream_eq :=
  @Platonic.OnlineConformal.fastRunOnlineDualFirewallStream_eq

end Platonic.FastEval

namespace Platonic
export Platonic.OnlineConformal
  (errInd errInd_bounds
   aciStep aciStepClamped
   aciThresholdAt aciErrorCount aciErrorCount_bounds
   aciClampedThresholdAt aciClampedErrorCount
   staticErrorCount static_conformal_persistent_miscoverage
   aci_telescoping_identity
   aci_threshold_upper_invariant aci_adversarial_miscoverage_upper_bound
   aci_threshold_lower_invariant aci_adversarial_miscoverage_lower_bound
   aciStepClamped_bounds aciStepClamped_eq_aciStep_of_mem
   aciClampedThresholdAt_bounds aciClampedThresholdAt_nonneg
   aci_clamped_adversarial_miscoverage_upper_bound
   aciClamped_eq_unclamped_on_box
   OnlineDualThresholds onlineDualThresholdsEqBool onlineDualThresholdsEqBool_eq_true_iff
   stepOnlineDualFirewall stepOnlineDualFirewall_sound
   vecStreamGet runOnlineDualFirewallStream runOnlineDualFirewallStream_thresholds_eq
   fastAciRunList fastAciRunList_eq
   fastAciRunClampedList fastAciRunClampedList_eq
   fastStaticErrorCountList fastStaticErrorCountList_eq
   fastStepOnlineDualFirewall fastStepOnlineDualFirewall_eq fastStepOnlineDualFirewall_sound
   fastRunOnlineDualFirewallStream fastRunOnlineDualFirewallStream_eq
   fastDualDecisionListEqBool fastDualDecisionListEqBool_eq_true_iff
   fastOnlineStreamOutEqBool fastOnlineStreamOutEqBool_eq_true_iff
   static_conformal_fails_under_adversarial_drift_while_aci_recovers)
end Platonic
