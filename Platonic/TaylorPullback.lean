import Platonic.Types
import Platonic.LinAlg
import Platonic.StiefelCert
import Platonic.CausalGeometry
import Platonic.JacobianCausal

/-!
# Finite-Step Taylor-Remainder Pullback Steering (`Platonic.TaylorPullback`)

Extends the affine-map steering identities of `Platonic.JacobianCausal` to an arbitrary map
`f : Vec dIn → Vec dOut`, conditional on an assumed bound on the remainder
`r(z, δ) := f(z + δ) - f(z) - J δ` at the one point `z` and step `δ` in question, using `Init`
only with zero `Classical.choice`. Here `J` is any integer matrix: nothing in this file says
it is a derivative of `f`. In this file the remainder bound is established only for the
closed example in item 3.

1. **Bounded off-target change (`taylor_pullback_bounded_leakage`):**
   if `⟨Jᵀ γ_Z, M_pull (Jᵀ γ_W)⟩ = 0` and `QuadraticRemainderSqBound sRem f J z δ epsRemSq`
   (`‖sRem · r(z, δ)‖₂² ≤ epsRemSq`) holds for the steering step `δ`, then
   `(sRem · (⟨γ_Z, f(pullbackSteer ...)⟩ - ⟨γ_Z, f(z)⟩))² ≤ ‖γ_Z‖₂² · epsRemSq`.
2. **Target margin check (`taylorSteerMarginCert`, `taylor_pullback_certified_target_gain`):**
   the check decides `0 < sRem`, `0 ≤ mScaled`, and `‖γ_W‖₂² · epsRemSq ≤ mScaled²` over `ℤ`
   without square roots; if it passes and the same remainder bound holds, then
   `tauOut ≤ ⟨γ_W, f(pullbackSteer Mpull J gammaW alpha z)⟩`.
3. **Closed example (`quadratic_curvature_pullback_witness`):**
   zero-axiom (`[]`) `decide` evaluation on one explicit quadratic map `f : Vec 2 → Vec 2`,
   for which the remainder is computed exactly.
-/

namespace Platonic.TaylorPullback

open Platonic
open Platonic.StiefelCert
open Platonic.CausalGeometry
open Platonic.JacobianCausal

/-- Exact nonlinear first-order Taylor remainder `r(z, δ) := (f(z + δ) - f(z)) - J δ` for an
    arbitrary post-hook map `f : Vec dIn → Vec dOut` and local Jacobian `J : Mat dOut dIn`. -/
def nonlinearRemainder {dOut dIn : Nat}
    (f : Vec dIn → Vec dOut) (J : Mat dOut dIn) (z delta : Vec dIn) : Vec dOut :=
  vecSub (vecSub (f (vecAdd z delta)) (f z)) (matVec J delta)

/-- Squared Euclidean bound `‖sRem · nonlinearRemainder f J z delta‖₂² ≤ epsRemSq` on the
    integer-scaled nonlinear Taylor remainder. -/
def QuadraticRemainderSqBound {dOut dIn : Nat}
    (sRem : Int) (f : Vec dIn → Vec dOut) (J : Mat dOut dIn)
    (z delta : Vec dIn) (epsRemSq : Int) : Prop :=
  normSq (vecScale sRem (nonlinearRemainder f J z delta)) ≤ epsRemSq

/-- Executable square-root-free finite-step Taylor-pullback target margin certificate:
    for scale `sRem > 0`, verifies that the scaled first-order predicted margin
    `mScaled := sRem · (baseReadout + α · ⟨Jᵀ γ_W, M_pull (Jᵀ γ_W)⟩ - tauOut)` is non-negative and
    dominates worst-case Cauchy–Schwarz curvature loss (`‖γ_W‖₂² · epsRemSq ≤ mScaled²`). -/
def taylorSteerMarginCert {dOut dIn : Nat}
    (Mpull : Mat dIn dIn) (J : Mat dOut dIn) (gammaW : Vec dOut)
    (sRem alpha baseReadout tauOut epsRemSq : Int) : Bool :=
  let vW := pullbackProbe J gammaW
  let linGain := alpha * dot vW (matVec Mpull vW)
  let mScaled := sRem * (baseReadout + linGain - tauOut)
  decide (0 < sRem ∧ 0 ≤ mScaled ∧ normSq gammaW * epsRemSq ≤ mScaled * mScaled)

private theorem mul_le_mul_nonneg_left {a b c : Int} (hc : 0 ≤ c) (hab : a ≤ b) :
    c * a ≤ c * b := by
  have hdiff : 0 ≤ b - a := by omega
  have hprod : 0 ≤ c * (b - a) := Int.mul_nonneg hc hdiff
  rw [Int.mul_sub] at hprod
  omega

private theorem int_le_of_sq_le_sq_local {a m : Int} (hm : 0 ≤ m) (hsq : a * a ≤ m * m) :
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

private theorem nonneg_of_pos_mul_nonneg_local {s d : Int} (hs : 0 < s) (hprod : 0 ≤ s * d) :
    0 ≤ d := by
  if hd : 0 ≤ d then
    exact hd
  else
    have hneg : 0 < -d := by omega
    have hp : 0 < s * (-d) := Int.mul_pos hs hneg
    rw [Int.mul_neg] at hp
    exact absurd hprod (by omega)

/-- Exact vector decomposition `f(z + δ) = f(z) + J δ + nonlinearRemainder f J z δ`. -/
theorem taylor_first_order_decomp {dOut dIn : Nat}
    (f : Vec dIn → Vec dOut) (J : Mat dOut dIn) (z delta : Vec dIn) :
    f (vecAdd z delta) =
      vecAdd (vecAdd (f z) (matVec J delta)) (nonlinearRemainder f J z delta) := by
  funext i
  unfold nonlinearRemainder vecAdd vecSub
  omega

/-- Exact linear readout decomposition across a nonlinear post-hook map `f`:
    `⟨γ, f(z + δ)⟩ = ⟨γ, f(z)⟩ + ⟨Jᵀ γ, δ⟩ + ⟨γ, nonlinearRemainder f J z δ⟩`. -/
theorem taylor_readout_decomp {dOut dIn : Nat}
    (f : Vec dIn → Vec dOut) (J : Mat dOut dIn)
    (gamma : Vec dOut) (z delta : Vec dIn) :
    dot gamma (f (vecAdd z delta)) =
      dot gamma (f z) + dot (pullbackProbe J gamma) delta +
        dot gamma (nonlinearRemainder f J z delta) := by
  have hDecomp := taylor_first_order_decomp f J z delta
  rw [hDecomp, dot_add_right, dot_add_right]
  have hAdj : dot gamma (matVec J delta) = dot (pullbackProbe J gamma) delta := by
    unfold pullbackProbe
    rw [dot_comm gamma (matVec J delta), dot_transpose_matVec J delta gamma,
        dot_comm delta (matVec (transpose J) gamma)]
  rw [hAdj]

/-- Restatement: the hypothesis `hLip` is the definition of `QuadraticRemainderSqBound` at
    `epsRemSq := lQuadSq * (normSq delta * normSq delta)`, so the conclusion is the hypothesis
    with the definition folded. No Lipschitz property of a Jacobian is assumed or derived. -/
theorem quadratic_lipschitz_remainder_instantiation {dOut dIn : Nat}
    (sRem lQuadSq : Int) (f : Vec dIn → Vec dOut) (J : Mat dOut dIn) (z delta : Vec dIn)
    (hLip :
      normSq (vecScale sRem (nonlinearRemainder f J z delta)) ≤
        lQuadSq * (normSq delta * normSq delta)) :
    QuadraticRemainderSqBound sRem f J z delta (lQuadSq * (normSq delta * normSq delta)) :=
  hLip

/-- **Headline (`taylor_pullback_bounded_leakage`):**
    For any map `f : Vec dIn → Vec dOut` and any integer matrix `J`: if
    `⟨Jᵀ γ_Z, Mpull (Jᵀ γ_W)⟩ = 0` (`hOrth`) and the remainder of `f` at `z` for the steering
    step `δ = α · Mpull (Jᵀ γ_W)` satisfies `QuadraticRemainderSqBound sRem f J z δ epsRemSq`
    (`hRem`), then
    `(sRem · (⟨γ_Z, f(pullbackSteer Mpull J gammaW alpha z)⟩ - ⟨γ_Z, f(z)⟩))² ≤ ‖γ_Z‖₂² · epsRemSq`.
    `hRem` is an assumption about `f` at this one point and step; the theorem does not derive
    it. The theorem is not applied elsewhere in this library; the closed example
    `quadratic_curvature_pullback_witness` evaluates the same quantities directly. -/
theorem taylor_pullback_bounded_leakage {dOut dIn : Nat}
    (f : Vec dIn → Vec dOut) (Mpull : Mat dIn dIn) (J : Mat dOut dIn)
    (gammaW gammaZ : Vec dOut) (z : Vec dIn)
    (sRem alpha epsRemSq : Int)
    (hOrth : dot (pullbackProbe J gammaZ) (matVec Mpull (pullbackProbe J gammaW)) = 0)
    (hRem :
      QuadraticRemainderSqBound sRem f J z
        (vecScale alpha (matVec Mpull (pullbackProbe J gammaW))) epsRemSq) :
    (sRem * (dot gammaZ (f (pullbackSteer Mpull J gammaW alpha z)) - dot gammaZ (f z))) *
      (sRem * (dot gammaZ (f (pullbackSteer Mpull J gammaW alpha z)) - dot gammaZ (f z))) ≤
      normSq gammaZ * epsRemSq := by
  let delta := vecScale alpha (matVec Mpull (pullbackProbe J gammaW))
  let rem := nonlinearRemainder f J z delta
  have hSteerEq : pullbackSteer Mpull J gammaW alpha z = vecAdd z delta := rfl
  rw [hSteerEq]
  have hRead := taylor_readout_decomp f J gammaZ z delta
  have hFirstOrderZero : dot (pullbackProbe J gammaZ) delta = 0 := by
    change dot (pullbackProbe J gammaZ) (vecScale alpha (matVec Mpull (pullbackProbe J gammaW))) = 0
    rw [dot_scale_right, hOrth, Int.mul_zero]
  have hDiff : dot gammaZ (f (vecAdd z delta)) - dot gammaZ (f z) = dot gammaZ rem := by
    change dot gammaZ (f (vecAdd z delta)) - dot gammaZ (f z) =
      dot gammaZ (nonlinearRemainder f J z delta)
    rw [hRead, hFirstOrderZero]
    omega
  rw [hDiff]
  have hScaleDot : sRem * dot gammaZ rem = dot gammaZ (vecScale sRem rem) :=
    (dot_scale_right sRem gammaZ rem).symm
  rw [hScaleDot]
  have hCS := cauchy_schwarz_int gammaZ (vecScale sRem rem)
  have hBound :
      normSq gammaZ * normSq (vecScale sRem rem) ≤ normSq gammaZ * epsRemSq :=
    mul_le_mul_nonneg_left (normSq_nonneg gammaZ) hRem
  exact Int.le_trans hCS hBound

/-- **Headline (`taylor_pullback_certified_target_gain`):**
    If `baseReadout ≤ ⟨γ_W, f(z)⟩`, the remainder bound `QuadraticRemainderSqBound` holds for
    the step `δ = α · Mpull (Jᵀ γ_W)` (an assumption about `f` at this point and step), and
    `taylorSteerMarginCert Mpull J gammaW sRem alpha baseReadout tauOut epsRemSq = true`, then
    `tauOut ≤ ⟨γ_W, f(pullbackSteer Mpull J gammaW alpha z)⟩`. -/
theorem taylor_pullback_certified_target_gain {dOut dIn : Nat}
    (f : Vec dIn → Vec dOut) (Mpull : Mat dIn dIn) (J : Mat dOut dIn)
    (gammaW : Vec dOut) (z : Vec dIn)
    (sRem alpha baseReadout tauOut epsRemSq : Int)
    (hBase : baseReadout ≤ dot gammaW (f z))
    (hRem :
      QuadraticRemainderSqBound sRem f J z
        (vecScale alpha (matVec Mpull (pullbackProbe J gammaW))) epsRemSq)
    (hCert :
      taylorSteerMarginCert Mpull J gammaW sRem alpha baseReadout tauOut epsRemSq = true) :
    tauOut ≤ dot gammaW (f (pullbackSteer Mpull J gammaW alpha z)) := by
  unfold taylorSteerMarginCert at hCert
  dsimp only at hCert
  rcases of_decide_eq_true hCert with ⟨hsRem, hmScaled_nn, hDom⟩
  let vW := pullbackProbe J gammaW
  let delta := vecScale alpha (matVec Mpull vW)
  let rem := nonlinearRemainder f J z delta
  let linGain := alpha * dot vW (matVec Mpull vW)
  let mScaled := sRem * (baseReadout + linGain - tauOut)
  have hSteerEq : pullbackSteer Mpull J gammaW alpha z = vecAdd z delta := rfl
  rw [hSteerEq]
  have hCS :
      (dot gammaW (vecScale sRem rem)) * (dot gammaW (vecScale sRem rem)) ≤
        normSq gammaW * normSq (vecScale sRem rem) :=
    cauchy_schwarz_int gammaW (vecScale sRem rem)
  have hRemMul :
      normSq gammaW * normSq (vecScale sRem rem) ≤ normSq gammaW * epsRemSq :=
    mul_le_mul_nonneg_left (normSq_nonneg gammaW) hRem
  have hNegSq :
      (-(dot gammaW (vecScale sRem rem))) * (-(dot gammaW (vecScale sRem rem))) ≤
        mScaled * mScaled := by
    rw [Int.neg_mul_neg]
    exact Int.le_trans hCS (Int.le_trans hRemMul hDom)
  have hNegLe : -(dot gammaW (vecScale sRem rem)) ≤ mScaled :=
    int_le_of_sq_le_sq_local hmScaled_nn hNegSq
  have hRead := taylor_readout_decomp f J gammaW z delta
  have hLinGainEq : dot (pullbackProbe J gammaW) delta = linGain := by
    change dot vW (vecScale alpha (matVec Mpull vW)) = alpha * dot vW (matVec Mpull vW)
    exact dot_scale_right alpha vW (matVec Mpull vW)
  have hScaleRem : dot gammaW (vecScale sRem rem) = sRem * dot gammaW rem :=
    dot_scale_right sRem gammaW rem
  have hsRem_nn : 0 ≤ sRem := by omega
  have hBaseMul : sRem * baseReadout ≤ sRem * dot gammaW (f z) :=
    mul_le_mul_nonneg_left hsRem_nn hBase
  have hScaledFinal : 0 ≤ sRem * (dot gammaW (f (vecAdd z delta)) - tauOut) := by
    have hExp1 :
        sRem * (dot gammaW (f (vecAdd z delta)) - tauOut) =
          sRem * dot gammaW (f z) + sRem * linGain - sRem * tauOut + sRem * dot gammaW rem := by
      change sRem * (dot gammaW (f (vecAdd z delta)) - tauOut) =
        sRem * dot gammaW (f z) + sRem * linGain - sRem * tauOut +
          sRem * dot gammaW (nonlinearRemainder f J z delta)
      rw [hRead, hLinGainEq, Int.mul_sub, Int.mul_add, Int.mul_add]
      omega
    have hExp2 : mScaled = sRem * baseReadout + sRem * linGain - sRem * tauOut := by
      change sRem * (baseReadout + linGain - tauOut) = _
      rw [Int.mul_sub, Int.mul_add]
    rw [hScaleRem] at hNegLe
    rw [hExp1]
    have _ := hExp2
    have _ := hBaseMul
    have _ := hNegLe
    omega
  have hFinalDiff : 0 ≤ dot gammaW (f (vecAdd z delta)) - tauOut :=
    nonneg_of_pos_mul_nonneg_local hsRem hScaledFinal
  omega

/-! ## Concrete Zero-Axiom (`[]`) Quadratic Curvature & Pullback-Fix Witness -/

/-- Nonlinear coupled quadratic map `f : Vec 2 → Vec 2` expanded around `z₀ = [2, 1]`:
    - `f(z)₀ = 13 z₀ + 8 z₁ - (z₀ - 2)² - 36` (concave quadratic curvature opposing target gain)
    - `f(z)₁ = z₀ + z₁ + (z₀ - 2)(z₁ - 1)` (bilinear cross-coordinate curvature). -/
def quadWitnessF (z : Vec 2) : Vec 2 :=
  fun i =>
    let z0 := z ⟨0, by decide⟩
    let z1 := z ⟨1, by decide⟩
    if i.val == 0 then
      13 * z0 + 8 * z1 - (z0 - 2) * (z0 - 2) - 36
    else
      z0 + z1 + (z0 - 2) * (z1 - 1)

/-- Exact Jacobian `J = [[13, 8], [1, 1]]` (`det J = 5 ≠ 0`) of `quadWitnessF` at `z₀ = [2, 1]`. -/
def quadWitnessJ : Mat 2 2 :=
  fun i j =>
    if i.val == 0 then (if j.val == 0 then 13 else 8)
    else 1

/-- Symmetric positive-definite Fibonacci pullback conditioner `M_pull = [[13, -21], [-21, 34]]`
    (`trace = 47 > 0`, `det = 442 - 441 = 1 > 0`), mapping `Jᵀ γ_W = [13, 8]` to `[1, -1]`. -/
def quadWitnessMpull : Mat 2 2 :=
  fun i j =>
    if i.val == 0 then (if j.val == 0 then 13 else -21)
    else (if j.val == 0 then -21 else 34)

/-- Target readout probe `γ_W = [1, 0]`. -/
def quadWitnessGammaW : Vec 2 :=
  fun i => if i.val == 0 then 1 else 0

/-- Off-target readout probe `γ_Z = [0, 1]`. -/
def quadWitnessGammaZ : Vec 2 :=
  fun i => if i.val == 0 then 0 else 1

/-- Base hook-layer state `z₀ = [2, 1]` (`⟨γ_W, f(z₀)⟩ = -2 < 1`, `⟨γ_Z, f(z₀)⟩ = 3`). -/
def quadWitnessZ0 : Vec 2 :=
  fun i => if i.val == 0 then 2 else 1

/-- Finite steering step `α = 2`, giving `δ = [2, -2]` and steered state `z' = [4, -1]`. -/
def quadWitnessAlpha : Int := 2

/-- **Headline (`quadratic_curvature_pullback_witness`):**
    Closed zero-axiom (`[]`) `decide` example on `quadWitnessF : Vec 2 → Vec 2` at `z₀ = [2, 1]`:
    1. The pulled-back probes satisfy `⟨Jᵀ γ_Z, M_pull (Jᵀ γ_W)⟩ = 0` and `⟨γ_Z, J δ⟩ = 0` for
       the pullback step `δ`, whereas the step `δ_iso = α · γ_W` has `⟨γ_Z, J δ_iso⟩ = 2 ≠ 0`.
    2. The remainder `r(z₀, δ) = [-4, -4]` satisfies `‖r‖₂² = 32 ≤ 36`, and the off-target
       readout change satisfies `(⟨γ_Z, f(z')⟩ - ⟨γ_Z, f(z₀)⟩)² ≤ ‖γ_Z‖₂² · 36`.
    3. `taylorSteerMarginCert = true`, and the target readout is `-2 < 1` at `z₀` and at least
       `1` at `pullbackSteer ... z₀`. -/
theorem quadratic_curvature_pullback_witness :
    let delta :=
      vecScale quadWitnessAlpha
        (matVec quadWitnessMpull (pullbackProbe quadWitnessJ quadWitnessGammaW))
    let zSteered :=
      pullbackSteer quadWitnessMpull quadWitnessJ quadWitnessGammaW quadWitnessAlpha quadWitnessZ0
    dot (pullbackProbe quadWitnessJ quadWitnessGammaZ)
        (matVec quadWitnessMpull (pullbackProbe quadWitnessJ quadWitnessGammaW)) = 0 ∧
      dot quadWitnessGammaZ (matVec quadWitnessJ delta) = 0 ∧
      dot quadWitnessGammaZ
          (matVec quadWitnessJ (vecScale quadWitnessAlpha quadWitnessGammaW)) ≠ 0 ∧
      normSq (vecScale 1 (nonlinearRemainder quadWitnessF quadWitnessJ quadWitnessZ0 delta)) = 32 ∧
      normSq (vecScale 1 (nonlinearRemainder quadWitnessF quadWitnessJ quadWitnessZ0 delta)) ≤ 36 ∧
      (dot quadWitnessGammaZ (quadWitnessF zSteered) -
          dot quadWitnessGammaZ (quadWitnessF quadWitnessZ0)) *
        (dot quadWitnessGammaZ (quadWitnessF zSteered) -
          dot quadWitnessGammaZ (quadWitnessF quadWitnessZ0)) ≤
        normSq quadWitnessGammaZ * 36 ∧
      dot quadWitnessGammaW (quadWitnessF quadWitnessZ0) < 1 ∧
      taylorSteerMarginCert quadWitnessMpull quadWitnessJ quadWitnessGammaW 1 quadWitnessAlpha
        (dot quadWitnessGammaW (quadWitnessF quadWitnessZ0)) 1 36 = true ∧
      1 ≤ dot quadWitnessGammaW (quadWitnessF zSteered) := by
  decide

end Platonic.TaylorPullback

namespace Platonic
export Platonic.TaylorPullback
  (nonlinearRemainder QuadraticRemainderSqBound taylorSteerMarginCert)
end Platonic
