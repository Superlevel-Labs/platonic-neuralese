import Platonic.Types
import Platonic.LinAlg
import Platonic.CausalGeometry

/-!
# Jacobian-Pullback Steering for an Affine Map (`Platonic.JacobianCausal`)

Extends the steering identities of `Platonic.CausalGeometry` to a readout taken after an affine
map `f(z) = J z + b` (`dIn → dOut`), using `Init` only with zero `Classical.choice`. Every
statement in this file is about this affine map; a nonlinear map is treated, under an assumed
remainder bound, in `Platonic.TaylorPullback`.

When steering is applied at `z : Vec dIn` and readouts are taken at the output `Vec dOut`,
orthogonality of the probes at the input (`⟨γ_Z, M γ_W⟩ = 0`) does not by itself keep the
output readout unchanged: `local_riesz_leaks_under_anisotropic_jacobian` is one closed example.
If instead the pulled-back probes `pullbackProbe J γ = Jᵀ γ` are orthogonal under the form used
for steering, the output readout is unchanged (`jacobian_pullback_steering_noninterference`),
the target readout shifts by a stated amount (`jacobian_pullback_target_gain`), and pullback
through a product of two matrices is the composition of the two pullbacks (`pullbackProbe_comp`).
-/

namespace Platonic.JacobianCausal

open Platonic
open Platonic.CausalGeometry

/-- Affine / linearized multi-layer post-hook map `f(z) := J z + b` mapping intermediate
    hook-layer activations `z : Vec dIn` to downstream output-layer activations in `Vec dOut`. -/
def forwardLinear {dOut dIn : Nat} (J : Mat dOut dIn) (b : Vec dOut) (z : Vec dIn) : Vec dOut :=
  vecAdd (matVec J z) b

/-- Vector-Jacobian product (VJP) pullback `Jᵀ γ_out : Vec dIn` transporting a downstream
    output-layer dual probing vector `gammaOut : Vec dOut` back to the hook layer. -/
def pullbackProbe {dOut dIn : Nat} (J : Mat dOut dIn) (gammaOut : Vec dOut) : Vec dIn :=
  matVec (transpose J) gammaOut

/-- Jacobian-pullback Riesz-dual causal concept steering at the hook layer:
    `z' := causalSteer Mpull (Jᵀ γ_W) α z = z + α · Mpull (Jᵀ γ_W)`. -/
def pullbackSteer {dOut dIn : Nat} (Mpull : Mat dIn dIn) (J : Mat dOut dIn)
    (gammaW : Vec dOut) (alpha : Int) (z : Vec dIn) : Vec dIn :=
  causalSteer Mpull (pullbackProbe J gammaW) alpha z

/-- Contravariant transpose law `(A B)ᵀ = Bᵀ Aᵀ` over integer matrices. -/
theorem transpose_matMul {m k n : Nat} (A : Mat m k) (B : Mat k n) :
    transpose (matMul A B) = matMul (transpose B) (transpose A) := by
  funext j i
  unfold transpose matMul
  apply finSum_congr
  intro r
  exact Int.mul_comm (A i r) (B r j)

/-- Adjoint readout identity: any linear readout `⟨γ_out, J z + b⟩` at the output layer equals
    the pulled-back hook-layer readout `⟨Jᵀ γ_out, z⟩` plus the affine offset `⟨γ_out, b⟩`. -/
theorem forwardLinear_readout {dOut dIn : Nat}
    (J : Mat dOut dIn) (b : Vec dOut) (gammaOut : Vec dOut) (z : Vec dIn) :
    dot gammaOut (forwardLinear J b z) = dot (pullbackProbe J gammaOut) z + dot gammaOut b := by
  unfold forwardLinear pullbackProbe
  rw [dot_add_right, dot_comm gammaOut (matVec J z),
      dot_transpose_matVec J z gammaOut, dot_comm z (matVec (transpose J) gammaOut)]

/-- Composition of two affine post-hook blocks `f₂(f₁(z)) = (J₂ J₁) z + (J₂ b₁ + b₂)`. -/
theorem forwardLinear_comp {dOut dMid dIn : Nat}
    (J2 : Mat dOut dMid) (b2 : Vec dOut)
    (J1 : Mat dMid dIn) (b1 : Vec dMid) (z : Vec dIn) :
    forwardLinear J2 b2 (forwardLinear J1 b1 z) =
      forwardLinear (matMul J2 J1) (vecAdd (matVec J2 b1) b2) z := by
  unfold forwardLinear
  rw [matVec_add, matVec_matMul, vecAdd_assoc]

/-- **Headline (`pullbackProbe_comp`):**
    Two-stage reverse-mode VJP chain rule: pulling an output probe `gamma` back across a
    composed two-block Jacobian `J₂ J₁` equals sequentially pulling `gamma` back through `J₂`
    and then through `J₁` (`(J₂ J₁)ᵀ γ = J₁ᵀ (J₂ᵀ γ)`). -/
theorem pullbackProbe_comp {dOut dMid dIn : Nat}
    (J2 : Mat dOut dMid) (J1 : Mat dMid dIn) (gamma : Vec dOut) :
    pullbackProbe (matMul J2 J1) gamma = pullbackProbe J1 (pullbackProbe J2 gamma) := by
  unfold pullbackProbe
  rw [transpose_matMul J2 J1, matVec_matMul (transpose J1) (transpose J2) gamma]

/-- **Headline (`jacobian_pullback_steering_noninterference`):**
    For arbitrary `dIn`, `dOut` and integer matrices `Mpull`, `J`: if
    `⟨Jᵀ γ_Z, Mpull (Jᵀ γ_W)⟩ = 0`, then for all `b`, `α`, `z` the readout `⟨γ_Z, J z' + b⟩`
    at the steered point `z' := pullbackSteer Mpull J gammaW alpha z` equals `⟨γ_Z, J z + b⟩`.
    The downstream map is the affine map `forwardLinear J b`; this is linear algebra. -/
theorem jacobian_pullback_steering_noninterference
    {dOut dIn : Nat} (Mpull : Mat dIn dIn) (J : Mat dOut dIn)
    (gammaW gammaZ : Vec dOut)
    (hOrth : dot (pullbackProbe J gammaZ) (matVec Mpull (pullbackProbe J gammaW)) = 0) :
    ∀ (b : Vec dOut) (alpha : Int) (z : Vec dIn),
      dot gammaZ (forwardLinear J b (pullbackSteer Mpull J gammaW alpha z)) =
        dot gammaZ (forwardLinear J b z) := by
  intro b alpha z
  rw [forwardLinear_readout, forwardLinear_readout]
  unfold pullbackSteer causalSteer
  have hSteer :=
    (causal_orthogonal_steering_noninterference
      Mpull (pullbackProbe J gammaW) (pullbackProbe J gammaZ) z alpha hOrth).1
  rw [hSteer]

/-- **Headline (`jacobian_pullback_target_gain`):**
    Under `pullbackSteer Mpull J gammaW alpha z`, the downstream target concept readout at the
    output layer shifts by exactly `α · ⟨Jᵀ γ_W, Mpull (Jᵀ γ_W)⟩`, independent of bias `b`. -/
theorem jacobian_pullback_target_gain
    {dOut dIn : Nat} (Mpull : Mat dIn dIn) (J : Mat dOut dIn)
    (gammaW : Vec dOut) (b : Vec dOut) (alpha : Int) (z : Vec dIn) :
    dot gammaW (forwardLinear J b (pullbackSteer Mpull J gammaW alpha z)) =
      dot gammaW (forwardLinear J b z) +
        alpha * dot (pullbackProbe J gammaW) (matVec Mpull (pullbackProbe J gammaW)) := by
  rw [forwardLinear_readout, forwardLinear_readout]
  unfold pullbackSteer causalSteer
  rw [dot_add_right, dot_scale_right]
  omega

/-- Exact algebraic formula for downstream output-layer drift induced by single-layer Riesz
    steering `causalSteer Madj gammaWIn alpha z`: output drift equals
    `α · ⟨Jᵀ γ_Z, Madj γ_W_in⟩`, which is non-zero whenever `J` couples `Madj γ_W_in` into `γ_Z`. -/
theorem single_layer_riesz_output_leakage_exact
    {dOut dIn : Nat} (Madj : Mat dIn dIn) (J : Mat dOut dIn)
    (gammaWIn : Vec dIn) (gammaZOut : Vec dOut)
    (b : Vec dOut) (alpha : Int) (z : Vec dIn) :
    dot gammaZOut (forwardLinear J b (causalSteer Madj gammaWIn alpha z)) -
      dot gammaZOut (forwardLinear J b z) =
      alpha * dot (pullbackProbe J gammaZOut) (matVec Madj gammaWIn) := by
  rw [forwardLinear_readout, forwardLinear_readout]
  unfold causalSteer
  rw [dot_add_right, dot_scale_right]
  omega

/-! ## Concrete Zero-Axiom (`[]`) Anisotropic Jacobian Leakage & Pullback-Fix Witness -/

/-- Lower-triangular coordinate-coupling Jacobian `J = [[2, 0], [1, 1]]` (`det J = 2 ≠ 0`). -/
def anisoWitnessJ : Mat 2 2 :=
  fun i j =>
    if i.val == 0 then (if j.val == 0 then 2 else 0)
    else 1

/-- Isotropic hook-layer inverse metric `M_local = I_2 = [[1, 0], [0, 1]]`. -/
def anisoLocalMadj : Mat 2 2 :=
  eye 2

/-- Symmetric positive-definite pullback conditioner `M_pull = [[1, -1], [-1, 2]]`
    (`trace = 3 > 0`, `det = 1 * 2 - (-1) * (-1) = 1 > 0`) satisfying
    `⟨Jᵀ γ_Z, M_pull (Jᵀ γ_W)⟩ = ⟨[1, 1], [2, -2]⟩ = 0`. -/
def anisoPullbackCondM : Mat 2 2 :=
  fun i j =>
    if i.val == 0 then (if j.val == 0 then 1 else -1)
    else (if j.val == 0 then -1 else 2)

/-- Target concept probe `γ_W = [1, 0]`. -/
def anisoGammaW : Vec 2 :=
  fun i => if i.val == 0 then 1 else 0

/-- Off-target concept probe `γ_Z = [0, 1]`. -/
def anisoGammaZ : Vec 2 :=
  fun i => if i.val == 0 then 0 else 1

/-- Non-zero downstream affine bias `b = [3, -5]`. -/
def anisoBias : Vec 2 :=
  fun i => if i.val == 0 then 3 else -5

/-- Non-zero hook-layer activation `z₀ = [1, 2]`. -/
def anisoBaseZ : Vec 2 :=
  fun i => if i.val == 0 then 1 else 2

/-- Unit steering step `α = 1`. -/
def anisoAlpha : Int := 1

/-- **Negative + Positive Headline (`local_riesz_leaks_under_anisotropic_jacobian`):**
    Closed zero-axiom (`[]`) example at `dIn = dOut = 2` with bias `b = [3, -5]` and
    activation `z₀ = [1, 2]`:
    1. At the input, `anisoGammaW` and `anisoGammaZ` are orthogonal under `anisoLocalMadj`
       (`causalInner = 0`), and `causalSteer` leaves the input readout of `anisoGammaZ` unchanged.
    2. After the map with `anisoWitnessJ = [[2, 0], [1, 1]]`, the same `causalSteer` step changes
       the output readout of `anisoGammaZ` (`-1 ≠ -2`).
    3. With `anisoPullbackCondM = [[1, -1], [-1, 2]]`, the `pullbackSteer` step leaves the
       output readout of `anisoGammaZ` unchanged (`-2 = -2`) and raises the output readout of
       `anisoGammaW` (by `4`). -/
theorem local_riesz_leaks_under_anisotropic_jacobian :
    causalInner anisoLocalMadj anisoGammaZ anisoGammaW = 0 ∧
    dot anisoGammaZ (causalSteer anisoLocalMadj anisoGammaW anisoAlpha anisoBaseZ) =
      dot anisoGammaZ anisoBaseZ ∧
    dot anisoGammaZ
        (forwardLinear anisoWitnessJ anisoBias
          (causalSteer anisoLocalMadj anisoGammaW anisoAlpha anisoBaseZ)) ≠
      dot anisoGammaZ (forwardLinear anisoWitnessJ anisoBias anisoBaseZ) ∧
    dot (pullbackProbe anisoWitnessJ anisoGammaZ)
        (matVec anisoPullbackCondM (pullbackProbe anisoWitnessJ anisoGammaW)) = 0 ∧
    dot anisoGammaZ
        (forwardLinear anisoWitnessJ anisoBias
          (pullbackSteer anisoPullbackCondM anisoWitnessJ anisoGammaW anisoAlpha anisoBaseZ)) =
      dot anisoGammaZ (forwardLinear anisoWitnessJ anisoBias anisoBaseZ) ∧
    0 < dot anisoGammaW
          (forwardLinear anisoWitnessJ anisoBias
            (pullbackSteer anisoPullbackCondM anisoWitnessJ anisoGammaW anisoAlpha anisoBaseZ)) -
        dot anisoGammaW (forwardLinear anisoWitnessJ anisoBias anisoBaseZ) := by
  decide

end Platonic.JacobianCausal

namespace Platonic
export Platonic.JacobianCausal (forwardLinear pullbackProbe pullbackSteer)
end Platonic
