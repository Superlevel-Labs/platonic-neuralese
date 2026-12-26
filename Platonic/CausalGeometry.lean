import Platonic.LinAlg

/-!
# Park–Choe–Veitch Causal Inner-Product Geometry & Concept Steering (`Platonic.CausalGeometry`)

Defines the bilinear form `u^T Madj v` and steering along `Madj * gammaW` over arbitrary
dimension `d : Nat` (after Park, Choe, & Veitch, ICML 2024), and proves that such steering
leaves a readout unchanged when the two probes are orthogonal under that form. Two closed
`d = 2` examples show that Euclidean orthogonality (`dot gammaW gammaZ = 0`) is not the same
condition: with the matrix `[[2, 1], [1, 2]]` a Euclidean-orthogonal pair of probes is not
orthogonal under the form, and steering along one changes the other's readout.
-/

namespace Platonic.CausalGeometry

open Platonic

/-- Causal inner product `<u, v>_M := u^T Madj v` on dual probing vectors `u, v : Vec d`
    induced by integer-scaled inverse causal metric / covariance `Madj : Mat d d`. -/
def causalInner {d : Nat} (Madj : Mat d d) (u v : Vec d) : Int :=
  dot u (matVec Madj v)

/-- Riesz-dual causal concept steering `z' := z + alpha * (Madj * gammaW)`. -/
def causalSteer {d : Nat} (Madj : Mat d d) (gammaW : Vec d) (alpha : Int) (z : Vec d) : Vec d :=
  vecAdd z (vecScale alpha (matVec Madj gammaW))

/-- Naive Euclidean concept steering `z' := z + alpha * gammaW`. -/
def euclideanSteer {d : Nat} (gammaW : Vec d) (alpha : Int) (z : Vec d) : Vec d :=
  vecAdd z (vecScale alpha gammaW)

/-- **Headline (`causal_orthogonal_steering_noninterference`):**
    For every dimension `d : Nat` and every integer matrix `Madj` (no symmetry or positivity is
    assumed), if `dot gammaZ (matVec Madj gammaW) = 0`, then the steered vector
    `z' := vecAdd z (vecScale alpha (matVec Madj gammaW))` has the same `gammaZ` readout
    (`dot gammaZ z' = dot gammaZ z`), and its `gammaW` readout is
    `dot gammaW z + alpha * dot gammaW (matVec Madj gammaW)`. This is linearity of `dot`; the
    readouts are linear functionals of `z`, and no nonlinear model is involved. -/
theorem causal_orthogonal_steering_noninterference
    {d : Nat} (Madj : Mat d d) (gammaW gammaZ z : Vec d) (alpha : Int)
    (hOrth : dot gammaZ (matVec Madj gammaW) = 0) :
    dot gammaZ (vecAdd z (vecScale alpha (matVec Madj gammaW))) = dot gammaZ z ∧
      dot gammaW (vecAdd z (vecScale alpha (matVec Madj gammaW))) =
        dot gammaW z + alpha * dot gammaW (matVec Madj gammaW) := by
  refine ⟨?_, ?_⟩
  · rw [dot_add_right, dot_scale_right, hOrth, Int.mul_zero, Int.add_zero]
  · rw [dot_add_right, dot_scale_right]

/-! ## Concrete `d = 2` Correlated Covariance Witnesses -/

/-- Symmetric positive-definite correlated `2 x 2` covariance / inverse metric `[[2, 1], [1, 2]]`
    (determinant `2 * 2 - 1 * 1 = 3 > 0`, off-diagonal correlation `1 ≠ 0`). -/
def corrMadj : Mat 2 2 := fun i j =>
  if i.val == j.val then 2 else 1

/-- Standard basis concept probing vectors `gammaW = [1, 0]` and `gammaZ = [0, 1]`,
    which are Euclidean-orthogonal (`dot gammaW gammaZ = 0`) yet causally coupled under `corrMadj`. -/
def euclidGammaW : Vec 2 := fun i => if i.val == 0 then 1 else 0
def euclidGammaZ : Vec 2 := fun i => if i.val == 0 then 0 else 1
def euclidBaseZ : Vec 2 := zeroVec 2
def euclidAlpha : Int := 1

/-- Causally orthogonal probing vector `causalGammaZ = [1, -2]` satisfying
    `dot causalGammaZ (matVec corrMadj euclidGammaW) = 0`. -/
def causalGammaZ : Vec 2 := fun i => if i.val == 0 then 1 else -2

/-- **Negative Headline (`euclidean_orthogonal_steers_correlated_concept`):**
    At `d = 2` with symmetric correlated `corrMadj = [[2, 1], [1, 2]]`, the probing vectors
    `euclidGammaW = [1, 0]` and `euclidGammaZ = [0, 1]` satisfy Euclidean orthogonality
    `dot euclidGammaW euclidGammaZ = 0`, yet steering `z' := vecAdd z (vecScale alpha (matVec corrMadj gammaW))`
    along `gammaW`'s causal dual changes `dot euclidGammaZ z'` (`1 ≠ 0`). -/
theorem euclidean_orthogonal_steers_correlated_concept :
    transpose corrMadj = corrMadj ∧
    corrMadj ⟨0, by decide⟩ ⟨1, by decide⟩ ≠ 0 ∧
    dot euclidGammaW euclidGammaZ = 0 ∧
    dot euclidGammaZ
        (vecAdd euclidBaseZ (vecScale euclidAlpha (matVec corrMadj euclidGammaW))) ≠
      dot euclidGammaZ euclidBaseZ := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · funext ⟨i, hi⟩ ⟨j, hj⟩
    match i with
    | 0 =>
      match j with
      | 0 => rfl
      | 1 => rfl
      | _ + 2 => omega
    | 1 =>
      match j with
      | 0 => rfl
      | 1 => rfl
      | _ + 2 => omega
    | _ + 2 => omega
  · decide
  · decide
  · decide

/-- Companion closed example: `euclidGammaW = [1, 0]` and `causalGammaZ = [1, -2]` satisfy
    `dot causalGammaZ (matVec corrMadj euclidGammaW) = 0`. Steering along
    `matVec corrMadj euclidGammaW` leaves `dot causalGammaZ` unchanged, while steering along
    `euclidGammaW` itself (`vecAdd z (vecScale alpha gammaW)`) changes it (`1 ≠ 0`). -/
theorem naive_euclidean_steering_breaks_causal_orthogonality :
    dot causalGammaZ (matVec corrMadj euclidGammaW) = 0 ∧
    dot causalGammaZ
        (vecAdd euclidBaseZ (vecScale euclidAlpha (matVec corrMadj euclidGammaW))) =
      dot causalGammaZ euclidBaseZ ∧
    dot causalGammaZ (vecAdd euclidBaseZ (vecScale euclidAlpha euclidGammaW)) ≠
      dot causalGammaZ euclidBaseZ := by
  refine ⟨?_, ?_, ?_⟩
  · decide
  · decide
  · decide

end Platonic.CausalGeometry
