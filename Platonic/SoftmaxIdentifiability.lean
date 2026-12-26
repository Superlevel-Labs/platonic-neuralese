import Platonic.LinAlg

/-!
# Centered Logit-Shift Affine Factorization (`Platonic.SoftmaxIdentifiability`)

Proves, for arbitrary `V d1 d2 : Nat`, an affine relation between two encoders whose logits
agree up to an input-dependent integer shift along the all-ones vector
(`centered_logit_shift_affine_factorization`), under the hypothesis that the unembedding `W1`
has an integer-scaled centered left inverse (`ScaledCenteredLeftInverse`; the setting is
related to Roeder, Metz, & Kingma 2021). One closed `V = 3, d = 2` example
(`uncentered_logit_shift_breaks_naive_identifiability`) shows that the relation can fail for a
left inverse that is not centered (`L1 * 1_V ≠ 0`). Softmax itself is not formalized here: the
hypothesis is stated on logits.
-/

namespace Platonic.SoftmaxIdentifiability

open Platonic

/-- Definition: at every input `x : α`, the logits of `(W1, b1, f1)` and `(W2, b2, f2)` differ by
    an integer multiple `c(x)` of the all-ones vector `onesVec V`. (Over the reals, logits that
    differ by such a shift have the same softmax output; that fact is not proved here.) -/
def LogSoftmaxEqUpToShift {α : Type} {V d1 d2 : Nat}
    (W1 : Mat V d1) (b1 : Vec V) (f1 : α → Vec d1)
    (W2 : Mat V d2) (b2 : Vec V) (f2 : α → Vec d2) : Prop :=
  ∀ x : α, ∃ c : Int,
    vecAdd (matVec W1 (f1 x)) b1 =
      vecAdd (vecAdd (matVec W2 (f2 x)) b2) (vecScale c (onesVec V))

/-- Integer-scaled centered left inverse of unembedding matrix `W : Mat V d`:
    `L * W = s * I_d` and `L * 1_V = 0_d` (annihilating logit-shift gauge freedom). -/
def ScaledCenteredLeftInverse {d V : Nat} (s : Int) (L : Mat d V) (W : Mat V d) : Prop :=
  matMul L W = matScale s (eye d) ∧ matVec L (onesVec V) = zeroVec d

/-- **Headline (`centered_logit_shift_affine_factorization`):**
    For arbitrary vocabulary size `V : Nat`, latent dimensions `d1 d2 : Nat`, and input domain `α`,
    if `L1` is an `s`-scaled centered left inverse of `W1` (`L1 W1 = s I` and `L1 1_V = 0`) and
    `(W1, b1, f1)` matches `(W2, b2, f2)` in log-softmax up to input-dependent shift `c(x)`, then
    `s * f1(x)` factors as the exact affine map `(L1 * W2) f2(x) + L1 (b2 - b1)` independently of `c(x)`. -/
theorem centered_logit_shift_affine_factorization
    {α : Type} {V d1 d2 : Nat}
    (s : Int) (L1 : Mat d1 V) (W1 : Mat V d1) (b1 : Vec V) (f1 : α → Vec d1)
    (W2 : Mat V d2) (b2 : Vec V) (f2 : α → Vec d2)
    (hInv : ScaledCenteredLeftInverse s L1 W1)
    (hLog : LogSoftmaxEqUpToShift W1 b1 f1 W2 b2 f2) :
    ∀ x : α,
      vecScale s (f1 x) =
        vecAdd (matVec (matMul L1 W2) (f2 x)) (matVec L1 (vecSub b2 b1)) := by
  intro x
  rcases hInv with ⟨hLW, hCenter⟩
  rcases hLog x with ⟨c, hc⟩
  have hShift :
      matVec W1 (f1 x) =
        vecAdd (vecAdd (matVec W2 (f2 x)) (vecSub b2 b1)) (vecScale c (onesVec V)) := by
    funext j
    have hcj :
        (vecAdd (matVec W1 (f1 x)) b1) j =
          (vecAdd (vecAdd (matVec W2 (f2 x)) b2) (vecScale c (onesVec V))) j :=
      congrFun hc j
    dsimp only [vecAdd, vecSub, vecScale] at hcj ⊢
    omega
  have hApply :
      matVec L1 (matVec W1 (f1 x)) =
        matVec L1 (vecAdd (vecAdd (matVec W2 (f2 x)) (vecSub b2 b1)) (vecScale c (onesVec V))) :=
    congrArg (matVec L1) hShift
  have hLhs : matVec L1 (matVec W1 (f1 x)) = vecScale s (f1 x) := by
    rw [← matVec_matMul, hLW, matScale_matVec, matVec_eye]
  have hRhs :
      matVec L1 (vecAdd (vecAdd (matVec W2 (f2 x)) (vecSub b2 b1)) (vecScale c (onesVec V))) =
        vecAdd (matVec (matMul L1 W2) (f2 x)) (matVec L1 (vecSub b2 b1)) := by
    rw [matVec_add, matVec_add, ← matVec_matMul, matVec_scale, hCenter, vecScale_zero_vec,
        vecAdd_zero]
  rw [← hLhs, hApply, hRhs]

/-! ## Concrete `V = 3, d = 2` Witnesses & Uncentered Gauge Failure -/

private theorem vec2_ext {u v : Vec 2}
    (h0 : u ⟨0, by decide⟩ = v ⟨0, by decide⟩)
    (h1 : u ⟨1, by decide⟩ = v ⟨1, by decide⟩) : u = v := by
  funext ⟨k, hk⟩
  match k with
  | 0 => exact h0
  | 1 => exact h1
  | _ + 2 => exfalso; omega

private theorem vec3_ext {u v : Vec 3}
    (h0 : u ⟨0, by decide⟩ = v ⟨0, by decide⟩)
    (h1 : u ⟨1, by decide⟩ = v ⟨1, by decide⟩)
    (h2 : u ⟨2, by decide⟩ = v ⟨2, by decide⟩) : u = v := by
  funext ⟨k, hk⟩
  match k with
  | 0 => exact h0
  | 1 => exact h1
  | 2 => exact h2
  | _ + 3 => exfalso; omega

private theorem mat2_ext {A B : Mat 2 2}
    (h00 : A ⟨0, by decide⟩ ⟨0, by decide⟩ = B ⟨0, by decide⟩ ⟨0, by decide⟩)
    (h01 : A ⟨0, by decide⟩ ⟨1, by decide⟩ = B ⟨0, by decide⟩ ⟨1, by decide⟩)
    (h10 : A ⟨1, by decide⟩ ⟨0, by decide⟩ = B ⟨1, by decide⟩ ⟨0, by decide⟩)
    (h11 : A ⟨1, by decide⟩ ⟨1, by decide⟩ = B ⟨1, by decide⟩ ⟨1, by decide⟩) : A = B := by
  funext ⟨i, hi⟩
  match i with
  | 0 => exact vec2_ext h00 h01
  | 1 => exact vec2_ext h10 h11
  | _ + 2 => exfalso; omega

/-- Unembedding `W1 : Mat 3 2` with columns `e_0, e_1` in `ℤ^3`. -/
def uncenteredW1 : Mat 3 2 := fun i j =>
  if i.val == 0 then (if j.val == 0 then 1 else 0)
  else if i.val == 1 then (if j.val == 1 then 1 else 0)
  else 0

/-- Second full-rank unembedding `W2 : Mat 3 2` with rows `[1, 1], [0, 1], [0, 1]`. -/
def uncenteredW2 : Mat 3 2 := fun i j =>
  if i.val == 0 then 1
  else (if j.val == 1 then 1 else 0)

/-- Centered left inverse `[[1, 0, -1], [0, 1, -1]]` annihilating `onesVec 3`. -/
def centeredL1Witness : Mat 2 3 := fun i j =>
  if i.val == 0 then (if j.val == 0 then 1 else if j.val == 1 then 0 else -1)
  else (if j.val == 0 then 0 else if j.val == 1 then 1 else -1)

/-- Naive uncentered left inverse `[[1, 0, 0], [0, 1, 0]]`: satisfies `L1 * W1 = I_2`
    but fails centering (`L1 * 1_3 = [1, 1] ≠ [0, 0]`). -/
def uncenteredL1 : Mat 2 3 := fun i j =>
  if i.val == 0 then (if j.val == 0 then 1 else 0)
  else (if j.val == 1 then 1 else 0)

def uncenteredB1 : Vec 3 := zeroVec 3
def uncenteredB2 : Vec 3 := zeroVec 3

/-- Encoder 1 outputs `[1, 0]` on both `false` and `true`. -/
def uncenteredF1 : Bool → Vec 2
  | false => fun i => if i.val == 0 then 1 else 0
  | true  => fun i => if i.val == 0 then 1 else 0

/-- Encoder 2 outputs `[1, 0]` on `false` (logit shift `c = 0`) and `[1, 1]` on `true`
    (producing logits `[2, 1, 1] = [1, 0, 0] + 1 * [1, 1, 1]`, i.e. shift `c = -1`). -/
def uncenteredF2 : Bool → Vec 2
  | false => fun i => if i.val == 0 then 1 else 0
  | true  => fun _ => 1

/-- Non-vacuity witness: `ScaledCenteredLeftInverse` is constructively realized at `V = 3, d = 2`
    with nonzero scale `s = 1`. -/
theorem centered_left_inverse_nonvacuous_v3_d2 :
    ScaledCenteredLeftInverse 1 centeredL1Witness uncenteredW1 := by
  refine ⟨?_, ?_⟩
  · exact mat2_ext rfl rfl rfl rfl
  · exact vec2_ext rfl rfl

/-- **Negative Headline (`uncentered_logit_shift_breaks_naive_identifiability`):**
    At `V = 3, d = 2, s = 1`, `uncenteredL1` is a genuine left inverse of `uncenteredW1`
    (`matMul uncenteredL1 uncenteredW1 = matScale 1 (eye 2)`), and `(uncenteredW1, uncenteredB1, uncenteredF1)`
    agrees with `(uncenteredW2, uncenteredB2, uncenteredF2)` under `LogSoftmaxEqUpToShift` with
    input-varying shift (`c(false) = 0`, `c(true) = -1`), yet because
    `matVec uncenteredL1 (onesVec 3) ≠ zeroVec 2`, the linear recovery identity fails. -/
theorem uncentered_logit_shift_breaks_naive_identifiability :
    matMul uncenteredL1 uncenteredW1 = matScale 1 (eye 2) ∧
    matVec uncenteredL1 (onesVec 3) ≠ zeroVec 2 ∧
    LogSoftmaxEqUpToShift uncenteredW1 uncenteredB1 uncenteredF1
      uncenteredW2 uncenteredB2 uncenteredF2 ∧
    ¬ (∀ x : Bool,
        vecScale 1 (uncenteredF1 x) =
          vecAdd (matVec (matMul uncenteredL1 uncenteredW2) (uncenteredF2 x))
            (matVec uncenteredL1 (vecSub uncenteredB2 uncenteredB1))) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact mat2_ext rfl rfl rfl rfl
  · intro hZero
    have h0 : (matVec uncenteredL1 (onesVec 3)) ⟨0, by decide⟩ =
        (zeroVec 2) ⟨0, by decide⟩ :=
      congrFun hZero ⟨0, by decide⟩
    revert h0
    decide
  · intro x
    cases x with
    | false =>
      refine ⟨0, ?_⟩
      exact vec3_ext rfl rfl rfl
    | true =>
      refine ⟨-1, ?_⟩
      exact vec3_ext rfl rfl rfl
  · intro hAll
    have hTrue0 :
        (vecScale 1 (uncenteredF1 true)) ⟨0, by decide⟩ =
          (vecAdd (matVec (matMul uncenteredL1 uncenteredW2) (uncenteredF2 true))
            (matVec uncenteredL1 (vecSub uncenteredB2 uncenteredB1))) ⟨0, by decide⟩ :=
      congrFun (hAll true) ⟨0, by decide⟩
    revert hTrue0
    decide

end Platonic.SoftmaxIdentifiability
