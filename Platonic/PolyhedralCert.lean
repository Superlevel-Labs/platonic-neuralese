import Platonic.Types
import Platonic.StiefelCert

/-!
# Single-Pass Polyhedral & Overcomplete SAE Cone Transport (`Platonic.PolyhedralCert`)

States and proves four conditional transport theorems: one halfspace
(`single_pass_halfspace_transport`), `m` halfspaces (`polyhedral_cone_transport_sound`), and a
lower bound or a zero for one coordinate of an integer ReLU encoder
(`sae_relu_active_feature_transport`, `sae_relu_dead_feature_suppression`), using `Init` only
with zero `Classical.choice`.

Each boolean check in this file reads the target activation `z₂ : Vec d₂` only. Each theorem
has a second hypothesis, the pair residual bound `AlignmentResidualSq P Q z1 z2 ≤ epsAlignSq`,
which involves the source activation `z₁ : Vec d₁` and which the check cannot establish. If
the check passes and the residual bound holds, the stated inequality on `Pᵀ z₁` follows. The
dimensions `d₁`, `d₂` may differ; exact Stiefel orthogonality and square roots are not used.
-/

namespace Platonic.PolyhedralCert

open Platonic
open Platonic.StiefelCert

/-- Structural boolean universal quantifier over `Fin m` using short-circuiting `&&` so closed
    `decide` certificates reduce purely computationally without pulling in `propext`. -/
def finAll : (m : Nat) → (Fin m → Bool) → Bool
  | 0, _ => true
  | m + 1, f =>
    f ⟨0, Nat.zero_lt_succ m⟩ &&
      finAll m (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)

/-- Exact integer rectified linear activation `max(0, x)`. -/
def intRelu (x : Int) : Int := if 0 ≤ x then x else 0

/-- Multi-facet polyhedral safety predicate `H u ≥ τ` (`∀ r : Fin m, τ_r ≤ (H u)_r`)
    in the `k`-dimensional shared concept subspace. -/
def PolyhedralSafe {m k : Nat} (H : Mat m k) (tau : Vec m) (u : Vec k) : Prop :=
  ∀ r : Fin m, tau r ≤ (matVec H u) r

/-- Executable halfspace check. It reads the target activation `z₂ : Vec d₂` and the number
    `epsAlignSq`; it does not read `z₁`. -/
def singlePassHalfspaceCert {d2 k : Nat} (Q : Mat d2 k) (h : Vec k)
    (tau epsAlignSq : Int) (z2 : Vec d2) : Bool :=
  let m2 := dot h (matVec (transpose Q) z2) - tau
  decide (0 ≤ m2 ∧ normSq h * epsAlignSq ≤ m2 * m2)

/-- Executable `m`-facet polyhedral certificate evaluated solely on target activation `z₂ : Vec d₂`. -/
def polyhedralCert {d2 m k : Nat} (Q : Mat d2 k) (H : Mat m k) (tau : Vec m)
    (epsAlignSq : Int) (z2 : Vec d2) : Bool :=
  let u2 := matVec (transpose Q) z2
  finAll m (fun r =>
    let mr := dot (H r) u2 - tau r
    decide (0 ≤ mr ∧ normSq (H r) * epsAlignSq ≤ mr * mr))

/-- Overcomplete (`m`-feature) integer ReLU Sparse Autoencoder (SAE) encoder `ReLU(D u - bias)`
    operating on `k`-dimensional shared concept coordinates `u : Vec k`. -/
def saeEncode {m k : Nat} (D : Mat m k) (bias : Vec m) (u : Vec k) : Vec m :=
  fun r => intRelu ((matVec D u) r - bias r)

/-- Executable check for a lower bound `lb` on encoder coordinate `r`. It reads `z₂` only; the
    conclusion `lb ≤ saeEncode D bias (Pᵀ z₁) r` is `sae_relu_active_feature_transport`, which
    also assumes the pair residual bound. -/
def saeActiveFeatureCert {d2 m k : Nat} (Q : Mat d2 k) (D : Mat m k) (bias : Vec m)
    (r : Fin m) (lb epsAlignSq : Int) (z2 : Vec d2) : Bool :=
  let excess := dot (D r) (matVec (transpose Q) z2) - bias r - lb
  decide (0 ≤ lb ∧ 0 ≤ excess ∧ normSq (D r) * epsAlignSq ≤ excess * excess)

/-- Executable check that encoder coordinate `r` is zero. It reads `z₂` only; the conclusion
    `saeEncode D bias (Pᵀ z₁) r = 0` is `sae_relu_dead_feature_suppression`, which also assumes
    the pair residual bound. -/
def saeDeadFeatureCert {d2 m k : Nat} (Q : Mat d2 k) (D : Mat m k) (bias : Vec m)
    (r : Fin m) (epsAlignSq : Int) (z2 : Vec d2) : Bool :=
  let deficit := bias r - dot (D r) (matVec (transpose Q) z2)
  decide (0 ≤ deficit ∧ normSq (D r) * epsAlignSq ≤ deficit * deficit)

private theorem finSum_congr_local {d : Nat} {f g : Fin d → Int} (h : ∀ i, f i = g i) :
    finSum d f = finSum d g :=
  congrArg (finSum d) (funext h)

private theorem finSum_sub_local {d : Nat} (f g : Fin d → Int) :
    finSum d (fun i => f i - g i) = finSum d f - finSum d g := by
  induction d with
  | zero => rfl
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
           (fun i => g ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)]
    omega

private theorem dot_sub_right_local {d : Nat} (v x y : Vec d) :
    dot v (vecSub x y) = dot v x - dot v y := by
  unfold dot vecSub
  rw [finSum_congr_local (fun i => Int.mul_sub (v i) (x i) (y i)), finSum_sub_local]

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

/-- Elimination rule for `finAll`: if `finAll m f = true`, every index `r : Fin m` satisfies `f r = true`. -/
theorem finAll_elim :
    ∀ {m : Nat} {f : Fin m → Bool}, finAll m f = true → ∀ r : Fin m, f r = true
  | 0, _, _, r => absurd r.isLt (Nat.not_lt_zero r.val)
  | m + 1, f, hall, ⟨0, _⟩ => by
    dsimp only [finAll] at hall
    cases h0 : f ⟨0, Nat.zero_lt_succ m⟩ with
    | false =>
      rw [h0] at hall
      exact Bool.noConfusion hall
    | true =>
      rfl
  | m + 1, f, hall, ⟨k + 1, hlt⟩ => by
    dsimp only [finAll] at hall
    have htail : finAll m (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) = true := by
      cases h0 : f ⟨0, Nat.zero_lt_succ m⟩ with
      | false =>
        rw [h0] at hall
        exact Bool.noConfusion hall
      | true =>
        rw [h0] at hall
        exact hall
    exact finAll_elim htail ⟨k, Nat.lt_of_succ_lt_succ hlt⟩

/-- Introduction rule for `finAll`: if `f r = true` for all `r : Fin m`, then `finAll m f = true`. -/
theorem finAll_intro :
    ∀ {m : Nat} {f : Fin m → Bool}, (∀ r : Fin m, f r = true) → finAll m f = true
  | 0, _, _ => rfl
  | m + 1, f, hf => by
    dsimp only [finAll]
    rw [hf ⟨0, Nat.zero_lt_succ m⟩]
    rw [finAll_intro (fun i => hf ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)]
    rfl

/-- Constructive boolean characterization of `finAll m f = true`. -/
theorem finAll_eq_true_iff {m : Nat} (f : Fin m → Bool) :
    finAll m f = true ↔ ∀ r : Fin m, f r = true := by
  constructor
  · exact finAll_elim
  · exact finAll_intro

/-- `intRelu x` is non-negative for every integer `x`. -/
theorem intRelu_nonneg (x : Int) : 0 ≤ intRelu x := by
  unfold intRelu
  if h : 0 ≤ x then
    simp only [h, ↓reduceIte]
  else
    simp only [h, ↓reduceIte]
    exact Int.le_refl 0

/-- `intRelu x = x` whenever `0 ≤ x`. -/
theorem intRelu_of_nonneg {x : Int} (hx : 0 ≤ x) : intRelu x = x := by
  unfold intRelu
  simp only [hx, ↓reduceIte]

/-- `intRelu x = 0` whenever `x ≤ 0`. -/
theorem intRelu_of_nonpos {x : Int} (hx : x ≤ 0) : intRelu x = 0 := by
  unfold intRelu
  if h : 0 ≤ x then
    simp only [h, ↓reduceIte]
    omega
  else
    simp only [h, ↓reduceIte]

/-- Every coordinate of `saeEncode D bias u` lies in the non-negative orthant `0 ≤ saeEncode D bias u r`. -/
theorem saeEncode_nonneg {m k : Nat} (D : Mat m k) (bias : Vec m) (u : Vec k) (r : Fin m) :
    0 ≤ saeEncode D bias u r :=
  intRelu_nonneg ((matVec D u) r - bias r)

/-- Squared Euclidean distance `normSq (vecSub u v)` is symmetric in `(u, v)`. -/
theorem normSq_vecSub_comm {k : Nat} (u v : Vec k) :
    normSq (vecSub u v) = normSq (vecSub v u) := by
  unfold normSq dot vecSub
  apply finSum_congr_local
  intro i
  have hneg : v i - u i = -(u i - v i) := by omega
  rw [hneg, Int.neg_mul_neg]

/-- Shared-subspace squared alignment residual `AlignmentResidualSq P Q z1 z2` is symmetric
    between `(P, z1)` and `(Q, z2)`. -/
theorem alignmentResidualSq_symm {d1 d2 k : Nat}
    (P : Mat d1 k) (Q : Mat d2 k) (z1 : Vec d1) (z2 : Vec d2) :
    AlignmentResidualSq P Q z1 z2 = AlignmentResidualSq Q P z2 z1 :=
  normSq_vecSub_comm (matVec (transpose P) z1) (matVec (transpose Q) z2)

/-- Facetwise characterization of `polyhedralCert`: holds iff every facet passes `singlePassHalfspaceCert`. -/
theorem polyhedralCert_eq_true_iff {d2 m k : Nat}
    (Q : Mat d2 k) (H : Mat m k) (tau : Vec m) (epsAlignSq : Int) (z2 : Vec d2) :
    polyhedralCert Q H tau epsAlignSq z2 = true ↔
      ∀ r : Fin m, singlePassHalfspaceCert Q (H r) (tau r) epsAlignSq z2 = true := by
  unfold polyhedralCert singlePassHalfspaceCert
  exact finAll_eq_true_iff (fun r =>
    let mr := dot (H r) (matVec (transpose Q) z2) - tau r
    decide (0 ≤ mr ∧ normSq (H r) * epsAlignSq ≤ mr * mr))

/-- **Headline (`single_pass_halfspace_transport`):**
    If `singlePassHalfspaceCert Q h tau epsAlignSq z2 = true` (a check that reads `z₂` only) and
    the pair residual bound `AlignmentResidualSq P Q z1 z2 ≤ epsAlignSq` holds (a hypothesis
    about both `z₁` and `z₂`, which the check cannot establish), then
    `tau ≤ dot h (matVec (transpose P) z1)`. -/
theorem single_pass_halfspace_transport {d1 d2 k : Nat}
    (P : Mat d1 k) (Q : Mat d2 k) (h : Vec k)
    (tau epsAlignSq : Int)
    (z1 : Vec d1) (z2 : Vec d2)
    (hCert : singlePassHalfspaceCert Q h tau epsAlignSq z2 = true)
    (hAlign : AlignmentResidualSq P Q z1 z2 ≤ epsAlignSq) :
    tau ≤ dot h (matVec (transpose P) z1) := by
  unfold singlePassHalfspaceCert at hCert
  dsimp only at hCert
  have hdec :
      0 ≤ dot h (matVec (transpose Q) z2) - tau ∧
        normSq h * epsAlignSq ≤
          (dot h (matVec (transpose Q) z2) - tau) * (dot h (matVec (transpose Q) z2) - tau) :=
    of_decide_eq_true hCert
  rcases hdec with ⟨hm2_nonneg, hMargin⟩
  have hAlignSymm : AlignmentResidualSq Q P z2 z1 ≤ epsAlignSq := by
    rw [alignmentResidualSq_symm Q P z2 z1]
    exact hAlign
  have hmul : normSq h * AlignmentResidualSq Q P z2 z1 ≤ normSq h * epsAlignSq :=
    mul_le_mul_nonneg_left (normSq_nonneg h) hAlignSymm
  exact transported_halfspace_safe Q P h tau z2 z1 hm2_nonneg (Int.le_trans hmul hMargin)

/-- **Headline (`polyhedral_cone_transport_sound`):**
    If `polyhedralCert Q H tau epsAlignSq z2 = true` (a check that reads `z₂` only) and
    `AlignmentResidualSq P Q z1 z2 ≤ epsAlignSq` (a hypothesis about both `z₁` and `z₂`), then
    `PolyhedralSafe H tau (matVec (transpose P) z1)`, that is, all `m` inequalities
    `tau r ≤ (H (Pᵀ z₁)) r` hold. -/
theorem polyhedral_cone_transport_sound {d1 d2 m k : Nat}
    (P : Mat d1 k) (Q : Mat d2 k) (H : Mat m k) (tau : Vec m)
    (epsAlignSq : Int)
    (z1 : Vec d1) (z2 : Vec d2)
    (hCert : polyhedralCert Q H tau epsAlignSq z2 = true)
    (hAlign : AlignmentResidualSq P Q z1 z2 ≤ epsAlignSq) :
    PolyhedralSafe H tau (matVec (transpose P) z1) := by
  intro r
  unfold polyhedralCert at hCert
  dsimp only at hCert
  have hr : singlePassHalfspaceCert Q (H r) (tau r) epsAlignSq z2 = true :=
    finAll_elim hCert r
  exact single_pass_halfspace_transport P Q (H r) (tau r) epsAlignSq z1 z2 hr hAlign

/-- **Headline (`sae_relu_active_feature_transport`):**
    For any dictionary `D : Mat m k` (`m > k` allowed): if
    `saeActiveFeatureCert Q D bias r lb epsAlignSq z2 = true` (a check that reads `z₂` only) and
    `AlignmentResidualSq P Q z1 z2 ≤ epsAlignSq` (a hypothesis about both `z₁` and `z₂`), then
    `lb ≤ saeEncode D bias (matVec (transpose P) z1) r`. -/
theorem sae_relu_active_feature_transport {d1 d2 m k : Nat}
    (P : Mat d1 k) (Q : Mat d2 k) (D : Mat m k) (bias : Vec m) (r : Fin m)
    (lb epsAlignSq : Int)
    (z1 : Vec d1) (z2 : Vec d2)
    (hCert : saeActiveFeatureCert Q D bias r lb epsAlignSq z2 = true)
    (hAlign : AlignmentResidualSq P Q z1 z2 ≤ epsAlignSq) :
    lb ≤ saeEncode D bias (matVec (transpose P) z1) r := by
  unfold saeActiveFeatureCert at hCert
  dsimp only at hCert
  have hdec :
      0 ≤ lb ∧
        0 ≤ dot (D r) (matVec (transpose Q) z2) - bias r - lb ∧
        normSq (D r) * epsAlignSq ≤
          (dot (D r) (matVec (transpose Q) z2) - bias r - lb) *
            (dot (D r) (matVec (transpose Q) z2) - bias r - lb) :=
    of_decide_eq_true hCert
  rcases hdec with ⟨hlb_nonneg, hexcess_nonneg, hMargin⟩
  have hsub_eq :
      dot (D r) (matVec (transpose Q) z2) - (bias r + lb) =
        dot (D r) (matVec (transpose Q) z2) - bias r - lb := by
    omega
  have hm2_nonneg : 0 ≤ dot (D r) (matVec (transpose Q) z2) - (bias r + lb) := by
    rw [hsub_eq]
    exact hexcess_nonneg
  have hAlignSymm : AlignmentResidualSq Q P z2 z1 ≤ epsAlignSq := by
    rw [alignmentResidualSq_symm Q P z2 z1]
    exact hAlign
  have hmul : normSq (D r) * AlignmentResidualSq Q P z2 z1 ≤ normSq (D r) * epsAlignSq :=
    mul_le_mul_nonneg_left (normSq_nonneg (D r)) hAlignSymm
  have hMargin' :
      normSq (D r) * AlignmentResidualSq Q P z2 z1 ≤
        (dot (D r) (matVec (transpose Q) z2) - (bias r + lb)) *
          (dot (D r) (matVec (transpose Q) z2) - (bias r + lb)) := by
    rw [hsub_eq]
    exact Int.le_trans hmul hMargin
  have hTrans : bias r + lb ≤ dot (D r) (matVec (transpose P) z1) :=
    transported_halfspace_safe Q P (D r) (bias r + lb) z2 z1 hm2_nonneg hMargin'
  have hPre_lb : lb ≤ (matVec D (matVec (transpose P) z1)) r - bias r := by
    change lb ≤ dot (D r) (matVec (transpose P) z1) - bias r
    have _ := hTrans
    omega
  have hPre_nonneg : 0 ≤ (matVec D (matVec (transpose P) z1)) r - bias r :=
    Int.le_trans hlb_nonneg hPre_lb
  unfold saeEncode
  rw [intRelu_of_nonneg hPre_nonneg]
  exact hPre_lb

/-- **Headline (`sae_relu_dead_feature_suppression`):**
    For any dictionary `D : Mat m k` (`m > k` allowed): if
    `saeDeadFeatureCert Q D bias r epsAlignSq z2 = true` (a check that reads `z₂` only) and
    `AlignmentResidualSq P Q z1 z2 ≤ epsAlignSq` (a hypothesis about both `z₁` and `z₂`), then
    `saeEncode D bias (matVec (transpose P) z1) r = 0`. The statement concerns the one
    activation pair `(z1, z2)` in the hypotheses. -/
theorem sae_relu_dead_feature_suppression {d1 d2 m k : Nat}
    (P : Mat d1 k) (Q : Mat d2 k) (D : Mat m k) (bias : Vec m) (r : Fin m)
    (epsAlignSq : Int)
    (z1 : Vec d1) (z2 : Vec d2)
    (hCert : saeDeadFeatureCert Q D bias r epsAlignSq z2 = true)
    (hAlign : AlignmentResidualSq P Q z1 z2 ≤ epsAlignSq) :
    saeEncode D bias (matVec (transpose P) z1) r = 0 := by
  unfold saeDeadFeatureCert at hCert
  dsimp only at hCert
  have hdec :
      0 ≤ bias r - dot (D r) (matVec (transpose Q) z2) ∧
        normSq (D r) * epsAlignSq ≤
          (bias r - dot (D r) (matVec (transpose Q) z2)) *
            (bias r - dot (D r) (matVec (transpose Q) z2)) :=
    of_decide_eq_true hCert
  rcases hdec with ⟨hdef_nonneg, hMargin⟩
  have hcs :
      (dot (D r) (vecSub (matVec (transpose P) z1) (matVec (transpose Q) z2))) *
        (dot (D r) (vecSub (matVec (transpose P) z1) (matVec (transpose Q) z2))) ≤
        normSq (D r) * AlignmentResidualSq P Q z1 z2 :=
    cauchy_schwarz_int (D r) (vecSub (matVec (transpose P) z1) (matVec (transpose Q) z2))
  have hmul : normSq (D r) * AlignmentResidualSq P Q z1 z2 ≤ normSq (D r) * epsAlignSq :=
    mul_le_mul_nonneg_left (normSq_nonneg (D r)) hAlign
  have hsq :
      (dot (D r) (vecSub (matVec (transpose P) z1) (matVec (transpose Q) z2))) *
        (dot (D r) (vecSub (matVec (transpose P) z1) (matVec (transpose Q) z2))) ≤
        (bias r - dot (D r) (matVec (transpose Q) z2)) *
          (bias r - dot (D r) (matVec (transpose Q) z2)) :=
    Int.le_trans hcs (Int.le_trans hmul hMargin)
  have hle :
      dot (D r) (vecSub (matVec (transpose P) z1) (matVec (transpose Q) z2)) ≤
        bias r - dot (D r) (matVec (transpose Q) z2) :=
    int_le_of_sq_le_sq_local hdef_nonneg hsq
  rw [dot_sub_right_local] at hle
  have hPre_nonpos : (matVec D (matVec (transpose P) z1)) r - bias r ≤ 0 := by
    change dot (D r) (matVec (transpose P) z1) - bias r ≤ 0
    have _ := hle
    omega
  unfold saeEncode
  exact intRelu_of_nonpos hPre_nonpos

/-- Imperfect Stiefel source frame `P : Mat 3 2` (`d₁ = 3, k = 2`, `ScaledStiefelDefectSq 10 P = 201 > 0`). -/
def saeWitnessP : Mat 3 2 :=
  fun i j =>
    if i.val == 0 then (if j.val == 0 then 10 else 1)
    else if i.val == 1 then (if j.val == 1 then 10 else 0)
    else 0

/-- Imperfect Stiefel target frame `Q : Mat 4 2` (`d₂ = 4, k = 2`, `ScaledStiefelDefectSq 10 Q = 4 > 0`). -/
def saeWitnessQ : Mat 4 2 :=
  fun i j =>
    if i.val == 0 then (if j.val == 0 then 10 else 0)
    else if i.val == 1 then (if j.val == 1 then 10 else 0)
    else if i.val == 2 then 1
    else 0

/-- Overcomplete `m = 5 > k = 2` dictionary `D : Mat 5 2` with five pairwise non-collinear rows
    `(1, 0), (1, 1), (2, -1), (-1, -1), (-1, 2)` forming both an overcomplete SAE dictionary
    and a compact 5-facet pentagonal polytope in `ℤ²`. -/
def saeWitnessD : Mat 5 2 :=
  fun r j =>
    if r.val == 0 then (if j.val == 0 then 1 else 0)
    else if r.val == 1 then 1
    else if r.val == 2 then (if j.val == 0 then 2 else -1)
    else if r.val == 3 then -1
    else (if j.val == 0 then -1 else 2)

/-- SAE bias vector `bias : Vec 5` separating active features `{0, 1, 2}` from dead features `{3, 4}`. -/
def saeWitnessBias : Vec 5 :=
  fun r =>
    if r.val == 0 then 20
    else if r.val == 1 then 50
    else if r.val == 2 then 40
    else if r.val == 3 then -80
    else 40

/-- Compact 5-facet polyhedral threshold vector `τ : Vec 5` for `saeWitnessD`. -/
def saeWitnessPolyTau : Vec 5 :=
  fun r =>
    if r.val == 0 then 50
    else if r.val == 1 then 90
    else if r.val == 2 then 65
    else if r.val == 3 then -120
    else 5

/-- Source latent activation `z₁ : Vec 3` (`Pᵀ z₁ = (60, 46)`). -/
def saeWitnessZ1 : Vec 3 :=
  fun i => if i.val == 0 then 6 else if i.val == 1 then 4 else 3

/-- Target latent activation `z₂ : Vec 4` (`Qᵀ z₂ = (61, 41)`, `AlignmentResidualSq = 26 ≤ 30`). -/
def saeWitnessZ2 : Vec 4 :=
  fun i => if i.val == 0 then 6 else if i.val == 1 then 4 else if i.val == 2 then 1 else 5

/-- Closed zero-axiom (`[]`) `decide` example (`d₁ = 3, d₂ = 4, k = 2, m = 5 > k`): both frames
    have positive Stiefel defect, the pair residual is at most `30`, the 5-facet check and the
    five encoder-coordinate checks pass on `saeWitnessZ2`, and the corresponding facts hold for
    `Pᵀ z₁` (three lower bounds `30, 40, 25` and two zeros). -/
theorem sae_overcomplete_m5_k2_witness :
    0 < ScaledStiefelDefectSq 10 saeWitnessP ∧
    0 < ScaledStiefelDefectSq 10 saeWitnessQ ∧
    AlignmentResidualSq saeWitnessP saeWitnessQ saeWitnessZ1 saeWitnessZ2 ≤ 30 ∧
    polyhedralCert saeWitnessQ saeWitnessD saeWitnessPolyTau 30 saeWitnessZ2 = true ∧
    saeActiveFeatureCert saeWitnessQ saeWitnessD saeWitnessBias ⟨0, by decide⟩ 30 30 saeWitnessZ2 = true ∧
    saeActiveFeatureCert saeWitnessQ saeWitnessD saeWitnessBias ⟨1, by decide⟩ 40 30 saeWitnessZ2 = true ∧
    saeActiveFeatureCert saeWitnessQ saeWitnessD saeWitnessBias ⟨2, by decide⟩ 25 30 saeWitnessZ2 = true ∧
    saeDeadFeatureCert saeWitnessQ saeWitnessD saeWitnessBias ⟨3, by decide⟩ 30 saeWitnessZ2 = true ∧
    saeDeadFeatureCert saeWitnessQ saeWitnessD saeWitnessBias ⟨4, by decide⟩ 30 saeWitnessZ2 = true ∧
    30 ≤ saeEncode saeWitnessD saeWitnessBias (matVec (transpose saeWitnessP) saeWitnessZ1) ⟨0, by decide⟩ ∧
    40 ≤ saeEncode saeWitnessD saeWitnessBias (matVec (transpose saeWitnessP) saeWitnessZ1) ⟨1, by decide⟩ ∧
    25 ≤ saeEncode saeWitnessD saeWitnessBias (matVec (transpose saeWitnessP) saeWitnessZ1) ⟨2, by decide⟩ ∧
    saeEncode saeWitnessD saeWitnessBias (matVec (transpose saeWitnessP) saeWitnessZ1) ⟨3, by decide⟩ = 0 ∧
    saeEncode saeWitnessD saeWitnessBias (matVec (transpose saeWitnessP) saeWitnessZ1) ⟨4, by decide⟩ = 0 := by
  decide

end Platonic.PolyhedralCert

namespace Platonic
export Platonic.PolyhedralCert
  (finAll intRelu PolyhedralSafe singlePassHalfspaceCert polyhedralCert
   saeEncode saeActiveFeatureCert saeDeadFeatureCert)
end Platonic
