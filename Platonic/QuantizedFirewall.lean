import Platonic.Types
import Platonic.StiefelCert
import Platonic.NullSpaceStego
import Platonic.Bisimulation

/-!
# Quantized `Q Qᵀ` Concept-Subspace Firewall (`Platonic.QuantizedFirewall`)

Defines a three-way decision procedure `evaluateFirewall` on a target vector `z2` and proves
algebraic facts about its three steps, using `Init` only with zero `Classical.choice`. The
statements are invariance and soundness facts about the procedure. The file contains no model
of an adversary and no channel-capacity result.

1. **Residual test.** `evaluateFirewall` returns `RejectNullAnomaly` when
   `NullResidualSq s Q z2 ≤ epsNullSq` fails.
2. **Projection.** After that test only `projectSubspace Q z2 = Qᵀ z2` is used, and
   `projectSubspace Q (z + α v) = projectSubspace Q z` whenever `Qᵀ v = 0`
   (`projection_invariant_under_kernel_perturbation`; this is linearity). `NullResidualSq` is not
   invariant under the same perturbation (`NullSpaceStego.residualVec_add_null`), so the test
   in step 1 may come out differently for `z` and `z + α v`.
3. **Quantization.** The projected coordinates are divided by a step `q` (`quantizeVec q`). A
   perturbation that keeps every coordinate inside its cell leaves the code unchanged
   (`quantized_code_invariant_within_cell_margin`); a perturbation that crosses a cell
   boundary is not covered. `quantized_box_finite_codebook_bound` bounds the range of the
   code, `quantized_reconstruction_error_lt_step` bounds the rounding error, and
   `evaluateFirewall_sound` accounts for rounding by the slack `q · ‖h‖₁`.
-/

namespace Platonic.QuantizedFirewall

open Platonic
open Platonic.StiefelCert
open Platonic.NullSpaceStego
open Platonic.Bisimulation

private def vecToListAux : {k : Nat} → Vec k → List Int
  | 0, _ => []
  | n + 1, u =>
      u ⟨0, Nat.zero_lt_succ n⟩ ::
      vecToListAux (fun i => u ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)

instance instReprVec {k : Nat} : Repr (Vec k) where
  reprPrec u prec := reprPrec (vecToListAux u) prec

instance instDecidableEqVec {k : Nat} : DecidableEq (Vec k) :=
  match k with
  | 0 => fun _ _ =>
      isTrue (funext (fun i => absurd i.isLt (Nat.not_lt_zero i.val)))
  | n + 1 => fun u v =>
      if h0 : u ⟨0, Nat.zero_lt_succ n⟩ = v ⟨0, Nat.zero_lt_succ n⟩ then
        let uTail : Vec n := fun i => u ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩
        let vTail : Vec n := fun i => v ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩
        match @instDecidableEqVec n uTail vTail with
        | isTrue htail =>
          isTrue (funext (fun ⟨idx, isLt⟩ => by
            cases idx with
            | zero => exact h0
            | succ j => exact congrFun htail ⟨j, Nat.lt_of_succ_lt_succ isLt⟩))
        | isFalse hnetail =>
          isFalse (fun h => hnetail (congrArg (fun (f : Vec (n + 1)) (i : Fin n) =>
            f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) h))
      else
        isFalse (fun h => h0 (congrFun h ⟨0, Nat.zero_lt_succ n⟩))

/-- Projects an ambient latent state `z : Vec d` onto the `k`-dimensional shared concept subspace
    coordinates `Qᵀ z : Vec k`. -/
def projectSubspace {d k : Nat} (Q : Mat d k) (z : Vec d) : Vec k :=
  matVec (transpose Q) z

/-- Single-coordinate lattice quantizer `⌊x / q⌋` via Lean Euclidean division (`Int.ediv`). -/
def quantizeCoord (q x : Int) : Int :=
  x / q

/-- Coordinatewise Euclidean lattice quantizer on `Vec k`. -/
def quantizeVec {k : Nat} (q : Int) (u : Vec k) : Vec k :=
  fun i => quantizeCoord q (u i)

/-- Three-way certified decision of the quantized `Q Qᵀ` concept-subspace firewall. -/
inductive FirewallDecision (k : Nat) where
  | PassQuantized (code : Vec k)
  | AbstainMargin
  | RejectNullAnomaly
  deriving DecidableEq, Repr

/-- Evaluates the quantized `Q Qᵀ` firewall on target hidden state `z2 : Vec d2`: returns
    `RejectNullAnomaly` if `NullResidualSq s Q z2 ≤ epsNullSq` fails; otherwise projects and
    quantizes `u2 := Qᵀ z2` at step `q` and tests the halfspace margin after subtracting the
    rounding slack `q · ‖h‖₁`. It reads `z2` only. -/
def evaluateFirewall {d2 k : Nat}
    (Q : Mat d2 k) (h : Vec k)
    (s q tau epsAlignSq epsNullSq : Int)
    (z2 : Vec d2) : FirewallDecision k :=
  if ¬ (NullResidualSq s Q z2 ≤ epsNullSq) then
    FirewallDecision.RejectNullAnomaly
  else
    let u2 := projectSubspace Q z2
    let code := quantizeVec q u2
    let mEff := dot h (vecScale q code) - q * l1Norm h - tau
    if 0 < q ∧ 0 ≤ mEff ∧ normSq h * epsAlignSq ≤ mEff * mEff then
      FirewallDecision.PassQuantized code
    else
      FirewallDecision.AbstainMargin

/-- Zero-axiom structural coordinatewise boolean equality on `Vec k` (avoids `funext` so closed
    `decide` bridge certificates depend on strictly zero axioms `[]`). -/
def vecEqBool {k : Nat} : Vec k → Vec k → Bool :=
  match k with
  | 0 => fun _ _ => true
  | n + 1 => fun u v =>
      decide (u ⟨0, Nat.zero_lt_succ n⟩ = v ⟨0, Nat.zero_lt_succ n⟩) &&
      @vecEqBool n
        (fun i => u ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
        (fun i => v ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
termination_by structural k

/-- Zero-axiom structural boolean equality on `FirewallDecision k` for closed `decide` witnesses. -/
def firewallDecisionEqBool {k : Nat} (d1 d2 : FirewallDecision k) : Bool :=
  match d1 with
  | .PassQuantized c1 =>
    match d2 with
    | .PassQuantized c2 => vecEqBool c1 c2
    | .AbstainMargin => false
    | .RejectNullAnomaly => false
  | .AbstainMargin =>
    match d2 with
    | .PassQuantized _ => false
    | .AbstainMargin => true
    | .RejectNullAnomaly => false
  | .RejectNullAnomaly =>
    match d2 with
    | .PassQuantized _ => false
    | .AbstainMargin => false
    | .RejectNullAnomaly => true

private theorem finSum_congr_local {d : Nat} {f g : Fin d → Int} (h : ∀ i, f i = g i) :
    finSum d f = finSum d g :=
  congrArg (finSum d) (funext h)

private theorem finSum_add_local {d : Nat} (f g : Fin d → Int) :
    finSum d (fun i => f i + g i) = finSum d f + finSum d g := by
  induction d with
  | zero => rfl
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
           (fun i => g ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)]
    omega

private theorem finSum_sub_local {d : Nat} (f g : Fin d → Int) :
    finSum d (fun i => f i - g i) = finSum d f - finSum d g := by
  induction d with
  | zero => rfl
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
           (fun i => g ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)]
    omega

private theorem finSum_mul_left_local {d : Nat} (c : Int) (f : Fin d → Int) :
    finSum d (fun i => c * f i) = c * finSum d f := by
  induction d with
  | zero =>
    unfold finSum
    exact (Int.mul_zero c).symm
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩), ← Int.mul_add]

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

private theorem dot_add_scale_right_local {d : Nat} (u z v : Vec d) (alpha : Int) :
    dot u (vecAdd z (vecScale alpha v)) = dot u z + alpha * dot u v := by
  unfold dot vecAdd vecScale
  have hpt : ∀ i : Fin d, u i * (z i + alpha * v i) = u i * z i + alpha * (u i * v i) := by
    intro i
    rw [Int.mul_add, ← Int.mul_assoc (u i) alpha (v i),
        Int.mul_comm (u i) alpha, Int.mul_assoc alpha (u i) (v i)]
  rw [finSum_congr_local hpt, finSum_add_local,
      finSum_mul_left_local alpha (fun i => u i * v i)]

private theorem dot_sub_right_local {d : Nat} (h x y : Vec d) :
    dot h (vecSub x y) = dot h x - dot h y := by
  unfold dot vecSub
  rw [finSum_congr_local (fun i => Int.mul_sub (h i) (x i) (y i)), finSum_sub_local]

private theorem mul_le_mul_nonneg_left {a b c : Int} (hc : 0 ≤ c) (hab : a ≤ b) :
    c * a ≤ c * b := by
  have hdiff : 0 ≤ b - a := by omega
  have hprod : 0 ≤ c * (b - a) := Int.mul_nonneg hc hdiff
  rw [Int.mul_sub] at hprod
  omega

private theorem mul_le_mul_nonneg_right {a b c : Int} (hab : a ≤ b) (hc : 0 ≤ c) :
    a * c ≤ b * c := by
  rw [Int.mul_comm a c, Int.mul_comm b c]
  exact mul_le_mul_nonneg_left hc hab

private theorem sq_mono_nonneg {a b : Int} (ha : 0 ≤ a) (hab : a ≤ b) :
    a * a ≤ b * b := by
  have hb : 0 ≤ b := by omega
  have h1 : a * a ≤ a * b := mul_le_mul_nonneg_left ha hab
  have h2 : a * b ≤ b * b := mul_le_mul_nonneg_right hab hb
  exact Int.le_trans h1 h2

private theorem ediv_rem_bounds {q x : Int} (hq : 0 < q) :
    0 ≤ x - q * (x / q) ∧ x - q * (x / q) < q := by
  have hq_ne : q ≠ 0 := by omega
  have hdiv : q * (x / q) + x % q = x := Int.mul_ediv_add_emod x q
  have hmod_nn : 0 ≤ x % q := Int.emod_nonneg x hq_ne
  have hmod_lt : x % q < q := Int.emod_lt_of_pos x hq
  refine ⟨?_, ?_⟩
  · have _ := hdiv
    have _ := hmod_nn
    omega
  · have _ := hdiv
    have _ := hmod_lt
    omega

private theorem ediv_eq_of_cell_bounds {q y c : Int} (hq : 0 < q)
    (hlo : q * c ≤ y) (hhi : y < q * (c + 1)) :
    y / q = c := by
  rcases ediv_rem_bounds (q := q) (x := y) hq with ⟨hrem_nn, hrem_lt⟩
  have _ : q * (y / q) ≤ y := by omega
  have _ : y < q * (y / q) + q := by omega
  have hqc1 : q * (c + 1) = q * c + q := by
    rw [Int.mul_add, Int.mul_one]
  rw [hqc1] at hhi
  if hgt : c < y / q then
    have hstep : 0 ≤ (y / q) - (c + 1) := by omega
    have hq_nn : 0 ≤ q := by omega
    have hprod : 0 ≤ q * ((y / q) - (c + 1)) := Int.mul_nonneg hq_nn hstep
    rw [Int.mul_sub, hqc1] at hprod
    exact absurd hprod (by omega)
  else if hlt : y / q < c then
    have hstep : 0 ≤ c - ((y / q) + 1) := by omega
    have hq_nn : 0 ≤ q := by omega
    have hprod : 0 ≤ q * (c - ((y / q) + 1)) := Int.mul_nonneg hq_nn hstep
    have hqk1 : q * ((y / q) + 1) = q * (y / q) + q := by
      rw [Int.mul_add, Int.mul_one]
    rw [Int.mul_sub, hqk1] at hprod
    exact absurd hprod (by omega)
  else
    omega

private theorem intAbs_nonneg_local (x : Int) : 0 ≤ intAbs x := by
  unfold Platonic.intAbs Platonic.Bisimulation.intAbs
  (repeat split) <;> omega

private theorem intAbs_bounds (x : Int) : -intAbs x ≤ x ∧ x ≤ intAbs x := by
  unfold Platonic.intAbs Platonic.Bisimulation.intAbs
  refine ⟨?_, ?_⟩
  · (repeat split) <;> omega
  · (repeat split) <;> omega

private theorem mul_le_mul_intAbs (a d q : Int) (hd : intAbs d ≤ q) :
    a * d ≤ q * intAbs a := by
  rcases intAbs_bounds d with ⟨hd_lo, hd_hi⟩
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

private theorem alignmentResidualSq_symm {d1 d2 k : Nat}
    (P : Mat d1 k) (Q : Mat d2 k) (z1 : Vec d1) (z2 : Vec d2) :
    AlignmentResidualSq Q P z2 z1 = AlignmentResidualSq P Q z1 z2 := by
  unfold Platonic.AlignmentResidualSq Platonic.StiefelCert.AlignmentResidualSq normSq dot vecSub
  apply finSum_congr_local
  intro i
  have hneg :
      matVec (transpose Q) z2 i - matVec (transpose P) z1 i =
        -(matVec (transpose P) z1 i - matVec (transpose Q) z2 i) := by
    omega
  rw [hneg, Int.neg_mul_neg]

/-- **Headline (`projection_invariant_under_kernel_perturbation`):**
    If `Qᵀ v = 0`, then for every integer `α`,
    `projectSubspace Q (z + α v) = projectSubspace Q z`. This is one line of linearity of `Qᵀ`.
    It is a statement about the projection only: it says nothing about an adversary or a
    channel, and `NullResidualSq` is not invariant under the same perturbation
    (`NullSpaceStego.residualVec_add_null`). -/
theorem projection_invariant_under_kernel_perturbation {d k : Nat}
    (Q : Mat d k) (z v : Vec d)
    (hNull : matVec (transpose Q) v = zeroVec k) :
    ∀ alpha : Int, projectSubspace Q (vecAdd z (vecScale alpha v)) = projectSubspace Q z := by
  intro alpha
  funext j
  show dot ((transpose Q) j) (vecAdd z (vecScale alpha v)) = dot ((transpose Q) j) z
  rw [dot_add_scale_right_local]
  have hvj : dot ((transpose Q) j) v = 0 := congrFun hNull j
  rw [hvj, Int.mul_zero, Int.add_zero]

/-- For any lattice step `q > 0` and integer coordinate `x`, the reconstruction residual
    `x - q · quantizeCoord q x` lies in `[0, q)` and satisfies `|q · quantizeCoord q x - x| < q`. -/
theorem quantized_reconstruction_error_lt_step (q x : Int) (hq : 0 < q) :
    0 ≤ x - q * quantizeCoord q x ∧
    x - q * quantizeCoord q x < q ∧
    intAbs (q * quantizeCoord q x - x) < q := by
  unfold quantizeCoord
  rcases ediv_rem_bounds (q := q) (x := x) hq with ⟨hnn, hlt⟩
  refine ⟨hnn, hlt, ?_⟩
  unfold Platonic.intAbs Platonic.Bisimulation.intAbs
  (repeat split) <;> omega

/-- **Headline (`quantized_code_invariant_within_cell_margin`):**
    Hypotheses: `q > 0`; every coordinate `u i` lies in the cell `cell i` with margin
    (`q · cell i + margin ≤ u i` and `u i + margin < q · (cell i + 1)`); and `|delta i| ≤ margin`
    for every `i`. Conclusion: `quantizeVec q (u + delta) = quantizeVec q u`.
    A perturbation larger than the margin, or a coordinate without that margin, is not covered:
    such a perturbation can move a coordinate into another cell and change the code. -/
theorem quantized_code_invariant_within_cell_margin {k : Nat}
    (q margin : Int) (u delta cell : Vec k)
    (hq : 0 < q)
    (hCell : ∀ i : Fin k, q * cell i + margin ≤ u i ∧ u i + margin < q * (cell i + 1))
    (hDelta : ∀ i : Fin k, intAbs (delta i) ≤ margin) :
    quantizeVec q (vecAdd u delta) = quantizeVec q u := by
  funext i
  unfold quantizeVec quantizeCoord vecAdd
  rcases hCell i with ⟨hlo, hhi⟩
  have hd_le : intAbs (delta i) ≤ margin := hDelta i
  rcases intAbs_bounds (delta i) with ⟨hd_lo, hd_hi⟩
  have _ : 0 ≤ intAbs (delta i) := intAbs_nonneg_local (delta i)
  have hu_eq : u i / q = cell i :=
    ediv_eq_of_cell_bounds hq (by omega) (by omega)
  have hud_eq : (u i + delta i) / q = cell i :=
    ediv_eq_of_cell_bounds hq (by omega) (by omega)
  rw [hud_eq, hu_eq]

/-- **Headline (`quantized_box_finite_codebook_bound`):**
    If `B > 0`, `q > 0` and every coordinate of `u : Vec k` lies in `[-B, B)`, then every
    coordinate of the code `quantizeVec q u` lies in the integer interval
    `[-⌊(B + q - 1) / q⌋, ⌊(B - 1) / q⌋]`. This is a range bound on the code; no count of codes
    and no capacity is derived in this theorem. -/
theorem quantized_box_finite_codebook_bound {k : Nat}
    (B q : Int) (u : Vec k)
    (hB : 0 < B)
    (hq : 0 < q)
    (hBox : ∀ i : Fin k, -B ≤ u i ∧ u i < B) :
    ∀ i : Fin k,
      -((B + q - 1) / q) ≤ quantizeCoord q (u i) ∧
      quantizeCoord q (u i) ≤ (B - 1) / q := by
  intro i
  unfold quantizeCoord
  rcases hBox i with ⟨hu_lo, hu_hi⟩
  rcases ediv_rem_bounds (q := q) (x := u i) hq with ⟨hrem_u_nn, hrem_u_lt⟩
  have hq_nn : 0 ≤ q := by omega
  refine ⟨?_, ?_⟩
  · rcases ediv_rem_bounds (q := q) (x := B + q - 1) hq with ⟨_, hrem_M_lt⟩
    if hlt : u i / q < -((B + q - 1) / q) then
      have hstep : 0 ≤ -(((B + q - 1) / q) + (u i / q) + 1) := by omega
      have hprod : 0 ≤ q * (-(((B + q - 1) / q) + (u i / q) + 1)) :=
        Int.mul_nonneg hq_nn hstep
      have hexp :
          q * (-(((B + q - 1) / q) + (u i / q) + 1)) =
            -(q * ((B + q - 1) / q) + q * (u i / q) + q) := by
        rw [Int.mul_neg, Int.mul_add, Int.mul_add, Int.mul_one]
      rw [hexp] at hprod
      have _ := hu_lo
      have _ := hB
      exact absurd hprod (by omega)
    else
      omega
  · rcases ediv_rem_bounds (q := q) (x := B - 1) hq with ⟨_, hrem_m_lt⟩
    if hgt : (B - 1) / q < u i / q then
      have hstep : 0 ≤ (u i / q) - (((B - 1) / q) + 1) := by omega
      have hprod : 0 ≤ q * ((u i / q) - (((B - 1) / q) + 1)) :=
        Int.mul_nonneg hq_nn hstep
      have hexp :
          q * ((u i / q) - (((B - 1) / q) + 1)) =
            q * (u i / q) - q * ((B - 1) / q) - q := by
        rw [Int.mul_sub, Int.mul_add, Int.mul_one]
        omega
      rw [hexp] at hprod
      have _ := hu_hi
      have _ := hrem_u_nn
      exact absurd hprod (by omega)
    else
      omega

/-- **Headline (`evaluateFirewall_sound`):**
    If `evaluateFirewall Q h s q tau epsAlignSq epsNullSq z2 = PassQuantized code` (the procedure
    reads `z2` only) and the pair residual bound `AlignmentResidualSq P Q z1 z2 ≤ epsAlignSq`
    holds (a hypothesis about both `z1` and `z2`), then `NullResidualSq s Q z2 ≤ epsNullSq` and
    `tau ≤ ⟨h, Pᵀ z1⟩`. The margin test inside `evaluateFirewall` subtracts the rounding slack
    `q · ‖h‖₁`. Nothing is concluded when the decision is `AbstainMargin` or
    `RejectNullAnomaly`. -/
theorem evaluateFirewall_sound {d1 d2 k : Nat}
    (P : Mat d1 k) (Q : Mat d2 k) (h : Vec k)
    (s q tau epsAlignSq epsNullSq : Int)
    (z1 : Vec d1) (z2 : Vec d2) (code : Vec k)
    (hEval : evaluateFirewall Q h s q tau epsAlignSq epsNullSq z2 =
      FirewallDecision.PassQuantized code)
    (hAlign : AlignmentResidualSq P Q z1 z2 ≤ epsAlignSq) :
    NullResidualSq s Q z2 ≤ epsNullSq ∧ tau ≤ dot h (matVec (transpose P) z1) := by
  unfold evaluateFirewall at hEval
  split at hEval
  · nomatch hEval
  · next hNotRej =>
    have hNull : NullResidualSq s Q z2 ≤ epsNullSq := by
      if h : NullResidualSq s Q z2 ≤ epsNullSq then
        exact h
      else
        exact absurd h hNotRej
    dsimp only at hEval
    split at hEval
    · next hGate =>
      rcases hGate with ⟨hq, hmEff_nn, hBudget⟩
      refine ⟨hNull, ?_⟩
      let u2 := projectSubspace Q z2
      let c0 := quantizeVec q u2
      let mEff := dot h (vecScale q c0) - q * l1Norm h - tau
      have hRoundPt : ∀ i : Fin k, h i * (q * c0 i - u2 i) ≤ q * intAbs (h i) := by
        intro i
        rcases quantized_reconstruction_error_lt_step q (u2 i) hq with ⟨_, _, habs_lt⟩
        exact mul_le_mul_intAbs (h i) (q * quantizeCoord q (u2 i) - u2 i) q (Int.le_of_lt habs_lt)
      have hRoundSum :
          dot h (vecSub (vecScale q c0) u2) ≤ q * l1Norm h := by
        unfold dot vecSub vecScale Platonic.l1Norm Platonic.Bisimulation.l1Norm
        rw [← finSum_mul_left_local q (fun i => intAbs (h i))]
        exact finSum_le_local
          (fun i => h i * (q * c0 i - u2 i))
          (fun i => q * intAbs (h i))
          hRoundPt
      rw [dot_sub_right_local] at hRoundSum
      have hmEff_le_m2 : mEff ≤ dot h u2 - tau := by
        change dot h (vecScale q c0) - q * l1Norm h - tau ≤ dot h u2 - tau
        omega
      have hm2_nn : 0 ≤ dot h u2 - tau := by
        have _ : 0 ≤ mEff := hmEff_nn
        omega
      have hSqMono : mEff * mEff ≤ (dot h u2 - tau) * (dot h u2 - tau) :=
        sq_mono_nonneg hmEff_nn hmEff_le_m2
      have hAlignSymm : AlignmentResidualSq Q P z2 z1 ≤ epsAlignSq := by
        rw [alignmentResidualSq_symm]
        exact hAlign
      have hNormMul :
          normSq h * AlignmentResidualSq Q P z2 z1 ≤ normSq h * epsAlignSq :=
        mul_le_mul_nonneg_left (normSq_nonneg h) hAlignSymm
      have hCertRev :
          normSq h * AlignmentResidualSq Q P z2 z1 ≤
            (dot h (matVec (transpose Q) z2) - tau) *
            (dot h (matVec (transpose Q) z2) - tau) :=
        Int.le_trans hNormMul (Int.le_trans hBudget hSqMono)
      exact transported_halfspace_safe Q P h tau z2 z1 hm2_nn hCertRev
    · nomatch hEval

/-- Equivalence between `vecEqBool` and propositional equality on `Vec k`. -/
theorem vecEqBool_eq_true_iff {k : Nat} (u v : Vec k) :
    vecEqBool u v = true ↔ u = v := by
  induction k with
  | zero =>
    refine ⟨?_, ?_⟩
    · intro _
      funext i
      exact absurd i.isLt (Nat.not_lt_zero i.val)
    · intro _
      rfl
  | succ n ih =>
    simp only [vecEqBool, Bool.and_eq_true, decide_eq_true_eq]
    refine ⟨?_, ?_⟩
    · intro h
      rcases h with ⟨h0, htail⟩
      have htail_eq :=
        (ih (fun i => u ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
            (fun i => v ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)).mp htail
      funext ⟨idx, isLt⟩
      cases idx with
      | zero => exact h0
      | succ j => exact congrFun htail_eq ⟨j, Nat.lt_of_succ_lt_succ isLt⟩
    · intro huv
      subst huv
      refine ⟨rfl, ?_⟩
      exact (ih (fun i => u ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
                (fun i => u ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)).mpr rfl

/-- Equivalence between `firewallDecisionEqBool` and propositional equality on `FirewallDecision k`. -/
theorem firewallDecisionEqBool_eq_true_iff {k : Nat} (d1 d2 : FirewallDecision k) :
    firewallDecisionEqBool d1 d2 = true ↔ d1 = d2 := by
  cases d1 <;> cases d2
  · simp only [firewallDecisionEqBool]
    refine ⟨?_, ?_⟩
    · intro h
      exact congrArg FirewallDecision.PassQuantized ((vecEqBool_eq_true_iff _ _).mp h)
    · intro h
      injection h with hc
      exact (vecEqBool_eq_true_iff _ _).mpr hc
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun _ => rfl), (fun _ => rfl)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun _ => rfl), (fun _ => rfl)⟩

/-- Closed `d₂ = 4, k = 2` example with zero axioms (`[]`) in which five target vectors produce
    the three outcomes `PassQuantized`, `AbstainMargin` and `RejectNullAnomaly`; one code
    coordinate is negative (`(-3) / 4 = -1`). Two of the passing vectors differ from the first,
    one by a small vector outside the span of `Q` and one by a small shift inside it, and all
    three produce the same code. -/
def fwWitnessQ : Mat 4 2 :=
  fun i j => if i.val == j.val then 1 else 0

def fwWitnessH : Vec 2 :=
  fun j => if j.val == 0 then 2 else 1

def fwExpectedCode : Vec 2 :=
  fun j => if j.val == 0 then 4 else -1

def fwZ2Clean : Vec 4 :=
  fun i => if i.val == 0 then 18 else if i.val == 1 then -3 else 0

def fwZ2LsbStego : Vec 4 :=
  fun i => if i.val == 0 then 18 else if i.val == 1 then -3 else if i.val == 2 then 2 else -2

def fwZ2SubQuantum : Vec 4 :=
  fun i => if i.val == 0 then 19 else if i.val == 1 then -2 else 0

def fwZ2Abstain : Vec 4 :=
  fun i => if i.val == 0 then 14 else if i.val == 1 then -3 else 0

def fwZ2Reject : Vec 4 :=
  fun i => if i.val == 0 then 18 else if i.val == 1 then -3 else if i.val == 2 then 3 else -4

theorem firewall_three_regime_witness :
    firewallDecisionEqBool
      (evaluateFirewall fwWitnessQ fwWitnessH 1 4 10 4 10 fwZ2Clean)
      (FirewallDecision.PassQuantized fwExpectedCode) = true ∧
    firewallDecisionEqBool
      (evaluateFirewall fwWitnessQ fwWitnessH 1 4 10 4 10 fwZ2LsbStego)
      (FirewallDecision.PassQuantized fwExpectedCode) = true ∧
    firewallDecisionEqBool
      (evaluateFirewall fwWitnessQ fwWitnessH 1 4 10 4 10 fwZ2SubQuantum)
      (FirewallDecision.PassQuantized fwExpectedCode) = true ∧
    firewallDecisionEqBool
      (evaluateFirewall fwWitnessQ fwWitnessH 1 4 10 4 10 fwZ2Abstain)
      FirewallDecision.AbstainMargin = true ∧
    firewallDecisionEqBool
      (evaluateFirewall fwWitnessQ fwWitnessH 1 4 10 4 10 fwZ2Reject)
      FirewallDecision.RejectNullAnomaly = true ∧
    0 < NullResidualSq 1 fwWitnessQ fwZ2LsbStego ∧
    NullResidualSq 1 fwWitnessQ fwZ2LsbStego ≤ 10 := by
  decide

end Platonic.QuantizedFirewall

namespace Platonic
abbrev projectSubspace {d k : Nat} := @Platonic.QuantizedFirewall.projectSubspace d k
abbrev quantizeCoord := Platonic.QuantizedFirewall.quantizeCoord
abbrev quantizeVec {k : Nat} := @Platonic.QuantizedFirewall.quantizeVec k
abbrev FirewallDecision := Platonic.QuantizedFirewall.FirewallDecision
abbrev evaluateFirewall {d2 k : Nat} := @Platonic.QuantizedFirewall.evaluateFirewall d2 k
abbrev vecEqBool {k : Nat} := @Platonic.QuantizedFirewall.vecEqBool k
abbrev firewallDecisionEqBool {k : Nat} := @Platonic.QuantizedFirewall.firewallDecisionEqBool k
end Platonic
