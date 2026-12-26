import Platonic.Types
import Platonic.LinAlg
import Platonic.Bisimulation

/-!
# Horizon-Uniform Contractive Rollout Bounds (`Platonic.SphericalBisim`)

Proves rollout drift bounds that do not depend on the horizon `t`, under a contraction
hypothesis on the canonical transition `T_c : Vec k → Vec k` and an assumed one-step defect
bound at every state, using `Init` only with zero `Classical.choice`:

* `scaledContractive_strict_forces_constant`: over `Vec k = Fin k → Int`, the exact hypothesis
  `q · ‖T_c u - T_c v‖₁ ≤ p · ‖u - v‖₁` with `0 ≤ p < q` forces `T_c` to be constant
  (`T_c u = T_c v`).
* `contractive_neuralese_uniform_horizon_bound`: under that exact hypothesis,
  `(q - p) · ‖proj(T₁^[t](z₀)) - T_c^[t](proj z₀)‖₁ ≤ q · δ` for all `t : Nat`. By the previous
  item this theorem applies only to constant `T_c`.
* `dampedClampStep_quantized_contractive` & `contractive_quantized_uniform_horizon_bound`:
  the integer map `dampedClampStep B p q u_i = ⌊(p · clamp_B(u_i)) / q⌋` satisfies the weaker
  hypothesis with rounding slack, `QuantizedScaledContractive p q (k · (q - 1))` (and exact
  `ScaledContractive 1 1` at `p = q = 1`), and under the weaker hypothesis
  `(q - p) · drift(t) ≤ q · δ + ρ` for all `t : Nat`.
-/

namespace Platonic.SphericalBisim

open Platonic
open Platonic.LinAlg
open Platonic.Bisimulation

/-- Exact integer-scaled `p / q` `ℓ₁`-contraction (`q · ‖T_c u - T_c v‖₁ ≤ p · ‖u - v‖₁`). -/
def ScaledContractive {k : Nat} (p q : Int) (Tc : Vec k → Vec k) : Prop :=
  ∀ u v : Vec k, q * l1Norm (vecSub (Tc u) (Tc v)) ≤ p * l1Norm (vecSub u v)

/-- Integer-scaled `p / q` `ℓ₁`-contraction with discrete lattice rounding slack `ρ ≥ 0`
    (`q · ‖T_c u - T_c v‖₁ ≤ p · ‖u - v‖₁ + ρ`). -/
def QuantizedScaledContractive {k : Nat} (p q rho : Int) (Tc : Vec k → Vec k) : Prop :=
  ∀ u v : Vec k, q * l1Norm (vecSub (Tc u) (Tc v)) ≤ p * l1Norm (vecSub u v) + rho

private def clampCore (B x : Int) : Int :=
  if x < -B then -B else if B < x then B else x

/-- Symmetric integer box clamp onto `[-B, B]`. Matching on `x` forces call-by-value WHNF
    reduction in the kernel so multi-step `iterate` rollouts reduce in `O(t)` steps. -/
def intClamp (B x : Int) : Int :=
  match x with
  | Int.ofNat n => clampCore B (Int.ofNat n)
  | Int.negSucc n => clampCore B (Int.negSucc n)

/-- Constructive normalized clamping/damping step `u_i ↦ ⌊(p · clamp_B(u_i)) / q⌋` on `Vec k`. -/
def dampedClampStep {k : Nat} (B p q : Int) (u : Vec k) : Vec k :=
  fun i => (p * intClamp B (u i)) / q

private theorem intClamp_eq_ite (B x : Int) :
    intClamp B x = if x < -B then -B else if B < x then B else x := by
  cases x <;> rfl

private theorem intAbs_nonneg_local (x : Int) : 0 ≤ intAbs x := by
  unfold Platonic.intAbs Platonic.Bisimulation.intAbs
  (repeat split) <;> omega

private theorem intAbs_sub_self_local (x : Int) : intAbs (x - x) = 0 := by
  have h : x - x = 0 := by omega
  rw [h]
  rfl

private theorem intAbs_eq_zero_iff (x : Int) : intAbs x = 0 ↔ x = 0 := by
  unfold Platonic.intAbs Platonic.Bisimulation.intAbs
  refine ⟨?_, ?_⟩
  · (repeat split) <;> omega
  · intro h
    subst h
    decide

private theorem intAbs_sub_triangle_local (a b c : Int) :
    intAbs (a - c) ≤ intAbs (a - b) + intAbs (b - c) := by
  unfold Platonic.intAbs Platonic.Bisimulation.intAbs
  (repeat split) <;> omega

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

private theorem finSum_const_local (d : Nat) (c : Int) :
    finSum d (fun _ => c) = (d : Int) * c := by
  induction d with
  | zero =>
    unfold finSum
    omega
  | succ n ih =>
    simp only [finSum]
    rw [ih]
    have hcast : ((n + 1 : Nat) : Int) = (n : Int) + 1 := rfl
    rw [hcast, Int.add_mul, Int.one_mul]
    omega

private theorem finSum_eq_zero_of_nonneg_local {d : Nat} (f : Fin d → Int)
    (hf : ∀ i, 0 ≤ f i) (hsum : finSum d f = 0) : ∀ i, f i = 0 := by
  induction d with
  | zero =>
    intro i
    exact absurd i.isLt (Nat.not_lt_zero i.val)
  | succ n ih =>
    unfold finSum at hsum
    have _ : 0 ≤ f ⟨0, Nat.zero_lt_succ n⟩ := hf ⟨0, Nat.zero_lt_succ n⟩
    have _ : 0 ≤ finSum n (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) := by
      have hzero : finSum n (fun _ => (0 : Int)) = 0 := by
        rw [finSum_const_local, Int.mul_zero]
      rw [← hzero]
      exact finSum_le_local (fun _ => 0)
        (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
        (fun i => hf ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
    have h0 : f ⟨0, Nat.zero_lt_succ n⟩ = 0 := by omega
    have htail : finSum n (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) = 0 := by omega
    intro ⟨idx, isLt⟩
    cases idx with
    | zero => exact h0
    | succ j =>
      exact ih (fun r => f ⟨r.val + 1, Nat.succ_lt_succ r.isLt⟩)
        (fun r => hf ⟨r.val + 1, Nat.succ_lt_succ r.isLt⟩) htail
        ⟨j, Nat.lt_of_succ_lt_succ isLt⟩

private theorem l1Norm_vecSub_self_local {d : Nat} (u : Vec d) : l1Norm (vecSub u u) = 0 := by
  unfold Platonic.l1Norm Platonic.Bisimulation.l1Norm vecSub
  induction d with
  | zero => rfl
  | succ n ih =>
    simp only [finSum]
    have h0 : Platonic.Bisimulation.intAbs (u ⟨0, Nat.zero_lt_succ n⟩ - u ⟨0, Nat.zero_lt_succ n⟩) = 0 :=
      intAbs_sub_self_local (u ⟨0, Nat.zero_lt_succ n⟩)
    rw [h0, ih (fun i => u ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)]
    rfl

private theorem l1Norm_triangle_local {d : Nat} (u v w : Vec d) :
    l1Norm (vecSub u w) ≤ l1Norm (vecSub u v) + l1Norm (vecSub v w) := by
  unfold Platonic.l1Norm Platonic.Bisimulation.l1Norm vecSub
  rw [← finSum_add]
  exact finSum_le_local
    (fun i => intAbs (u i - w i))
    (fun i => intAbs (u i - v i) + intAbs (v i - w i))
    (fun i => intAbs_sub_triangle_local (u i) (v i) (w i))

private theorem eq_of_l1Norm_vecSub_eq_zero {d : Nat} {u v : Vec d}
    (h : l1Norm (vecSub u v) = 0) : u = v := by
  unfold Platonic.l1Norm Platonic.Bisimulation.l1Norm vecSub at h
  have hcoord : ∀ i : Fin d, intAbs (u i - v i) = 0 :=
    finSum_eq_zero_of_nonneg_local
      (fun i => intAbs (u i - v i))
      (fun i => intAbs_nonneg_local (u i - v i))
      h
  funext i
  have hsub : u i - v i = 0 := (intAbs_eq_zero_iff (u i - v i)).mp (hcoord i)
  omega

private theorem intClamp_lip (B x y : Int) (hB : 0 ≤ B) :
    intAbs (intClamp B x - intClamp B y) ≤ intAbs (x - y) := by
  rw [intClamp_eq_ite B x, intClamp_eq_ite B y]
  unfold Platonic.intAbs Platonic.Bisimulation.intAbs
  (repeat split) <;> omega

private theorem ediv_scaled_lip_with_slack (p q a b : Int) (hp : 0 ≤ p) (hq : 0 < q) :
    q * intAbs ((p * a) / q - (p * b) / q) ≤ p * intAbs (a - b) + (q - 1) := by
  have hq_ne : q ≠ 0 := by omega
  have hx_div : q * ((p * a) / q) + (p * a) % q = p * a := Int.mul_ediv_add_emod (p * a) q
  have hy_div : q * ((p * b) / q) + (p * b) % q = p * b := Int.mul_ediv_add_emod (p * b) q
  have hx_nn : 0 ≤ (p * a) % q := Int.emod_nonneg (p * a) hq_ne
  have hy_nn : 0 ≤ (p * b) % q := Int.emod_nonneg (p * b) hq_ne
  have hx_lt : (p * a) % q < q := Int.emod_lt_of_pos (p * a) hq
  have hy_lt : (p * b) % q < q := Int.emod_lt_of_pos (p * b) hq
  have hab_bds : a - b ≤ intAbs (a - b) ∧ b - a ≤ intAbs (a - b) := by
    unfold Platonic.intAbs Platonic.Bisimulation.intAbs
    refine ⟨?_, ?_⟩
    · (repeat split) <;> omega
    · (repeat split) <;> omega
  rcases hab_bds with ⟨hab_le, hba_le⟩
  have hp_ab : p * (a - b) ≤ p * intAbs (a - b) := mul_le_mul_nonneg_left hp hab_le
  have hp_ba : p * (b - a) ≤ p * intAbs (a - b) := mul_le_mul_nonneg_left hp hba_le
  rw [Int.mul_sub] at hp_ab hp_ba
  if hdir : 0 ≤ (p * a) / q - (p * b) / q then
    have hlhs : intAbs ((p * a) / q - (p * b) / q) = (p * a) / q - (p * b) / q := by
      unfold Platonic.intAbs Platonic.Bisimulation.intAbs
      split
      · rfl
      · next hneg => exact absurd hdir hneg
    rw [hlhs, Int.mul_sub]
    omega
  else
    have hlhs : intAbs ((p * a) / q - (p * b) / q) = (p * b) / q - (p * a) / q := by
      unfold Platonic.intAbs Platonic.Bisimulation.intAbs
      split
      · next hpos => exact absurd hpos hdir
      · omega
    rw [hlhs, Int.mul_sub]
    omega

/-- **Headline (`contractive_quantized_uniform_horizon_bound`):**
    Hypotheses: `0 ≤ delta`, `0 ≤ rho`, `0 ≤ p < q`; at every state `z` the one-step defect
    `l1Norm (vecSub (proj (T1 z)) (Tc (proj z)))` is at most `delta` (`hStep`); and `Tc`
    satisfies `QuantizedScaledContractive p q rho` (`hContr`). Conclusion: for every `t : Nat`
    and `z0`, `(q - p) · ‖proj(T₁^[t](z₀)) - T_c^[t](proj z₀)‖₁ ≤ q · δ + ρ`.
    `hContr` is proved for `dampedClampStep` in `dampedClampStep_quantized_contractive`. `hStep`
    is an assumption. In this library the theorem is applied only inside the proof of
    `contractive_neuralese_uniform_horizon_bound`. -/
theorem contractive_quantized_uniform_horizon_bound {d k : Nat}
    (proj : Vec d → Vec k) (T1 : Vec d → Vec d) (Tc : Vec k → Vec k)
    (delta p q rho : Int)
    (hDelta : 0 ≤ delta)
    (hRho : 0 ≤ rho)
    (hp : 0 ≤ p)
    (hpq : p < q)
    (hStep : ∀ z : Vec d, l1Norm (vecSub (proj (T1 z)) (Tc (proj z))) ≤ delta)
    (hContr : QuantizedScaledContractive p q rho Tc) :
    ∀ (t : Nat) (z0 : Vec d),
      (q - p) * l1Norm (vecSub (proj (iterate T1 t z0)) (iterate Tc t (proj z0))) ≤
        q * delta + rho := by
  have hq_pos : 0 < q := by omega
  have hq_nn : 0 ≤ q := by omega
  have hqp_nn : 0 ≤ q - p := by omega
  intro t
  induction t with
  | zero =>
    intro z0
    change (q - p) * l1Norm (vecSub (proj z0) (proj z0)) ≤ q * delta + rho
    rw [l1Norm_vecSub_self_local, Int.mul_zero]
    have _ : 0 ≤ q * delta := Int.mul_nonneg hq_nn hDelta
    omega
  | succ n ih =>
    intro z0
    change
      (q - p) *
          l1Norm (vecSub (proj (T1 (iterate T1 n z0))) (Tc (iterate Tc n (proj z0)))) ≤
        q * delta + rho
    have htri :
        l1Norm (vecSub (proj (T1 (iterate T1 n z0))) (Tc (iterate Tc n (proj z0)))) ≤
          l1Norm (vecSub (proj (T1 (iterate T1 n z0))) (Tc (proj (iterate T1 n z0)))) +
          l1Norm (vecSub (Tc (proj (iterate T1 n z0))) (Tc (iterate Tc n (proj z0)))) :=
      l1Norm_triangle_local
        (proj (T1 (iterate T1 n z0)))
        (Tc (proj (iterate T1 n z0)))
        (Tc (iterate Tc n (proj z0)))
    have h1 :
        l1Norm (vecSub (proj (T1 (iterate T1 n z0))) (Tc (iterate Tc n (proj z0)))) ≤
          delta + l1Norm (vecSub (Tc (proj (iterate T1 n z0))) (Tc (iterate Tc n (proj z0)))) :=
      Int.le_trans htri (Int.add_le_add_right (hStep (iterate T1 n z0)) _)
    have hq_en1 :
        q * l1Norm (vecSub (proj (T1 (iterate T1 n z0))) (Tc (iterate Tc n (proj z0)))) ≤
          q * (delta +
            l1Norm (vecSub (Tc (proj (iterate T1 n z0))) (Tc (iterate Tc n (proj z0))))) :=
      mul_le_mul_nonneg_left hq_nn h1
    rw [Int.mul_add] at hq_en1
    have hcontr_n :
        q * l1Norm (vecSub (Tc (proj (iterate T1 n z0))) (Tc (iterate Tc n (proj z0)))) ≤
          p * l1Norm (vecSub (proj (iterate T1 n z0)) (iterate Tc n (proj z0))) + rho :=
      hContr (proj (iterate T1 n z0)) (iterate Tc n (proj z0))
    have hq_step :
        q * l1Norm (vecSub (proj (T1 (iterate T1 n z0))) (Tc (iterate Tc n (proj z0)))) ≤
          (q * delta + rho) +
            p * l1Norm (vecSub (proj (iterate T1 n z0)) (iterate Tc n (proj z0))) := by
      omega
    have hqp_mul :
        (q - p) *
            (q * l1Norm (vecSub (proj (T1 (iterate T1 n z0))) (Tc (iterate Tc n (proj z0))))) ≤
          (q - p) *
            ((q * delta + rho) +
              p * l1Norm (vecSub (proj (iterate T1 n z0)) (iterate Tc n (proj z0)))) :=
      mul_le_mul_nonneg_left hqp_nn hq_step
    rw [Int.mul_add] at hqp_mul
    have hcomm_p :
        (q - p) * (p * l1Norm (vecSub (proj (iterate T1 n z0)) (iterate Tc n (proj z0)))) =
          p * ((q - p) * l1Norm (vecSub (proj (iterate T1 n z0)) (iterate Tc n (proj z0)))) := by
      rw [← Int.mul_assoc (q - p) p _, Int.mul_comm (q - p) p, Int.mul_assoc p (q - p) _]
    rw [hcomm_p] at hqp_mul
    have hp_ih :
        p * ((q - p) * l1Norm (vecSub (proj (iterate T1 n z0)) (iterate Tc n (proj z0)))) ≤
          p * (q * delta + rho) :=
      mul_le_mul_nonneg_left hp (ih z0)
    have hcomb :
        (q - p) *
            (q * l1Norm (vecSub (proj (T1 (iterate T1 n z0))) (Tc (iterate Tc n (proj z0))))) ≤
          (q - p) * (q * delta + rho) + p * (q * delta + rho) :=
      Int.le_trans hqp_mul (Int.add_le_add_left hp_ih _)
    have hsum_q :
        (q - p) * (q * delta + rho) + p * (q * delta + rho) =
          q * (q * delta + rho) := by
      rw [← Int.add_mul]
      have hqp_add : (q - p) + p = q := by omega
      rw [hqp_add]
    have hlhs_q :
        (q - p) *
            (q * l1Norm (vecSub (proj (T1 (iterate T1 n z0))) (Tc (iterate Tc n (proj z0))))) =
          q *
            ((q - p) *
              l1Norm (vecSub (proj (T1 (iterate T1 n z0))) (Tc (iterate Tc n (proj z0))))) := by
      rw [← Int.mul_assoc (q - p) q _, Int.mul_comm (q - p) q, Int.mul_assoc q (q - p) _]
    rw [hsum_q, hlhs_q] at hcomb
    have hprod_nn :
        0 ≤ q *
          ((q * delta + rho) -
            (q - p) *
              l1Norm (vecSub (proj (T1 (iterate T1 n z0))) (Tc (iterate Tc n (proj z0))))) := by
      rw [Int.mul_sub]
      omega
    have _ :
        0 ≤ (q * delta + rho) -
          (q - p) *
            l1Norm (vecSub (proj (T1 (iterate T1 n z0))) (Tc (iterate Tc n (proj z0)))) :=
      nonneg_of_pos_mul_nonneg hq_pos hprod_nn
    omega

/-- **Headline (`contractive_neuralese_uniform_horizon_bound`):**
    This theorem applies only to constant `Tc`. By `scaledContractive_strict_forces_constant`,
    over `Vec k = Fin k → Int` the hypothesis `ScaledContractive p q Tc` with `0 ≤ p < q`
    forces `Tc u = Tc v` for all `u`, `v`.
    Statement: if `0 ≤ delta`, `0 ≤ p < q`, the one-step defect is at most `delta` at every
    state (`hStep`), and `ScaledContractive p q Tc` holds, then for all `t : Nat` and
    `z₀ : Vec d`, `(q - p) · ‖proj(T₁^[t](z₀)) - T_c^[t](proj z₀)‖₁ ≤ q · δ`.
    For a non-constant integer map see the companion theorem with rounding slack,
    `contractive_quantized_uniform_horizon_bound`. -/
theorem contractive_neuralese_uniform_horizon_bound {d k : Nat}
    (proj : Vec d → Vec k) (T1 : Vec d → Vec d) (Tc : Vec k → Vec k)
    (delta p q : Int)
    (hDelta : 0 ≤ delta)
    (hp : 0 ≤ p)
    (hpq : p < q)
    (hStep : ∀ z : Vec d, l1Norm (vecSub (proj (T1 z)) (Tc (proj z))) ≤ delta)
    (hContr : ScaledContractive p q Tc) :
    ∀ (t : Nat) (z0 : Vec d),
      (q - p) * l1Norm (vecSub (proj (iterate T1 t z0)) (iterate Tc t (proj z0))) ≤
        q * delta := by
  intro t z0
  have hQ : QuantizedScaledContractive p q 0 Tc := by
    intro u v
    rw [Int.add_zero]
    exact hContr u v
  have hBound :=
    contractive_quantized_uniform_horizon_bound proj T1 Tc delta p q 0
      hDelta (by decide) hp hpq hStep hQ t z0
  rw [Int.add_zero] at hBound
  exact hBound

/-- Constructive damped box-clamping step `dampedClampStep B p q` (`B ≥ 0, 0 ≤ p, q > 0`)
    satisfies `QuantizedScaledContractive p q (k · (q - 1))`. -/
theorem dampedClampStep_quantized_contractive {k : Nat}
    (B p q : Int) (hB : 0 ≤ B) (hp : 0 ≤ p) (hq : 0 < q) :
    QuantizedScaledContractive p q ((k : Int) * (q - 1)) (dampedClampStep (k := k) B p q) := by
  intro u v
  unfold dampedClampStep Platonic.l1Norm Platonic.Bisimulation.l1Norm vecSub
  rw [← finSum_scale k q,
      ← finSum_scale k p,
      ← finSum_const_local k (q - 1),
      ← finSum_add]
  apply finSum_le_local
  intro i
  have hed := ediv_scaled_lip_with_slack p q (intClamp B (u i)) (intClamp B (v i)) hp hq
  have hcl := intClamp_lip B (u i) (v i) hB
  have hpmul : p * intAbs (intClamp B (u i) - intClamp B (v i)) ≤ p * intAbs (u i - v i) :=
    mul_le_mul_nonneg_left hp hcl
  exact Int.le_trans hed (Int.add_le_add_right hpmul (q - 1))

/-- At unit scale `p = 1, q = 1` (pure `[-B, B]` box clamping), lattice rounding slack vanishes
    and `dampedClampStep B 1 1` satisfies exact `ScaledContractive 1 1`. -/
theorem dampedClampStep_unit_contractive {k : Nat} (B : Int) (hB : 0 ≤ B) :
    ScaledContractive 1 1 (dampedClampStep (k := k) B 1 1) := by
  intro u v
  have hQ := dampedClampStep_quantized_contractive (k := k) B 1 1 hB (by decide) (by decide) u v
  have hzero : (k : Int) * ((1 : Int) - 1) = 0 := Int.mul_zero (k : Int)
  rw [hzero, Int.add_zero] at hQ
  exact hQ

private def consVec {n : Nat} (head : Int) (tail : Vec n) : Vec (n + 1) :=
  fun i =>
    if h : i.val = 0 then head
    else tail ⟨i.val - 1, by omega⟩

private theorem consVec_zero {n : Nat} (head : Int) (tail : Vec n) :
    consVec head tail ⟨0, Nat.zero_lt_succ n⟩ = head := rfl

private theorem consVec_succ {n : Nat} (head : Int) (tail : Vec n) (r : Fin n) :
    consVec head tail ⟨r.val + 1, Nat.succ_lt_succ r.isLt⟩ = tail r := by
  unfold consVec
  split
  · next h => exact absurd h (Nat.succ_ne_zero r.val)
  · rfl

private theorem l1Norm_vecSub_left_cons {n : Nat} (a : Int) (wTail : Vec n) (v : Vec (n + 1)) :
    l1Norm (vecSub (consVec a wTail) v) =
      intAbs (a - v ⟨0, Nat.zero_lt_succ n⟩) +
      l1Norm (vecSub wTail (fun r => v ⟨r.val + 1, Nat.succ_lt_succ r.isLt⟩)) := by
  unfold Platonic.l1Norm Platonic.Bisimulation.l1Norm vecSub
  simp only [finSum, consVec_zero]
  have htail :
      finSum n (fun r =>
        intAbs (consVec a wTail ⟨r.val + 1, Nat.succ_lt_succ r.isLt⟩ -
          v ⟨r.val + 1, Nat.succ_lt_succ r.isLt⟩)) =
      finSum n (fun r => intAbs (wTail r - v ⟨r.val + 1, Nat.succ_lt_succ r.isLt⟩)) := by
    apply finSum_congr
    intro r
    rw [consVec_succ]
  rw [htail]

private theorem l1Norm_vecSub_right_cons {n : Nat} (u : Vec (n + 1)) (a : Int) (wTail : Vec n) :
    l1Norm (vecSub u (consVec a wTail)) =
      intAbs (u ⟨0, Nat.zero_lt_succ n⟩ - a) +
      l1Norm (vecSub (fun r => u ⟨r.val + 1, Nat.succ_lt_succ r.isLt⟩) wTail) := by
  unfold Platonic.l1Norm Platonic.Bisimulation.l1Norm vecSub
  simp only [finSum, consVec_zero]
  have htail :
      finSum n (fun r =>
        intAbs (u ⟨r.val + 1, Nat.succ_lt_succ r.isLt⟩ -
          consVec a wTail ⟨r.val + 1, Nat.succ_lt_succ r.isLt⟩)) =
      finSum n (fun r => intAbs (u ⟨r.val + 1, Nat.succ_lt_succ r.isLt⟩ - wTail r)) := by
    apply finSum_congr
    intro r
    rw [consVec_succ]
  rw [htail]

private theorem l1Norm_vecSub_succ {n : Nat} (u v : Vec (n + 1)) :
    l1Norm (vecSub u v) =
      intAbs (u ⟨0, Nat.zero_lt_succ n⟩ - v ⟨0, Nat.zero_lt_succ n⟩) +
      l1Norm (vecSub (fun r => u ⟨r.val + 1, Nat.succ_lt_succ r.isLt⟩)
                     (fun r => v ⟨r.val + 1, Nat.succ_lt_succ r.isLt⟩)) := by
  unfold Platonic.l1Norm Platonic.Bisimulation.l1Norm vecSub
  simp only [finSum]

private def stepFirstDiff : {k : Nat} → Vec k → Vec k → Vec k
  | 0, u, _ => u
  | n + 1, u, v =>
      let i0 : Fin (n + 1) := ⟨0, Nat.zero_lt_succ n⟩
      let uTail : Vec n := fun r => u ⟨r.val + 1, Nat.succ_lt_succ r.isLt⟩
      let vTail : Vec n := fun r => v ⟨r.val + 1, Nat.succ_lt_succ r.isLt⟩
      if u i0 == v i0 then
        consVec (u i0) (stepFirstDiff uTail vTail)
      else
        let next0 := if v i0 < u i0 then u i0 - 1 else u i0 + 1
        consVec next0 uTail

private theorem stepFirstDiff_progress :
    ∀ {k : Nat} (u v : Vec k),
      l1Norm (vecSub u (stepFirstDiff u v)) ≤ 1 ∧
      (0 < l1Norm (vecSub u v) →
        l1Norm (vecSub (stepFirstDiff u v) v) ≤ l1Norm (vecSub u v) - 1) := by
  intro k
  induction k with
  | zero =>
    intro u v
    refine ⟨?_, ?_⟩
    · unfold Platonic.l1Norm Platonic.Bisimulation.l1Norm finSum
      omega
    · intro hpos
      unfold Platonic.l1Norm Platonic.Bisimulation.l1Norm finSum at hpos
      omega
  | succ n ih =>
    intro u v
    let i0 : Fin (n + 1) := ⟨0, Nat.zero_lt_succ n⟩
    let uTail : Vec n := fun r => u ⟨r.val + 1, Nat.succ_lt_succ r.isLt⟩
    let vTail : Vec n := fun r => v ⟨r.val + 1, Nat.succ_lt_succ r.isLt⟩
    simp only [stepFirstDiff]
    split
    · next heq =>
      have hu0v0 : u i0 = v i0 := beq_iff_eq.mp heq
      rcases ih uTail vTail with ⟨hstep_tail, hdec_tail⟩
      have h0_self : intAbs (u i0 - u i0) = 0 := intAbs_sub_self_local (u i0)
      have h0_uv : intAbs (u i0 - v i0) = 0 := by
        rw [hu0v0]
        exact intAbs_sub_self_local (v i0)
      refine ⟨?_, ?_⟩
      · rw [l1Norm_vecSub_right_cons, h0_self, Int.zero_add]
        exact hstep_tail
      · intro hpos
        rw [l1Norm_vecSub_succ, h0_uv, Int.zero_add] at hpos
        rw [l1Norm_vecSub_left_cons, l1Norm_vecSub_succ, h0_uv, Int.zero_add, Int.zero_add]
        exact hdec_tail hpos
    · next heq =>
      have hne : u i0 ≠ v i0 := fun h => heq (beq_iff_eq.mpr h)
      have hstep0 : intAbs (u i0 - (if v i0 < u i0 then u i0 - 1 else u i0 + 1)) = 1 := by
        unfold Platonic.intAbs Platonic.Bisimulation.intAbs
        (repeat split) <;> omega
      have hdec0 :
          intAbs ((if v i0 < u i0 then u i0 - 1 else u i0 + 1) - v i0) =
            intAbs (u i0 - v i0) - 1 := by
        unfold Platonic.intAbs Platonic.Bisimulation.intAbs
        (repeat split) <;> omega
      refine ⟨?_, ?_⟩
      · rw [l1Norm_vecSub_right_cons, hstep0, l1Norm_vecSub_self_local]
        decide
      · intro _
        rw [l1Norm_vecSub_left_cons, l1Norm_vecSub_succ, hdec0]
        dsimp only [i0]
        omega

private theorem scaledContractive_unit_step {k : Nat} (p q : Int) (Tc : Vec k → Vec k)
    (hp : 0 ≤ p) (hpq : p < q) (hContr : ScaledContractive p q Tc)
    {u v : Vec k} (h1 : l1Norm (vecSub u v) ≤ 1) :
    Tc u = Tc v := by
  have hq_nn : 0 ≤ q := by omega
  have hD_nn : 0 ≤ l1Norm (vecSub (Tc u) (Tc v)) := l1Norm_nonneg (vecSub (Tc u) (Tc v))
  have hmul : q * l1Norm (vecSub (Tc u) (Tc v)) ≤ p * l1Norm (vecSub u v) := hContr u v
  have hp1 : p * l1Norm (vecSub u v) ≤ p * 1 := mul_le_mul_nonneg_left hp h1
  rw [Int.mul_one] at hp1
  have _ : q * l1Norm (vecSub (Tc u) (Tc v)) < q := by omega
  if hpos : 1 ≤ l1Norm (vecSub (Tc u) (Tc v)) then
    have hstep : 0 ≤ l1Norm (vecSub (Tc u) (Tc v)) - 1 := by omega
    have hprod : 0 ≤ q * (l1Norm (vecSub (Tc u) (Tc v)) - 1) := Int.mul_nonneg hq_nn hstep
    rw [Int.mul_sub, Int.mul_one] at hprod
    exact absurd hprod (by omega)
  else
    have hzero : l1Norm (vecSub (Tc u) (Tc v)) = 0 := by omega
    exact eq_of_l1Norm_vecSub_eq_zero hzero

private theorem scaledContractive_dist_ind {k : Nat} (p q : Int) (Tc : Vec k → Vec k)
    (hp : 0 ≤ p) (hpq : p < q) (hContr : ScaledContractive p q Tc) :
    ∀ (m : Nat) (u v : Vec k), l1Norm (vecSub u v) ≤ (m : Int) → Tc u = Tc v := by
  intro m
  induction m with
  | zero =>
    intro u v hm
    exact scaledContractive_unit_step p q Tc hp hpq hContr (by omega)
  | succ r ih =>
    intro u v hm
    if hle1 : l1Norm (vecSub u v) ≤ 1 then
      exact scaledContractive_unit_step p q Tc hp hpq hContr hle1
    else
      have hpos : 0 < l1Norm (vecSub u v) := by omega
      rcases stepFirstDiff_progress u v with ⟨hstep1, hdec⟩
      have h1 : Tc u = Tc (stepFirstDiff u v) :=
        scaledContractive_unit_step p q Tc hp hpq hContr hstep1
      have hrem_le : l1Norm (vecSub (stepFirstDiff u v) v) ≤ (r : Int) := by
        have _ := hdec hpos
        have hcast : ((r + 1 : Nat) : Int) = (r : Int) + 1 := rfl
        rw [hcast] at hm
        omega
      have h2 : Tc (stepFirstDiff u v) = Tc v :=
        ih (stepFirstDiff u v) v hrem_le
      exact Eq.trans h1 h2

/-- **Discrete Lattice Obstruction (`scaledContractive_strict_forces_constant`):**
    Over `Vec k = Fin k → Int`, `ScaledContractive p q Tc` with `0 ≤ p < q` forces `Tc u = Tc v`
    across every unit lattice step, and hence for all `u`, `v`: `Tc` is constant. This is why
    the non-constant map `dampedClampStep` is treated with the rounding slack `k · (q - 1)` of
    `QuantizedScaledContractive` and `contractive_quantized_uniform_horizon_bound`. -/
theorem scaledContractive_strict_forces_constant {k : Nat}
    (p q : Int) (Tc : Vec k → Vec k)
    (hp : 0 ≤ p) (hpq : p < q) (hContr : ScaledContractive p q Tc)
    (u v : Vec k) :
    Tc u = Tc v := by
  have hnn : 0 ≤ l1Norm (vecSub u v) := l1Norm_nonneg (vecSub u v)
  have hcast : ((l1Norm (vecSub u v)).toNat : Int) = l1Norm (vecSub u v) :=
    Int.toNat_of_nonneg hnn
  apply scaledContractive_dist_ind p q Tc hp hpq hContr (l1Norm (vecSub u v)).toNat u v
  rw [hcast]
  exact Int.le_refl _

/-- Closed `d = 3, k = 2, t = 20` example with a non-constant `Tc` (`B = 100, p = 1, q = 2`) and
    zero axioms (`[]`): the `20`-step drift equals `4`, which is at most `q · δ + ρ = 6` for
    `δ = 2, ρ = 2` and less than `2 * geomSum 1 20 = 40`. The example is evaluated directly; it
    does not establish the hypothesis `hStep` of `contractive_quantized_uniform_horizon_bound`
    for these maps. -/
def rolloutWitnessProj (z : Vec 3) : Vec 2 :=
  fun i => if i.val == 0 then z ⟨0, by decide⟩ else z ⟨1, by decide⟩

def rolloutWitnessTc : Vec 2 → Vec 2 :=
  dampedClampStep 100 1 2

def rolloutWitnessT1 (z : Vec 3) : Vec 3 :=
  fun i =>
    if i.val == 0 then intClamp 100 (z ⟨0, by decide⟩) / 2 + 1
    else if i.val == 1 then intClamp 100 (z ⟨1, by decide⟩) / 2 + 1
    else intClamp 100 (z ⟨2, by decide⟩)

def rolloutWitnessZ0 : Vec 3 :=
  fun i => if i.val == 0 then 64 else if i.val == 1 then -64 else 0

theorem contractive_rollout_t20_witness :
    rolloutWitnessTc (rolloutWitnessProj rolloutWitnessZ0) ⟨0, by decide⟩ ≠
      rolloutWitnessTc (zeroVec 2) ⟨0, by decide⟩ ∧
    l1Norm (vecSub (rolloutWitnessProj (iterate rolloutWitnessT1 20 rolloutWitnessZ0))
      (iterate rolloutWitnessTc 20 (rolloutWitnessProj rolloutWitnessZ0))) = 4 ∧
    (2 - 1) * l1Norm (vecSub (rolloutWitnessProj (iterate rolloutWitnessT1 20 rolloutWitnessZ0))
      (iterate rolloutWitnessTc 20 (rolloutWitnessProj rolloutWitnessZ0))) ≤ 2 * 2 + 2 ∧
    l1Norm (vecSub (rolloutWitnessProj (iterate rolloutWitnessT1 20 rolloutWitnessZ0))
      (iterate rolloutWitnessTc 20 (rolloutWitnessProj rolloutWitnessZ0))) <
      2 * geomSum 1 20 := by
  decide

end Platonic.SphericalBisim

namespace Platonic
abbrev ScaledContractive {k : Nat} := @Platonic.SphericalBisim.ScaledContractive k
abbrev QuantizedScaledContractive {k : Nat} := @Platonic.SphericalBisim.QuantizedScaledContractive k
abbrev intClamp := Platonic.SphericalBisim.intClamp
abbrev dampedClampStep {k : Nat} := @Platonic.SphericalBisim.dampedClampStep k
end Platonic
