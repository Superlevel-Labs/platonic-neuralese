import Platonic.Types

/-!
# Multi-Step Rollout Drift Bound (`Platonic.Bisimulation`)

Defines an integer `ℓ₁` norm, `t`-fold iteration, and a finite geometric sum, and proves one
conditional drift bound by induction on `t` (`multistep_neuralese_bisimulation_bound`), using
`Init` only with zero `Classical.choice`.
-/

namespace Platonic.Bisimulation

open Platonic

/-- Constructive integer absolute value. -/
def intAbs (x : Int) : Int :=
  if 0 ≤ x then x else -x

/-- Exact integer `ℓ₁` norm on `Vec d`. -/
def l1Norm {d : Nat} (u : Vec d) : Int :=
  finSum d (fun i => intAbs (u i))

/-- `t`-fold functional iteration `f^[t](x)`. -/
def iterate {α : Type} (f : α → α) : Nat → α → α
  | 0, x => x
  | t + 1, x => f (iterate f t x)

/-- Finite geometric series `∑_{j=0}^{t-1} L^j` (`0` at `t = 0`, `1 + L · geomSum L t` at `t + 1`). -/
def geomSum (L : Int) : Nat → Int
  | 0 => 0
  | t + 1 => 1 + L * geomSum L t

private theorem intAbs_nonneg (x : Int) : 0 ≤ intAbs x := by
  unfold intAbs
  split <;> omega

private theorem intAbs_sub_self (x : Int) : intAbs (x - x) = 0 := by
  have h : x - x = 0 := by omega
  rw [h]
  rfl

private theorem intAbs_sub_triangle (a b c : Int) :
    intAbs (a - c) ≤ intAbs (a - b) + intAbs (b - c) := by
  unfold intAbs
  split <;> split <;> split <;> omega

private theorem finSum_le {d : Nat} (f g : Fin d → Int) (h : ∀ i, f i ≤ g i) :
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

private theorem finSum_add {d : Nat} (f g : Fin d → Int) :
    finSum d (fun i => f i + g i) = finSum d f + finSum d g := by
  induction d with
  | zero => rfl
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
           (fun i => g ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)]
    omega

private theorem l1Norm_vecSub_self {d : Nat} (u : Vec d) : l1Norm (vecSub u u) = 0 := by
  unfold l1Norm vecSub
  induction d with
  | zero => rfl
  | succ n ih =>
    simp only [finSum]
    rw [intAbs_sub_self (u ⟨0, Nat.zero_lt_succ n⟩)]
    rw [ih (fun i => u ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)]
    rfl

private theorem l1Norm_triangle {d : Nat} (u v w : Vec d) :
    l1Norm (vecSub u w) ≤ l1Norm (vecSub u v) + l1Norm (vecSub v w) := by
  unfold l1Norm vecSub
  rw [← finSum_add]
  exact finSum_le
    (fun i => intAbs (u i - w i))
    (fun i => intAbs (u i - v i) + intAbs (v i - w i))
    (fun i => intAbs_sub_triangle (u i) (v i) (w i))

private theorem geomSum_nonneg (L : Int) (hL : 0 ≤ L) (t : Nat) : 0 ≤ geomSum L t := by
  induction t with
  | zero =>
    unfold geomSum
    omega
  | succ n ih =>
    unfold geomSum
    have hprod : 0 ≤ L * geomSum L n := Int.mul_nonneg hL ih
    have _ := hprod
    omega

private theorem mul_le_mul_nonneg_left {a b c : Int} (hc : 0 ≤ c) (hab : a ≤ b) :
    c * a ≤ c * b := by
  have hdiff : 0 ≤ b - a := by omega
  have hprod : 0 ≤ c * (b - a) := Int.mul_nonneg hc hdiff
  rw [Int.mul_sub] at hprod
  omega

/-- Exact `ℓ₁` norm on `Vec d` is non-negative. -/
theorem l1Norm_nonneg {d : Nat} (u : Vec d) : 0 ≤ l1Norm u := by
  unfold l1Norm
  induction d with
  | zero =>
    unfold finSum
    omega
  | succ n ih =>
    unfold finSum
    have h0 : 0 ≤ intAbs (u ⟨0, Nat.zero_lt_succ n⟩) :=
      intAbs_nonneg (u ⟨0, Nat.zero_lt_succ n⟩)
    have htail : 0 ≤ finSum n (fun i => intAbs (u ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)) :=
      ih (fun i => u ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
    exact Int.add_nonneg h0 htail

/-- **Headline (`multistep_neuralese_bisimulation_bound`):**
    Hypotheses: `0 ≤ delta`, `0 ≤ L`; at every state `z` the one-step defect
    `l1Norm (vecSub (proj (T1 z)) (Tc (proj z)))` is at most `delta` (`hStep`); and `Tc` is
    `L`-Lipschitz in `ℓ₁` (`hLip`). Conclusion: for every `t` and `z0`, the `ℓ₁` distance between
    `proj (iterate T1 t z0)` and `iterate Tc t (proj z0)` is at most `delta * geomSum L t`.
    For `L ≥ 1` and `delta > 0` the right-hand side grows without bound in `t`. Both `hStep`
    and `hLip` are assumptions about the maps. This library does not derive `hStep` for any
    particular pair `T1`, `Tc`, and it applies the theorem nowhere.
    `bisimulation_bound_tight_witness` below evaluates one hand-built example directly. -/
theorem multistep_neuralese_bisimulation_bound {d k : Nat}
    (proj : Vec d → Vec k) (T1 : Vec d → Vec d) (Tc : Vec k → Vec k)
    (delta L : Int)
    (hDelta : 0 ≤ delta)
    (hL : 0 ≤ L)
    (hStep : ∀ z : Vec d, l1Norm (vecSub (proj (T1 z)) (Tc (proj z))) ≤ delta)
    (hLip : ∀ u v : Vec k, l1Norm (vecSub (Tc u) (Tc v)) ≤ L * l1Norm (vecSub u v)) :
    ∀ (t : Nat) (z0 : Vec d),
      l1Norm (vecSub (proj (iterate T1 t z0)) (iterate Tc t (proj z0))) ≤
        delta * geomSum L t := by
  intro t
  induction t with
  | zero =>
    intro z0
    unfold iterate
    rw [l1Norm_vecSub_self]
    exact Int.mul_nonneg hDelta (geomSum_nonneg L hL 0)
  | succ n ih =>
    intro z0
    unfold iterate geomSum
    have htri :
        l1Norm (vecSub (proj (T1 (iterate T1 n z0))) (Tc (iterate Tc n (proj z0)))) ≤
          l1Norm (vecSub (proj (T1 (iterate T1 n z0))) (Tc (proj (iterate T1 n z0)))) +
          l1Norm (vecSub (Tc (proj (iterate T1 n z0))) (Tc (iterate Tc n (proj z0)))) :=
      l1Norm_triangle
        (proj (T1 (iterate T1 n z0)))
        (Tc (proj (iterate T1 n z0)))
        (Tc (iterate Tc n (proj z0)))
    have h1 :
        l1Norm (vecSub (proj (T1 (iterate T1 n z0))) (Tc (proj (iterate T1 n z0)))) ≤ delta :=
      hStep (iterate T1 n z0)
    have h2 :
        l1Norm (vecSub (Tc (proj (iterate T1 n z0))) (Tc (iterate Tc n (proj z0)))) ≤
          L * l1Norm (vecSub (proj (iterate T1 n z0)) (iterate Tc n (proj z0))) :=
      hLip (proj (iterate T1 n z0)) (iterate Tc n (proj z0))
    have h3 :
        L * l1Norm (vecSub (proj (iterate T1 n z0)) (iterate Tc n (proj z0))) ≤
          L * (delta * geomSum L n) :=
      mul_le_mul_nonneg_left hL (ih z0)
    have h23 :
        l1Norm (vecSub (Tc (proj (iterate T1 n z0))) (Tc (iterate Tc n (proj z0)))) ≤
          L * (delta * geomSum L n) :=
      Int.le_trans h2 h3
    have hsum :
        l1Norm (vecSub (proj (T1 (iterate T1 n z0))) (Tc (iterate Tc n (proj z0)))) ≤
          delta + L * (delta * geomSum L n) :=
      Int.le_trans htri (Int.add_le_add h1 h23)
    have h4 : delta * (1 + L * geomSum L n) = delta + L * (delta * geomSum L n) := by
      rw [Int.mul_add, Int.mul_one, ← Int.mul_assoc delta L (geomSum L n),
          Int.mul_comm delta L, Int.mul_assoc L delta (geomSum L n)]
    rw [h4]
    exact hsum

/-- Hand-built `d = 3, k = 2` example (`δ = 2, L = 3, t = 2`) on which the drift equals the
    value `δ · (1 + L) = 8` of the bound in `multistep_neuralese_bisimulation_bound`. -/
def bisimWitnessProj (z : Vec 3) : Vec 2 :=
  fun i => if i.val == 0 then z ⟨0, by decide⟩ else z ⟨1, by decide⟩

def bisimWitnessT1 (z : Vec 3) : Vec 3 :=
  fun i =>
    if i.val == 0 then 3 * z ⟨0, by decide⟩ + 1
    else if i.val == 1 then 3 * z ⟨1, by decide⟩ + 1
    else z ⟨2, by decide⟩

def bisimWitnessTc (u : Vec 2) : Vec 2 :=
  fun i => 3 * u i

theorem bisimulation_bound_tight_witness :
    l1Norm (vecSub (bisimWitnessProj (iterate bisimWitnessT1 2 (zeroVec 3)))
      (iterate bisimWitnessTc 2 (bisimWitnessProj (zeroVec 3)))) =
      2 * geomSum 3 2 ∧
    2 * geomSum 3 2 = 8 := by
  decide

end Platonic.Bisimulation

namespace Platonic
abbrev intAbs := Platonic.Bisimulation.intAbs
abbrev l1Norm {d : Nat} := @Platonic.Bisimulation.l1Norm d
abbrev iterate {α : Type} := @Platonic.Bisimulation.iterate α
abbrev geomSum := Platonic.Bisimulation.geomSum
end Platonic
