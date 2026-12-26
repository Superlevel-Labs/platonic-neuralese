import Platonic.Types

/-!
# Constructive Integer Linear Algebra (`Platonic.LinAlg`)

Dimension-polymorphic linear algebra over `Vec d := Fin d → Int` and
`Mat m n := Fin m → Fin n → Int` using `Init` only, with zero `Classical.choice`.
-/

namespace Platonic

/-! ## Finite Sum (`finSum`) Linearity, Fubini Swap, & Kronecker Delta -/

theorem finSum_congr {d : Nat} {f g : Fin d → Int} (h : ∀ i, f i = g i) :
    finSum d f = finSum d g :=
  congrArg (finSum d) (funext h)

theorem finSum_zero (d : Nat) : finSum d (fun _ => 0) = 0 := by
  induction d with
  | zero => rfl
  | succ d ih =>
    unfold finSum
    rw [ih]
    rfl

theorem finSum_add (d : Nat) (f g : Fin d → Int) :
    finSum d (fun i => f i + g i) = finSum d f + finSum d g := by
  induction d with
  | zero => rfl
  | succ d ih =>
    dsimp only [finSum]
    rw [ih (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
           (fun i => g ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)]
    omega

theorem finSum_sub (d : Nat) (f g : Fin d → Int) :
    finSum d (fun i => f i - g i) = finSum d f - finSum d g := by
  induction d with
  | zero => rfl
  | succ d ih =>
    dsimp only [finSum]
    rw [ih (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
           (fun i => g ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)]
    omega

theorem finSum_scale (d : Nat) (c : Int) (f : Fin d → Int) :
    finSum d (fun i => c * f i) = c * finSum d f := by
  induction d with
  | zero =>
    unfold finSum
    exact (Int.mul_zero c).symm
  | succ d ih =>
    unfold finSum
    rw [ih (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩), ← Int.mul_add]

theorem finSum_mul_right (d : Nat) (f : Fin d → Int) (c : Int) :
    finSum d (fun i => f i * c) = finSum d f * c := by
  induction d with
  | zero =>
    unfold finSum
    exact (Int.zero_mul c).symm
  | succ d ih =>
    unfold finSum
    rw [ih (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩), ← Int.add_mul]

theorem finSum_swap (m n : Nat) (f : Fin m → Fin n → Int) :
    finSum m (fun i => finSum n (fun j => f i j)) =
      finSum n (fun j => finSum m (fun i => f i j)) := by
  induction m with
  | zero =>
    change 0 = finSum n (fun _ => 0)
    exact (finSum_zero n).symm
  | succ m ih =>
    change
      finSum n (fun j => f ⟨0, Nat.zero_lt_succ m⟩ j) +
        finSum m (fun i => finSum n (fun j => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩ j)) =
      finSum n (fun j => f ⟨0, Nat.zero_lt_succ m⟩ j +
        finSum m (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩ j))
    rw [ih (fun i j => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩ j)]
    rw [← finSum_add]

private theorem nat_succ_beq_zero (k : Nat) : (Nat.succ k == 0) = false := rfl

private theorem nat_succ_beq_add_one (k n : Nat) : (Nat.succ k == n + 1) = (k == n) := by
  cases h1 : (Nat.succ k == n + 1) <;> cases h2 : (k == n) <;> simp_all <;> omega

theorem finSum_ite_beq (d : Nat) (i : Fin d) (f : Fin d → Int) :
    finSum d (fun j => (if i.val == j.val then 1 else 0) * f j) = f i := by
  induction d with
  | zero =>
    exact absurd i.isLt (Nat.not_lt_zero i.val)
  | succ d ih =>
    rcases i with ⟨iv, iLt⟩
    cases iv with
    | zero =>
      change
        (1 : Int) * f ⟨0, iLt⟩ +
          finSum d (fun j => (0 : Int) * f ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩) = f ⟨0, iLt⟩
      have hZeroFn :
          (fun j : Fin d => (0 : Int) * f ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩) =
            (fun _ => 0) := by
        funext j
        exact Int.zero_mul _
      rw [Int.one_mul, hZeroFn, finSum_zero, Int.add_zero]
    | succ k =>
      dsimp only [finSum]
      rw [nat_succ_beq_zero k]
      have hHead : (if false = true then (1 : Int) else 0) * f ⟨0, Nat.zero_lt_succ d⟩ = 0 :=
        Int.zero_mul _
      let i' : Fin d := ⟨k, Nat.lt_of_succ_lt_succ iLt⟩
      let f' : Fin d → Int := fun j => f ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩
      have hTail :
          finSum d (fun j => (if Nat.succ k == j.val + 1 then 1 else 0) *
            f ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩) =
          finSum d (fun j => (if i'.val == j.val then 1 else 0) * f' j) := by
        apply finSum_congr
        intro j
        change (if Nat.succ k == j.val + 1 then (1 : Int) else 0) * f' j =
          (if k == j.val then (1 : Int) else 0) * f' j
        rw [nat_succ_beq_add_one k j.val]
      rw [hHead, Int.zero_add, hTail, ih i' f']

/-! ## Vector Module Identities -/

theorem vecAdd_comm {d : Nat} (u v : Vec d) : vecAdd u v = vecAdd v u := by
  funext i
  exact Int.add_comm (u i) (v i)

theorem vecAdd_assoc {d : Nat} (u v w : Vec d) :
    vecAdd (vecAdd u v) w = vecAdd u (vecAdd v w) := by
  funext i
  exact Int.add_assoc (u i) (v i) (w i)

theorem vecAdd_zero {d : Nat} (u : Vec d) : vecAdd u (zeroVec d) = u := by
  funext i
  exact Int.add_zero (u i)

theorem zero_vecAdd {d : Nat} (u : Vec d) : vecAdd (zeroVec d) u = u := by
  funext i
  exact Int.zero_add (u i)

theorem vecSub_self {d : Nat} (u : Vec d) : vecSub u u = zeroVec d := by
  funext i
  unfold vecSub zeroVec
  omega

theorem vecScale_zero_vec {d : Nat} (c : Int) : vecScale c (zeroVec d) = zeroVec d := by
  funext _
  exact Int.mul_zero c

theorem vecScale_zero {d : Nat} (u : Vec d) : vecScale 0 u = zeroVec d := by
  funext i
  exact Int.zero_mul (u i)

theorem vecScale_one {d : Nat} (u : Vec d) : vecScale 1 u = u := by
  funext i
  exact Int.one_mul (u i)

theorem vecScale_add {d : Nat} (c : Int) (u v : Vec d) :
    vecScale c (vecAdd u v) = vecAdd (vecScale c u) (vecScale c v) := by
  funext i
  exact Int.mul_add c (u i) (v i)

theorem vecScale_sub {d : Nat} (c : Int) (u v : Vec d) :
    vecScale c (vecSub u v) = vecSub (vecScale c u) (vecScale c v) := by
  funext i
  exact Int.mul_sub c (u i) (v i)

theorem vecScale_vecScale {d : Nat} (a b : Int) (u : Vec d) :
    vecScale a (vecScale b u) = vecScale (a * b) u := by
  funext i
  exact (Int.mul_assoc a b (u i)).symm

/-! ## Dot Product Bilinearity & Symmetry -/

theorem dot_comm {d : Nat} (u v : Vec d) : dot u v = dot v u := by
  unfold dot
  apply finSum_congr
  intro i
  exact Int.mul_comm (u i) (v i)

theorem dot_add_left {d : Nat} (u v w : Vec d) :
    dot (vecAdd u v) w = dot u w + dot v w := by
  unfold dot vecAdd
  rw [← finSum_add]
  apply finSum_congr
  intro i
  exact Int.add_mul (u i) (v i) (w i)

theorem dot_add_right {d : Nat} (u v w : Vec d) :
    dot u (vecAdd v w) = dot u v + dot u w := by
  unfold dot vecAdd
  rw [← finSum_add]
  apply finSum_congr
  intro i
  exact Int.mul_add (u i) (v i) (w i)

theorem dot_sub_left {d : Nat} (u v w : Vec d) :
    dot (vecSub u v) w = dot u w - dot v w := by
  unfold dot vecSub
  rw [← finSum_sub]
  apply finSum_congr
  intro i
  exact Int.sub_mul (u i) (v i) (w i)

theorem dot_sub_right {d : Nat} (u v w : Vec d) :
    dot u (vecSub v w) = dot u v - dot u w := by
  unfold dot vecSub
  rw [← finSum_sub]
  apply finSum_congr
  intro i
  exact Int.mul_sub (u i) (v i) (w i)

theorem dot_scale_left {d : Nat} (c : Int) (u v : Vec d) :
    dot (vecScale c u) v = c * dot u v := by
  unfold dot vecScale
  rw [← finSum_scale]
  apply finSum_congr
  intro i
  exact Int.mul_assoc c (u i) (v i)

theorem dot_scale_right {d : Nat} (c : Int) (u v : Vec d) :
    dot u (vecScale c v) = c * dot u v := by
  rw [dot_comm, dot_scale_left, dot_comm]

theorem dot_zero_left {d : Nat} (v : Vec d) : dot (zeroVec d) v = 0 := by
  unfold dot zeroVec
  have h : (fun i : Fin d => (0 : Int) * v i) = (fun _ => 0) := by
    funext i
    exact Int.zero_mul (v i)
  rw [h]
  exact finSum_zero d

theorem dot_zero_right {d : Nat} (u : Vec d) : dot u (zeroVec d) = 0 := by
  rw [dot_comm]
  exact dot_zero_left u

/-! ## Matrix-Vector, Composition, & Adjoint Identities -/

theorem matVec_add {m n : Nat} (A : Mat m n) (x y : Vec n) :
    matVec A (vecAdd x y) = vecAdd (matVec A x) (matVec A y) := by
  funext i
  exact dot_add_right (A i) x y

theorem matVec_sub {m n : Nat} (A : Mat m n) (x y : Vec n) :
    matVec A (vecSub x y) = vecSub (matVec A x) (matVec A y) := by
  funext i
  exact dot_sub_right (A i) x y

theorem matVec_scale {m n : Nat} (A : Mat m n) (c : Int) (x : Vec n) :
    matVec A (vecScale c x) = vecScale c (matVec A x) := by
  funext i
  exact dot_scale_right c (A i) x

theorem matVec_zero {m n : Nat} (A : Mat m n) :
    matVec A (zeroVec n) = zeroVec m := by
  funext i
  exact dot_zero_right (A i)

theorem matScale_matVec {m n : Nat} (c : Int) (A : Mat m n) (x : Vec n) :
    matVec (matScale c A) x = vecScale c (matVec A x) := by
  funext i
  exact dot_scale_left c (A i) x

theorem matSub_matVec {m n : Nat} (A B : Mat m n) (x : Vec n) :
    matVec (matSub A B) x = vecSub (matVec A x) (matVec B x) := by
  funext i
  exact dot_sub_left (A i) (B i) x

theorem matVec_eye {d : Nat} (x : Vec d) : matVec (eye d) x = x := by
  funext i
  exact finSum_ite_beq d i x

theorem matVec_matMul {m k n : Nat} (A : Mat m k) (B : Mat k n) (x : Vec n) :
    matVec (matMul A B) x = matVec A (matVec B x) := by
  funext i
  unfold matVec dot matMul
  have hMulIn :
      finSum n (fun j => finSum k (fun r => A i r * B r j) * x j) =
        finSum n (fun j => finSum k (fun r => (A i r * B r j) * x j)) := by
    apply finSum_congr
    intro j
    exact (finSum_mul_right k (fun r => A i r * B r j) (x j)).symm
  rw [hMulIn, finSum_swap n k]
  apply finSum_congr
  intro r
  have hAssoc :
      finSum n (fun j => (A i r * B r j) * x j) =
        finSum n (fun j => A i r * (B r j * x j)) := by
    apply finSum_congr
    intro j
    exact Int.mul_assoc (A i r) (B r j) (x j)
  rw [hAssoc]
  exact finSum_scale n (A i r) (fun j => B r j * x j)

theorem dot_transpose_matVec {m n : Nat} (A : Mat m n) (x : Vec n) (y : Vec m) :
    dot (matVec A x) y = dot x (matVec (transpose A) y) := by
  unfold matVec transpose dot
  have hMulIn :
      finSum m (fun i => finSum n (fun j => A i j * x j) * y i) =
        finSum m (fun i => finSum n (fun j => (A i j * x j) * y i)) := by
    apply finSum_congr
    intro i
    exact (finSum_mul_right n (fun j => A i j * x j) (y i)).symm
  rw [hMulIn, finSum_swap m n]
  apply finSum_congr
  intro j
  have hRearr :
      finSum m (fun i => (A i j * x j) * y i) =
        finSum m (fun i => x j * (A i j * y i)) := by
    apply finSum_congr
    intro i
    rw [Int.mul_comm (A i j) (x j), Int.mul_assoc]
  rw [hRearr]
  exact finSum_scale m (x j) (fun i => A i j * y i)

theorem transpose_transpose {m n : Nat} (A : Mat m n) :
    transpose (transpose A) = A := rfl

end Platonic

namespace Platonic.LinAlg

/-! ## Shared Constructive Boolean & Integer Order Helpers (`0` `Classical.choice`) -/

theorem bool_and_elim {a b : Bool} (h : (a && b) = true) : a = true ∧ b = true := by
  cases a with
  | false => exact Bool.noConfusion h
  | true => exact ⟨rfl, h⟩

theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  if h : 0 ≤ x then
    exact Int.mul_nonneg h h
  else
    have hneg : 0 ≤ -x := by omega
    have hprod : 0 ≤ (-x) * (-x) := Int.mul_nonneg hneg hneg
    rw [Int.neg_mul_neg] at hprod
    exact hprod

theorem mul_le_mul_nonneg_left {a b c : Int} (hc : 0 ≤ c) (hab : a ≤ b) :
    c * a ≤ c * b := by
  have hdiff : 0 ≤ b - a := by omega
  have hprod : 0 ≤ c * (b - a) := Int.mul_nonneg hc hdiff
  rw [Int.mul_sub] at hprod
  omega

theorem mul_le_mul_nonneg_right {a b c : Int} (hc : 0 ≤ c) (hab : a ≤ b) :
    a * c ≤ b * c := by
  rw [Int.mul_comm a c, Int.mul_comm b c]
  exact mul_le_mul_nonneg_left hc hab

theorem int_le_of_sq_le_sq {a m : Int} (hm : 0 ≤ m) (hsq : a * a ≤ m * m) :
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

theorem nonneg_of_pos_mul_nonneg {q D : Int} (hq : 0 < q) (hprod : 0 ≤ q * D) :
    0 ≤ D := by
  if hD : 0 ≤ D then
    exact hD
  else
    have hneg : 0 < -D := by omega
    have hp : 0 < q * (-D) := Int.mul_pos hq hneg
    rw [Int.mul_neg] at hp
    exact absurd hprod (by omega)

end Platonic.LinAlg

