import Platonic.Types
import Platonic.LinAlg
import Platonic.StiefelCert
import Platonic.PolyhedralCert

/-!
# Square-Root-Free Mahalanobis & Facet-Projected Cone Transport (`Platonic.MahalanobisCert`)

Gives two alternatives to the isotropic checks `singlePassHalfspaceCert` and `polyhedralCert`,
whose margin condition multiplies `‖h‖₂²` by a bound on the whole `k`-dimensional residual,
using `Init` only with zero `Classical.choice`. Every check reads the target activation `z₂`
only; every soundness theorem also assumes residual bounds that involve the source activation
`z₁`.

1. **Factored whitened check (`mahalanobisHalfspaceCert`, `mahalanobisPolyhedralCert`):**
   Given an integer matrix `W : Mat r k` and a vector `g : Vec r`, write
   `s · h = Wᵀ g + r_h` (`r_h := dualDecompResidual s W h g`), so that
   `s · ⟨h, Δu⟩ = ⟨g, W Δu⟩ + ⟨r_h, Δu⟩`. The check tests the polynomial condition
   `(X + Y ≤ M²) ∧ (4 X Y ≤ (M² - X - Y)²)` with `X = ‖g‖₂² · epsMahSq`,
   `Y = ‖r_h‖₂² · epsIsoSq`, `M = s · m₂`, which gives `a + b ≤ M` for all integers with
   `a² ≤ X`, `b² ≤ Y` without a square root (`twoTermSqrtFreeCert`, `two_term_sqrt_free_sound`).
2. **Facet-projected check (`facetProjectedHalfspaceCert`, `facetProjectedPolyhedralCert`):**
   The soundness theorem takes as hypothesis a bound on the residual along each facet normal
   only, `⟨H_j, Pᵀ z₁ - Qᵀ z₂⟩² ≤ epsFacetSq j`. Other directions of the residual do not enter
   because the hypothesis does not mention them.
3. **Closed `k = 6` example (`isotropic_dilution_refuted_by_mahalanobis`):**
   Zero-axiom (`[]`) `decide` example with `d₁ = 7, d₂ = 8, k = 6` in which
   `singlePassHalfspaceCert = false` while `mahalanobisHalfspaceCert = true` (with non-zero
   `dualDecompResidual`) and `facetProjectedHalfspaceCert = true`, and `τ ≤ ⟨h, Pᵀ z₁⟩` holds.
   It is one hand-built example.
-/

namespace Platonic.MahalanobisCert

open Platonic
open Platonic.StiefelCert
open Platonic.PolyhedralCert

/-- Squared Euclidean norm `‖W (Pᵀ z₁ - Qᵀ z₂)‖₂²` of the precision-whitened shared-subspace
    alignment residual for whitener `W : Mat r k`. -/
def WhitenedResidualSq {d1 d2 r k : Nat} (W : Mat r k) (P : Mat d1 k) (Q : Mat d2 k)
    (z1 : Vec d1) (z2 : Vec d2) : Int :=
  normSq (matVec W (vecSub (matVec (transpose P) z1) (matVec (transpose Q) z2)))

/-- Exact integer dual decomposition residual `r_h := s · h - Wᵀ g` capturing finite-precision
    quantization discrepancy when factoring halfspace normal `s · h` through whitener `Wᵀ`. -/
def dualDecompResidual {r k : Nat} (s : Int) (W : Mat r k) (h : Vec k) (g : Vec r) : Vec k :=
  vecSub (vecScale s h) (matVec (transpose W) g)

/-- Executable square-root-free two-term Cauchy–Schwarz margin certificate:
    decides `0 ≤ mBound ∧ 0 ≤ xSq ∧ 0 ≤ ySq ∧ √xSq + √ySq ≤ mBound` over `ℤ` via
    `xSq + ySq ≤ mBound²` and `4 · xSq · ySq ≤ (mBound² - xSq - ySq)²`. -/
def twoTermSqrtFreeCert (xSq ySq mBound : Int) : Bool :=
  decide (0 ≤ mBound ∧ 0 ≤ xSq ∧ 0 ≤ ySq ∧
    xSq + ySq ≤ mBound * mBound ∧
    4 * xSq * ySq ≤ (mBound * mBound - xSq - ySq) * (mBound * mBound - xSq - ySq))

/-- Single-pass Mahalanobis halfspace certificate evaluated solely on target activation `z₂ : Vec d₂`,
    accounting simultaneously for whitened subspace drift (`epsMahSq`) and integer dual rounding
    residual (`dualDecompResidual s W h g`, `epsIsoSq`). -/
def mahalanobisHalfspaceCert {d2 r k : Nat} (Q : Mat d2 k) (W : Mat r k)
    (h : Vec k) (g : Vec r) (s tau epsMahSq epsIsoSq : Int) (z2 : Vec d2) : Bool :=
  let m2 := dot h (matVec (transpose Q) z2) - tau
  let rH := dualDecompResidual s W h g
  decide (0 ≤ m2) &&
    twoTermSqrtFreeCert (normSq g * epsMahSq) (normSq rH * epsIsoSq) (s * m2)

/-- Single-pass `m`-facet Mahalanobis polyhedral certificate evaluated solely on `z₂ : Vec d₂`
    using structural boolean universal quantification (`finAll`) so closed `decide` proofs stay `[]`-axiom pure. -/
def mahalanobisPolyhedralCert {d2 m r k : Nat} (Q : Mat d2 k) (W : Mat r k)
    (H : Mat m k) (G : Mat m r) (s : Int) (tau : Vec m)
    (epsMahSq epsIsoSq : Int) (z2 : Vec d2) : Bool :=
  finAll m (fun j =>
    mahalanobisHalfspaceCert Q W (H j) (G j) s (tau j) epsMahSq epsIsoSq z2)

/-- Single-pass facet-projected 1-D directional halfspace certificate on `z₂ : Vec d₂`
    under directional drift envelope `⟨h, Pᵀ z₁ - Qᵀ z₂⟩² ≤ epsFacetSq`. -/
def facetProjectedHalfspaceCert {d2 k : Nat} (Q : Mat d2 k) (h : Vec k)
    (tau epsFacetSq : Int) (z2 : Vec d2) : Bool :=
  let m2 := dot h (matVec (transpose Q) z2) - tau
  decide (0 ≤ m2 ∧ epsFacetSq ≤ m2 * m2)

/-- Single-pass `m`-facet directional polyhedral check: `facetProjectedHalfspaceCert` on every
    facet, with a separate bound `epsFacetSq j` per facet. -/
def facetProjectedPolyhedralCert {d2 m k : Nat} (Q : Mat d2 k) (H : Mat m k)
    (tau epsFacetSq : Vec m) (z2 : Vec d2) : Bool :=
  finAll m (fun j =>
    facetProjectedHalfspaceCert Q (H j) (tau j) (epsFacetSq j) z2)

private theorem bool_and_elim {a b : Bool} (h : (a && b) = true) : a = true ∧ b = true := by
  cases a with
  | false => exact Bool.noConfusion h
  | true => exact ⟨rfl, h⟩

private theorem int_sq_nonneg_local (x : Int) : 0 ≤ x * x := by
  if h : 0 ≤ x then
    exact Int.mul_nonneg h h
  else
    have hneg : 0 ≤ -x := by omega
    have hprod : 0 ≤ (-x) * (-x) := Int.mul_nonneg hneg hneg
    rw [Int.neg_mul_neg] at hprod
    exact hprod

private theorem mul_le_mul_nonneg_left {a b c : Int} (hc : 0 ≤ c) (hab : a ≤ b) :
    c * a ≤ c * b := by
  have hdiff : 0 ≤ b - a := by omega
  have hprod : 0 ≤ c * (b - a) := Int.mul_nonneg hc hdiff
  rw [Int.mul_sub] at hprod
  omega

private theorem mul_le_mul_nonneg_right {a b c : Int} (hc : 0 ≤ c) (hab : a ≤ b) :
    a * c ≤ b * c := by
  rw [Int.mul_comm a c, Int.mul_comm b c]
  exact mul_le_mul_nonneg_left hc hab

private theorem sq_le_sq_of_nonneg {a b : Int} (ha : 0 ≤ a) (hab : a ≤ b) :
    a * a ≤ b * b := by
  have hb : 0 ≤ b := by
    have _ := ha
    omega
  exact Int.le_trans (mul_le_mul_nonneg_right ha hab) (mul_le_mul_nonneg_left hb hab)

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

private theorem mul_pair_sq (x y : Int) : (x * y) * (x * y) = (x * x) * (y * y) := by
  rw [Int.mul_assoc x y (x * y), ← Int.mul_assoc y x y, Int.mul_comm y x,
      Int.mul_assoc x y y, ← Int.mul_assoc x x (y * y)]

private theorem two_mul_prod_sq (u v : Int) :
    (2 * u * v) * (2 * u * v) = 4 * (u * u) * (v * v) := by
  rw [mul_pair_sq (2 * u) v, mul_pair_sq 2 u]
  have h22 : (2 : Int) * 2 = 4 := rfl
  rw [h22]

private theorem add_sq_expand (u v : Int) :
    (u + v) * (u + v) = u * u + 2 * u * v + v * v := by
  have h2 : 2 * u * v = u * v + u * v := by
    rw [Int.mul_assoc 2 u v, show (2 : Int) = 1 + 1 from rfl, Int.add_mul, Int.one_mul]
  rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm v u, h2]
  omega

private theorem two_term_upper (u v xSq ySq mBound : Int)
    (hu : u * u ≤ xSq)
    (hv : v * v ≤ ySq)
    (hm : 0 ≤ mBound)
    (hx : 0 ≤ xSq)
    (hsum : xSq + ySq ≤ mBound * mBound)
    (hquad : 4 * xSq * ySq ≤ (mBound * mBound - xSq - ySq) * (mBound * mBound - xSq - ySq)) :
    u + v ≤ mBound := by
  have hu0 : 0 ≤ u * u := int_sq_nonneg_local u
  have hv0 : 0 ≤ v * v := int_sq_nonneg_local v
  have hprod1 : (u * u) * (v * v) ≤ xSq * (v * v) := mul_le_mul_nonneg_right hv0 hu
  have hprod2 : xSq * (v * v) ≤ xSq * ySq := mul_le_mul_nonneg_left hx hv
  have hprod : (u * u) * (v * v) ≤ xSq * ySq := Int.le_trans hprod1 hprod2
  have h4prod : 4 * ((u * u) * (v * v)) ≤ 4 * (xSq * ySq) :=
    mul_le_mul_nonneg_left (by decide : (0 : Int) ≤ 4) hprod
  have h4uv : (2 * u * v) * (2 * u * v) ≤ 4 * xSq * ySq := by
    rw [two_mul_prod_sq u v, Int.mul_assoc 4 (u * u) (v * v), Int.mul_assoc 4 xSq ySq]
    exact h4prod
  have hd0_nonneg : 0 ≤ mBound * mBound - xSq - ySq := by omega
  have hd_le : mBound * mBound - xSq - ySq ≤ mBound * mBound - u * u - v * v := by omega
  have hd1_nonneg : 0 ≤ mBound * mBound - u * u - v * v := by omega
  have hdsq :
      (mBound * mBound - xSq - ySq) * (mBound * mBound - xSq - ySq) ≤
        (mBound * mBound - u * u - v * v) * (mBound * mBound - u * u - v * v) :=
    sq_le_sq_of_nonneg hd0_nonneg hd_le
  have huv_sq :
      (2 * u * v) * (2 * u * v) ≤
        (mBound * mBound - u * u - v * v) * (mBound * mBound - u * u - v * v) :=
    Int.le_trans h4uv (Int.le_trans hquad hdsq)
  have h2uv_le : 2 * u * v ≤ mBound * mBound - u * u - v * v :=
    int_le_of_sq_le_sq_local hd1_nonneg huv_sq
  have hsum_sq : (u + v) * (u + v) ≤ mBound * mBound := by
    rw [add_sq_expand u v]
    have _ := h2uv_le
    omega
  exact int_le_of_sq_le_sq_local hm hsum_sq

/-- `WhitenedResidualSq W P Q z1 z2` is non-negative for all dimensions and frames. -/
theorem whitenedResidualSq_nonneg {d1 d2 r k : Nat}
    (W : Mat r k) (P : Mat d1 k) (Q : Mat d2 k) (z1 : Vec d1) (z2 : Vec d2) :
    0 ≤ WhitenedResidualSq W P Q z1 z2 :=
  normSq_nonneg (matVec W (vecSub (matVec (transpose P) z1) (matVec (transpose Q) z2)))

/-- `WhitenedResidualSq W P Q z1 z2` is symmetric between `(P, z1)` and `(Q, z2)`. -/
theorem whitenedResidualSq_symm {d1 d2 r k : Nat}
    (W : Mat r k) (P : Mat d1 k) (Q : Mat d2 k) (z1 : Vec d1) (z2 : Vec d2) :
    WhitenedResidualSq W P Q z1 z2 = WhitenedResidualSq W Q P z2 z1 := by
  unfold WhitenedResidualSq
  rw [matVec_sub, matVec_sub]
  exact normSq_vecSub_comm (matVec W (matVec (transpose P) z1)) (matVec W (matVec (transpose Q) z2))

/-- Exact linear decomposition identity `s · ⟨h, v⟩ = ⟨g, W v⟩ + ⟨dualDecompResidual s W h g, v⟩`. -/
theorem scaled_dot_eq_whitened_plus_residual {r k : Nat}
    (s : Int) (W : Mat r k) (h v : Vec k) (g : Vec r) :
    s * dot h v = dot g (matVec W v) + dot (dualDecompResidual s W h g) v := by
  have hVec : vecScale s h = vecAdd (matVec (transpose W) g) (dualDecompResidual s W h g) := by
    funext i
    unfold dualDecompResidual vecAdd vecSub vecScale
    omega
  rw [← dot_scale_left s h v, hVec, dot_add_left]
  have hAdj : dot (matVec (transpose W) g) v = dot g (matVec W v) :=
    dot_transpose_matVec (transpose W) g v
  rw [hAdj]

/-- **Headline (`two_term_sqrt_free_sound`):**
    Constructive square-root-free two-term bound: whenever `a² ≤ xSq`, `b² ≤ ySq`, and
    `twoTermSqrtFreeCert xSq ySq mBound = true`, both `a + b ≤ mBound` and `-(a + b) ≤ mBound`
    hold over `ℤ` without irrational square-root extraction. -/
theorem two_term_sqrt_free_sound (a b xSq ySq mBound : Int)
    (ha : a * a ≤ xSq)
    (hb : b * b ≤ ySq)
    (hCert : twoTermSqrtFreeCert xSq ySq mBound = true) :
    a + b ≤ mBound ∧ -(a + b) ≤ mBound := by
  unfold twoTermSqrtFreeCert at hCert
  have hdec := of_decide_eq_true hCert
  rcases hdec with ⟨hm, hx, _, hsum, hquad⟩
  refine ⟨?_, ?_⟩
  · exact two_term_upper a b xSq ySq mBound ha hb hm hx hsum hquad
  · have hna : (-a) * (-a) ≤ xSq := by
      rw [Int.neg_mul_neg]
      exact ha
    have hnb : (-b) * (-b) ≤ ySq := by
      rw [Int.neg_mul_neg]
      exact hb
    have hneg_sum : (-a) + (-b) ≤ mBound :=
      two_term_upper (-a) (-b) xSq ySq mBound hna hnb hm hx hsum hquad
    omega

/-- **Headline (`mahalanobis_halfspace_transport_sound`):**
    For scale `0 < s`: if `mahalanobisHalfspaceCert Q W h g s tau epsMahSq epsIsoSq z2 = true`
    (a check that reads `z₂` only) and the two pair residual bounds
    `WhitenedResidualSq W P Q z1 z2 ≤ epsMahSq` and `AlignmentResidualSq P Q z1 z2 ≤ epsIsoSq`
    hold (hypotheses about both `z₁` and `z₂`), then `tau ≤ dot h (matVec (transpose P) z1)`. -/
theorem mahalanobis_halfspace_transport_sound {d1 d2 r k : Nat}
    (P : Mat d1 k) (Q : Mat d2 k) (W : Mat r k)
    (h : Vec k) (g : Vec r)
    (s tau epsMahSq epsIsoSq : Int)
    (z1 : Vec d1) (z2 : Vec d2)
    (hs : 0 < s)
    (hCert : mahalanobisHalfspaceCert Q W h g s tau epsMahSq epsIsoSq z2 = true)
    (hMah : WhitenedResidualSq W P Q z1 z2 ≤ epsMahSq)
    (hIso : AlignmentResidualSq P Q z1 z2 ≤ epsIsoSq) :
    tau ≤ dot h (matVec (transpose P) z1) := by
  unfold mahalanobisHalfspaceCert at hCert
  dsimp only at hCert
  rcases bool_and_elim hCert with ⟨hm2_dec, hTwo⟩
  have _hm2 : 0 ≤ dot h (matVec (transpose Q) z2) - tau := of_decide_eq_true hm2_dec
  let u1 := matVec (transpose P) z1
  let u2 := matVec (transpose Q) z2
  let du := vecSub u1 u2
  let rH := dualDecompResidual s W h g
  have ha_cs :
      (dot g (matVec W du)) * (dot g (matVec W du)) ≤ normSq g * WhitenedResidualSq W P Q z1 z2 :=
    cauchy_schwarz_int g (matVec W du)
  have ha_mul : normSq g * WhitenedResidualSq W P Q z1 z2 ≤ normSq g * epsMahSq :=
    mul_le_mul_nonneg_left (normSq_nonneg g) hMah
  have ha : (dot g (matVec W du)) * (dot g (matVec W du)) ≤ normSq g * epsMahSq :=
    Int.le_trans ha_cs ha_mul
  have hb_cs : (dot rH du) * (dot rH du) ≤ normSq rH * AlignmentResidualSq P Q z1 z2 :=
    cauchy_schwarz_int rH du
  have hb_mul : normSq rH * AlignmentResidualSq P Q z1 z2 ≤ normSq rH * epsIsoSq :=
    mul_le_mul_nonneg_left (normSq_nonneg rH) hIso
  have hb : (dot rH du) * (dot rH du) ≤ normSq rH * epsIsoSq :=
    Int.le_trans hb_cs hb_mul
  have hBounds :=
    two_term_sqrt_free_sound
      (dot g (matVec W du)) (dot rH du)
      (normSq g * epsMahSq) (normSq rH * epsIsoSq)
      (s * (dot h u2 - tau))
      ha hb hTwo
  have hNeg : -(dot g (matVec W du) + dot rH du) ≤ s * (dot h u2 - tau) := hBounds.2
  have hDecomp : s * dot h du = dot g (matVec W du) + dot rH du :=
    scaled_dot_eq_whitened_plus_residual s W h du g
  have hScaled : 0 ≤ s * (dot h u1 - tau) := by
    have hLin : s * (dot h u1 - tau) = s * (dot h u2 - tau) + s * (dot h u1 - dot h u2) := by
      rw [Int.mul_sub, Int.mul_sub, Int.mul_sub]
      omega
    have hSub : dot h du = dot h u1 - dot h u2 := dot_sub_right h u1 u2
    rw [← hSub, hDecomp] at hLin
    have _ := hNeg
    omega
  have hDiff : 0 ≤ dot h u1 - tau := nonneg_of_pos_mul_nonneg_local hs hScaled
  change tau ≤ dot h u1
  omega

/-- **Headline (`mahalanobis_polyhedral_transport_sound`):**
    For scale `0 < s`: if `mahalanobisPolyhedralCert Q W H G s tau epsMahSq epsIsoSq z2 = true`
    (a check that reads `z₂` only) and the pair residual bounds
    `WhitenedResidualSq W P Q z1 z2 ≤ epsMahSq` and `AlignmentResidualSq P Q z1 z2 ≤ epsIsoSq`
    hold, then `PolyhedralSafe H tau (matVec (transpose P) z1)`, that is, all `m` facet
    inequalities hold. The same whitener `W` and the same two bounds are used for every facet. -/
theorem mahalanobis_polyhedral_transport_sound {d1 d2 m r k : Nat}
    (P : Mat d1 k) (Q : Mat d2 k) (W : Mat r k)
    (H : Mat m k) (G : Mat m r)
    (s : Int) (tau : Vec m)
    (epsMahSq epsIsoSq : Int)
    (z1 : Vec d1) (z2 : Vec d2)
    (hs : 0 < s)
    (hCert : mahalanobisPolyhedralCert Q W H G s tau epsMahSq epsIsoSq z2 = true)
    (hMah : WhitenedResidualSq W P Q z1 z2 ≤ epsMahSq)
    (hIso : AlignmentResidualSq P Q z1 z2 ≤ epsIsoSq) :
    PolyhedralSafe H tau (matVec (transpose P) z1) := by
  intro j
  unfold mahalanobisPolyhedralCert at hCert
  have hj : mahalanobisHalfspaceCert Q W (H j) (G j) s (tau j) epsMahSq epsIsoSq z2 = true :=
    finAll_elim hCert j
  exact mahalanobis_halfspace_transport_sound P Q W (H j) (G j) s (tau j) epsMahSq epsIsoSq
    z1 z2 hs hj hMah hIso

/-- Single-facet directional transport: if `facetProjectedHalfspaceCert Q h tau epsFacetSq z2 = true`
    and the residual along `h` satisfies `⟨h, Pᵀ z₁ - Qᵀ z₂⟩² ≤ epsFacetSq` (a hypothesis about
    both `z₁` and `z₂`), then `tau ≤ ⟨h, Pᵀ z₁⟩`. -/
theorem facet_projected_halfspace_sound {d1 d2 k : Nat}
    (P : Mat d1 k) (Q : Mat d2 k) (h : Vec k)
    (tau epsFacetSq : Int)
    (z1 : Vec d1) (z2 : Vec d2)
    (hCert : facetProjectedHalfspaceCert Q h tau epsFacetSq z2 = true)
    (hDrift :
      (dot h (vecSub (matVec (transpose P) z1) (matVec (transpose Q) z2))) *
        (dot h (vecSub (matVec (transpose P) z1) (matVec (transpose Q) z2))) ≤
      epsFacetSq) :
    tau ≤ dot h (matVec (transpose P) z1) := by
  unfold facetProjectedHalfspaceCert at hCert
  dsimp only at hCert
  rcases of_decide_eq_true hCert with ⟨hm2, hMargin⟩
  let u1 := matVec (transpose P) z1
  let u2 := matVec (transpose Q) z2
  let du := vecSub u1 u2
  have hNegSq : (-(dot h du)) * (-(dot h du)) ≤ (dot h u2 - tau) * (dot h u2 - tau) := by
    rw [Int.neg_mul_neg]
    exact Int.le_trans hDrift hMargin
  have hNegLe : -(dot h du) ≤ dot h u2 - tau :=
    int_le_of_sq_le_sq_local hm2 hNegSq
  have hSub : dot h du = dot h u1 - dot h u2 := dot_sub_right h u1 u2
  rw [hSub] at hNegLe
  change tau ≤ dot h u1
  omega

/-- **Headline (`facet_projected_polyhedral_sound`):**
    If `facetProjectedPolyhedralCert Q H tau epsFacetSq z2 = true` (a check that reads `z₂` only)
    and, for every facet `j : Fin m`, the residual along the facet normal satisfies
    `⟨H_j, Pᵀ z₁ - Qᵀ z₂⟩² ≤ epsFacetSq j` (hypotheses about both `z₁` and `z₂`), then
    `PolyhedralSafe H tau (matVec (transpose P) z1)`. Components of the residual in other
    directions do not appear because the hypothesis bounds only the component along each
    `H_j`; the theorem says nothing about how such a per-facet bound is obtained. -/
theorem facet_projected_polyhedral_sound {d1 d2 m k : Nat}
    (P : Mat d1 k) (Q : Mat d2 k) (H : Mat m k)
    (tau epsFacetSq : Vec m)
    (z1 : Vec d1) (z2 : Vec d2)
    (hCert : facetProjectedPolyhedralCert Q H tau epsFacetSq z2 = true)
    (hDrift : ∀ j : Fin m,
      (dot (H j) (vecSub (matVec (transpose P) z1) (matVec (transpose Q) z2))) *
        (dot (H j) (vecSub (matVec (transpose P) z1) (matVec (transpose Q) z2))) ≤
      epsFacetSq j) :
    PolyhedralSafe H tau (matVec (transpose P) z1) := by
  intro j
  unfold facetProjectedPolyhedralCert at hCert
  have hj : facetProjectedHalfspaceCert Q (H j) (tau j) (epsFacetSq j) z2 = true :=
    finAll_elim hCert j
  exact facet_projected_halfspace_sound P Q (H j) (tau j) (epsFacetSq j) z1 z2 hj (hDrift j)

/-- Imperfect Stiefel source frame `P : Mat 7 6` (`d₁ = 7, k = 6`, `ScaledStiefelDefectSq 10 P > 0`). -/
def diluteWitnessP : Mat 7 6 :=
  fun i j =>
    if i.val == j.val then 10
    else if i.val == 6 && j.val == 0 then 1
    else 0

/-- Imperfect Stiefel target frame `Q : Mat 8 6` (`d₂ = 8, k = 6`, `ScaledStiefelDefectSq 10 Q > 0`). -/
def diluteWitnessQ : Mat 8 6 :=
  fun i j =>
    if i.val == j.val then 10
    else if i.val == 7 && j.val == 1 then 1
    else 0

/-- Precision whitener `W : Mat 6 6` weighting low-noise signal coordinate `0` by `10`
    and high-variance orthogonal coordinates `1..5` by `1`. -/
def diluteWitnessW : Mat 6 6 :=
  fun i j =>
    if i.val == j.val then (if i.val == 0 then 10 else 1)
    else 0

/-- Safety halfspace normal `h = [10, 1, 0, 0, 0, 0] : Vec 6`. -/
def diluteWitnessH : Vec 6 :=
  fun j =>
    if j.val == 0 then 10
    else if j.val == 1 then 1
    else 0

/-- Whitened dual vector `g = [100, 99, 0, 0, 0, 0] : Vec 6` at scale `s = 100`, leaving
    non-zero quantization residual `dualDecompResidual 100 W h g = [0, 1, 0, 0, 0, 0]`. -/
def diluteWitnessG : Vec 6 :=
  fun j =>
    if j.val == 0 then 100
    else if j.val == 1 then 99
    else 0

/-- Source activation `z₁ : Vec 7` (`Pᵀ z₁ = [101, 60, -60, 60, -60, 60]`, `⟨h, Pᵀ z₁⟩ = 1070 ≥ 600`). -/
def diluteWitnessZ1 : Vec 7 :=
  fun i =>
    if i.val == 0 then 10
    else if i.val == 1 then 6
    else if i.val == 2 then -6
    else if i.val == 3 then 6
    else if i.val == 4 then -6
    else if i.val == 5 then 6
    else 1

/-- Target activation `z₂ : Vec 8` (`Qᵀ z₂ = [100, 2, 0, 0, 0, 0]`, `m₂ = 1002 - 600 = 402`). -/
def diluteWitnessZ2 : Vec 8 :=
  fun i =>
    if i.val == 0 then 10
    else if i.val == 7 then 2
    else 0

/-- **Headline (`isotropic_dilution_refuted_by_mahalanobis`):**
    One hand-built closed example, checked by `decide` with zero axioms (`[]`), at
    `d₁ = 7, d₂ = 8, k = 6` with positive Stiefel defects and non-zero dual rounding residual
    (`0 < normSq (dualDecompResidual ...)`). The residual has large components in the five
    coordinates other than the first, and the isotropic `singlePassHalfspaceCert` returns
    `false` (`101 · 18000 = 1818000 > 402² = 161604`), while `mahalanobisHalfspaceCert = true`
    and `facetProjectedHalfspaceCert = true`, and
    `600 ≤ dot diluteWitnessH (matVec (transpose diluteWitnessP) diluteWitnessZ1)` holds.
    The example shows the three checks can disagree on one input; it is not a general
    comparison of the checks. -/
theorem isotropic_dilution_refuted_by_mahalanobis :
    0 < ScaledStiefelDefectSq 10 diluteWitnessP ∧
    0 < ScaledStiefelDefectSq 10 diluteWitnessQ ∧
    0 < normSq (dualDecompResidual 100 diluteWitnessW diluteWitnessH diluteWitnessG) ∧
    WhitenedResidualSq diluteWitnessW diluteWitnessP diluteWitnessQ diluteWitnessZ1 diluteWitnessZ2 ≤ 18000 ∧
    AlignmentResidualSq diluteWitnessP diluteWitnessQ diluteWitnessZ1 diluteWitnessZ2 ≤ 18000 ∧
    (dot diluteWitnessH (vecSub (matVec (transpose diluteWitnessP) diluteWitnessZ1)
      (matVec (transpose diluteWitnessQ) diluteWitnessZ2))) *
      (dot diluteWitnessH (vecSub (matVec (transpose diluteWitnessP) diluteWitnessZ1)
        (matVec (transpose diluteWitnessQ) diluteWitnessZ2))) ≤ 4900 ∧
    singlePassHalfspaceCert diluteWitnessQ diluteWitnessH 600 18000 diluteWitnessZ2 = false ∧
    mahalanobisHalfspaceCert diluteWitnessQ diluteWitnessW diluteWitnessH diluteWitnessG
      100 600 18000 18000 diluteWitnessZ2 = true ∧
    facetProjectedHalfspaceCert diluteWitnessQ diluteWitnessH 600 4900 diluteWitnessZ2 = true ∧
    600 ≤ dot diluteWitnessH (matVec (transpose diluteWitnessP) diluteWitnessZ1) := by
  decide

end Platonic.MahalanobisCert

namespace Platonic
export Platonic.MahalanobisCert
  (WhitenedResidualSq dualDecompResidual twoTermSqrtFreeCert
   mahalanobisHalfspaceCert mahalanobisPolyhedralCert
   facetProjectedHalfspaceCert facetProjectedPolyhedralCert)
end Platonic
