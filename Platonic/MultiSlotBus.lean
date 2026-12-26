import Platonic.Types
import Platonic.LinAlg
import Platonic.StiefelCert
import Platonic.Bisimulation
import Platonic.NullSpaceStego
import Platonic.PolyhedralCert
import Platonic.QuantizedFirewall
import Platonic.SphericalBisim
import Platonic.MahalanobisCert
import Platonic.FastEval

/-!
# Multi-Slot Heterogeneous Latent Packet Bus (`Platonic.MultiSlotBus`)

Extends the single-vector (`L = 1`) statements of `Platonic.QuantizedFirewall`,
`Platonic.SphericalBisim` and `Platonic.MahalanobisCert` to **`L`-slot latent packets**
`LatentPacket L k := Fin L → Vec k` (ambient dimensions `d₁`, `d₂` may differ), using `Init`
only with zero `Classical.choice`:

1. **Codebook enumeration (`multislot_box_finite_codebook_bound`):**
   Constructs the list `enumBoxPackets n L k : List (LatentPacket L k)` of length
   `(2 * n + 1) ^ (L * k)` (`n = (B / q).toNat`) and proves that the quantization of every
   `L`-slot packet in `[-(q · ⌊B/q⌋), B]^{L × k}` appears in it. This is a count of possible
   quantized packets under a box hypothesis; no channel or capacity statement is proved.
2. **Slotwise invariance (`multislot_packet_invariant_under_kernel_and_cell_margin`):**
   If each slot's perturbation is a multiple of a vector in `ker(Qᵀ)` plus a vector whose
   projection stays within the cell margin, the quantized packet is unchanged.
3. **Horizon-uniform multi-slot rollout bound (`multislot_contractive_rollout_uniform_bound`):**
   If an `L`-slot packet transition satisfies a `(p / q)`-contraction inequality with rounding
   slack (`0 ≤ p < q`, `rhoSlot ≥ 0`) and the per-slot one-step defect is at most
   `deltaSlot ≥ 0` at every state, then
   `(q - p) · packetL1Drift ≤ q · L · deltaSlot + L · rhoSlot` for **all `t : Nat`**. Both
   conditions are hypotheses; the theorem is not applied to any particular transition in this
   library.
4. **`List`-based multi-slot evaluators (`fastMultiSlotNullCheck`,
   `fastEvaluateMultiSlotMahalanobis`, `fastEvaluateMultiSlotMahalanobis_sound`,
   `multislot_bus_l4_witness`):**
   bounded-depth `List (List Int)` evaluators with reflection and soundness theorems, written
   so that closed instances can be checked by `decide`.
-/

namespace Platonic.MultiSlotBus

open Platonic
open Platonic.StiefelCert
open Platonic.Bisimulation
open Platonic.NullSpaceStego
open Platonic.PolyhedralCert
open Platonic.QuantizedFirewall
open Platonic.SphericalBisim
open Platonic.MahalanobisCert
open Platonic.FastEval

/-! ## Core `L`-Slot Packet Types & Structural Equality -/

/-- An `L`-slot quantized or continuous shared-subspace packet (`L` slots of `Vec k`). -/
abbrev LatentPacket (L k : Nat) := Fin L → Vec k

private def packetToListsAux : {L k : Nat} → LatentPacket L k → List (Vec k)
  | 0, _, _ => []
  | n + 1, _, P =>
    P ⟨0, Nat.zero_lt_succ n⟩ ::
      packetToListsAux (fun s => P ⟨s.val + 1, Nat.succ_lt_succ s.isLt⟩)

instance instReprLatentPacket {L k : Nat} : Repr (LatentPacket L k) where
  reprPrec P prec := reprPrec (packetToListsAux P) prec

instance instDecidableEqLatentPacket {L k : Nat} : DecidableEq (LatentPacket L k) :=
  match L with
  | 0 => fun _ _ =>
    isTrue (funext (fun s => absurd s.isLt (Nat.not_lt_zero s.val)))
  | n + 1 => fun P Q =>
    let s0 : Fin (n + 1) := ⟨0, Nat.zero_lt_succ n⟩
    if h0 : P s0 = Q s0 then
      let Ptail : LatentPacket n k := fun s => P ⟨s.val + 1, Nat.succ_lt_succ s.isLt⟩
      let Qtail : LatentPacket n k := fun s => Q ⟨s.val + 1, Nat.succ_lt_succ s.isLt⟩
      match @instDecidableEqLatentPacket n k Ptail Qtail with
      | isTrue htail =>
        isTrue (funext (fun ⟨idx, isLt⟩ => by
          cases idx with
          | zero => exact h0
          | succ j => exact congrFun htail ⟨j, Nat.lt_of_succ_lt_succ isLt⟩))
      | isFalse hnetail =>
        isFalse (fun h => hnetail (congrArg (fun (F : LatentPacket (n + 1) k) (s : Fin n) =>
          F ⟨s.val + 1, Nat.succ_lt_succ s.isLt⟩) h))
    else
      isFalse (fun h => h0 (congrFun h s0))

/-- Certified decision for an `L`-slot packet handoff: either emits all `L` quantized `k`-vectors
    (`PassPacket`) or halts fail-closed at the first failing 0-indexed slot (`HaltedSlot`). -/
inductive MultiSlotDecision (L k : Nat) where
  | PassPacket (packet : LatentPacket L k)
  | HaltedSlot (slotIdx : Nat)
  deriving DecidableEq, Repr

/-- Zero-axiom (`[]`) structural boolean equality on `LatentPacket L k`. -/
def packetEqBool {L k : Nat} : LatentPacket L k → LatentPacket L k → Bool :=
  match L with
  | 0 => fun _ _ => true
  | n + 1 => fun P Q =>
    vecEqBool (P ⟨0, Nat.zero_lt_succ n⟩) (Q ⟨0, Nat.zero_lt_succ n⟩) &&
      @packetEqBool n k
        (fun s => P ⟨s.val + 1, Nat.succ_lt_succ s.isLt⟩)
        (fun s => Q ⟨s.val + 1, Nat.succ_lt_succ s.isLt⟩)
termination_by structural L

/-- Zero-axiom (`[]`) structural boolean equality on `MultiSlotDecision L k`. -/
def multiSlotDecisionEqBool {L k : Nat} (d1 d2 : MultiSlotDecision L k) : Bool :=
  match d1 with
  | .PassPacket p1 =>
    match d2 with
    | .PassPacket p2 => packetEqBool p1 p2
    | .HaltedSlot _ => false
  | .HaltedSlot idx1 =>
    match d2 with
    | .PassPacket _ => false
    | .HaltedSlot idx2 => decide (idx1 = idx2)

/-- Projects `L` ambient hidden states `Z : Fin L → Vec d` slotwise onto `Qᵀ (Z slot)`. -/
def projectPacket {L d k : Nat} (Q : Mat d k) (Z : Fin L → Vec d) : LatentPacket L k :=
  fun slot => projectSubspace Q (Z slot)

/-- Quantizes each slot of `U : LatentPacket L k` at Euclidean lattice step `q`. -/
def quantizePacket {L k : Nat} (q : Int) (U : LatentPacket L k) : LatentPacket L k :=
  fun slot => quantizeVec q (U slot)

/-- Slotwise difference `U - V` of two `L`-slot packets. -/
def packetSub {L k : Nat} (U V : LatentPacket L k) : LatentPacket L k :=
  fun slot => vecSub (U slot) (V slot)

/-- Total `ℓ₁` norm `∑_{slot=0}^{L-1} ‖U slot‖₁` of an `L`-slot packet. -/
def packetL1Norm {L k : Nat} (U : LatentPacket L k) : Int :=
  finSum L (fun slot => l1Norm (U slot))

/-- Multi-slot `ℓ₁` rollout drift at horizon `t : Nat` between `L`-slot ambient transition `T1`
    projected by `proj` and canonical `L`-slot concept transition `Tc`. -/
def packetL1Drift {L d k : Nat}
    (proj : Vec d → Vec k)
    (T1 : (Fin L → Vec d) → (Fin L → Vec d))
    (Tc : LatentPacket L k → LatentPacket L k)
    (t : Nat) (Z0 : Fin L → Vec d) : Int :=
  packetL1Norm
    (packetSub
      (fun slot => proj (iterate T1 t Z0 slot))
      (iterate Tc t (fun slot => proj (Z0 slot))))

/-! ## 1. Constructive Multi-Slot Finite Codebook Enumeration -/

/-- Prepends `head : Int` onto `tail : Vec k` to form `Vec (k + 1)`. -/
def consVecBus {k : Nat} (head : Int) (tail : Vec k) : Vec (k + 1) :=
  fun i =>
    if h : i.val = 0 then head
    else tail ⟨i.val - 1, by omega⟩

/-- Prepends `head : Vec k` onto `tail : LatentPacket L k` to form `LatentPacket (L + 1) k`. -/
def consSlot {L k : Nat} (head : Vec k) (tail : LatentPacket L k) : LatentPacket (L + 1) k :=
  fun s =>
    if h : s.val = 0 then head
    else tail ⟨s.val - 1, by omega⟩

/-- Ascending integer range `[start, start + 1, ..., start + m - 1]` of exact length `m`. -/
def intRangeFrom (start : Int) : Nat → List Int
  | 0 => []
  | m + 1 => start :: intRangeFrom (start + 1) m

/-- Symmetric integer range `[-n, -(n-1), ..., 0, ..., n]` of exact length `2 * n + 1`. -/
def symRange (n : Nat) : List Int :=
  intRangeFrom (-(n : Int)) (2 * n + 1)

private def concatMapBus {α β : Type} (f : α → List β) : List α → List β
  | [] => []
  | a :: as => f a ++ concatMapBus f as

/-- Constructive enumeration of all `(2 * n + 1) ^ k` vectors in `[-n, n]^k`. -/
def enumBoxVecs (n : Nat) : (k : Nat) → List (Vec k)
  | 0 => [fun i => absurd i.isLt (Nat.not_lt_zero i.val)]
  | k + 1 =>
    concatMapBus (fun head => List.map (consVecBus head) (enumBoxVecs n k)) (symRange n)

/-- Constructive enumeration of all `(2 * n + 1) ^ (L * k)` multi-slot packets in `[-n, n]^{L × k}`. -/
def enumBoxPackets (n : Nat) : (L k : Nat) → List (LatentPacket L k)
  | 0, _ => [fun s => absurd s.isLt (Nat.not_lt_zero s.val)]
  | L + 1, k =>
    concatMapBus (fun headSlot => List.map (consSlot headSlot) (enumBoxPackets n L k))
      (enumBoxVecs n k)

private theorem intRangeFrom_length (start : Int) : ∀ m : Nat, (intRangeFrom start m).length = m
  | 0 => rfl
  | m + 1 => by
    simp only [intRangeFrom, List.length_cons, intRangeFrom_length (start + 1) m]

private theorem mem_intRangeFrom_offset (start : Int) :
    ∀ (m idx : Nat), idx < m → (start + (idx : Int)) ∈ intRangeFrom start m
  | 0, _, h => absurd h (Nat.not_lt_zero _)
  | m + 1, 0, _ => by
    simp only [intRangeFrom]
    have h0 : start + ((0 : Nat) : Int) = start := by omega
    rw [h0]
    exact List.Mem.head _
  | m + 1, idx + 1, h => by
    simp only [intRangeFrom]
    have hEq : start + ((idx + 1 : Nat) : Int) = (start + 1) + (idx : Int) := by omega
    rw [hEq]
    exact List.Mem.tail start
      (mem_intRangeFrom_offset (start + 1) m idx (Nat.lt_of_succ_lt_succ h))

theorem symRange_length (n : Nat) : (symRange n).length = 2 * n + 1 :=
  intRangeFrom_length (-(n : Int)) (2 * n + 1)

theorem mem_symRange {n : Nat} {x : Int}
    (hlo : -(n : Int) ≤ x) (hhi : x ≤ (n : Int)) :
    x ∈ symRange n := by
  unfold symRange
  let idx := (x + (n : Int)).toNat
  have hnn : 0 ≤ x + (n : Int) := by omega
  have hcast : (idx : Int) = x + (n : Int) := Int.toNat_of_nonneg hnn
  have hlt : idx < 2 * n + 1 := by omega
  have hmem := mem_intRangeFrom_offset (-(n : Int)) (2 * n + 1) idx hlt
  have hsum : -(n : Int) + (idx : Int) = x := by omega
  rw [hsum] at hmem
  exact hmem

private theorem concatMapBus_length {α β : Type} (f : α → List β) (c : Nat) :
    ∀ (xs : List α), (∀ a ∈ xs, (f a).length = c) → (concatMapBus f xs).length = xs.length * c
  | [], _ => by simp only [concatMapBus, List.length_nil, Nat.zero_mul]
  | a :: as, hlen => by
    simp only [concatMapBus, List.length_append, List.length_cons]
    have ha : (f a).length = c := hlen a (List.Mem.head as)
    have has : (concatMapBus f as).length = as.length * c :=
      concatMapBus_length f c as (fun x hx => hlen x (List.Mem.tail a hx))
    rw [ha, has, Nat.add_mul, Nat.one_mul, Nat.add_comm c (as.length * c)]

private theorem mem_concatMapBus {α β : Type} (f : α → List β) :
    ∀ {xs : List α} {a : α} {b : β}, a ∈ xs → b ∈ f a → b ∈ concatMapBus f xs
  | _ :: _, _, _, List.Mem.head _, hb => by
    simp only [concatMapBus]
    exact List.mem_append_left _ hb
  | _ :: _, _, _, List.Mem.tail _ ha', hb => by
    simp only [concatMapBus]
    exact List.mem_append_right _ (mem_concatMapBus f ha' hb)

private theorem nat_pow_add (b : Nat) : ∀ (a c : Nat), b ^ (a + c) = b ^ a * b ^ c
  | a, 0 => by simp only [Nat.add_zero, Nat.pow_zero, Nat.mul_one]
  | a, c + 1 => by
    rw [Nat.add_succ, Nat.pow_succ, Nat.pow_succ, nat_pow_add b a c, Nat.mul_assoc]

theorem enumBoxVecs_length (n : Nat) :
    ∀ k : Nat, (enumBoxVecs n k).length = (2 * n + 1) ^ k
  | 0 => rfl
  | k + 1 => by
    unfold enumBoxVecs
    rw [concatMapBus_length
          (fun head => List.map (consVecBus head) (enumBoxVecs n k))
          ((2 * n + 1) ^ k)
          (symRange n)
          (fun _ _ => by rw [List.length_map, enumBoxVecs_length n k])]
    rw [symRange_length n, Nat.pow_succ, Nat.mul_comm (2 * n + 1) ((2 * n + 1) ^ k)]

theorem mem_enumBoxVecs (n : Nat) :
    ∀ {k : Nat} (u : Vec k),
      (∀ j : Fin k, -(n : Int) ≤ u j ∧ u j ≤ (n : Int)) →
      u ∈ enumBoxVecs n k
  | 0, u, _ => by
    unfold enumBoxVecs
    have hEq : u = (fun i => absurd i.isLt (Nat.not_lt_zero i.val)) := by
      funext i
      exact absurd i.isLt (Nat.not_lt_zero i.val)
    rw [hEq]
    exact List.Mem.head []
  | k + 1, u, hBounds => by
    unfold enumBoxVecs
    let i0 : Fin (k + 1) := ⟨0, Nat.zero_lt_succ k⟩
    let uTail : Vec k := fun j => u ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩
    rcases hBounds i0 with ⟨h0_lo, h0_hi⟩
    have hHeadMem : u i0 ∈ symRange n := mem_symRange h0_lo h0_hi
    have hTailMem : uTail ∈ enumBoxVecs n k :=
      mem_enumBoxVecs n uTail (fun j => hBounds ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩)
    have hMapMem :
        consVecBus (u i0) uTail ∈ List.map (consVecBus (u i0)) (enumBoxVecs n k) :=
      List.mem_map_of_mem hTailMem
    have hConsEq : consVecBus (u i0) uTail = u := by
      funext ⟨idx, isLt⟩
      cases idx with
      | zero => rfl
      | succ r =>
        unfold consVecBus
        split
        · next h => exact absurd h (Nat.succ_ne_zero r)
        · rfl
    rw [← hConsEq]
    exact mem_concatMapBus _ hHeadMem hMapMem

theorem enumBoxPackets_length (n : Nat) :
    ∀ (L k : Nat), (enumBoxPackets n L k).length = (2 * n + 1) ^ (L * k)
  | 0, k => by
    unfold enumBoxPackets
    simp only [List.length_singleton, Nat.zero_mul, Nat.pow_zero]
  | L + 1, k => by
    unfold enumBoxPackets
    rw [concatMapBus_length
          (fun headSlot => List.map (consSlot headSlot) (enumBoxPackets n L k))
          ((2 * n + 1) ^ (L * k))
          (enumBoxVecs n k)
          (fun _ _ => by rw [List.length_map, enumBoxPackets_length n L k])]
    rw [enumBoxVecs_length n k, Nat.succ_mul L k, nat_pow_add (2 * n + 1) (L * k) k,
        Nat.mul_comm ((2 * n + 1) ^ k) ((2 * n + 1) ^ (L * k))]

theorem mem_enumBoxPackets (n : Nat) :
    ∀ {L k : Nat} (P : LatentPacket L k),
      (∀ (slot : Fin L) (j : Fin k), -(n : Int) ≤ P slot j ∧ P slot j ≤ (n : Int)) →
      P ∈ enumBoxPackets n L k
  | 0, _, P, _ => by
    unfold enumBoxPackets
    have hEq : P = (fun s => absurd s.isLt (Nat.not_lt_zero s.val)) := by
      funext s
      exact absurd s.isLt (Nat.not_lt_zero s.val)
    rw [hEq]
    exact List.Mem.head []
  | L + 1, k, P, hBounds => by
    unfold enumBoxPackets
    let s0 : Fin (L + 1) := ⟨0, Nat.zero_lt_succ L⟩
    let PTail : LatentPacket L k := fun s => P ⟨s.val + 1, Nat.succ_lt_succ s.isLt⟩
    have hHeadMem : P s0 ∈ enumBoxVecs n k :=
      mem_enumBoxVecs n (P s0) (fun j => hBounds s0 j)
    have hTailMem : PTail ∈ enumBoxPackets n L k :=
      mem_enumBoxPackets n PTail
        (fun s j => hBounds ⟨s.val + 1, Nat.succ_lt_succ s.isLt⟩ j)
    have hMapMem :
        consSlot (P s0) PTail ∈ List.map (consSlot (P s0)) (enumBoxPackets n L k) :=
      List.mem_map_of_mem hTailMem
    have hConsEq : consSlot (P s0) PTail = P := by
      funext ⟨idx, isLt⟩
      cases idx with
      | zero => rfl
      | succ r =>
        unfold consSlot
        split
        · next h => exact absurd h (Nat.succ_ne_zero r)
        · rfl
    rw [← hConsEq]
    exact mem_concatMapBus _ hHeadMem hMapMem

private theorem ediv_nonneg_of_nonneg_pos {B q : Int} (hB : 0 ≤ B) (hq : 0 < q) :
    0 ≤ B / q := by
  have hdiv : q * (B / q) + B % q = B := Int.mul_ediv_add_emod B q
  have hmod_lt : B % q < q := Int.emod_lt_of_pos B hq
  if hnn : 0 ≤ B / q then
    exact hnn
  else
    have hstep : 0 ≤ -(B / q) - 1 := by omega
    have hq_nn : 0 ≤ q := by omega
    have hprod : 0 ≤ q * (-(B / q) - 1) := Int.mul_nonneg hq_nn hstep
    rw [Int.mul_sub, Int.mul_neg, Int.mul_one] at hprod
    exact absurd hprod (by omega)

private theorem quantizeCoord_in_sym_box {B q x : Int}
    (hB : 0 ≤ B) (hq : 0 < q)
    (hlo : -(q * (B / q)) ≤ x) (hhi : x ≤ B) :
    -((B / q).toNat : Int) ≤ quantizeCoord q x ∧
      quantizeCoord q x ≤ ((B / q).toNat : Int) := by
  unfold Platonic.quantizeCoord Platonic.QuantizedFirewall.quantizeCoord
  have hq_ne : q ≠ 0 := by omega
  have hq_nn : 0 ≤ q := by omega
  have hd_nn : 0 ≤ B / q := ediv_nonneg_of_nonneg_pos hB hq
  have hcast : ((B / q).toNat : Int) = B / q := Int.toNat_of_nonneg hd_nn
  rw [hcast]
  have hx_div : q * (x / q) + x % q = x := Int.mul_ediv_add_emod x q
  have hx_mod_nn : 0 ≤ x % q := Int.emod_nonneg x hq_ne
  have hx_mod_lt : x % q < q := Int.emod_lt_of_pos x hq
  have hB_div : q * (B / q) + B % q = B := Int.mul_ediv_add_emod B q
  have hB_mod_lt : B % q < q := Int.emod_lt_of_pos B hq
  refine ⟨?_, ?_⟩
  · if hlt : x / q < -(B / q) then
      have hstep : 0 ≤ -(B / q) - (x / q) - 1 := by omega
      have hprod : 0 ≤ q * (-(B / q) - (x / q) - 1) := Int.mul_nonneg hq_nn hstep
      rw [Int.mul_sub, Int.mul_sub, Int.mul_neg, Int.mul_one] at hprod
      have _ := hlo
      exact absurd hprod (by omega)
    else
      omega
  · if hgt : B / q < x / q then
      have hstep : 0 ≤ (x / q) - (B / q) - 1 := by omega
      have hprod : 0 ≤ q * ((x / q) - (B / q) - 1) := Int.mul_nonneg hq_nn hstep
      rw [Int.mul_sub, Int.mul_sub, Int.mul_one] at hprod
      have _ := hhi
      have _ := hx_mod_nn
      exact absurd hprod (by omega)
    else
      omega

/-- **Headline (`multislot_box_finite_codebook_bound`):**
    For `0 ≤ B` and `0 < q` with per-coordinate radius `n := (B / q).toNat`: the list
    `enumBoxPackets n L k` has length `(2 * n + 1) ^ (L * k)`, and it contains
    `quantizePacket q U` for every `L`-slot packet `U` with all coordinates in
    `[-(q · ⌊B/q⌋), B]`. So at most `(2n + 1)^{L k}` distinct quantized packets arise from
    packets in that box. This is a counting fact under the box hypothesis `hBox`; the theorem
    states nothing about a channel, an adversary, or bits. -/
theorem multislot_box_finite_codebook_bound {L k : Nat}
    (B q : Int) (U : LatentPacket L k)
    (hB : 0 ≤ B)
    (hq : 0 < q)
    (hBox : ∀ (slot : Fin L) (j : Fin k), -(q * (B / q)) ≤ U slot j ∧ U slot j ≤ B) :
    let n := (B / q).toNat
    (enumBoxPackets n L k).length = (2 * n + 1) ^ (L * k) ∧
      quantizePacket q U ∈ enumBoxPackets n L k := by
  dsimp only
  refine ⟨enumBoxPackets_length (B / q).toNat L k, ?_⟩
  apply mem_enumBoxPackets (B / q).toNat (quantizePacket q U)
  intro slot j
  rcases hBox slot j with ⟨hlo, hhi⟩
  exact quantizeCoord_in_sym_box hB hq hlo hhi

/-- Grid-aligned corollary (`B % q = 0`) over the symmetric box `[-B, B]^{L × k}`. -/
theorem multislot_aligned_box_finite_codebook_bound {L k : Nat}
    (B q : Int) (U : LatentPacket L k)
    (hB : 0 ≤ B)
    (hq : 0 < q)
    (hAligned : B % q = 0)
    (hBox : ∀ (slot : Fin L) (j : Fin k), -B ≤ U slot j ∧ U slot j ≤ B) :
    let n := (B / q).toNat
    (enumBoxPackets n L k).length = (2 * n + 1) ^ (L * k) ∧
      quantizePacket q U ∈ enumBoxPackets n L k := by
  have hDiv : q * (B / q) = B := by
    have hEq := Int.mul_ediv_add_emod B q
    rw [hAligned, Int.add_zero] at hEq
    exact hEq
  apply multislot_box_finite_codebook_bound B q U hB hq
  intro slot j
  rw [hDiv]
  exact hBox slot j

/-! ## 2. Multi-Slot Invariance under Null-Space & Within-Cell Perturbations -/

/-- **Headline (`multislot_packet_invariant_under_kernel_and_cell_margin`):**
    Hypotheses, for every `slot : Fin L`: `0 < q`; `Vnull slot ∈ ker(Qᵀ)` (`hNull`); each
    coordinate of `projectSubspace Q (Z slot)` lies inside the cell `cell slot` with margin
    `margin` (`hCell`); and each coordinate of `projectSubspace Q (Vsub slot)` has absolute value
    at most `margin` (`hSub`). Conclusion: for `Z' slot := Z slot + α_slot · Vnull slot + Vsub slot`,
    `quantizePacket q (projectPacket Q Z') = quantizePacket q (projectPacket Q Z)`.
    This is slotwise invariance of the quantized projection under those two hypotheses. A
    perturbation whose projection exceeds the margin is not covered, and the theorem says
    nothing about the residual test or about an adversary. -/
theorem multislot_packet_invariant_under_kernel_and_cell_margin {L d k : Nat}
    (Q : Mat d k) (q margin : Int)
    (Z Vnull Vsub : Fin L → Vec d)
    (alpha : Fin L → Int)
    (cell : LatentPacket L k)
    (hq : 0 < q)
    (hNull : ∀ slot : Fin L, matVec (transpose Q) (Vnull slot) = zeroVec k)
    (hCell : ∀ (slot : Fin L) (i : Fin k),
      q * cell slot i + margin ≤ projectSubspace Q (Z slot) i ∧
      projectSubspace Q (Z slot) i + margin < q * (cell slot i + 1))
    (hSub : ∀ (slot : Fin L) (i : Fin k),
      intAbs (projectSubspace Q (Vsub slot) i) ≤ margin) :
    quantizePacket q
      (projectPacket Q (fun slot =>
        vecAdd (vecAdd (Z slot) (vecScale (alpha slot) (Vnull slot))) (Vsub slot))) =
      quantizePacket q (projectPacket Q Z) := by
  funext slot
  unfold quantizePacket projectPacket
  have hProjAdd :
      projectSubspace Q
        (vecAdd (vecAdd (Z slot) (vecScale (alpha slot) (Vnull slot))) (Vsub slot)) =
        vecAdd
          (projectSubspace Q (vecAdd (Z slot) (vecScale (alpha slot) (Vnull slot))))
          (projectSubspace Q (Vsub slot)) :=
    matVec_add (transpose Q) _ (Vsub slot)
  have hNullKill :
      projectSubspace Q (vecAdd (Z slot) (vecScale (alpha slot) (Vnull slot))) =
        projectSubspace Q (Z slot) :=
    projection_invariant_under_kernel_perturbation Q (Z slot) (Vnull slot) (hNull slot) (alpha slot)
  rw [hProjAdd, hNullKill]
  exact quantized_code_invariant_within_cell_margin
    q margin (projectSubspace Q (Z slot)) (projectSubspace Q (Vsub slot)) (cell slot)
    hq (hCell slot) (hSub slot)

/-! ## 3. Horizon-Uniform Multi-Slot Contractive Rollout Bound -/

private theorem finSum_le_bus {d : Nat} (f g : Fin d → Int) (h : ∀ i, f i ≤ g i) :
    finSum d f ≤ finSum d g := by
  induction d with
  | zero =>
    unfold finSum
    omega
  | succ n ih =>
    unfold finSum
    exact Int.add_le_add
      (h ⟨0, Nat.zero_lt_succ n⟩)
      (ih (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
          (fun i => g ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
          (fun i => h ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩))

private theorem finSum_add_bus {d : Nat} (f g : Fin d → Int) :
    finSum d (fun i => f i + g i) = finSum d f + finSum d g := by
  induction d with
  | zero => rfl
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
           (fun i => g ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)]
    omega

private theorem finSum_const_bus (d : Nat) (c : Int) :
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

private theorem intAbs_sub_self_bus (x : Int) : Platonic.Bisimulation.intAbs (x - x) = 0 := by
  have h : x - x = 0 := by omega
  rw [h]
  rfl

private theorem intAbs_sub_triangle_bus (a b c : Int) :
    Platonic.Bisimulation.intAbs (a - c) ≤
      Platonic.Bisimulation.intAbs (a - b) + Platonic.Bisimulation.intAbs (b - c) := by
  unfold Platonic.Bisimulation.intAbs
  (repeat split) <;> omega

private theorem l1Norm_self_bus {k : Nat} (u : Vec k) : l1Norm (vecSub u u) = 0 := by
  change finSum k (fun i => Platonic.Bisimulation.intAbs (u i - u i)) = 0
  induction k with
  | zero => rfl
  | succ n ih =>
    simp only [finSum]
    rw [intAbs_sub_self_bus (u ⟨0, Nat.zero_lt_succ n⟩),
        ih (fun i : Fin n => u ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)]
    rfl

private theorem l1Norm_triangle_bus {k : Nat} (u v w : Vec k) :
    l1Norm (vecSub u w) ≤ l1Norm (vecSub u v) + l1Norm (vecSub v w) := by
  change finSum k (fun i => Platonic.Bisimulation.intAbs (u i - w i)) ≤
    finSum k (fun i => Platonic.Bisimulation.intAbs (u i - v i)) +
    finSum k (fun i => Platonic.Bisimulation.intAbs (v i - w i))
  rw [← finSum_add_bus]
  exact finSum_le_bus _ _ (fun i => intAbs_sub_triangle_bus (u i) (v i) (w i))

private theorem packetL1Norm_self {L k : Nat} (U : LatentPacket L k) :
    packetL1Norm (packetSub U U) = 0 := by
  unfold packetL1Norm packetSub
  have h0 : (fun slot : Fin L => l1Norm (vecSub (U slot) (U slot))) = (fun _ => 0) := by
    funext slot
    exact l1Norm_self_bus (U slot)
  rw [h0, finSum_const_bus, Int.mul_zero]

private theorem packetL1Norm_triangle {L k : Nat} (U V W : LatentPacket L k) :
    packetL1Norm (packetSub U W) ≤
      packetL1Norm (packetSub U V) + packetL1Norm (packetSub V W) := by
  unfold packetL1Norm packetSub
  rw [← finSum_add_bus]
  exact finSum_le_bus _ _ (fun slot => l1Norm_triangle_bus (U slot) (V slot) (W slot))

private theorem mul_le_mul_nonneg_left_bus {a b c : Int} (hc : 0 ≤ c) (hab : a ≤ b) :
    c * a ≤ c * b := by
  have hdiff : 0 ≤ b - a := by omega
  have hprod : 0 ≤ c * (b - a) := Int.mul_nonneg hc hdiff
  rw [Int.mul_sub] at hprod
  omega

private theorem nonneg_of_pos_mul_nonneg_bus {q D : Int} (hq : 0 < q) (hprod : 0 ≤ q * D) :
    0 ≤ D := by
  if hD : 0 ≤ D then
    exact hD
  else
    have hneg : 0 < -D := by omega
    have hp : 0 < q * (-D) := Int.mul_pos hq hneg
    rw [Int.mul_neg] at hp
    exact absurd hprod (by omega)

/-- **Headline (`multislot_contractive_rollout_uniform_bound`):**
    Multi-slot analogue of `SphericalBisim.contractive_quantized_uniform_horizon_bound`, for
    `L`-slot rollouts in which `T1` and `Tc` may couple slots. Hypotheses: `0 ≤ deltaSlot`,
    `0 ≤ rhoSlot`, `0 ≤ p < q`; at every state `Z` and slot, the one-step defect is at most
    `deltaSlot` (`hStep`); and for all packets `U`, `V`,
    `q · ‖Tc U - Tc V‖ ≤ p · ‖U - V‖ + L · rhoSlot` in the packet `ℓ₁` norm (`hContr`).
    Conclusion: for **every horizon `t : Nat`** and `Z0`,
    `(q - p) · packetL1Drift proj T1 Tc t Z0 ≤ q · L · deltaSlot + L · rhoSlot`.
    `hStep` and `hContr` are assumptions about the maps at every state: this library does not
    derive them for any particular `T1`, `Tc`, and does not apply the theorem anywhere else. -/
theorem multislot_contractive_rollout_uniform_bound {L d k : Nat}
    (proj : Vec d → Vec k)
    (T1 : (Fin L → Vec d) → (Fin L → Vec d))
    (Tc : LatentPacket L k → LatentPacket L k)
    (deltaSlot p q rhoSlot : Int)
    (hDelta : 0 ≤ deltaSlot)
    (hRho : 0 ≤ rhoSlot)
    (hp : 0 ≤ p)
    (hpq : p < q)
    (hStep : ∀ (Z : Fin L → Vec d) (slot : Fin L),
      l1Norm (vecSub (proj (T1 Z slot)) (Tc (fun s => proj (Z s)) slot)) ≤ deltaSlot)
    (hContr : ∀ U V : LatentPacket L k,
      q * packetL1Norm (packetSub (Tc U) (Tc V)) ≤
        p * packetL1Norm (packetSub U V) + (L : Int) * rhoSlot) :
    ∀ (t : Nat) (Z0 : Fin L → Vec d),
      (q - p) * packetL1Drift proj T1 Tc t Z0 ≤
        q * (L : Int) * deltaSlot + (L : Int) * rhoSlot := by
  have hq_pos : 0 < q := by omega
  have hq_nn : 0 ≤ q := by omega
  have hqp_nn : 0 ≤ q - p := by omega
  have hL_nn : 0 ≤ (L : Int) := Int.natCast_nonneg L
  have hLDelta_nn : 0 ≤ (L : Int) * deltaSlot := Int.mul_nonneg hL_nn hDelta
  have hLRho_nn : 0 ≤ (L : Int) * rhoSlot := Int.mul_nonneg hL_nn hRho
  have hStepSum : ∀ Z : Fin L → Vec d,
      packetL1Norm
        (packetSub (fun s => proj (T1 Z s)) (Tc (fun s => proj (Z s)))) ≤
        (L : Int) * deltaSlot := by
    intro Z
    unfold packetL1Norm packetSub
    rw [← finSum_const_bus L deltaSlot]
    exact finSum_le_bus _ _ (fun slot => hStep Z slot)
  intro t
  induction t with
  | zero =>
    intro Z0
    unfold packetL1Drift
    change (q - p) * packetL1Norm (packetSub (fun s => proj (Z0 s)) (fun s => proj (Z0 s))) ≤ _
    rw [packetL1Norm_self, Int.mul_zero]
    have hqLD_nn : 0 ≤ q * ((L : Int) * deltaSlot) := Int.mul_nonneg hq_nn hLDelta_nn
    rw [← Int.mul_assoc q (L : Int) deltaSlot] at hqLD_nn
    omega
  | succ n ih =>
    intro Z0
    let Zn := iterate T1 n Z0
    let Un : LatentPacket L k := fun s => proj (Zn s)
    let Vn : LatentPacket L k := iterate Tc n (fun s => proj (Z0 s))
    let En1 : Int :=
      packetL1Norm (packetSub (fun s => proj (T1 Zn s)) (Tc Vn))
    change (q - p) * En1 ≤ q * (L : Int) * deltaSlot + (L : Int) * rhoSlot
    have htri :
        En1 ≤
          packetL1Norm (packetSub (fun s => proj (T1 Zn s)) (Tc Un)) +
            packetL1Norm (packetSub (Tc Un) (Tc Vn)) :=
      packetL1Norm_triangle (fun s => proj (T1 Zn s)) (Tc Un) (Tc Vn)
    have h1 :
        En1 ≤ (L : Int) * deltaSlot + packetL1Norm (packetSub (Tc Un) (Tc Vn)) :=
      Int.le_trans htri (Int.add_le_add_right (hStepSum Zn) _)
    have hq_en1 :
        q * En1 ≤
          q * ((L : Int) * deltaSlot + packetL1Norm (packetSub (Tc Un) (Tc Vn))) :=
      mul_le_mul_nonneg_left_bus hq_nn h1
    rw [Int.mul_add, ← Int.mul_assoc q (L : Int) deltaSlot] at hq_en1
    have hcontr_n :
        q * packetL1Norm (packetSub (Tc Un) (Tc Vn)) ≤
          p * packetL1Norm (packetSub Un Vn) + (L : Int) * rhoSlot :=
      hContr Un Vn
    let Bnd := q * (L : Int) * deltaSlot + (L : Int) * rhoSlot
    have hq_step : q * En1 ≤ Bnd + p * packetL1Norm (packetSub Un Vn) := by
      have _ := hq_en1
      have _ := hcontr_n
      change q * En1 ≤ (q * (L : Int) * deltaSlot + (L : Int) * rhoSlot) + _
      omega
    have hqp_mul :
        (q - p) * (q * En1) ≤
          (q - p) * (Bnd + p * packetL1Norm (packetSub Un Vn)) :=
      mul_le_mul_nonneg_left_bus hqp_nn hq_step
    rw [Int.mul_add] at hqp_mul
    have hcomm_p :
        (q - p) * (p * packetL1Norm (packetSub Un Vn)) =
          p * ((q - p) * packetL1Norm (packetSub Un Vn)) := by
      rw [← Int.mul_assoc (q - p) p _, Int.mul_comm (q - p) p, Int.mul_assoc p (q - p) _]
    rw [hcomm_p] at hqp_mul
    have hp_ih : p * ((q - p) * packetL1Norm (packetSub Un Vn)) ≤ p * Bnd :=
      mul_le_mul_nonneg_left_bus hp (ih Z0)
    have hcomb : (q - p) * (q * En1) ≤ (q - p) * Bnd + p * Bnd :=
      Int.le_trans hqp_mul (Int.add_le_add_left hp_ih _)
    have hsum_q : (q - p) * Bnd + p * Bnd = q * Bnd := by
      rw [← Int.add_mul]
      have hqp_add : (q - p) + p = q := by omega
      rw [hqp_add]
    have hlhs_q : (q - p) * (q * En1) = q * ((q - p) * En1) := by
      rw [← Int.mul_assoc (q - p) q _, Int.mul_comm (q - p) q, Int.mul_assoc q (q - p) _]
    rw [hsum_q, hlhs_q] at hcomb
    have hprod_nn : 0 ≤ q * (Bnd - (q - p) * En1) := by
      rw [Int.mul_sub]
      omega
    have _ : 0 ≤ Bnd - (q - p) * En1 :=
      nonneg_of_pos_mul_nonneg_bus hq_pos hprod_nn
    change (q - p) * En1 ≤ Bnd
    omega

/-! ## 4. Canonical & `FastEval` (`collectAxioms == []`) Multi-Slot Mahalanobis Evaluators -/

/-- Canonical single-slot quantized Mahalanobis + null-space check on `z₂ : Vec d₂`. -/
def evalSingleSlot {d2 r k : Nat}
    (Q : Mat d2 k) (W : Mat r k) (h : Vec k) (g : Vec r)
    (s sMah q tau epsMahSq epsIsoSq epsNullSq : Int)
    (z2 : Vec d2) : Option (Vec k) :=
  if ¬ (NullResidualSq s Q z2 ≤ epsNullSq) then
    none
  else
    let u2 := projectSubspace Q z2
    let code := quantizeVec q u2
    let mEff := dot h (vecScale q code) - q * l1Norm h - tau
    let rH := dualDecompResidual sMah W h g
    if (decide (0 < q ∧ 0 ≤ mEff) &&
        twoTermSqrtFreeCert (normSq g * epsMahSq) (normSq rH * epsIsoSq) (sMah * mEff)) = true then
      some code
    else
      none

private def evalSlotsCanonAux {d2 r k : Nat}
    (Q : Mat d2 k) (W : Mat r k) :
    (L : Nat) →
    (H : Mat L k) → (G : Mat L r) →
    (s sMah q : Int) → (tau : Vec L) →
    (epsMahSq epsIsoSq epsNullSq : Int) →
    (Z2 : Fin L → Vec d2) → (offset : Nat) → MultiSlotDecision L k
  | 0, _, _, _, _, _, _, _, _, _, _, _ =>
    MultiSlotDecision.PassPacket (fun slot => absurd slot.isLt (Nat.not_lt_zero slot.val))
  | n + 1, H, G, s, sMah, q, tau, epsMahSq, epsIsoSq, epsNullSq, Z2, offset =>
    let i0 : Fin (n + 1) := ⟨0, Nat.zero_lt_succ n⟩
    match evalSingleSlot Q W (H i0) (G i0) s sMah q (tau i0) epsMahSq epsIsoSq epsNullSq (Z2 i0) with
    | none => MultiSlotDecision.HaltedSlot offset
    | some code0 =>
      let Htail : Mat n k := fun i => H ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩
      let Gtail : Mat n r := fun i => G ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩
      let tauTail : Vec n := fun i => tau ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩
      let Z2Tail : Fin n → Vec d2 := fun i => Z2 ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩
      match evalSlotsCanonAux Q W n Htail Gtail s sMah q tauTail
          epsMahSq epsIsoSq epsNullSq Z2Tail (offset + 1) with
      | .HaltedSlot haltedIdx => MultiSlotDecision.HaltedSlot haltedIdx
      | .PassPacket tailPkt => MultiSlotDecision.PassPacket (consSlot code0 tailPkt)

/-- Canonical `L`-slot quantized Mahalanobis + null-space firewall evaluator. -/
def evaluateMultiSlotMahalanobis {L d2 r k : Nat}
    (Q : Mat d2 k) (W : Mat r k) (H : Mat L k) (G : Mat L r)
    (s sMah q : Int) (tau : Vec L)
    (epsMahSq epsIsoSq epsNullSq : Int)
    (Z2 : Fin L → Vec d2) : MultiSlotDecision L k :=
  evalSlotsCanonAux Q W L H G s sMah q tau epsMahSq epsIsoSq epsNullSq Z2 0

/-- List-backed `L`-slot decision returned by `fastEvaluateMultiSlotMahalanobis`. -/
inductive FastMultiSlotDecision where
  | PassPacket (packet : List (List Int))
  | HaltedSlot (slotIdx : Nat)
  deriving DecidableEq, Repr

/-- Canonical `LatentPacket L k` view of `rows : List (List Int)`. -/
def packetOfLists (L k : Nat) (rows : List (List Int)) : LatentPacket L k :=
  fun slot => vecOfList k (listGetRow rows slot.val)

/-- Canonical `MultiSlotDecision L k` view of `FastMultiSlotDecision`. -/
def multiSlotDecisionOfFast (L k : Nat) : FastMultiSlotDecision → MultiSlotDecision L k
  | .PassPacket rows => .PassPacket (packetOfLists L k rows)
  | .HaltedSlot idx => .HaltedSlot idx

/-- Zero-axiom (`[]`) structural boolean equality on `List (List Int)` packets. -/
def listPacketEqBool (p1 : List (List Int)) : List (List Int) → Bool :=
  match p1 with
  | [] => fun p2 =>
    match p2 with
    | [] => true
    | _ :: _ => false
  | r1 :: rs1 => fun p2 =>
    match p2 with
    | [] => false
    | r2 :: rs2 => listEqBool r1 r2 && listPacketEqBool rs1 rs2
termination_by structural p1

/-- Zero-axiom (`[]`) structural boolean equality on `FastMultiSlotDecision`. -/
def fastMultiSlotDecisionEqBool (d1 d2 : FastMultiSlotDecision) : Bool :=
  match d1 with
  | .PassPacket p1 =>
    match d2 with
    | .PassPacket p2 => listPacketEqBool p1 p2
    | .HaltedSlot _ => false
  | .HaltedSlot idx1 =>
    match d2 with
    | .PassPacket _ => false
    | .HaltedSlot idx2 => decide (idx1 = idx2)

private def strictNatBus {α : Type} (v : Nat) (k : Nat → α) : α :=
  Nat.casesOn v (k 0) (fun m => k (Nat.succ m))

private def headIntBus (xs : List Int) : Int :=
  List.casesOn xs 0 fun h _ => h

private def tailIntBus (xs : List Int) : List Int :=
  List.casesOn xs [] fun _ t => t

private def busDotTail (z : List Int) : List Int → Int → Int :=
  match z with
  | [] => fun _ acc => acc
  | zv :: zn => fun c acc =>
    match c with
    | [] => acc
    | q :: cn => busDotTail zn cn (Int.add acc (Int.mul q zv))
termination_by structural z

private inductive M8N where
  | mk (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
       (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)

private def m8nEmpty : M8N :=
  M8N.mk [] [] [] [] [] [] [] [] [] 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0

private def mkStrictM8N (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat) : M8N :=
  strictNatBus p0 fun p0 => strictNatBus n0 fun n0 =>
  strictNatBus p1 fun p1 => strictNatBus n1 fun n1 =>
  strictNatBus p2 fun p2 => strictNatBus n2 fun n2 =>
  strictNatBus p3 fun p3 => strictNatBus n3 fun n3 =>
  strictNatBus p4 fun p4 => strictNatBus n4 fun n4 =>
  strictNatBus p5 fun p5 => strictNatBus n5 fun n5 =>
  strictNatBus p6 fun p6 => strictNatBus n6 fun n6 =>
  strictNatBus p7 fun p7 => strictNatBus n7 fun n7 =>
    M8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7

private def stepPosM8 (az : Nat) (q : Int) (p n : Nat) (k : Nat → Nat → M8N) : M8N :=
  Int.casesOn q
    (fun aq => k (Nat.add p (Nat.mul az aq)) n)
    (fun aq => k p (Nat.add n (Nat.mul az (Nat.succ aq))))

private def stepNegM8 (az1 : Nat) (q : Int) (p n : Nat) (k : Nat → Nat → M8N) : M8N :=
  Int.casesOn q
    (fun aq => k p (Nat.add n (Nat.mul az1 aq)))
    (fun aq => k (Nat.add p (Nat.mul az1 (Nat.succ aq))) n)

private def m8nStep1Raw (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → M8N) : M8N :=
  List.casesOn z (mkStrictM8N [] [] [] [] [] [] [] [] [] p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7) fun zv zn =>
  List.casesOn c0 m8nEmpty fun q0 c0n =>
  List.casesOn c1 m8nEmpty fun q1 c1n =>
  List.casesOn c2 m8nEmpty fun q2 c2n =>
  List.casesOn c3 m8nEmpty fun q3 c3n =>
  List.casesOn c4 m8nEmpty fun q4 c4n =>
  List.casesOn c5 m8nEmpty fun q5 c5n =>
  List.casesOn c6 m8nEmpty fun q6 c6n =>
  List.casesOn c7 m8nEmpty fun q7 c7n =>
  Int.casesOn zv
    (fun az =>
      stepPosM8 az q0 p0 n0 fun p0 n0 =>
      stepPosM8 az q1 p1 n1 fun p1 n1 =>
      stepPosM8 az q2 p2 n2 fun p2 n2 =>
      stepPosM8 az q3 p3 n3 fun p3 n3 =>
      stepPosM8 az q4 p4 n4 fun p4 n4 =>
      stepPosM8 az q5 p5 n5 fun p5 n5 =>
      stepPosM8 az q6 p6 n6 fun p6 n6 =>
      stepPosM8 az q7 p7 n7 fun p7 n7 =>
        k zn c0n c1n c2n c3n c4n c5n c6n c7n p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
    (fun az =>
      let az1 := Nat.succ az
      stepNegM8 az1 q0 p0 n0 fun p0 n0 =>
      stepNegM8 az1 q1 p1 n1 fun p1 n1 =>
      stepNegM8 az1 q2 p2 n2 fun p2 n2 =>
      stepNegM8 az1 q3 p3 n3 fun p3 n3 =>
      stepNegM8 az1 q4 p4 n4 fun p4 n4 =>
      stepNegM8 az1 q5 p5 n5 fun p5 n5 =>
      stepNegM8 az1 q6 p6 n6 fun p6 n6 =>
      stepNegM8 az1 q7 p7 n7 fun p7 n7 =>
        k zn c0n c1n c2n c3n c4n c5n c6n c7n p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)

private def m8nStep2Raw (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → M8N) : M8N :=
  m8nStep1Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7
    fun z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
      m8nStep1Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 k

private def m8nStep4Raw (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → M8N) : M8N :=
  m8nStep2Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7
    fun z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
      m8nStep2Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 k

private def m8nStep8 (st : M8N) : M8N :=
  M8N.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
    m8nStep4Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7
      fun z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
        m8nStep4Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 mkStrictM8N

private def chainM8N (f g : M8N → M8N) (st : M8N) : M8N :=
  M8N.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
    List.casesOn z (M8N.mk [] [] [] [] [] [] [] [] [] p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7) fun zv zn =>
      M8N.casesOn (f (M8N.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7))
        fun zm d0 d1 d2 d3 d4 d5 d6 d7 q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7 =>
          List.casesOn zm (M8N.mk [] [] [] [] [] [] [] [] [] q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7) fun zv2 zmn =>
            g (M8N.mk (zv2 :: zmn) d0 d1 d2 d3 d4 d5 d6 d7 q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7)

private def m8nRun16 (st : M8N) : M8N := chainM8N m8nStep8 m8nStep8 st
private def m8nRun32 (st : M8N) : M8N := chainM8N m8nRun16 m8nRun16 st
private def m8nRun64 (st : M8N) : M8N := chainM8N m8nRun32 m8nRun32 st
private def m8nRun128 (st : M8N) : M8N := chainM8N m8nRun64 m8nRun64 st
private def m8nRun256 (st : M8N) : M8N := chainM8N m8nRun128 m8nRun128 st
private def m8nRun512 (st : M8N) : M8N := chainM8N m8nRun256 m8nRun256 st
private def m8nRun1024 (st : M8N) : M8N := chainM8N m8nRun512 m8nRun512 st
private def m8nRun2048 (st : M8N) : M8N := chainM8N m8nRun1024 m8nRun1024 st
private def m8nRun4096 (st : M8N) : M8N := chainM8N m8nRun2048 m8nRun2048 st

private def busProj (cols : List (List Int)) (z : List Int) : List Int :=
  List.casesOn cols (colMatTransposeVec cols z) fun c0 r1 =>
  List.casesOn r1 (colMatTransposeVec cols z) fun c1 r2 =>
  List.casesOn r2 (colMatTransposeVec cols z) fun c2 r3 =>
  List.casesOn r3 (colMatTransposeVec cols z) fun c3 r4 =>
  List.casesOn r4 (colMatTransposeVec cols z) fun c4 r5 =>
  List.casesOn r5 (colMatTransposeVec cols z) fun c5 r6 =>
  List.casesOn r6 (colMatTransposeVec cols z) fun c6 r7 =>
  List.casesOn r7 (colMatTransposeVec cols z) fun c7 r8 =>
  List.casesOn r8
    (M8N.casesOn (m8nRun4096 (M8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0))
      fun zRem d0 d1 d2 d3 d4 d5 d6 d7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
        forceShortVec [
          busDotTail zRem d0 (Int.subNatNat p0 n0),
          busDotTail zRem d1 (Int.subNatNat p1 n1),
          busDotTail zRem d2 (Int.subNatNat p2 n2),
          busDotTail zRem d3 (Int.subNatNat p3 n3),
          busDotTail zRem d4 (Int.subNatNat p4 n4),
          busDotTail zRem d5 (Int.subNatNat p5 n5),
          busDotTail zRem d6 (Int.subNatNat p6 n6),
          busDotTail zRem d7 (Int.subNatNat p7 n7)
        ])
    fun _ _ => colMatTransposeVec cols z

private inductive NN8 where
  | mk (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Nat)

private def nn8Empty : NN8 :=
  NN8.mk [] [] [] [] [] [] [] [] [] 0

private def mkStrictNN8 (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (v : Nat) : NN8 :=
  strictNatBus v fun a => NN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 a

private def termPN (c x : Int) (p n : Nat) (k : Nat → Nat → NN8) : NN8 :=
  Int.casesOn c
    (fun ac => Int.casesOn x
      (fun ax => k (Nat.add p (Nat.mul ac ax)) n)
      (fun ax => k p (Nat.add n (Nat.mul ac (Nat.succ ax)))))
    (fun ac => Int.casesOn x
      (fun ax => k p (Nat.add n (Nat.mul (Nat.succ ac) ax)))
      (fun ax => k (Nat.add p (Nat.mul (Nat.succ ac) (Nat.succ ax))) n))

private def sqDiffAdd (acc p n : Nat) (k : Nat → NN8) : NN8 :=
  strictNatBus p fun pv =>
  strictNatBus n fun nv =>
  strictNatBus (Nat.add (Nat.sub pv nv) (Nat.sub nv pv)) fun dv =>
    k (Nat.add acc (Nat.mul dv dv))

private def nn8Step1Raw (s2Nat : Nat) (nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Nat → NN8) : NN8 :=
  List.casesOn z (mkStrictNN8 [] [] [] [] [] [] [] [] [] acc) fun zv zn =>
  List.casesOn c0 nn8Empty fun q0 c0n =>
  List.casesOn c1 nn8Empty fun q1 c1n =>
  List.casesOn c2 nn8Empty fun q2 c2n =>
  List.casesOn c3 nn8Empty fun q3 c3n =>
  List.casesOn c4 nn8Empty fun q4 c4n =>
  List.casesOn c5 nn8Empty fun q5 c5n =>
  List.casesOn c6 nn8Empty fun q6 c6n =>
  List.casesOn c7 nn8Empty fun q7 c7n =>
  Int.casesOn zv
    (fun az =>
      termPN nu0 q0 (Nat.mul s2Nat az) 0 fun p n =>
      termPN nu1 q1 p n fun p n =>
      termPN nu2 q2 p n fun p n =>
      termPN nu3 q3 p n fun p n =>
      termPN nu4 q4 p n fun p n =>
      termPN nu5 q5 p n fun p n =>
      termPN nu6 q6 p n fun p n =>
      termPN nu7 q7 p n fun p n =>
      sqDiffAdd acc p n fun accNext =>
        k zn c0n c1n c2n c3n c4n c5n c6n c7n accNext)
    (fun az =>
      termPN nu0 q0 0 (Nat.mul s2Nat (Nat.succ az)) fun p n =>
      termPN nu1 q1 p n fun p n =>
      termPN nu2 q2 p n fun p n =>
      termPN nu3 q3 p n fun p n =>
      termPN nu4 q4 p n fun p n =>
      termPN nu5 q5 p n fun p n =>
      termPN nu6 q6 p n fun p n =>
      termPN nu7 q7 p n fun p n =>
      sqDiffAdd acc p n fun accNext =>
        k zn c0n c1n c2n c3n c4n c5n c6n c7n accNext)

private def nn8Step2Raw (s2Nat : Nat) (nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Nat → NN8) : NN8 :=
  nn8Step1Raw s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 z c0 c1 c2 c3 c4 c5 c6 c7 acc fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    nn8Step1Raw s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 z c0 c1 c2 c3 c4 c5 c6 c7 acc k

private def nn8Step4Raw (s2Nat : Nat) (nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Nat → NN8) : NN8 :=
  nn8Step2Raw s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 z c0 c1 c2 c3 c4 c5 c6 c7 acc fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    nn8Step2Raw s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 z c0 c1 c2 c3 c4 c5 c6 c7 acc k

private def nn8Step8Raw (s2Nat : Nat) (nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Nat → NN8) : NN8 :=
  nn8Step4Raw s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 z c0 c1 c2 c3 c4 c5 c6 c7 acc fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    nn8Step4Raw s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 z c0 c1 c2 c3 c4 c5 c6 c7 acc k

private def nn8Step16 (s2Nat : Nat) (nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 : Int) (st : NN8) : NN8 :=
  NN8.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    nn8Step8Raw s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 z c0 c1 c2 c3 c4 c5 c6 c7 acc fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
      nn8Step8Raw s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 z c0 c1 c2 c3 c4 c5 c6 c7 acc mkStrictNN8

private def chainNN8 (f g : NN8 → NN8) (st : NN8) : NN8 :=
  NN8.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    List.casesOn z (NN8.mk [] [] [] [] [] [] [] [] [] acc) fun zv zn =>
      NN8.casesOn (f (NN8.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 acc))
        fun zm d0 d1 d2 d3 d4 d5 d6 d7 accMid =>
          List.casesOn zm (NN8.mk [] [] [] [] [] [] [] [] [] accMid) fun zv2 zmn =>
            g (NN8.mk (zv2 :: zmn) d0 d1 d2 d3 d4 d5 d6 d7 accMid)

private def nn8Run32 (s2Nat : Nat) (nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 : Int) (st : NN8) : NN8 :=
  chainNN8 (nn8Step16 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) (nn8Step16 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) st
private def nn8Run64 (s2Nat : Nat) (nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 : Int) (st : NN8) : NN8 :=
  chainNN8 (nn8Run32 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) (nn8Run32 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) st
private def nn8Run128 (s2Nat : Nat) (nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 : Int) (st : NN8) : NN8 :=
  chainNN8 (nn8Run64 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) (nn8Run64 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) st
private def nn8Run256 (s2Nat : Nat) (nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 : Int) (st : NN8) : NN8 :=
  chainNN8 (nn8Run128 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) (nn8Run128 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) st
private def nn8Run512 (s2Nat : Nat) (nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 : Int) (st : NN8) : NN8 :=
  chainNN8 (nn8Run256 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) (nn8Run256 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) st
private def nn8Run1024 (s2Nat : Nat) (nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 : Int) (st : NN8) : NN8 :=
  chainNN8 (nn8Run512 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) (nn8Run512 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) st
private def nn8Run2048 (s2Nat : Nat) (nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 : Int) (st : NN8) : NN8 :=
  chainNN8 (nn8Run1024 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) (nn8Run1024 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) st
private def nn8Run4096 (s2Nat : Nat) (nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7 : Int) (st : NN8) : NN8 :=
  chainNN8 (nn8Run2048 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) (nn8Run2048 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7) st

private def nn8SlowTail (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (z : List Int) :
    List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → Int :=
  match z with
  | [] => fun _ _ _ _ _ _ _ _ acc => acc
  | zv :: zn => fun c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    let q0 := headIntBus c0
    let c0n := tailIntBus c0
    let q1 := headIntBus c1
    let c1n := tailIntBus c1
    let q2 := headIntBus c2
    let c2n := tailIntBus c2
    let q3 := headIntBus c3
    let c3n := tailIntBus c3
    let q4 := headIntBus c4
    let c4n := tailIntBus c4
    let q5 := headIntBus c5
    let c5n := tailIntBus c5
    let q6 := headIntBus c6
    let c6n := tailIntBus c6
    let q7 := headIntBus c7
    let c7n := tailIntBus c7
    let r := s2 * zv - (u0 * q0 + u1 * q1 + u2 * q2 + u3 * q3 + u4 * q4 + u5 * q5 + u6 * q6 + u7 * q7)
    nn8SlowTail s2 u0 u1 u2 u3 u4 u5 u6 u7 zn c0n c1n c2n c3n c4n c5n c6n c7n (acc + r * r)
termination_by structural z

private def busNullSq (s : Int) (cols : List (List Int)) (z : List Int) : Int :=
  let u := busProj cols z
  strictNatBus (Nat.mul s.natAbs s.natAbs) fun s2Nat =>
  List.casesOn cols (fastNullResidualSq s cols z) fun c0 r1 =>
  List.casesOn r1 (fastNullResidualSq s cols z) fun c1 r2 =>
  List.casesOn r2 (fastNullResidualSq s cols z) fun c2 r3 =>
  List.casesOn r3 (fastNullResidualSq s cols z) fun c3 r4 =>
  List.casesOn r4 (fastNullResidualSq s cols z) fun c4 r5 =>
  List.casesOn r5 (fastNullResidualSq s cols z) fun c5 r6 =>
  List.casesOn r6 (fastNullResidualSq s cols z) fun c6 r7 =>
  List.casesOn r7 (fastNullResidualSq s cols z) fun c7 r8 =>
  List.casesOn r8
    (List.casesOn u (fastNullResidualSq s cols z) fun u0 w1 =>
     List.casesOn w1 (fastNullResidualSq s cols z) fun u1 w2 =>
     List.casesOn w2 (fastNullResidualSq s cols z) fun u2 w3 =>
     List.casesOn w3 (fastNullResidualSq s cols z) fun u3 w4 =>
     List.casesOn w4 (fastNullResidualSq s cols z) fun u4 w5 =>
     List.casesOn w5 (fastNullResidualSq s cols z) fun u5 w6 =>
     List.casesOn w6 (fastNullResidualSq s cols z) fun u6 w7 =>
     List.casesOn w7 (fastNullResidualSq s cols z) fun u7 w8 =>
     List.casesOn w8
       (strictInt (Int.neg u0) fun nu0 =>
        strictInt (Int.neg u1) fun nu1 =>
        strictInt (Int.neg u2) fun nu2 =>
        strictInt (Int.neg u3) fun nu3 =>
        strictInt (Int.neg u4) fun nu4 =>
        strictInt (Int.neg u5) fun nu5 =>
        strictInt (Int.neg u6) fun nu6 =>
        strictInt (Int.neg u7) fun nu7 =>
        NN8.casesOn
          (nn8Run4096 s2Nat nu0 nu1 nu2 nu3 nu4 nu5 nu6 nu7
            (NN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 0))
          fun zRem d0 d1 d2 d3 d4 d5 d6 d7 acc =>
            nn8SlowTail (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7
              zRem d0 d1 d2 d3 d4 d5 d6 d7 (Int.ofNat acc))
       fun _ _ => fastNullResidualSq s cols z)
    fun _ _ => fastNullResidualSq s cols z

private def busWhitenedResidualSq (wRows pCols qCols : List (List Int)) (z1 z2 : List Int) : Int :=
  let u1 := busProj pCols z1
  let u2 := busProj qCols z2
  let delta := forceShortVec (listSub u1 u2)
  listNormSq (rowMatVec wRows delta)

private def busAlignmentResidualSq (pCols qCols : List (List Int)) (z1 z2 : List Int) : Int :=
  let u1 := busProj pCols z1
  let u2 := busProj qCols z2
  listNormSq (forceShortVec (listSub u1 u2))

/-- Zero-axiom (`[]`) slotwise `NullResidualSq ≤ epsNullSq` verifier across `z2Slots`. -/
def fastMultiSlotNullCheck (s : Int) (qCols : List (List Int)) (epsNullSq : Int)
    (z2Slots : List (List Int)) : Bool :=
  match z2Slots with
  | [] => true
  | z2 :: rest =>
    decide (busNullSq s qCols z2 ≤ epsNullSq) &&
      fastMultiSlotNullCheck s qCols epsNullSq rest
termination_by structural z2Slots

/-- Zero-axiom (`[]`) slotwise `WhitenedResidualSq ≤ epsMahSq` verifier across `(z1Slots, z2Slots)`. -/
def fastMultiSlotWhitenedCheck (wRows pCols qCols : List (List Int)) (epsMahSq : Int)
    (z1Slots : List (List Int)) : List (List Int) → Bool :=
  match z1Slots with
  | [] => fun z2Slots =>
    match z2Slots with
    | [] => true
    | _ :: _ => false
  | z1 :: z1Rest => fun z2Slots =>
    match z2Slots with
    | [] => false
    | z2 :: z2Rest =>
      decide (busWhitenedResidualSq wRows pCols qCols z1 z2 ≤ epsMahSq) &&
        fastMultiSlotWhitenedCheck wRows pCols qCols epsMahSq z1Rest z2Rest
termination_by structural z1Slots

/-- Zero-axiom (`[]`) slotwise `AlignmentResidualSq ≤ epsIsoSq` verifier across `(z1Slots, z2Slots)`. -/
def fastMultiSlotIsoCheck (pCols qCols : List (List Int)) (epsIsoSq : Int)
    (z1Slots : List (List Int)) : List (List Int) → Bool :=
  match z1Slots with
  | [] => fun z2Slots =>
    match z2Slots with
    | [] => true
    | _ :: _ => false
  | z1 :: z1Rest => fun z2Slots =>
    match z2Slots with
    | [] => false
    | z2 :: z2Rest =>
      decide (busAlignmentResidualSq pCols qCols z1 z2 ≤ epsIsoSq) &&
        fastMultiSlotIsoCheck pCols qCols epsIsoSq z1Rest z2Rest
termination_by structural z1Slots

private def withForcedVec {α : Type} (xs : List Int) (k : List Int → α) : α :=
  let forced := forceShortVec xs
  List.casesOn forced (k []) (fun x xs' => k (x :: xs'))

/-- Zero-axiom (`[]`) single-slot `FastEval` evaluator matching `evalSingleSlot`, using pure-`Nat`
    8-column projection/residual kernels (`M8N` / `NN8`), CPS `withForcedVec`, and `strictInt`
    literal normalization so `u₂`, `code`, and `mEff` are shared across `whnfCache`. -/
def fastEvalSingleSlot (qCols wRows : List (List Int)) (h g : List Int)
    (s sMah q tau epsMahSq epsIsoSq epsNullSq : Int)
    (z2 : List Int) : Option (List Int) :=
  if ¬ (busNullSq s qCols z2 ≤ epsNullSq) then
    none
  else
    let u2 := busProj qCols z2
    withForcedVec (listQuantize q u2) fun code =>
    strictInt (listDot h (listScale q code) - q * listL1Norm h - tau) fun mEff =>
    let rH := fastDualDecompResidual sMah wRows h g
    strictInt (listNormSq g * epsMahSq) fun xSq =>
    strictInt (listNormSq rH * epsIsoSq) fun ySq =>
    strictInt (sMah * mEff) fun mBound =>
    if (decide (0 < q ∧ 0 ≤ mEff) &&
        fastTwoTermSqrtFreeCert xSq ySq mBound) = true then
      some code
    else
      none

private def headRowBus (rows : List (List Int)) : List Int :=
  match rows with
  | [] => []
  | r :: _ => r

private def tailRowsBus (rows : List (List Int)) : List (List Int) :=
  match rows with
  | [] => []
  | _ :: rs => rs

private def headScalarBus (xs : List Int) : Int :=
  match xs with
  | [] => 0
  | x :: _ => x

private def tailScalarsBus (xs : List Int) : List Int :=
  match xs with
  | [] => []
  | _ :: xs' => xs'

private def fastEvalSlotsAux
    (qCols wRows : List (List Int))
    (s sMah q epsMahSq epsIsoSq epsNullSq : Int)
    (z2Slots : List (List Int)) :
    List (List Int) → List (List Int) → List Int → Nat → FastMultiSlotDecision :=
  match z2Slots with
  | [] => fun _ _ _ _ => FastMultiSlotDecision.PassPacket []
  | z2 :: z2Rest => fun hRows gRows taus slotIdx =>
    let h := headRowBus hRows
    let g := headRowBus gRows
    let tau := headScalarBus taus
    match fastEvalSingleSlot qCols wRows h g s sMah q tau epsMahSq epsIsoSq epsNullSq z2 with
    | none => FastMultiSlotDecision.HaltedSlot slotIdx
    | some code =>
      match fastEvalSlotsAux qCols wRows s sMah q epsMahSq epsIsoSq epsNullSq
          z2Rest (tailRowsBus hRows) (tailRowsBus gRows) (tailScalarsBus taus) (slotIdx + 1) with
      | .HaltedSlot haltedIdx => FastMultiSlotDecision.HaltedSlot haltedIdx
      | .PassPacket tailCodes => FastMultiSlotDecision.PassPacket (code :: tailCodes)
termination_by structural z2Slots

/-- Zero-axiom (`[]`) `FastEval`-backed multi-slot quantized Mahalanobis + null-space evaluator
    over the target slots `z2Slots`. It reads the target slots only. -/
def fastEvaluateMultiSlotMahalanobis
    (qCols wRows hRows gRows : List (List Int))
    (s sMah q : Int) (taus : List Int)
    (epsMahSq epsIsoSq epsNullSq : Int)
    (z2Slots : List (List Int)) : FastMultiSlotDecision :=
  fastEvalSlotsAux qCols wRows s sMah q epsMahSq epsIsoSq epsNullSq
    z2Slots hRows gRows taus 0

/-! ## 5. Reflection & Soundness Proofs -/

theorem listPacketEqBool_eq_true_iff (p1 p2 : List (List Int)) :
    listPacketEqBool p1 p2 = true ↔ p1 = p2 := by
  induction p1 generalizing p2 with
  | nil =>
    cases p2 with
    | nil => exact ⟨fun _ => rfl, fun _ => rfl⟩
    | cons _ _ => exact ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  | cons r1 rs1 ih =>
    cases p2 with
    | nil => exact ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
    | cons r2 rs2 =>
      simp only [listPacketEqBool, Bool.and_eq_true]
      refine ⟨?_, ?_⟩
      · intro h
        rcases h with ⟨hr, hrs⟩
        rw [(listEqBool_eq_true_iff r1 r2).mp hr, (ih rs2).mp hrs]
      · intro h
        injection h with hr hrs
        exact ⟨(listEqBool_eq_true_iff r1 r2).mpr hr, (ih rs2).mpr hrs⟩

theorem fastMultiSlotDecisionEqBool_eq_true_iff (d1 d2 : FastMultiSlotDecision) :
    fastMultiSlotDecisionEqBool d1 d2 = true ↔ d1 = d2 := by
  cases d1 <;> cases d2
  · simp only [fastMultiSlotDecisionEqBool]
    refine ⟨?_, ?_⟩
    · intro h
      exact congrArg FastMultiSlotDecision.PassPacket ((listPacketEqBool_eq_true_iff _ _).mp h)
    · intro h
      injection h with hp
      exact (listPacketEqBool_eq_true_iff _ _).mpr hp
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · simp only [fastMultiSlotDecisionEqBool, decide_eq_true_eq]
    refine ⟨?_, ?_⟩
    · intro h
      exact congrArg FastMultiSlotDecision.HaltedSlot h
    · intro h
      injection h

private theorem strictNatBus_eq {α : Type} (v : Nat) (k : Nat → α) :
    strictNatBus v k = k v := by
  cases v <;> rfl

private theorem strictInt_eq_bus {α : Type} (v : Int) (k : Int → α) :
    strictInt v k = k v := by
  cases v with
  | ofNat n => cases n <;> rfl
  | negSucc n => cases n <;> rfl

private theorem subNatNat_eq_sub (p n : Nat) :
    Int.subNatNat p n = (p : Int) - (n : Int) := by
  unfold Int.subNatNat
  generalize h : n - p = d
  cases d with
  | zero =>
    dsimp only
    change ((p - n : Nat) : Int) = (p : Int) - (n : Int)
    omega
  | succ k =>
    dsimp only
    change Int.negSucc k = (p : Int) - (n : Int)
    omega

private theorem natAbs_mul_self_eq (s : Int) :
    Int.ofNat (Nat.mul s.natAbs s.natAbs) = Int.mul s s := by
  cases s with
  | ofNat a =>
    change ((a * a : Nat) : Int) = (a : Int) * (a : Int)
    exact Int.natCast_mul a a
  | negSucc a =>
    change (((a + 1) * (a + 1) : Nat) : Int) =
      (-(((a + 1 : Nat) : Int))) * (-(((a + 1 : Nat) : Int)))
    rw [Int.natCast_mul, Int.neg_mul_neg]

private theorem eq_of_vecOfList_eq {k : Nat} (xs ys : List Int)
    (hx : xs.length = k) (hy : ys.length = k)
    (h : vecOfList k xs = vecOfList k ys) : xs = ys := by
  induction k generalizing xs ys with
  | zero =>
    cases xs with
    | nil =>
      cases ys with
      | nil => rfl
      | cons _ _ => nomatch hy
    | cons _ _ => nomatch hx
  | succ n ih =>
    cases xs with
    | nil => nomatch hx
    | cons x xs' =>
      cases ys with
      | nil => nomatch hy
      | cons y ys' =>
        have h0 : x = y := congrFun h ⟨0, Nat.zero_lt_succ n⟩
        have hTail : vecOfList n xs' = vecOfList n ys' := by
          funext j
          exact congrFun h ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩
        rw [h0, ih xs' ys' (Nat.succ.inj hx) (Nat.succ.inj hy) hTail]

private theorem busDotTail_add (z c : List Int) (acc : Int) :
    busDotTail z c acc = acc + busDotTail z c 0 := by
  induction z generalizing c acc with
  | nil =>
    unfold busDotTail
    exact (Int.add_zero acc).symm
  | cons zv zn ih =>
    cases c with
    | nil =>
      unfold busDotTail
      exact (Int.add_zero acc).symm
    | cons q cn =>
      change busDotTail zn cn (acc + q * zv) = acc + busDotTail zn cn (0 + q * zv)
      rw [ih cn (acc + q * zv), ih cn (0 + q * zv)]
      omega

private theorem busDotTail_eq_dot {d : Nat} (z c : List Int)
    (hz : z.length = d) (hc : c.length = d) :
    busDotTail z c 0 = dot (vecOfList d c) (vecOfList d z) := by
  induction d generalizing z c with
  | zero =>
    cases z with
    | nil => rfl
    | cons _ _ => nomatch hz
  | succ n ih =>
    cases z with
    | nil => nomatch hz
    | cons zv zn =>
      cases c with
      | nil => nomatch hc
      | cons q cn =>
        change busDotTail zn cn (0 + q * zv) = q * zv + dot (vecOfList n cn) (vecOfList n zn)
        rw [busDotTail_add, Int.zero_add, ih zn cn (Nat.succ.inj hz) (Nat.succ.inj hc)]

private def M8NValid (st : M8N) : Prop :=
  M8N.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ =>
    c0.length = z.length ∧ c1.length = z.length ∧ c2.length = z.length ∧ c3.length = z.length ∧
    c4.length = z.length ∧ c5.length = z.length ∧ c6.length = z.length ∧ c7.length = z.length

private def m8nEval (st : M8N) : List Int :=
  M8N.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
    [
      busDotTail z c0 (Int.subNatNat p0 n0),
      busDotTail z c1 (Int.subNatNat p1 n1),
      busDotTail z c2 (Int.subNatNat p2 n2),
      busDotTail z c3 (Int.subNatNat p3 n3),
      busDotTail z c4 (Int.subNatNat p4 n4),
      busDotTail z c5 (Int.subNatNat p5 n5),
      busDotTail z c6 (Int.subNatNat p6 n6),
      busDotTail z c7 (Int.subNatNat p7 n7)
    ]

private theorem mkStrictM8N_eq (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat) :
    mkStrictM8N z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =
      M8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 := by
  unfold mkStrictM8N
  simp only [strictNatBus_eq]

private theorem stepPosM8_spec {R : M8N → Prop} (az : Nat) (q : Int) (p n : Nat)
    (k : Nat → Nat → M8N)
    (hk : ∀ p' n',
      Int.subNatNat p' n' = Int.add (Int.subNatNat p n) (Int.mul q (Int.ofNat az)) →
      R (k p' n')) :
    R (stepPosM8 az q p n k) := by
  cases q with
  | ofNat aq =>
    unfold stepPosM8
    dsimp only
    apply hk
    rw [subNatNat_eq_sub, subNatNat_eq_sub]
    change ((p + az * aq : Nat) : Int) - (n : Int) =
      (p : Int) - (n : Int) + (aq : Int) * (az : Int)
    rw [Int.natCast_add, Int.natCast_mul, Int.mul_comm (az : Int) (aq : Int)]
    omega
  | negSucc aq =>
    unfold stepPosM8
    dsimp only
    apply hk
    rw [subNatNat_eq_sub, subNatNat_eq_sub]
    have hq : Int.mul (Int.negSucc aq) (Int.ofNat az) = -(((aq + 1 : Nat) : Int) * (az : Int)) := by
      change (-(((aq + 1 : Nat) : Int))) * (az : Int) = _
      exact Int.neg_mul ((aq + 1 : Nat) : Int) (az : Int)
    rw [hq]
    change (p : Int) - ((n + az * (aq + 1) : Nat) : Int) =
      (p : Int) - (n : Int) + -(((aq + 1 : Nat) : Int) * (az : Int))
    rw [Int.natCast_add, Int.natCast_mul, Int.mul_comm (az : Int) ((aq + 1 : Nat) : Int)]
    omega

private theorem stepNegM8_spec {R : M8N → Prop} (az : Nat) (q : Int) (p n : Nat)
    (k : Nat → Nat → M8N)
    (hk : ∀ p' n',
      Int.subNatNat p' n' = Int.add (Int.subNatNat p n) (Int.mul q (Int.negSucc az)) →
      R (k p' n')) :
    R (stepNegM8 (Nat.succ az) q p n k) := by
  cases q with
  | ofNat aq =>
    unfold stepNegM8
    dsimp only
    apply hk
    rw [subNatNat_eq_sub, subNatNat_eq_sub]
    have hq : Int.mul (Int.ofNat aq) (Int.negSucc az) = -((aq : Int) * ((az + 1 : Nat) : Int)) := by
      change (aq : Int) * (-(((az + 1 : Nat) : Int))) = _
      exact Int.mul_neg (aq : Int) ((az + 1 : Nat) : Int)
    rw [hq]
    change (p : Int) - ((n + (az + 1) * aq : Nat) : Int) =
      (p : Int) - (n : Int) + -((aq : Int) * ((az + 1 : Nat) : Int))
    rw [Int.natCast_add, Int.natCast_mul, Int.mul_comm ((az + 1 : Nat) : Int) (aq : Int)]
    omega
  | negSucc aq =>
    unfold stepNegM8
    dsimp only
    apply hk
    rw [subNatNat_eq_sub, subNatNat_eq_sub]
    have hq : Int.mul (Int.negSucc aq) (Int.negSucc az) =
        ((aq + 1 : Nat) : Int) * ((az + 1 : Nat) : Int) := by
      change (-(((aq + 1 : Nat) : Int))) * (-(((az + 1 : Nat) : Int))) = _
      exact Int.neg_mul_neg ((aq + 1 : Nat) : Int) ((az + 1 : Nat) : Int)
    rw [hq]
    change ((p + (az + 1) * (aq + 1) : Nat) : Int) - (n : Int) =
      (p : Int) - (n : Int) + ((aq + 1 : Nat) : Int) * ((az + 1 : Nat) : Int)
    rw [Int.natCast_add, Int.natCast_mul,
        Int.mul_comm ((az + 1 : Nat) : Int) ((aq + 1 : Nat) : Int)]
    omega

private theorem m8nStep1Raw_spec (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → M8N)
    (hst : M8NValid (M8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7))
    (hk : ∀ z' c0' c1' c2' c3' c4' c5' c6' c7'
            p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7',
      M8NValid (M8N.mk z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7') →
      M8NValid (k z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7') ∧
      m8nEval (k z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7') =
        m8nEval (M8N.mk z' c0' c1' c2' c3' c4' c5' c6' c7'
          p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7')) :
    M8NValid (m8nStep1Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 k) ∧
    m8nEval (m8nStep1Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 k) =
      m8nEval (M8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7) := by
  cases z with
  | nil =>
    unfold m8nStep1Raw
    dsimp only
    rw [mkStrictM8N_eq]
    exact ⟨⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩, rfl⟩
  | cons zv zn =>
    rcases hst with ⟨h0, h1, h2, h3, h4, h5, h6, h7⟩
    cases c0 with | nil => nomatch h0 | cons q0 c0n =>
    cases c1 with | nil => nomatch h1 | cons q1 c1n =>
    cases c2 with | nil => nomatch h2 | cons q2 c2n =>
    cases c3 with | nil => nomatch h3 | cons q3 c3n =>
    cases c4 with | nil => nomatch h4 | cons q4 c4n =>
    cases c5 with | nil => nomatch h5 | cons q5 c5n =>
    cases c6 with | nil => nomatch h6 | cons q6 c6n =>
    cases c7 with | nil => nomatch h7 | cons q7 c7n =>
    cases zv with
    | ofNat az =>
      unfold m8nStep1Raw
      dsimp only
      let R (st : M8N) : Prop :=
        M8NValid st ∧
        m8nEval st =
          m8nEval (M8N.mk (Int.ofNat az :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n)
            (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n)
            p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
      change R _
      apply stepPosM8_spec; intro p0' n0' hp0
      apply stepPosM8_spec; intro p1' n1' hp1
      apply stepPosM8_spec; intro p2' n2' hp2
      apply stepPosM8_spec; intro p3' n3' hp3
      apply stepPosM8_spec; intro p4' n4' hp4
      apply stepPosM8_spec; intro p5' n5' hp5
      apply stepPosM8_spec; intro p6' n6' hp6
      apply stepPosM8_spec; intro p7' n7' hp7
      dsimp only [R]
      rcases hk zn c0n c1n c2n c3n c4n c5n c6n c7n
          p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7'
          ⟨Nat.succ.inj h0, Nat.succ.inj h1, Nat.succ.inj h2, Nat.succ.inj h3,
           Nat.succ.inj h4, Nat.succ.inj h5, Nat.succ.inj h6, Nat.succ.inj h7⟩ with ⟨hKV, hKE⟩
      refine ⟨hKV, ?_⟩
      rw [hKE]
      dsimp only [m8nEval]
      rw [hp0, hp1, hp2, hp3, hp4, hp5, hp6, hp7]
      rfl
    | negSucc az =>
      unfold m8nStep1Raw
      dsimp only
      let R (st : M8N) : Prop :=
        M8NValid st ∧
        m8nEval st =
          m8nEval (M8N.mk (Int.negSucc az :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n)
            (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n)
            p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7)
      change R _
      apply stepNegM8_spec; intro p0' n0' hp0
      apply stepNegM8_spec; intro p1' n1' hp1
      apply stepNegM8_spec; intro p2' n2' hp2
      apply stepNegM8_spec; intro p3' n3' hp3
      apply stepNegM8_spec; intro p4' n4' hp4
      apply stepNegM8_spec; intro p5' n5' hp5
      apply stepNegM8_spec; intro p6' n6' hp6
      apply stepNegM8_spec; intro p7' n7' hp7
      dsimp only [R]
      rcases hk zn c0n c1n c2n c3n c4n c5n c6n c7n
          p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7'
          ⟨Nat.succ.inj h0, Nat.succ.inj h1, Nat.succ.inj h2, Nat.succ.inj h3,
           Nat.succ.inj h4, Nat.succ.inj h5, Nat.succ.inj h6, Nat.succ.inj h7⟩ with ⟨hKV, hKE⟩
      refine ⟨hKV, ?_⟩
      rw [hKE]
      dsimp only [m8nEval]
      rw [hp0, hp1, hp2, hp3, hp4, hp5, hp6, hp7]
      rfl

private theorem m8nStep2Raw_spec (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → M8N)
    (hst : M8NValid (M8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7))
    (hk : ∀ z' c0' c1' c2' c3' c4' c5' c6' c7'
            p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7',
      M8NValid (M8N.mk z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7') →
      M8NValid (k z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7') ∧
      m8nEval (k z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7') =
        m8nEval (M8N.mk z' c0' c1' c2' c3' c4' c5' c6' c7'
          p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7')) :
    M8NValid (m8nStep2Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 k) ∧
    m8nEval (m8nStep2Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 k) =
      m8nEval (M8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7) :=
  m8nStep1Raw_spec z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 _ hst
    fun z' c0' c1' c2' c3' c4' c5' c6' c7' p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7' hv =>
      m8nStep1Raw_spec z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7' k hv hk

private theorem m8nStep4Raw_spec (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → M8N)
    (hst : M8NValid (M8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7))
    (hk : ∀ z' c0' c1' c2' c3' c4' c5' c6' c7'
            p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7',
      M8NValid (M8N.mk z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7') →
      M8NValid (k z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7') ∧
      m8nEval (k z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7') =
        m8nEval (M8N.mk z' c0' c1' c2' c3' c4' c5' c6' c7'
          p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7')) :
    M8NValid (m8nStep4Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 k) ∧
    m8nEval (m8nStep4Raw z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 k) =
      m8nEval (M8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7) :=
  m8nStep2Raw_spec z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 _ hst
    fun z' c0' c1' c2' c3' c4' c5' c6' c7' p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7' hv =>
      m8nStep2Raw_spec z' c0' c1' c2' c3' c4' c5' c6' c7'
        p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7' k hv hk

private theorem m8nStep8_spec (st : M8N) (hst : M8NValid st) :
    M8NValid (m8nStep8 st) ∧ m8nEval (m8nStep8 st) = m8nEval st := by
  cases st with
  | mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
    exact m8nStep4Raw_spec z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 _ hst
      fun z' c0' c1' c2' c3' c4' c5' c6' c7' p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7' hv =>
        m8nStep4Raw_spec z' c0' c1' c2' c3' c4' c5' c6' c7'
          p0' n0' p1' n1' p2' n2' p3' n3' p4' n4' p5' n5' p6' n6' p7' n7' mkStrictM8N hv
          fun z'' c0'' c1'' c2'' c3'' c4'' c5'' c6'' c7''
              p0'' n0'' p1'' n1'' p2'' n2'' p3'' n3'' p4'' n4'' p5'' n5'' p6'' n6'' p7'' n7'' hv'' => by
            rw [mkStrictM8N_eq]
            exact ⟨hv'', rfl⟩

private theorem chainM8N_spec (f g : M8N → M8N)
    (hf : ∀ s, M8NValid s → M8NValid (f s) ∧ m8nEval (f s) = m8nEval s)
    (hg : ∀ s, M8NValid s → M8NValid (g s) ∧ m8nEval (g s) = m8nEval s)
    (st : M8N) (hst : M8NValid st) :
    M8NValid (chainM8N f g st) ∧ m8nEval (chainM8N f g st) = m8nEval st := by
  cases st with
  | mk z c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
    cases z with
    | nil =>
      unfold chainM8N
      dsimp only
      exact ⟨⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩, rfl⟩
    | cons zv zn =>
      unfold chainM8N
      dsimp only
      have hf1 := hf (M8N.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7) hst
      cases hfm : f (M8N.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7) with
      | mk zm d0 d1 d2 d3 d4 d5 d6 d7 q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7 =>
        rw [hfm] at hf1
        rcases hf1 with ⟨hmV, hmE⟩
        cases zm with
        | nil =>
          dsimp only
          exact ⟨⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩, hmE⟩
        | cons zv2 zmn =>
          dsimp only
          rcases hg (M8N.mk (zv2 :: zmn) d0 d1 d2 d3 d4 d5 d6 d7 q0 m0 q1 m1 q2 m2 q3 m3 q4 m4 q5 m5 q6 m6 q7 m7) hmV
            with ⟨hgV, hgE⟩
          exact ⟨hgV, Eq.trans hgE hmE⟩

private theorem busProj_eq_colMatTransposeVec {d k : Nat}
    (cols : List (List Int)) (z : List Int)
    (hColsLen : cols.length = k)
    (hColD : ∀ col ∈ cols, col.length = d)
    (hz : z.length = d) :
    busProj cols z = colMatTransposeVec cols z := by
  unfold busProj
  cases cols with | nil => rfl | cons c0 r1 =>
  cases r1 with | nil => rfl | cons c1 r2 =>
  cases r2 with | nil => rfl | cons c2 r3 =>
  cases r3 with | nil => rfl | cons c3 r4 =>
  cases r4 with | nil => rfl | cons c4 r5 =>
  cases r5 with | nil => rfl | cons c5 r6 =>
  cases r6 with | nil => rfl | cons c6 r7 =>
  cases r7 with | nil => rfl | cons c7 r8 =>
  cases r8 with
  | cons _ _ => rfl
  | nil =>
    dsimp only
    cases hColsLen
    have hc0 : c0.length = d := hColD c0 (List.Mem.head _)
    have hc1 : c1.length = d := hColD c1 (List.Mem.tail _ (List.Mem.head _))
    have hc2 : c2.length = d := hColD c2 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _)))
    have hc3 : c3.length = d := hColD c3 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _))))
    have hc4 : c4.length = d := hColD c4 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _)))))
    have hc5 : c5.length = d := hColD c5 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _))))))
    have hc6 : c6.length = d := hColD c6 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _)))))))
    have hc7 : c7.length = d := hColD c7 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _))))))))
    have hInitValid : M8NValid (M8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0) :=
      ⟨Eq.trans hc0 hz.symm, Eq.trans hc1 hz.symm, Eq.trans hc2 hz.symm, Eq.trans hc3 hz.symm,
       Eq.trans hc4 hz.symm, Eq.trans hc5 hz.symm, Eq.trans hc6 hz.symm, Eq.trans hc7 hz.symm⟩
    have h8 := m8nStep8_spec
    have h16 := chainM8N_spec m8nStep8 m8nStep8 h8 h8
    have h32 := chainM8N_spec m8nRun16 m8nRun16 h16 h16
    have h64 := chainM8N_spec m8nRun32 m8nRun32 h32 h32
    have h128 := chainM8N_spec m8nRun64 m8nRun64 h64 h64
    have h256 := chainM8N_spec m8nRun128 m8nRun128 h128 h128
    have h512 := chainM8N_spec m8nRun256 m8nRun256 h256 h256
    have h1024 := chainM8N_spec m8nRun512 m8nRun512 h512 h512
    have h2048 := chainM8N_spec m8nRun1024 m8nRun1024 h1024 h1024
    have h4096 := chainM8N_spec m8nRun2048 m8nRun2048 h2048 h2048
    have hRunEq :
        m8nEval (m8nRun4096 (M8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0)) =
          m8nEval (M8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0) :=
      (h4096 (M8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0) hInitValid).2
    cases hr : m8nRun4096 (M8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0) with
    | mk zRem d0 d1 d2 d3 d4 d5 d6 d7 p0 n0 p1 n1 p2 n2 p3 n3 p4 n4 p5 n5 p6 n6 p7 n7 =>
      dsimp only
      rw [forceShortVec_eq]
      rw [hr] at hRunEq
      dsimp only [m8nEval] at hRunEq
      rw [hRunEq]
      change [busDotTail z c0 0, busDotTail z c1 0, busDotTail z c2 0, busDotTail z c3 0,
              busDotTail z c4 0, busDotTail z c5 0, busDotTail z c6 0, busDotTail z c7 0] =
        colMatTransposeVec [c0, c1, c2, c3, c4, c5, c6, c7] z
      rw [busDotTail_eq_dot z c0 hz hc0, busDotTail_eq_dot z c1 hz hc1,
          busDotTail_eq_dot z c2 hz hc2, busDotTail_eq_dot z c3 hz hc3,
          busDotTail_eq_dot z c4 hz hc4, busDotTail_eq_dot z c5 hz hc5,
          busDotTail_eq_dot z c6 hz hc6, busDotTail_eq_dot z c7 hz hc7]
      have hRhsLen : (colMatTransposeVec [c0, c1, c2, c3, c4, c5, c6, c7] z).length = 8 :=
        colMatTransposeVec_length [c0, c1, c2, c3, c4, c5, c6, c7] z
      apply eq_of_vecOfList_eq (k := 8) _ _ rfl hRhsLen
      rw [colMatTransposeVec_eq_matVec_transpose (d := d) (k := 8)
            [c0, c1, c2, c3, c4, c5, c6, c7] z rfl hColD hz]
      funext ⟨idx, isLt⟩
      cases idx with | zero => rfl | succ idx =>
      cases idx with | zero => rfl | succ idx =>
      cases idx with | zero => rfl | succ idx =>
      cases idx with | zero => rfl | succ idx =>
      cases idx with | zero => rfl | succ idx =>
      cases idx with | zero => rfl | succ idx =>
      cases idx with | zero => rfl | succ idx =>
      cases idx with | zero => rfl | succ idx =>
      omega

private def NN8Valid (st : NN8) : Prop :=
  NN8.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 _ =>
    c0.length = z.length ∧ c1.length = z.length ∧ c2.length = z.length ∧ c3.length = z.length ∧
    c4.length = z.length ∧ c5.length = z.length ∧ c6.length = z.length ∧ c7.length = z.length

private def nn8Eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : NN8) : Int :=
  NN8.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    nn8SlowTail s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 (Int.ofNat acc)

private theorem mkStrictNN8_eq (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (v : Nat) :
    mkStrictNN8 z c0 c1 c2 c3 c4 c5 c6 c7 v = NN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 v := by
  unfold mkStrictNN8
  rw [strictNatBus_eq]

private theorem termPN_spec {R : NN8 → Prop} (c x : Int) (p n : Nat)
    (k : Nat → Nat → NN8)
    (hk : ∀ p' n',
      Int.subNatNat p' n' = Int.subNatNat p n + c * x →
      R (k p' n')) :
    R (termPN c x p n k) := by
  cases c with
  | ofNat ac =>
    cases x with
    | ofNat ax =>
      unfold termPN; dsimp only; apply hk
      rw [subNatNat_eq_sub, subNatNat_eq_sub]
      change ((p + ac * ax : Nat) : Int) - (n : Int) =
        (p : Int) - (n : Int) + (ac : Int) * (ax : Int)
      rw [Int.natCast_add, Int.natCast_mul]; omega
    | negSucc ax =>
      unfold termPN; dsimp only; apply hk
      rw [subNatNat_eq_sub, subNatNat_eq_sub]
      have hx : Int.ofNat ac * Int.negSucc ax = -((ac : Int) * ((ax + 1 : Nat) : Int)) := by
        change (ac : Int) * (-(((ax + 1 : Nat) : Int))) = _
        exact Int.mul_neg (ac : Int) ((ax + 1 : Nat) : Int)
      rw [hx]
      change (p : Int) - ((n + ac * (ax + 1) : Nat) : Int) =
        (p : Int) - (n : Int) + -((ac : Int) * ((ax + 1 : Nat) : Int))
      rw [Int.natCast_add, Int.natCast_mul]; omega
  | negSucc ac =>
    cases x with
    | ofNat ax =>
      unfold termPN; dsimp only; apply hk
      rw [subNatNat_eq_sub, subNatNat_eq_sub]
      have hx : Int.negSucc ac * Int.ofNat ax = -(((ac + 1 : Nat) : Int) * (ax : Int)) := by
        change (-(((ac + 1 : Nat) : Int))) * (ax : Int) = _
        exact Int.neg_mul ((ac + 1 : Nat) : Int) (ax : Int)
      rw [hx]
      change (p : Int) - ((n + (ac + 1) * ax : Nat) : Int) =
        (p : Int) - (n : Int) + -(((ac + 1 : Nat) : Int) * (ax : Int))
      rw [Int.natCast_add, Int.natCast_mul]; omega
    | negSucc ax =>
      unfold termPN; dsimp only; apply hk
      rw [subNatNat_eq_sub, subNatNat_eq_sub]
      have hx : Int.negSucc ac * Int.negSucc ax =
          ((ac + 1 : Nat) : Int) * ((ax + 1 : Nat) : Int) := by
        change (-(((ac + 1 : Nat) : Int))) * (-(((ax + 1 : Nat) : Int))) = _
        exact Int.neg_mul_neg ((ac + 1 : Nat) : Int) ((ax + 1 : Nat) : Int)
      rw [hx]
      change ((p + (ac + 1) * (ax + 1) : Nat) : Int) - (n : Int) =
        (p : Int) - (n : Int) + ((ac + 1 : Nat) : Int) * ((ax + 1 : Nat) : Int)
      rw [Int.natCast_add, Int.natCast_mul]; omega

private theorem sqDiffAdd_spec {R : NN8 → Prop} (acc p n : Nat)
    (k : Nat → NN8)
    (hk : ∀ accNext,
      Int.ofNat accNext = Int.ofNat acc + Int.subNatNat p n * Int.subNatNat p n →
      R (k accNext)) :
    R (sqDiffAdd acc p n k) := by
  unfold sqDiffAdd
  simp only [strictNatBus_eq]
  apply hk
  rw [subNatNat_eq_sub]
  change ((acc + ((p - n) + (n - p)) * ((p - n) + (n - p)) : Nat) : Int) =
    (acc : Int) + ((p : Int) - (n : Int)) * ((p : Int) - (n : Int))
  rw [Int.natCast_add, Int.natCast_mul]
  if hle : n ≤ p then
    have hd : (((p - n) + (n - p) : Nat) : Int) = (p : Int) - (n : Int) := by omega
    rw [hd]
  else
    have hd : (((p - n) + (n - p) : Nat) : Int) = -((p : Int) - (n : Int)) := by omega
    rw [hd, Int.neg_mul_neg]

private theorem nn8Step1Raw_spec (s2Nat : Nat) (u0 u1 u2 u3 u4 u5 u6 u7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Nat → NN8)
    (hst : NN8Valid (NN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 acc))
    (hk : ∀ z' c0' c1' c2' c3' c4' c5' c6' c7' acc',
      NN8Valid (NN8.mk z' c0' c1' c2' c3' c4' c5' c6' c7' acc') →
      NN8Valid (k z' c0' c1' c2' c3' c4' c5' c6' c7' acc') ∧
      nn8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7
          (k z' c0' c1' c2' c3' c4' c5' c6' c7' acc') =
        nn8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7
          (NN8.mk z' c0' c1' c2' c3' c4' c5' c6' c7' acc')) :
    NN8Valid (nn8Step1Raw s2Nat (-u0) (-u1) (-u2) (-u3) (-u4) (-u5) (-u6) (-u7)
      z c0 c1 c2 c3 c4 c5 c6 c7 acc k) ∧
    nn8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7
        (nn8Step1Raw s2Nat (-u0) (-u1) (-u2) (-u3) (-u4) (-u5) (-u6) (-u7)
          z c0 c1 c2 c3 c4 c5 c6 c7 acc k) =
      nn8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7
        (NN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 acc) := by
  cases z with
  | nil =>
    unfold nn8Step1Raw
    dsimp only
    rw [mkStrictNN8_eq]
    exact ⟨⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩, rfl⟩
  | cons zv zn =>
    rcases hst with ⟨h0, h1, h2, h3, h4, h5, h6, h7⟩
    cases c0 with | nil => nomatch h0 | cons q0 c0n =>
    cases c1 with | nil => nomatch h1 | cons q1 c1n =>
    cases c2 with | nil => nomatch h2 | cons q2 c2n =>
    cases c3 with | nil => nomatch h3 | cons q3 c3n =>
    cases c4 with | nil => nomatch h4 | cons q4 c4n =>
    cases c5 with | nil => nomatch h5 | cons q5 c5n =>
    cases c6 with | nil => nomatch h6 | cons q6 c6n =>
    cases c7 with | nil => nomatch h7 | cons q7 c7n =>
    cases zv with
    | ofNat az =>
      unfold nn8Step1Raw
      dsimp only
      let R (st : NN8) : Prop :=
        NN8Valid st ∧
        nn8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 st =
          nn8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7
            (NN8.mk (Int.ofNat az :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n)
              (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) acc)
      change R _
      apply termPN_spec; intro p0 n0 hp0
      apply termPN_spec; intro p1 n1 hp1
      apply termPN_spec; intro p2 n2 hp2
      apply termPN_spec; intro p3 n3 hp3
      apply termPN_spec; intro p4 n4 hp4
      apply termPN_spec; intro p5 n5 hp5
      apply termPN_spec; intro p6 n6 hp6
      apply termPN_spec; intro p7 n7 hp7
      apply sqDiffAdd_spec; intro accNext hAcc
      dsimp only [R]
      rcases hk zn c0n c1n c2n c3n c4n c5n c6n c7n accNext
          ⟨Nat.succ.inj h0, Nat.succ.inj h1, Nat.succ.inj h2, Nat.succ.inj h3,
           Nat.succ.inj h4, Nat.succ.inj h5, Nat.succ.inj h6, Nat.succ.inj h7⟩ with ⟨hKV, hKE⟩
      refine ⟨hKV, ?_⟩
      rw [hKE]
      dsimp only [nn8Eval]
      have hInit : Int.subNatNat (Nat.mul s2Nat az) 0 = Int.ofNat s2Nat * Int.ofNat az := by
        rw [subNatNat_eq_sub]
        change ((s2Nat * az : Nat) : Int) - 0 = (s2Nat : Int) * (az : Int)
        rw [Int.natCast_mul]
        omega
      have hR : Int.subNatNat p7 n7 =
          Int.ofNat s2Nat * Int.ofNat az -
            (u0 * q0 + u1 * q1 + u2 * q2 + u3 * q3 + u4 * q4 + u5 * q5 + u6 * q6 + u7 * q7) := by
        rw [hp7, hp6, hp5, hp4, hp3, hp2, hp1, hp0, hInit,
            Int.neg_mul, Int.neg_mul, Int.neg_mul, Int.neg_mul,
            Int.neg_mul, Int.neg_mul, Int.neg_mul, Int.neg_mul]
        omega
      rw [hR] at hAcc
      rw [hAcc]
      rfl
    | negSucc az =>
      unfold nn8Step1Raw
      dsimp only
      let R (st : NN8) : Prop :=
        NN8Valid st ∧
        nn8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 st =
          nn8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7
            (NN8.mk (Int.negSucc az :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n)
              (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) acc)
      change R _
      apply termPN_spec; intro p0 n0 hp0
      apply termPN_spec; intro p1 n1 hp1
      apply termPN_spec; intro p2 n2 hp2
      apply termPN_spec; intro p3 n3 hp3
      apply termPN_spec; intro p4 n4 hp4
      apply termPN_spec; intro p5 n5 hp5
      apply termPN_spec; intro p6 n6 hp6
      apply termPN_spec; intro p7 n7 hp7
      apply sqDiffAdd_spec; intro accNext hAcc
      dsimp only [R]
      rcases hk zn c0n c1n c2n c3n c4n c5n c6n c7n accNext
          ⟨Nat.succ.inj h0, Nat.succ.inj h1, Nat.succ.inj h2, Nat.succ.inj h3,
           Nat.succ.inj h4, Nat.succ.inj h5, Nat.succ.inj h6, Nat.succ.inj h7⟩ with ⟨hKV, hKE⟩
      refine ⟨hKV, ?_⟩
      rw [hKE]
      dsimp only [nn8Eval]
      have hInit : Int.subNatNat 0 (Nat.mul s2Nat (Nat.succ az)) =
          Int.ofNat s2Nat * Int.negSucc az := by
        rw [subNatNat_eq_sub]
        have hs : Int.ofNat s2Nat * Int.negSucc az = -((s2Nat : Int) * ((az + 1 : Nat) : Int)) := by
          change (s2Nat : Int) * (-(((az + 1 : Nat) : Int))) = _
          exact Int.mul_neg (s2Nat : Int) ((az + 1 : Nat) : Int)
        rw [hs]
        change 0 - ((s2Nat * (az + 1) : Nat) : Int) = -((s2Nat : Int) * ((az + 1 : Nat) : Int))
        rw [Int.natCast_mul]
        omega
      have hR : Int.subNatNat p7 n7 =
          Int.ofNat s2Nat * Int.negSucc az -
            (u0 * q0 + u1 * q1 + u2 * q2 + u3 * q3 + u4 * q4 + u5 * q5 + u6 * q6 + u7 * q7) := by
        rw [hp7, hp6, hp5, hp4, hp3, hp2, hp1, hp0, hInit,
            Int.neg_mul, Int.neg_mul, Int.neg_mul, Int.neg_mul,
            Int.neg_mul, Int.neg_mul, Int.neg_mul, Int.neg_mul]
        omega
      rw [hR] at hAcc
      rw [hAcc]
      rfl

private theorem nn8Step2Raw_spec (s2Nat : Nat) (u0 u1 u2 u3 u4 u5 u6 u7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Nat → NN8)
    (hst : NN8Valid (NN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 acc))
    (hk : ∀ z' c0' c1' c2' c3' c4' c5' c6' c7' acc',
      NN8Valid (NN8.mk z' c0' c1' c2' c3' c4' c5' c6' c7' acc') →
      NN8Valid (k z' c0' c1' c2' c3' c4' c5' c6' c7' acc') ∧
      nn8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 (k z' c0' c1' c2' c3' c4' c5' c6' c7' acc') =
        nn8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 (NN8.mk z' c0' c1' c2' c3' c4' c5' c6' c7' acc')) :
    NN8Valid (nn8Step2Raw s2Nat (-u0) (-u1) (-u2) (-u3) (-u4) (-u5) (-u6) (-u7) z c0 c1 c2 c3 c4 c5 c6 c7 acc k) ∧
    nn8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7
        (nn8Step2Raw s2Nat (-u0) (-u1) (-u2) (-u3) (-u4) (-u5) (-u6) (-u7) z c0 c1 c2 c3 c4 c5 c6 c7 acc k) =
      nn8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 (NN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 acc) :=
  nn8Step1Raw_spec s2Nat u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc _ hst
    fun z' c0' c1' c2' c3' c4' c5' c6' c7' acc' hv =>
      nn8Step1Raw_spec s2Nat u0 u1 u2 u3 u4 u5 u6 u7 z' c0' c1' c2' c3' c4' c5' c6' c7' acc' k hv hk

private theorem nn8Step4Raw_spec (s2Nat : Nat) (u0 u1 u2 u3 u4 u5 u6 u7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Nat → NN8)
    (hst : NN8Valid (NN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 acc))
    (hk : ∀ z' c0' c1' c2' c3' c4' c5' c6' c7' acc',
      NN8Valid (NN8.mk z' c0' c1' c2' c3' c4' c5' c6' c7' acc') →
      NN8Valid (k z' c0' c1' c2' c3' c4' c5' c6' c7' acc') ∧
      nn8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 (k z' c0' c1' c2' c3' c4' c5' c6' c7' acc') =
        nn8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 (NN8.mk z' c0' c1' c2' c3' c4' c5' c6' c7' acc')) :
    NN8Valid (nn8Step4Raw s2Nat (-u0) (-u1) (-u2) (-u3) (-u4) (-u5) (-u6) (-u7) z c0 c1 c2 c3 c4 c5 c6 c7 acc k) ∧
    nn8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7
        (nn8Step4Raw s2Nat (-u0) (-u1) (-u2) (-u3) (-u4) (-u5) (-u6) (-u7) z c0 c1 c2 c3 c4 c5 c6 c7 acc k) =
      nn8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 (NN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 acc) :=
  nn8Step2Raw_spec s2Nat u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc _ hst
    fun z' c0' c1' c2' c3' c4' c5' c6' c7' acc' hv =>
      nn8Step2Raw_spec s2Nat u0 u1 u2 u3 u4 u5 u6 u7 z' c0' c1' c2' c3' c4' c5' c6' c7' acc' k hv hk

private theorem nn8Step8Raw_spec (s2Nat : Nat) (u0 u1 u2 u3 u4 u5 u6 u7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Nat)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Nat → NN8)
    (hst : NN8Valid (NN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 acc))
    (hk : ∀ z' c0' c1' c2' c3' c4' c5' c6' c7' acc',
      NN8Valid (NN8.mk z' c0' c1' c2' c3' c4' c5' c6' c7' acc') →
      NN8Valid (k z' c0' c1' c2' c3' c4' c5' c6' c7' acc') ∧
      nn8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 (k z' c0' c1' c2' c3' c4' c5' c6' c7' acc') =
        nn8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 (NN8.mk z' c0' c1' c2' c3' c4' c5' c6' c7' acc')) :
    NN8Valid (nn8Step8Raw s2Nat (-u0) (-u1) (-u2) (-u3) (-u4) (-u5) (-u6) (-u7) z c0 c1 c2 c3 c4 c5 c6 c7 acc k) ∧
    nn8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7
        (nn8Step8Raw s2Nat (-u0) (-u1) (-u2) (-u3) (-u4) (-u5) (-u6) (-u7) z c0 c1 c2 c3 c4 c5 c6 c7 acc k) =
      nn8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 (NN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 acc) :=
  nn8Step4Raw_spec s2Nat u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc _ hst
    fun z' c0' c1' c2' c3' c4' c5' c6' c7' acc' hv =>
      nn8Step4Raw_spec s2Nat u0 u1 u2 u3 u4 u5 u6 u7 z' c0' c1' c2' c3' c4' c5' c6' c7' acc' k hv hk

private theorem nn8Step16_spec (s2Nat : Nat) (u0 u1 u2 u3 u4 u5 u6 u7 : Int)
    (st : NN8) (hst : NN8Valid st) :
    NN8Valid (nn8Step16 s2Nat (-u0) (-u1) (-u2) (-u3) (-u4) (-u5) (-u6) (-u7) st) ∧
    nn8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7
        (nn8Step16 s2Nat (-u0) (-u1) (-u2) (-u3) (-u4) (-u5) (-u6) (-u7) st) =
      nn8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 st := by
  cases st with
  | mk z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    exact nn8Step8Raw_spec s2Nat u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc _ hst
      fun z' c0' c1' c2' c3' c4' c5' c6' c7' acc' hv =>
        nn8Step8Raw_spec s2Nat u0 u1 u2 u3 u4 u5 u6 u7 z' c0' c1' c2' c3' c4' c5' c6' c7' acc' mkStrictNN8 hv
          fun z'' c0'' c1'' c2'' c3'' c4'' c5'' c6'' c7'' acc'' hv'' => by
            rw [mkStrictNN8_eq]
            exact ⟨hv'', rfl⟩

private theorem chainNN8_spec (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (f g : NN8 → NN8)
    (hf : ∀ s, NN8Valid s → NN8Valid (f s) ∧ nn8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (f s) = nn8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 s)
    (hg : ∀ s, NN8Valid s → NN8Valid (g s) ∧ nn8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (g s) = nn8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 s)
    (st : NN8) (hst : NN8Valid st) :
    NN8Valid (chainNN8 f g st) ∧
    nn8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (chainNN8 f g st) = nn8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 st := by
  cases st with
  | mk z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    cases z with
    | nil =>
      unfold chainNN8
      dsimp only
      exact ⟨⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩, rfl⟩
    | cons zv zn =>
      unfold chainNN8
      dsimp only
      have hf1 := hf (NN8.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 acc) hst
      cases hfm : f (NN8.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 acc) with
      | mk zm d0 d1 d2 d3 d4 d5 d6 d7 accMid =>
        rw [hfm] at hf1
        rcases hf1 with ⟨hmV, hmE⟩
        cases zm with
        | nil =>
          dsimp only
          exact ⟨⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩, hmE⟩
        | cons zv2 zmn =>
          dsimp only
          rcases hg (NN8.mk (zv2 :: zmn) d0 d1 d2 d3 d4 d5 d6 d7 accMid) hmV with ⟨hgV, hgE⟩
          exact ⟨hgV, Eq.trans hgE hmE⟩

private theorem nn8SlowTail_eq_finSum {d : Nat}
    (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Int)
    (hz : z.length = d)
    (hc0 : c0.length = d) (hc1 : c1.length = d) (hc2 : c2.length = d) (hc3 : c3.length = d)
    (hc4 : c4.length = d) (hc5 : c5.length = d) (hc6 : c6.length = d) (hc7 : c7.length = d) :
    nn8SlowTail s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc =
      acc + normSq
        (vecSub
          (vecScale s2 (vecOfList d z))
          (matVec (matOfCols d 8 [c0, c1, c2, c3, c4, c5, c6, c7])
            (vecOfList 8 [u0, u1, u2, u3, u4, u5, u6, u7]))) := by
  induction d generalizing z c0 c1 c2 c3 c4 c5 c6 c7 acc with
  | zero =>
    cases z with
    | cons _ _ => nomatch hz
    | nil =>
      change acc = acc + 0
      omega
  | succ n ih =>
    cases z with | nil => nomatch hz | cons zv zn =>
    cases c0 with | nil => nomatch hc0 | cons q0 c0n =>
    cases c1 with | nil => nomatch hc1 | cons q1 c1n =>
    cases c2 with | nil => nomatch hc2 | cons q2 c2n =>
    cases c3 with | nil => nomatch hc3 | cons q3 c3n =>
    cases c4 with | nil => nomatch hc4 | cons q4 c4n =>
    cases c5 with | nil => nomatch hc5 | cons q5 c5n =>
    cases c6 with | nil => nomatch hc6 | cons q6 c6n =>
    cases c7 with | nil => nomatch hc7 | cons q7 c7n =>
    unfold nn8SlowTail
    dsimp only [headIntBus, tailIntBus]
    rw [ih zn c0n c1n c2n c3n c4n c5n c6n c7n _
          (Nat.succ.inj hz)
          (Nat.succ.inj hc0) (Nat.succ.inj hc1) (Nat.succ.inj hc2) (Nat.succ.inj hc3)
          (Nat.succ.inj hc4) (Nat.succ.inj hc5) (Nat.succ.inj hc6) (Nat.succ.inj hc7)]
    let tailNorm := normSq
      (vecSub
        (vecScale s2 (vecOfList n zn))
        (matVec (matOfCols n 8 [c0n, c1n, c2n, c3n, c4n, c5n, c6n, c7n])
          (vecOfList 8 [u0, u1, u2, u3, u4, u5, u6, u7])))
    let rFast := s2 * zv - (u0 * q0 + u1 * q1 + u2 * q2 + u3 * q3 + u4 * q4 + u5 * q5 + u6 * q6 + u7 * q7)
    let rCanon := s2 * zv - (q0 * u0 + (q1 * u1 + (q2 * u2 + (q3 * u3 + (q4 * u4 + (q5 * u5 + (q6 * u6 + (q7 * u7 + 0))))))))
    change (acc + rFast * rFast) + tailNorm = acc + (rCanon * rCanon + tailNorm)
    have hR : rFast = rCanon := by
      dsimp only [rFast, rCanon]
      rw [Int.mul_comm q0 u0, Int.mul_comm q1 u1, Int.mul_comm q2 u2, Int.mul_comm q3 u3,
          Int.mul_comm q4 u4, Int.mul_comm q5 u5, Int.mul_comm q6 u6, Int.mul_comm q7 u7]
      omega
    rw [hR]
    omega

private theorem busNullSq_eq_nullResidualSq {d2 k : Nat}
    (s : Int) (qCols : List (List Int)) (z2 : List Int)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hz2 : z2.length = d2) :
    busNullSq s qCols z2 =
      NullResidualSq s (matOfCols d2 k qCols) (vecOfList d2 z2) := by
  unfold busNullSq
  dsimp only
  rw [busProj_eq_colMatTransposeVec qCols z2 hqLen hqD2 hz2, strictNatBus_eq]
  generalize hu : colMatTransposeVec qCols z2 = u
  cases qCols with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons c0 r1 =>
  cases r1 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons c1 r2 =>
  cases r2 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons c2 r3 =>
  cases r3 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons c3 r4 =>
  cases r4 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons c4 r5 =>
  cases r5 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons c5 r6 =>
  cases r6 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons c6 r7 =>
  cases r7 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons c7 r8 =>
  cases r8 with
  | cons _ _ => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2
  | nil =>
    dsimp only
    cases u with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons u0 w1 =>
    cases w1 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons u1 w2 =>
    cases w2 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons u2 w3 =>
    cases w3 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons u3 w4 =>
    cases w4 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons u4 w5 =>
    cases w5 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons u5 w6 =>
    cases w6 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons u6 w7 =>
    cases w7 with | nil => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2 | cons u7 w8 =>
    cases w8 with
    | cons _ _ => exact fastNullResidualSq_eq s _ z2 hqLen hqD2 hz2
    | nil =>
      dsimp only
      simp only [strictInt_eq_bus]
      cases hqLen
      have hc0 : c0.length = d2 := hqD2 c0 (List.Mem.head _)
      have hc1 : c1.length = d2 := hqD2 c1 (List.Mem.tail _ (List.Mem.head _))
      have hc2 : c2.length = d2 := hqD2 c2 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _)))
      have hc3 : c3.length = d2 := hqD2 c3 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _))))
      have hc4 : c4.length = d2 := hqD2 c4 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _)))))
      have hc5 : c5.length = d2 := hqD2 c5 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _))))))
      have hc6 : c6.length = d2 := hqD2 c6 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _)))))))
      have hc7 : c7.length = d2 := hqD2 c7 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _))))))))
      let s2Nat := Nat.mul s.natAbs s.natAbs
      have hInitValid : NN8Valid (NN8.mk z2 c0 c1 c2 c3 c4 c5 c6 c7 0) :=
        ⟨Eq.trans hc0 hz2.symm, Eq.trans hc1 hz2.symm, Eq.trans hc2 hz2.symm, Eq.trans hc3 hz2.symm,
         Eq.trans hc4 hz2.symm, Eq.trans hc5 hz2.symm, Eq.trans hc6 hz2.symm, Eq.trans hc7 hz2.symm⟩
      have h16 := nn8Step16_spec s2Nat u0 u1 u2 u3 u4 u5 u6 u7
      have h32 := chainNN8_spec (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 _ _ h16 h16
      have h64 := chainNN8_spec (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 _ _ h32 h32
      have h128 := chainNN8_spec (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 _ _ h64 h64
      have h256 := chainNN8_spec (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 _ _ h128 h128
      have h512 := chainNN8_spec (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 _ _ h256 h256
      have h1024 := chainNN8_spec (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 _ _ h512 h512
      have h2048 := chainNN8_spec (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 _ _ h1024 h1024
      have h4096 := chainNN8_spec (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7 _ _ h2048 h2048
      have hNegDef : ∀ x : Int, Int.neg x = -x := fun _ => rfl
      simp only [hNegDef]
      have hRunEq :
          nn8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7
            (nn8Run4096 s2Nat (-u0) (-u1) (-u2) (-u3) (-u4) (-u5) (-u6) (-u7)
              (NN8.mk z2 c0 c1 c2 c3 c4 c5 c6 c7 0)) =
          nn8Eval (Int.ofNat s2Nat) u0 u1 u2 u3 u4 u5 u6 u7
            (NN8.mk z2 c0 c1 c2 c3 c4 c5 c6 c7 0) :=
        (h4096 (NN8.mk z2 c0 c1 c2 c3 c4 c5 c6 c7 0) hInitValid).2
      refine Eq.trans hRunEq ?_
      dsimp only [nn8Eval]
      rw [natAbs_mul_self_eq s]
      change nn8SlowTail (s * s) u0 u1 u2 u3 u4 u5 u6 u7 z2 c0 c1 c2 c3 c4 c5 c6 c7 0 =
        NullResidualSq s (matOfCols d2 8 [c0, c1, c2, c3, c4, c5, c6, c7]) (vecOfList d2 z2)
      rw [nn8SlowTail_eq_finSum (s * s) u0 u1 u2 u3 u4 u5 u6 u7
            z2 c0 c1 c2 c3 c4 c5 c6 c7 0 hz2 hc0 hc1 hc2 hc3 hc4 hc5 hc6 hc7,
          Int.zero_add, ← hu,
          colMatTransposeVec_eq_matVec_transpose (d := d2) (k := 8)
            [c0, c1, c2, c3, c4, c5, c6, c7] z2 rfl hqD2 hz2]
      rfl

private theorem busWhitenedResidualSq_eq {d1 d2 r k : Nat}
    (wRows pCols qCols : List (List Int)) (z1 z2 : List Int)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hpLen : pCols.length = k) (hpD1 : ∀ col ∈ pCols, col.length = d1)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hz1 : z1.length = d1) (hz2 : z2.length = d2) :
    busWhitenedResidualSq wRows pCols qCols z1 z2 =
      WhitenedResidualSq
        (matOfRows r k wRows) (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1) (vecOfList d2 z2) := by
  unfold busWhitenedResidualSq
  dsimp only
  rw [busProj_eq_colMatTransposeVec pCols z1 hpLen hpD1 hz1,
      busProj_eq_colMatTransposeVec qCols z2 hqLen hqD2 hz2]
  exact fastWhitenedResidualSq_eq wRows pCols qCols z1 z2 hwLen hwK hpLen hpD1 hqLen hqD2 hz1 hz2

private theorem busAlignmentResidualSq_eq {d1 d2 k : Nat}
    (pCols qCols : List (List Int)) (z1 z2 : List Int)
    (hpLen : pCols.length = k) (hpD1 : ∀ col ∈ pCols, col.length = d1)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hz1 : z1.length = d1) (hz2 : z2.length = d2) :
    busAlignmentResidualSq pCols qCols z1 z2 =
      AlignmentResidualSq
        (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1) (vecOfList d2 z2) := by
  unfold busAlignmentResidualSq
  dsimp only
  rw [busProj_eq_colMatTransposeVec pCols z1 hpLen hpD1 hz1,
      busProj_eq_colMatTransposeVec qCols z2 hqLen hqD2 hz2]
  exact fastAlignmentResidualSq_eq pCols qCols z1 z2 hpLen hpD1 hqLen hqD2 hz1 hz2

/-- Soundness of `fastMultiSlotNullCheck` across all `slot : Fin L`. -/
theorem fastMultiSlotNullCheck_sound {L d2 k : Nat}
    (s : Int) (qCols : List (List Int)) (epsNullSq : Int) (z2Slots : List (List Int))
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hzLen : z2Slots.length = L) (hzD2 : ∀ z2 ∈ z2Slots, z2.length = d2)
    (hCheck : fastMultiSlotNullCheck s qCols epsNullSq z2Slots = true) :
    ∀ slot : Fin L,
      NullResidualSq s (matOfCols d2 k qCols)
        (vecOfList d2 (listGetRow z2Slots slot.val)) ≤ epsNullSq := by
  induction L generalizing z2Slots with
  | zero =>
    intro slot
    exact absurd slot.isLt (Nat.not_lt_zero slot.val)
  | succ n ih =>
    cases z2Slots with
    | nil => nomatch hzLen
    | cons z0 zRest =>
      unfold fastMultiSlotNullCheck at hCheck
      rw [Bool.and_eq_true, decide_eq_true_eq] at hCheck
      rcases hCheck with ⟨h0, hRest⟩
      intro ⟨idx, isLt⟩
      cases idx with
      | zero =>
        change NullResidualSq s (matOfCols d2 k qCols) (vecOfList d2 z0) ≤ epsNullSq
        rw [← busNullSq_eq_nullResidualSq s qCols z0 hqLen hqD2 (hzD2 z0 (List.Mem.head zRest))]
        exact h0
      | succ j =>
        exact ih zRest
          (Nat.succ.inj hzLen)
          (fun z hz => hzD2 z (List.Mem.tail z0 hz))
          hRest
          ⟨j, Nat.lt_of_succ_lt_succ isLt⟩

/-- Soundness of `fastMultiSlotWhitenedCheck` across all `slot : Fin L`. -/
theorem fastMultiSlotWhitenedCheck_sound {L d1 d2 r k : Nat}
    (wRows pCols qCols : List (List Int)) (epsMahSq : Int)
    (z1Slots z2Slots : List (List Int))
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hpLen : pCols.length = k) (hpD1 : ∀ col ∈ pCols, col.length = d1)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hz1Len : z1Slots.length = L) (hz1D1 : ∀ z1 ∈ z1Slots, z1.length = d1)
    (hz2Len : z2Slots.length = L) (hz2D2 : ∀ z2 ∈ z2Slots, z2.length = d2)
    (hCheck : fastMultiSlotWhitenedCheck wRows pCols qCols epsMahSq z1Slots z2Slots = true) :
    ∀ slot : Fin L,
      WhitenedResidualSq
        (matOfRows r k wRows) (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 (listGetRow z1Slots slot.val))
        (vecOfList d2 (listGetRow z2Slots slot.val)) ≤ epsMahSq := by
  induction L generalizing z1Slots z2Slots with
  | zero =>
    intro slot
    exact absurd slot.isLt (Nat.not_lt_zero slot.val)
  | succ n ih =>
    cases z1Slots with
    | nil => nomatch hz1Len
    | cons z1_0 z1Rest =>
      cases z2Slots with
      | nil => nomatch hz2Len
      | cons z2_0 z2Rest =>
        unfold fastMultiSlotWhitenedCheck at hCheck
        dsimp only at hCheck
        rw [Bool.and_eq_true, decide_eq_true_eq] at hCheck
        rcases hCheck with ⟨h0, hRest⟩
        intro ⟨idx, isLt⟩
        cases idx with
        | zero =>
          change WhitenedResidualSq
            (matOfRows r k wRows) (matOfCols d1 k pCols) (matOfCols d2 k qCols)
            (vecOfList d1 z1_0) (vecOfList d2 z2_0) ≤ epsMahSq
          rw [← busWhitenedResidualSq_eq wRows pCols qCols z1_0 z2_0
                hwLen hwK hpLen hpD1 hqLen hqD2
                (hz1D1 z1_0 (List.Mem.head z1Rest))
                (hz2D2 z2_0 (List.Mem.head z2Rest))]
          exact h0
        | succ j =>
          exact ih z1Rest z2Rest
            (Nat.succ.inj hz1Len)
            (fun z hz => hz1D1 z (List.Mem.tail z1_0 hz))
            (Nat.succ.inj hz2Len)
            (fun z hz => hz2D2 z (List.Mem.tail z2_0 hz))
            hRest
            ⟨j, Nat.lt_of_succ_lt_succ isLt⟩

/-- Soundness of `fastMultiSlotIsoCheck` across all `slot : Fin L`. -/
theorem fastMultiSlotIsoCheck_sound {L d1 d2 k : Nat}
    (pCols qCols : List (List Int)) (epsIsoSq : Int)
    (z1Slots z2Slots : List (List Int))
    (hpLen : pCols.length = k) (hpD1 : ∀ col ∈ pCols, col.length = d1)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hz1Len : z1Slots.length = L) (hz1D1 : ∀ z1 ∈ z1Slots, z1.length = d1)
    (hz2Len : z2Slots.length = L) (hz2D2 : ∀ z2 ∈ z2Slots, z2.length = d2)
    (hCheck : fastMultiSlotIsoCheck pCols qCols epsIsoSq z1Slots z2Slots = true) :
    ∀ slot : Fin L,
      AlignmentResidualSq
        (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 (listGetRow z1Slots slot.val))
        (vecOfList d2 (listGetRow z2Slots slot.val)) ≤ epsIsoSq := by
  induction L generalizing z1Slots z2Slots with
  | zero =>
    intro slot
    exact absurd slot.isLt (Nat.not_lt_zero slot.val)
  | succ n ih =>
    cases z1Slots with
    | nil => nomatch hz1Len
    | cons z1_0 z1Rest =>
      cases z2Slots with
      | nil => nomatch hz2Len
      | cons z2_0 z2Rest =>
        unfold fastMultiSlotIsoCheck at hCheck
        dsimp only at hCheck
        rw [Bool.and_eq_true, decide_eq_true_eq] at hCheck
        rcases hCheck with ⟨h0, hRest⟩
        intro ⟨idx, isLt⟩
        cases idx with
        | zero =>
          change AlignmentResidualSq
            (matOfCols d1 k pCols) (matOfCols d2 k qCols)
            (vecOfList d1 z1_0) (vecOfList d2 z2_0) ≤ epsIsoSq
          rw [← busAlignmentResidualSq_eq pCols qCols z1_0 z2_0
                hpLen hpD1 hqLen hqD2
                (hz1D1 z1_0 (List.Mem.head z1Rest))
                (hz2D2 z2_0 (List.Mem.head z2Rest))]
          exact h0
        | succ j =>
          exact ih z1Rest z2Rest
            (Nat.succ.inj hz1Len)
            (fun z hz => hz1D1 z (List.Mem.tail z1_0 hz))
            (Nat.succ.inj hz2Len)
            (fun z hz => hz2D2 z (List.Mem.tail z2_0 hz))
            hRest
            ⟨j, Nat.lt_of_succ_lt_succ isLt⟩

private theorem withForcedVec_eq {α : Type} (xs : List Int) (k : List Int → α) :
    withForcedVec xs k = k xs := by
  unfold withForcedVec
  dsimp only
  rw [forceShortVec_eq]
  cases xs <;> rfl

private theorem listSubScaled_len_bus {d : Nat} (acc col : List Int) (c : Int)
    (hAcc : acc.length = d) (hCol : col.length = d) :
    (listSubScaled acc col c).length = d := by
  induction d generalizing acc col with
  | zero =>
    cases acc with
    | nil => rfl
    | cons _ _ => nomatch hAcc
  | succ n ih =>
    cases acc with
    | nil => nomatch hAcc
    | cons a acc' =>
      cases col with
      | nil => nomatch hCol
      | cons q col' =>
        unfold listSubScaled
        exact congrArg Nat.succ (ih acc' col' (Nat.succ.inj hAcc) (Nat.succ.inj hCol))

private theorem listSubScaled_eq_bus {d : Nat} (acc col : List Int) (c : Int)
    (hAcc : acc.length = d) (hCol : col.length = d) :
    vecOfList d (listSubScaled acc col c) =
      vecSub (vecOfList d acc) (vecScale c (vecOfList d col)) := by
  induction d generalizing acc col with
  | zero =>
    funext i
    exact absurd i.isLt (Nat.not_lt_zero i.val)
  | succ n ih =>
    cases acc with
    | nil => nomatch hAcc
    | cons a acc' =>
      cases col with
      | nil => nomatch hCol
      | cons q col' =>
        funext ⟨idx, isLt⟩
        cases idx with
        | zero => rfl
        | succ j =>
          exact congrFun
            (ih acc' col' (Nat.succ.inj hAcc) (Nat.succ.inj hCol))
            ⟨j, Nat.lt_of_succ_lt_succ isLt⟩

private theorem subColsScaled_len_bus {d k : Nat} (cols : List (List Int)) (u acc : List Int)
    (hColsLen : cols.length = k) (hColD : ∀ col ∈ cols, col.length = d)
    (hu : u.length = k) (hAcc : acc.length = d) :
    (subColsScaled cols u acc).length = d := by
  induction k generalizing cols u acc with
  | zero =>
    cases cols with
    | nil => exact hAcc
    | cons _ _ => nomatch hColsLen
  | succ n ih =>
    cases cols with
    | nil => nomatch hColsLen
    | cons col cols' =>
      cases u with
      | nil => nomatch hu
      | cons c u' =>
        unfold subColsScaled
        dsimp only
        have hCol : col.length = d := hColD col (List.Mem.head cols')
        have hNext : (listSubScaled acc col c).length = d :=
          listSubScaled_len_bus acc col c hAcc hCol
        exact ih cols' u' (listSubScaled acc col c)
          (Nat.succ.inj hColsLen)
          (fun c' hc' => hColD c' (List.Mem.tail col hc'))
          (Nat.succ.inj hu)
          hNext

private theorem subColsScaled_eq_bus {d k : Nat} (cols : List (List Int)) (u acc : List Int)
    (hColsLen : cols.length = k) (hColD : ∀ col ∈ cols, col.length = d)
    (hu : u.length = k) (hAcc : acc.length = d) :
    vecOfList d (subColsScaled cols u acc) =
      vecSub (vecOfList d acc) (matVec (matOfCols d k cols) (vecOfList k u)) := by
  induction k generalizing cols u acc with
  | zero =>
    cases cols with
    | nil =>
      funext i
      change listGetInt acc i.val = listGetInt acc i.val - 0
      omega
    | cons _ _ => nomatch hColsLen
  | succ n ih =>
    cases cols with
    | nil => nomatch hColsLen
    | cons col cols' =>
      cases u with
      | nil => nomatch hu
      | cons c u' =>
        unfold subColsScaled
        dsimp only
        have hCol : col.length = d := hColD col (List.Mem.head cols')
        have hNextLen : (listSubScaled acc col c).length = d :=
          listSubScaled_len_bus acc col c hAcc hCol
        rw [ih cols' u' (listSubScaled acc col c)
              (Nat.succ.inj hColsLen)
              (fun c' hc' => hColD c' (List.Mem.tail col hc'))
              (Nat.succ.inj hu)
              hNextLen]
        rw [listSubScaled_eq_bus acc col c hAcc hCol]
        funext i
        change (listGetInt acc i.val - c * listGetInt col i.val) -
            (matVec (matOfCols d n cols') (vecOfList n u')) i =
          listGetInt acc i.val -
            (listGetInt col i.val * c + (matVec (matOfCols d n cols') (vecOfList n u')) i)
        rw [Int.mul_comm c (listGetInt col i.val)]
        omega

private theorem fastDualDecompResidual_len_bus {r k : Nat}
    (s : Int) (wRows : List (List Int)) (h g : List Int)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hh : h.length = k) (hg : g.length = r) :
    (fastDualDecompResidual s wRows h g).length = k := by
  unfold fastDualDecompResidual
  rw [forceShortVec_eq]
  have hBase : (listScale s h).length = k := by
    rw [listScale_length]
    exact hh
  exact subColsScaled_len_bus wRows g (listScale s h) hwLen hwK hg hBase

private theorem fastDualDecompResidual_eq_bus {r k : Nat}
    (s : Int) (wRows : List (List Int)) (h g : List Int)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hh : h.length = k) (hg : g.length = r) :
    vecOfList k (fastDualDecompResidual s wRows h g) =
      dualDecompResidual s (matOfRows r k wRows) (vecOfList k h) (vecOfList r g) := by
  unfold fastDualDecompResidual dualDecompResidual
  rw [forceShortVec_eq]
  have hBase : (listScale s h).length = k := by
    rw [listScale_length]
    exact hh
  rw [subColsScaled_eq_bus wRows g (listScale s h) hwLen hwK hg hBase,
      listScale_eq_vecScale s h hh]
  rfl

private theorem fastEvalSingleSlot_eq {d2 r k : Nat}
    (qCols wRows : List (List Int)) (h g : List Int)
    (s sMah q tau epsMahSq epsIsoSq epsNullSq : Int) (z2 : List Int)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hh : h.length = k) (hg : g.length = r) (hz2 : z2.length = d2) :
    Option.map (vecOfList k)
      (fastEvalSingleSlot qCols wRows h g s sMah q tau epsMahSq epsIsoSq epsNullSq z2) =
      evalSingleSlot
        (matOfCols d2 k qCols) (matOfRows r k wRows)
        (vecOfList k h) (vecOfList r g)
        s sMah q tau epsMahSq epsIsoSq epsNullSq (vecOfList d2 z2) ∧
    (∀ code,
      fastEvalSingleSlot qCols wRows h g s sMah q tau epsMahSq epsIsoSq epsNullSq z2 = some code →
      code.length = k) := by
  unfold fastEvalSingleSlot evalSingleSlot
  dsimp only
  simp only [withForcedVec_eq, strictInt_eq_bus]
  rw [busNullSq_eq_nullResidualSq s qCols z2 hqLen hqD2 hz2,
      busProj_eq_colMatTransposeVec qCols z2 hqLen hqD2 hz2]
  split
  · exact ⟨rfl, fun _ hc => by nomatch hc⟩
  · have hu2Len : (colMatTransposeVec qCols z2).length = k := by
      rw [colMatTransposeVec_length]
      exact hqLen
    have hu2Eq :
        vecOfList k (colMatTransposeVec qCols z2) =
          projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2) :=
      colMatTransposeVec_eq_matVec_transpose qCols z2 hqLen hqD2 hz2
    have hCodeLen : (listQuantize q (colMatTransposeVec qCols z2)).length = k := by
      rw [listQuantize_length]
      exact hu2Len
    have hCodeEq :
        vecOfList k (listQuantize q (colMatTransposeVec qCols z2)) =
          quantizeVec q (projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2)) := by
      rw [listQuantize_eq_quantizeVec q _ hu2Len, hu2Eq]
    have hScaleLen :
        (listScale q (listQuantize q (colMatTransposeVec qCols z2))).length = k := by
      rw [listScale_length]
      exact hCodeLen
    have hDotEq :
        listDot h (listScale q (listQuantize q (colMatTransposeVec qCols z2))) =
          dot (vecOfList k h)
            (vecScale q (quantizeVec q (projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2)))) := by
      rw [listDot_eq_dot h _ hh hScaleLen, listScale_eq_vecScale q _ hCodeLen, hCodeEq]
    have hrHLen : (fastDualDecompResidual sMah wRows h g).length = k :=
      fastDualDecompResidual_len_bus sMah wRows h g hwLen hwK hh hg
    have hrHNormEq :
        listNormSq (fastDualDecompResidual sMah wRows h g) =
          normSq (dualDecompResidual sMah (matOfRows r k wRows) (vecOfList k h) (vecOfList r g)) := by
      rw [listNormSq_eq_normSq _ hrHLen,
          fastDualDecompResidual_eq_bus sMah wRows h g hwLen hwK hh hg]
    have hgNormEq : listNormSq g = normSq (vecOfList r g) :=
      listNormSq_eq_normSq g hg
    have hTwoEq :
        ∀ a b c : Int, fastTwoTermSqrtFreeCert a b c = twoTermSqrtFreeCert a b c :=
      fun _ _ _ => rfl
    rw [hDotEq, listL1Norm_eq_l1Norm h hh, hgNormEq, hrHNormEq, hTwoEq]
    split
    · refine ⟨?_, ?_⟩
      · dsimp only [Option.map]
        exact congrArg some hCodeEq
      · intro code hc
        injection hc with hcEq
        rw [← hcEq]
        exact hCodeLen
    · exact ⟨rfl, fun _ hc => by nomatch hc⟩

private theorem finSum_mul_left_bus {d : Nat} (q : Int) (f : Fin d → Int) :
    finSum d (fun i => q * f i) = q * finSum d f := by
  induction d with
  | zero =>
    unfold finSum
    exact (Int.mul_zero q).symm
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i : Fin n => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩), ← Int.mul_add]

private theorem evalSingleSlot_sound {d1 d2 r k : Nat}
    (P : Mat d1 k) (Q : Mat d2 k) (W : Mat r k)
    (h : Vec k) (g : Vec r)
    (s sMah q tau epsMahSq epsIsoSq epsNullSq : Int)
    (z1 : Vec d1) (z2 : Vec d2) (code : Vec k)
    (hsMah : 0 < sMah)
    (hEval : evalSingleSlot Q W h g s sMah q tau epsMahSq epsIsoSq epsNullSq z2 = some code)
    (hMah : WhitenedResidualSq W P Q z1 z2 ≤ epsMahSq)
    (hIso : AlignmentResidualSq P Q z1 z2 ≤ epsIsoSq) :
    NullResidualSq s Q z2 ≤ epsNullSq ∧
      code = quantizeVec q (projectSubspace Q z2) ∧
      tau ≤ dot h (vecScale q code) ∧
      tau ≤ dot h (matVec (transpose P) z1) := by
  unfold evalSingleSlot at hEval
  split at hEval
  · nomatch hEval
  · next hNotNull =>
    have hNull : NullResidualSq s Q z2 ≤ epsNullSq := by
      if hn : NullResidualSq s Q z2 ≤ epsNullSq then
        exact hn
      else
        exact absurd hn hNotNull
    dsimp only at hEval
    split at hEval
    · next hGate =>
      injection hEval with hCodeEq
      rw [Bool.and_eq_true, decide_eq_true_eq] at hGate
      rcases hGate with ⟨⟨hq, hmEff_nn⟩, hTwo⟩
      let u1 := matVec (transpose P) z1
      let u2 := projectSubspace Q z2
      let c0 := quantizeVec q u2
      let mEff := dot h (vecScale q c0) - q * l1Norm h - tau
      let rH := dualDecompResidual sMah W h g
      have hRoundPt :
          ∀ i : Fin k, h i * (q * c0 i - u2 i) ≤ q * Platonic.Bisimulation.intAbs (h i) := by
        intro i
        rcases quantized_reconstruction_error_lt_step q (u2 i) hq with ⟨_, _, habs_lt⟩
        have hd_le :
            Platonic.Bisimulation.intAbs (q * quantizeCoord q (u2 i) - u2 i) ≤ q :=
          Int.le_of_lt habs_lt
        unfold Platonic.Bisimulation.intAbs at hd_le ⊢
        split
        · next hhi =>
          have hd_q : q * c0 i - u2 i ≤ q := by
            change q * quantizeCoord q (u2 i) - u2 i ≤ q
            split at hd_le <;> omega
          have hmul : h i * (q * c0 i - u2 i) ≤ h i * q :=
            mul_le_mul_nonneg_left_bus hhi hd_q
          rw [Int.mul_comm q (h i)]
          exact hmul
        · next hhi =>
          have hnhi : 0 ≤ -(h i) := by omega
          have hnd_q : -(q * c0 i - u2 i) ≤ q := by
            change -(q * quantizeCoord q (u2 i) - u2 i) ≤ q
            split at hd_le <;> omega
          have hmul : (-(h i)) * (-(q * c0 i - u2 i)) ≤ (-(h i)) * q :=
            mul_le_mul_nonneg_left_bus hnhi hnd_q
          rw [Int.neg_mul_neg, Int.mul_comm (-(h i)) q] at hmul
          exact hmul
      have hRoundSum : dot h (vecSub (vecScale q c0) u2) ≤ q * l1Norm h := by
        change finSum k (fun i => h i * (q * c0 i - u2 i)) ≤
          q * finSum k (fun i => Platonic.Bisimulation.intAbs (h i))
        rw [← finSum_mul_left_bus q (fun i => Platonic.Bisimulation.intAbs (h i))]
        exact finSum_le_bus _ _ hRoundPt
      rw [dot_sub_right] at hRoundSum
      have hmEff_le_m2 : mEff ≤ dot h u2 - tau := by
        change dot h (vecScale q c0) - q * l1Norm h - tau ≤ dot h u2 - tau
        omega
      have hl1_nn : 0 ≤ l1Norm h := l1Norm_nonneg h
      have hq_nn : 0 ≤ q := by omega
      have hSlack_nn : 0 ≤ q * l1Norm h := Int.mul_nonneg hq_nn hl1_nn
      have hCodeSafe : tau ≤ dot h (vecScale q code) := by
        rw [← hCodeEq]
        change tau ≤ dot h (vecScale q c0)
        have _ : 0 ≤ mEff := hmEff_nn
        omega
      let du := vecSub u1 u2
      have ha : (dot g (matVec W du)) * (dot g (matVec W du)) ≤ normSq g * epsMahSq :=
        Int.le_trans
          (cauchy_schwarz_int g (matVec W du))
          (mul_le_mul_nonneg_left_bus (normSq_nonneg g) hMah)
      have hb : (dot rH du) * (dot rH du) ≤ normSq rH * epsIsoSq :=
        Int.le_trans
          (cauchy_schwarz_int rH du)
          (mul_le_mul_nonneg_left_bus (normSq_nonneg rH) hIso)
      have hTwoBds :=
        two_term_sqrt_free_sound
          (dot g (matVec W du)) (dot rH du)
          (normSq g * epsMahSq) (normSq rH * epsIsoSq)
          (sMah * mEff) ha hb hTwo
      have hNegLe : -(dot g (matVec W du) + dot rH du) ≤ sMah * mEff := hTwoBds.2
      have hsMah_nn : 0 ≤ sMah := by omega
      have hmEff_m2_scaled : sMah * mEff ≤ sMah * (dot h u2 - tau) :=
        mul_le_mul_nonneg_left_bus hsMah_nn hmEff_le_m2
      have hDecomp : sMah * dot h du = dot g (matVec W du) + dot rH du :=
        scaled_dot_eq_whitened_plus_residual sMah W h du g
      have hScaled1 : 0 ≤ sMah * (dot h u1 - tau) := by
        have hSub : dot h du = dot h u1 - dot h u2 := dot_sub_right h u1 u2
        have hLin :
            sMah * (dot h u1 - tau) = sMah * (dot h u2 - tau) + sMah * (dot h u1 - dot h u2) := by
          rw [Int.mul_sub, Int.mul_sub, Int.mul_sub]
          omega
        rw [← hSub, hDecomp] at hLin
        have _ := hNegLe
        have _ := hmEff_m2_scaled
        omega
      have hDiff1 : 0 ≤ dot h u1 - tau := nonneg_of_pos_mul_nonneg_bus hsMah hScaled1
      have hSourceSafe : tau ≤ dot h (matVec (transpose P) z1) := by
        change tau ≤ dot h u1
        omega
      exact ⟨hNull, hCodeEq.symm, hCodeSafe, hSourceSafe⟩
    · nomatch hEval

private theorem fastEvalSlotsAux_eq {L d2 r k : Nat}
    (qCols wRows hRows gRows : List (List Int))
    (s sMah q : Int) (taus : List Int)
    (epsMahSq epsIsoSq epsNullSq : Int)
    (z2Slots : List (List Int)) (offset : Nat)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hhLen : hRows.length = L) (hhK : ∀ row ∈ hRows, row.length = k)
    (hgLen : gRows.length = L) (hgR : ∀ row ∈ gRows, row.length = r)
    (htLen : taus.length = L)
    (hzLen : z2Slots.length = L) (hzD2 : ∀ z2 ∈ z2Slots, z2.length = d2) :
    multiSlotDecisionOfFast L k
      (fastEvalSlotsAux qCols wRows s sMah q epsMahSq epsIsoSq epsNullSq
        z2Slots hRows gRows taus offset) =
      evalSlotsCanonAux
        (matOfCols d2 k qCols) (matOfRows r k wRows)
        L (matOfRows L k hRows) (matOfRows L r gRows)
        s sMah q (vecOfList L taus)
        epsMahSq epsIsoSq epsNullSq
        (fun slot => vecOfList d2 (listGetRow z2Slots slot.val))
        offset := by
  induction L generalizing hRows gRows taus z2Slots offset with
  | zero =>
    cases z2Slots with
    | nil =>
      apply congrArg MultiSlotDecision.PassPacket
      funext slot
      exact absurd slot.isLt (Nat.not_lt_zero slot.val)
    | cons _ _ => nomatch hzLen
  | succ n ih =>
    cases z2Slots with
    | nil => nomatch hzLen
    | cons z0 zRest =>
      cases hRows with
      | nil => nomatch hhLen
      | cons h0 hRest =>
        cases gRows with
        | nil => nomatch hgLen
        | cons g0 gRest =>
          cases taus with
          | nil => nomatch htLen
          | cons t0 tRest =>
            unfold fastEvalSlotsAux evalSlotsCanonAux
            dsimp only [headRowBus, tailRowsBus, headScalarBus, tailScalarsBus]
            have hh0 : h0.length = k := hhK h0 (List.Mem.head hRest)
            have hg0 : g0.length = r := hgR g0 (List.Mem.head gRest)
            have hz0 : z0.length = d2 := hzD2 z0 (List.Mem.head zRest)
            rcases fastEvalSingleSlot_eq qCols wRows h0 g0 s sMah q t0
                epsMahSq epsIsoSq epsNullSq z0
                hqLen hqD2 hwLen hwK hh0 hg0 hz0 with ⟨hSlotEq, _⟩
            have hMatH0 : matOfRows (n + 1) k (h0 :: hRest) ⟨0, Nat.zero_lt_succ n⟩ = vecOfList k h0 := rfl
            have hMatG0 : matOfRows (n + 1) r (g0 :: gRest) ⟨0, Nat.zero_lt_succ n⟩ = vecOfList r g0 := rfl
            have hVecT0 : vecOfList (n + 1) (t0 :: tRest) ⟨0, Nat.zero_lt_succ n⟩ = t0 := rfl
            have hRowZ0 : listGetRow (z0 :: zRest) 0 = z0 := rfl
            rw [hMatH0, hMatG0, hVecT0, hRowZ0]
            cases hFast0 : fastEvalSingleSlot qCols wRows h0 g0 s sMah q t0
                epsMahSq epsIsoSq epsNullSq z0 with
            | none =>
              rw [hFast0] at hSlotEq
              dsimp only [Option.map] at hSlotEq
              rw [← hSlotEq]
              rfl
            | some code0 =>
              rw [hFast0] at hSlotEq
              dsimp only [Option.map] at hSlotEq
              rw [← hSlotEq]
              dsimp only
              have hIH :=
                ih hRest gRest tRest zRest (offset + 1)
                  (Nat.succ.inj hhLen) (fun row hr => hhK row (List.Mem.tail h0 hr))
                  (Nat.succ.inj hgLen) (fun row hr => hgR row (List.Mem.tail g0 hr))
                  (Nat.succ.inj htLen)
                  (Nat.succ.inj hzLen) (fun z hz => hzD2 z (List.Mem.tail z0 hz))
              have hTailH :
                  (fun i : Fin n => matOfRows (n + 1) k (h0 :: hRest) ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) =
                    matOfRows n k hRest := rfl
              have hTailG :
                  (fun i : Fin n => matOfRows (n + 1) r (g0 :: gRest) ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) =
                    matOfRows n r gRest := rfl
              have hTailT :
                  (fun i : Fin n => vecOfList (n + 1) (t0 :: tRest) ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) =
                    vecOfList n tRest := rfl
              have hTailZ :
                  (fun i : Fin n => vecOfList d2 (listGetRow (z0 :: zRest) (i.val + 1))) =
                    (fun i : Fin n => vecOfList d2 (listGetRow zRest i.val)) := rfl
              rw [hTailH, hTailG, hTailT, hTailZ, ← hIH]
              cases fastEvalSlotsAux qCols wRows s sMah q epsMahSq epsIsoSq epsNullSq
                  zRest hRest gRest tRest (offset + 1) with
              | HaltedSlot haltedIdx => rfl
              | PassPacket tailCodes =>
                apply congrArg MultiSlotDecision.PassPacket
                funext ⟨idx, isLt⟩
                cases idx with
                | zero => rfl
                | succ j =>
                  unfold consSlot
                  split
                  · next h => exact absurd h (Nat.succ_ne_zero j)
                  · rfl

/-- Exact decision reflection between `fastEvaluateMultiSlotMahalanobis` and canonical
    `evaluateMultiSlotMahalanobis`. -/
theorem fastEvaluateMultiSlotMahalanobis_eq {L d2 r k : Nat}
    (qCols wRows hRows gRows : List (List Int))
    (s sMah q : Int) (taus : List Int)
    (epsMahSq epsIsoSq epsNullSq : Int)
    (z2Slots : List (List Int))
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hhLen : hRows.length = L) (hhK : ∀ row ∈ hRows, row.length = k)
    (hgLen : gRows.length = L) (hgR : ∀ row ∈ gRows, row.length = r)
    (htLen : taus.length = L)
    (hzLen : z2Slots.length = L) (hzD2 : ∀ z2 ∈ z2Slots, z2.length = d2) :
    multiSlotDecisionOfFast L k
      (fastEvaluateMultiSlotMahalanobis
        qCols wRows hRows gRows s sMah q taus epsMahSq epsIsoSq epsNullSq z2Slots) =
      evaluateMultiSlotMahalanobis
        (matOfCols d2 k qCols) (matOfRows r k wRows)
        (matOfRows L k hRows) (matOfRows L r gRows)
        s sMah q (vecOfList L taus)
        epsMahSq epsIsoSq epsNullSq
        (fun slot => vecOfList d2 (listGetRow z2Slots slot.val)) :=
  fastEvalSlotsAux_eq qCols wRows hRows gRows s sMah q taus
    epsMahSq epsIsoSq epsNullSq z2Slots 0
    hqLen hqD2 hwLen hwK hhLen hhK hgLen hgR htLen hzLen hzD2

private theorem evalSlotsCanonAux_sound {d1 d2 r k : Nat}
    (P : Mat d1 k) (Q : Mat d2 k) (W : Mat r k) :
    ∀ (L : Nat)
      (H : Mat L k) (G : Mat L r)
      (s sMah q : Int) (tau : Vec L)
      (epsMahSq epsIsoSq epsNullSq : Int)
      (Z1 : Fin L → Vec d1) (Z2 : Fin L → Vec d2)
      (offset : Nat) (packet : LatentPacket L k),
      0 < sMah →
      evalSlotsCanonAux Q W L H G s sMah q tau epsMahSq epsIsoSq epsNullSq Z2 offset =
        MultiSlotDecision.PassPacket packet →
      (∀ slot : Fin L, WhitenedResidualSq W P Q (Z1 slot) (Z2 slot) ≤ epsMahSq) →
      (∀ slot : Fin L, AlignmentResidualSq P Q (Z1 slot) (Z2 slot) ≤ epsIsoSq) →
      ∀ slot : Fin L,
        NullResidualSq s Q (Z2 slot) ≤ epsNullSq ∧
        packet slot = quantizeVec q (projectSubspace Q (Z2 slot)) ∧
        tau slot ≤ dot (H slot) (vecScale q (packet slot)) ∧
        tau slot ≤ dot (H slot) (matVec (transpose P) (Z1 slot))
  | 0, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, slot =>
    absurd slot.isLt (Nat.not_lt_zero slot.val)
  | n + 1, H, G, s, sMah, q, tau, epsMahSq, epsIsoSq, epsNullSq,
    Z1, Z2, offset, packet, hsMah, hEval, hMah, hIso, ⟨idx, isLt⟩ => by
    unfold evalSlotsCanonAux at hEval
    dsimp only at hEval
    let i0 : Fin (n + 1) := ⟨0, Nat.zero_lt_succ n⟩
    cases h0 : evalSingleSlot Q W (H i0) (G i0) s sMah q (tau i0)
        epsMahSq epsIsoSq epsNullSq (Z2 i0) with
    | none =>
      rw [h0] at hEval
      nomatch hEval
    | some code0 =>
      rw [h0] at hEval
      dsimp only at hEval
      cases hTail : evalSlotsCanonAux Q W n
          (fun i => H ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
          (fun i => G ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
          s sMah q
          (fun i => tau ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
          epsMahSq epsIsoSq epsNullSq
          (fun i => Z2 ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
          (offset + 1) with
      | HaltedSlot _ =>
        rw [hTail] at hEval
        nomatch hEval
      | PassPacket tailPkt =>
        rw [hTail] at hEval
        injection hEval with hPktEq
        rw [← hPktEq]
        cases idx with
        | zero =>
          have hCons0 : consSlot code0 tailPkt i0 = code0 := rfl
          rw [hCons0]
          exact evalSingleSlot_sound P Q W (H i0) (G i0) s sMah q (tau i0)
            epsMahSq epsIsoSq epsNullSq (Z1 i0) (Z2 i0) code0 hsMah h0 (hMah i0) (hIso i0)
        | succ j =>
          let sj : Fin n := ⟨j, Nat.lt_of_succ_lt_succ isLt⟩
          have hConsSucc :
              consSlot code0 tailPkt ⟨j + 1, isLt⟩ = tailPkt sj := by
            unfold consSlot
            split
            · next h => exact absurd h (Nat.succ_ne_zero j)
            · rfl
          rw [hConsSucc]
          exact evalSlotsCanonAux_sound P Q W n
            (fun i => H ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
            (fun i => G ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
            s sMah q
            (fun i => tau ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
            epsMahSq epsIsoSq epsNullSq
            (fun i => Z1 ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
            (fun i => Z2 ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
            (offset + 1) tailPkt hsMah hTail
            (fun i => hMah ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
            (fun i => hIso ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
            sj

/-- **Headline (`fastEvaluateMultiSlotMahalanobis_sound`):**
    Covers the `PassPacket` outcome only. If `0 < sMah`, the lists have the stated lengths, and
    `fastEvaluateMultiSlotMahalanobis ... z2Slots = PassPacket packetRows` (the evaluator reads
    the target slots only), and if for **every** `slot : Fin L` the pair residual bounds
    `WhitenedResidualSq ≤ epsMahSq` and `AlignmentResidualSq ≤ epsIsoSq` hold (hypotheses about
    both `Z₁ slot` and `Z₂ slot`), then for every slot: `NullResidualSq s Q (Z₂ slot) ≤ epsNullSq`;
    the packet row equals the quantized projection of `Z₂ slot`;
    `tau_slot ≤ ⟨H_slot, q · packet_slot⟩`; and `tau_slot ≤ ⟨H_slot, Pᵀ (Z₁ slot)⟩`. -/
theorem fastEvaluateMultiSlotMahalanobis_sound {L d1 d2 r k : Nat}
    (pCols qCols wRows hRows gRows : List (List Int))
    (s sMah q : Int) (taus : List Int)
    (epsMahSq epsIsoSq epsNullSq : Int)
    (z1Slots z2Slots packetRows : List (List Int))
    (hsMah : 0 < sMah)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hhLen : hRows.length = L) (hhK : ∀ row ∈ hRows, row.length = k)
    (hgLen : gRows.length = L) (hgR : ∀ row ∈ gRows, row.length = r)
    (htLen : taus.length = L)
    (hz2Len : z2Slots.length = L) (hz2D2 : ∀ z2 ∈ z2Slots, z2.length = d2)
    (hEval :
      fastEvaluateMultiSlotMahalanobis
        qCols wRows hRows gRows s sMah q taus epsMahSq epsIsoSq epsNullSq z2Slots =
        FastMultiSlotDecision.PassPacket packetRows)
    (hMah : ∀ slot : Fin L,
      WhitenedResidualSq
        (matOfRows r k wRows) (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 (listGetRow z1Slots slot.val))
        (vecOfList d2 (listGetRow z2Slots slot.val)) ≤ epsMahSq)
    (hIso : ∀ slot : Fin L,
      AlignmentResidualSq
        (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 (listGetRow z1Slots slot.val))
        (vecOfList d2 (listGetRow z2Slots slot.val)) ≤ epsIsoSq) :
    ∀ slot : Fin L,
      NullResidualSq s (matOfCols d2 k qCols)
        (vecOfList d2 (listGetRow z2Slots slot.val)) ≤ epsNullSq ∧
      packetOfLists L k packetRows slot =
        quantizeVec q
          (projectSubspace (matOfCols d2 k qCols)
            (vecOfList d2 (listGetRow z2Slots slot.val))) ∧
      vecOfList L taus slot ≤
        dot (matOfRows L k hRows slot)
          (vecScale q (packetOfLists L k packetRows slot)) ∧
      vecOfList L taus slot ≤
        dot (matOfRows L k hRows slot)
          (matVec (transpose (matOfCols d1 k pCols))
            (vecOfList d1 (listGetRow z1Slots slot.val))) := by
  have hCanon :
      evaluateMultiSlotMahalanobis
        (matOfCols d2 k qCols) (matOfRows r k wRows)
        (matOfRows L k hRows) (matOfRows L r gRows)
        s sMah q (vecOfList L taus)
        epsMahSq epsIsoSq epsNullSq
        (fun slot => vecOfList d2 (listGetRow z2Slots slot.val)) =
        MultiSlotDecision.PassPacket (packetOfLists L k packetRows) := by
    rw [← fastEvaluateMultiSlotMahalanobis_eq
          qCols wRows hRows gRows s sMah q taus epsMahSq epsIsoSq epsNullSq z2Slots
          hqLen hqD2 hwLen hwK hhLen hhK hgLen hgR htLen hz2Len hz2D2,
        hEval]
    rfl
  exact evalSlotsCanonAux_sound
    (matOfCols d1 k pCols) (matOfCols d2 k qCols) (matOfRows r k wRows)
    L (matOfRows L k hRows) (matOfRows L r gRows)
    s sMah q (vecOfList L taus)
    epsMahSq epsIsoSq epsNullSq
    (fun slot => vecOfList d1 (listGetRow z1Slots slot.val))
    (fun slot => vecOfList d2 (listGetRow z2Slots slot.val))
    0 (packetOfLists L k packetRows)
    hsMah hCanon hMah hIso

/-! ## 6. Closed Zero-Axiom (`[]`) `L = 4` Multi-Slot Bus Witness -/

def busWitnessPCols : List (List Int) :=
  [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0]]

def busWitnessQCols : List (List Int) :=
  [[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0]]

def busWitnessWRows : List (List Int) :=
  [[10, 0, 0, 0], [0, 10, 0, 0]]

def busWitnessHRows : List (List Int) :=
  [[1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0], [2, -1, 0, 0]]

def busWitnessGRows : List (List Int) :=
  [[1, 0], [0, 1], [1, 1], [2, -1]]

def busWitnessTaus : List Int := [10, 10, 20, 10]

def busWitnessZ1Slots : List (List Int) :=
  [[20, 4, 0, 0, 3],
   [4, 20, 0, 0, -2],
   [18, 18, 0, 0, 1],
   [20, 8, 0, 0, -1]]

def busWitnessZ2CleanSlots : List (List Int) :=
  [[21, 5, 10, -10, 1, -1],
   [5, 21, 10, -10, 0, 2],
   [19, 19, 10, -10, -2, 1],
   [21, 9, 10, -10, 1, 2]]

def busWitnessZ2StegoSlots : List (List Int) :=
  [[22, 6, 11, -9, -2, 2],
   [6, 22, 11, -9, 2, -1],
   [18, 18, 11, -9, 1, -2],
   [22, 10, 11, -9, -2, -1]]

def busWitnessZ2NullSlot2 : List (List Int) :=
  [[21, 5, 10, -10, 1, -1],
   [5, 21, 10, -10, 0, 2],
   [19, 19, 10, -10, 3, -3],
   [21, 9, 10, -10, 1, 2]]

def busWitnessZ2MarginSlot3 : List (List Int) :=
  [[21, 5, 10, -10, 1, -1],
   [5, 21, 10, -10, 0, 2],
   [19, 19, 10, -10, -2, 1],
   [13, 9, 10, -10, 1, 2]]

def busWitnessExpectedPacket : List (List Int) :=
  [[5, 1, 2, -3],
   [1, 5, 2, -3],
   [4, 4, 2, -3],
   [5, 2, 2, -3]]

/-- **Headline (`multislot_bus_l4_witness`):**
    Closed zero-axiom (`[]`) `decide` example for an `L = 4` (`d₁ = 5 → d₂ = 6, k = 4, r = 2`)
    multi-slot bus:
    1. The 4 clean slots satisfy the whitened (`≤ 200`), isotropic (`≤ 250`), and residual
       (`≤ 10`) checks, and the evaluator returns `PassPacket busWitnessExpectedPacket`; the
       isotropic `fastSinglePassHalfspaceCert` on the first slot's data returns `false`.
    2. The perturbed slots `busWitnessZ2StegoSlots` produce the same
       `PassPacket busWitnessExpectedPacket`.
    3. `busWitnessZ2NullSlot2` fails the residual check and the evaluator returns
       `HaltedSlot 2`; `busWitnessZ2MarginSlot3` passes the residual check and the evaluator
       returns `HaltedSlot 3`. -/
theorem multislot_bus_l4_witness :
    fastMultiSlotWhitenedCheck busWitnessWRows busWitnessPCols busWitnessQCols 200
        busWitnessZ1Slots busWitnessZ2CleanSlots = true ∧
      fastMultiSlotIsoCheck busWitnessPCols busWitnessQCols 250
        busWitnessZ1Slots busWitnessZ2CleanSlots = true ∧
      fastMultiSlotNullCheck 1 busWitnessQCols 10 busWitnessZ2CleanSlots = true ∧
      fastSinglePassHalfspaceCert busWitnessQCols [1, 0, 0, 0] 10 250
        [21, 5, 10, -10, 1, -1] = false ∧
      fastMultiSlotDecisionEqBool
        (fastEvaluateMultiSlotMahalanobis
          busWitnessQCols busWitnessWRows busWitnessHRows busWitnessGRows
          1 10 4 busWitnessTaus 200 250 10 busWitnessZ2CleanSlots)
        (FastMultiSlotDecision.PassPacket busWitnessExpectedPacket) = true ∧
      fastMultiSlotDecisionEqBool
        (fastEvaluateMultiSlotMahalanobis
          busWitnessQCols busWitnessWRows busWitnessHRows busWitnessGRows
          1 10 4 busWitnessTaus 200 250 10 busWitnessZ2StegoSlots)
        (FastMultiSlotDecision.PassPacket busWitnessExpectedPacket) = true ∧
      fastMultiSlotNullCheck 1 busWitnessQCols 10 busWitnessZ2NullSlot2 = false ∧
      fastMultiSlotDecisionEqBool
        (fastEvaluateMultiSlotMahalanobis
          busWitnessQCols busWitnessWRows busWitnessHRows busWitnessGRows
          1 10 4 busWitnessTaus 200 250 10 busWitnessZ2NullSlot2)
        (FastMultiSlotDecision.HaltedSlot 2) = true ∧
      fastMultiSlotNullCheck 1 busWitnessQCols 10 busWitnessZ2MarginSlot3 = true ∧
      fastMultiSlotDecisionEqBool
        (fastEvaluateMultiSlotMahalanobis
          busWitnessQCols busWitnessWRows busWitnessHRows busWitnessGRows
          1 10 4 busWitnessTaus 200 250 10 busWitnessZ2MarginSlot3)
        (FastMultiSlotDecision.HaltedSlot 3) = true := by
  decide

end Platonic.MultiSlotBus

namespace Platonic
export Platonic.MultiSlotBus
  (LatentPacket MultiSlotDecision packetEqBool multiSlotDecisionEqBool
   projectPacket quantizePacket packetSub packetL1Norm packetL1Drift
   symRange enumBoxVecs enumBoxPackets
   evalSingleSlot evaluateMultiSlotMahalanobis
   FastMultiSlotDecision packetOfLists multiSlotDecisionOfFast
   listPacketEqBool fastMultiSlotDecisionEqBool
   fastMultiSlotNullCheck fastMultiSlotWhitenedCheck fastMultiSlotIsoCheck
   fastEvalSingleSlot fastEvaluateMultiSlotMahalanobis)
end Platonic
