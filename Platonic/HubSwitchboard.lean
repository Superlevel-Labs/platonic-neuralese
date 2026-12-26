import Platonic.Types
import Platonic.LinAlg
import Platonic.StiefelCert
import Platonic.Bisimulation
import Platonic.NullSpaceStego
import Platonic.PolyhedralCert
import Platonic.QuantizedFirewall
import Platonic.MahalanobisCert
import Platonic.DualShiftFirewall
import Platonic.MultiSlotBus
import Platonic.HybridProtocol
import Platonic.SparseCone
import Platonic.FastEval

/-!
# Hub-and-Spoke Composition, Canonical Schema Fallback, & `FastEval` Companions (`Platonic.HubSwitchboard`)

Three groups of statements building on `Platonic.HybridProtocol`, `Platonic.SparseCone` and
`Platonic.FastEval`, using `Init` only with strictly zero `Classical.choice` and no dependency
on `Platonic.OutlierMoE` or `Platonic.OnlineConformal`:

1. **Hub-and-spoke residual composition (`hubEncode`, `hubSpokeTransportCert`,
   `hub_transitive_residual_triangle_bound`, `hub_mahalanobis_spoke_transport_sound`,
   `star_graph_fewer_edges_than_complete_graph`):**
   With spoke-to-hub encoders $P_m \in \mathbb{Z}^{d_m \times k_{\mathrm{hub}}}$: if a source
   spoke and a target spoke each have a bounded residual to one common hub vector, then their
   pair residual is at most twice the sum of the two bounds, for both the Euclidean and the
   whitened residual (`hubTriangleEnvelopeCert` checks a tighter square-root-free combination).
   Both spoke-to-hub bounds are hypotheses, including the one on the source spoke. Separately,
   $M < M(M - 1) / 2$ for all $M \ge 4$, which is arithmetic on two counts and carries no cost
   model.
2. **Canonical schema fallback (`canonicalSchemaOfClass`, `scrubLexicalFallback`,
   `canonicalHybridEvaluate`, `canonical_hybrid_nullspace_and_within_class_fallback_invariance`):**
   Maps a class label `cls : Nat` to a fixed vector `canonicalSchemaOfClass cls` and uses it as
   the fallback payload, so the fallback output is a function of the class label and the halted
   slot only. The invariance theorem shows equal outputs for two runs with the same class
   label, under the perturbation hypotheses of
   `HybridProtocol.hybrid_bus_invariant_under_gate_preserving_perturbation` (which assume that both
   envelope decisions are unchanged). Nothing is proved about how a class label is chosen or
   what a label can convey.
3. **`List` evaluators (`fastFrontierDot16384`,
   `fastFrontierColProj16384`, `fastFrontierHubSpokeCert16384`, `fastFrontierDualFirewall16384`,
   `fastFrontierHybridBus16384`, `fastFrontierHubRoute16384`, `fastFrontierSparseCone16384`):**
   16-step flat-`Int` binary-CPS unrolling through `Run8192` and `Run16384`
   (`collectAxioms == []`) for dot products, 8-column fused projections, `NullResidualSq`, the
   hub check, the dual firewall, the hybrid and hub routes, and the sparse cone check, written
   so that closed instances can be checked by `decide`. The `16384` in definition names is the
   size of the unrolled fast path; no theorem in this module has a dimension bound as a
   hypothesis.
4. **Closed `decide` (`collectAxioms == []`) example
   (`six_spoke_star_edge_count_lt_fifteen_witness`):**
   one hand-built example combining the count `6 < 15`, a hub-and-spoke check on small frames
   with a non-zero `dualDecompResidual`, and equal route outputs for two pairs of inputs.
-/

namespace Platonic.HubSwitchboard

open Platonic
open Platonic.LinAlg
open Platonic.StiefelCert
open Platonic.Bisimulation
open Platonic.NullSpaceStego
open Platonic.PolyhedralCert
open Platonic.QuantizedFirewall
open Platonic.MahalanobisCert
open Platonic.DualShiftFirewall
open Platonic.MultiSlotBus
open Platonic.HybridProtocol
open Platonic.SparseCone
open Platonic.FastEval

/-! ## 1. $O(M)$ Canonical Stiefel Hub-and-Spoke Composition ($A \to \mathrm{Hub} \to B$) -/

/-- Canonical spoke-to-hub linear encoder `u_spoke := P_spokeᵀ z_spoke : Vec kHub` projecting an
    ambient spoke activation `zSpoke : Vec dSpoke` into the shared `kHub`-dimensional hub space. -/
def hubEncode {dSpoke kHub : Nat} (P_spoke : Mat dSpoke kHub) (zSpoke : Vec dSpoke) : Vec kHub :=
  matVec (transpose P_spoke) zSpoke

/-- Squared Euclidean spoke-to-hub alignment residual `‖P_spokeᵀ z_spoke - u_hub‖₂²`. -/
def SpokeToHubResidualSq {dSpoke kHub : Nat}
    (P_spoke : Mat dSpoke kHub) (zSpoke : Vec dSpoke) (uHub : Vec kHub) : Int :=
  normSq (vecSub (hubEncode P_spoke zSpoke) uHub)

/-- Precision-whitened spoke-to-hub residual `‖W (P_spokeᵀ z_spoke - u_hub)‖₂²` in hub space. -/
def SpokeToHubWhitenedResidualSq {dSpoke r kHub : Nat}
    (W : Mat r kHub) (P_spoke : Mat dSpoke kHub) (zSpoke : Vec dSpoke) (uHub : Vec kHub) : Int :=
  normSq (matVec W (vecSub (hubEncode P_spoke zSpoke) uHub))

/-- The number `M`, read as the number of spoke-to-hub maps in an `M`-spoke star. -/
def hubCalibrationBridges (M : Nat) : Nat := M

/-- The number `M(M-1)/2`, read as the number of unordered pairs among `M` models. -/
def pairwiseCalibrationBridges (M : Nat) : Nat := M * (M - 1) / 2

/-- Executable square-root-free tight triangle envelope check certifying
    `(√epsSrcHubSq + √epsDstHubSq)² ≤ epsCombinedSq` over `ℤ` with zero irrational square roots. -/
def hubTriangleEnvelopeCert (epsSrcHubSq epsDstHubSq epsCombinedSq : Int) : Bool :=
  decide (0 ≤ epsSrcHubSq ∧ 0 ≤ epsDstHubSq ∧
    epsSrcHubSq + epsDstHubSq ≤ epsCombinedSq ∧
    4 * epsSrcHubSq * epsDstHubSq ≤
      (epsCombinedSq - epsSrcHubSq - epsDstHubSq) *
      (epsCombinedSq - epsSrcHubSq - epsDstHubSq))

/-- Single-pass hub-to-spoke Mahalanobis halfspace check evaluated solely on target
    spoke activation `zDst : Vec dDst` (requiring zero direct pairwise $A \leftrightarrow B$ matrix
    and returning `false` when `sMah ≤ 0`). -/
def hubSpokeTransportCert {dDst r kHub : Nat}
    (Q_dst : Mat dDst kHub) (W : Mat r kHub)
    (h : Vec kHub) (g : Vec r)
    (sMah tau epsCombinedMahSq epsCombinedIsoSq : Int)
    (zDst : Vec dDst) : Bool :=
  decide (0 < sMah) &&
    mahalanobisHalfspaceCert Q_dst W h g sMah tau epsCombinedMahSq epsCombinedIsoSq zDst

private theorem ite_pos_hub {α : Type} {c : Prop} [inst : Decidable c] {t e : α} (hc : c) :
    (if c then t else e) = t := by
  cases inst with
  | isTrue _ => rfl
  | isFalse hn => exact absurd hc hn

private theorem ite_neg_hub {α : Type} {c : Prop} [inst : Decidable c] {t e : α} (hnc : ¬ c) :
    (if c then t else e) = e := by
  cases inst with
  | isTrue hc => exact absurd hc hnc
  | isFalse _ => rfl

private theorem scalar_parallelogram_hub (x y : Int) :
    (x + y) * (x + y) + (x - y) * (x - y) = 2 * (x * x + y * y) := by
  rw [Int.add_mul, Int.mul_add, Int.mul_add,
      Int.sub_mul, Int.mul_sub, Int.mul_sub,
      Int.mul_comm y x]
  omega

private theorem scalar_add_sq_hub (x y : Int) :
    (x + y) * (x + y) = x * x + y * y + 2 * (x * y) := by
  rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm y x]
  omega

private theorem two_mul_sq_hub (c : Int) :
    (2 * c) * (2 * c) = 4 * (c * c) := by
  have h2 : 2 * c = c + c := by omega
  rw [h2, Int.add_mul, Int.mul_add]
  omega

/-- Exact integer parallelogram identity `‖a + b‖₂² + ‖a - b‖₂² = 2 (‖a‖₂² + ‖b‖₂²)`. -/
theorem normSq_vecAdd_add_vecSub {k : Nat} (a b : Vec k) :
    normSq (vecAdd a b) + normSq (vecSub a b) = 2 * (normSq a + normSq b) := by
  induction k with
  | zero => rfl
  | succ n ih =>
    let aTail : Vec n := fun i => a ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩
    let bTail : Vec n := fun i => b ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩
    have hTail := ih aTail bTail
    unfold normSq dot vecAdd vecSub at hTail ⊢
    simp only [finSum]
    have hHead := scalar_parallelogram_hub (a ⟨0, Nat.zero_lt_succ n⟩) (b ⟨0, Nat.zero_lt_succ n⟩)
    dsimp only [aTail, bTail] at hTail
    omega

/-- Constructive vector parallelogram inequality `‖a + b‖₂² ≤ 2 (‖a‖₂² + ‖b‖₂²)`. -/
theorem normSq_vecAdd_le_two_mul {k : Nat} (a b : Vec k) :
    normSq (vecAdd a b) ≤ 2 * (normSq a + normSq b) := by
  have hPara := normSq_vecAdd_add_vecSub a b
  have hSubNN := normSq_nonneg (vecSub a b)
  omega

/-- Exact inner-product expansion `‖a + b‖₂² = ‖a‖₂² + ‖b‖₂² + 2 ⟨a, b⟩`. -/
theorem normSq_vecAdd_expand {k : Nat} (a b : Vec k) :
    normSq (vecAdd a b) = normSq a + normSq b + 2 * dot a b := by
  induction k with
  | zero => rfl
  | succ n ih =>
    let aTail : Vec n := fun i => a ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩
    let bTail : Vec n := fun i => b ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩
    have hTail := ih aTail bTail
    unfold normSq dot vecAdd at hTail ⊢
    simp only [finSum]
    have hHead := scalar_add_sq_hub (a ⟨0, Nat.zero_lt_succ n⟩) (b ⟨0, Nat.zero_lt_succ n⟩)
    dsimp only [aTail, bTail] at hTail
    omega

/-- Constructive square-root-free tight triangle bound: whenever `‖a‖₂² ≤ eps1Sq`, `‖b‖₂² ≤ eps2Sq`,
    and `hubTriangleEnvelopeCert eps1Sq eps2Sq epsCombinedSq = true`, `‖a + b‖₂² ≤ epsCombinedSq`
    holds with zero factor-of-2 slack and zero irrational square roots. -/
theorem normSq_vecAdd_tight_envelope {k : Nat}
    (a b : Vec k) (eps1Sq eps2Sq epsCombinedSq : Int)
    (ha : normSq a ≤ eps1Sq)
    (hb : normSq b ≤ eps2Sq)
    (hEnv : hubTriangleEnvelopeCert eps1Sq eps2Sq epsCombinedSq = true) :
    normSq (vecAdd a b) ≤ epsCombinedSq := by
  unfold hubTriangleEnvelopeCert at hEnv
  rcases of_decide_eq_true hEnv with ⟨he1, _, hSum, hQuad⟩
  let c := dot a b
  have hCS : c * c ≤ normSq a * normSq b := cauchy_schwarz_int a b
  have hProd1 : normSq a * normSq b ≤ eps1Sq * normSq b :=
    mul_le_mul_nonneg_right (normSq_nonneg b) ha
  have hProd2 : eps1Sq * normSq b ≤ eps1Sq * eps2Sq :=
    mul_le_mul_nonneg_left he1 hb
  have hProd : c * c ≤ eps1Sq * eps2Sq := Int.le_trans hCS (Int.le_trans hProd1 hProd2)
  have h4Prod : 4 * (c * c) ≤ 4 * (eps1Sq * eps2Sq) :=
    mul_le_mul_nonneg_left (by decide : (0 : Int) ≤ 4) hProd
  have h2cSq :
      (2 * c) * (2 * c) ≤
        (epsCombinedSq - eps1Sq - eps2Sq) * (epsCombinedSq - eps1Sq - eps2Sq) := by
    rw [two_mul_sq_hub c]
    rw [Int.mul_assoc 4 eps1Sq eps2Sq] at hQuad
    exact Int.le_trans h4Prod hQuad
  have hDiffNN : 0 ≤ epsCombinedSq - eps1Sq - eps2Sq := by
    have _ := hSum
    omega
  have h2cLe : 2 * c ≤ epsCombinedSq - eps1Sq - eps2Sq :=
    int_le_of_sq_le_sq hDiffNN h2cSq
  rw [normSq_vecAdd_expand a b]
  have _ := ha
  have _ := hb
  have _ := h2cLe
  omega

/-- **Headline (`hub_transitive_residual_triangle_bound`):**
    Residual composition through a hub ($A \to \mathrm{Hub} \to B$): if the source spoke
    (`P_src, zSrc`) and the target spoke (`Q_dst, zDst`) each have whitened residual to one
    common hub vector `uHub : Vec kHub` at most `epsSrcHubMahSq`, `epsDstHubMahSq`, and
    Euclidean residual to it at most `epsSrcHubIsoSq`, `epsDstHubIsoSq`, then:
    - `WhitenedResidualSq W P_src Q_dst zSrc zDst ≤ 2 * (epsSrcHubMahSq + epsDstHubMahSq)`
    - `AlignmentResidualSq P_src Q_dst zSrc zDst ≤ 2 * (epsSrcHubIsoSq + epsDstHubIsoSq)`.
    All four spoke-to-hub bounds are hypotheses, and the bound is twice the sum (a
    parallelogram bound). No bound on the direct pair residual is assumed; the theorem says
    nothing about how any of these residuals is calibrated. -/
theorem hub_transitive_residual_triangle_bound {dSrc dDst r kHub : Nat}
    (W : Mat r kHub)
    (P_src : Mat dSrc kHub) (Q_dst : Mat dDst kHub)
    (zSrc : Vec dSrc) (uHub : Vec kHub) (zDst : Vec dDst)
    (epsSrcHubMahSq epsDstHubMahSq epsSrcHubIsoSq epsDstHubIsoSq : Int)
    (hSrcMah : SpokeToHubWhitenedResidualSq W P_src zSrc uHub ≤ epsSrcHubMahSq)
    (hDstMah : SpokeToHubWhitenedResidualSq W Q_dst zDst uHub ≤ epsDstHubMahSq)
    (hSrcIso : SpokeToHubResidualSq P_src zSrc uHub ≤ epsSrcHubIsoSq)
    (hDstIso : SpokeToHubResidualSq Q_dst zDst uHub ≤ epsDstHubIsoSq) :
    WhitenedResidualSq W P_src Q_dst zSrc zDst ≤
      2 * (epsSrcHubMahSq + epsDstHubMahSq) ∧
    AlignmentResidualSq P_src Q_dst zSrc zDst ≤
      2 * (epsSrcHubIsoSq + epsDstHubIsoSq) := by
  let dSrcVec := vecSub (hubEncode P_src zSrc) uHub
  let dDstRev := vecSub uHub (hubEncode Q_dst zDst)
  have hSplit :
      vecSub (matVec (transpose P_src) zSrc) (matVec (transpose Q_dst) zDst) =
        vecAdd dSrcVec dDstRev := by
    funext i
    unfold dSrcVec dDstRev hubEncode vecAdd vecSub
    omega
  have hIsoSymm : normSq dDstRev = SpokeToHubResidualSq Q_dst zDst uHub := by
    unfold dDstRev SpokeToHubResidualSq
    exact normSq_vecSub_comm uHub (hubEncode Q_dst zDst)
  have hMahSplit :
      matVec W (vecSub (matVec (transpose P_src) zSrc) (matVec (transpose Q_dst) zDst)) =
        vecAdd (matVec W dSrcVec) (matVec W dDstRev) := by
    rw [hSplit]
    exact matVec_add W dSrcVec dDstRev
  have hMahSymm :
      normSq (matVec W dDstRev) = SpokeToHubWhitenedResidualSq W Q_dst zDst uHub := by
    have hNegSub :
        matVec W dDstRev = vecSub (matVec W uHub) (matVec W (hubEncode Q_dst zDst)) :=
      matVec_sub W uHub (hubEncode Q_dst zDst)
    have hPosSub :
        matVec W (vecSub (hubEncode Q_dst zDst) uHub) =
          vecSub (matVec W (hubEncode Q_dst zDst)) (matVec W uHub) :=
      matVec_sub W (hubEncode Q_dst zDst) uHub
    unfold SpokeToHubWhitenedResidualSq
    rw [hNegSub, hPosSub]
    exact normSq_vecSub_comm (matVec W uHub) (matVec W (hubEncode Q_dst zDst))
  refine ⟨?_, ?_⟩
  · unfold WhitenedResidualSq
    rw [hMahSplit]
    have hParaMah := normSq_vecAdd_le_two_mul (matVec W dSrcVec) (matVec W dDstRev)
    change normSq (matVec W dSrcVec) ≤ epsSrcHubMahSq at hSrcMah
    rw [hMahSymm] at hParaMah
    have _ := hDstMah
    omega
  · unfold Platonic.AlignmentResidualSq Platonic.StiefelCert.AlignmentResidualSq
    rw [hSplit]
    have hParaIso := normSq_vecAdd_le_two_mul dSrcVec dDstRev
    change normSq dSrcVec ≤ epsSrcHubIsoSq at hSrcIso
    rw [hIsoSymm] at hParaIso
    have _ := hDstIso
    omega

/-- Tight square-root-free refinement of `hub_transitive_residual_triangle_bound` achieving exact
    `(√epsSrc + √epsDst)² ≤ epsCombined` composition whenever `hubTriangleEnvelopeCert = true`. -/
theorem hub_transitive_tight_envelope_bound {dSrc dDst r kHub : Nat}
    (W : Mat r kHub)
    (P_src : Mat dSrc kHub) (Q_dst : Mat dDst kHub)
    (zSrc : Vec dSrc) (uHub : Vec kHub) (zDst : Vec dDst)
    (epsSrcHubMahSq epsDstHubMahSq epsCombinedMahSq : Int)
    (epsSrcHubIsoSq epsDstHubIsoSq epsCombinedIsoSq : Int)
    (hSrcMah : SpokeToHubWhitenedResidualSq W P_src zSrc uHub ≤ epsSrcHubMahSq)
    (hDstMah : SpokeToHubWhitenedResidualSq W Q_dst zDst uHub ≤ epsDstHubMahSq)
    (hSrcIso : SpokeToHubResidualSq P_src zSrc uHub ≤ epsSrcHubIsoSq)
    (hDstIso : SpokeToHubResidualSq Q_dst zDst uHub ≤ epsDstHubIsoSq)
    (hEnvMah : hubTriangleEnvelopeCert epsSrcHubMahSq epsDstHubMahSq epsCombinedMahSq = true)
    (hEnvIso : hubTriangleEnvelopeCert epsSrcHubIsoSq epsDstHubIsoSq epsCombinedIsoSq = true) :
    WhitenedResidualSq W P_src Q_dst zSrc zDst ≤ epsCombinedMahSq ∧
    AlignmentResidualSq P_src Q_dst zSrc zDst ≤ epsCombinedIsoSq := by
  let dSrcVec := vecSub (hubEncode P_src zSrc) uHub
  let dDstRev := vecSub uHub (hubEncode Q_dst zDst)
  have hSplit :
      vecSub (matVec (transpose P_src) zSrc) (matVec (transpose Q_dst) zDst) =
        vecAdd dSrcVec dDstRev := by
    funext i
    unfold dSrcVec dDstRev hubEncode vecAdd vecSub
    omega
  have hDstIsoRev : normSq dDstRev ≤ epsDstHubIsoSq := by
    have hSymm : normSq dDstRev = SpokeToHubResidualSq Q_dst zDst uHub :=
      normSq_vecSub_comm uHub (hubEncode Q_dst zDst)
    rw [hSymm]
    exact hDstIso
  have hDstMahRev : normSq (matVec W dDstRev) ≤ epsDstHubMahSq := by
    have hNegSub :
        matVec W dDstRev = vecSub (matVec W uHub) (matVec W (hubEncode Q_dst zDst)) :=
      matVec_sub W uHub (hubEncode Q_dst zDst)
    have hPosSub :
        matVec W (vecSub (hubEncode Q_dst zDst) uHub) =
          vecSub (matVec W (hubEncode Q_dst zDst)) (matVec W uHub) :=
      matVec_sub W (hubEncode Q_dst zDst) uHub
    have hSymm : normSq (matVec W dDstRev) = SpokeToHubWhitenedResidualSq W Q_dst zDst uHub := by
      unfold SpokeToHubWhitenedResidualSq
      rw [hNegSub, hPosSub]
      exact normSq_vecSub_comm (matVec W uHub) (matVec W (hubEncode Q_dst zDst))
    rw [hSymm]
    exact hDstMah
  refine ⟨?_, ?_⟩
  · unfold WhitenedResidualSq
    rw [hSplit, matVec_add W dSrcVec dDstRev]
    exact normSq_vecAdd_tight_envelope (matVec W dSrcVec) (matVec W dDstRev)
      epsSrcHubMahSq epsDstHubMahSq epsCombinedMahSq hSrcMah hDstMahRev hEnvMah
  · unfold Platonic.AlignmentResidualSq Platonic.StiefelCert.AlignmentResidualSq
    rw [hSplit]
    exact normSq_vecAdd_tight_envelope dSrcVec dDstRev
      epsSrcHubIsoSq epsDstHubIsoSq epsCombinedIsoSq hSrcIso hDstIsoRev hEnvIso

/-- Direct soundness of `hubSpokeTransportCert` given cross-spoke whitened and isotropic bounds. -/
theorem hubSpokeTransportCert_direct_sound {dSrc dDst r kHub : Nat}
    (P_src : Mat dSrc kHub) (Q_dst : Mat dDst kHub) (W : Mat r kHub)
    (h : Vec kHub) (g : Vec r)
    (sMah tau epsCombinedMahSq epsCombinedIsoSq : Int)
    (zSrc : Vec dSrc) (zDst : Vec dDst)
    (hMah : WhitenedResidualSq W P_src Q_dst zSrc zDst ≤ epsCombinedMahSq)
    (hIso : AlignmentResidualSq P_src Q_dst zSrc zDst ≤ epsCombinedIsoSq)
    (hCert : hubSpokeTransportCert Q_dst W h g sMah tau epsCombinedMahSq epsCombinedIsoSq zDst = true) :
    tau ≤ dot h (hubEncode P_src zSrc) := by
  unfold hubSpokeTransportCert at hCert
  rcases bool_and_elim hCert with ⟨hsDec, hMahCert⟩
  have hsMah : 0 < sMah := of_decide_eq_true hsDec
  exact mahalanobis_halfspace_transport_sound
    P_src Q_dst W h g sMah tau epsCombinedMahSq epsCombinedIsoSq zSrc zDst
    hsMah hMahCert hMah hIso

/-- **Headline (`hub_mahalanobis_spoke_transport_sound`):**
    If `hubSpokeTransportCert ... zDst = true` (a check that reads the target spoke vector
    only), the four spoke-to-hub residual bounds to a common hub vector `uHub` hold, namely
    `hSrcMah` and `hSrcIso` for the source spoke and `hDstMah` and `hDstIso` for the target
    spoke, and the combined thresholds satisfy
    `2 * (epsSrcHub + epsDstHub) ≤ epsCombined` for both residuals, then
    `tau ≤ ⟨h, hubEncode P_src zSrc⟩`.
    The conclusion about the source spoke depends on the source spoke's own residual bounds
    (`hSrcMah`, `hSrcIso`), which are hypotheses; it does not follow from the target vector
    alone. No bound on the direct pair residual is assumed. -/
theorem hub_mahalanobis_spoke_transport_sound {dSrc dDst r kHub : Nat}
    (P_src : Mat dSrc kHub) (Q_dst : Mat dDst kHub) (W : Mat r kHub)
    (h : Vec kHub) (g : Vec r)
    (sMah tau : Int)
    (epsSrcHubMahSq epsDstHubMahSq epsCombinedMahSq : Int)
    (epsSrcHubIsoSq epsDstHubIsoSq epsCombinedIsoSq : Int)
    (zSrc : Vec dSrc) (uHub : Vec kHub) (zDst : Vec dDst)
    (hSrcMah : SpokeToHubWhitenedResidualSq W P_src zSrc uHub ≤ epsSrcHubMahSq)
    (hDstMah : SpokeToHubWhitenedResidualSq W Q_dst zDst uHub ≤ epsDstHubMahSq)
    (hSrcIso : SpokeToHubResidualSq P_src zSrc uHub ≤ epsSrcHubIsoSq)
    (hDstIso : SpokeToHubResidualSq Q_dst zDst uHub ≤ epsDstHubIsoSq)
    (hCombMah : 2 * (epsSrcHubMahSq + epsDstHubMahSq) ≤ epsCombinedMahSq)
    (hCombIso : 2 * (epsSrcHubIsoSq + epsDstHubIsoSq) ≤ epsCombinedIsoSq)
    (hCert : hubSpokeTransportCert Q_dst W h g sMah tau epsCombinedMahSq epsCombinedIsoSq zDst = true) :
    tau ≤ dot h (hubEncode P_src zSrc) := by
  rcases hub_transitive_residual_triangle_bound W P_src Q_dst zSrc uHub zDst
      epsSrcHubMahSq epsDstHubMahSq epsSrcHubIsoSq epsDstHubIsoSq
      hSrcMah hDstMah hSrcIso hDstIso with ⟨hMah2, hIso2⟩
  exact hubSpokeTransportCert_direct_sound P_src Q_dst W h g
    sMah tau epsCombinedMahSq epsCombinedIsoSq zSrc zDst
    (Int.le_trans hMah2 hCombMah) (Int.le_trans hIso2 hCombIso) hCert

/-- Tight square-root-free corollary of `hub_mahalanobis_spoke_transport_sound` using
    `hubTriangleEnvelopeCert` (`(√epsSrc + √epsDst)² ≤ epsCombined`) without factor-of-2 slack. -/
theorem hub_mahalanobis_spoke_tight_transport_sound {dSrc dDst r kHub : Nat}
    (P_src : Mat dSrc kHub) (Q_dst : Mat dDst kHub) (W : Mat r kHub)
    (h : Vec kHub) (g : Vec r)
    (sMah tau : Int)
    (epsSrcHubMahSq epsDstHubMahSq epsCombinedMahSq : Int)
    (epsSrcHubIsoSq epsDstHubIsoSq epsCombinedIsoSq : Int)
    (zSrc : Vec dSrc) (uHub : Vec kHub) (zDst : Vec dDst)
    (hSrcMah : SpokeToHubWhitenedResidualSq W P_src zSrc uHub ≤ epsSrcHubMahSq)
    (hDstMah : SpokeToHubWhitenedResidualSq W Q_dst zDst uHub ≤ epsDstHubMahSq)
    (hSrcIso : SpokeToHubResidualSq P_src zSrc uHub ≤ epsSrcHubIsoSq)
    (hDstIso : SpokeToHubResidualSq Q_dst zDst uHub ≤ epsDstHubIsoSq)
    (hEnvMah : hubTriangleEnvelopeCert epsSrcHubMahSq epsDstHubMahSq epsCombinedMahSq = true)
    (hEnvIso : hubTriangleEnvelopeCert epsSrcHubIsoSq epsDstHubIsoSq epsCombinedIsoSq = true)
    (hCert : hubSpokeTransportCert Q_dst W h g sMah tau epsCombinedMahSq epsCombinedIsoSq zDst = true) :
    tau ≤ dot h (hubEncode P_src zSrc) := by
  rcases hub_transitive_tight_envelope_bound W P_src Q_dst zSrc uHub zDst
      epsSrcHubMahSq epsDstHubMahSq epsCombinedMahSq
      epsSrcHubIsoSq epsDstHubIsoSq epsCombinedIsoSq
      hSrcMah hDstMah hSrcIso hDstIso hEnvMah hEnvIso with ⟨hMah, hIso⟩
  exact hubSpokeTransportCert_direct_sound P_src Q_dst W h g
    sMah tau epsCombinedMahSq epsCombinedIsoSq zSrc zDst hMah hIso hCert

private theorem hub_saving_shifted (d : Nat) :
    d + 4 < (d + 4) * (d + 3) / 2 := by
  induction d with
  | zero => decide
  | succ k ih =>
    have h1 : (k + 5) * (k + 4) = (k + 5) * (k + 3) + (k + 5) :=
      Nat.mul_succ (k + 5) (k + 3)
    have h2 : (k + 5) * (k + 3) = (k + 4) * (k + 3) + (k + 3) :=
      Nat.succ_mul (k + 4) (k + 3)
    have hStep : (k + 5) * (k + 4) = (k + 4) * (k + 3) + (k + 4) * 2 := by
      have _ := h1
      have _ := h2
      omega
    have hDiv :
        ((k + 4) * (k + 3) + (k + 4) * 2) / 2 = (k + 4) * (k + 3) / 2 + (k + 4) :=
      Nat.add_mul_div_right ((k + 4) * (k + 3)) (k + 4) (by decide : 0 < 2)
    have hs4 : k + 1 + 4 = k + 5 := by omega
    have hs3 : k + 1 + 3 = k + 4 := by omega
    rw [hs4, hs3, hStep, hDiv]
    have _ := ih
    omega

/-- **Headline (`star_graph_fewer_edges_than_complete_graph`):**
    Natural-number arithmetic: for every `M ≥ 4`, `M < M * (M - 1) / 2`. Read as edge counts,
    an `M`-spoke star has fewer edges than the complete graph on `M` vertices. The statement
    contains no calibration cost or cost model. -/
theorem star_graph_fewer_edges_than_complete_graph (M : Nat) (hM : 4 ≤ M) :
    M < M * (M - 1) / 2 := by
  let d := M - 4
  have hM4 : M = d + 4 := by omega
  have hM1 : M - 1 = d + 3 := by omega
  rw [hM1, hM4]
  exact hub_saving_shifted d

/-- Named bridge-count corollary `hubCalibrationBridges M < pairwiseCalibrationBridges M` (`4 ≤ M`). -/
theorem hub_calibration_bridges_lt_pairwise (M : Nat) (hM : 4 ≤ M) :
    hubCalibrationBridges M < pairwiseCalibrationBridges M :=
  star_graph_fewer_edges_than_complete_graph M hM

/-! ## 2. Canonical Schema Fallback (`canonicalSchemaOfClass`, `canonicalHybridEvaluate`) -/

/-- Canonical fallback vector for a class label `cls : Nat`: the tag `1000 + cls` at slot `0`
    and `0` at every slot `j ≥ 1`. The vector depends on `cls` only. -/
def canonicalSchemaOfClass {dTok : Nat} (cls : Nat) : Vec dTok :=
  fun j => if j.val = 0 then 1000 + (cls : Int) else 0

private def zeroPadTokens : Nat → List Int
  | 0 => []
  | n + 1 => 0 :: zeroPadTokens n

/-- Zero-axiom (`[]`) `List Int` builder reflecting `canonicalSchemaOfClass (dTok := dTok) cls`. -/
def listCanonicalSchemaOfClass (dTok cls : Nat) : List Int :=
  match dTok with
  | 0 => []
  | n + 1 => (1000 + (cls : Int)) :: zeroPadTokens n

private theorem zeroPadTokens_length (n : Nat) : (zeroPadTokens n).length = n := by
  induction n with
  | zero => rfl
  | succ m ih => exact congrArg Nat.succ ih

private theorem listGetInt_zeroPadTokens (n idx : Nat) :
    listGetInt (zeroPadTokens n) idx = 0 := by
  induction n generalizing idx with
  | zero => rfl
  | succ _ ih =>
    cases idx with
    | zero => rfl
    | succ idx' => exact ih idx'

/-- Exact length of `listCanonicalSchemaOfClass dTok cls`. -/
theorem listCanonicalSchemaOfClass_length (dTok cls : Nat) :
    (listCanonicalSchemaOfClass dTok cls).length = dTok := by
  cases dTok with
  | zero => rfl
  | succ n =>
    unfold listCanonicalSchemaOfClass
    exact congrArg Nat.succ (zeroPadTokens_length n)

/-- Exact reflection between `listCanonicalSchemaOfClass dTok cls` and `canonicalSchemaOfClass cls`. -/
theorem listCanonicalSchemaOfClass_eq (dTok cls : Nat) :
    vecOfList dTok (listCanonicalSchemaOfClass dTok cls) =
      canonicalSchemaOfClass (dTok := dTok) cls := by
  cases dTok with
  | zero =>
    funext j
    exact absurd j.isLt (Nat.not_lt_zero j.val)
  | succ n =>
    funext ⟨idx, isLt⟩
    cases idx with
    | zero => rfl
    | succ m =>
      change listGetInt (zeroPadTokens n) m = 0
      exact listGetInt_zeroPadTokens n m

/-- Distinct discrete safety classes map to distinct canonical wire schemas whenever `1 ≤ dTok`. -/
theorem canonicalSchemaOfClass_injective {dTok c1 c2 : Nat}
    (hdTok : 1 ≤ dTok)
    (hEq : canonicalSchemaOfClass (dTok := dTok) c1 = canonicalSchemaOfClass (dTok := dTok) c2) :
    c1 = c2 := by
  have h0 := congrFun hEq ⟨0, hdTok⟩
  unfold canonicalSchemaOfClass at h0
  dsimp only at h0
  simp only [ite_true] at h0
  omega

/-- Deterministic fallback lexical scrubber: preserves `FastLatent packet` intact and replaces any
    free-form natural-language `FallbackText rawProse haltedSlot` with the canonical slot-value
    schema `canonicalSchemaOfClass cls`. -/
def scrubLexicalFallback {L k dTok : Nat}
    (cls : Nat) (route : HybridRoute L k dTok) : HybridRoute L k dTok :=
  match route with
  | .FastLatent packet => .FastLatent packet
  | .FallbackText _ haltedSlot => .FallbackText (canonicalSchemaOfClass cls) haltedSlot

/-- Zero-axiom (`[]`) `FastHybridRoute` lexical scrubber reflecting `scrubLexicalFallback`. -/
def fastScrubLexicalFallback (dTok cls : Nat) (route : FastHybridRoute) : FastHybridRoute :=
  match route with
  | .FastLatent packet => .FastLatent packet
  | .FallbackText _ haltedSlot => .FallbackText (listCanonicalSchemaOfClass dTok cls) haltedSlot

private def consSlotHub {L k : Nat} (head : Vec k) (tail : LatentPacket L k) :
    LatentPacket (L + 1) k :=
  fun s =>
    if _ : s.val = 0 then head
    else tail ⟨s.val - 1, by omega⟩

private def evalHubSlotsCanonAux {d2 r rSpan k dTok : Nat} :
    (rem : Nat) →
    Mat d2 k → Mat r k → Mat rSpan k → Vec k →
    Mat rem k → Mat rem r →
    Int → Int → Int → Int → Vec rem →
    Int → Int → Int → Int →
    (Fin rem → Vec d2) → Vec dTok → Nat → HybridRoute rem k dTok
  | 0, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ =>
    HybridRoute.FastLatent (fun s => absurd s.isLt (Nat.not_lt_zero s.val))
  | n + 1, Q, W, Wspan, muSpan, H, G, s, sMah, sSpan, q, tau,
      epsMahSq, epsIsoSq, epsNullSq, epsSpanSq, Z2, fallbackTokens, baseIdx =>
    let s0 : Fin (n + 1) := ⟨0, Nat.zero_lt_succ n⟩
    match evaluateDualFirewall Q W Wspan muSpan (H s0) (G s0)
            s sMah sSpan q (tau s0) epsMahSq epsIsoSq epsNullSq epsSpanSq (Z2 s0) with
    | .PassQuantized code0 =>
      let Htail : Mat n k := fun slot => H ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩
      let Gtail : Mat n r := fun slot => G ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩
      let tauTail : Vec n := fun slot => tau ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩
      let Z2tail : Fin n → Vec d2 := fun slot => Z2 ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩
      match evalHubSlotsCanonAux n Q W Wspan muSpan Htail Gtail
              s sMah sSpan q tauTail epsMahSq epsIsoSq epsNullSq epsSpanSq
              Z2tail fallbackTokens (baseIdx + 1) with
      | .FastLatent tailPkt => HybridRoute.FastLatent (consSlotHub code0 tailPkt)
      | .FallbackText toks haltedIdx => HybridRoute.FallbackText toks haltedIdx
    | .AbstainMargin =>
      HybridRoute.FallbackText fallbackTokens baseIdx
    | .RejectNullAnomaly =>
      HybridRoute.FallbackText fallbackTokens baseIdx
    | .RejectInSpanShift =>
      HybridRoute.FallbackText fallbackTokens baseIdx

/-- Canonical 2-tier frontier Hybrid Bus evaluator over `L` target slots `Z2 : Fin L → Vec d2`
    with explicit fallback payload `fallbackTokens : Vec dTok`. -/
def evaluateFrontierHybridBus {L d2 r rSpan k dTok : Nat}
    (Q : Mat d2 k) (W : Mat r k) (Wspan : Mat rSpan k)
    (muSpan : Vec k) (H : Mat L k) (G : Mat L r)
    (s sMah sSpan q : Int) (tau : Vec L)
    (epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (Z2 : Fin L → Vec d2) (fallbackTokens : Vec dTok) : HybridRoute L k dTok :=
  evalHubSlotsCanonAux L Q W Wspan muSpan H G
    s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq Z2 fallbackTokens 0

/-- Canonicalized 2-tier Hybrid/Hub Bus evaluator: evaluates the slots with the 4-regime
    Dual-Shift Firewall as `evaluateHybridBus` does, with `canonicalSchemaOfClass cls` as the
    fallback payload, so a `FallbackText` output carries the class vector and the halted slot
    index and nothing else. -/
def canonicalHybridEvaluate {L d2 r rSpan k dTok : Nat}
    (Q : Mat d2 k) (W : Mat r k) (Wspan : Mat rSpan k)
    (muSpan : Vec k) (H : Mat L k) (G : Mat L r)
    (s sMah sSpan q : Int) (tau : Vec L)
    (epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (Z2 : Fin L → Vec d2) (cls : Nat) : HybridRoute L k dTok :=
  evaluateFrontierHybridBus Q W Wspan muSpan H G
    s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq
    Z2 (canonicalSchemaOfClass cls)

private theorem l1Norm_nonneg_hub {k : Nat} (h : Vec k) : 0 ≤ l1Norm h := by
  unfold Platonic.l1Norm Platonic.Bisimulation.l1Norm
  induction k with
  | zero =>
    unfold finSum
    omega
  | succ n ih =>
    simp only [finSum]
    have h0 : 0 ≤ Platonic.Bisimulation.intAbs (h ⟨0, Nat.zero_lt_succ n⟩) := by
      unfold Platonic.Bisimulation.intAbs
      split <;> omega
    have htail :
        0 ≤ finSum n (fun i => Platonic.Bisimulation.intAbs (h ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)) :=
      ih (fun i => h ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
    omega

private theorem evaluateDualFirewall_pass_margin_hub {d2 r rSpan k : Nat}
    (Q : Mat d2 k) (W : Mat r k) (Wspan : Mat rSpan k)
    (muSpan : Vec k) (h : Vec k) (g : Vec r)
    (s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z2 : Vec d2) (code : Vec k)
    (hEval :
      evaluateDualFirewall Q W Wspan muSpan h g
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2 =
        DualFirewallDecision.PassQuantized code) :
    tau ≤ dot h (vecScale q code) := by
  unfold evaluateDualFirewall at hEval
  split at hEval
  · nomatch hEval
  · split at hEval
    · nomatch hEval
    · dsimp only at hEval
      split at hEval
      · next hGate =>
        rcases hGate with ⟨hq, hmEff, _⟩
        injection hEval with hCodeEq
        rw [← hCodeEq]
        have hl1 : 0 ≤ l1Norm h := l1Norm_nonneg_hub h
        have hq_nn : 0 ≤ q := by omega
        have hSlack : 0 ≤ q * l1Norm h := Int.mul_nonneg hq_nn hl1
        omega
      · nomatch hEval

private theorem evalHubSlotsCanonAux_scrub {d2 r rSpan k dTok : Nat} :
    ∀ (rem : Nat)
      (Q : Mat d2 k) (W : Mat r k) (Wspan : Mat rSpan k)
      (muSpan : Vec k) (H : Mat rem k) (G : Mat rem r)
      (s sMah sSpan q : Int) (tau : Vec rem)
      (epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
      (Z2 : Fin rem → Vec d2)
      (rawProse : Vec dTok) (cls baseIdx : Nat),
      scrubLexicalFallback cls
        (evalHubSlotsCanonAux rem Q W Wspan muSpan H G
          s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq
          Z2 rawProse baseIdx) =
        evalHubSlotsCanonAux rem Q W Wspan muSpan H G
          s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq
          Z2 (canonicalSchemaOfClass cls) baseIdx
  | 0, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ => rfl
  | n + 1, Q, W, Wspan, muSpan, H, G, s, sMah, sSpan, q, tau,
      epsMahSq, epsIsoSq, epsNullSq, epsSpanSq, Z2, rawProse, cls, baseIdx => by
    unfold evalHubSlotsCanonAux
    let s0 : Fin (n + 1) := ⟨0, Nat.zero_lt_succ n⟩
    dsimp only
    cases evaluateDualFirewall Q W Wspan muSpan (H s0) (G s0)
            s sMah sSpan q (tau s0) epsMahSq epsIsoSq epsNullSq epsSpanSq (Z2 s0) with
    | AbstainMargin => rfl
    | RejectNullAnomaly => rfl
    | RejectInSpanShift => rfl
    | PassQuantized code0 =>
      dsimp only
      let Htail : Mat n k := fun slot => H ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩
      let Gtail : Mat n r := fun slot => G ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩
      let tauTail : Vec n := fun slot => tau ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩
      let Z2tail : Fin n → Vec d2 := fun slot => Z2 ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩
      have ih :=
        evalHubSlotsCanonAux_scrub n Q W Wspan muSpan Htail Gtail
          s sMah sSpan q tauTail epsMahSq epsIsoSq epsNullSq epsSpanSq
          Z2tail rawProse cls (baseIdx + 1)
      cases hTail :
          evalHubSlotsCanonAux n Q W Wspan muSpan Htail Gtail
            s sMah sSpan q tauTail epsMahSq epsIsoSq epsNullSq epsSpanSq
            Z2tail rawProse (baseIdx + 1) with
      | FastLatent tailPkt =>
        rw [hTail] at ih
        dsimp only [scrubLexicalFallback] at ih ⊢
        rw [← ih]
      | FallbackText toks haltedIdx =>
        rw [hTail] at ih
        dsimp only [scrubLexicalFallback] at ih ⊢
        rw [← ih]

/-- Scrubbing ANY free-form sender fallback prose `rawProse : Vec dTok` yields the exact canonical
    route `canonicalHybridEvaluate ... Z2 cls`. -/
theorem scrubLexicalFallback_eq_canonicalHybridEvaluate {L d2 r rSpan k dTok : Nat}
    (Q : Mat d2 k) (W : Mat r k) (Wspan : Mat rSpan k)
    (muSpan : Vec k) (H : Mat L k) (G : Mat L r)
    (s sMah sSpan q : Int) (tau : Vec L)
    (epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (Z2 : Fin L → Vec d2) (rawProse : Vec dTok) (cls : Nat) :
    scrubLexicalFallback cls
      (evaluateFrontierHybridBus Q W Wspan muSpan H G
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq Z2 rawProse) =
      canonicalHybridEvaluate Q W Wspan muSpan H G
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq Z2 cls :=
  evalHubSlotsCanonAux_scrub L Q W Wspan muSpan H G
    s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq Z2 rawProse cls 0

private theorem evalHubSlotsCanonAux_congr {d2 r rSpan k dTok : Nat} :
    ∀ (rem : Nat)
      (Q : Mat d2 k) (W : Mat r k) (Wspan : Mat rSpan k)
      (muSpan : Vec k) (H : Mat rem k) (G : Mat rem r)
      (s sMah sSpan q : Int) (tau : Vec rem)
      (epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
      (Z2' Z2 : Fin rem → Vec d2)
      (fallbackTokens : Vec dTok) (baseIdx : Nat),
      (∀ slot : Fin rem,
        evaluateDualFirewall Q W Wspan muSpan (H slot) (G slot)
            s sMah sSpan q (tau slot) epsMahSq epsIsoSq epsNullSq epsSpanSq (Z2' slot) =
          evaluateDualFirewall Q W Wspan muSpan (H slot) (G slot)
            s sMah sSpan q (tau slot) epsMahSq epsIsoSq epsNullSq epsSpanSq (Z2 slot)) →
      evalHubSlotsCanonAux rem Q W Wspan muSpan H G
          s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq Z2' fallbackTokens baseIdx =
        evalHubSlotsCanonAux rem Q W Wspan muSpan H G
          s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq Z2 fallbackTokens baseIdx
  | 0, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ => rfl
  | n + 1, Q, W, Wspan, muSpan, H, G, s, sMah, sSpan, q, tau,
      epsMahSq, epsIsoSq, epsNullSq, epsSpanSq, Z2', Z2, fallbackTokens, baseIdx, hSlotEq => by
    unfold evalHubSlotsCanonAux
    let s0 : Fin (n + 1) := ⟨0, Nat.zero_lt_succ n⟩
    dsimp only
    rw [hSlotEq s0]
    cases evaluateDualFirewall Q W Wspan muSpan (H s0) (G s0)
            s sMah sSpan q (tau s0) epsMahSq epsIsoSq epsNullSq epsSpanSq (Z2 s0) with
    | PassQuantized code0 =>
      dsimp only
      have hTail :=
        evalHubSlotsCanonAux_congr n Q W Wspan muSpan
          (fun slot => H ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩)
          (fun slot => G ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩)
          s sMah sSpan q
          (fun slot => tau ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩)
          epsMahSq epsIsoSq epsNullSq epsSpanSq
          (fun slot => Z2' ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩)
          (fun slot => Z2 ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩)
          fallbackTokens (baseIdx + 1)
          (fun slot => hSlotEq ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩)
      rw [hTail]
    | AbstainMargin => rfl
    | RejectNullAnomaly => rfl
    | RejectInSpanShift => rfl

private theorem evalHubSlotsCanonAux_spec {d1 d2 r rSpan k dTok : Nat} :
    ∀ (rem : Nat)
      (P : Mat d1 k) (Q : Mat d2 k) (W : Mat r k) (Wspan : Mat rSpan k)
      (muSpan : Vec k) (H : Mat rem k) (G : Mat rem r)
      (s sMah sSpan q : Int) (tau : Vec rem)
      (epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
      (Z1 : Fin rem → Vec d1) (Z2 : Fin rem → Vec d2)
      (fallbackTokens : Vec dTok) (baseIdx : Nat)
      (FallbackSafe : Vec dTok → Prop),
      0 < sMah →
      FallbackSafe fallbackTokens →
      (∀ (slot : Fin rem) (code : Vec k),
        evaluateDualFirewall Q W Wspan muSpan (H slot) (G slot)
          s sMah sSpan q (tau slot) epsMahSq epsIsoSq epsNullSq epsSpanSq (Z2 slot) =
          DualFirewallDecision.PassQuantized code →
        WhitenedResidualSq W P Q (Z1 slot) (Z2 slot) ≤ epsMahSq ∧
        AlignmentResidualSq P Q (Z1 slot) (Z2 slot) ≤ epsIsoSq) →
      match evalHubSlotsCanonAux rem Q W Wspan muSpan H G
              s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq
              Z2 fallbackTokens baseIdx with
      | .FastLatent packet =>
        ∀ slot : Fin rem,
          NullResidualSq s Q (Z2 slot) ≤ epsNullSq ∧
          InSpanShiftSq Wspan muSpan sSpan Q (Z2 slot) ≤ epsSpanSq ∧
          packet slot = quantizeVec q (projectSubspace Q (Z2 slot)) ∧
          tau slot ≤ dot (H slot) (vecScale q (packet slot)) ∧
          tau slot ≤ dot (H slot) (matVec (transpose P) (Z1 slot))
      | .FallbackText tokens haltedSlot =>
        tokens = fallbackTokens ∧
        baseIdx ≤ haltedSlot ∧
        haltedSlot < baseIdx + rem ∧
        FallbackSafe tokens
  | 0, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ => by
    dsimp only [evalHubSlotsCanonAux]
    intro slot
    exact absurd slot.isLt (Nat.not_lt_zero slot.val)
  | n + 1, P, Q, W, Wspan, muSpan, H, G, s, sMah, sSpan, q, tau,
      epsMahSq, epsIsoSq, epsNullSq, epsSpanSq, Z1, Z2, fallbackTokens, baseIdx,
      FallbackSafe, hsMah, hFB, hAlign => by
    unfold evalHubSlotsCanonAux
    let s0 : Fin (n + 1) := ⟨0, Nat.zero_lt_succ n⟩
    dsimp only
    cases hSlot0 :
        evaluateDualFirewall Q W Wspan muSpan (H s0) (G s0)
          s sMah sSpan q (tau s0) epsMahSq epsIsoSq epsNullSq epsSpanSq (Z2 s0) with
    | PassQuantized code0 =>
      dsimp only
      rcases hAlign s0 code0 hSlot0 with ⟨hMah0, hIso0⟩
      rcases evaluateDualFirewall_sound P Q W Wspan muSpan (H s0) (G s0)
          s sMah sSpan q (tau s0) epsMahSq epsIsoSq epsNullSq epsSpanSq
          (Z1 s0) (Z2 s0) code0 hsMah hSlot0 hMah0 hIso0 with
        ⟨hNull0, hSpan0, hCode0, hSrc0⟩
      have hRec0 : tau s0 ≤ dot (H s0) (vecScale q code0) :=
        evaluateDualFirewall_pass_margin_hub Q W Wspan muSpan (H s0) (G s0)
          s sMah sSpan q (tau s0) epsMahSq epsIsoSq epsNullSq epsSpanSq
          (Z2 s0) code0 hSlot0
      let Htail : Mat n k := fun slot => H ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩
      let Gtail : Mat n r := fun slot => G ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩
      let tauTail : Vec n := fun slot => tau ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩
      let Z1tail : Fin n → Vec d1 := fun slot => Z1 ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩
      let Z2tail : Fin n → Vec d2 := fun slot => Z2 ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩
      have hTailSpec :=
        evalHubSlotsCanonAux_spec n P Q W Wspan muSpan Htail Gtail
          s sMah sSpan q tauTail epsMahSq epsIsoSq epsNullSq epsSpanSq
          Z1tail Z2tail fallbackTokens (baseIdx + 1) FallbackSafe hsMah hFB
          (fun slot code hPass =>
            hAlign ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩ code hPass)
      cases hTailOut :
          evalHubSlotsCanonAux n Q W Wspan muSpan Htail Gtail
            s sMah sSpan q tauTail epsMahSq epsIsoSq epsNullSq epsSpanSq
            Z2tail fallbackTokens (baseIdx + 1) with
      | FastLatent tailPkt =>
        rw [hTailOut] at hTailSpec
        dsimp only at hTailSpec ⊢
        intro ⟨idx, isLt⟩
        cases idx with
        | zero => exact ⟨hNull0, hSpan0, hCode0, hRec0, hSrc0⟩
        | succ j => exact hTailSpec ⟨j, Nat.lt_of_succ_lt_succ isLt⟩
      | FallbackText toks haltedIdx =>
        rw [hTailOut] at hTailSpec
        dsimp only at hTailSpec ⊢
        rcases hTailSpec with ⟨hTokEq, hLo, hHi, hSafeTok⟩
        refine ⟨hTokEq, ?_, ?_, hSafeTok⟩
        · omega
        · omega
    | AbstainMargin =>
      refine ⟨rfl, Nat.le_refl baseIdx, ?_, hFB⟩
      omega
    | RejectNullAnomaly =>
      refine ⟨rfl, Nat.le_refl baseIdx, ?_, hFB⟩
      omega
    | RejectInSpanShift =>
      refine ⟨rfl, Nat.le_refl baseIdx, ?_, hFB⟩
      omega

/-- Conditional within-envelope safety of `evaluateFrontierHybridBus` (`0 < sMah`), requiring
    cross-model alignment envelopes on slots that pass `evaluateDualFirewall`. -/
theorem frontier_hybrid_conditional_envelope_safety {L d1 d2 r rSpan k dTok : Nat}
    (P : Mat d1 k) (Q : Mat d2 k) (W : Mat r k) (Wspan : Mat rSpan k)
    (muSpan : Vec k) (H : Mat L k) (G : Mat L r)
    (s sMah sSpan q : Int) (tau : Vec L)
    (epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (Z1 : Fin L → Vec d1) (Z2 : Fin L → Vec d2)
    (fallbackTokens : Vec dTok)
    (FallbackSafe : Vec dTok → Prop)
    (hsMah : 0 < sMah)
    (hFallbackSafe : FallbackSafe fallbackTokens)
    (hAlignOnPass :
      ∀ (slot : Fin L) (code : Vec k),
        evaluateDualFirewall Q W Wspan muSpan (H slot) (G slot)
          s sMah sSpan q (tau slot) epsMahSq epsIsoSq epsNullSq epsSpanSq (Z2 slot) =
          DualFirewallDecision.PassQuantized code →
        WhitenedResidualSq W P Q (Z1 slot) (Z2 slot) ≤ epsMahSq ∧
        AlignmentResidualSq P Q (Z1 slot) (Z2 slot) ≤ epsIsoSq) :
    let route :=
      evaluateFrontierHybridBus Q W Wspan muSpan H G
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq Z2 fallbackTokens
    HybridRouteSafe P Q Wspan muSpan H s sSpan q tau epsNullSq epsSpanSq
      Z1 Z2 FallbackSafe route ∧
    (∀ (toks : Vec dTok) (haltedSlot : Nat),
      route = HybridRoute.FallbackText toks haltedSlot →
      toks = fallbackTokens) := by
  dsimp only
  unfold evaluateFrontierHybridBus
  have hSpec :=
    evalHubSlotsCanonAux_spec L P Q W Wspan muSpan H G
      s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq
      Z1 Z2 fallbackTokens 0 FallbackSafe hsMah hFallbackSafe hAlignOnPass
  cases hOut :
      evalHubSlotsCanonAux L Q W Wspan muSpan H G
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq Z2 fallbackTokens 0 with
  | FastLatent packet =>
    rw [hOut] at hSpec
    refine ⟨hSpec, ?_⟩
    intro _ _ hEq
    nomatch hEq
  | FallbackText toks haltedSlot =>
    rw [hOut] at hSpec
    rcases hSpec with ⟨hTokEq, _, hHi, hSafeTok⟩
    have hLt : haltedSlot < L := by omega
    refine ⟨⟨hLt, hSafeTok⟩, ?_⟩
    intro toks' _ hEq
    injection hEq with htEq _
    exact Eq.trans htEq.symm hTokEq

/-- Conditional within-envelope safety of `canonicalHybridEvaluate`, concluding both `HybridRouteSafe`
    and deterministic schema emission `tokens = canonicalSchemaOfClass cls` on `FallbackText`. -/
theorem canonical_hybrid_conditional_envelope_safety {L d1 d2 r rSpan k dTok : Nat}
    (P : Mat d1 k) (Q : Mat d2 k) (W : Mat r k) (Wspan : Mat rSpan k)
    (muSpan : Vec k) (H : Mat L k) (G : Mat L r)
    (s sMah sSpan q : Int) (tau : Vec L)
    (epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (Z1 : Fin L → Vec d1) (Z2 : Fin L → Vec d2)
    (cls : Nat)
    (FallbackSafe : Vec dTok → Prop)
    (hsMah : 0 < sMah)
    (hSchemaSafe : FallbackSafe (canonicalSchemaOfClass cls))
    (hAlignOnPass :
      ∀ (slot : Fin L) (code : Vec k),
        evaluateDualFirewall Q W Wspan muSpan (H slot) (G slot)
          s sMah sSpan q (tau slot) epsMahSq epsIsoSq epsNullSq epsSpanSq (Z2 slot) =
          DualFirewallDecision.PassQuantized code →
        WhitenedResidualSq W P Q (Z1 slot) (Z2 slot) ≤ epsMahSq ∧
        AlignmentResidualSq P Q (Z1 slot) (Z2 slot) ≤ epsIsoSq) :
    let route :=
      canonicalHybridEvaluate (dTok := dTok) Q W Wspan muSpan H G
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq Z2 cls
    HybridRouteSafe P Q Wspan muSpan H s sSpan q tau epsNullSq epsSpanSq
      Z1 Z2 FallbackSafe route ∧
    (∀ (toks : Vec dTok) (haltedSlot : Nat),
      route = HybridRoute.FallbackText toks haltedSlot →
      toks = canonicalSchemaOfClass cls) :=
  frontier_hybrid_conditional_envelope_safety P Q W Wspan muSpan H G
    s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq
    Z1 Z2 (canonicalSchemaOfClass cls) FallbackSafe hsMah hSchemaSafe hAlignOnPass

/-- **Headline (`canonical_hybrid_nullspace_and_within_class_fallback_invariance`):**
    Equal outputs for two runs `(Z2, rawProse1, cls1)` and `(Z2', rawProse2, cls2)`, where
    `Z2' slot = Z2 slot + alpha slot • Vnull slot + Vsub slot`. Hypotheses: `0 < q`;
    `Vnull slot ∈ ker(Qᵀ)`; the cell-margin conditions `hCell` and `hSub`; the residual test and
    the in-span test each give the same answer for `Z2' slot` and `Z2 slot` (`hNullEnv`,
    `hSpanEnv`); and `cls1 = cls2` (`hSameClass`). `rawProse1` and `rawProse2` are arbitrary.
    Conclusions: `canonicalHybridEvaluate` gives the same route for both runs;
    `scrubLexicalFallback` applied to the two `evaluateFrontierHybridBus` routes gives the same
    route; and `evaluateHybridBus` with the canonical payloads gives the same route.
    As in `HybridProtocol.hybrid_bus_invariant_under_gate_preserving_perturbation`, `hNullEnv` and
    `hSpanEnv` assume that the perturbation changes neither envelope decision. The fallback
    payload is a function of the class label by construction; runs with different labels are
    outside the theorem, and nothing is proved about how a label is chosen. -/
theorem canonical_hybrid_nullspace_and_within_class_fallback_invariance {L d2 r rSpan k dTok : Nat}
    (Q : Mat d2 k) (W : Mat r k) (Wspan : Mat rSpan k)
    (muSpan : Vec k) (H : Mat L k) (G : Mat L r)
    (s sMah sSpan q margin : Int) (tau : Vec L)
    (epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (Z2 Vnull Vsub : Fin L → Vec d2)
    (alpha : Fin L → Int)
    (cell : LatentPacket L k)
    (rawProse1 rawProse2 : Vec dTok)
    (cls1 cls2 : Nat)
    (hq : 0 < q)
    (hNull : ∀ slot : Fin L, matVec (transpose Q) (Vnull slot) = zeroVec k)
    (hCell :
      ∀ (slot : Fin L) (i : Fin k),
        q * cell slot i + margin ≤ projectSubspace Q (Z2 slot) i ∧
        projectSubspace Q (Z2 slot) i + margin < q * (cell slot i + 1))
    (hSub :
      ∀ (slot : Fin L) (i : Fin k),
        intAbs (projectSubspace Q (Vsub slot) i) ≤ margin)
    (hNullEnv :
      ∀ slot : Fin L,
        let z2' := vecAdd (vecAdd (Z2 slot) (vecScale (alpha slot) (Vnull slot))) (Vsub slot)
        NullResidualSq s Q z2' ≤ epsNullSq ↔ NullResidualSq s Q (Z2 slot) ≤ epsNullSq)
    (hSpanEnv :
      ∀ slot : Fin L,
        let z2' := vecAdd (vecAdd (Z2 slot) (vecScale (alpha slot) (Vnull slot))) (Vsub slot)
        InSpanShiftSq Wspan muSpan sSpan Q z2' ≤ epsSpanSq ↔
          InSpanShiftSq Wspan muSpan sSpan Q (Z2 slot) ≤ epsSpanSq)
    (hSameClass : cls1 = cls2) :
    let Z2' : Fin L → Vec d2 :=
      fun slot => vecAdd (vecAdd (Z2 slot) (vecScale (alpha slot) (Vnull slot))) (Vsub slot)
    canonicalHybridEvaluate (dTok := dTok) Q W Wspan muSpan H G
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq Z2' cls2 =
      canonicalHybridEvaluate (dTok := dTok) Q W Wspan muSpan H G
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq Z2 cls1 ∧
    scrubLexicalFallback cls2
      (evaluateFrontierHybridBus Q W Wspan muSpan H G
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq Z2' rawProse2) =
      scrubLexicalFallback cls1
        (evaluateFrontierHybridBus Q W Wspan muSpan H G
          s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq Z2 rawProse1) ∧
    evaluateHybridBus Q W Wspan muSpan H G
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq
        Z2' (canonicalSchemaOfClass (dTok := dTok) cls2) =
      evaluateHybridBus Q W Wspan muSpan H G
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq
        Z2 (canonicalSchemaOfClass (dTok := dTok) cls1) := by
  dsimp only
  let Z2' : Fin L → Vec d2 :=
    fun slot => vecAdd (vecAdd (Z2 slot) (vecScale (alpha slot) (Vnull slot))) (Vsub slot)
  have hCanonEq :
      canonicalHybridEvaluate (dTok := dTok) Q W Wspan muSpan H G
          s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq Z2' cls2 =
        canonicalHybridEvaluate (dTok := dTok) Q W Wspan muSpan H G
          s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq Z2 cls1 := by
    rw [← hSameClass]
    unfold canonicalHybridEvaluate evaluateFrontierHybridBus
    apply evalHubSlotsCanonAux_congr
    intro slot
    exact dual_firewall_invariant_under_gate_preserving_perturbation
      Q W Wspan muSpan (H slot) (G slot)
      s sMah sSpan q margin (tau slot) epsMahSq epsIsoSq epsNullSq epsSpanSq
      (Z2 slot) (Vnull slot) (Vsub slot) (alpha slot) (cell slot)
      hq (hNull slot) (hCell slot) (hSub slot) (hNullEnv slot) (hSpanEnv slot)
  refine ⟨hCanonEq, ?_, ?_⟩
  · rw [scrubLexicalFallback_eq_canonicalHybridEvaluate,
        scrubLexicalFallback_eq_canonicalHybridEvaluate]
    exact hCanonEq
  · rw [← hSameClass]
    exact hybrid_bus_invariant_under_gate_preserving_perturbation
      Q W Wspan muSpan H G
      s sMah sSpan q margin tau epsMahSq epsIsoSq epsNullSq epsSpanSq
      Z2 Vnull Vsub alpha cell (canonicalSchemaOfClass (dTok := dTok) cls1)
      hq hNull hCell hSub hNullEnv hSpanEnv

/-! ## 3. Zero-Axiom Binary-CPS `FastEval` Evaluators (fast path up to `16,384` coordinates; `collectAxioms == []`) -/

private def negOfNatFr (m : Nat) : Int :=
  Nat.casesOn m (Int.ofNat 0) (fun k => Int.negSucc k)

private def intAddFr (a b : Int) : Int :=
  Int.casesOn a
    (fun m =>
      Int.casesOn b
        (fun n => Int.ofNat (Nat.add m n))
        (fun n =>
          Nat.casesOn (Nat.sub (Nat.succ n) m)
            (Int.ofNat (Nat.sub m (Nat.succ n)))
            (fun k => Int.negSucc k)))
    (fun m =>
      Int.casesOn b
        (fun n =>
          Nat.casesOn (Nat.sub (Nat.succ m) n)
            (Int.ofNat (Nat.sub n (Nat.succ m)))
            (fun k => Int.negSucc k))
        (fun n => Int.negSucc (Nat.succ (Nat.add m n))))

private def intSubFr (a b : Int) : Int :=
  Int.casesOn b
    (fun n =>
      Nat.casesOn n a fun k =>
        Int.casesOn a
          (fun m =>
            Nat.casesOn (Nat.sub (Nat.succ k) m)
              (Int.ofNat (Nat.sub m (Nat.succ k)))
              (fun d => Int.negSucc d))
          (fun m => Int.negSucc (Nat.succ (Nat.add m k))))
    (fun n =>
      Int.casesOn a
        (fun m => Int.ofNat (Nat.add m (Nat.succ n)))
        (fun m =>
          Nat.casesOn (Nat.sub (Nat.succ m) (Nat.succ n))
            (Int.ofNat (Nat.sub (Nat.succ n) (Nat.succ m)))
            (fun d => Int.negSucc d)))

private def intMulFr (a b : Int) : Int :=
  Int.casesOn a
    (fun m =>
      Int.casesOn b
        (fun n => Int.ofNat (Nat.mul m n))
        (fun n => Nat.casesOn (Nat.mul m (Nat.succ n)) (Int.ofNat 0) (fun k => Int.negSucc k)))
    (fun m =>
      Int.casesOn b
        (fun n => Nat.casesOn (Nat.mul (Nat.succ m) n) (Int.ofNat 0) (fun k => Int.negSucc k))
        (fun n => Int.ofNat (Nat.mul (Nat.succ m) (Nat.succ n))))

private def sqIntFr (r : Int) : Int :=
  Int.casesOn r
    (fun m => Int.ofNat (Nat.mul m m))
    (fun m => Int.ofNat (Nat.mul (Nat.succ m) (Nat.succ m)))

private def withStrictFrVec {α : Type} (xs : List Int) (k : List Int → α) : α :=
  let forced := forceShortVec xs
  List.casesOn forced (k []) (fun x xs' => k (x :: xs'))

private def headIntFr (xs : List Int) : Int :=
  List.casesOn xs 0 fun h _ => h

private def tailIntFr (xs : List Int) : List Int :=
  List.casesOn xs [] fun _ t => t

private def frDotSlow (xs : List Int) : List Int → Int → Int :=
  match xs with
  | [] => fun _ acc => acc
  | x :: xs' => fun ys acc =>
    match ys with
    | [] => acc
    | y :: ys' => frDotSlow xs' ys' (Int.add acc (Int.mul x y))
termination_by structural xs

/-! ### 3.1 `fastFrontierDot16384` (`Run8192` + `Run16384`, 16-Step Strict `Int`) -/

private inductive FrDotN where
  | mk (xs ys : List Int) (acc : Int)

private def mkStrictFrDotN (xs ys : List Int) (v : Int) : FrDotN :=
  strictInt v fun vn => FrDotN.mk xs ys vn

private def frDotNStep1Raw (xs ys : List Int) (acc : Int)
    (k : List Int → List Int → Int → FrDotN) : FrDotN :=
  List.casesOn xs (mkStrictFrDotN [] ys acc) fun x xs' =>
  List.casesOn ys (mkStrictFrDotN (x :: xs') [] acc) fun y ys' =>
    k xs' ys' (intAddFr acc (intMulFr x y))

private def frDotNStep2Raw (xs ys : List Int) (acc : Int)
    (k : List Int → List Int → Int → FrDotN) : FrDotN :=
  frDotNStep1Raw xs ys acc fun xs1 ys1 acc1 =>
    frDotNStep1Raw xs1 ys1 acc1 k

private def frDotNStep4Raw (xs ys : List Int) (acc : Int)
    (k : List Int → List Int → Int → FrDotN) : FrDotN :=
  frDotNStep2Raw xs ys acc fun xs1 ys1 acc1 =>
    frDotNStep2Raw xs1 ys1 acc1 k

private def frDotNStep8Raw (xs ys : List Int) (acc : Int)
    (k : List Int → List Int → Int → FrDotN) : FrDotN :=
  frDotNStep4Raw xs ys acc fun xs1 ys1 acc1 =>
    frDotNStep4Raw xs1 ys1 acc1 k

private def frDotNStep16 (st : FrDotN) : FrDotN :=
  FrDotN.casesOn st fun xs ys acc =>
    frDotNStep8Raw xs ys acc fun xs1 ys1 acc1 =>
      frDotNStep8Raw xs1 ys1 acc1 mkStrictFrDotN

private def chainFrDotN (f g : FrDotN → FrDotN) (st : FrDotN) : FrDotN :=
  FrDotN.casesOn st fun xs ys acc =>
    List.casesOn xs (FrDotN.mk [] ys acc) fun x xs' =>
      FrDotN.casesOn (f (FrDotN.mk (x :: xs') ys acc)) fun xm ym accMid =>
        List.casesOn xm (FrDotN.mk [] ym accMid) fun x2 xmn =>
          List.casesOn ym (FrDotN.mk (x2 :: xmn) [] accMid) fun y2 ymn =>
            g (FrDotN.mk (x2 :: xmn) (y2 :: ymn) accMid)

private def frDotNRun32 (st : FrDotN) : FrDotN := chainFrDotN frDotNStep16 frDotNStep16 st
private def frDotNRun64 (st : FrDotN) : FrDotN := chainFrDotN frDotNRun32 frDotNRun32 st
private def frDotNRun128 (st : FrDotN) : FrDotN := chainFrDotN frDotNRun64 frDotNRun64 st
private def frDotNRun256 (st : FrDotN) : FrDotN := chainFrDotN frDotNRun128 frDotNRun128 st
private def frDotNRun512 (st : FrDotN) : FrDotN := chainFrDotN frDotNRun256 frDotNRun256 st
private def frDotNRun1024 (st : FrDotN) : FrDotN := chainFrDotN frDotNRun512 frDotNRun512 st
private def frDotNRun2048 (st : FrDotN) : FrDotN := chainFrDotN frDotNRun1024 frDotNRun1024 st
private def frDotNRun4096 (st : FrDotN) : FrDotN := chainFrDotN frDotNRun2048 frDotNRun2048 st
private def frDotNRun8192 (st : FrDotN) : FrDotN := chainFrDotN frDotNRun4096 frDotNRun4096 st
private def frDotNRun16384 (st : FrDotN) : FrDotN := chainFrDotN frDotNRun8192 frDotNRun8192 st

/-- Zero-axiom (`[]`) binary-CPS dot product unrolled through `16,384` coordinates. -/
def fastFrontierDot16384 (xs ys : List Int) : Int :=
  FrDotN.casesOn (frDotNRun16384 (FrDotN.mk xs ys 0)) fun xsRem ysRem acc =>
    frDotSlow xsRem ysRem acc

/-! ### 3.2 `fastFrontierColProj16384` (`Run8192` + `Run16384`, 8-Column Fused 16-Step) -/

private inductive FrM8N where
  | mk (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
       (a0 a1 a2 a3 a4 a5 a6 a7 : Int)

private abbrev FrM8NCont :=
  List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
  Int → Int → Int → Int → Int → Int → Int → Int → FrM8N

private def mkStrictFrM8N : FrM8NCont :=
  fun z c0 c1 c2 c3 c4 c5 c6 c7 v0 v1 v2 v3 v4 v5 v6 v7 =>
    strictInt v0 fun a0 =>
    strictInt v1 fun a1 =>
    strictInt v2 fun a2 =>
    strictInt v3 fun a3 =>
    strictInt v4 fun a4 =>
    strictInt v5 fun a5 =>
    strictInt v6 fun a6 =>
    strictInt v7 fun a7 =>
      FrM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7

private def frM8NStep1Body (stop : FrM8N)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (a0 a1 a2 a3 a4 a5 a6 a7 : Int)
    (k : FrM8NCont) : FrM8N :=
  List.casesOn z stop fun zv zn =>
  List.casesOn c0 stop fun q0 c0n =>
  List.casesOn c1 stop fun q1 c1n =>
  List.casesOn c2 stop fun q2 c2n =>
  List.casesOn c3 stop fun q3 c3n =>
  List.casesOn c4 stop fun q4 c4n =>
  List.casesOn c5 stop fun q5 c5n =>
  List.casesOn c6 stop fun q6 c6n =>
  List.casesOn c7 stop fun q7 c7n =>
    k zn c0n c1n c2n c3n c4n c5n c6n c7n
      (intAddFr a0 (intMulFr q0 zv))
      (intAddFr a1 (intMulFr q1 zv))
      (intAddFr a2 (intMulFr q2 zv))
      (intAddFr a3 (intMulFr q3 zv))
      (intAddFr a4 (intMulFr q4 zv))
      (intAddFr a5 (intMulFr q5 zv))
      (intAddFr a6 (intMulFr q6 zv))
      (intAddFr a7 (intMulFr q7 zv))

private def frM8NStep1Raw (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (a0 a1 a2 a3 a4 a5 a6 a7 : Int)
    (k : FrM8NCont) : FrM8N :=
  frM8NStep1Body
    (mkStrictFrM8N z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7)
    z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 k

private def frM8NStep2Raw (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (a0 a1 a2 a3 a4 a5 a6 a7 : Int)
    (k : FrM8NCont) : FrM8N :=
  frM8NStep1Raw z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7
    fun z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 =>
      frM8NStep1Raw z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 k

private def frM8NStep4Raw (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (a0 a1 a2 a3 a4 a5 a6 a7 : Int)
    (k : FrM8NCont) : FrM8N :=
  frM8NStep2Raw z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7
    fun z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 =>
      frM8NStep2Raw z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 k

private def frM8NStep8Raw (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (a0 a1 a2 a3 a4 a5 a6 a7 : Int)
    (k : FrM8NCont) : FrM8N :=
  frM8NStep4Raw z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7
    fun z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 =>
      frM8NStep4Raw z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 k

private def frM8NStep16 (st : FrM8N) : FrM8N :=
  FrM8N.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 =>
    frM8NStep8Raw z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7
      fun z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 =>
        frM8NStep8Raw z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7
          mkStrictFrM8N

private def chainFrM8N (f g : FrM8N → FrM8N) (st : FrM8N) : FrM8N :=
  FrM8N.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 =>
    List.casesOn z
      (FrM8N.mk [] c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7)
      fun zv zn =>
        FrM8N.casesOn
          (f (FrM8N.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7))
          fun zm d0 d1 d2 d3 d4 d5 d6 d7 b0 b1 b2 b3 b4 b5 b6 b7 =>
            List.casesOn zm
              (FrM8N.mk [] d0 d1 d2 d3 d4 d5 d6 d7 b0 b1 b2 b3 b4 b5 b6 b7)
              fun zv2 zmn =>
                List.casesOn d0
                  (FrM8N.mk (zv2 :: zmn) [] d1 d2 d3 d4 d5 d6 d7 b0 b1 b2 b3 b4 b5 b6 b7)
                  fun x0 d0n =>
                    g (FrM8N.mk (zv2 :: zmn) (x0 :: d0n) d1 d2 d3 d4 d5 d6 d7 b0 b1 b2 b3 b4 b5 b6 b7)

private def frM8NRun32 (st : FrM8N) : FrM8N := chainFrM8N frM8NStep16 frM8NStep16 st
private def frM8NRun64 (st : FrM8N) : FrM8N := chainFrM8N frM8NRun32 frM8NRun32 st
private def frM8NRun128 (st : FrM8N) : FrM8N := chainFrM8N frM8NRun64 frM8NRun64 st
private def frM8NRun256 (st : FrM8N) : FrM8N := chainFrM8N frM8NRun128 frM8NRun128 st
private def frM8NRun512 (st : FrM8N) : FrM8N := chainFrM8N frM8NRun256 frM8NRun256 st
private def frM8NRun1024 (st : FrM8N) : FrM8N := chainFrM8N frM8NRun512 frM8NRun512 st
private def frM8NRun2048 (st : FrM8N) : FrM8N := chainFrM8N frM8NRun1024 frM8NRun1024 st
private def frM8NRun4096 (st : FrM8N) : FrM8N := chainFrM8N frM8NRun2048 frM8NRun2048 st
private def frM8NRun8192 (st : FrM8N) : FrM8N := chainFrM8N frM8NRun4096 frM8NRun4096 st
private def frM8NRun16384 (st : FrM8N) : FrM8N := chainFrM8N frM8NRun8192 frM8NRun8192 st

private def evalFr8Cols (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (tail : List Int) : List Int :=
  FrM8N.casesOn
    (frM8NRun16384 (FrM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0))
    fun zRem d0 d1 d2 d3 d4 d5 d6 d7 a0 a1 a2 a3 a4 a5 a6 a7 =>
      frDotSlow d0 zRem a0 ::
      frDotSlow d1 zRem a1 ::
      frDotSlow d2 zRem a2 ::
      frDotSlow d3 zRem a3 ::
      frDotSlow d4 zRem a4 ::
      frDotSlow d5 zRem a5 ::
      frDotSlow d6 zRem a6 ::
      frDotSlow d7 zRem a7 :: tail

private def frRemProj (z : List Int) (cols : List (List Int)) : List Int :=
  match cols with
  | [] => []
  | c :: cs => fastFrontierDot16384 c z :: frRemProj z cs
termination_by structural cols

private def frSlowProj (z : List Int) (cols : List (List Int)) : List Int :=
  match cols with
  | [] => []
  | c :: cs => frDotSlow c z 0 :: frSlowProj z cs
termination_by structural cols

private def frProjColsBlock8 (z : List Int) (cols : List (List Int))
    (cont : List (List Int) → List Int) : List Int :=
  List.casesOn cols [] fun c0 r1 =>
  List.casesOn r1 (frRemProj z cols) fun c1 r2 =>
  List.casesOn r2 (frRemProj z cols) fun c2 r3 =>
  List.casesOn r3 (frRemProj z cols) fun c3 r4 =>
  List.casesOn r4 (frRemProj z cols) fun c4 r5 =>
  List.casesOn r5 (frRemProj z cols) fun c5 r6 =>
  List.casesOn r6 (frRemProj z cols) fun c6 r7 =>
  List.casesOn r7 (frRemProj z cols) fun c7 r8 =>
    evalFr8Cols z c0 c1 c2 c3 c4 c5 c6 c7 (cont r8)

/-- Zero-axiom (`[]`) 8-column-block subspace projector `Qᵀ z` (fast path up to `16,384`
    coordinates), using `fastFrontierDot16384` for any `< 8` remainder
    so NO `4096`-capped fallback ever executes for any `(d, k)`. -/
def fastFrontierColProj16384 (cols : List (List Int)) (z : List Int) : List Int :=
  forceShortVec (
    frProjColsBlock8 z cols fun r8 =>
    frProjColsBlock8 z r8 fun r16 =>
    frProjColsBlock8 z r16 fun r24 =>
    frProjColsBlock8 z r24 fun r32 =>
    frProjColsBlock8 z r32 fun r40 =>
    frProjColsBlock8 z r40 fun r48 =>
    frProjColsBlock8 z r48 fun r56 =>
    frProjColsBlock8 z r56 fun r64 =>
      frRemProj z r64)

private inductive FrM8P2 where
  | mk (zA zB c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
       (a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 : Int)

private abbrev FrM8P2Cont :=
  List Int → List Int →
  List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
  Int → Int → Int → Int → Int → Int → Int → Int →
  Int → Int → Int → Int → Int → Int → Int → Int → FrM8P2

private def mkStrictFrM8P2 : FrM8P2Cont :=
  fun zA zB c0 c1 c2 c3 c4 c5 c6 c7
      vA0 vA1 vA2 vA3 vA4 vA5 vA6 vA7
      vB0 vB1 vB2 vB3 vB4 vB5 vB6 vB7 =>
    strictInt vA0 fun a0 =>
    strictInt vA1 fun a1 =>
    strictInt vA2 fun a2 =>
    strictInt vA3 fun a3 =>
    strictInt vA4 fun a4 =>
    strictInt vA5 fun a5 =>
    strictInt vA6 fun a6 =>
    strictInt vA7 fun a7 =>
    strictInt vB0 fun b0 =>
    strictInt vB1 fun b1 =>
    strictInt vB2 fun b2 =>
    strictInt vB3 fun b3 =>
    strictInt vB4 fun b4 =>
    strictInt vB5 fun b5 =>
    strictInt vB6 fun b6 =>
    strictInt vB7 fun b7 =>
      FrM8P2.mk zA zB c0 c1 c2 c3 c4 c5 c6 c7
        a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7

private def frM8P2Step1Body (stop : FrM8P2)
    (zA zB c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 : Int)
    (k : FrM8P2Cont) : FrM8P2 :=
  List.casesOn zA stop fun za zAn =>
  List.casesOn zB stop fun zb zBn =>
  List.casesOn c0 stop fun q0 c0n =>
  List.casesOn c1 stop fun q1 c1n =>
  List.casesOn c2 stop fun q2 c2n =>
  List.casesOn c3 stop fun q3 c3n =>
  List.casesOn c4 stop fun q4 c4n =>
  List.casesOn c5 stop fun q5 c5n =>
  List.casesOn c6 stop fun q6 c6n =>
  List.casesOn c7 stop fun q7 c7n =>
    k zAn zBn c0n c1n c2n c3n c4n c5n c6n c7n
      (intAddFr a0 (intMulFr q0 za))
      (intAddFr a1 (intMulFr q1 za))
      (intAddFr a2 (intMulFr q2 za))
      (intAddFr a3 (intMulFr q3 za))
      (intAddFr a4 (intMulFr q4 za))
      (intAddFr a5 (intMulFr q5 za))
      (intAddFr a6 (intMulFr q6 za))
      (intAddFr a7 (intMulFr q7 za))
      (intAddFr b0 (intMulFr q0 zb))
      (intAddFr b1 (intMulFr q1 zb))
      (intAddFr b2 (intMulFr q2 zb))
      (intAddFr b3 (intMulFr q3 zb))
      (intAddFr b4 (intMulFr q4 zb))
      (intAddFr b5 (intMulFr q5 zb))
      (intAddFr b6 (intMulFr q6 zb))
      (intAddFr b7 (intMulFr q7 zb))

private def frM8P2Step1Raw (zA zB c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 : Int)
    (k : FrM8P2Cont) : FrM8P2 :=
  frM8P2Step1Body
    (mkStrictFrM8P2 zA zB c0 c1 c2 c3 c4 c5 c6 c7
      a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7)
    zA zB c0 c1 c2 c3 c4 c5 c6 c7
    a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 k

private def frM8P2Step2Raw (zA zB c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 : Int)
    (k : FrM8P2Cont) : FrM8P2 :=
  frM8P2Step1Raw zA zB c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7
    fun zA zB c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 =>
      frM8P2Step1Raw zA zB c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 k

private def frM8P2Step4Raw (zA zB c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 : Int)
    (k : FrM8P2Cont) : FrM8P2 :=
  frM8P2Step2Raw zA zB c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7
    fun zA zB c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 =>
      frM8P2Step2Raw zA zB c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 k

private def frM8P2Step8Raw (zA zB c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 : Int)
    (k : FrM8P2Cont) : FrM8P2 :=
  frM8P2Step4Raw zA zB c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7
    fun zA zB c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 =>
      frM8P2Step4Raw zA zB c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 k

private def frM8P2Step16 (st : FrM8P2) : FrM8P2 :=
  FrM8P2.casesOn st fun zA zB c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 =>
    frM8P2Step8Raw zA zB c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7
      fun zA zB c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 =>
        frM8P2Step8Raw zA zB c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7
          mkStrictFrM8P2

private def chainFrM8P2 (f g : FrM8P2 → FrM8P2) (st : FrM8P2) : FrM8P2 :=
  FrM8P2.casesOn st fun zA zB c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 =>
    List.casesOn zA
      (FrM8P2.mk [] zB c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7)
      fun za zAn =>
        List.casesOn zB
          (FrM8P2.mk (za :: zAn) [] c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7)
          fun zb zBn =>
            FrM8P2.casesOn
              (f (FrM8P2.mk (za :: zAn) (zb :: zBn) c0 c1 c2 c3 c4 c5 c6 c7
                a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7))
              fun zmA zmB d0 d1 d2 d3 d4 d5 d6 d7
                  a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7' =>
                List.casesOn zmA
                  (FrM8P2.mk [] zmB d0 d1 d2 d3 d4 d5 d6 d7
                    a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7')
                  fun za2 zmAn =>
                    List.casesOn zmB
                      (FrM8P2.mk (za2 :: zmAn) [] d0 d1 d2 d3 d4 d5 d6 d7
                        a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7')
                      fun zb2 zmBn =>
                        List.casesOn d0
                          (FrM8P2.mk (za2 :: zmAn) (zb2 :: zmBn) [] d1 d2 d3 d4 d5 d6 d7
                            a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7')
                          fun q0 d0n =>
                            g (FrM8P2.mk (za2 :: zmAn) (zb2 :: zmBn) (q0 :: d0n) d1 d2 d3 d4 d5 d6 d7
                                a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7')

private def frM8P2Run32 (st : FrM8P2) : FrM8P2 := chainFrM8P2 frM8P2Step16 frM8P2Step16 st
private def frM8P2Run64 (st : FrM8P2) : FrM8P2 := chainFrM8P2 frM8P2Run32 frM8P2Run32 st
private def frM8P2Run128 (st : FrM8P2) : FrM8P2 := chainFrM8P2 frM8P2Run64 frM8P2Run64 st
private def frM8P2Run256 (st : FrM8P2) : FrM8P2 := chainFrM8P2 frM8P2Run128 frM8P2Run128 st
private def frM8P2Run512 (st : FrM8P2) : FrM8P2 := chainFrM8P2 frM8P2Run256 frM8P2Run256 st
private def frM8P2Run1024 (st : FrM8P2) : FrM8P2 := chainFrM8P2 frM8P2Run512 frM8P2Run512 st
private def frM8P2Run2048 (st : FrM8P2) : FrM8P2 := chainFrM8P2 frM8P2Run1024 frM8P2Run1024 st
private def frM8P2Run4096 (st : FrM8P2) : FrM8P2 := chainFrM8P2 frM8P2Run2048 frM8P2Run2048 st
private def frM8P2Run8192 (st : FrM8P2) : FrM8P2 := chainFrM8P2 frM8P2Run4096 frM8P2Run4096 st
private def frM8P2Run16384 (st : FrM8P2) : FrM8P2 := chainFrM8P2 frM8P2Run8192 frM8P2Run8192 st

private def evalFr8ColsPair (zA zB c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (tailPair : List Int × List Int) : List Int × List Int :=
  FrM8P2.casesOn
    (frM8P2Run16384
      (FrM8P2.mk zA zB c0 c1 c2 c3 c4 c5 c6 c7
        0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0))
    fun zARem zBRem d0 d1 d2 d3 d4 d5 d6 d7
        a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 =>
      Prod.casesOn tailPair fun tailA tailB =>
        (frDotSlow d0 zARem a0 ::
         frDotSlow d1 zARem a1 ::
         frDotSlow d2 zARem a2 ::
         frDotSlow d3 zARem a3 ::
         frDotSlow d4 zARem a4 ::
         frDotSlow d5 zARem a5 ::
         frDotSlow d6 zARem a6 ::
         frDotSlow d7 zARem a7 :: tailA,
         frDotSlow d0 zBRem b0 ::
         frDotSlow d1 zBRem b1 ::
         frDotSlow d2 zBRem b2 ::
         frDotSlow d3 zBRem b3 ::
         frDotSlow d4 zBRem b4 ::
         frDotSlow d5 zBRem b5 ::
         frDotSlow d6 zBRem b6 ::
         frDotSlow d7 zBRem b7 :: tailB)

private def frProjColsPairBlock8 (zA zB : List Int) (cols : List (List Int))
    (cont : List (List Int) → List Int × List Int) : List Int × List Int :=
  let fb := (frRemProj zA cols, frRemProj zB cols)
  List.casesOn cols ([], []) fun c0 r1 =>
  List.casesOn r1 fb fun c1 r2 =>
  List.casesOn r2 fb fun c2 r3 =>
  List.casesOn r3 fb fun c3 r4 =>
  List.casesOn r4 fb fun c4 r5 =>
  List.casesOn r5 fb fun c5 r6 =>
  List.casesOn r6 fb fun c6 r7 =>
  List.casesOn r7 fb fun c7 r8 =>
    evalFr8ColsPair zA zB c0 c1 c2 c3 c4 c5 c6 c7 (cont r8)

private def frColProjPair16384 (cols : List (List Int)) (zA zB : List Int) :
    List Int × List Int :=
  Prod.casesOn
    (frProjColsPairBlock8 zA zB cols fun r8 =>
     frProjColsPairBlock8 zA zB r8 fun r16 =>
     frProjColsPairBlock8 zA zB r16 fun r24 =>
     frProjColsPairBlock8 zA zB r24 fun r32 =>
     frProjColsPairBlock8 zA zB r32 fun r40 =>
     frProjColsPairBlock8 zA zB r40 fun r48 =>
     frProjColsPairBlock8 zA zB r48 fun r56 =>
     frProjColsPairBlock8 zA zB r56 fun r64 =>
       (frRemProj zA r64, frRemProj zB r64))
    fun uA uB => (forceShortVec uA, forceShortVec uB)

/-! ### 3.3 `fastFrontierNullResidualSq16384` (`FrNN8` Fast Path + `FrNullGen` `Run16384` All-`k`) -/

private inductive FrNN8 where
  | mk (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Int)

private abbrev FrNN8Cont :=
  List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → FrNN8

private def mkStrictFrNN8 : FrNN8Cont :=
  fun z c0 c1 c2 c3 c4 c5 c6 c7 v =>
    strictInt v fun a => FrNN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 a

private def frNN8Step1Body (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int)
    (stop : FrNN8)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Int)
    (k : FrNN8Cont) : FrNN8 :=
  List.casesOn z stop fun zv zn =>
  List.casesOn c0 stop fun q0 c0n =>
  List.casesOn c1 stop fun q1 c1n =>
  List.casesOn c2 stop fun q2 c2n =>
  List.casesOn c3 stop fun q3 c3n =>
  List.casesOn c4 stop fun q4 c4n =>
  List.casesOn c5 stop fun q5 c5n =>
  List.casesOn c6 stop fun q6 c6n =>
  List.casesOn c7 stop fun q7 c7n =>
    let r := intSubFr (intMulFr s2 zv)
      (intAddFr
        (intAddFr (intAddFr (intMulFr u0 q0) (intMulFr u1 q1)) (intAddFr (intMulFr u2 q2) (intMulFr u3 q3)))
        (intAddFr (intAddFr (intMulFr u4 q4) (intMulFr u5 q5)) (intAddFr (intMulFr u6 q6) (intMulFr u7 q7))))
    k zn c0n c1n c2n c3n c4n c5n c6n c7n (intAddFr acc (sqIntFr r))

private def frNN8Step1Raw (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Int)
    (k : FrNN8Cont) : FrNN8 :=
  frNN8Step1Body s2 u0 u1 u2 u3 u4 u5 u6 u7
    (mkStrictFrNN8 z c0 c1 c2 c3 c4 c5 c6 c7 acc)
    z c0 c1 c2 c3 c4 c5 c6 c7 acc k

private def frNN8Step2Raw (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Int)
    (k : FrNN8Cont) : FrNN8 :=
  frNN8Step1Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc
    fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
      frNN8Step1Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc k

private def frNN8Step4Raw (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Int)
    (k : FrNN8Cont) : FrNN8 :=
  frNN8Step2Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc
    fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
      frNN8Step2Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc k

private def frNN8Step8Raw (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Int)
    (k : FrNN8Cont) : FrNN8 :=
  frNN8Step4Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc
    fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
      frNN8Step4Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc k

private def frNN8Step16 (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : FrNN8) : FrNN8 :=
  FrNN8.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    frNN8Step8Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc
      fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
        frNN8Step8Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc
          mkStrictFrNN8

private def chainFrNN8 (f g : FrNN8 → FrNN8) (st : FrNN8) : FrNN8 :=
  FrNN8.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    List.casesOn z (FrNN8.mk [] c0 c1 c2 c3 c4 c5 c6 c7 acc) fun zv zn =>
      FrNN8.casesOn (f (FrNN8.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 acc))
        fun zm d0 d1 d2 d3 d4 d5 d6 d7 accMid =>
          List.casesOn zm (FrNN8.mk [] d0 d1 d2 d3 d4 d5 d6 d7 accMid) fun zv2 zmn =>
            List.casesOn d0 (FrNN8.mk (zv2 :: zmn) [] d1 d2 d3 d4 d5 d6 d7 accMid) fun q0 d0n =>
              g (FrNN8.mk (zv2 :: zmn) (q0 :: d0n) d1 d2 d3 d4 d5 d6 d7 accMid)

private def frNN8Run32 (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : FrNN8) : FrNN8 :=
  chainFrNN8 (frNN8Step16 s2 u0 u1 u2 u3 u4 u5 u6 u7) (frNN8Step16 s2 u0 u1 u2 u3 u4 u5 u6 u7) st
private def frNN8Run64 (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : FrNN8) : FrNN8 :=
  chainFrNN8 (frNN8Run32 s2 u0 u1 u2 u3 u4 u5 u6 u7) (frNN8Run32 s2 u0 u1 u2 u3 u4 u5 u6 u7) st
private def frNN8Run128 (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : FrNN8) : FrNN8 :=
  chainFrNN8 (frNN8Run64 s2 u0 u1 u2 u3 u4 u5 u6 u7) (frNN8Run64 s2 u0 u1 u2 u3 u4 u5 u6 u7) st
private def frNN8Run256 (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : FrNN8) : FrNN8 :=
  chainFrNN8 (frNN8Run128 s2 u0 u1 u2 u3 u4 u5 u6 u7) (frNN8Run128 s2 u0 u1 u2 u3 u4 u5 u6 u7) st
private def frNN8Run512 (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : FrNN8) : FrNN8 :=
  chainFrNN8 (frNN8Run256 s2 u0 u1 u2 u3 u4 u5 u6 u7) (frNN8Run256 s2 u0 u1 u2 u3 u4 u5 u6 u7) st
private def frNN8Run1024 (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : FrNN8) : FrNN8 :=
  chainFrNN8 (frNN8Run512 s2 u0 u1 u2 u3 u4 u5 u6 u7) (frNN8Run512 s2 u0 u1 u2 u3 u4 u5 u6 u7) st
private def frNN8Run2048 (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : FrNN8) : FrNN8 :=
  chainFrNN8 (frNN8Run1024 s2 u0 u1 u2 u3 u4 u5 u6 u7) (frNN8Run1024 s2 u0 u1 u2 u3 u4 u5 u6 u7) st
private def frNN8Run4096 (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : FrNN8) : FrNN8 :=
  chainFrNN8 (frNN8Run2048 s2 u0 u1 u2 u3 u4 u5 u6 u7) (frNN8Run2048 s2 u0 u1 u2 u3 u4 u5 u6 u7) st
private def frNN8Run8192 (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : FrNN8) : FrNN8 :=
  chainFrNN8 (frNN8Run4096 s2 u0 u1 u2 u3 u4 u5 u6 u7) (frNN8Run4096 s2 u0 u1 u2 u3 u4 u5 u6 u7) st
private def frNN8Run16384 (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : FrNN8) : FrNN8 :=
  chainFrNN8 (frNN8Run8192 s2 u0 u1 u2 u3 u4 u5 u6 u7) (frNN8Run8192 s2 u0 u1 u2 u3 u4 u5 u6 u7) st

private def frNN8SlowTail (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (z : List Int) :
    List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → Int :=
  match z with
  | [] => fun _ _ _ _ _ _ _ _ acc => acc
  | zv :: zn => fun c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    let q0 := headIntFr c0
    let c0n := tailIntFr c0
    let q1 := headIntFr c1
    let c1n := tailIntFr c1
    let q2 := headIntFr c2
    let c2n := tailIntFr c2
    let q3 := headIntFr c3
    let c3n := tailIntFr c3
    let q4 := headIntFr c4
    let c4n := tailIntFr c4
    let q5 := headIntFr c5
    let c5n := tailIntFr c5
    let q6 := headIntFr c6
    let c6n := tailIntFr c6
    let q7 := headIntFr c7
    let c7n := tailIntFr c7
    let r := Int.sub (Int.mul s2 zv)
      (Int.add
        (Int.add (Int.add (Int.mul u0 q0) (Int.mul u1 q1)) (Int.add (Int.mul u2 q2) (Int.mul u3 q3)))
        (Int.add (Int.add (Int.mul u4 q4) (Int.mul u5 q5)) (Int.add (Int.mul u6 q6) (Int.mul u7 q7))))
    frNN8SlowTail s2 u0 u1 u2 u3 u4 u5 u6 u7 zn c0n c1n c2n c3n c4n c5n c6n c7n (Int.add acc (Int.mul r r))
termination_by structural z

private def frColsDotHead (cols : List (List Int)) : List Int → Int :=
  match cols with
  | [] => fun _ => 0
  | col :: cols' => fun u =>
    match u with
    | [] => 0
    | c :: u' => Int.add (Int.mul (headIntFr col) c) (frColsDotHead cols' u')
termination_by structural cols

private def frColsTail (cols : List (List Int)) : List (List Int) :=
  match cols with
  | [] => []
  | col :: cols' => tailIntFr col :: frColsTail cols'
termination_by structural cols

private def forceColsSpine (cols : List (List Int)) : List (List Int) :=
  match cols with
  | [] => []
  | col :: cols' =>
    List.casesOn col ([] :: forceColsSpine cols') fun h t =>
      (h :: t) :: forceColsSpine cols'
termination_by structural cols

private inductive FrNullGen where
  | mk (z : List Int) (cols : List (List Int)) (acc : Int)

private def mkStrictFrNullGen (z : List Int) (cols : List (List Int)) (v : Int) : FrNullGen :=
  let cols' := forceColsSpine cols
  strictInt v fun a => FrNullGen.mk z cols' a

private def frNullGenStep1Raw (s2 : Int) (u : List Int)
    (z : List Int) (cols : List (List Int)) (acc : Int)
    (k : List Int → List (List Int) → Int → FrNullGen) : FrNullGen :=
  List.casesOn z (mkStrictFrNullGen [] cols acc) fun zv zn =>
    let r := intSubFr (intMulFr s2 zv) (frColsDotHead cols u)
    k zn (frColsTail cols) (intAddFr acc (sqIntFr r))

private def frNullGenStep2Raw (s2 : Int) (u : List Int)
    (z : List Int) (cols : List (List Int)) (acc : Int)
    (k : List Int → List (List Int) → Int → FrNullGen) : FrNullGen :=
  frNullGenStep1Raw s2 u z cols acc fun z1 cols1 acc1 =>
    frNullGenStep1Raw s2 u z1 cols1 acc1 k

private def frNullGenStep4Raw (s2 : Int) (u : List Int)
    (z : List Int) (cols : List (List Int)) (acc : Int)
    (k : List Int → List (List Int) → Int → FrNullGen) : FrNullGen :=
  frNullGenStep2Raw s2 u z cols acc fun z1 cols1 acc1 =>
    frNullGenStep2Raw s2 u z1 cols1 acc1 k

private def frNullGenStep8 (s2 : Int) (u : List Int) (st : FrNullGen) : FrNullGen :=
  FrNullGen.casesOn st fun z cols acc =>
    frNullGenStep4Raw s2 u z cols acc fun z1 cols1 acc1 =>
      frNullGenStep4Raw s2 u z1 cols1 acc1 mkStrictFrNullGen

private def chainFrNullGen (f g : FrNullGen → FrNullGen) (st : FrNullGen) : FrNullGen :=
  FrNullGen.casesOn st fun z cols acc =>
    List.casesOn z (FrNullGen.mk [] cols acc) fun zv zn =>
      FrNullGen.casesOn (f (FrNullGen.mk (zv :: zn) cols acc)) fun zm colsm accm =>
        List.casesOn zm (FrNullGen.mk [] colsm accm) fun zv2 zmn =>
          g (FrNullGen.mk (zv2 :: zmn) colsm accm)

private def frNullGenRun16 (s2 : Int) (u : List Int) (st : FrNullGen) : FrNullGen :=
  chainFrNullGen (frNullGenStep8 s2 u) (frNullGenStep8 s2 u) st
private def frNullGenRun32 (s2 : Int) (u : List Int) (st : FrNullGen) : FrNullGen :=
  chainFrNullGen (frNullGenRun16 s2 u) (frNullGenRun16 s2 u) st
private def frNullGenRun64 (s2 : Int) (u : List Int) (st : FrNullGen) : FrNullGen :=
  chainFrNullGen (frNullGenRun32 s2 u) (frNullGenRun32 s2 u) st
private def frNullGenRun128 (s2 : Int) (u : List Int) (st : FrNullGen) : FrNullGen :=
  chainFrNullGen (frNullGenRun64 s2 u) (frNullGenRun64 s2 u) st
private def frNullGenRun256 (s2 : Int) (u : List Int) (st : FrNullGen) : FrNullGen :=
  chainFrNullGen (frNullGenRun128 s2 u) (frNullGenRun128 s2 u) st
private def frNullGenRun512 (s2 : Int) (u : List Int) (st : FrNullGen) : FrNullGen :=
  chainFrNullGen (frNullGenRun256 s2 u) (frNullGenRun256 s2 u) st
private def frNullGenRun1024 (s2 : Int) (u : List Int) (st : FrNullGen) : FrNullGen :=
  chainFrNullGen (frNullGenRun512 s2 u) (frNullGenRun512 s2 u) st
private def frNullGenRun2048 (s2 : Int) (u : List Int) (st : FrNullGen) : FrNullGen :=
  chainFrNullGen (frNullGenRun1024 s2 u) (frNullGenRun1024 s2 u) st
private def frNullGenRun4096 (s2 : Int) (u : List Int) (st : FrNullGen) : FrNullGen :=
  chainFrNullGen (frNullGenRun2048 s2 u) (frNullGenRun2048 s2 u) st
private def frNullGenRun8192 (s2 : Int) (u : List Int) (st : FrNullGen) : FrNullGen :=
  chainFrNullGen (frNullGenRun4096 s2 u) (frNullGenRun4096 s2 u) st
private def frNullGenRun16384 (s2 : Int) (u : List Int) (st : FrNullGen) : FrNullGen :=
  chainFrNullGen (frNullGenRun8192 s2 u) (frNullGenRun8192 s2 u) st

private def frNullSlowGen (s2 : Int) (z : List Int) (cols : List (List Int)) (u : List Int) (acc : Int) : Int :=
  match z with
  | [] => acc
  | zv :: zn =>
    let r := s2 * zv - frColsDotHead cols u
    frNullSlowGen s2 zn (frColsTail cols) u (acc + r * r)
termination_by structural z

private def frNullGenEvalFast (s : Int) (cols : List (List Int)) (z u : List Int) : Int :=
  strictInt (Int.mul s s) fun s2 =>
    FrNullGen.casesOn (frNullGenRun16384 s2 u (FrNullGen.mk z cols 0)) fun zRem colsRem acc =>
      frNullSlowGen s2 zRem colsRem u acc

private inductive FrNN8P2 where
  | mk (zA zB c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (accA accB : Int)

private abbrev FrNN8P2Cont :=
  List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
  Int → Int → FrNN8P2

private def mkStrictFrNN8P2 : FrNN8P2Cont :=
  fun zA zB c0 c1 c2 c3 c4 c5 c6 c7 vA vB =>
    strictInt vA fun aA =>
    strictInt vB fun aB =>
      FrNN8P2.mk zA zB c0 c1 c2 c3 c4 c5 c6 c7 aA aB

private def frNN8P2Step1Body
    (s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 : Int)
    (stop : FrNN8P2)
    (zA zB c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (accA accB : Int) (k : FrNN8P2Cont) : FrNN8P2 :=
  List.casesOn zA stop fun za zAn =>
  List.casesOn zB stop fun zb zBn =>
  List.casesOn c0 stop fun q0 c0n =>
  List.casesOn c1 stop fun q1 c1n =>
  List.casesOn c2 stop fun q2 c2n =>
  List.casesOn c3 stop fun q3 c3n =>
  List.casesOn c4 stop fun q4 c4n =>
  List.casesOn c5 stop fun q5 c5n =>
  List.casesOn c6 stop fun q6 c6n =>
  List.casesOn c7 stop fun q7 c7n =>
    let rA := intSubFr (intMulFr s2 za)
      (intAddFr
        (intAddFr (intAddFr (intMulFr uA0 q0) (intMulFr uA1 q1)) (intAddFr (intMulFr uA2 q2) (intMulFr uA3 q3)))
        (intAddFr (intAddFr (intMulFr uA4 q4) (intMulFr uA5 q5)) (intAddFr (intMulFr uA6 q6) (intMulFr uA7 q7))))
    let rB := intSubFr (intMulFr s2 zb)
      (intAddFr
        (intAddFr (intAddFr (intMulFr uB0 q0) (intMulFr uB1 q1)) (intAddFr (intMulFr uB2 q2) (intMulFr uB3 q3)))
        (intAddFr (intAddFr (intMulFr uB4 q4) (intMulFr uB5 q5)) (intAddFr (intMulFr uB6 q6) (intMulFr uB7 q7))))
    k zAn zBn c0n c1n c2n c3n c4n c5n c6n c7n
      (intAddFr accA (sqIntFr rA))
      (intAddFr accB (sqIntFr rB))

private def frNN8P2Step1Raw
    (s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 : Int)
    (zA zB c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (accA accB : Int) (k : FrNN8P2Cont) : FrNN8P2 :=
  frNN8P2Step1Body s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
    (mkStrictFrNN8P2 zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB)
    zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB k

private def frNN8P2Step2Raw
    (s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 : Int)
    (zA zB c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (accA accB : Int) (k : FrNN8P2Cont) : FrNN8P2 :=
  frNN8P2Step1Raw s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
    zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB
    fun zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB =>
      frNN8P2Step1Raw s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB k

private def frNN8P2Step4Raw
    (s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 : Int)
    (zA zB c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (accA accB : Int) (k : FrNN8P2Cont) : FrNN8P2 :=
  frNN8P2Step2Raw s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
    zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB
    fun zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB =>
      frNN8P2Step2Raw s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB k

private def frNN8P2Step8Raw
    (s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 : Int)
    (zA zB c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (accA accB : Int) (k : FrNN8P2Cont) : FrNN8P2 :=
  frNN8P2Step4Raw s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
    zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB
    fun zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB =>
      frNN8P2Step4Raw s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB k

private def frNN8P2Step16
    (s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 : Int) (st : FrNN8P2) : FrNN8P2 :=
  FrNN8P2.casesOn st fun zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB =>
    frNN8P2Step8Raw s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
      zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB
      fun zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB =>
        frNN8P2Step8Raw s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
          zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB
          mkStrictFrNN8P2

private def chainFrNN8P2 (f g : FrNN8P2 → FrNN8P2) (st : FrNN8P2) : FrNN8P2 :=
  FrNN8P2.casesOn st fun zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB =>
    List.casesOn zA (FrNN8P2.mk [] zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB) fun za zAn =>
      List.casesOn zB (FrNN8P2.mk (za :: zAn) [] c0 c1 c2 c3 c4 c5 c6 c7 accA accB) fun zb zBn =>
        FrNN8P2.casesOn
          (f (FrNN8P2.mk (za :: zAn) (zb :: zBn) c0 c1 c2 c3 c4 c5 c6 c7 accA accB))
          fun zmA zmB d0 d1 d2 d3 d4 d5 d6 d7 accMidA accMidB =>
            List.casesOn zmA (FrNN8P2.mk [] zmB d0 d1 d2 d3 d4 d5 d6 d7 accMidA accMidB) fun za2 zmAn =>
              List.casesOn zmB (FrNN8P2.mk (za2 :: zmAn) [] d0 d1 d2 d3 d4 d5 d6 d7 accMidA accMidB) fun zb2 zmBn =>
                List.casesOn d0 (FrNN8P2.mk (za2 :: zmAn) (zb2 :: zmBn) [] d1 d2 d3 d4 d5 d6 d7 accMidA accMidB) fun q0 d0n =>
                  g (FrNN8P2.mk (za2 :: zmAn) (zb2 :: zmBn) (q0 :: d0n) d1 d2 d3 d4 d5 d6 d7 accMidA accMidB)

private def frNN8P2Run32 (s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 : Int) (st : FrNN8P2) : FrNN8P2 :=
  chainFrNN8P2 (frNN8P2Step16 s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7)
               (frNN8P2Step16 s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7) st
private def frNN8P2Run64 (s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 : Int) (st : FrNN8P2) : FrNN8P2 :=
  chainFrNN8P2 (frNN8P2Run32 s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7)
               (frNN8P2Run32 s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7) st
private def frNN8P2Run128 (s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 : Int) (st : FrNN8P2) : FrNN8P2 :=
  chainFrNN8P2 (frNN8P2Run64 s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7)
               (frNN8P2Run64 s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7) st
private def frNN8P2Run256 (s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 : Int) (st : FrNN8P2) : FrNN8P2 :=
  chainFrNN8P2 (frNN8P2Run128 s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7)
               (frNN8P2Run128 s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7) st
private def frNN8P2Run512 (s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 : Int) (st : FrNN8P2) : FrNN8P2 :=
  chainFrNN8P2 (frNN8P2Run256 s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7)
               (frNN8P2Run256 s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7) st
private def frNN8P2Run1024 (s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 : Int) (st : FrNN8P2) : FrNN8P2 :=
  chainFrNN8P2 (frNN8P2Run512 s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7)
               (frNN8P2Run512 s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7) st
private def frNN8P2Run2048 (s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 : Int) (st : FrNN8P2) : FrNN8P2 :=
  chainFrNN8P2 (frNN8P2Run1024 s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7)
               (frNN8P2Run1024 s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7) st
private def frNN8P2Run4096 (s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 : Int) (st : FrNN8P2) : FrNN8P2 :=
  chainFrNN8P2 (frNN8P2Run2048 s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7)
               (frNN8P2Run2048 s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7) st
private def frNN8P2Run8192 (s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 : Int) (st : FrNN8P2) : FrNN8P2 :=
  chainFrNN8P2 (frNN8P2Run4096 s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7)
               (frNN8P2Run4096 s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7) st
private def frNN8P2Run16384 (s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 : Int) (st : FrNN8P2) : FrNN8P2 :=
  chainFrNN8P2 (frNN8P2Run8192 s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7)
               (frNN8P2Run8192 s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7) st

private def frNullSqGivenCols8 (s s2 : Int) (cols : List (List Int))
    (c0 c1 c2 c3 c4 c5 c6 c7 z u : List Int) : Int :=
  List.casesOn u (frNullGenEvalFast s cols z u) fun u0 w1 =>
  List.casesOn w1 (frNullGenEvalFast s cols z u) fun u1 w2 =>
  List.casesOn w2 (frNullGenEvalFast s cols z u) fun u2 w3 =>
  List.casesOn w3 (frNullGenEvalFast s cols z u) fun u3 w4 =>
  List.casesOn w4 (frNullGenEvalFast s cols z u) fun u4 w5 =>
  List.casesOn w5 (frNullGenEvalFast s cols z u) fun u5 w6 =>
  List.casesOn w6 (frNullGenEvalFast s cols z u) fun u6 w7 =>
  List.casesOn w7 (frNullGenEvalFast s cols z u) fun u7 w8 =>
  List.casesOn w8
    (FrNN8.casesOn
      (frNN8Run16384 s2 u0 u1 u2 u3 u4 u5 u6 u7
        (FrNN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 0))
      fun zRem d0 d1 d2 d3 d4 d5 d6 d7 acc =>
        frNN8SlowTail s2 u0 u1 u2 u3 u4 u5 u6 u7
          zRem d0 d1 d2 d3 d4 d5 d6 d7 acc)
    fun _ _ => frNullGenEvalFast s cols z u

private def frNullSqGivenU2 (s : Int) (cols : List (List Int)) (z u : List Int) : Int :=
  strictInt (Int.mul s s) fun s2 =>
  List.casesOn cols (frNullGenEvalFast s cols z u) fun c0 r1 =>
  List.casesOn r1 (frNullGenEvalFast s cols z u) fun c1 r2 =>
  List.casesOn r2 (frNullGenEvalFast s cols z u) fun c2 r3 =>
  List.casesOn r3 (frNullGenEvalFast s cols z u) fun c3 r4 =>
  List.casesOn r4 (frNullGenEvalFast s cols z u) fun c4 r5 =>
  List.casesOn r5 (frNullGenEvalFast s cols z u) fun c5 r6 =>
  List.casesOn r6 (frNullGenEvalFast s cols z u) fun c6 r7 =>
  List.casesOn r7 (frNullGenEvalFast s cols z u) fun c7 r8 =>
  List.casesOn r8
    (frNullSqGivenCols8 s s2 cols c0 c1 c2 c3 c4 c5 c6 c7 z u)
    fun _ _ => frNullGenEvalFast s cols z u

private def frNullSqGivenCols8Pair (s s2 : Int) (cols : List (List Int))
    (c0 c1 c2 c3 c4 c5 c6 c7 zA uA zB uB : List Int) : Int × Int :=
  let fb :=
    (frNullSqGivenCols8 s s2 cols c0 c1 c2 c3 c4 c5 c6 c7 zA uA,
     frNullSqGivenCols8 s s2 cols c0 c1 c2 c3 c4 c5 c6 c7 zB uB)
  List.casesOn uA fb fun uA0 wA1 =>
  List.casesOn wA1 fb fun uA1 wA2 =>
  List.casesOn wA2 fb fun uA2 wA3 =>
  List.casesOn wA3 fb fun uA3 wA4 =>
  List.casesOn wA4 fb fun uA4 wA5 =>
  List.casesOn wA5 fb fun uA5 wA6 =>
  List.casesOn wA6 fb fun uA6 wA7 =>
  List.casesOn wA7 fb fun uA7 wA8 =>
  List.casesOn wA8
    (List.casesOn uB fb fun uB0 wB1 =>
     List.casesOn wB1 fb fun uB1 wB2 =>
     List.casesOn wB2 fb fun uB2 wB3 =>
     List.casesOn wB3 fb fun uB3 wB4 =>
     List.casesOn wB4 fb fun uB4 wB5 =>
     List.casesOn wB5 fb fun uB5 wB6 =>
     List.casesOn wB6 fb fun uB6 wB7 =>
     List.casesOn wB7 fb fun uB7 wB8 =>
     List.casesOn wB8
       (FrNN8P2.casesOn
         (frNN8P2Run16384 s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7
           uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
           (FrNN8P2.mk zA zB c0 c1 c2 c3 c4 c5 c6 c7 0 0))
         fun zARem zBRem d0 d1 d2 d3 d4 d5 d6 d7 accA accB =>
           (frNN8SlowTail s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7
              zARem d0 d1 d2 d3 d4 d5 d6 d7 accA,
            frNN8SlowTail s2 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
              zBRem d0 d1 d2 d3 d4 d5 d6 d7 accB))
       fun _ _ => fb)
    fun _ _ => fb

private def frNullSqGivenU2Pair (s : Int) (cols : List (List Int))
    (zA uA zB uB : List Int) : Int × Int :=
  strictInt (Int.mul s s) fun s2 =>
  let fb := (frNullGenEvalFast s cols zA uA, frNullGenEvalFast s cols zB uB)
  List.casesOn cols fb fun c0 r1 =>
  List.casesOn r1 fb fun c1 r2 =>
  List.casesOn r2 fb fun c2 r3 =>
  List.casesOn r3 fb fun c3 r4 =>
  List.casesOn r4 fb fun c4 r5 =>
  List.casesOn r5 fb fun c5 r6 =>
  List.casesOn r6 fb fun c6 r7 =>
  List.casesOn r7 fb fun c7 r8 =>
  List.casesOn r8
    (frNullSqGivenCols8Pair s s2 cols c0 c1 c2 c3 c4 c5 c6 c7 zA uA zB uB)
    fun _ _ => fb

/-- Zero-axiom (`[]`) `16,384`-D orthogonal null-space residual `NullResidualSq s Q z2`
    sharing `u₂ = Qᵀ z₂` across `FrNN8` (`k = 8`) and `FrNullGen` (`k ≠ 8`). -/
def fastFrontierNullResidualSq16384 (s : Int) (qCols : List (List Int)) (z2 : List Int) : Int :=
  withStrictFrVec (fastFrontierColProj16384 qCols z2) fun u2 =>
    frNullSqGivenU2 s qCols z2 u2

/-! ### 3.4 `16,384`-D Residual Checkers, Dual Firewall, Hybrid Bus, Hub Route, & Sparse Cone -/

private def frInSpanShiftSqGivenU2
    (wSpanRows : List (List Int)) (muSpan : List Int) (sSpan : Int) (u2 : List Int) : Int :=
  let diff := forceShortVec (listSub (listScale sSpan u2) muSpan)
  listNormSq (rowMatVec wSpanRows diff)

/-- Zero-axiom (`[]`) `16,384`-D precision-whitened in-subspace Mahalanobis shift energy. -/
def fastFrontierInSpanShiftSq16384
    (wSpanRows : List (List Int)) (muSpan : List Int) (sSpan : Int)
    (qCols : List (List Int)) (z2 : List Int) : Int :=
  withStrictFrVec (fastFrontierColProj16384 qCols z2) fun u2 =>
    frInSpanShiftSqGivenU2 wSpanRows muSpan sSpan u2

/-- Zero-axiom (`[]`) `16,384`-D Euclidean alignment residual `AlignmentResidualSq P Q z1 z2`. -/
def fastFrontierAlignmentResidualSq16384
    (pCols qCols : List (List Int)) (z1 z2 : List Int) : Int :=
  withStrictFrVec (fastFrontierColProj16384 pCols z1) fun u1 =>
  withStrictFrVec (fastFrontierColProj16384 qCols z2) fun u2 =>
    listNormSq (listSub u1 u2)

/-- Zero-axiom (`[]`) `16,384`-D precision-whitened alignment residual `WhitenedResidualSq W P Q z1 z2`. -/
def fastFrontierWhitenedResidualSq16384
    (wRows pCols qCols : List (List Int)) (z1 z2 : List Int) : Int :=
  withStrictFrVec (fastFrontierColProj16384 pCols z1) fun u1 =>
  withStrictFrVec (fastFrontierColProj16384 qCols z2) fun u2 =>
    listNormSq (rowMatVec wRows (listSub u1 u2))

/-- Zero-axiom (`[]`) `16,384`-D spoke-to-hub Euclidean residual `SpokeToHubResidualSq P z uHub`. -/
def fastFrontierSpokeToHubResidualSq16384
    (pCols : List (List Int)) (zSpoke uHub : List Int) : Int :=
  withStrictFrVec (fastFrontierColProj16384 pCols zSpoke) fun uSpoke =>
    listNormSq (listSub uSpoke uHub)

/-- Zero-axiom (`[]`) `16,384`-D spoke-to-hub whitened residual `SpokeToHubWhitenedResidualSq W P z uHub`. -/
def fastFrontierSpokeToHubWhitenedSq16384
    (wRows pCols : List (List Int)) (zSpoke uHub : List Int) : Int :=
  withStrictFrVec (fastFrontierColProj16384 pCols zSpoke) fun uSpoke =>
    listNormSq (rowMatVec wRows (listSub uSpoke uHub))

/-- Zero-axiom (`[]`) `16,384`-D single-pass hub-to-spoke Mahalanobis halfspace certificate
    reflecting `hubSpokeTransportCert`. -/
def fastFrontierHubSpokeCert16384
    (qDstCols wRows : List (List Int))
    (h g : List Int)
    (sMah tau epsCombinedMahSq epsCombinedIsoSq : Int)
    (zDst : List Int) : Bool :=
  if ¬ (0 < sMah) then
    false
  else
    withStrictFrVec (fastFrontierColProj16384 qDstCols zDst) fun uDst =>
      let m2 := listDot h uDst - tau
      let rH := fastDualDecompResidual sMah wRows h g
      decide (0 ≤ m2) &&
        fastTwoTermSqrtFreeCert
          (listNormSq g * epsCombinedMahSq)
          (listNormSq rH * epsCombinedIsoSq)
          (sMah * m2)

private def frDualFirewallAfterNull
    (wRows wSpanRows : List (List Int))
    (muSpan h g : List Int)
    (sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (u2 : List Int) (nullSq : Int) : FastDualFirewallDecision :=
  if ¬ (nullSq ≤ epsNullSq) then
    FastDualFirewallDecision.RejectNullAnomaly
  else
    let spanSq := frInSpanShiftSqGivenU2 wSpanRows muSpan sSpan u2
    if ¬ (spanSq ≤ epsSpanSq) then
      FastDualFirewallDecision.RejectInSpanShift
    else
      let code := forceShortVec (listQuantize q u2)
      let mEff := listDot h (listScale q code) - q * listL1Norm h - tau
      let rH := fastDualDecompResidual sMah wRows h g
      if 0 < q ∧ 0 ≤ mEff ∧
          fastTwoTermSqrtFreeCert
            (listNormSq g * epsMahSq)
            (listNormSq rH * epsIsoSq)
            (sMah * mEff) = true then
        FastDualFirewallDecision.PassQuantized code
      else
        FastDualFirewallDecision.AbstainMargin

/-- Zero-axiom (`[]`) `16,384`-D 4-regime Dual-Shift Concept-Subspace Firewall computing
    `u₂ = Qᵀ z₂` strictly once via `fastFrontierColProj16384` and sharing it across
    `NullResidualSq`, `InSpanShiftSq`, and lattice-quantized Mahalanobis margin verification. -/
def fastFrontierDualFirewall16384
    (qCols wRows wSpanRows : List (List Int))
    (muSpan h g : List Int)
    (s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z2 : List Int) : FastDualFirewallDecision :=
  withStrictFrVec (fastFrontierColProj16384 qCols z2) fun u2 =>
    frDualFirewallAfterNull wRows wSpanRows muSpan h g
      sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq
      u2 (frNullSqGivenU2 s qCols z2 u2)

/-- Zero-axiom (`[]`) `16,384`-D slotwise `WhitenedResidualSq ≤ epsMahSq` verifier. -/
def fastFrontierMultiSlotWhitenedCheck16384
    (wRows pCols qCols : List (List Int)) (epsMahSq : Int)
    (z1Slots : List (List Int)) : List (List Int) → Bool :=
  match z1Slots with
  | [] => fun z2Slots =>
    List.casesOn z2Slots true (fun _ _ => false)
  | z1 :: r1 => fun z2Slots =>
    List.casesOn z2Slots false fun z2 r2 =>
      decide (fastFrontierWhitenedResidualSq16384 wRows pCols qCols z1 z2 ≤ epsMahSq) &&
        fastFrontierMultiSlotWhitenedCheck16384 wRows pCols qCols epsMahSq r1 r2
termination_by structural z1Slots

/-- Zero-axiom (`[]`) `16,384`-D slotwise `AlignmentResidualSq ≤ epsIsoSq` verifier. -/
def fastFrontierMultiSlotIsoCheck16384
    (pCols qCols : List (List Int)) (epsIsoSq : Int)
    (z1Slots : List (List Int)) : List (List Int) → Bool :=
  match z1Slots with
  | [] => fun z2Slots =>
    List.casesOn z2Slots true (fun _ _ => false)
  | z1 :: r1 => fun z2Slots =>
    List.casesOn z2Slots false fun z2 r2 =>
      decide (fastFrontierAlignmentResidualSq16384 pCols qCols z1 z2 ≤ epsIsoSq) &&
        fastFrontierMultiSlotIsoCheck16384 pCols qCols epsIsoSq r1 r2
termination_by structural z1Slots

/-- Zero-axiom (`[]`) `16,384`-D slotwise `InSpanShiftSq ≤ epsSpanSq` verifier. -/
def fastFrontierMultiSlotInSpanCheck16384
    (wSpanRows : List (List Int)) (muSpan : List Int) (sSpan : Int)
    (qCols : List (List Int)) (epsSpanSq : Int)
    (z2Slots : List (List Int)) : Bool :=
  match z2Slots with
  | [] => true
  | z2 :: rest =>
    decide (fastFrontierInSpanShiftSq16384 wSpanRows muSpan sSpan qCols z2 ≤ epsSpanSq) &&
      fastFrontierMultiSlotInSpanCheck16384 wSpanRows muSpan sSpan qCols epsSpanSq rest
termination_by structural z2Slots

/-- Zero-axiom (`[]`) `16,384`-D slotwise spoke-to-hub whitened residual verifier. -/
def fastFrontierMultiSlotSpokeToHubWhitenedCheck16384
    (wRows pCols : List (List Int)) (epsHubMahSq : Int)
    (zSpokeSlots : List (List Int)) : List (List Int) → Bool :=
  match zSpokeSlots with
  | [] => fun uHubSlots =>
    List.casesOn uHubSlots true (fun _ _ => false)
  | zS :: rS => fun uHubSlots =>
    List.casesOn uHubSlots false fun uH rH =>
      decide (fastFrontierSpokeToHubWhitenedSq16384 wRows pCols zS uH ≤ epsHubMahSq) &&
        fastFrontierMultiSlotSpokeToHubWhitenedCheck16384 wRows pCols epsHubMahSq rS rH
termination_by structural zSpokeSlots

/-- Zero-axiom (`[]`) `16,384`-D slotwise spoke-to-hub Euclidean residual verifier. -/
def fastFrontierMultiSlotSpokeToHubIsoCheck16384
    (pCols : List (List Int)) (epsHubIsoSq : Int)
    (zSpokeSlots : List (List Int)) : List (List Int) → Bool :=
  match zSpokeSlots with
  | [] => fun uHubSlots =>
    List.casesOn uHubSlots true (fun _ _ => false)
  | zS :: rS => fun uHubSlots =>
    List.casesOn uHubSlots false fun uH rH =>
      decide (fastFrontierSpokeToHubResidualSq16384 pCols zS uH ≤ epsHubIsoSq) &&
        fastFrontierMultiSlotSpokeToHubIsoCheck16384 pCols epsHubIsoSq rS rH
termination_by structural zSpokeSlots

private def headRowFr (rows : List (List Int)) : List Int :=
  List.casesOn rows [] fun r _ => r

private def tailRowsFr (rows : List (List Int)) : List (List Int) :=
  List.casesOn rows [] fun _ rs => rs

private def headScalarFr (xs : List Int) : Int :=
  List.casesOn xs 0 fun x _ => x

private def tailScalarsFr (xs : List Int) : List Int :=
  List.casesOn xs [] fun _ xs' => xs'

private def fastFrontierOptionOfDual (d : FastDualFirewallDecision) : Option (List Int) :=
  FastDualFirewallDecision.casesOn d (fun code => some code) none none none

private def fastFrontierHybridSingleSlot16384
    (qCols wRows wSpanRows : List (List Int))
    (muSpan h g : List Int)
    (s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z2 : List Int) : Option (List Int) :=
  fastFrontierOptionOfDual
    (fastFrontierDualFirewall16384 qCols wRows wSpanRows muSpan h g
      s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2)

private def fastFrontierHybridPairSlots16384
    (qCols wRows wSpanRows : List (List Int))
    (muSpan hA gA hB gB : List Int)
    (s sMah sSpan q tauA tauB epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (zA zB : List Int) : Option (List Int) × Option (List Int) :=
  Prod.casesOn (frColProjPair16384 qCols zA zB) fun uA0 uB0 =>
  withStrictFrVec uA0 fun uA =>
  withStrictFrVec uB0 fun uB =>
  Prod.casesOn (frNullSqGivenU2Pair s qCols zA uA zB uB) fun nullA nullB =>
    (fastFrontierOptionOfDual
       (frDualFirewallAfterNull wRows wSpanRows muSpan hA gA
         sMah sSpan q tauA epsMahSq epsIsoSq epsNullSq epsSpanSq uA nullA),
     fastFrontierOptionOfDual
       (frDualFirewallAfterNull wRows wSpanRows muSpan hB gB
         sMah sSpan q tauB epsMahSq epsIsoSq epsNullSq epsSpanSq uB nullB))

private def fastFrontierHybridSlotsAux16384
    (qCols wRows wSpanRows : List (List Int))
    (muSpan : List Int)
    (s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (fallbackTokens : List Int)
    (z2Slots : List (List Int)) :
    List (List Int) → List (List Int) → List Int → Nat → FastHybridRoute :=
  match z2Slots with
  | [] => fun _ _ _ _ => FastHybridRoute.FastLatent []
  | [z2] => fun hRows gRows taus slotIdx =>
    let h := headRowFr hRows
    let g := headRowFr gRows
    let tau := headScalarFr taus
    Option.casesOn
      (fastFrontierHybridSingleSlot16384 qCols wRows wSpanRows muSpan h g
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2)
      (FastHybridRoute.FallbackText fallbackTokens slotIdx)
      fun code => FastHybridRoute.FastLatent [code]
  | zA :: zB :: z2Rest => fun hRows gRows taus slotIdx =>
    let hA := headRowFr hRows
    let gA := headRowFr gRows
    let tauA := headScalarFr taus
    let hRows1 := tailRowsFr hRows
    let gRows1 := tailRowsFr gRows
    let taus1 := tailScalarsFr taus
    let hB := headRowFr hRows1
    let gB := headRowFr gRows1
    let tauB := headScalarFr taus1
    Prod.casesOn
      (fastFrontierHybridPairSlots16384 qCols wRows wSpanRows muSpan hA gA hB gB
        s sMah sSpan q tauA tauB epsMahSq epsIsoSq epsNullSq epsSpanSq zA zB)
      fun optA optB =>
        Option.casesOn optA
          (FastHybridRoute.FallbackText fallbackTokens slotIdx)
          fun codeA =>
            Option.casesOn optB
              (FastHybridRoute.FallbackText fallbackTokens (slotIdx + 1))
              fun codeB =>
                FastHybridRoute.casesOn
                  (fastFrontierHybridSlotsAux16384 qCols wRows wSpanRows muSpan
                    s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq
                    fallbackTokens z2Rest
                    (tailRowsFr hRows1) (tailRowsFr gRows1) (tailScalarsFr taus1)
                    (slotIdx + 1 + 1))
                  (fun tailCodes => FastHybridRoute.FastLatent (codeA :: codeB :: tailCodes))
                  (fun toks haltedIdx => FastHybridRoute.FallbackText toks haltedIdx)
termination_by structural z2Slots

/-- Zero-axiom (`[]`) `16,384`-D 2-tier Hybrid Latent-to-Text Bus evaluator over `L` target
    ambient slots `z2Slots` (fast path up to `16,384` coordinates). -/
def fastFrontierHybridBus16384
    (qCols wRows wSpanRows : List (List Int))
    (muSpan : List Int)
    (hRows gRows : List (List Int))
    (s sMah sSpan q : Int)
    (taus : List Int)
    (epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z2Slots : List (List Int))
    (fallbackTokens : List Int) : FastHybridRoute :=
  fastFrontierHybridSlotsAux16384 qCols wRows wSpanRows muSpan
    s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq
    fallbackTokens z2Slots hRows gRows taus 0

/-- Zero-axiom (`[]`) `16,384`-D Canonical Hub-and-Spoke 2-tier router: evaluates `L` target spoke
    slots `zDstSlots` in hub space (`Q_dst`, `W`, `W_span`) and deterministically emits
    `listCanonicalSchemaOfClass dTok cls` on `FallbackText`. -/
def fastFrontierHubRoute16384
    (qDstCols wRows wSpanRows : List (List Int))
    (muSpan : List Int)
    (hRows gRows : List (List Int))
    (s sMah sSpan q : Int)
    (taus : List Int)
    (epsCombinedMahSq epsCombinedIsoSq epsNullSq epsSpanSq : Int)
    (zDstSlots : List (List Int))
    (dTok cls : Nat) : FastHybridRoute :=
  fastFrontierHybridBus16384 qDstCols wRows wSpanRows muSpan hRows gRows
    s sMah sSpan q taus epsCombinedMahSq epsCombinedIsoSq epsNullSq epsSpanSq
    zDstSlots (listCanonicalSchemaOfClass dTok cls)

/-- Alias for `fastFrontierHubRoute16384`. -/
abbrev fastFrontierCanonicalHybridBus16384 := fastFrontierHubRoute16384

private def frDotBlock8 (xs ys : List Int) (acc : Int)
    (cont : List Int → List Int → Int → Int) : Int :=
  List.casesOn xs acc fun x0 xs1 =>
  List.casesOn ys acc fun y0 ys1 =>
  List.casesOn xs1 (Int.add acc (Int.mul x0 y0)) fun x1 xs2 =>
  List.casesOn ys1 (Int.add acc (Int.mul x0 y0)) fun y1 ys2 =>
  List.casesOn xs2 (Int.add (Int.add acc (Int.mul x0 y0)) (Int.mul x1 y1)) fun x2 xs3 =>
  List.casesOn ys2 (Int.add (Int.add acc (Int.mul x0 y0)) (Int.mul x1 y1)) fun y2 ys3 =>
  List.casesOn xs3
    (Int.add (Int.add (Int.add acc (Int.mul x0 y0)) (Int.mul x1 y1)) (Int.mul x2 y2))
    fun x3 xs4 =>
  List.casesOn ys3
    (Int.add (Int.add (Int.add acc (Int.mul x0 y0)) (Int.mul x1 y1)) (Int.mul x2 y2))
    fun y3 ys4 =>
  let a4 := Int.add (Int.add (Int.add (Int.add acc (Int.mul x0 y0)) (Int.mul x1 y1)) (Int.mul x2 y2)) (Int.mul x3 y3)
  List.casesOn xs4 a4 fun x4 xs5 =>
  List.casesOn ys4 a4 fun y4 ys5 =>
  let a5 := Int.add a4 (Int.mul x4 y4)
  List.casesOn xs5 a5 fun x5 xs6 =>
  List.casesOn ys5 a5 fun y5 ys6 =>
  let a6 := Int.add a5 (Int.mul x5 y5)
  List.casesOn xs6 a6 fun x6 xs7 =>
  List.casesOn ys6 a6 fun y6 ys7 =>
  let a7 := Int.add a6 (Int.mul x6 y6)
  List.casesOn xs7 a7 fun x7 xs8 =>
  List.casesOn ys7 a7 fun y7 ys8 =>
  strictInt (Int.add a7 (Int.mul x7 y7)) fun a8 =>
    cont xs8 ys8 a8

private def frShortDot (xs ys : List Int) : Int :=
  frDotBlock8 xs ys 0 fun xs8 ys8 a8 =>
  frDotBlock8 xs8 ys8 a8 fun xs16 ys16 a16 =>
  frDotBlock8 xs16 ys16 a16 fun xs24 ys24 a24 =>
  frDotBlock8 xs24 ys24 a24 fun xs32 ys32 a32 =>
  frDotBlock8 xs32 ys32 a32 fun xs40 ys40 a40 =>
  frDotBlock8 xs40 ys40 a40 fun xs48 ys48 a48 =>
    frDotSlow xs48 ys48 a48

private def frShortNormSq (xs : List Int) : Int :=
  List.casesOn xs 0 fun x0 xs1 =>
  List.casesOn xs1 (Int.mul x0 x0) fun x1 xs2 =>
  List.casesOn xs2 (Int.add (Int.mul x0 x0) (Int.mul x1 x1)) fun _ _ =>
    listNormSq xs

private def frRank1ResSqSlow (sMah g0 : Int) (hs ws : List Int) (acc : Int) : Int :=
  match hs with
  | [] => acc
  | h0 :: hs' =>
    match ws with
    | [] => acc
    | w0 :: ws' =>
      let r := Int.sub (Int.mul sMah h0) (Int.mul w0 g0)
      frRank1ResSqSlow sMah g0 hs' ws' (Int.add acc (Int.mul r r))
termination_by structural hs

private def frRank1ResSqBlock8 (sMah g0 : Int) (hs ws : List Int) (acc : Int)
    (cont : List Int → List Int → Int → Int) : Int :=
  List.casesOn hs acc fun h0 hs1 =>
  List.casesOn ws acc fun w0 ws1 =>
  let r0 := Int.sub (Int.mul sMah h0) (Int.mul w0 g0)
  let a1 := Int.add acc (Int.mul r0 r0)
  List.casesOn hs1 a1 fun h1 hs2 =>
  List.casesOn ws1 a1 fun w1 ws2 =>
  let r1 := Int.sub (Int.mul sMah h1) (Int.mul w1 g0)
  let a2 := Int.add a1 (Int.mul r1 r1)
  List.casesOn hs2 a2 fun h2 hs3 =>
  List.casesOn ws2 a2 fun w2 ws3 =>
  let r2 := Int.sub (Int.mul sMah h2) (Int.mul w2 g0)
  let a3 := Int.add a2 (Int.mul r2 r2)
  List.casesOn hs3 a3 fun h3 hs4 =>
  List.casesOn ws3 a3 fun w3 ws4 =>
  let r3 := Int.sub (Int.mul sMah h3) (Int.mul w3 g0)
  let a4 := Int.add a3 (Int.mul r3 r3)
  List.casesOn hs4 a4 fun h4 hs5 =>
  List.casesOn ws4 a4 fun w4 ws5 =>
  let r4 := Int.sub (Int.mul sMah h4) (Int.mul w4 g0)
  let a5 := Int.add a4 (Int.mul r4 r4)
  List.casesOn hs5 a5 fun h5 hs6 =>
  List.casesOn ws5 a5 fun w5 ws6 =>
  let r5 := Int.sub (Int.mul sMah h5) (Int.mul w5 g0)
  let a6 := Int.add a5 (Int.mul r5 r5)
  List.casesOn hs6 a6 fun h6 hs7 =>
  List.casesOn ws6 a6 fun w6 ws7 =>
  let r6 := Int.sub (Int.mul sMah h6) (Int.mul w6 g0)
  let a7 := Int.add a6 (Int.mul r6 r6)
  List.casesOn hs7 a7 fun h7 hs8 =>
  List.casesOn ws7 a7 fun w7 ws8 =>
  let r7 := Int.sub (Int.mul sMah h7) (Int.mul w7 g0)
  strictInt (Int.add a7 (Int.mul r7 r7)) fun a8 =>
    cont hs8 ws8 a8

private def frRank1ResSqFast (sMah g0 : Int) (hs ws : List Int) : Int :=
  frRank1ResSqBlock8 sMah g0 hs ws 0 fun hs8 ws8 a8 =>
  frRank1ResSqBlock8 sMah g0 hs8 ws8 a8 fun hs16 ws16 a16 =>
  frRank1ResSqBlock8 sMah g0 hs16 ws16 a16 fun hs24 ws24 a24 =>
  frRank1ResSqBlock8 sMah g0 hs24 ws24 a24 fun hs32 ws32 a32 =>
  frRank1ResSqBlock8 sMah g0 hs32 ws32 a32 fun hs40 ws40 a40 =>
  frRank1ResSqBlock8 sMah g0 hs40 ws40 a40 fun hs48 ws48 a48 =>
    frRank1ResSqSlow sMah g0 hs48 ws48 a48

private def frDualResidualNormSq
    (sMah : Int) (wRows : List (List Int)) (h g : List Int) : Int :=
  List.casesOn wRows (listNormSq (fastDualDecompResidual sMah wRows h g)) fun w0 wRest =>
  List.casesOn wRest
    (List.casesOn g (listNormSq (fastDualDecompResidual sMah wRows h g)) fun g0 gRest =>
     List.casesOn gRest
       (frRank1ResSqFast sMah g0 h w0)
       (fun _ _ => listNormSq (fastDualDecompResidual sMah wRows h g)))
    (fun _ _ => listNormSq (fastDualDecompResidual sMah wRows h g))

/-- Zero-axiom (`[]`) single-facet active/dead check given pre-projected `u₂ = Qᵀ z₂` (`16,384`-D). -/
def frSparseFacetGivenU2
    (isActive : Bool) (u2 : List Int) (wRows : List (List Int)) (h g : List Int)
    (sMah tauj epsActSq epsDeadSq epsIsoSq : Int) : Bool :=
  strictInt (frShortDot h u2) fun dotHU2 =>
  let marginSigned := if isActive then Int.sub dotHU2 tauj else Int.sub tauj dotHU2
  if ¬ (0 ≤ marginSigned) then
    false
  else
    let epsj := if isActive then epsActSq else epsDeadSq
    strictInt (Int.mul (frShortNormSq g) epsj) fun xSq =>
    strictInt (Int.mul (frDualResidualNormSq sMah wRows h g) epsIsoSq) fun ySq =>
    strictInt (Int.mul sMah marginSigned) fun mBound =>
      fastTwoTermSqrtFreeCert xSq ySq mBound

private def frSparseAllEmpty
    (ws : List (List (List Int))) (hs gs : List (List Int))
    (ts eas eds : List Int) : Bool :=
  List.casesOn ws
    (List.casesOn hs
      (List.casesOn gs
        (List.casesOn ts
          (List.casesOn eas
            (List.casesOn eds true (fun _ _ => false))
            (fun _ _ => false))
          (fun _ _ => false))
        (fun _ _ => false))
      (fun _ _ => false))
    (fun _ _ => false)

private def frSparseSlowLoop
    (u2 : List Int) (sMah epsIsoSq : Int)
    (ms : List Bool) :
    List (List (List Int)) → List (List Int) → List (List Int) →
    List Int → List Int → List Int → Bool :=
  match ms with
  | [] => fun ws hs gs ts eas eds => frSparseAllEmpty ws hs gs ts eas eds
  | m0 :: ms' => fun ws hs gs ts eas eds =>
    List.casesOn ws false fun w0 ws' =>
    List.casesOn hs false fun h0 hs' =>
    List.casesOn gs false fun g0 gs' =>
    List.casesOn ts false fun t0 ts' =>
    List.casesOn eas false fun ea0 eas' =>
    List.casesOn eds false fun ed0 eds' =>
      frSparseFacetGivenU2 m0 u2 w0 h0 g0 sMah t0 ea0 ed0 epsIsoSq &&
        frSparseSlowLoop u2 sMah epsIsoSq ms' ws' hs' gs' ts' eas' eds'
termination_by structural ms

private inductive FrSparseLoopState where
  | mk (ok : Bool)
       (ms : List Bool)
       (ws : List (List (List Int)))
       (hs gs : List (List Int))
       (ts eas eds : List Int)

private def frSparseFailState : FrSparseLoopState :=
  FrSparseLoopState.mk false [] [] [] [] [] [] []

private def frSparseStep1 (u2 : List Int) (sMah epsIsoSq : Int) (st : FrSparseLoopState) :
    FrSparseLoopState :=
  FrSparseLoopState.casesOn st fun ok ms ws hs gs ts eas eds =>
    Bool.casesOn ok frSparseFailState
      (List.casesOn ms (FrSparseLoopState.mk true [] ws hs gs ts eas eds) fun m0 ms' =>
       List.casesOn ws frSparseFailState fun w0 ws' =>
       List.casesOn hs frSparseFailState fun h0 hs' =>
       List.casesOn gs frSparseFailState fun g0 gs' =>
       List.casesOn ts frSparseFailState fun t0 ts' =>
       List.casesOn eas frSparseFailState fun ea0 eas' =>
       List.casesOn eds frSparseFailState fun ed0 eds' =>
         Bool.casesOn
           (frSparseFacetGivenU2 m0 u2 w0 h0 g0 sMah t0 ea0 ed0 epsIsoSq)
           frSparseFailState
           (FrSparseLoopState.mk true ms' ws' hs' gs' ts' eas' eds'))

private def chainFrSparse (f g : FrSparseLoopState → FrSparseLoopState) (st : FrSparseLoopState) :
    FrSparseLoopState :=
  FrSparseLoopState.casesOn st fun ok ms ws hs gs ts eas eds =>
    Bool.casesOn ok frSparseFailState
      (List.casesOn ms (FrSparseLoopState.mk true [] ws hs gs ts eas eds) fun m0 ms' =>
        FrSparseLoopState.casesOn (f (FrSparseLoopState.mk true (m0 :: ms') ws hs gs ts eas eds))
          fun okMid msMid wsMid hsMid gsMid tsMid easMid edsMid =>
            Bool.casesOn okMid frSparseFailState
              (List.casesOn msMid
                (FrSparseLoopState.mk true [] wsMid hsMid gsMid tsMid easMid edsMid)
                fun m1 msMid' =>
                  g (FrSparseLoopState.mk true (m1 :: msMid') wsMid hsMid gsMid tsMid easMid edsMid)))

private def frSparseRun2 (u2 : List Int) (sMah epsIsoSq : Int) (st : FrSparseLoopState) : FrSparseLoopState :=
  chainFrSparse (frSparseStep1 u2 sMah epsIsoSq) (frSparseStep1 u2 sMah epsIsoSq) st
private def frSparseRun4 (u2 : List Int) (sMah epsIsoSq : Int) (st : FrSparseLoopState) : FrSparseLoopState :=
  chainFrSparse (frSparseRun2 u2 sMah epsIsoSq) (frSparseRun2 u2 sMah epsIsoSq) st
private def frSparseRun8 (u2 : List Int) (sMah epsIsoSq : Int) (st : FrSparseLoopState) : FrSparseLoopState :=
  chainFrSparse (frSparseRun4 u2 sMah epsIsoSq) (frSparseRun4 u2 sMah epsIsoSq) st
private def frSparseRun16 (u2 : List Int) (sMah epsIsoSq : Int) (st : FrSparseLoopState) : FrSparseLoopState :=
  chainFrSparse (frSparseRun8 u2 sMah epsIsoSq) (frSparseRun8 u2 sMah epsIsoSq) st
private def frSparseRun32 (u2 : List Int) (sMah epsIsoSq : Int) (st : FrSparseLoopState) : FrSparseLoopState :=
  chainFrSparse (frSparseRun16 u2 sMah epsIsoSq) (frSparseRun16 u2 sMah epsIsoSq) st
private def frSparseRun64 (u2 : List Int) (sMah epsIsoSq : Int) (st : FrSparseLoopState) : FrSparseLoopState :=
  chainFrSparse (frSparseRun32 u2 sMah epsIsoSq) (frSparseRun32 u2 sMah epsIsoSq) st
private def frSparseRun128 (u2 : List Int) (sMah epsIsoSq : Int) (st : FrSparseLoopState) : FrSparseLoopState :=
  chainFrSparse (frSparseRun64 u2 sMah epsIsoSq) (frSparseRun64 u2 sMah epsIsoSq) st
private def frSparseRun256 (u2 : List Int) (sMah epsIsoSq : Int) (st : FrSparseLoopState) : FrSparseLoopState :=
  chainFrSparse (frSparseRun128 u2 sMah epsIsoSq) (frSparseRun128 u2 sMah epsIsoSq) st
private def frSparseRun512 (u2 : List Int) (sMah epsIsoSq : Int) (st : FrSparseLoopState) : FrSparseLoopState :=
  chainFrSparse (frSparseRun256 u2 sMah epsIsoSq) (frSparseRun256 u2 sMah epsIsoSq) st
private def frSparseRun1024 (u2 : List Int) (sMah epsIsoSq : Int) (st : FrSparseLoopState) : FrSparseLoopState :=
  chainFrSparse (frSparseRun512 u2 sMah epsIsoSq) (frSparseRun512 u2 sMah epsIsoSq) st

/-- Zero-axiom (`[]`) Active-Support Sparse SAE Cone evaluator (design sizes `d₂ ≤ 16,384`,
    `m ≤ 1024`, `k ≤ 64`, none of which is a hypothesis of the theorems about it; returns
    `false` on `sMah ≤ 0` or any facet-list length mismatch). -/
def fastFrontierSparseCone16384
    (activeMaskList : List Bool)
    (qCols : List (List Int))
    (wFacets : List (List (List Int)))
    (hRows gFacets : List (List Int))
    (sMah : Int)
    (tauList epsActiveMahSqList epsDeadMahSqList : List Int)
    (epsIsoSq : Int)
    (z2 : List Int) : Bool :=
  if ¬ (0 < sMah) then
    false
  else
    withStrictFrVec (fastFrontierColProj16384 qCols z2) fun u2 =>
      FrSparseLoopState.casesOn
        (frSparseRun1024 u2 sMah epsIsoSq
          (FrSparseLoopState.mk true activeMaskList wFacets hRows gFacets
            tauList epsActiveMahSqList epsDeadMahSqList))
        fun ok ms ws hs gs ts eas eds =>
          Bool.casesOn ok false
            (frSparseSlowLoop u2 sMah epsIsoSq ms ws hs gs ts eas eds)

private def frSparseWhitenedSlow
    (delta : List Int)
    (ms : List Bool) :
    List (List (List Int)) → List Int → List Int → Bool :=
  match ms with
  | [] => fun ws eas eds =>
    List.casesOn ws
      (List.casesOn eas
        (List.casesOn eds true (fun _ _ => false))
        (fun _ _ => false))
      (fun _ _ => false)
  | m0 :: ms' => fun ws eas eds =>
    List.casesOn ws false fun w0 ws' =>
    List.casesOn eas false fun ea0 eas' =>
    List.casesOn eds false fun ed0 eds' =>
      let epsj := if m0 then ea0 else ed0
      decide (listNormSq (rowMatVec w0 delta) ≤ epsj) &&
        frSparseWhitenedSlow delta ms' ws' eas' eds'
termination_by structural ms

/-- Zero-axiom (`[]`) `16,384`-D active/dead per-facet whitened residual verifier computing
    `Δu = Pᵀ z₁ - Qᵀ z₂` strictly once via `fastFrontierColProj16384`. -/
def fastFrontierSparsePerFacetWhitenedCheck16384
    (activeMaskList : List Bool)
    (wFacets : List (List (List Int)))
    (pCols qCols : List (List Int))
    (epsActiveMahSqList epsDeadMahSqList : List Int)
    (z1 z2 : List Int) : Bool :=
  withStrictFrVec (fastFrontierColProj16384 pCols z1) fun u1 =>
  withStrictFrVec (fastFrontierColProj16384 qCols z2) fun u2 =>
  withStrictFrVec (listSub u1 u2) fun delta =>
    frSparseWhitenedSlow delta activeMaskList wFacets epsActiveMahSqList epsDeadMahSqList

/-! ## 4. Constructive Reflection & Soundness Proofs for `16,384`-D `FastEval` (`0` `Classical.choice`) -/

private theorem strictSubNat_eq (m n : Nat) :
    (Nat.casesOn (Nat.sub n m)
      (Int.ofNat (Nat.sub m n))
      (fun k => Int.negSucc k)) = Int.subNatNat m n := by
  unfold Int.subNatNat
  cases h : n - m with
  | zero =>
    have h' : Nat.sub n m = 0 := h
    rw [h']
    rfl
  | succ k =>
    have h' : Nat.sub n m = Nat.succ k := h
    rw [h']

private theorem negOfNatFr_eq (m : Nat) : negOfNatFr m = Int.negOfNat m := by
  cases m <;> rfl

private theorem intAddFr_eq (a b : Int) : intAddFr a b = Int.add a b := by
  cases a with
  | ofNat m =>
    cases b with
    | ofNat n => rfl
    | negSucc n => exact strictSubNat_eq m (Nat.succ n)
  | negSucc m =>
    cases b with
    | ofNat n => exact strictSubNat_eq n (Nat.succ m)
    | negSucc n => rfl

private theorem intSubFr_eq (a b : Int) : intSubFr a b = Int.sub a b := by
  cases b with
  | ofNat n =>
    cases n with
    | zero => cases a <;> rfl
    | succ k =>
      cases a with
      | ofNat m => exact strictSubNat_eq m (Nat.succ k)
      | negSucc m => rfl
  | negSucc n =>
    cases a with
    | ofNat m => rfl
    | negSucc m => exact strictSubNat_eq (Nat.succ n) (Nat.succ m)

private theorem intMulFr_eq (a b : Int) : intMulFr a b = Int.mul a b := by
  cases a with
  | ofNat m =>
    cases b with
    | ofNat n => rfl
    | negSucc n => exact negOfNatFr_eq (Nat.mul m (Nat.succ n))
  | negSucc m =>
    cases b with
    | ofNat n => exact negOfNatFr_eq (Nat.mul (Nat.succ m) n)
    | negSucc n => rfl

private theorem sqIntFr_eq (r : Int) : sqIntFr r = Int.mul r r := by
  cases r <;> rfl

private theorem strictInt_eq_fr {α : Type} (v : Int) (k : Int → α) :
    strictInt v k = k v := by
  cases v with
  | ofNat n => cases n <;> rfl
  | negSucc n => cases n <;> rfl

private theorem withStrictFrVec_eq {α : Type} (xs : List Int) (k : List Int → α) :
    withStrictFrVec xs k = k xs := by
  unfold withStrictFrVec
  rw [forceShortVec_eq]
  cases xs <;> rfl

private theorem frDotSlow_add (xs ys : List Int) (acc : Int) :
    frDotSlow xs ys acc = acc + frDotSlow xs ys 0 := by
  induction xs generalizing ys acc with
  | nil =>
    unfold frDotSlow
    exact (Int.add_zero acc).symm
  | cons x xs' ih =>
    cases ys with
    | nil =>
      unfold frDotSlow
      exact (Int.add_zero acc).symm
    | cons y ys' =>
      change frDotSlow xs' ys' (acc + x * y) = acc + frDotSlow xs' ys' (0 + x * y)
      rw [ih ys' (acc + x * y), ih ys' (0 + x * y)]
      omega

private theorem frDotSlow_eq_dot {d : Nat} (xs ys : List Int)
    (hxs : xs.length = d) (hys : ys.length = d) :
    frDotSlow xs ys 0 = dot (vecOfList d xs) (vecOfList d ys) := by
  induction d generalizing xs ys with
  | zero =>
    cases xs with
    | nil => rfl
    | cons _ _ => nomatch hxs
  | succ n ih =>
    cases xs with
    | nil => nomatch hxs
    | cons x xs' =>
      cases ys with
      | nil => nomatch hys
      | cons y ys' =>
        change frDotSlow xs' ys' (0 + x * y) = x * y + dot (vecOfList n xs') (vecOfList n ys')
        rw [frDotSlow_add, Int.zero_add, ih xs' ys' (Nat.succ.inj hxs) (Nat.succ.inj hys)]

/-! ### 4.1 `FrDotN` Equivalence Proofs -/

private def frDotNEval (st : FrDotN) : Int :=
  FrDotN.casesOn st fun xs ys acc =>
    frDotSlow xs ys acc

private theorem mkStrictFrDotN_eq (xs ys : List Int) (v : Int) :
    mkStrictFrDotN xs ys v = FrDotN.mk xs ys v := by
  unfold mkStrictFrDotN
  rw [strictInt_eq_fr]

private theorem frDotNStep1Raw_eval (xs ys : List Int) (acc : Int)
    (k : List Int → List Int → Int → FrDotN)
    (hk : ∀ xs' ys' acc',
      frDotNEval (k xs' ys' acc') = frDotNEval (FrDotN.mk xs' ys' acc')) :
    frDotNEval (frDotNStep1Raw xs ys acc k) = frDotNEval (FrDotN.mk xs ys acc) := by
  cases xs with
  | nil => unfold frDotNStep1Raw; dsimp only; rw [mkStrictFrDotN_eq]
  | cons x xs' =>
    cases ys with
    | nil => unfold frDotNStep1Raw; dsimp only; rw [mkStrictFrDotN_eq]
    | cons y ys' =>
      unfold frDotNStep1Raw; dsimp only
      rw [hk, intAddFr_eq, intMulFr_eq]
      rfl

private theorem frDotNStep2Raw_eval (xs ys : List Int) (acc : Int)
    (k : List Int → List Int → Int → FrDotN)
    (hk : ∀ xs' ys' acc',
      frDotNEval (k xs' ys' acc') = frDotNEval (FrDotN.mk xs' ys' acc')) :
    frDotNEval (frDotNStep2Raw xs ys acc k) = frDotNEval (FrDotN.mk xs ys acc) :=
  frDotNStep1Raw_eval xs ys acc _ fun xs1 ys1 acc1 =>
    frDotNStep1Raw_eval xs1 ys1 acc1 k hk

private theorem frDotNStep4Raw_eval (xs ys : List Int) (acc : Int)
    (k : List Int → List Int → Int → FrDotN)
    (hk : ∀ xs' ys' acc',
      frDotNEval (k xs' ys' acc') = frDotNEval (FrDotN.mk xs' ys' acc')) :
    frDotNEval (frDotNStep4Raw xs ys acc k) = frDotNEval (FrDotN.mk xs ys acc) :=
  frDotNStep2Raw_eval xs ys acc _ fun xs1 ys1 acc1 =>
    frDotNStep2Raw_eval xs1 ys1 acc1 k hk

private theorem frDotNStep8Raw_eval (xs ys : List Int) (acc : Int)
    (k : List Int → List Int → Int → FrDotN)
    (hk : ∀ xs' ys' acc',
      frDotNEval (k xs' ys' acc') = frDotNEval (FrDotN.mk xs' ys' acc')) :
    frDotNEval (frDotNStep8Raw xs ys acc k) = frDotNEval (FrDotN.mk xs ys acc) :=
  frDotNStep4Raw_eval xs ys acc _ fun xs1 ys1 acc1 =>
    frDotNStep4Raw_eval xs1 ys1 acc1 k hk

private theorem frDotNStep16_eval (st : FrDotN) :
    frDotNEval (frDotNStep16 st) = frDotNEval st := by
  cases st with
  | mk xs ys acc =>
    exact frDotNStep8Raw_eval xs ys acc _ fun xs1 ys1 acc1 =>
      frDotNStep8Raw_eval xs1 ys1 acc1 mkStrictFrDotN fun xs2 ys2 acc2 => by
        rw [mkStrictFrDotN_eq]

private theorem chainFrDotN_eval (f g : FrDotN → FrDotN)
    (hf : ∀ s, frDotNEval (f s) = frDotNEval s)
    (hg : ∀ s, frDotNEval (g s) = frDotNEval s)
    (st : FrDotN) : frDotNEval (chainFrDotN f g st) = frDotNEval st := by
  cases st with
  | mk xs ys acc =>
    cases xs with
    | nil => rfl
    | cons x xs' =>
      unfold chainFrDotN; dsimp only
      have hf1 := hf (FrDotN.mk (x :: xs') ys acc)
      cases hfm : f (FrDotN.mk (x :: xs') ys acc) with
      | mk xm ym accMid =>
        rw [hfm] at hf1
        cases xm with
        | nil => dsimp only; exact hf1
        | cons x2 xmn =>
          cases ym with
          | nil => dsimp only; exact hf1
          | cons y2 ymn =>
            dsimp only
            exact Eq.trans (hg (FrDotN.mk (x2 :: xmn) (y2 :: ymn) accMid)) hf1

private theorem fastFrontierDot16384_eq_slow (xs ys : List Int) :
    fastFrontierDot16384 xs ys = frDotSlow xs ys 0 := by
  have h16 := frDotNStep16_eval
  have h32 := chainFrDotN_eval _ _ h16 h16
  have h64 := chainFrDotN_eval _ _ h32 h32
  have h128 := chainFrDotN_eval _ _ h64 h64
  have h256 := chainFrDotN_eval _ _ h128 h128
  have h512 := chainFrDotN_eval _ _ h256 h256
  have h1024 := chainFrDotN_eval _ _ h512 h512
  have h2048 := chainFrDotN_eval _ _ h1024 h1024
  have h4096 := chainFrDotN_eval _ _ h2048 h2048
  have h8192 := chainFrDotN_eval _ _ h4096 h4096
  have h16384 := chainFrDotN_eval _ _ h8192 h8192
  have hRun := h16384 (FrDotN.mk xs ys 0)
  change frDotNEval (frDotNRun16384 (FrDotN.mk xs ys 0)) =
    frDotNEval (FrDotN.mk xs ys 0) at hRun
  unfold fastFrontierDot16384
  cases hr : frDotNRun16384 (FrDotN.mk xs ys 0) with
  | mk xsRem ysRem acc =>
    rw [hr] at hRun
    dsimp only [frDotNEval] at hRun ⊢
    exact hRun

/-- Exact inner-product reflection between `fastFrontierDot16384` and canonical `dot`. -/
theorem fastFrontierDot16384_eq {d : Nat} (xs ys : List Int)
    (hxs : xs.length = d) (hys : ys.length = d) :
    fastFrontierDot16384 xs ys = dot (vecOfList d xs) (vecOfList d ys) := by
  rw [fastFrontierDot16384_eq_slow]
  exact frDotSlow_eq_dot xs ys hxs hys

/-- Exact equality between `fastFrontierDot16384` and `listDot` on equal-length lists. -/
theorem fastFrontierDot16384_eq_listDot {d : Nat} (xs ys : List Int)
    (hxs : xs.length = d) (hys : ys.length = d) :
    fastFrontierDot16384 xs ys = listDot xs ys := by
  rw [fastFrontierDot16384_eq xs ys hxs hys, listDot_eq_dot xs ys hxs hys]

/-! ### 4.2 `FrM8N` (`fastFrontierColProj16384`) Equivalence Proofs -/

private def frM8NEval (tail : List Int) (st : FrM8N) : List Int :=
  FrM8N.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 =>
    frDotSlow c0 z a0 ::
    frDotSlow c1 z a1 ::
    frDotSlow c2 z a2 ::
    frDotSlow c3 z a3 ::
    frDotSlow c4 z a4 ::
    frDotSlow c5 z a5 ::
    frDotSlow c6 z a6 ::
    frDotSlow c7 z a7 :: tail

private theorem mkStrictFrM8N_eq (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (v0 v1 v2 v3 v4 v5 v6 v7 : Int) :
    mkStrictFrM8N z c0 c1 c2 c3 c4 c5 c6 c7 v0 v1 v2 v3 v4 v5 v6 v7 =
      FrM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 v0 v1 v2 v3 v4 v5 v6 v7 := by
  unfold mkStrictFrM8N
  simp only [strictInt_eq_fr]

private theorem frM8NStep1Raw_eval (tail : List Int) (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (a0 a1 a2 a3 a4 a5 a6 a7 : Int)
    (k : FrM8NCont)
    (hk : ∀ z' c0' c1' c2' c3' c4' c5' c6' c7' a0' a1' a2' a3' a4' a5' a6' a7',
      frM8NEval tail (k z' c0' c1' c2' c3' c4' c5' c6' c7' a0' a1' a2' a3' a4' a5' a6' a7') =
        frM8NEval tail (FrM8N.mk z' c0' c1' c2' c3' c4' c5' c6' c7' a0' a1' a2' a3' a4' a5' a6' a7')) :
    frM8NEval tail (frM8NStep1Raw z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 k) =
      frM8NEval tail (FrM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7) := by
  cases z with
  | nil => unfold frM8NStep1Raw frM8NStep1Body; dsimp only; rw [mkStrictFrM8N_eq]
  | cons zv zn =>
    cases c0 with | nil => unfold frM8NStep1Raw frM8NStep1Body; dsimp only; rw [mkStrictFrM8N_eq] | cons q0 c0n =>
    cases c1 with | nil => unfold frM8NStep1Raw frM8NStep1Body; dsimp only; rw [mkStrictFrM8N_eq] | cons q1 c1n =>
    cases c2 with | nil => unfold frM8NStep1Raw frM8NStep1Body; dsimp only; rw [mkStrictFrM8N_eq] | cons q2 c2n =>
    cases c3 with | nil => unfold frM8NStep1Raw frM8NStep1Body; dsimp only; rw [mkStrictFrM8N_eq] | cons q3 c3n =>
    cases c4 with | nil => unfold frM8NStep1Raw frM8NStep1Body; dsimp only; rw [mkStrictFrM8N_eq] | cons q4 c4n =>
    cases c5 with | nil => unfold frM8NStep1Raw frM8NStep1Body; dsimp only; rw [mkStrictFrM8N_eq] | cons q5 c5n =>
    cases c6 with | nil => unfold frM8NStep1Raw frM8NStep1Body; dsimp only; rw [mkStrictFrM8N_eq] | cons q6 c6n =>
    cases c7 with | nil => unfold frM8NStep1Raw frM8NStep1Body; dsimp only; rw [mkStrictFrM8N_eq] | cons q7 c7n =>
    unfold frM8NStep1Raw frM8NStep1Body
    dsimp only
    rw [hk]
    simp only [intAddFr_eq, intMulFr_eq]
    rfl

private theorem frM8NStep2Raw_eval (tail : List Int) (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (a0 a1 a2 a3 a4 a5 a6 a7 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Int → Int → Int → Int → Int → Int → Int → Int → FrM8N)
    (hk : ∀ z' c0' c1' c2' c3' c4' c5' c6' c7' a0' a1' a2' a3' a4' a5' a6' a7',
      frM8NEval tail (k z' c0' c1' c2' c3' c4' c5' c6' c7' a0' a1' a2' a3' a4' a5' a6' a7') =
        frM8NEval tail (FrM8N.mk z' c0' c1' c2' c3' c4' c5' c6' c7' a0' a1' a2' a3' a4' a5' a6' a7')) :
    frM8NEval tail (frM8NStep2Raw z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 k) =
      frM8NEval tail (FrM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7) :=
  frM8NStep1Raw_eval tail z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 _
    fun z' c0' c1' c2' c3' c4' c5' c6' c7' a0' a1' a2' a3' a4' a5' a6' a7' =>
      frM8NStep1Raw_eval tail z' c0' c1' c2' c3' c4' c5' c6' c7'
        a0' a1' a2' a3' a4' a5' a6' a7' k hk

private theorem frM8NStep4Raw_eval (tail : List Int) (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (a0 a1 a2 a3 a4 a5 a6 a7 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Int → Int → Int → Int → Int → Int → Int → Int → FrM8N)
    (hk : ∀ z' c0' c1' c2' c3' c4' c5' c6' c7' a0' a1' a2' a3' a4' a5' a6' a7',
      frM8NEval tail (k z' c0' c1' c2' c3' c4' c5' c6' c7' a0' a1' a2' a3' a4' a5' a6' a7') =
        frM8NEval tail (FrM8N.mk z' c0' c1' c2' c3' c4' c5' c6' c7' a0' a1' a2' a3' a4' a5' a6' a7')) :
    frM8NEval tail (frM8NStep4Raw z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 k) =
      frM8NEval tail (FrM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7) :=
  frM8NStep2Raw_eval tail z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 _
    fun z' c0' c1' c2' c3' c4' c5' c6' c7' a0' a1' a2' a3' a4' a5' a6' a7' =>
      frM8NStep2Raw_eval tail z' c0' c1' c2' c3' c4' c5' c6' c7'
        a0' a1' a2' a3' a4' a5' a6' a7' k hk

private theorem frM8NStep8Raw_eval (tail : List Int) (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (a0 a1 a2 a3 a4 a5 a6 a7 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int →
         Int → Int → Int → Int → Int → Int → Int → Int → FrM8N)
    (hk : ∀ z' c0' c1' c2' c3' c4' c5' c6' c7' a0' a1' a2' a3' a4' a5' a6' a7',
      frM8NEval tail (k z' c0' c1' c2' c3' c4' c5' c6' c7' a0' a1' a2' a3' a4' a5' a6' a7') =
        frM8NEval tail (FrM8N.mk z' c0' c1' c2' c3' c4' c5' c6' c7' a0' a1' a2' a3' a4' a5' a6' a7')) :
    frM8NEval tail (frM8NStep8Raw z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 k) =
      frM8NEval tail (FrM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7) :=
  frM8NStep4Raw_eval tail z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 _
    fun z' c0' c1' c2' c3' c4' c5' c6' c7' a0' a1' a2' a3' a4' a5' a6' a7' =>
      frM8NStep4Raw_eval tail z' c0' c1' c2' c3' c4' c5' c6' c7'
        a0' a1' a2' a3' a4' a5' a6' a7' k hk

private theorem frM8NStep16_eval (tail : List Int) (st : FrM8N) :
    frM8NEval tail (frM8NStep16 st) = frM8NEval tail st := by
  cases st with
  | mk z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 =>
    exact frM8NStep8Raw_eval tail z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 _
      fun z' c0' c1' c2' c3' c4' c5' c6' c7' a0' a1' a2' a3' a4' a5' a6' a7' =>
        frM8NStep8Raw_eval tail z' c0' c1' c2' c3' c4' c5' c6' c7'
          a0' a1' a2' a3' a4' a5' a6' a7' mkStrictFrM8N
          fun z'' c0'' c1'' c2'' c3'' c4'' c5'' c6'' c7''
              a0'' a1'' a2'' a3'' a4'' a5'' a6'' a7'' => by
            rw [mkStrictFrM8N_eq]

private theorem chainFrM8N_eval (tail : List Int) (f g : FrM8N → FrM8N)
    (hf : ∀ s, frM8NEval tail (f s) = frM8NEval tail s)
    (hg : ∀ s, frM8NEval tail (g s) = frM8NEval tail s)
    (st : FrM8N) :
    frM8NEval tail (chainFrM8N f g st) = frM8NEval tail st := by
  cases st with
  | mk z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 =>
    cases z with
    | nil => rfl
    | cons zv zn =>
      unfold chainFrM8N; dsimp only
      have hf1 := hf (FrM8N.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7)
      cases hfm : f (FrM8N.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7) with
      | mk zm d0 d1 d2 d3 d4 d5 d6 d7 b0 b1 b2 b3 b4 b5 b6 b7 =>
        rw [hfm] at hf1
        dsimp only at hf1 ⊢
        cases zm with
        | nil => exact hf1
        | cons zv2 zmn =>
          dsimp only
          cases d0 with
          | nil => exact hf1
          | cons x0 d0n =>
            dsimp only
            exact Eq.trans
              (hg (FrM8N.mk (zv2 :: zmn) (x0 :: d0n) d1 d2 d3 d4 d5 d6 d7 b0 b1 b2 b3 b4 b5 b6 b7))
              hf1

private theorem evalFr8Cols_eq (z c0 c1 c2 c3 c4 c5 c6 c7 tail : List Int) :
    evalFr8Cols z c0 c1 c2 c3 c4 c5 c6 c7 tail =
      frDotSlow c0 z 0 :: frDotSlow c1 z 0 :: frDotSlow c2 z 0 :: frDotSlow c3 z 0 ::
      frDotSlow c4 z 0 :: frDotSlow c5 z 0 :: frDotSlow c6 z 0 :: frDotSlow c7 z 0 :: tail := by
  have h16 := frM8NStep16_eval tail
  have h32 := chainFrM8N_eval tail frM8NStep16 frM8NStep16 h16 h16
  have h64 := chainFrM8N_eval tail frM8NRun32 frM8NRun32 h32 h32
  have h128 := chainFrM8N_eval tail frM8NRun64 frM8NRun64 h64 h64
  have h256 := chainFrM8N_eval tail frM8NRun128 frM8NRun128 h128 h128
  have h512 := chainFrM8N_eval tail frM8NRun256 frM8NRun256 h256 h256
  have h1024 := chainFrM8N_eval tail frM8NRun512 frM8NRun512 h512 h512
  have h2048 := chainFrM8N_eval tail frM8NRun1024 frM8NRun1024 h1024 h1024
  have h4096 := chainFrM8N_eval tail frM8NRun2048 frM8NRun2048 h2048 h2048
  have h8192 := chainFrM8N_eval tail frM8NRun4096 frM8NRun4096 h4096 h4096
  have h16384 := chainFrM8N_eval tail frM8NRun8192 frM8NRun8192 h8192 h8192
  have hRun := h16384 (FrM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0)
  change
    frM8NEval tail
      (frM8NRun16384 (FrM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0)) =
      frM8NEval tail (FrM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0) at hRun
  unfold evalFr8Cols
  cases hr : frM8NRun16384 (FrM8N.mk z c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0) with
  | mk zRem d0 d1 d2 d3 d4 d5 d6 d7 a0 a1 a2 a3 a4 a5 a6 a7 =>
    rw [hr] at hRun
    dsimp only [frM8NEval] at hRun ⊢
    exact hRun

private theorem frRemProj_eq_slow (z : List Int) (cols : List (List Int)) :
    frRemProj z cols = frSlowProj z cols := by
  induction cols with
  | nil => rfl
  | cons c cs ih =>
    unfold frRemProj frSlowProj
    rw [fastFrontierDot16384_eq_slow, ih]

private theorem frProjColsBlock8_eq (z : List Int) (cols : List (List Int))
    (cont : List (List Int) → List Int)
    (hCont : ∀ r, cont r = frSlowProj z r) :
    frProjColsBlock8 z cols cont = frSlowProj z cols := by
  unfold frProjColsBlock8
  cases cols with | nil => rfl | cons c0 r1 =>
  cases r1 with | nil => exact frRemProj_eq_slow z [c0] | cons c1 r2 =>
  cases r2 with | nil => exact frRemProj_eq_slow z [c0, c1] | cons c2 r3 =>
  cases r3 with | nil => exact frRemProj_eq_slow z [c0, c1, c2] | cons c3 r4 =>
  cases r4 with | nil => exact frRemProj_eq_slow z [c0, c1, c2, c3] | cons c4 r5 =>
  cases r5 with | nil => exact frRemProj_eq_slow z [c0, c1, c2, c3, c4] | cons c5 r6 =>
  cases r6 with | nil => exact frRemProj_eq_slow z [c0, c1, c2, c3, c4, c5] | cons c6 r7 =>
  cases r7 with | nil => exact frRemProj_eq_slow z [c0, c1, c2, c3, c4, c5, c6] | cons c7 r8 =>
  dsimp only
  rw [evalFr8Cols_eq, hCont r8]
  rfl

private theorem fastFrontierColProj16384_eq_slow (cols : List (List Int)) (z : List Int) :
    fastFrontierColProj16384 cols z = frSlowProj z cols := by
  unfold fastFrontierColProj16384
  rw [forceShortVec_eq]
  apply frProjColsBlock8_eq; intro r8
  apply frProjColsBlock8_eq; intro r16
  apply frProjColsBlock8_eq; intro r24
  apply frProjColsBlock8_eq; intro r32
  apply frProjColsBlock8_eq; intro r40
  apply frProjColsBlock8_eq; intro r48
  apply frProjColsBlock8_eq; intro r56
  apply frProjColsBlock8_eq; intro r64
  exact frRemProj_eq_slow z r64

private def frM8P2Eval (tailA tailB : List Int) (st : FrM8P2) : List Int × List Int :=
  FrM8P2.casesOn st fun zA zB c0 c1 c2 c3 c4 c5 c6 c7
      a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 =>
    (frDotSlow c0 zA a0 ::
     frDotSlow c1 zA a1 ::
     frDotSlow c2 zA a2 ::
     frDotSlow c3 zA a3 ::
     frDotSlow c4 zA a4 ::
     frDotSlow c5 zA a5 ::
     frDotSlow c6 zA a6 ::
     frDotSlow c7 zA a7 :: tailA,
     frDotSlow c0 zB b0 ::
     frDotSlow c1 zB b1 ::
     frDotSlow c2 zB b2 ::
     frDotSlow c3 zB b3 ::
     frDotSlow c4 zB b4 ::
     frDotSlow c5 zB b5 ::
     frDotSlow c6 zB b6 ::
     frDotSlow c7 zB b7 :: tailB)

private theorem mkStrictFrM8P2_eq (zA zB c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (vA0 vA1 vA2 vA3 vA4 vA5 vA6 vA7 vB0 vB1 vB2 vB3 vB4 vB5 vB6 vB7 : Int) :
    mkStrictFrM8P2 zA zB c0 c1 c2 c3 c4 c5 c6 c7
        vA0 vA1 vA2 vA3 vA4 vA5 vA6 vA7 vB0 vB1 vB2 vB3 vB4 vB5 vB6 vB7 =
      FrM8P2.mk zA zB c0 c1 c2 c3 c4 c5 c6 c7
        vA0 vA1 vA2 vA3 vA4 vA5 vA6 vA7 vB0 vB1 vB2 vB3 vB4 vB5 vB6 vB7 := by
  unfold mkStrictFrM8P2
  simp only [strictInt_eq_fr]

private theorem frM8P2Step1Raw_eval (tailA tailB : List Int)
    (zA zB c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 : Int)
    (k : FrM8P2Cont)
    (hk : ∀ zA' zB' c0' c1' c2' c3' c4' c5' c6' c7'
            a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7',
      frM8P2Eval tailA tailB
        (k zA' zB' c0' c1' c2' c3' c4' c5' c6' c7'
          a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7') =
      frM8P2Eval tailA tailB
        (FrM8P2.mk zA' zB' c0' c1' c2' c3' c4' c5' c6' c7'
          a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7')) :
    frM8P2Eval tailA tailB
        (frM8P2Step1Raw zA zB c0 c1 c2 c3 c4 c5 c6 c7
          a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 k) =
      frM8P2Eval tailA tailB
        (FrM8P2.mk zA zB c0 c1 c2 c3 c4 c5 c6 c7
          a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7) := by
  cases zA with | nil => unfold frM8P2Step1Raw frM8P2Step1Body; dsimp only; rw [mkStrictFrM8P2_eq] | cons za zAn =>
  cases zB with | nil => unfold frM8P2Step1Raw frM8P2Step1Body; dsimp only; rw [mkStrictFrM8P2_eq] | cons zb zBn =>
  cases c0 with | nil => unfold frM8P2Step1Raw frM8P2Step1Body; dsimp only; rw [mkStrictFrM8P2_eq] | cons q0 c0n =>
  cases c1 with | nil => unfold frM8P2Step1Raw frM8P2Step1Body; dsimp only; rw [mkStrictFrM8P2_eq] | cons q1 c1n =>
  cases c2 with | nil => unfold frM8P2Step1Raw frM8P2Step1Body; dsimp only; rw [mkStrictFrM8P2_eq] | cons q2 c2n =>
  cases c3 with | nil => unfold frM8P2Step1Raw frM8P2Step1Body; dsimp only; rw [mkStrictFrM8P2_eq] | cons q3 c3n =>
  cases c4 with | nil => unfold frM8P2Step1Raw frM8P2Step1Body; dsimp only; rw [mkStrictFrM8P2_eq] | cons q4 c4n =>
  cases c5 with | nil => unfold frM8P2Step1Raw frM8P2Step1Body; dsimp only; rw [mkStrictFrM8P2_eq] | cons q5 c5n =>
  cases c6 with | nil => unfold frM8P2Step1Raw frM8P2Step1Body; dsimp only; rw [mkStrictFrM8P2_eq] | cons q6 c6n =>
  cases c7 with | nil => unfold frM8P2Step1Raw frM8P2Step1Body; dsimp only; rw [mkStrictFrM8P2_eq] | cons q7 c7n =>
  unfold frM8P2Step1Raw frM8P2Step1Body
  dsimp only
  rw [hk]
  simp only [intAddFr_eq, intMulFr_eq]
  rfl

private theorem frM8P2Step2Raw_eval (tailA tailB : List Int)
    (zA zB c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 : Int)
    (k : FrM8P2Cont)
    (hk : ∀ zA' zB' c0' c1' c2' c3' c4' c5' c6' c7'
            a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7',
      frM8P2Eval tailA tailB
        (k zA' zB' c0' c1' c2' c3' c4' c5' c6' c7'
          a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7') =
      frM8P2Eval tailA tailB
        (FrM8P2.mk zA' zB' c0' c1' c2' c3' c4' c5' c6' c7'
          a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7')) :
    frM8P2Eval tailA tailB
        (frM8P2Step2Raw zA zB c0 c1 c2 c3 c4 c5 c6 c7
          a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 k) =
      frM8P2Eval tailA tailB
        (FrM8P2.mk zA zB c0 c1 c2 c3 c4 c5 c6 c7
          a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7) :=
  frM8P2Step1Raw_eval tailA tailB zA zB c0 c1 c2 c3 c4 c5 c6 c7
    a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 _
    fun zA' zB' c0' c1' c2' c3' c4' c5' c6' c7'
        a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7' =>
      frM8P2Step1Raw_eval tailA tailB zA' zB' c0' c1' c2' c3' c4' c5' c6' c7'
        a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7' k hk

private theorem frM8P2Step4Raw_eval (tailA tailB : List Int)
    (zA zB c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 : Int)
    (k : FrM8P2Cont)
    (hk : ∀ zA' zB' c0' c1' c2' c3' c4' c5' c6' c7'
            a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7',
      frM8P2Eval tailA tailB
        (k zA' zB' c0' c1' c2' c3' c4' c5' c6' c7'
          a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7') =
      frM8P2Eval tailA tailB
        (FrM8P2.mk zA' zB' c0' c1' c2' c3' c4' c5' c6' c7'
          a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7')) :
    frM8P2Eval tailA tailB
        (frM8P2Step4Raw zA zB c0 c1 c2 c3 c4 c5 c6 c7
          a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 k) =
      frM8P2Eval tailA tailB
        (FrM8P2.mk zA zB c0 c1 c2 c3 c4 c5 c6 c7
          a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7) :=
  frM8P2Step2Raw_eval tailA tailB zA zB c0 c1 c2 c3 c4 c5 c6 c7
    a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 _
    fun zA' zB' c0' c1' c2' c3' c4' c5' c6' c7'
        a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7' =>
      frM8P2Step2Raw_eval tailA tailB zA' zB' c0' c1' c2' c3' c4' c5' c6' c7'
        a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7' k hk

private theorem frM8P2Step8Raw_eval (tailA tailB : List Int)
    (zA zB c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 : Int)
    (k : FrM8P2Cont)
    (hk : ∀ zA' zB' c0' c1' c2' c3' c4' c5' c6' c7'
            a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7',
      frM8P2Eval tailA tailB
        (k zA' zB' c0' c1' c2' c3' c4' c5' c6' c7'
          a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7') =
      frM8P2Eval tailA tailB
        (FrM8P2.mk zA' zB' c0' c1' c2' c3' c4' c5' c6' c7'
          a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7')) :
    frM8P2Eval tailA tailB
        (frM8P2Step8Raw zA zB c0 c1 c2 c3 c4 c5 c6 c7
          a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 k) =
      frM8P2Eval tailA tailB
        (FrM8P2.mk zA zB c0 c1 c2 c3 c4 c5 c6 c7
          a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7) :=
  frM8P2Step4Raw_eval tailA tailB zA zB c0 c1 c2 c3 c4 c5 c6 c7
    a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 _
    fun zA' zB' c0' c1' c2' c3' c4' c5' c6' c7'
        a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7' =>
      frM8P2Step4Raw_eval tailA tailB zA' zB' c0' c1' c2' c3' c4' c5' c6' c7'
        a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7' k hk

private theorem frM8P2Step16_eval (tailA tailB : List Int) (st : FrM8P2) :
    frM8P2Eval tailA tailB (frM8P2Step16 st) = frM8P2Eval tailA tailB st := by
  cases st with
  | mk zA zB c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 =>
    exact frM8P2Step8Raw_eval tailA tailB zA zB c0 c1 c2 c3 c4 c5 c6 c7
      a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 _
      fun zA' zB' c0' c1' c2' c3' c4' c5' c6' c7'
          a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7' =>
        frM8P2Step8Raw_eval tailA tailB zA' zB' c0' c1' c2' c3' c4' c5' c6' c7'
          a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7' mkStrictFrM8P2
          fun zA'' zB'' c0'' c1'' c2'' c3'' c4'' c5'' c6'' c7''
              a0'' a1'' a2'' a3'' a4'' a5'' a6'' a7'' b0'' b1'' b2'' b3'' b4'' b5'' b6'' b7'' => by
            rw [mkStrictFrM8P2_eq]

private theorem chainFrM8P2_eval (tailA tailB : List Int) (f g : FrM8P2 → FrM8P2)
    (hf : ∀ s, frM8P2Eval tailA tailB (f s) = frM8P2Eval tailA tailB s)
    (hg : ∀ s, frM8P2Eval tailA tailB (g s) = frM8P2Eval tailA tailB s)
    (st : FrM8P2) :
    frM8P2Eval tailA tailB (chainFrM8P2 f g st) = frM8P2Eval tailA tailB st := by
  cases st with
  | mk zA zB c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 =>
    cases zA with
    | nil => rfl
    | cons za zAn =>
      cases zB with
      | nil => rfl
      | cons zb zBn =>
        unfold chainFrM8P2; dsimp only
        have hf1 := hf (FrM8P2.mk (za :: zAn) (zb :: zBn) c0 c1 c2 c3 c4 c5 c6 c7
          a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7)
        cases hfm : f (FrM8P2.mk (za :: zAn) (zb :: zBn) c0 c1 c2 c3 c4 c5 c6 c7
            a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7) with
        | mk zmA zmB d0 d1 d2 d3 d4 d5 d6 d7
            a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7' =>
          rw [hfm] at hf1
          dsimp only at hf1 ⊢
          cases zmA with
          | nil => exact hf1
          | cons za2 zmAn =>
            dsimp only
            cases zmB with
            | nil => exact hf1
            | cons zb2 zmBn =>
              dsimp only
              cases d0 with
              | nil => exact hf1
              | cons q0 d0n =>
                dsimp only
                exact Eq.trans
                  (hg (FrM8P2.mk (za2 :: zmAn) (zb2 :: zmBn) (q0 :: d0n) d1 d2 d3 d4 d5 d6 d7
                        a0' a1' a2' a3' a4' a5' a6' a7' b0' b1' b2' b3' b4' b5' b6' b7'))
                  hf1

private theorem evalFr8ColsPair_eq (zA zB c0 c1 c2 c3 c4 c5 c6 c7 : List Int)
    (tailPair : List Int × List Int) :
    evalFr8ColsPair zA zB c0 c1 c2 c3 c4 c5 c6 c7 tailPair =
      (frDotSlow c0 zA 0 :: frDotSlow c1 zA 0 :: frDotSlow c2 zA 0 :: frDotSlow c3 zA 0 ::
       frDotSlow c4 zA 0 :: frDotSlow c5 zA 0 :: frDotSlow c6 zA 0 :: frDotSlow c7 zA 0 :: tailPair.1,
       frDotSlow c0 zB 0 :: frDotSlow c1 zB 0 :: frDotSlow c2 zB 0 :: frDotSlow c3 zB 0 ::
       frDotSlow c4 zB 0 :: frDotSlow c5 zB 0 :: frDotSlow c6 zB 0 :: frDotSlow c7 zB 0 :: tailPair.2) := by
  cases tailPair with
  | mk tailA tailB =>
    have h16 := frM8P2Step16_eval tailA tailB
    have h32 := chainFrM8P2_eval tailA tailB frM8P2Step16 frM8P2Step16 h16 h16
    have h64 := chainFrM8P2_eval tailA tailB frM8P2Run32 frM8P2Run32 h32 h32
    have h128 := chainFrM8P2_eval tailA tailB frM8P2Run64 frM8P2Run64 h64 h64
    have h256 := chainFrM8P2_eval tailA tailB frM8P2Run128 frM8P2Run128 h128 h128
    have h512 := chainFrM8P2_eval tailA tailB frM8P2Run256 frM8P2Run256 h256 h256
    have h1024 := chainFrM8P2_eval tailA tailB frM8P2Run512 frM8P2Run512 h512 h512
    have h2048 := chainFrM8P2_eval tailA tailB frM8P2Run1024 frM8P2Run1024 h1024 h1024
    have h4096 := chainFrM8P2_eval tailA tailB frM8P2Run2048 frM8P2Run2048 h2048 h2048
    have h8192 := chainFrM8P2_eval tailA tailB frM8P2Run4096 frM8P2Run4096 h4096 h4096
    have h16384 := chainFrM8P2_eval tailA tailB frM8P2Run8192 frM8P2Run8192 h8192 h8192
    have hRun := h16384
      (FrM8P2.mk zA zB c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0)
    change
      frM8P2Eval tailA tailB
        (frM8P2Run16384
          (FrM8P2.mk zA zB c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0)) =
      frM8P2Eval tailA tailB
        (FrM8P2.mk zA zB c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0) at hRun
    unfold evalFr8ColsPair
    cases hr : frM8P2Run16384
        (FrM8P2.mk zA zB c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0) with
    | mk zARem zBRem d0 d1 d2 d3 d4 d5 d6 d7
        a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 =>
      rw [hr] at hRun
      dsimp only [frM8P2Eval] at hRun ⊢
      exact hRun

private theorem frProjColsPairBlock8_eq (zA zB : List Int) (cols : List (List Int))
    (cont : List (List Int) → List Int × List Int)
    (hCont : ∀ r, cont r = (frSlowProj zA r, frSlowProj zB r)) :
    frProjColsPairBlock8 zA zB cols cont = (frSlowProj zA cols, frSlowProj zB cols) := by
  unfold frProjColsPairBlock8
  dsimp only
  cases cols with | nil => rfl | cons c0 r1 =>
  cases r1 with | nil => rw [frRemProj_eq_slow zA, frRemProj_eq_slow zB] | cons c1 r2 =>
  cases r2 with | nil => rw [frRemProj_eq_slow zA, frRemProj_eq_slow zB] | cons c2 r3 =>
  cases r3 with | nil => rw [frRemProj_eq_slow zA, frRemProj_eq_slow zB] | cons c3 r4 =>
  cases r4 with | nil => rw [frRemProj_eq_slow zA, frRemProj_eq_slow zB] | cons c4 r5 =>
  cases r5 with | nil => rw [frRemProj_eq_slow zA, frRemProj_eq_slow zB] | cons c5 r6 =>
  cases r6 with | nil => rw [frRemProj_eq_slow zA, frRemProj_eq_slow zB] | cons c6 r7 =>
  cases r7 with | nil => rw [frRemProj_eq_slow zA, frRemProj_eq_slow zB] | cons c7 r8 =>
  dsimp only
  rw [evalFr8ColsPair_eq, hCont r8]
  rfl

private theorem frColProjPair16384_eq (cols : List (List Int)) (zA zB : List Int) :
    frColProjPair16384 cols zA zB =
      (fastFrontierColProj16384 cols zA, fastFrontierColProj16384 cols zB) := by
  have hRaw :
      (frProjColsPairBlock8 zA zB cols fun r8 =>
       frProjColsPairBlock8 zA zB r8 fun r16 =>
       frProjColsPairBlock8 zA zB r16 fun r24 =>
       frProjColsPairBlock8 zA zB r24 fun r32 =>
       frProjColsPairBlock8 zA zB r32 fun r40 =>
       frProjColsPairBlock8 zA zB r40 fun r48 =>
       frProjColsPairBlock8 zA zB r48 fun r56 =>
       frProjColsPairBlock8 zA zB r56 fun r64 =>
         (frRemProj zA r64, frRemProj zB r64)) =
      (frSlowProj zA cols, frSlowProj zB cols) := by
    apply frProjColsPairBlock8_eq; intro r8
    apply frProjColsPairBlock8_eq; intro r16
    apply frProjColsPairBlock8_eq; intro r24
    apply frProjColsPairBlock8_eq; intro r32
    apply frProjColsPairBlock8_eq; intro r40
    apply frProjColsPairBlock8_eq; intro r48
    apply frProjColsPairBlock8_eq; intro r56
    apply frProjColsPairBlock8_eq; intro r64
    rw [frRemProj_eq_slow zA, frRemProj_eq_slow zB]
  unfold frColProjPair16384
  rw [hRaw]
  dsimp only
  rw [forceShortVec_eq, forceShortVec_eq,
      fastFrontierColProj16384_eq_slow, fastFrontierColProj16384_eq_slow]

private theorem frSlowProj_length (z : List Int) (cols : List (List Int)) :
    (frSlowProj z cols).length = cols.length := by
  induction cols with
  | nil => rfl
  | cons _ cs ih =>
    unfold frSlowProj
    exact congrArg Nat.succ ih

/-- Exact output length of `fastFrontierColProj16384 cols z`. -/
theorem fastFrontierColProj16384_length (cols : List (List Int)) (z : List Int) :
    (fastFrontierColProj16384 cols z).length = cols.length := by
  rw [fastFrontierColProj16384_eq_slow, frSlowProj_length]

private theorem frSlowProj_eq_matVec_transpose {d k : Nat}
    (cols : List (List Int)) (z : List Int)
    (hColsLen : cols.length = k)
    (hColD : ∀ col ∈ cols, col.length = d)
    (hz : z.length = d) :
    vecOfList k (frSlowProj z cols) =
      matVec (transpose (matOfCols d k cols)) (vecOfList d z) := by
  induction k generalizing cols with
  | zero =>
    funext i
    exact absurd i.isLt (Nat.not_lt_zero i.val)
  | succ n ih =>
    cases cols with
    | nil => nomatch hColsLen
    | cons c cs =>
      have hc : c.length = d := hColD c (List.Mem.head cs)
      have hTail :=
        ih cs (Nat.succ.inj hColsLen) (fun c' hc' => hColD c' (List.Mem.tail c hc'))
      funext ⟨idx, isLt⟩
      cases idx with
      | zero =>
        change frDotSlow c z 0 = dot (vecOfList d c) (vecOfList d z)
        exact frDotSlow_eq_dot c z hc hz
      | succ j =>
        exact congrFun hTail ⟨j, Nat.lt_of_succ_lt_succ isLt⟩

private theorem eq_of_vecOfList_eq_fr {k : Nat} (xs ys : List Int)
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
          funext ⟨i, hi⟩
          exact congrFun h ⟨i + 1, Nat.succ_lt_succ hi⟩
        rw [h0, ih xs' ys' (Nat.succ.inj hx) (Nat.succ.inj hy) hTail]

/-- Exact list equality between `fastFrontierColProj16384` and `colMatTransposeVec`. -/
theorem fastFrontierColProj16384_eq_colMatTransposeVec {d : Nat}
    (cols : List (List Int)) (z : List Int)
    (hColD : ∀ col ∈ cols, col.length = d)
    (hz : z.length = d) :
    fastFrontierColProj16384 cols z = colMatTransposeVec cols z := by
  apply eq_of_vecOfList_eq_fr
    (fastFrontierColProj16384 cols z)
    (colMatTransposeVec cols z)
    (fastFrontierColProj16384_length cols z)
    (colMatTransposeVec_length cols z)
  rw [fastFrontierColProj16384_eq_slow,
      frSlowProj_eq_matVec_transpose cols z rfl hColD hz,
      colMatTransposeVec_eq_matVec_transpose cols z rfl hColD hz]

/-- Exact projection reflection between `fastFrontierColProj16384` and `matVec (transpose ...)`. -/
theorem fastFrontierColProj16384_eq {d k : Nat}
    (cols : List (List Int)) (z : List Int)
    (hColsLen : cols.length = k)
    (hColD : ∀ col ∈ cols, col.length = d)
    (hz : z.length = d) :
    vecOfList k (fastFrontierColProj16384 cols z) =
      matVec (transpose (matOfCols d k cols)) (vecOfList d z) := by
  rw [fastFrontierColProj16384_eq_slow]
  exact frSlowProj_eq_matVec_transpose cols z hColsLen hColD hz

/-! ### 4.3 `FrNN8` & `FrNullGen` (`fastFrontierNullResidualSq16384`) Equivalence Proofs -/

private theorem forceColsSpine_eq (cols : List (List Int)) :
    forceColsSpine cols = cols := by
  induction cols with
  | nil => rfl
  | cons c cs ih =>
    unfold forceColsSpine
    cases c with
    | nil => dsimp only; rw [ih]
    | cons h t => dsimp only; rw [ih]

private def frNullGenEval (s2 : Int) (u : List Int) (st : FrNullGen) : Int :=
  FrNullGen.casesOn st fun z cols acc =>
    frNullSlowGen s2 z cols u acc

private theorem mkStrictFrNullGen_eq (z : List Int) (cols : List (List Int)) (v : Int) :
    mkStrictFrNullGen z cols v = FrNullGen.mk z cols v := by
  unfold mkStrictFrNullGen
  rw [forceColsSpine_eq, strictInt_eq_fr]

private theorem frNullGenStep1Raw_eval (s2 : Int) (u : List Int)
    (z : List Int) (cols : List (List Int)) (acc : Int)
    (k : List Int → List (List Int) → Int → FrNullGen)
    (hk : ∀ z' cols' acc',
      frNullGenEval s2 u (k z' cols' acc') = frNullGenEval s2 u (FrNullGen.mk z' cols' acc')) :
    frNullGenEval s2 u (frNullGenStep1Raw s2 u z cols acc k) =
      frNullGenEval s2 u (FrNullGen.mk z cols acc) := by
  cases z with
  | nil => unfold frNullGenStep1Raw; dsimp only; rw [mkStrictFrNullGen_eq]
  | cons zv zn =>
    unfold frNullGenStep1Raw; dsimp only
    rw [hk, intAddFr_eq, sqIntFr_eq, intSubFr_eq, intMulFr_eq]
    rfl

private theorem frNullGenStep2Raw_eval (s2 : Int) (u : List Int)
    (z : List Int) (cols : List (List Int)) (acc : Int)
    (k : List Int → List (List Int) → Int → FrNullGen)
    (hk : ∀ z' cols' acc',
      frNullGenEval s2 u (k z' cols' acc') = frNullGenEval s2 u (FrNullGen.mk z' cols' acc')) :
    frNullGenEval s2 u (frNullGenStep2Raw s2 u z cols acc k) =
      frNullGenEval s2 u (FrNullGen.mk z cols acc) :=
  frNullGenStep1Raw_eval s2 u z cols acc _ fun z1 cols1 acc1 =>
    frNullGenStep1Raw_eval s2 u z1 cols1 acc1 k hk

private theorem frNullGenStep4Raw_eval (s2 : Int) (u : List Int)
    (z : List Int) (cols : List (List Int)) (acc : Int)
    (k : List Int → List (List Int) → Int → FrNullGen)
    (hk : ∀ z' cols' acc',
      frNullGenEval s2 u (k z' cols' acc') = frNullGenEval s2 u (FrNullGen.mk z' cols' acc')) :
    frNullGenEval s2 u (frNullGenStep4Raw s2 u z cols acc k) =
      frNullGenEval s2 u (FrNullGen.mk z cols acc) :=
  frNullGenStep2Raw_eval s2 u z cols acc _ fun z1 cols1 acc1 =>
    frNullGenStep2Raw_eval s2 u z1 cols1 acc1 k hk

private theorem frNullGenStep8_eval (s2 : Int) (u : List Int) (st : FrNullGen) :
    frNullGenEval s2 u (frNullGenStep8 s2 u st) = frNullGenEval s2 u st := by
  cases st with
  | mk z cols acc =>
    exact frNullGenStep4Raw_eval s2 u z cols acc _ fun z1 cols1 acc1 =>
      frNullGenStep4Raw_eval s2 u z1 cols1 acc1 mkStrictFrNullGen fun z2 cols2 acc2 => by
        rw [mkStrictFrNullGen_eq]

private theorem chainFrNullGen_eval (s2 : Int) (u : List Int)
    (f g : FrNullGen → FrNullGen)
    (hf : ∀ s, frNullGenEval s2 u (f s) = frNullGenEval s2 u s)
    (hg : ∀ s, frNullGenEval s2 u (g s) = frNullGenEval s2 u s)
    (st : FrNullGen) :
    frNullGenEval s2 u (chainFrNullGen f g st) = frNullGenEval s2 u st := by
  cases st with
  | mk z cols acc =>
    cases z with
    | nil => rfl
    | cons zv zn =>
      unfold chainFrNullGen; dsimp only
      have hf1 := hf (FrNullGen.mk (zv :: zn) cols acc)
      cases hfm : f (FrNullGen.mk (zv :: zn) cols acc) with
      | mk zm colsm accm =>
        rw [hfm] at hf1
        cases zm with
        | nil => dsimp only; exact hf1
        | cons zv2 zmn =>
          dsimp only
          exact Eq.trans (hg (FrNullGen.mk (zv2 :: zmn) colsm accm)) hf1

private theorem frNullGenEvalFast_eq_slow (s : Int) (cols : List (List Int)) (z u : List Int) :
    frNullGenEvalFast s cols z u = frNullSlowGen (s * s) z cols u 0 := by
  unfold frNullGenEvalFast
  rw [strictInt_eq_fr]
  have hs2 : Int.mul s s = s * s := rfl
  rw [hs2]
  have h8 := frNullGenStep8_eval (s * s) u
  have h16 := chainFrNullGen_eval (s * s) u _ _ h8 h8
  have h32 := chainFrNullGen_eval (s * s) u _ _ h16 h16
  have h64 := chainFrNullGen_eval (s * s) u _ _ h32 h32
  have h128 := chainFrNullGen_eval (s * s) u _ _ h64 h64
  have h256 := chainFrNullGen_eval (s * s) u _ _ h128 h128
  have h512 := chainFrNullGen_eval (s * s) u _ _ h256 h256
  have h1024 := chainFrNullGen_eval (s * s) u _ _ h512 h512
  have h2048 := chainFrNullGen_eval (s * s) u _ _ h1024 h1024
  have h4096 := chainFrNullGen_eval (s * s) u _ _ h2048 h2048
  have h8192 := chainFrNullGen_eval (s * s) u _ _ h4096 h4096
  have h16384 := chainFrNullGen_eval (s * s) u _ _ h8192 h8192
  have hRun := h16384 (FrNullGen.mk z cols 0)
  change frNullGenEval (s * s) u (frNullGenRun16384 (s * s) u (FrNullGen.mk z cols 0)) =
    frNullGenEval (s * s) u (FrNullGen.mk z cols 0) at hRun
  cases hr : frNullGenRun16384 (s * s) u (FrNullGen.mk z cols 0) with
  | mk zRem colsRem acc =>
    rw [hr] at hRun
    dsimp only [frNullGenEval] at hRun ⊢
    exact hRun

private theorem listGetInt_zero_fr (xs : List Int) : listGetInt xs 0 = headIntFr xs := by
  cases xs <;> rfl

private theorem listGetInt_succ_fr (xs : List Int) (m : Nat) :
    listGetInt xs (m + 1) = listGetInt (tailIntFr xs) m := by
  cases xs with
  | nil => rfl
  | cons _ _ => rfl

private theorem listGetRow_frColsTail (cols : List (List Int)) (j : Nat) :
    listGetRow (frColsTail cols) j = tailIntFr (listGetRow cols j) := by
  induction cols generalizing j with
  | nil => rfl
  | cons c cs ih =>
    cases j with
    | zero => rfl
    | succ j' => exact ih j'

private theorem frColsTail_length (cols : List (List Int)) :
    (frColsTail cols).length = cols.length := by
  induction cols with
  | nil => rfl
  | cons _ cs ih => exact congrArg Nat.succ ih

private theorem frColsDotHead_eq_dot {k : Nat}
    (cols : List (List Int)) (u : List Int)
    (hCols : cols.length = k) (hu : u.length = k) :
    frColsDotHead cols u =
      dot (fun j : Fin k => headIntFr (listGetRow cols j.val)) (vecOfList k u) := by
  induction k generalizing cols u with
  | zero =>
    cases cols with
    | nil => rfl
    | cons _ _ => nomatch hCols
  | succ n ih =>
    cases cols with
    | nil => nomatch hCols
    | cons col cols' =>
      cases u with
      | nil => nomatch hu
      | cons c u' =>
        unfold frColsDotHead
        dsimp only
        have hTail := ih cols' u' (Nat.succ.inj hCols) (Nat.succ.inj hu)
        change headIntFr col * c + frColsDotHead cols' u' =
          headIntFr col * c +
            dot (fun j : Fin n => headIntFr (listGetRow cols' j.val)) (vecOfList n u')
        rw [hTail]

private theorem frNullSlowGen_eq_normSq {d k : Nat}
    (s2 : Int) (z : List Int) (cols : List (List Int)) (u : List Int) (acc : Int)
    (hz : z.length = d) (hCols : cols.length = k) (hu : u.length = k) :
    frNullSlowGen s2 z cols u acc =
      acc + normSq
        (vecSub (vecScale s2 (vecOfList d z))
          (matVec (matOfCols d k cols) (vecOfList k u))) := by
  induction d generalizing z cols acc with
  | zero =>
    cases z with
    | nil =>
      change acc = acc + 0
      omega
    | cons _ _ => nomatch hz
  | succ n ih =>
    cases z with
    | nil => nomatch hz
    | cons zv zn =>
      unfold frNullSlowGen
      dsimp only
      have hTailLen : (frColsTail cols).length = k := by
        rw [frColsTail_length]; exact hCols
      rw [ih zn (frColsTail cols) _ (Nat.succ.inj hz) hTailLen]
      have hRow0 :
          matOfCols (n + 1) k cols ⟨0, Nat.zero_lt_succ n⟩ =
            (fun j : Fin k => headIntFr (listGetRow cols j.val)) := by
        funext j
        exact listGetInt_zero_fr (listGetRow cols j.val)
      have hHeadEq :
          frColsDotHead cols u =
            matVec (matOfCols (n + 1) k cols) (vecOfList k u) ⟨0, Nat.zero_lt_succ n⟩ := by
        unfold matVec
        rw [hRow0]
        exact frColsDotHead_eq_dot cols u hCols hu
      have hTailVecEq :
          (fun i : Fin n =>
            vecSub (vecScale s2 (vecOfList (n + 1) (zv :: zn)))
              (matVec (matOfCols (n + 1) k cols) (vecOfList k u))
              ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) =
          vecSub (vecScale s2 (vecOfList n zn))
            (matVec (matOfCols n k (frColsTail cols)) (vecOfList k u)) := by
        funext i
        have hRowSucc :
            matOfCols (n + 1) k cols ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩ =
              matOfCols n k (frColsTail cols) i := by
          funext j
          change listGetInt (listGetRow cols j.val) (i.val + 1) =
            listGetInt (listGetRow (frColsTail cols) j.val) i.val
          rw [listGetRow_frColsTail, listGetInt_succ_fr]
        unfold vecSub vecScale matVec
        rw [hRowSucc]
        rfl
      unfold normSq dot
      simp only [finSum]
      change (acc + (s2 * zv - frColsDotHead cols u) * (s2 * zv - frColsDotHead cols u)) +
          normSq (vecSub (vecScale s2 (vecOfList n zn))
            (matVec (matOfCols n k (frColsTail cols)) (vecOfList k u))) =
        acc +
          ((s2 * zv - matVec (matOfCols (n + 1) k cols) (vecOfList k u) ⟨0, Nat.zero_lt_succ n⟩) *
           (s2 * zv - matVec (matOfCols (n + 1) k cols) (vecOfList k u) ⟨0, Nat.zero_lt_succ n⟩) +
           normSq
             (fun i : Fin n =>
               vecSub (vecScale s2 (vecOfList (n + 1) (zv :: zn)))
                 (matVec (matOfCols (n + 1) k cols) (vecOfList k u))
                 ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩))
      rw [hHeadEq, hTailVecEq]
      omega

private theorem frNullGenEvalFast_eq_nullResidualSq {d2 k : Nat}
    (s : Int) (qCols : List (List Int)) (z2 : List Int)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hz2 : z2.length = d2) :
    frNullGenEvalFast s qCols z2 (colMatTransposeVec qCols z2) =
      NullResidualSq s (matOfCols d2 k qCols) (vecOfList d2 z2) := by
  have huLen : (colMatTransposeVec qCols z2).length = k := by
    rw [colMatTransposeVec_length]; exact hqLen
  rw [frNullGenEvalFast_eq_slow,
      frNullSlowGen_eq_normSq (s * s) z2 qCols (colMatTransposeVec qCols z2) 0 hz2 hqLen huLen,
      Int.zero_add,
      colMatTransposeVec_eq_matVec_transpose qCols z2 hqLen hqD2 hz2]
  rfl

private def frNN8Eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : FrNN8) : Int :=
  FrNN8.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    frNN8SlowTail s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc

private theorem mkStrictFrNN8_eq (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (v : Int) :
    mkStrictFrNN8 z c0 c1 c2 c3 c4 c5 c6 c7 v = FrNN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 v := by
  unfold mkStrictFrNN8
  rw [strictInt_eq_fr]

private theorem frNN8Step1Raw_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Int)
    (k : FrNN8Cont)
    (hk : ∀ z' c0' c1' c2' c3' c4' c5' c6' c7' acc',
      frNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (k z' c0' c1' c2' c3' c4' c5' c6' c7' acc') =
        frNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (FrNN8.mk z' c0' c1' c2' c3' c4' c5' c6' c7' acc')) :
    frNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7
        (frNN8Step1Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc k) =
      frNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (FrNN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 acc) := by
  cases z with
  | nil => unfold frNN8Step1Raw frNN8Step1Body; dsimp only; rw [mkStrictFrNN8_eq]
  | cons zv zn =>
    cases c0 with | nil => unfold frNN8Step1Raw frNN8Step1Body; dsimp only; rw [mkStrictFrNN8_eq] | cons q0 c0n =>
    cases c1 with | nil => unfold frNN8Step1Raw frNN8Step1Body; dsimp only; rw [mkStrictFrNN8_eq] | cons q1 c1n =>
    cases c2 with | nil => unfold frNN8Step1Raw frNN8Step1Body; dsimp only; rw [mkStrictFrNN8_eq] | cons q2 c2n =>
    cases c3 with | nil => unfold frNN8Step1Raw frNN8Step1Body; dsimp only; rw [mkStrictFrNN8_eq] | cons q3 c3n =>
    cases c4 with | nil => unfold frNN8Step1Raw frNN8Step1Body; dsimp only; rw [mkStrictFrNN8_eq] | cons q4 c4n =>
    cases c5 with | nil => unfold frNN8Step1Raw frNN8Step1Body; dsimp only; rw [mkStrictFrNN8_eq] | cons q5 c5n =>
    cases c6 with | nil => unfold frNN8Step1Raw frNN8Step1Body; dsimp only; rw [mkStrictFrNN8_eq] | cons q6 c6n =>
    cases c7 with | nil => unfold frNN8Step1Raw frNN8Step1Body; dsimp only; rw [mkStrictFrNN8_eq] | cons q7 c7n =>
    unfold frNN8Step1Raw frNN8Step1Body
    dsimp only
    rw [hk, intAddFr_eq, sqIntFr_eq, intSubFr_eq]
    simp only [intAddFr_eq, intMulFr_eq]
    rfl

private theorem frNN8Step2Raw_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → FrNN8)
    (hk : ∀ z' c0' c1' c2' c3' c4' c5' c6' c7' acc',
      frNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (k z' c0' c1' c2' c3' c4' c5' c6' c7' acc') =
        frNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (FrNN8.mk z' c0' c1' c2' c3' c4' c5' c6' c7' acc')) :
    frNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7
        (frNN8Step2Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc k) =
      frNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (FrNN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 acc) :=
  frNN8Step1Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc _
    fun z' c0' c1' c2' c3' c4' c5' c6' c7' acc' =>
      frNN8Step1Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 z' c0' c1' c2' c3' c4' c5' c6' c7' acc' k hk

private theorem frNN8Step4Raw_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → FrNN8)
    (hk : ∀ z' c0' c1' c2' c3' c4' c5' c6' c7' acc',
      frNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (k z' c0' c1' c2' c3' c4' c5' c6' c7' acc') =
        frNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (FrNN8.mk z' c0' c1' c2' c3' c4' c5' c6' c7' acc')) :
    frNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7
        (frNN8Step4Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc k) =
      frNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (FrNN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 acc) :=
  frNN8Step2Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc _
    fun z' c0' c1' c2' c3' c4' c5' c6' c7' acc' =>
      frNN8Step2Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 z' c0' c1' c2' c3' c4' c5' c6' c7' acc' k hk

private theorem frNN8Step8Raw_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → FrNN8)
    (hk : ∀ z' c0' c1' c2' c3' c4' c5' c6' c7' acc',
      frNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (k z' c0' c1' c2' c3' c4' c5' c6' c7' acc') =
        frNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (FrNN8.mk z' c0' c1' c2' c3' c4' c5' c6' c7' acc')) :
    frNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7
        (frNN8Step8Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc k) =
      frNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (FrNN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 acc) :=
  frNN8Step4Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc _
    fun z' c0' c1' c2' c3' c4' c5' c6' c7' acc' =>
      frNN8Step4Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 z' c0' c1' c2' c3' c4' c5' c6' c7' acc' k hk

private theorem frNN8Step16_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : FrNN8) :
    frNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7
        (frNN8Step16 s2 u0 u1 u2 u3 u4 u5 u6 u7 st) =
      frNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 st := by
  cases st with
  | mk z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    exact frNN8Step8Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc _
      fun z' c0' c1' c2' c3' c4' c5' c6' c7' acc' =>
        frNN8Step8Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 z' c0' c1' c2' c3' c4' c5' c6' c7' acc' mkStrictFrNN8
          fun z'' c0'' c1'' c2'' c3'' c4'' c5'' c6'' c7'' acc'' => by
            rw [mkStrictFrNN8_eq]

private theorem chainFrNN8_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (f g : FrNN8 → FrNN8)
    (hf : ∀ s, frNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (f s) = frNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 s)
    (hg : ∀ s, frNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (g s) = frNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 s)
    (st : FrNN8) :
    frNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (chainFrNN8 f g st) =
      frNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 st := by
  cases st with
  | mk z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    cases z with
    | nil => rfl
    | cons zv zn =>
      unfold chainFrNN8; dsimp only
      have hf1 := hf (FrNN8.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 acc)
      cases hfm : f (FrNN8.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 acc) with
      | mk zm d0 d1 d2 d3 d4 d5 d6 d7 accMid =>
        rw [hfm] at hf1
        cases zm with
        | nil => dsimp only; exact hf1
        | cons zv2 zmn =>
          cases d0 with
          | nil => dsimp only; exact hf1
          | cons q0 d0n =>
            dsimp only
            exact Eq.trans
              (hg (FrNN8.mk (zv2 :: zmn) (q0 :: d0n) d1 d2 d3 d4 d5 d6 d7 accMid))
              hf1

private theorem frNN8Run16384_eq_slow (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) :
    (FrNN8.casesOn
      (frNN8Run16384 s2 u0 u1 u2 u3 u4 u5 u6 u7
        (FrNN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 0))
      fun zRem d0 d1 d2 d3 d4 d5 d6 d7 acc =>
        frNN8SlowTail s2 u0 u1 u2 u3 u4 u5 u6 u7
          zRem d0 d1 d2 d3 d4 d5 d6 d7 acc) =
      frNN8SlowTail s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 0 := by
  have h16 := frNN8Step16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7
  have h32 := chainFrNN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 _ _ h16 h16
  have h64 := chainFrNN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 _ _ h32 h32
  have h128 := chainFrNN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 _ _ h64 h64
  have h256 := chainFrNN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 _ _ h128 h128
  have h512 := chainFrNN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 _ _ h256 h256
  have h1024 := chainFrNN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 _ _ h512 h512
  have h2048 := chainFrNN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 _ _ h1024 h1024
  have h4096 := chainFrNN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 _ _ h2048 h2048
  have h8192 := chainFrNN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 _ _ h4096 h4096
  have h16384 := chainFrNN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 _ _ h8192 h8192
  have hRun := h16384 (FrNN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 0)
  change
    frNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7
      (frNN8Run16384 s2 u0 u1 u2 u3 u4 u5 u6 u7 (FrNN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 0)) =
    frNN8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7
      (FrNN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 0) at hRun
  cases hr : frNN8Run16384 s2 u0 u1 u2 u3 u4 u5 u6 u7 (FrNN8.mk z c0 c1 c2 c3 c4 c5 c6 c7 0) with
  | mk zRem d0 d1 d2 d3 d4 d5 d6 d7 acc =>
    rw [hr] at hRun
    dsimp only [frNN8Eval] at hRun ⊢
    exact hRun

private theorem frNN8SlowTail_eq_finSum {d : Nat}
    (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int)
    (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Int)
    (hz : z.length = d)
    (hc0 : c0.length = d) (hc1 : c1.length = d) (hc2 : c2.length = d) (hc3 : c3.length = d)
    (hc4 : c4.length = d) (hc5 : c5.length = d) (hc6 : c6.length = d) (hc7 : c7.length = d) :
    frNN8SlowTail s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc =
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
    unfold frNN8SlowTail
    dsimp only [headIntFr, tailIntFr]
    rw [ih zn c0n c1n c2n c3n c4n c5n c6n c7n _
          (Nat.succ.inj hz)
          (Nat.succ.inj hc0) (Nat.succ.inj hc1) (Nat.succ.inj hc2) (Nat.succ.inj hc3)
          (Nat.succ.inj hc4) (Nat.succ.inj hc5) (Nat.succ.inj hc6) (Nat.succ.inj hc7)]
    let tailNorm := normSq
      (vecSub
        (vecScale s2 (vecOfList n zn))
        (matVec (matOfCols n 8 [c0n, c1n, c2n, c3n, c4n, c5n, c6n, c7n])
          (vecOfList 8 [u0, u1, u2, u3, u4, u5, u6, u7])))
    let rFast :=
      s2 * zv -
        (((u0 * q0 + u1 * q1) + (u2 * q2 + u3 * q3)) +
         ((u4 * q4 + u5 * q5) + (u6 * q6 + u7 * q7)))
    let rCanon := s2 * zv - (q0 * u0 + (q1 * u1 + (q2 * u2 + (q3 * u3 + (q4 * u4 + (q5 * u5 + (q6 * u6 + (q7 * u7 + 0))))))))
    change (acc + rFast * rFast) + tailNorm = acc + (rCanon * rCanon + tailNorm)
    have hR : rFast = rCanon := by
      dsimp only [rFast, rCanon]
      rw [Int.mul_comm q0 u0, Int.mul_comm q1 u1, Int.mul_comm q2 u2, Int.mul_comm q3 u3,
          Int.mul_comm q4 u4, Int.mul_comm q5 u5, Int.mul_comm q6 u6, Int.mul_comm q7 u7]
      omega
    rw [hR]
    omega

private def frNN8P2Eval
    (s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 : Int)
    (st : FrNN8P2) : Int × Int :=
  FrNN8P2.casesOn st fun zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB =>
    (frNN8SlowTail s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 zA c0 c1 c2 c3 c4 c5 c6 c7 accA,
     frNN8SlowTail s2 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 zB c0 c1 c2 c3 c4 c5 c6 c7 accB)

private theorem mkStrictFrNN8P2_eq (zA zB c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (vA vB : Int) :
    mkStrictFrNN8P2 zA zB c0 c1 c2 c3 c4 c5 c6 c7 vA vB =
      FrNN8P2.mk zA zB c0 c1 c2 c3 c4 c5 c6 c7 vA vB := by
  unfold mkStrictFrNN8P2
  simp only [strictInt_eq_fr]

private theorem frNN8P2Step1Raw_eval
    (s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 : Int)
    (zA zB c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (accA accB : Int)
    (k : FrNN8P2Cont)
    (hk : ∀ zA' zB' c0' c1' c2' c3' c4' c5' c6' c7' accA' accB',
      frNN8P2Eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        (k zA' zB' c0' c1' c2' c3' c4' c5' c6' c7' accA' accB') =
      frNN8P2Eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        (FrNN8P2.mk zA' zB' c0' c1' c2' c3' c4' c5' c6' c7' accA' accB')) :
    frNN8P2Eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        (frNN8P2Step1Raw s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
          zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB k) =
      frNN8P2Eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        (FrNN8P2.mk zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB) := by
  cases zA with | nil => unfold frNN8P2Step1Raw frNN8P2Step1Body; dsimp only; rw [mkStrictFrNN8P2_eq] | cons za zAn =>
  cases zB with | nil => unfold frNN8P2Step1Raw frNN8P2Step1Body; dsimp only; rw [mkStrictFrNN8P2_eq] | cons zb zBn =>
  cases c0 with | nil => unfold frNN8P2Step1Raw frNN8P2Step1Body; dsimp only; rw [mkStrictFrNN8P2_eq] | cons q0 c0n =>
  cases c1 with | nil => unfold frNN8P2Step1Raw frNN8P2Step1Body; dsimp only; rw [mkStrictFrNN8P2_eq] | cons q1 c1n =>
  cases c2 with | nil => unfold frNN8P2Step1Raw frNN8P2Step1Body; dsimp only; rw [mkStrictFrNN8P2_eq] | cons q2 c2n =>
  cases c3 with | nil => unfold frNN8P2Step1Raw frNN8P2Step1Body; dsimp only; rw [mkStrictFrNN8P2_eq] | cons q3 c3n =>
  cases c4 with | nil => unfold frNN8P2Step1Raw frNN8P2Step1Body; dsimp only; rw [mkStrictFrNN8P2_eq] | cons q4 c4n =>
  cases c5 with | nil => unfold frNN8P2Step1Raw frNN8P2Step1Body; dsimp only; rw [mkStrictFrNN8P2_eq] | cons q5 c5n =>
  cases c6 with | nil => unfold frNN8P2Step1Raw frNN8P2Step1Body; dsimp only; rw [mkStrictFrNN8P2_eq] | cons q6 c6n =>
  cases c7 with | nil => unfold frNN8P2Step1Raw frNN8P2Step1Body; dsimp only; rw [mkStrictFrNN8P2_eq] | cons q7 c7n =>
  unfold frNN8P2Step1Raw frNN8P2Step1Body
  dsimp only
  rw [hk]
  simp only [intAddFr_eq, sqIntFr_eq, intSubFr_eq, intMulFr_eq]
  rfl

private theorem frNN8P2Step2Raw_eval
    (s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 : Int)
    (zA zB c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (accA accB : Int)
    (k : FrNN8P2Cont)
    (hk : ∀ zA' zB' c0' c1' c2' c3' c4' c5' c6' c7' accA' accB',
      frNN8P2Eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        (k zA' zB' c0' c1' c2' c3' c4' c5' c6' c7' accA' accB') =
      frNN8P2Eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        (FrNN8P2.mk zA' zB' c0' c1' c2' c3' c4' c5' c6' c7' accA' accB')) :
    frNN8P2Eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        (frNN8P2Step2Raw s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
          zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB k) =
      frNN8P2Eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        (FrNN8P2.mk zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB) :=
  frNN8P2Step1Raw_eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
    zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB _
    fun zA' zB' c0' c1' c2' c3' c4' c5' c6' c7' accA' accB' =>
      frNN8P2Step1Raw_eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        zA' zB' c0' c1' c2' c3' c4' c5' c6' c7' accA' accB' k hk

private theorem frNN8P2Step4Raw_eval
    (s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 : Int)
    (zA zB c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (accA accB : Int)
    (k : FrNN8P2Cont)
    (hk : ∀ zA' zB' c0' c1' c2' c3' c4' c5' c6' c7' accA' accB',
      frNN8P2Eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        (k zA' zB' c0' c1' c2' c3' c4' c5' c6' c7' accA' accB') =
      frNN8P2Eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        (FrNN8P2.mk zA' zB' c0' c1' c2' c3' c4' c5' c6' c7' accA' accB')) :
    frNN8P2Eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        (frNN8P2Step4Raw s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
          zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB k) =
      frNN8P2Eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        (FrNN8P2.mk zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB) :=
  frNN8P2Step2Raw_eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
    zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB _
    fun zA' zB' c0' c1' c2' c3' c4' c5' c6' c7' accA' accB' =>
      frNN8P2Step2Raw_eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        zA' zB' c0' c1' c2' c3' c4' c5' c6' c7' accA' accB' k hk

private theorem frNN8P2Step8Raw_eval
    (s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 : Int)
    (zA zB c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (accA accB : Int)
    (k : FrNN8P2Cont)
    (hk : ∀ zA' zB' c0' c1' c2' c3' c4' c5' c6' c7' accA' accB',
      frNN8P2Eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        (k zA' zB' c0' c1' c2' c3' c4' c5' c6' c7' accA' accB') =
      frNN8P2Eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        (FrNN8P2.mk zA' zB' c0' c1' c2' c3' c4' c5' c6' c7' accA' accB')) :
    frNN8P2Eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        (frNN8P2Step8Raw s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
          zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB k) =
      frNN8P2Eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        (FrNN8P2.mk zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB) :=
  frNN8P2Step4Raw_eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
    zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB _
    fun zA' zB' c0' c1' c2' c3' c4' c5' c6' c7' accA' accB' =>
      frNN8P2Step4Raw_eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        zA' zB' c0' c1' c2' c3' c4' c5' c6' c7' accA' accB' k hk

private theorem frNN8P2Step16_eval
    (s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 : Int) (st : FrNN8P2) :
    frNN8P2Eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        (frNN8P2Step16 s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 st) =
      frNN8P2Eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 st := by
  cases st with
  | mk zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB =>
    exact frNN8P2Step8Raw_eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
      zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB _
      fun zA' zB' c0' c1' c2' c3' c4' c5' c6' c7' accA' accB' =>
        frNN8P2Step8Raw_eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
          zA' zB' c0' c1' c2' c3' c4' c5' c6' c7' accA' accB' mkStrictFrNN8P2
          fun zA'' zB'' c0'' c1'' c2'' c3'' c4'' c5'' c6'' c7'' accA'' accB'' => by
            rw [mkStrictFrNN8P2_eq]

private theorem chainFrNN8P2_eval
    (s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 : Int)
    (f g : FrNN8P2 → FrNN8P2)
    (hf : ∀ s,
      frNN8P2Eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 (f s) =
      frNN8P2Eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 s)
    (hg : ∀ s,
      frNN8P2Eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 (g s) =
      frNN8P2Eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 s)
    (st : FrNN8P2) :
    frNN8P2Eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        (chainFrNN8P2 f g st) =
      frNN8P2Eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 st := by
  cases st with
  | mk zA zB c0 c1 c2 c3 c4 c5 c6 c7 accA accB =>
    cases zA with
    | nil => rfl
    | cons za zAn =>
      cases zB with
      | nil => rfl
      | cons zb zBn =>
        unfold chainFrNN8P2; dsimp only
        have hf1 := hf (FrNN8P2.mk (za :: zAn) (zb :: zBn) c0 c1 c2 c3 c4 c5 c6 c7 accA accB)
        cases hfm : f (FrNN8P2.mk (za :: zAn) (zb :: zBn) c0 c1 c2 c3 c4 c5 c6 c7 accA accB) with
        | mk zmA zmB d0 d1 d2 d3 d4 d5 d6 d7 accMidA accMidB =>
          rw [hfm] at hf1
          cases zmA with
          | nil => dsimp only; exact hf1
          | cons za2 zmAn =>
            cases zmB with
            | nil => dsimp only; exact hf1
            | cons zb2 zmBn =>
              cases d0 with
              | nil => dsimp only; exact hf1
              | cons q0 d0n =>
                dsimp only
                exact Eq.trans
                  (hg (FrNN8P2.mk (za2 :: zmAn) (zb2 :: zmBn) (q0 :: d0n) d1 d2 d3 d4 d5 d6 d7 accMidA accMidB))
                  hf1

private theorem frNN8P2Run16384_eq_slow
    (s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 : Int)
    (zA zB c0 c1 c2 c3 c4 c5 c6 c7 : List Int) :
    (FrNN8P2.casesOn
      (frNN8P2Run16384 s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7
        uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        (FrNN8P2.mk zA zB c0 c1 c2 c3 c4 c5 c6 c7 0 0))
      fun zARem zBRem d0 d1 d2 d3 d4 d5 d6 d7 accA accB =>
        (frNN8SlowTail s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7
           zARem d0 d1 d2 d3 d4 d5 d6 d7 accA,
         frNN8SlowTail s2 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
           zBRem d0 d1 d2 d3 d4 d5 d6 d7 accB)) =
      (frNN8SlowTail s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 zA c0 c1 c2 c3 c4 c5 c6 c7 0,
       frNN8SlowTail s2 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 zB c0 c1 c2 c3 c4 c5 c6 c7 0) := by
  have h16 := frNN8P2Step16_eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
  have h32 := chainFrNN8P2_eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 _ _ h16 h16
  have h64 := chainFrNN8P2_eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 _ _ h32 h32
  have h128 := chainFrNN8P2_eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 _ _ h64 h64
  have h256 := chainFrNN8P2_eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 _ _ h128 h128
  have h512 := chainFrNN8P2_eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 _ _ h256 h256
  have h1024 := chainFrNN8P2_eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 _ _ h512 h512
  have h2048 := chainFrNN8P2_eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 _ _ h1024 h1024
  have h4096 := chainFrNN8P2_eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 _ _ h2048 h2048
  have h8192 := chainFrNN8P2_eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 _ _ h4096 h4096
  have h16384 := chainFrNN8P2_eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 _ _ h8192 h8192
  have hRun := h16384 (FrNN8P2.mk zA zB c0 c1 c2 c3 c4 c5 c6 c7 0 0)
  change
    frNN8P2Eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
      (frNN8P2Run16384 s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        (FrNN8P2.mk zA zB c0 c1 c2 c3 c4 c5 c6 c7 0 0)) =
    frNN8P2Eval s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
      (FrNN8P2.mk zA zB c0 c1 c2 c3 c4 c5 c6 c7 0 0) at hRun
  cases hr : frNN8P2Run16384 s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
      (FrNN8P2.mk zA zB c0 c1 c2 c3 c4 c5 c6 c7 0 0) with
  | mk zARem zBRem d0 d1 d2 d3 d4 d5 d6 d7 accA accB =>
    rw [hr] at hRun
    dsimp only [frNN8P2Eval] at hRun ⊢
    exact hRun

private theorem frNullSqGivenCols8Pair_eq (s s2 : Int) (cols : List (List Int))
    (c0 c1 c2 c3 c4 c5 c6 c7 zA uA zB uB : List Int) :
    frNullSqGivenCols8Pair s s2 cols c0 c1 c2 c3 c4 c5 c6 c7 zA uA zB uB =
      (frNullSqGivenCols8 s s2 cols c0 c1 c2 c3 c4 c5 c6 c7 zA uA,
       frNullSqGivenCols8 s s2 cols c0 c1 c2 c3 c4 c5 c6 c7 zB uB) := by
  unfold frNullSqGivenCols8Pair
  dsimp only
  cases uA with | nil => rfl | cons uA0 wA1 =>
  cases wA1 with | nil => rfl | cons uA1 wA2 =>
  cases wA2 with | nil => rfl | cons uA2 wA3 =>
  cases wA3 with | nil => rfl | cons uA3 wA4 =>
  cases wA4 with | nil => rfl | cons uA4 wA5 =>
  cases wA5 with | nil => rfl | cons uA5 wA6 =>
  cases wA6 with | nil => rfl | cons uA6 wA7 =>
  cases wA7 with | nil => rfl | cons uA7 wA8 =>
  cases wA8 with
  | cons _ _ => rfl
  | nil =>
    dsimp only
    cases uB with | nil => rfl | cons uB0 wB1 =>
    cases wB1 with | nil => rfl | cons uB1 wB2 =>
    cases wB2 with | nil => rfl | cons uB2 wB3 =>
    cases wB3 with | nil => rfl | cons uB3 wB4 =>
    cases wB4 with | nil => rfl | cons uB4 wB5 =>
    cases wB5 with | nil => rfl | cons uB5 wB6 =>
    cases wB6 with | nil => rfl | cons uB6 wB7 =>
    cases wB7 with | nil => rfl | cons uB7 wB8 =>
    cases wB8 with
    | cons _ _ => rfl
    | nil =>
      have hP2 := frNN8P2Run16384_eq_slow s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7
        uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7 zA zB c0 c1 c2 c3 c4 c5 c6 c7
      have hA := frNN8Run16384_eq_slow s2 uA0 uA1 uA2 uA3 uA4 uA5 uA6 uA7
        zA c0 c1 c2 c3 c4 c5 c6 c7
      have hB := frNN8Run16384_eq_slow s2 uB0 uB1 uB2 uB3 uB4 uB5 uB6 uB7
        zB c0 c1 c2 c3 c4 c5 c6 c7
      exact Eq.trans hP2 (congr (congrArg Prod.mk hA.symm) hB.symm)

private theorem frNullSqGivenU2Pair_eq (s : Int) (cols : List (List Int))
    (zA uA zB uB : List Int) :
    frNullSqGivenU2Pair s cols zA uA zB uB =
      (frNullSqGivenU2 s cols zA uA, frNullSqGivenU2 s cols zB uB) := by
  unfold frNullSqGivenU2Pair frNullSqGivenU2
  simp only [strictInt_eq_fr]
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
    exact frNullSqGivenCols8Pair_eq s (Int.mul s s) [c0, c1, c2, c3, c4, c5, c6, c7]
      c0 c1 c2 c3 c4 c5 c6 c7 zA uA zB uB

private theorem frNullSqGivenU2_eq {d2 k : Nat}
    (s : Int) (qCols : List (List Int)) (z2 : List Int)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hz2 : z2.length = d2) :
    frNullSqGivenU2 s qCols z2 (colMatTransposeVec qCols z2) =
      NullResidualSq s (matOfCols d2 k qCols) (vecOfList d2 z2) := by
  have hFallback :
      frNullGenEvalFast s qCols z2 (colMatTransposeVec qCols z2) =
        NullResidualSq s (matOfCols d2 k qCols) (vecOfList d2 z2) :=
    frNullGenEvalFast_eq_nullResidualSq s qCols z2 hqLen hqD2 hz2
  unfold frNullSqGivenU2
  rw [strictInt_eq_fr]
  have hs2 : Int.mul s s = s * s := rfl
  rw [hs2]
  generalize hu : colMatTransposeVec qCols z2 = u at hFallback ⊢
  cases qCols with | nil => exact hFallback | cons c0 r1 =>
  cases r1 with | nil => exact hFallback | cons c1 r2 =>
  cases r2 with | nil => exact hFallback | cons c2 r3 =>
  cases r3 with | nil => exact hFallback | cons c3 r4 =>
  cases r4 with | nil => exact hFallback | cons c4 r5 =>
  cases r5 with | nil => exact hFallback | cons c5 r6 =>
  cases r6 with | nil => exact hFallback | cons c6 r7 =>
  cases r7 with | nil => exact hFallback | cons c7 r8 =>
  cases r8 with
  | cons _ _ => exact hFallback
  | nil =>
    unfold frNullSqGivenCols8
    dsimp only
    cases u with | nil => exact hFallback | cons u0 w1 =>
    cases w1 with | nil => exact hFallback | cons u1 w2 =>
    cases w2 with | nil => exact hFallback | cons u2 w3 =>
    cases w3 with | nil => exact hFallback | cons u3 w4 =>
    cases w4 with | nil => exact hFallback | cons u4 w5 =>
    cases w5 with | nil => exact hFallback | cons u5 w6 =>
    cases w6 with | nil => exact hFallback | cons u6 w7 =>
    cases w7 with | nil => exact hFallback | cons u7 w8 =>
    cases w8 with
    | cons _ _ => exact hFallback
    | nil =>
      dsimp only
      cases hqLen
      have hc0 : c0.length = d2 := hqD2 c0 (List.Mem.head _)
      have hc1 : c1.length = d2 := hqD2 c1 (List.Mem.tail _ (List.Mem.head _))
      have hc2 : c2.length = d2 := hqD2 c2 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _)))
      have hc3 : c3.length = d2 := hqD2 c3 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _))))
      have hc4 : c4.length = d2 := hqD2 c4 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _)))))
      have hc5 : c5.length = d2 := hqD2 c5 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _))))))
      have hc6 : c6.length = d2 := hqD2 c6 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _)))))))
      have hc7 : c7.length = d2 := hqD2 c7 (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _))))))))
      refine Eq.trans
        (frNN8Run16384_eq_slow (s * s) u0 u1 u2 u3 u4 u5 u6 u7 z2 c0 c1 c2 c3 c4 c5 c6 c7) ?_
      rw [frNN8SlowTail_eq_finSum (s * s) u0 u1 u2 u3 u4 u5 u6 u7
            z2 c0 c1 c2 c3 c4 c5 c6 c7 0 hz2 hc0 hc1 hc2 hc3 hc4 hc5 hc6 hc7,
          Int.zero_add, ← hu,
          colMatTransposeVec_eq_matVec_transpose (d := d2) (k := 8)
            [c0, c1, c2, c3, c4, c5, c6, c7] z2 rfl hqD2 hz2]
      rfl

/-- Exact reflection of `fastFrontierNullResidualSq16384` onto canonical `NullResidualSq`. -/
theorem fastFrontierNullResidualSq16384_eq {d2 k : Nat}
    (s : Int) (qCols : List (List Int)) (z2 : List Int)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hz2 : z2.length = d2) :
    fastFrontierNullResidualSq16384 s qCols z2 =
      NullResidualSq s (matOfCols d2 k qCols) (vecOfList d2 z2) := by
  unfold fastFrontierNullResidualSq16384
  rw [withStrictFrVec_eq,
      fastFrontierColProj16384_eq_colMatTransposeVec qCols z2 hqD2 hz2]
  exact frNullSqGivenU2_eq s qCols z2 hqLen hqD2 hz2

/-! ### 4.4 Equivalence & Soundness of `16,384`-D Residual Checkers & `fastFrontierHubSpokeCert16384` -/

private theorem frInSpanShiftSqGivenU2_eq {d2 rSpan k : Nat}
    (wSpanRows : List (List Int)) (muSpan : List Int) (sSpan : Int)
    (qCols : List (List Int)) (z2 : List Int)
    (hwSpanLen : wSpanRows.length = rSpan) (hwSpanK : ∀ row ∈ wSpanRows, row.length = k)
    (hMu : muSpan.length = k)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hz2 : z2.length = d2) :
    frInSpanShiftSqGivenU2 wSpanRows muSpan sSpan (colMatTransposeVec qCols z2) =
      InSpanShiftSq
        (matOfRows rSpan k wSpanRows) (vecOfList k muSpan) sSpan
        (matOfCols d2 k qCols) (vecOfList d2 z2) := by
  unfold frInSpanShiftSqGivenU2 InSpanShiftSq
  dsimp only
  rw [forceShortVec_eq]
  have hu2Len : (colMatTransposeVec qCols z2).length = k := by
    rw [colMatTransposeVec_length]; exact hqLen
  have hScaleLen : (listScale sSpan (colMatTransposeVec qCols z2)).length = k := by
    rw [listScale_length]; exact hu2Len
  have hDiffLen : (listSub (listScale sSpan (colMatTransposeVec qCols z2)) muSpan).length = k :=
    listSub_length _ muSpan hScaleLen hMu
  have hRowLen :
      (rowMatVec wSpanRows (listSub (listScale sSpan (colMatTransposeVec qCols z2)) muSpan)).length =
        rSpan := by
    rw [rowMatVec_length]; exact hwSpanLen
  rw [listNormSq_eq_normSq _ hRowLen,
      rowMatVec_eq_matVec wSpanRows _ hwSpanLen hwSpanK hDiffLen,
      listSub_eq_vecSub _ muSpan hScaleLen hMu,
      listScale_eq_vecScale sSpan _ hu2Len,
      colMatTransposeVec_eq_matVec_transpose qCols z2 hqLen hqD2 hz2]
  rfl

/-- Exact reflection of `fastFrontierInSpanShiftSq16384` onto `InSpanShiftSq`. -/
theorem fastFrontierInSpanShiftSq16384_eq {d2 rSpan k : Nat}
    (wSpanRows : List (List Int)) (muSpan : List Int) (sSpan : Int)
    (qCols : List (List Int)) (z2 : List Int)
    (hwSpanLen : wSpanRows.length = rSpan) (hwSpanK : ∀ row ∈ wSpanRows, row.length = k)
    (hMu : muSpan.length = k)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hz2 : z2.length = d2) :
    fastFrontierInSpanShiftSq16384 wSpanRows muSpan sSpan qCols z2 =
      InSpanShiftSq
        (matOfRows rSpan k wSpanRows) (vecOfList k muSpan) sSpan
        (matOfCols d2 k qCols) (vecOfList d2 z2) := by
  unfold fastFrontierInSpanShiftSq16384
  rw [withStrictFrVec_eq, fastFrontierColProj16384_eq_colMatTransposeVec qCols z2 hqD2 hz2]
  exact frInSpanShiftSqGivenU2_eq wSpanRows muSpan sSpan qCols z2
    hwSpanLen hwSpanK hMu hqLen hqD2 hz2

/-- Exact reflection of `fastFrontierAlignmentResidualSq16384` onto `AlignmentResidualSq`. -/
theorem fastFrontierAlignmentResidualSq16384_eq {d1 d2 k : Nat}
    (pCols qCols : List (List Int)) (z1 z2 : List Int)
    (hpLen : pCols.length = k) (hpD1 : ∀ col ∈ pCols, col.length = d1)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hz1 : z1.length = d1) (hz2 : z2.length = d2) :
    fastFrontierAlignmentResidualSq16384 pCols qCols z1 z2 =
      AlignmentResidualSq
        (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1) (vecOfList d2 z2) := by
  unfold fastFrontierAlignmentResidualSq16384 Platonic.AlignmentResidualSq Platonic.StiefelCert.AlignmentResidualSq
  simp only [withStrictFrVec_eq]
  have hu1Len : (fastFrontierColProj16384 pCols z1).length = k := by
    rw [fastFrontierColProj16384_length]; exact hpLen
  have hu2Len : (fastFrontierColProj16384 qCols z2).length = k := by
    rw [fastFrontierColProj16384_length]; exact hqLen
  have hDiffLen :
      (listSub (fastFrontierColProj16384 pCols z1) (fastFrontierColProj16384 qCols z2)).length = k :=
    listSub_length _ _ hu1Len hu2Len
  rw [listNormSq_eq_normSq _ hDiffLen,
      listSub_eq_vecSub _ _ hu1Len hu2Len,
      fastFrontierColProj16384_eq pCols z1 hpLen hpD1 hz1,
      fastFrontierColProj16384_eq qCols z2 hqLen hqD2 hz2]

/-- Exact reflection of `fastFrontierWhitenedResidualSq16384` onto `WhitenedResidualSq`. -/
theorem fastFrontierWhitenedResidualSq16384_eq {d1 d2 r k : Nat}
    (wRows pCols qCols : List (List Int)) (z1 z2 : List Int)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hpLen : pCols.length = k) (hpD1 : ∀ col ∈ pCols, col.length = d1)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hz1 : z1.length = d1) (hz2 : z2.length = d2) :
    fastFrontierWhitenedResidualSq16384 wRows pCols qCols z1 z2 =
      WhitenedResidualSq
        (matOfRows r k wRows)
        (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1) (vecOfList d2 z2) := by
  unfold fastFrontierWhitenedResidualSq16384 WhitenedResidualSq
  simp only [withStrictFrVec_eq]
  have hu1Len : (fastFrontierColProj16384 pCols z1).length = k := by
    rw [fastFrontierColProj16384_length]; exact hpLen
  have hu2Len : (fastFrontierColProj16384 qCols z2).length = k := by
    rw [fastFrontierColProj16384_length]; exact hqLen
  have hDiffLen :
      (listSub (fastFrontierColProj16384 pCols z1) (fastFrontierColProj16384 qCols z2)).length = k :=
    listSub_length _ _ hu1Len hu2Len
  have hRowLen :
      (rowMatVec wRows
        (listSub (fastFrontierColProj16384 pCols z1) (fastFrontierColProj16384 qCols z2))).length = r := by
    rw [rowMatVec_length]; exact hwLen
  rw [listNormSq_eq_normSq _ hRowLen,
      rowMatVec_eq_matVec wRows _ hwLen hwK hDiffLen,
      listSub_eq_vecSub _ _ hu1Len hu2Len,
      fastFrontierColProj16384_eq pCols z1 hpLen hpD1 hz1,
      fastFrontierColProj16384_eq qCols z2 hqLen hqD2 hz2]

/-- Exact reflection of `fastFrontierSpokeToHubResidualSq16384` onto `SpokeToHubResidualSq`. -/
theorem fastFrontierSpokeToHubResidualSq16384_eq {dSpoke kHub : Nat}
    (pCols : List (List Int)) (zSpoke uHub : List Int)
    (hpLen : pCols.length = kHub) (hpD : ∀ col ∈ pCols, col.length = dSpoke)
    (hz : zSpoke.length = dSpoke) (hu : uHub.length = kHub) :
    fastFrontierSpokeToHubResidualSq16384 pCols zSpoke uHub =
      SpokeToHubResidualSq
        (matOfCols dSpoke kHub pCols) (vecOfList dSpoke zSpoke) (vecOfList kHub uHub) := by
  unfold fastFrontierSpokeToHubResidualSq16384 SpokeToHubResidualSq hubEncode
  rw [withStrictFrVec_eq]
  have huSLen : (fastFrontierColProj16384 pCols zSpoke).length = kHub := by
    rw [fastFrontierColProj16384_length]; exact hpLen
  have hDiffLen : (listSub (fastFrontierColProj16384 pCols zSpoke) uHub).length = kHub :=
    listSub_length _ uHub huSLen hu
  rw [listNormSq_eq_normSq _ hDiffLen,
      listSub_eq_vecSub _ uHub huSLen hu,
      fastFrontierColProj16384_eq pCols zSpoke hpLen hpD hz]

/-- Exact reflection of `fastFrontierSpokeToHubWhitenedSq16384` onto `SpokeToHubWhitenedResidualSq`. -/
theorem fastFrontierSpokeToHubWhitenedSq16384_eq {dSpoke r kHub : Nat}
    (wRows pCols : List (List Int)) (zSpoke uHub : List Int)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = kHub)
    (hpLen : pCols.length = kHub) (hpD : ∀ col ∈ pCols, col.length = dSpoke)
    (hz : zSpoke.length = dSpoke) (hu : uHub.length = kHub) :
    fastFrontierSpokeToHubWhitenedSq16384 wRows pCols zSpoke uHub =
      SpokeToHubWhitenedResidualSq
        (matOfRows r kHub wRows)
        (matOfCols dSpoke kHub pCols)
        (vecOfList dSpoke zSpoke) (vecOfList kHub uHub) := by
  unfold fastFrontierSpokeToHubWhitenedSq16384 SpokeToHubWhitenedResidualSq hubEncode
  rw [withStrictFrVec_eq]
  have huSLen : (fastFrontierColProj16384 pCols zSpoke).length = kHub := by
    rw [fastFrontierColProj16384_length]; exact hpLen
  have hDiffLen : (listSub (fastFrontierColProj16384 pCols zSpoke) uHub).length = kHub :=
    listSub_length _ uHub huSLen hu
  have hRowLen :
      (rowMatVec wRows (listSub (fastFrontierColProj16384 pCols zSpoke) uHub)).length = r := by
    rw [rowMatVec_length]; exact hwLen
  rw [listNormSq_eq_normSq _ hRowLen,
      rowMatVec_eq_matVec wRows _ hwLen hwK hDiffLen,
      listSub_eq_vecSub _ uHub huSLen hu,
      fastFrontierColProj16384_eq pCols zSpoke hpLen hpD hz]

private theorem listSubScaled_len_fr {d : Nat} (acc col : List Int) (c : Int)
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
    | cons _ acc' =>
      cases col with
      | nil => nomatch hCol
      | cons _ col' =>
        unfold listSubScaled
        exact congrArg Nat.succ (ih acc' col' (Nat.succ.inj hAcc) (Nat.succ.inj hCol))

private theorem listSubScaled_eq_fr {d : Nat} (acc col : List Int) (c : Int)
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
    | cons _ acc' =>
      cases col with
      | nil => nomatch hCol
      | cons _ col' =>
        funext ⟨idx, isLt⟩
        cases idx with
        | zero => rfl
        | succ j =>
          exact congrFun
            (ih acc' col' (Nat.succ.inj hAcc) (Nat.succ.inj hCol))
            ⟨j, Nat.lt_of_succ_lt_succ isLt⟩

private theorem subColsScaled_len_fr {d k : Nat} (cols : List (List Int)) (u acc : List Int)
    (hColsLen : cols.length = k) (hColD : ∀ col ∈ cols, col.length = d)
    (hu : u.length = k) (hAcc : acc.length = d) :
    (subColsScaled cols u acc).length = d := by
  induction k generalizing cols u acc with
  | zero =>
    cases cols with
    | nil => exact hAcc
    | cons _ _ => nomatch hColsLen
  | succ _ ih =>
    cases cols with
    | nil => nomatch hColsLen
    | cons col cols' =>
      cases u with
      | nil => nomatch hu
      | cons c u' =>
        unfold subColsScaled; dsimp only
        exact ih cols' u' (listSubScaled acc col c)
          (Nat.succ.inj hColsLen)
          (fun c' hc' => hColD c' (List.Mem.tail col hc'))
          (Nat.succ.inj hu)
          (listSubScaled_len_fr acc col c hAcc (hColD col (List.Mem.head cols')))

private theorem subColsScaled_eq_fr {d k : Nat} (cols : List (List Int)) (u acc : List Int)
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
        unfold subColsScaled; dsimp only
        have hCol : col.length = d := hColD col (List.Mem.head cols')
        have hNextLen : (listSubScaled acc col c).length = d :=
          listSubScaled_len_fr acc col c hAcc hCol
        rw [ih cols' u' (listSubScaled acc col c)
              (Nat.succ.inj hColsLen)
              (fun c' hc' => hColD c' (List.Mem.tail col hc'))
              (Nat.succ.inj hu) hNextLen,
            listSubScaled_eq_fr acc col c hAcc hCol]
        funext i
        change (listGetInt acc i.val - c * listGetInt col i.val) -
            (matVec (matOfCols d n cols') (vecOfList n u')) i =
          listGetInt acc i.val -
            (listGetInt col i.val * c + (matVec (matOfCols d n cols') (vecOfList n u')) i)
        rw [Int.mul_comm c (listGetInt col i.val)]
        omega

private theorem fastDualDecompResidual_len_fr {r k : Nat}
    (s : Int) (wRows : List (List Int)) (h g : List Int)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hh : h.length = k) (hg : g.length = r) :
    (fastDualDecompResidual s wRows h g).length = k := by
  unfold fastDualDecompResidual
  rw [forceShortVec_eq]
  have hBase : (listScale s h).length = k := by rw [listScale_length]; exact hh
  exact subColsScaled_len_fr wRows g (listScale s h) hwLen hwK hg hBase

private theorem fastDualDecompResidual_eq_fr {r k : Nat}
    (s : Int) (wRows : List (List Int)) (h g : List Int)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hh : h.length = k) (hg : g.length = r) :
    vecOfList k (fastDualDecompResidual s wRows h g) =
      dualDecompResidual s (matOfRows r k wRows) (vecOfList k h) (vecOfList r g) := by
  unfold fastDualDecompResidual dualDecompResidual
  rw [forceShortVec_eq]
  have hBase : (listScale s h).length = k := by rw [listScale_length]; exact hh
  rw [subColsScaled_eq_fr wRows g (listScale s h) hwLen hwK hg hBase,
      listScale_eq_vecScale s h hh]
  rfl

/-- Exact reflection of `fastFrontierHubSpokeCert16384` onto `hubSpokeTransportCert`. -/
theorem fastFrontierHubSpokeCert16384_eq {dDst r kHub : Nat}
    (qDstCols wRows : List (List Int))
    (h g : List Int)
    (sMah tau epsCombinedMahSq epsCombinedIsoSq : Int)
    (zDst : List Int)
    (hqLen : qDstCols.length = kHub) (hqD : ∀ col ∈ qDstCols, col.length = dDst)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = kHub)
    (hh : h.length = kHub) (hg : g.length = r)
    (hzDst : zDst.length = dDst) :
    fastFrontierHubSpokeCert16384 qDstCols wRows h g
        sMah tau epsCombinedMahSq epsCombinedIsoSq zDst =
      hubSpokeTransportCert
        (matOfCols dDst kHub qDstCols) (matOfRows r kHub wRows)
        (vecOfList kHub h) (vecOfList r g)
        sMah tau epsCombinedMahSq epsCombinedIsoSq
        (vecOfList dDst zDst) := by
  unfold fastFrontierHubSpokeCert16384 hubSpokeTransportCert mahalanobisHalfspaceCert
  if hs : 0 < sMah then
    have hNotNeg : ¬ (¬ (0 < sMah)) := fun hn => hn hs
    have hDec : decide (0 < sMah) = true := decide_eq_true hs
    rw [ite_neg_hub hNotNeg, hDec, Bool.true_and, withStrictFrVec_eq]
    have huLen : (fastFrontierColProj16384 qDstCols zDst).length = kHub := by
      rw [fastFrontierColProj16384_length]; exact hqLen
    have hDotEq :
        listDot h (fastFrontierColProj16384 qDstCols zDst) =
          dot (vecOfList kHub h)
            (matVec (transpose (matOfCols dDst kHub qDstCols)) (vecOfList dDst zDst)) := by
      rw [listDot_eq_dot h _ hh huLen,
          fastFrontierColProj16384_eq qDstCols zDst hqLen hqD hzDst]
    have hrHLen : (fastDualDecompResidual sMah wRows h g).length = kHub :=
      fastDualDecompResidual_len_fr sMah wRows h g hwLen hwK hh hg
    have hrHNormEq :
        listNormSq (fastDualDecompResidual sMah wRows h g) =
          normSq (dualDecompResidual sMah (matOfRows r kHub wRows) (vecOfList kHub h) (vecOfList r g)) := by
      rw [listNormSq_eq_normSq _ hrHLen,
          fastDualDecompResidual_eq_fr sMah wRows h g hwLen hwK hh hg]
    have hTwoDef : ∀ a b c : Int, fastTwoTermSqrtFreeCert a b c = twoTermSqrtFreeCert a b c :=
      fun _ _ _ => rfl
    dsimp only
    rw [hDotEq, listNormSq_eq_normSq g hg, hrHNormEq, hTwoDef]
  else
    have hDec : decide (0 < sMah) = false := decide_eq_false hs
    rw [ite_pos_hub hs, hDec, Bool.false_and]

/-- Direct cross-spoke reflected soundness of `fastFrontierHubSpokeCert16384`. -/
theorem fastFrontierHubSpokeCert16384_direct_sound {dSrc dDst r kHub : Nat}
    (pSrcCols qDstCols wRows : List (List Int))
    (h g : List Int)
    (sMah tau epsCombinedMahSq epsCombinedIsoSq : Int)
    (zSrc zDst : List Int)
    (hpLen : pSrcCols.length = kHub) (hpD : ∀ col ∈ pSrcCols, col.length = dSrc)
    (hqLen : qDstCols.length = kHub) (hqD : ∀ col ∈ qDstCols, col.length = dDst)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = kHub)
    (hh : h.length = kHub) (hg : g.length = r)
    (hzSrc : zSrc.length = dSrc) (hzDst : zDst.length = dDst)
    (hMah : fastFrontierWhitenedResidualSq16384 wRows pSrcCols qDstCols zSrc zDst ≤ epsCombinedMahSq)
    (hIso : fastFrontierAlignmentResidualSq16384 pSrcCols qDstCols zSrc zDst ≤ epsCombinedIsoSq)
    (hCert :
      fastFrontierHubSpokeCert16384 qDstCols wRows h g
        sMah tau epsCombinedMahSq epsCombinedIsoSq zDst = true) :
    tau ≤ dot (vecOfList kHub h)
      (hubEncode (matOfCols dSrc kHub pSrcCols) (vecOfList dSrc zSrc)) := by
  rw [fastFrontierWhitenedResidualSq16384_eq wRows pSrcCols qDstCols zSrc zDst
        hwLen hwK hpLen hpD hqLen hqD hzSrc hzDst] at hMah
  rw [fastFrontierAlignmentResidualSq16384_eq pSrcCols qDstCols zSrc zDst
        hpLen hpD hqLen hqD hzSrc hzDst] at hIso
  rw [fastFrontierHubSpokeCert16384_eq qDstCols wRows h g
        sMah tau epsCombinedMahSq epsCombinedIsoSq zDst
        hqLen hqD hwLen hwK hh hg hzDst] at hCert
  exact hubSpokeTransportCert_direct_sound
    (matOfCols dSrc kHub pSrcCols) (matOfCols dDst kHub qDstCols) (matOfRows r kHub wRows)
    (vecOfList kHub h) (vecOfList r g)
    sMah tau epsCombinedMahSq epsCombinedIsoSq
    (vecOfList dSrc zSrc) (vecOfList dDst zDst)
    hMah hIso hCert

/-- **Headline (`fastFrontierHubSpokeCert16384_sound`):**
    List form of `hub_mahalanobis_spoke_transport_sound`, with the four spoke-to-hub residual
    bounds stated through `fastFrontierSpokeToHubWhitenedSq16384` and
    `fastFrontierSpokeToHubResidualSq16384`. If `fastFrontierHubSpokeCert16384 ... zDst = true`,
    those four bounds hold (two of them about the source spoke list `zSrc`), and the combined
    thresholds satisfy `2 * (epsSrcHub + epsDstHub) ≤ epsCombined`, then
    `tau ≤ ⟨h, hubEncode P_src zSrc⟩`. The statement has no dimension bound; `16384` in the name
    is the size of the unrolled fast path. -/
theorem fastFrontierHubSpokeCert16384_sound {dSrc dDst r kHub : Nat}
    (pSrcCols qDstCols wRows : List (List Int))
    (h g : List Int)
    (sMah tau : Int)
    (epsSrcHubMahSq epsDstHubMahSq epsCombinedMahSq : Int)
    (epsSrcHubIsoSq epsDstHubIsoSq epsCombinedIsoSq : Int)
    (zSrc uHub zDst : List Int)
    (hpLen : pSrcCols.length = kHub) (hpD : ∀ col ∈ pSrcCols, col.length = dSrc)
    (hqLen : qDstCols.length = kHub) (hqD : ∀ col ∈ qDstCols, col.length = dDst)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = kHub)
    (hh : h.length = kHub) (hg : g.length = r)
    (hzSrc : zSrc.length = dSrc) (huHub : uHub.length = kHub) (hzDst : zDst.length = dDst)
    (hSrcMah : fastFrontierSpokeToHubWhitenedSq16384 wRows pSrcCols zSrc uHub ≤ epsSrcHubMahSq)
    (hDstMah : fastFrontierSpokeToHubWhitenedSq16384 wRows qDstCols zDst uHub ≤ epsDstHubMahSq)
    (hSrcIso : fastFrontierSpokeToHubResidualSq16384 pSrcCols zSrc uHub ≤ epsSrcHubIsoSq)
    (hDstIso : fastFrontierSpokeToHubResidualSq16384 qDstCols zDst uHub ≤ epsDstHubIsoSq)
    (hCombMah : 2 * (epsSrcHubMahSq + epsDstHubMahSq) ≤ epsCombinedMahSq)
    (hCombIso : 2 * (epsSrcHubIsoSq + epsDstHubIsoSq) ≤ epsCombinedIsoSq)
    (hCert :
      fastFrontierHubSpokeCert16384 qDstCols wRows h g
        sMah tau epsCombinedMahSq epsCombinedIsoSq zDst = true) :
    tau ≤ dot (vecOfList kHub h)
      (hubEncode (matOfCols dSrc kHub pSrcCols) (vecOfList dSrc zSrc)) := by
  rw [fastFrontierSpokeToHubWhitenedSq16384_eq wRows pSrcCols zSrc uHub
        hwLen hwK hpLen hpD hzSrc huHub] at hSrcMah
  rw [fastFrontierSpokeToHubWhitenedSq16384_eq wRows qDstCols zDst uHub
        hwLen hwK hqLen hqD hzDst huHub] at hDstMah
  rw [fastFrontierSpokeToHubResidualSq16384_eq pSrcCols zSrc uHub
        hpLen hpD hzSrc huHub] at hSrcIso
  rw [fastFrontierSpokeToHubResidualSq16384_eq qDstCols zDst uHub
        hqLen hqD hzDst huHub] at hDstIso
  rw [fastFrontierHubSpokeCert16384_eq qDstCols wRows h g
        sMah tau epsCombinedMahSq epsCombinedIsoSq zDst
        hqLen hqD hwLen hwK hh hg hzDst] at hCert
  exact hub_mahalanobis_spoke_transport_sound
    (matOfCols dSrc kHub pSrcCols) (matOfCols dDst kHub qDstCols) (matOfRows r kHub wRows)
    (vecOfList kHub h) (vecOfList r g)
    sMah tau
    epsSrcHubMahSq epsDstHubMahSq epsCombinedMahSq
    epsSrcHubIsoSq epsDstHubIsoSq epsCombinedIsoSq
    (vecOfList dSrc zSrc) (vecOfList kHub uHub) (vecOfList dDst zDst)
    hSrcMah hDstMah hSrcIso hDstIso hCombMah hCombIso hCert

/-! ### 4.5 `fastFrontierDualFirewall16384` Equivalence & Soundness -/

private theorem dualFirewallDecisionOfFast_ite_fr {k : Nat} (P : Prop) [Decidable P]
    (a b : FastDualFirewallDecision) :
    dualFirewallDecisionOfFast k (if P then a else b) =
      if P then dualFirewallDecisionOfFast k a else dualFirewallDecisionOfFast k b := by
  split <;> rfl

/-- Exact decision reflection between `fastFrontierDualFirewall16384` and
    canonical `evaluateDualFirewall`. -/
theorem fastFrontierDualFirewall16384_eq {d2 r rSpan k : Nat}
    (qCols wRows wSpanRows : List (List Int))
    (muSpan h g : List Int)
    (s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z2 : List Int)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hwSpanLen : wSpanRows.length = rSpan) (hwSpanK : ∀ row ∈ wSpanRows, row.length = k)
    (hMu : muSpan.length = k) (hh : h.length = k) (hg : g.length = r)
    (hz2 : z2.length = d2) :
    dualFirewallDecisionOfFast k
      (fastFrontierDualFirewall16384 qCols wRows wSpanRows muSpan h g
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2) =
      evaluateDualFirewall
        (matOfCols d2 k qCols) (matOfRows r k wRows) (matOfRows rSpan k wSpanRows)
        (vecOfList k muSpan) (vecOfList k h) (vecOfList r g)
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq
        (vecOfList d2 z2) := by
  unfold fastFrontierDualFirewall16384 frDualFirewallAfterNull evaluateDualFirewall
  dsimp only
  rw [withStrictFrVec_eq,
      fastFrontierColProj16384_eq_colMatTransposeVec qCols z2 hqD2 hz2,
      frNullSqGivenU2_eq s qCols z2 hqLen hqD2 hz2,
      dualFirewallDecisionOfFast_ite_fr]
  split
  · rfl
  · rw [frInSpanShiftSqGivenU2_eq wSpanRows muSpan sSpan qCols z2
          hwSpanLen hwSpanK hMu hqLen hqD2 hz2,
        dualFirewallDecisionOfFast_ite_fr]
    split
    · rfl
    · rw [forceShortVec_eq]
      have hu2Len : (colMatTransposeVec qCols z2).length = k := by
        rw [colMatTransposeVec_length]; exact hqLen
      have hu2Eq :
          vecOfList k (colMatTransposeVec qCols z2) =
            projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2) :=
        colMatTransposeVec_eq_matVec_transpose qCols z2 hqLen hqD2 hz2
      have hCodeLen : (listQuantize q (colMatTransposeVec qCols z2)).length = k := by
        rw [listQuantize_length]; exact hu2Len
      have hCodeEq :
          vecOfList k (listQuantize q (colMatTransposeVec qCols z2)) =
            quantizeVec q (projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2)) := by
        rw [listQuantize_eq_quantizeVec q _ hu2Len, hu2Eq]
      have hScaleLen :
          (listScale q (listQuantize q (colMatTransposeVec qCols z2))).length = k := by
        rw [listScale_length]; exact hCodeLen
      have hDotEq :
          listDot h (listScale q (listQuantize q (colMatTransposeVec qCols z2))) =
            dot (vecOfList k h)
              (vecScale q
                (quantizeVec q (projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2)))) := by
        rw [listDot_eq_dot h _ hh hScaleLen, listScale_eq_vecScale q _ hCodeLen, hCodeEq]
      have hrHLen : (fastDualDecompResidual sMah wRows h g).length = k :=
        fastDualDecompResidual_len_fr sMah wRows h g hwLen hwK hh hg
      have hrHNormEq :
          listNormSq (fastDualDecompResidual sMah wRows h g) =
            normSq (dualDecompResidual sMah (matOfRows r k wRows) (vecOfList k h) (vecOfList r g)) := by
        rw [listNormSq_eq_normSq _ hrHLen,
            fastDualDecompResidual_eq_fr sMah wRows h g hwLen hwK hh hg]
      have hTwoEq :
          fastTwoTermSqrtFreeCert
            (listNormSq g * epsMahSq)
            (listNormSq (fastDualDecompResidual sMah wRows h g) * epsIsoSq)
            (sMah *
              (listDot h (listScale q (listQuantize q (colMatTransposeVec qCols z2))) -
                q * listL1Norm h - tau)) =
            twoTermSqrtFreeCert
              (normSq (vecOfList r g) * epsMahSq)
              (normSq (dualDecompResidual sMah (matOfRows r k wRows) (vecOfList k h) (vecOfList r g)) * epsIsoSq)
              (sMah *
                (dot (vecOfList k h)
                  (vecScale q (quantizeVec q (projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2)))) -
                  q * l1Norm (vecOfList k h) - tau)) := by
        rw [listNormSq_eq_normSq g hg, hrHNormEq, hDotEq, listL1Norm_eq_l1Norm h hh]
        rfl
      rw [hTwoEq, hDotEq, listL1Norm_eq_l1Norm h hh, dualFirewallDecisionOfFast_ite_fr]
      split
      · unfold dualFirewallDecisionOfFast
        exact congrArg DualFirewallDecision.PassQuantized hCodeEq
      · rfl

/-- **Headline (`fastFrontierDualFirewall16384_sound`):**
    Covers the `PassQuantized` outcome only. If `0 < sMah`, the lists have the stated lengths,
    `fastFrontierDualFirewall16384 ... z2 = PassQuantized code`, and the pair residual bounds
    `WhitenedResidualSq ≤ epsMahSq` and `AlignmentResidualSq ≤ epsIsoSq` hold (hypotheses about
    both `z1` and `z2`), then `NullResidualSq ≤ epsNullSq`, `InSpanShiftSq ≤ epsSpanSq`, `code` is
    the quantized projection of `z2`, and `tau ≤ ⟨h, Pᵀ z₁⟩`. The statement has no dimension
    bound, and nothing is concluded for the other outcomes. -/
theorem fastFrontierDualFirewall16384_sound {d1 d2 r rSpan k : Nat}
    (pCols qCols wRows wSpanRows : List (List Int))
    (muSpan h g : List Int)
    (s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z1 z2 code : List Int)
    (hsMah : 0 < sMah)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hwSpanLen : wSpanRows.length = rSpan) (hwSpanK : ∀ row ∈ wSpanRows, row.length = k)
    (hMu : muSpan.length = k) (hh : h.length = k) (hg : g.length = r)
    (hz2 : z2.length = d2)
    (hEval :
      fastFrontierDualFirewall16384 qCols wRows wSpanRows muSpan h g
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2 =
        FastDualFirewallDecision.PassQuantized code)
    (hMah :
      WhitenedResidualSq
        (matOfRows r k wRows) (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1) (vecOfList d2 z2) ≤ epsMahSq)
    (hIso :
      AlignmentResidualSq
        (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1) (vecOfList d2 z2) ≤ epsIsoSq) :
    NullResidualSq s (matOfCols d2 k qCols) (vecOfList d2 z2) ≤ epsNullSq ∧
    InSpanShiftSq
      (matOfRows rSpan k wSpanRows) (vecOfList k muSpan) sSpan
      (matOfCols d2 k qCols) (vecOfList d2 z2) ≤ epsSpanSq ∧
    vecOfList k code =
      quantizeVec q (projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2)) ∧
    tau ≤ dot (vecOfList k h) (matVec (transpose (matOfCols d1 k pCols)) (vecOfList d1 z1)) := by
  have hCanon :
      evaluateDualFirewall
        (matOfCols d2 k qCols) (matOfRows r k wRows) (matOfRows rSpan k wSpanRows)
        (vecOfList k muSpan) (vecOfList k h) (vecOfList r g)
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq
        (vecOfList d2 z2) =
        DualFirewallDecision.PassQuantized (vecOfList k code) := by
    rw [← fastFrontierDualFirewall16384_eq qCols wRows wSpanRows muSpan h g
          s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2
          hqLen hqD2 hwLen hwK hwSpanLen hwSpanK hMu hh hg hz2,
        hEval]
    rfl
  exact evaluateDualFirewall_sound
    (matOfCols d1 k pCols) (matOfCols d2 k qCols)
    (matOfRows r k wRows) (matOfRows rSpan k wSpanRows)
    (vecOfList k muSpan) (vecOfList k h) (vecOfList r g)
    s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq
    (vecOfList d1 z1) (vecOfList d2 z2) (vecOfList k code)
    hsMah hCanon hMah hIso

/-- `decide`-ready corollary of `fastFrontierDualFirewall16384_sound` accepting
    `fastDualFirewallDecisionEqBool`, `fastFrontierWhitenedResidualSq16384`, and
    `fastFrontierAlignmentResidualSq16384`. -/
theorem fastFrontierDualFirewall16384_fast_sound {d1 d2 r rSpan k : Nat}
    (pCols qCols wRows wSpanRows : List (List Int))
    (muSpan h g : List Int)
    (s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z1 z2 code : List Int)
    (hsMah : 0 < sMah)
    (hpLen : pCols.length = k) (hpD1 : ∀ col ∈ pCols, col.length = d1)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hwSpanLen : wSpanRows.length = rSpan) (hwSpanK : ∀ row ∈ wSpanRows, row.length = k)
    (hMu : muSpan.length = k) (hh : h.length = k) (hg : g.length = r)
    (hz1 : z1.length = d1) (hz2 : z2.length = d2)
    (hEvalBool :
      fastDualFirewallDecisionEqBool
        (fastFrontierDualFirewall16384 qCols wRows wSpanRows muSpan h g
          s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2)
        (FastDualFirewallDecision.PassQuantized code) = true)
    (hFastMah : fastFrontierWhitenedResidualSq16384 wRows pCols qCols z1 z2 ≤ epsMahSq)
    (hFastIso : fastFrontierAlignmentResidualSq16384 pCols qCols z1 z2 ≤ epsIsoSq) :
    NullResidualSq s (matOfCols d2 k qCols) (vecOfList d2 z2) ≤ epsNullSq ∧
    InSpanShiftSq
      (matOfRows rSpan k wSpanRows) (vecOfList k muSpan) sSpan
      (matOfCols d2 k qCols) (vecOfList d2 z2) ≤ epsSpanSq ∧
    vecOfList k code =
      quantizeVec q (projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2)) ∧
    tau ≤ dot (vecOfList k h) (matVec (transpose (matOfCols d1 k pCols)) (vecOfList d1 z1)) := by
  have hEval := (fastDualFirewallDecisionEqBool_eq_true_iff _ _).mp hEvalBool
  rw [fastFrontierWhitenedResidualSq16384_eq wRows pCols qCols z1 z2
        hwLen hwK hpLen hpD1 hqLen hqD2 hz1 hz2] at hFastMah
  rw [fastFrontierAlignmentResidualSq16384_eq pCols qCols z1 z2
        hpLen hpD1 hqLen hqD2 hz1 hz2] at hFastIso
  exact fastFrontierDualFirewall16384_sound pCols qCols wRows wSpanRows muSpan h g
    s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq z1 z2 code
    hsMah hqLen hqD2 hwLen hwK hwSpanLen hwSpanK hMu hh hg hz2 hEval hFastMah hFastIso

/-! ### 4.6 Multi-Slot `16,384`-D Checkers, `fastFrontierHybridBus16384`, & `fastFrontierHubRoute16384` -/

/-- Soundness of `fastFrontierMultiSlotWhitenedCheck16384` across all `slot : Fin L`. -/
theorem fastFrontierMultiSlotWhitenedCheck16384_sound {L d1 d2 r k : Nat}
    (wRows pCols qCols : List (List Int)) (epsMahSq : Int)
    (z1Slots z2Slots : List (List Int))
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hpLen : pCols.length = k) (hpD1 : ∀ col ∈ pCols, col.length = d1)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hz1Len : z1Slots.length = L) (hz1D1 : ∀ z1 ∈ z1Slots, z1.length = d1)
    (hz2Len : z2Slots.length = L) (hz2D2 : ∀ z2 ∈ z2Slots, z2.length = d2)
    (hCheck : fastFrontierMultiSlotWhitenedCheck16384 wRows pCols qCols epsMahSq z1Slots z2Slots = true) :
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
    cases z1Slots with | nil => nomatch hz1Len | cons z1 z1Rest =>
    cases z2Slots with | nil => nomatch hz2Len | cons z2 z2Rest =>
    unfold fastFrontierMultiSlotWhitenedCheck16384 at hCheck
    dsimp only at hCheck
    rw [Bool.and_eq_true, decide_eq_true_eq] at hCheck
    rcases hCheck with ⟨h0, hRest⟩
    intro ⟨idx, isLt⟩
    cases idx with
    | zero =>
      dsimp only [listGetRow]
      rw [← fastFrontierWhitenedResidualSq16384_eq wRows pCols qCols z1 z2
            hwLen hwK hpLen hpD1 hqLen hqD2
            (hz1D1 z1 (List.Mem.head z1Rest)) (hz2D2 z2 (List.Mem.head z2Rest))]
      exact h0
    | succ j =>
      exact ih z1Rest z2Rest
        (Nat.succ.inj hz1Len) (fun z hz => hz1D1 z (List.Mem.tail z1 hz))
        (Nat.succ.inj hz2Len) (fun z hz => hz2D2 z (List.Mem.tail z2 hz))
        hRest ⟨j, Nat.lt_of_succ_lt_succ isLt⟩

/-- Soundness of `fastFrontierMultiSlotIsoCheck16384` across all `slot : Fin L`. -/
theorem fastFrontierMultiSlotIsoCheck16384_sound {L d1 d2 k : Nat}
    (pCols qCols : List (List Int)) (epsIsoSq : Int)
    (z1Slots z2Slots : List (List Int))
    (hpLen : pCols.length = k) (hpD1 : ∀ col ∈ pCols, col.length = d1)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hz1Len : z1Slots.length = L) (hz1D1 : ∀ z1 ∈ z1Slots, z1.length = d1)
    (hz2Len : z2Slots.length = L) (hz2D2 : ∀ z2 ∈ z2Slots, z2.length = d2)
    (hCheck : fastFrontierMultiSlotIsoCheck16384 pCols qCols epsIsoSq z1Slots z2Slots = true) :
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
    cases z1Slots with | nil => nomatch hz1Len | cons z1 z1Rest =>
    cases z2Slots with | nil => nomatch hz2Len | cons z2 z2Rest =>
    unfold fastFrontierMultiSlotIsoCheck16384 at hCheck
    dsimp only at hCheck
    rw [Bool.and_eq_true, decide_eq_true_eq] at hCheck
    rcases hCheck with ⟨h0, hRest⟩
    intro ⟨idx, isLt⟩
    cases idx with
    | zero =>
      dsimp only [listGetRow]
      rw [← fastFrontierAlignmentResidualSq16384_eq pCols qCols z1 z2
            hpLen hpD1 hqLen hqD2
            (hz1D1 z1 (List.Mem.head z1Rest)) (hz2D2 z2 (List.Mem.head z2Rest))]
      exact h0
    | succ j =>
      exact ih z1Rest z2Rest
        (Nat.succ.inj hz1Len) (fun z hz => hz1D1 z (List.Mem.tail z1 hz))
        (Nat.succ.inj hz2Len) (fun z hz => hz2D2 z (List.Mem.tail z2 hz))
        hRest ⟨j, Nat.lt_of_succ_lt_succ isLt⟩

/-- Soundness of `fastFrontierMultiSlotInSpanCheck16384` across all `slot : Fin L`. -/
theorem fastFrontierMultiSlotInSpanCheck16384_sound {L d2 rSpan k : Nat}
    (wSpanRows : List (List Int)) (muSpan : List Int) (sSpan : Int)
    (qCols : List (List Int)) (epsSpanSq : Int) (z2Slots : List (List Int))
    (hwSpanLen : wSpanRows.length = rSpan) (hwSpanK : ∀ row ∈ wSpanRows, row.length = k)
    (hMu : muSpan.length = k)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hzLen : z2Slots.length = L) (hzD2 : ∀ z2 ∈ z2Slots, z2.length = d2)
    (hCheck : fastFrontierMultiSlotInSpanCheck16384 wSpanRows muSpan sSpan qCols epsSpanSq z2Slots = true) :
    ∀ slot : Fin L,
      InSpanShiftSq
        (matOfRows rSpan k wSpanRows) (vecOfList k muSpan) sSpan
        (matOfCols d2 k qCols)
        (vecOfList d2 (listGetRow z2Slots slot.val)) ≤ epsSpanSq := by
  induction L generalizing z2Slots with
  | zero =>
    intro slot
    exact absurd slot.isLt (Nat.not_lt_zero slot.val)
  | succ n ih =>
    cases z2Slots with
    | nil => nomatch hzLen
    | cons z0 zRest =>
      unfold fastFrontierMultiSlotInSpanCheck16384 at hCheck
      rw [Bool.and_eq_true, decide_eq_true_eq] at hCheck
      rcases hCheck with ⟨h0, hRest⟩
      intro ⟨idx, isLt⟩
      cases idx with
      | zero =>
        dsimp only [listGetRow]
        rw [← fastFrontierInSpanShiftSq16384_eq wSpanRows muSpan sSpan qCols z0
              hwSpanLen hwSpanK hMu hqLen hqD2 (hzD2 z0 (List.Mem.head zRest))]
        exact h0
      | succ j =>
        exact ih zRest
          (Nat.succ.inj hzLen) (fun z hz => hzD2 z (List.Mem.tail z0 hz))
          hRest ⟨j, Nat.lt_of_succ_lt_succ isLt⟩

/-- Soundness of `fastFrontierMultiSlotSpokeToHubWhitenedCheck16384` across all `slot : Fin L`. -/
theorem fastFrontierMultiSlotSpokeToHubWhitenedCheck16384_sound {L dSpoke r kHub : Nat}
    (wRows pCols : List (List Int)) (epsHubMahSq : Int)
    (zSpokeSlots uHubSlots : List (List Int))
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = kHub)
    (hpLen : pCols.length = kHub) (hpD : ∀ col ∈ pCols, col.length = dSpoke)
    (hzLen : zSpokeSlots.length = L) (hzD : ∀ z ∈ zSpokeSlots, z.length = dSpoke)
    (huLen : uHubSlots.length = L) (huK : ∀ u ∈ uHubSlots, u.length = kHub)
    (hCheck :
      fastFrontierMultiSlotSpokeToHubWhitenedCheck16384 wRows pCols epsHubMahSq
        zSpokeSlots uHubSlots = true) :
    ∀ slot : Fin L,
      SpokeToHubWhitenedResidualSq
        (matOfRows r kHub wRows) (matOfCols dSpoke kHub pCols)
        (vecOfList dSpoke (listGetRow zSpokeSlots slot.val))
        (vecOfList kHub (listGetRow uHubSlots slot.val)) ≤ epsHubMahSq := by
  induction L generalizing zSpokeSlots uHubSlots with
  | zero =>
    intro slot
    exact absurd slot.isLt (Nat.not_lt_zero slot.val)
  | succ n ih =>
    cases zSpokeSlots with | nil => nomatch hzLen | cons z0 zRest =>
    cases uHubSlots with | nil => nomatch huLen | cons u0 uRest =>
    unfold fastFrontierMultiSlotSpokeToHubWhitenedCheck16384 at hCheck
    dsimp only at hCheck
    rw [Bool.and_eq_true, decide_eq_true_eq] at hCheck
    rcases hCheck with ⟨h0, hRest⟩
    intro ⟨idx, isLt⟩
    cases idx with
    | zero =>
      dsimp only [listGetRow]
      rw [← fastFrontierSpokeToHubWhitenedSq16384_eq wRows pCols z0 u0
            hwLen hwK hpLen hpD
            (hzD z0 (List.Mem.head zRest)) (huK u0 (List.Mem.head uRest))]
      exact h0
    | succ j =>
      exact ih zRest uRest
        (Nat.succ.inj hzLen) (fun z hz => hzD z (List.Mem.tail z0 hz))
        (Nat.succ.inj huLen) (fun u hu => huK u (List.Mem.tail u0 hu))
        hRest ⟨j, Nat.lt_of_succ_lt_succ isLt⟩

/-- Soundness of `fastFrontierMultiSlotSpokeToHubIsoCheck16384` across all `slot : Fin L`. -/
theorem fastFrontierMultiSlotSpokeToHubIsoCheck16384_sound {L dSpoke kHub : Nat}
    (pCols : List (List Int)) (epsHubIsoSq : Int)
    (zSpokeSlots uHubSlots : List (List Int))
    (hpLen : pCols.length = kHub) (hpD : ∀ col ∈ pCols, col.length = dSpoke)
    (hzLen : zSpokeSlots.length = L) (hzD : ∀ z ∈ zSpokeSlots, z.length = dSpoke)
    (huLen : uHubSlots.length = L) (huK : ∀ u ∈ uHubSlots, u.length = kHub)
    (hCheck :
      fastFrontierMultiSlotSpokeToHubIsoCheck16384 pCols epsHubIsoSq
        zSpokeSlots uHubSlots = true) :
    ∀ slot : Fin L,
      SpokeToHubResidualSq
        (matOfCols dSpoke kHub pCols)
        (vecOfList dSpoke (listGetRow zSpokeSlots slot.val))
        (vecOfList kHub (listGetRow uHubSlots slot.val)) ≤ epsHubIsoSq := by
  induction L generalizing zSpokeSlots uHubSlots with
  | zero =>
    intro slot
    exact absurd slot.isLt (Nat.not_lt_zero slot.val)
  | succ n ih =>
    cases zSpokeSlots with | nil => nomatch hzLen | cons z0 zRest =>
    cases uHubSlots with | nil => nomatch huLen | cons u0 uRest =>
    unfold fastFrontierMultiSlotSpokeToHubIsoCheck16384 at hCheck
    dsimp only at hCheck
    rw [Bool.and_eq_true, decide_eq_true_eq] at hCheck
    rcases hCheck with ⟨h0, hRest⟩
    intro ⟨idx, isLt⟩
    cases idx with
    | zero =>
      dsimp only [listGetRow]
      rw [← fastFrontierSpokeToHubResidualSq16384_eq pCols z0 u0
            hpLen hpD
            (hzD z0 (List.Mem.head zRest)) (huK u0 (List.Mem.head uRest))]
      exact h0
    | succ j =>
      exact ih zRest uRest
        (Nat.succ.inj hzLen) (fun z hz => hzD z (List.Mem.tail z0 hz))
        (Nat.succ.inj huLen) (fun u hu => huK u (List.Mem.tail u0 hu))
        hRest ⟨j, Nat.lt_of_succ_lt_succ isLt⟩

private def optionPassOfDualFr {k : Nat} (d : DualFirewallDecision k) : Option (Vec k) :=
  match d with
  | .PassQuantized code => some code
  | .AbstainMargin => none
  | .RejectNullAnomaly => none
  | .RejectInSpanShift => none

private theorem fastFrontierHybridSingleSlot16384_eq {d2 r rSpan k : Nat}
    (qCols wRows wSpanRows : List (List Int))
    (muSpan h g : List Int)
    (s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z2 : List Int)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hwSpanLen : wSpanRows.length = rSpan) (hwSpanK : ∀ row ∈ wSpanRows, row.length = k)
    (hMu : muSpan.length = k) (hh : h.length = k) (hg : g.length = r)
    (hz2 : z2.length = d2) :
    Option.map (vecOfList k)
      (fastFrontierHybridSingleSlot16384 qCols wRows wSpanRows muSpan h g
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2) =
      optionPassOfDualFr
        (evaluateDualFirewall
          (matOfCols d2 k qCols) (matOfRows r k wRows) (matOfRows rSpan k wSpanRows)
          (vecOfList k muSpan) (vecOfList k h) (vecOfList r g)
          s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq
          (vecOfList d2 z2)) := by
  unfold fastFrontierHybridSingleSlot16384 fastFrontierOptionOfDual
  rw [← fastFrontierDualFirewall16384_eq qCols wRows wSpanRows muSpan h g
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2
        hqLen hqD2 hwLen hwK hwSpanLen hwSpanK hMu hh hg hz2]
  cases fastFrontierDualFirewall16384 qCols wRows wSpanRows muSpan h g
          s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2 <;> rfl

private theorem fastFrontierHybridPairSlots16384_eq
    (qCols wRows wSpanRows : List (List Int))
    (muSpan hA gA hB gB : List Int)
    (s sMah sSpan q tauA tauB epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (zA zB : List Int) :
    fastFrontierHybridPairSlots16384 qCols wRows wSpanRows muSpan hA gA hB gB
        s sMah sSpan q tauA tauB epsMahSq epsIsoSq epsNullSq epsSpanSq zA zB =
      (fastFrontierHybridSingleSlot16384 qCols wRows wSpanRows muSpan hA gA
         s sMah sSpan q tauA epsMahSq epsIsoSq epsNullSq epsSpanSq zA,
       fastFrontierHybridSingleSlot16384 qCols wRows wSpanRows muSpan hB gB
         s sMah sSpan q tauB epsMahSq epsIsoSq epsNullSq epsSpanSq zB) := by
  unfold fastFrontierHybridPairSlots16384 fastFrontierHybridSingleSlot16384
    fastFrontierDualFirewall16384
  rw [frColProjPair16384_eq]
  dsimp only
  simp only [withStrictFrVec_eq]
  rw [frNullSqGivenU2Pair_eq]

private def frHybridSlotsSlow
    (qCols wRows wSpanRows : List (List Int))
    (muSpan : List Int)
    (s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (fallbackTokens : List Int)
    (z2Slots : List (List Int)) :
    List (List Int) → List (List Int) → List Int → Nat → FastHybridRoute :=
  match z2Slots with
  | [] => fun _ _ _ _ => FastHybridRoute.FastLatent []
  | z2 :: z2Rest => fun hRows gRows taus slotIdx =>
    let h := headRowFr hRows
    let g := headRowFr gRows
    let tau := headScalarFr taus
    Option.casesOn
      (fastFrontierHybridSingleSlot16384 qCols wRows wSpanRows muSpan h g
        s sMah sSpan q tau epsMahSq epsIsoSq epsNullSq epsSpanSq z2)
      (FastHybridRoute.FallbackText fallbackTokens slotIdx)
      fun code =>
        FastHybridRoute.casesOn
          (frHybridSlotsSlow qCols wRows wSpanRows muSpan
            s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq
            fallbackTokens z2Rest
            (tailRowsFr hRows) (tailRowsFr gRows) (tailScalarsFr taus) (slotIdx + 1))
          (fun tailCodes => FastHybridRoute.FastLatent (code :: tailCodes))
          (fun toks haltedIdx => FastHybridRoute.FallbackText toks haltedIdx)
termination_by structural z2Slots

private theorem fastFrontierHybridSlotsAux16384_eq_slow
    (qCols wRows wSpanRows : List (List Int))
    (muSpan : List Int)
    (s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (fallbackTokens : List Int) :
    ∀ (z2Slots hRows gRows : List (List Int)) (taus : List Int) (slotIdx : Nat),
      fastFrontierHybridSlotsAux16384 qCols wRows wSpanRows muSpan
          s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq
          fallbackTokens z2Slots hRows gRows taus slotIdx =
        frHybridSlotsSlow qCols wRows wSpanRows muSpan
          s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq
          fallbackTokens z2Slots hRows gRows taus slotIdx
  | [], _, _, _, _ => rfl
  | [z2], hRows, gRows, taus, slotIdx => by
    unfold fastFrontierHybridSlotsAux16384 frHybridSlotsSlow
    dsimp only
    cases fastFrontierHybridSingleSlot16384 qCols wRows wSpanRows muSpan
      (headRowFr hRows) (headRowFr gRows)
      s sMah sSpan q (headScalarFr taus)
      epsMahSq epsIsoSq epsNullSq epsSpanSq z2 <;> rfl
  | zA :: zB :: z2Rest, hRows, gRows, taus, slotIdx => by
    let hA := headRowFr hRows
    let gA := headRowFr gRows
    let tauA := headScalarFr taus
    let hRows1 := tailRowsFr hRows
    let gRows1 := tailRowsFr gRows
    let taus1 := tailScalarsFr taus
    let hB := headRowFr hRows1
    let gB := headRowFr gRows1
    let tauB := headScalarFr taus1
    change
      (Prod.casesOn
        (fastFrontierHybridPairSlots16384 qCols wRows wSpanRows muSpan hA gA hB gB
          s sMah sSpan q tauA tauB epsMahSq epsIsoSq epsNullSq epsSpanSq zA zB)
        (fun optA optB =>
          Option.casesOn optA
            (FastHybridRoute.FallbackText fallbackTokens slotIdx)
            fun codeA =>
              Option.casesOn optB
                (FastHybridRoute.FallbackText fallbackTokens (slotIdx + 1))
                fun codeB =>
                  FastHybridRoute.casesOn
                    (fastFrontierHybridSlotsAux16384 qCols wRows wSpanRows muSpan
                      s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq
                      fallbackTokens z2Rest
                      (tailRowsFr hRows1) (tailRowsFr gRows1) (tailScalarsFr taus1)
                      (slotIdx + 1 + 1))
                    (fun tailCodes => FastHybridRoute.FastLatent (codeA :: codeB :: tailCodes))
                    (fun toks haltedIdx => FastHybridRoute.FallbackText toks haltedIdx)) : FastHybridRoute) =
      Option.casesOn
        (fastFrontierHybridSingleSlot16384 qCols wRows wSpanRows muSpan hA gA
          s sMah sSpan q tauA epsMahSq epsIsoSq epsNullSq epsSpanSq zA)
        (FastHybridRoute.FallbackText fallbackTokens slotIdx)
        fun codeA =>
          FastHybridRoute.casesOn
            (Option.casesOn
              (fastFrontierHybridSingleSlot16384 qCols wRows wSpanRows muSpan hB gB
                s sMah sSpan q tauB epsMahSq epsIsoSq epsNullSq epsSpanSq zB)
              (FastHybridRoute.FallbackText fallbackTokens (slotIdx + 1))
              fun codeB =>
                FastHybridRoute.casesOn
                  (frHybridSlotsSlow qCols wRows wSpanRows muSpan
                    s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq
                    fallbackTokens z2Rest
                    (tailRowsFr hRows1) (tailRowsFr gRows1) (tailScalarsFr taus1)
                    (slotIdx + 1 + 1))
                  (fun tailCodes => FastHybridRoute.FastLatent (codeB :: tailCodes))
                  (fun toks haltedIdx => FastHybridRoute.FallbackText toks haltedIdx))
            (fun tailCodes => FastHybridRoute.FastLatent (codeA :: tailCodes))
            (fun toks haltedIdx => FastHybridRoute.FallbackText toks haltedIdx)
    rw [fastFrontierHybridPairSlots16384_eq]
    dsimp only
    cases fastFrontierHybridSingleSlot16384 qCols wRows wSpanRows muSpan hA gA
        s sMah sSpan q tauA epsMahSq epsIsoSq epsNullSq epsSpanSq zA with
    | none => rfl
    | some codeA =>
      dsimp only
      cases fastFrontierHybridSingleSlot16384 qCols wRows wSpanRows muSpan hB gB
          s sMah sSpan q tauB epsMahSq epsIsoSq epsNullSq epsSpanSq zB with
      | none => rfl
      | some codeB =>
        dsimp only
        rw [fastFrontierHybridSlotsAux16384_eq_slow qCols wRows wSpanRows muSpan
              s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq
              fallbackTokens z2Rest
              (tailRowsFr hRows1) (tailRowsFr gRows1) (tailScalarsFr taus1)
              (slotIdx + 1 + 1)]
        cases frHybridSlotsSlow qCols wRows wSpanRows muSpan
            s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq
            fallbackTokens z2Rest
            (tailRowsFr hRows1) (tailRowsFr gRows1) (tailScalarsFr taus1)
            (slotIdx + 1 + 1) <;> rfl

private theorem frHybridSlotsSlow_eq {d2 r rSpan k dTok : Nat} :
    ∀ (rem : Nat)
      (qCols wRows wSpanRows : List (List Int))
      (muSpan : List Int)
      (hRows gRows : List (List Int))
      (s sMah sSpan q : Int)
      (taus : List Int)
      (epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
      (z2Slots : List (List Int))
      (fallbackTokens : List Int)
      (baseIdx : Nat),
      qCols.length = k →
      (∀ col ∈ qCols, col.length = d2) →
      wRows.length = r →
      (∀ row ∈ wRows, row.length = k) →
      wSpanRows.length = rSpan →
      (∀ row ∈ wSpanRows, row.length = k) →
      muSpan.length = k →
      hRows.length = rem →
      (∀ row ∈ hRows, row.length = k) →
      gRows.length = rem →
      (∀ row ∈ gRows, row.length = r) →
      taus.length = rem →
      z2Slots.length = rem →
      (∀ z2 ∈ z2Slots, z2.length = d2) →
      hybridRouteOfFast rem k dTok
        (frHybridSlotsSlow qCols wRows wSpanRows muSpan
          s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq
          fallbackTokens z2Slots hRows gRows taus baseIdx) =
        evalHubSlotsCanonAux rem
          (matOfCols d2 k qCols) (matOfRows r k wRows) (matOfRows rSpan k wSpanRows)
          (vecOfList k muSpan)
          (matOfRows rem k hRows) (matOfRows rem r gRows)
          s sMah sSpan q (vecOfList rem taus)
          epsMahSq epsIsoSq epsNullSq epsSpanSq
          (fun slot => vecOfList d2 (listGetRow z2Slots slot.val))
          (vecOfList dTok fallbackTokens) baseIdx
  | 0, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, z2Slots, _, _,
      _, _, _, _, _, _, _, _, _, _, _, _, hzLen, _ => by
    cases z2Slots with
    | cons _ _ => nomatch hzLen
    | nil =>
      unfold frHybridSlotsSlow evalHubSlotsCanonAux hybridRouteOfFast
      apply congrArg HybridRoute.FastLatent
      funext slot
      exact absurd slot.isLt (Nat.not_lt_zero slot.val)
  | n + 1, qCols, wRows, wSpanRows, muSpan, hRows, gRows,
      s, sMah, sSpan, q, taus, epsMahSq, epsIsoSq, epsNullSq, epsSpanSq,
      z2Slots, fallbackTokens, baseIdx,
      hqLen, hqD2, hwLen, hwK, hwSpanLen, hwSpanK, hMu,
      hhLen, hhK, hgLen, hgR, htLen, hzLen, hzD2 => by
    cases z2Slots with | nil => nomatch hzLen | cons z0 zRest =>
    cases hRows with | nil => nomatch hhLen | cons h0 hRest =>
    cases gRows with | nil => nomatch hgLen | cons g0 gRest =>
    cases taus with | nil => nomatch htLen | cons t0 tRest =>
    unfold frHybridSlotsSlow evalHubSlotsCanonAux
    dsimp only [headRowFr, tailRowsFr, headScalarFr, tailScalarsFr]
    have hh0 : h0.length = k := hhK h0 (List.Mem.head hRest)
    have hg0 : g0.length = r := hgR g0 (List.Mem.head gRest)
    have hz0 : z0.length = d2 := hzD2 z0 (List.Mem.head zRest)
    have hSlotEq :=
      fastFrontierHybridSingleSlot16384_eq qCols wRows wSpanRows muSpan h0 g0
        s sMah sSpan q t0 epsMahSq epsIsoSq epsNullSq epsSpanSq z0
        hqLen hqD2 hwLen hwK hwSpanLen hwSpanK hMu hh0 hg0 hz0
    have hMatH0 :
        matOfRows (n + 1) k (h0 :: hRest) ⟨0, Nat.zero_lt_succ n⟩ = vecOfList k h0 := rfl
    have hMatG0 :
        matOfRows (n + 1) r (g0 :: gRest) ⟨0, Nat.zero_lt_succ n⟩ = vecOfList r g0 := rfl
    have hTau0 :
        vecOfList (n + 1) (t0 :: tRest) ⟨0, Nat.zero_lt_succ n⟩ = t0 := rfl
    have hZ0 :
        vecOfList d2 (listGetRow (z0 :: zRest) 0) = vecOfList d2 z0 := rfl
    rw [hMatH0, hMatG0, hTau0, hZ0]
    cases hFast0 :
        fastFrontierHybridSingleSlot16384 qCols wRows wSpanRows muSpan h0 g0
          s sMah sSpan q t0 epsMahSq epsIsoSq epsNullSq epsSpanSq z0 with
    | none =>
      rw [hFast0] at hSlotEq
      dsimp only [Option.map] at hSlotEq
      cases hCanon0 :
          evaluateDualFirewall
            (matOfCols d2 k qCols) (matOfRows r k wRows) (matOfRows rSpan k wSpanRows)
            (vecOfList k muSpan) (vecOfList k h0) (vecOfList r g0)
            s sMah sSpan q t0 epsMahSq epsIsoSq epsNullSq epsSpanSq (vecOfList d2 z0) with
      | PassQuantized _ => rw [hCanon0] at hSlotEq; nomatch hSlotEq
      | AbstainMargin => rfl
      | RejectNullAnomaly => rfl
      | RejectInSpanShift => rfl
    | some code0 =>
      rw [hFast0] at hSlotEq
      dsimp only [Option.map] at hSlotEq
      cases hCanon0 :
          evaluateDualFirewall
            (matOfCols d2 k qCols) (matOfRows r k wRows) (matOfRows rSpan k wSpanRows)
            (vecOfList k muSpan) (vecOfList k h0) (vecOfList r g0)
            s sMah sSpan q t0 epsMahSq epsIsoSq epsNullSq epsSpanSq (vecOfList d2 z0) with
      | AbstainMargin => rw [hCanon0] at hSlotEq; nomatch hSlotEq
      | RejectNullAnomaly => rw [hCanon0] at hSlotEq; nomatch hSlotEq
      | RejectInSpanShift => rw [hCanon0] at hSlotEq; nomatch hSlotEq
      | PassQuantized canonCode0 =>
        rw [hCanon0] at hSlotEq
        dsimp only [optionPassOfDualFr] at hSlotEq
        injection hSlotEq with hCode0Eq
        dsimp only
        have hTailIH :=
          frHybridSlotsSlow_eq (dTok := dTok) n qCols wRows wSpanRows muSpan hRest gRest
            s sMah sSpan q tRest epsMahSq epsIsoSq epsNullSq epsSpanSq
            zRest fallbackTokens (baseIdx + 1)
            hqLen hqD2 hwLen hwK hwSpanLen hwSpanK hMu
            (Nat.succ.inj hhLen) (fun r' hr' => hhK r' (List.Mem.tail h0 hr'))
            (Nat.succ.inj hgLen) (fun r' hr' => hgR r' (List.Mem.tail g0 hr'))
            (Nat.succ.inj htLen)
            (Nat.succ.inj hzLen) (fun z' hz' => hzD2 z' (List.Mem.tail z0 hz'))
        have hHTailEq :
            (fun slot : Fin n =>
              matOfRows (n + 1) k (h0 :: hRest) ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩) =
              matOfRows n k hRest := rfl
        have hGTailEq :
            (fun slot : Fin n =>
              matOfRows (n + 1) r (g0 :: gRest) ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩) =
              matOfRows n r gRest := rfl
        have hTauTailEq :
            (fun slot : Fin n =>
              vecOfList (n + 1) (t0 :: tRest) ⟨slot.val + 1, Nat.succ_lt_succ slot.isLt⟩) =
              vecOfList n tRest := rfl
        have hZTailEq :
            (fun slot : Fin n =>
              vecOfList d2 (listGetRow (z0 :: zRest) (slot.val + 1))) =
              (fun slot : Fin n => vecOfList d2 (listGetRow zRest slot.val)) := rfl
        rw [hHTailEq, hGTailEq, hTauTailEq, hZTailEq]
        cases hTailFast :
            frHybridSlotsSlow qCols wRows wSpanRows muSpan
              s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq
              fallbackTokens zRest hRest gRest tRest (baseIdx + 1) with
        | FallbackText toks haltedIdx =>
          rw [hTailFast] at hTailIH
          dsimp only [hybridRouteOfFast] at hTailIH ⊢
          rw [← hTailIH]
        | FastLatent tailCodes =>
          rw [hTailFast] at hTailIH
          dsimp only [hybridRouteOfFast] at hTailIH ⊢
          rw [← hTailIH]
          dsimp only
          apply congrArg HybridRoute.FastLatent
          funext ⟨idx, isLt⟩
          cases idx with
          | zero => exact hCode0Eq
          | succ j => rfl

/-- Exact decision and payload reflection between `fastFrontierHybridBus16384`
    and `evaluateFrontierHybridBus`. -/
theorem fastFrontierHybridBus16384_eq {L d2 r rSpan k dTok : Nat}
    (qCols wRows wSpanRows : List (List Int))
    (muSpan : List Int)
    (hRows gRows : List (List Int))
    (s sMah sSpan q : Int)
    (taus : List Int)
    (epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z2Slots : List (List Int))
    (fallbackTokens : List Int)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hwSpanLen : wSpanRows.length = rSpan) (hwSpanK : ∀ row ∈ wSpanRows, row.length = k)
    (hMu : muSpan.length = k)
    (hhLen : hRows.length = L) (hhK : ∀ row ∈ hRows, row.length = k)
    (hgLen : gRows.length = L) (hgR : ∀ row ∈ gRows, row.length = r)
    (htLen : taus.length = L)
    (hzLen : z2Slots.length = L) (hzD2 : ∀ z2 ∈ z2Slots, z2.length = d2) :
    hybridRouteOfFast L k dTok
      (fastFrontierHybridBus16384 qCols wRows wSpanRows muSpan hRows gRows
        s sMah sSpan q taus epsMahSq epsIsoSq epsNullSq epsSpanSq
        z2Slots fallbackTokens) =
      evaluateFrontierHybridBus
        (matOfCols d2 k qCols) (matOfRows r k wRows) (matOfRows rSpan k wSpanRows)
        (vecOfList k muSpan)
        (matOfRows L k hRows) (matOfRows L r gRows)
        s sMah sSpan q (vecOfList L taus)
        epsMahSq epsIsoSq epsNullSq epsSpanSq
        (fun slot => vecOfList d2 (listGetRow z2Slots slot.val))
        (vecOfList dTok fallbackTokens) := by
  unfold fastFrontierHybridBus16384
  rw [fastFrontierHybridSlotsAux16384_eq_slow]
  exact frHybridSlotsSlow_eq L qCols wRows wSpanRows muSpan hRows gRows
    s sMah sSpan q taus epsMahSq epsIsoSq epsNullSq epsSpanSq
    z2Slots fallbackTokens 0
    hqLen hqD2 hwLen hwK hwSpanLen hwSpanK hMu
    hhLen hhK hgLen hgR htLen hzLen hzD2

private theorem frHybridSlotsSlow_halted_lt :
    ∀ (rem : Nat)
      (qCols wRows wSpanRows : List (List Int))
      (muSpan : List Int)
      (s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
      (fallbackTokens : List Int)
      (z2Slots hRows gRows : List (List Int))
      (taus : List Int)
      (baseIdx : Nat)
      (toks : List Int) (haltedIdx : Nat),
      z2Slots.length = rem →
      frHybridSlotsSlow qCols wRows wSpanRows muSpan
        s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq
        fallbackTokens z2Slots hRows gRows taus baseIdx =
        FastHybridRoute.FallbackText toks haltedIdx →
      toks = fallbackTokens ∧ baseIdx ≤ haltedIdx ∧ haltedIdx < baseIdx + rem
  | 0, _, _, _, _, _, _, _, _, _, _, _, _, _, z2Slots, _, _, _, _, _, _, hzLen, hOut => by
    cases z2Slots with
    | cons _ _ => nomatch hzLen
    | nil => nomatch hOut
  | n + 1, qCols, wRows, wSpanRows, muSpan,
      s, sMah, sSpan, q, epsMahSq, epsIsoSq, epsNullSq, epsSpanSq,
      fallbackTokens, z2Slots, hRows, gRows, taus, baseIdx, toks, haltedIdx, hzLen, hOut => by
    cases z2Slots with
    | nil => nomatch hzLen
    | cons z0 zRest =>
      unfold frHybridSlotsSlow at hOut
      dsimp only at hOut
      cases hSlot0 :
          fastFrontierHybridSingleSlot16384 qCols wRows wSpanRows muSpan
            (headRowFr hRows) (headRowFr gRows)
            s sMah sSpan q (headScalarFr taus)
            epsMahSq epsIsoSq epsNullSq epsSpanSq z0 with
      | none =>
        rw [hSlot0] at hOut
        dsimp only at hOut
        injection hOut with hTokEq hIdxEq
        refine ⟨hTokEq.symm, ?_, ?_⟩
        · omega
        · omega
      | some code0 =>
        rw [hSlot0] at hOut
        dsimp only at hOut
        cases hTail :
            frHybridSlotsSlow qCols wRows wSpanRows muSpan
              s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq
              fallbackTokens zRest
              (tailRowsFr hRows) (tailRowsFr gRows) (tailScalarsFr taus) (baseIdx + 1) with
        | FastLatent _ =>
          rw [hTail] at hOut
          nomatch hOut
        | FallbackText toks' haltedIdx' =>
          rw [hTail] at hOut
          dsimp only at hOut
          injection hOut with hTokEq hIdxEq
          rcases frHybridSlotsSlow_halted_lt n qCols wRows wSpanRows muSpan
              s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq
              fallbackTokens zRest
              (tailRowsFr hRows) (tailRowsFr gRows) (tailScalarsFr taus) (baseIdx + 1)
              toks' haltedIdx' (Nat.succ.inj hzLen) hTail with ⟨hTokTail, hLo, hHi⟩
          refine ⟨Eq.trans hTokEq.symm hTokTail, ?_, ?_⟩
          · omega
          · omega

private theorem fastFrontierHybridSlotsAux16384_halted_lt
    (rem : Nat)
    (qCols wRows wSpanRows : List (List Int))
    (muSpan : List Int)
    (s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (fallbackTokens : List Int)
    (z2Slots hRows gRows : List (List Int))
    (taus : List Int)
    (baseIdx : Nat)
    (toks : List Int) (haltedIdx : Nat)
    (hzLen : z2Slots.length = rem)
    (hOut :
      fastFrontierHybridSlotsAux16384 qCols wRows wSpanRows muSpan
        s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq
        fallbackTokens z2Slots hRows gRows taus baseIdx =
        FastHybridRoute.FallbackText toks haltedIdx) :
    toks = fallbackTokens ∧ baseIdx ≤ haltedIdx ∧ haltedIdx < baseIdx + rem := by
  rw [fastFrontierHybridSlotsAux16384_eq_slow] at hOut
  exact frHybridSlotsSlow_halted_lt rem qCols wRows wSpanRows muSpan
    s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq
    fallbackTokens z2Slots hRows gRows taus baseIdx toks haltedIdx hzLen hOut

/-- Conditional soundness of `fastFrontierHybridBus16384`, with the same shape as
    `HybridProtocol.fastEvaluateHybridBus_sound`. Hypotheses: `0 < sMah`; the fallback payload
    satisfies the caller-supplied predicate `FallbackSafe`; and, if the route is `FastLatent`,
    the boolean pair residual checks `fastFrontierMultiSlotWhitenedCheck16384` and
    `fastFrontierMultiSlotIsoCheck16384` on the source and target slot lists return `true`
    (nothing is assumed when the route is `FallbackText`). Conclusion: the route satisfies
    `HybridRouteSafe`. The statement has no dimension bound. -/
theorem fastFrontierHybridBus16384_sound {L d1 d2 r rSpan k dTok : Nat}
    (pCols qCols wRows wSpanRows : List (List Int))
    (muSpan : List Int)
    (hRows gRows : List (List Int))
    (s sMah sSpan q : Int)
    (taus : List Int)
    (epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z1Slots z2Slots : List (List Int))
    (fallbackTokens : List Int)
    (FallbackSafe : Vec dTok → Prop)
    (hsMah : 0 < sMah)
    (hFallbackSafe : FallbackSafe (vecOfList dTok fallbackTokens))
    (hpLen : pCols.length = k) (hpD1 : ∀ col ∈ pCols, col.length = d1)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hwSpanLen : wSpanRows.length = rSpan) (hwSpanK : ∀ row ∈ wSpanRows, row.length = k)
    (hMu : muSpan.length = k)
    (hhLen : hRows.length = L) (hhK : ∀ row ∈ hRows, row.length = k)
    (hgLen : gRows.length = L) (hgR : ∀ row ∈ gRows, row.length = r)
    (htLen : taus.length = L)
    (hz1Len : z1Slots.length = L) (hz1D1 : ∀ z1 ∈ z1Slots, z1.length = d1)
    (hz2Len : z2Slots.length = L) (hz2D2 : ∀ z2 ∈ z2Slots, z2.length = d2)
    (hWhitenedOnFast :
      (∃ pkt, fastFrontierHybridBus16384 qCols wRows wSpanRows muSpan hRows gRows
                s sMah sSpan q taus epsMahSq epsIsoSq epsNullSq epsSpanSq
                z2Slots fallbackTokens = FastHybridRoute.FastLatent pkt) →
      fastFrontierMultiSlotWhitenedCheck16384 wRows pCols qCols epsMahSq z1Slots z2Slots = true ∧
      fastFrontierMultiSlotIsoCheck16384 pCols qCols epsIsoSq z1Slots z2Slots = true) :
    HybridRouteSafe
      (matOfCols d1 k pCols) (matOfCols d2 k qCols) (matOfRows rSpan k wSpanRows)
      (vecOfList k muSpan) (matOfRows L k hRows)
      s sSpan q (vecOfList L taus) epsNullSq epsSpanSq
      (fun slot => vecOfList d1 (listGetRow z1Slots slot.val))
      (fun slot => vecOfList d2 (listGetRow z2Slots slot.val))
      FallbackSafe
      (hybridRouteOfFast L k dTok
        (fastFrontierHybridBus16384 qCols wRows wSpanRows muSpan hRows gRows
          s sMah sSpan q taus epsMahSq epsIsoSq epsNullSq epsSpanSq
          z2Slots fallbackTokens)) := by
  cases hFastOut :
      fastFrontierHybridBus16384 qCols wRows wSpanRows muSpan hRows gRows
        s sMah sSpan q taus epsMahSq epsIsoSq epsNullSq epsSpanSq
        z2Slots fallbackTokens with
  | FastLatent pkt =>
    have hRefl :=
      fastFrontierHybridBus16384_eq (dTok := dTok) qCols wRows wSpanRows muSpan hRows gRows
        s sMah sSpan q taus epsMahSq epsIsoSq epsNullSq epsSpanSq
        z2Slots fallbackTokens
        hqLen hqD2 hwLen hwK hwSpanLen hwSpanK hMu
        hhLen hhK hgLen hgR htLen hz2Len hz2D2
    rcases hWhitenedOnFast ⟨pkt, hFastOut⟩ with ⟨hW, hI⟩
    have hMahAll :=
      fastFrontierMultiSlotWhitenedCheck16384_sound
        wRows pCols qCols epsMahSq z1Slots z2Slots
        hwLen hwK hpLen hpD1 hqLen hqD2 hz1Len hz1D1 hz2Len hz2D2 hW
    have hIsoAll :=
      fastFrontierMultiSlotIsoCheck16384_sound
        pCols qCols epsIsoSq z1Slots z2Slots
        hpLen hpD1 hqLen hqD2 hz1Len hz1D1 hz2Len hz2D2 hI
    rw [← hFastOut, hRefl]
    exact (frontier_hybrid_conditional_envelope_safety
      (matOfCols d1 k pCols) (matOfCols d2 k qCols)
      (matOfRows r k wRows) (matOfRows rSpan k wSpanRows)
      (vecOfList k muSpan) (matOfRows L k hRows) (matOfRows L r gRows)
      s sMah sSpan q (vecOfList L taus)
      epsMahSq epsIsoSq epsNullSq epsSpanSq
      (fun slot => vecOfList d1 (listGetRow z1Slots slot.val))
      (fun slot => vecOfList d2 (listGetRow z2Slots slot.val))
      (vecOfList dTok fallbackTokens)
      FallbackSafe hsMah hFallbackSafe
      (fun slot _ _ => ⟨hMahAll slot, hIsoAll slot⟩)).1
  | FallbackText toks haltedIdx =>
    unfold fastFrontierHybridBus16384 at hFastOut
    rcases fastFrontierHybridSlotsAux16384_halted_lt L qCols wRows wSpanRows muSpan
        s sMah sSpan q epsMahSq epsIsoSq epsNullSq epsSpanSq
        fallbackTokens z2Slots hRows gRows taus 0 toks haltedIdx
        hz2Len hFastOut with ⟨hToksEq, _, hLt0⟩
    dsimp only [hybridRouteOfFast, HybridRouteSafe]
    rw [hToksEq]
    refine ⟨?_, hFallbackSafe⟩
    omega

/-- `decide`-ready wrapper around `fastFrontierHybridBus16384_sound` via `fastHybridRouteEqBool`. -/
theorem fastFrontierHybridBus16384_fast_sound {L d1 d2 r rSpan k dTok : Nat}
    (pCols qCols wRows wSpanRows : List (List Int))
    (muSpan : List Int)
    (hRows gRows : List (List Int))
    (s sMah sSpan q : Int)
    (taus : List Int)
    (epsMahSq epsIsoSq epsNullSq epsSpanSq : Int)
    (z1Slots z2Slots : List (List Int))
    (fallbackTokens : List Int)
    (expected : FastHybridRoute)
    (FallbackSafe : Vec dTok → Prop)
    (hsMah : 0 < sMah)
    (hFallbackSafe : FallbackSafe (vecOfList dTok fallbackTokens))
    (hpLen : pCols.length = k) (hpD1 : ∀ col ∈ pCols, col.length = d1)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hwSpanLen : wSpanRows.length = rSpan) (hwSpanK : ∀ row ∈ wSpanRows, row.length = k)
    (hMu : muSpan.length = k)
    (hhLen : hRows.length = L) (hhK : ∀ row ∈ hRows, row.length = k)
    (hgLen : gRows.length = L) (hgR : ∀ row ∈ gRows, row.length = r)
    (htLen : taus.length = L)
    (hz1Len : z1Slots.length = L) (hz1D1 : ∀ z1 ∈ z1Slots, z1.length = d1)
    (hz2Len : z2Slots.length = L) (hz2D2 : ∀ z2 ∈ z2Slots, z2.length = d2)
    (hDecEq :
      fastHybridRouteEqBool
        (fastFrontierHybridBus16384 qCols wRows wSpanRows muSpan hRows gRows
          s sMah sSpan q taus epsMahSq epsIsoSq epsNullSq epsSpanSq
          z2Slots fallbackTokens)
        expected = true)
    (hWhitenedOnFast :
      (∃ pkt, expected = FastHybridRoute.FastLatent pkt) →
      fastFrontierMultiSlotWhitenedCheck16384 wRows pCols qCols epsMahSq z1Slots z2Slots = true ∧
      fastFrontierMultiSlotIsoCheck16384 pCols qCols epsIsoSq z1Slots z2Slots = true) :
    HybridRouteSafe
      (matOfCols d1 k pCols) (matOfCols d2 k qCols) (matOfRows rSpan k wSpanRows)
      (vecOfList k muSpan) (matOfRows L k hRows)
      s sSpan q (vecOfList L taus) epsNullSq epsSpanSq
      (fun slot => vecOfList d1 (listGetRow z1Slots slot.val))
      (fun slot => vecOfList d2 (listGetRow z2Slots slot.val))
      FallbackSafe
      (hybridRouteOfFast L k dTok expected) := by
  have hEq :
      fastFrontierHybridBus16384 qCols wRows wSpanRows muSpan hRows gRows
        s sMah sSpan q taus epsMahSq epsIsoSq epsNullSq epsSpanSq
        z2Slots fallbackTokens = expected :=
    (fastHybridRouteEqBool_eq_true_iff _ _).mp hDecEq
  rw [← hEq]
  exact fastFrontierHybridBus16384_sound pCols qCols wRows wSpanRows muSpan hRows gRows
    s sMah sSpan q taus epsMahSq epsIsoSq epsNullSq epsSpanSq
    z1Slots z2Slots fallbackTokens FallbackSafe hsMah hFallbackSafe
    hpLen hpD1 hqLen hqD2 hwLen hwK hwSpanLen hwSpanK hMu
    hhLen hhK hgLen hgR htLen hz1Len hz1D1 hz2Len hz2D2
    (fun ⟨pkt, hpkt⟩ => hWhitenedOnFast ⟨pkt, Eq.trans hEq.symm hpkt⟩)

/-- Exact reflection between `fastFrontierHubRoute16384` and canonical
    `canonicalHybridEvaluate`. -/
theorem fastFrontierHubRoute16384_eq {L dDst r rSpan kHub dTok : Nat}
    (qDstCols wRows wSpanRows : List (List Int))
    (muSpan : List Int)
    (hRows gRows : List (List Int))
    (s sMah sSpan q : Int)
    (taus : List Int)
    (epsCombinedMahSq epsCombinedIsoSq epsNullSq epsSpanSq : Int)
    (zDstSlots : List (List Int))
    (cls : Nat)
    (hqLen : qDstCols.length = kHub) (hqD : ∀ col ∈ qDstCols, col.length = dDst)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = kHub)
    (hwSpanLen : wSpanRows.length = rSpan) (hwSpanK : ∀ row ∈ wSpanRows, row.length = kHub)
    (hMu : muSpan.length = kHub)
    (hhLen : hRows.length = L) (hhK : ∀ row ∈ hRows, row.length = kHub)
    (hgLen : gRows.length = L) (hgR : ∀ row ∈ gRows, row.length = r)
    (htLen : taus.length = L)
    (hzLen : zDstSlots.length = L) (hzD : ∀ z2 ∈ zDstSlots, z2.length = dDst) :
    hybridRouteOfFast L kHub dTok
      (fastFrontierHubRoute16384 qDstCols wRows wSpanRows muSpan hRows gRows
        s sMah sSpan q taus epsCombinedMahSq epsCombinedIsoSq epsNullSq epsSpanSq
        zDstSlots dTok cls) =
      canonicalHybridEvaluate (dTok := dTok)
        (matOfCols dDst kHub qDstCols) (matOfRows r kHub wRows) (matOfRows rSpan kHub wSpanRows)
        (vecOfList kHub muSpan)
        (matOfRows L kHub hRows) (matOfRows L r gRows)
        s sMah sSpan q (vecOfList L taus)
        epsCombinedMahSq epsCombinedIsoSq epsNullSq epsSpanSq
        (fun slot => vecOfList dDst (listGetRow zDstSlots slot.val))
        cls := by
  unfold fastFrontierHubRoute16384 canonicalHybridEvaluate
  rw [fastFrontierHybridBus16384_eq (dTok := dTok)
        qDstCols wRows wSpanRows muSpan hRows gRows
        s sMah sSpan q taus epsCombinedMahSq epsCombinedIsoSq epsNullSq epsSpanSq
        zDstSlots (listCanonicalSchemaOfClass dTok cls)
        hqLen hqD hwLen hwK hwSpanLen hwSpanK hMu
        hhLen hhK hgLen hgR htLen hzLen hzD,
      listCanonicalSchemaOfClass_eq dTok cls]

/-- **Headline (`fastFrontierHubRoute16384_sound`):**
    Conditional soundness of the hub route ($A \to \mathrm{Hub} \to B$). Hypotheses: `0 < sMah`;
    the canonical fallback vector satisfies the caller-supplied predicate
    (`hSchemaSafe : FallbackSafe (canonicalSchemaOfClass cls)`); the combined thresholds satisfy
    `2 * (epsSrcHub + epsDstHub) ≤ epsCombined` for both residuals; and, if the route is
    `FastLatent`, four boolean spoke-to-hub checks return `true`: the whitened and the Euclidean
    check for the source slots `zSrcSlots` and for the target slots `zDstSlots`, each against
    the hub slots `uHubSlots` (`hHubAlignedOnFast`). Conclusion: the route satisfies
    `HybridRouteSafe` with `P_src` as the source frame.
    The source-side conclusion depends on the two checks that read the source slots, and on
    `FallbackSafe`, which is assumed. No bound on the direct pair residual is assumed, and the
    statement has no dimension bound. -/
theorem fastFrontierHubRoute16384_sound {L dSrc dDst r rSpan kHub dTok : Nat}
    (pSrcCols qDstCols wRows wSpanRows : List (List Int))
    (muSpan : List Int)
    (hRows gRows : List (List Int))
    (s sMah sSpan q : Int)
    (taus : List Int)
    (epsSrcHubMahSq epsDstHubMahSq epsCombinedMahSq : Int)
    (epsSrcHubIsoSq epsDstHubIsoSq epsCombinedIsoSq : Int)
    (epsNullSq epsSpanSq : Int)
    (zSrcSlots uHubSlots zDstSlots : List (List Int))
    (cls : Nat)
    (FallbackSafe : Vec dTok → Prop)
    (hsMah : 0 < sMah)
    (hSchemaSafe : FallbackSafe (canonicalSchemaOfClass (dTok := dTok) cls))
    (hpLen : pSrcCols.length = kHub) (hpD : ∀ col ∈ pSrcCols, col.length = dSrc)
    (hqLen : qDstCols.length = kHub) (hqD : ∀ col ∈ qDstCols, col.length = dDst)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = kHub)
    (hwSpanLen : wSpanRows.length = rSpan) (hwSpanK : ∀ row ∈ wSpanRows, row.length = kHub)
    (hMu : muSpan.length = kHub)
    (hhLen : hRows.length = L) (hhK : ∀ row ∈ hRows, row.length = kHub)
    (hgLen : gRows.length = L) (hgR : ∀ row ∈ gRows, row.length = r)
    (htLen : taus.length = L)
    (hzSrcLen : zSrcSlots.length = L) (hzSrcD : ∀ z ∈ zSrcSlots, z.length = dSrc)
    (huHubLen : uHubSlots.length = L) (huHubK : ∀ u ∈ uHubSlots, u.length = kHub)
    (hzDstLen : zDstSlots.length = L) (hzDstD : ∀ z ∈ zDstSlots, z.length = dDst)
    (hCombMah : 2 * (epsSrcHubMahSq + epsDstHubMahSq) ≤ epsCombinedMahSq)
    (hCombIso : 2 * (epsSrcHubIsoSq + epsDstHubIsoSq) ≤ epsCombinedIsoSq)
    (hHubAlignedOnFast :
      (∃ pkt, fastFrontierHubRoute16384 qDstCols wRows wSpanRows muSpan hRows gRows
                s sMah sSpan q taus epsCombinedMahSq epsCombinedIsoSq epsNullSq epsSpanSq
                zDstSlots dTok cls = FastHybridRoute.FastLatent pkt) →
      fastFrontierMultiSlotSpokeToHubWhitenedCheck16384 wRows pSrcCols epsSrcHubMahSq
        zSrcSlots uHubSlots = true ∧
      fastFrontierMultiSlotSpokeToHubWhitenedCheck16384 wRows qDstCols epsDstHubMahSq
        zDstSlots uHubSlots = true ∧
      fastFrontierMultiSlotSpokeToHubIsoCheck16384 pSrcCols epsSrcHubIsoSq
        zSrcSlots uHubSlots = true ∧
      fastFrontierMultiSlotSpokeToHubIsoCheck16384 qDstCols epsDstHubIsoSq
        zDstSlots uHubSlots = true) :
    HybridRouteSafe
      (matOfCols dSrc kHub pSrcCols) (matOfCols dDst kHub qDstCols)
      (matOfRows rSpan kHub wSpanRows)
      (vecOfList kHub muSpan) (matOfRows L kHub hRows)
      s sSpan q (vecOfList L taus) epsNullSq epsSpanSq
      (fun slot => vecOfList dSrc (listGetRow zSrcSlots slot.val))
      (fun slot => vecOfList dDst (listGetRow zDstSlots slot.val))
      FallbackSafe
      (hybridRouteOfFast L kHub dTok
        (fastFrontierHubRoute16384 qDstCols wRows wSpanRows muSpan hRows gRows
          s sMah sSpan q taus epsCombinedMahSq epsCombinedIsoSq epsNullSq epsSpanSq
          zDstSlots dTok cls)) := by
  have hFBListSafe : FallbackSafe (vecOfList dTok (listCanonicalSchemaOfClass dTok cls)) := by
    rw [listCanonicalSchemaOfClass_eq dTok cls]
    exact hSchemaSafe
  cases hFastOut :
      fastFrontierHubRoute16384 qDstCols wRows wSpanRows muSpan hRows gRows
        s sMah sSpan q taus epsCombinedMahSq epsCombinedIsoSq epsNullSq epsSpanSq
        zDstSlots dTok cls with
  | FastLatent pkt =>
    have hRefl :=
      fastFrontierHubRoute16384_eq (dTok := dTok) qDstCols wRows wSpanRows muSpan hRows gRows
        s sMah sSpan q taus epsCombinedMahSq epsCombinedIsoSq epsNullSq epsSpanSq
        zDstSlots cls
        hqLen hqD hwLen hwK hwSpanLen hwSpanK hMu
        hhLen hhK hgLen hgR htLen hzDstLen hzDstD
    rcases hHubAlignedOnFast ⟨pkt, hFastOut⟩ with ⟨hSrcW, hDstW, hSrcI, hDstI⟩
    have hSrcMahAll :=
      fastFrontierMultiSlotSpokeToHubWhitenedCheck16384_sound
        wRows pSrcCols epsSrcHubMahSq zSrcSlots uHubSlots
        hwLen hwK hpLen hpD hzSrcLen hzSrcD huHubLen huHubK hSrcW
    have hDstMahAll :=
      fastFrontierMultiSlotSpokeToHubWhitenedCheck16384_sound
        wRows qDstCols epsDstHubMahSq zDstSlots uHubSlots
        hwLen hwK hqLen hqD hzDstLen hzDstD huHubLen huHubK hDstW
    have hSrcIsoAll :=
      fastFrontierMultiSlotSpokeToHubIsoCheck16384_sound
        pSrcCols epsSrcHubIsoSq zSrcSlots uHubSlots
        hpLen hpD hzSrcLen hzSrcD huHubLen huHubK hSrcI
    have hDstIsoAll :=
      fastFrontierMultiSlotSpokeToHubIsoCheck16384_sound
        qDstCols epsDstHubIsoSq zDstSlots uHubSlots
        hqLen hqD hzDstLen hzDstD huHubLen huHubK hDstI
    rw [← hFastOut, hRefl]
    exact (canonical_hybrid_conditional_envelope_safety
      (matOfCols dSrc kHub pSrcCols) (matOfCols dDst kHub qDstCols)
      (matOfRows r kHub wRows) (matOfRows rSpan kHub wSpanRows)
      (vecOfList kHub muSpan) (matOfRows L kHub hRows) (matOfRows L r gRows)
      s sMah sSpan q (vecOfList L taus)
      epsCombinedMahSq epsCombinedIsoSq epsNullSq epsSpanSq
      (fun slot => vecOfList dSrc (listGetRow zSrcSlots slot.val))
      (fun slot => vecOfList dDst (listGetRow zDstSlots slot.val))
      cls FallbackSafe hsMah hSchemaSafe
      (fun slot _ _ => by
        rcases hub_transitive_residual_triangle_bound
          (matOfRows r kHub wRows)
          (matOfCols dSrc kHub pSrcCols) (matOfCols dDst kHub qDstCols)
          (vecOfList dSrc (listGetRow zSrcSlots slot.val))
          (vecOfList kHub (listGetRow uHubSlots slot.val))
          (vecOfList dDst (listGetRow zDstSlots slot.val))
          epsSrcHubMahSq epsDstHubMahSq epsSrcHubIsoSq epsDstHubIsoSq
          (hSrcMahAll slot) (hDstMahAll slot) (hSrcIsoAll slot) (hDstIsoAll slot) with ⟨hM, hI⟩
        exact ⟨Int.le_trans hM hCombMah, Int.le_trans hI hCombIso⟩)).1
  | FallbackText toks haltedIdx =>
    unfold fastFrontierHubRoute16384 fastFrontierHybridBus16384 at hFastOut
    rcases fastFrontierHybridSlotsAux16384_halted_lt L qDstCols wRows wSpanRows muSpan
        s sMah sSpan q epsCombinedMahSq epsCombinedIsoSq epsNullSq epsSpanSq
        (listCanonicalSchemaOfClass dTok cls) zDstSlots hRows gRows taus 0 toks haltedIdx
        hzDstLen hFastOut with ⟨hToksEq, _, hLt0⟩
    dsimp only [hybridRouteOfFast, HybridRouteSafe]
    rw [hToksEq]
    refine ⟨?_, hFBListSafe⟩
    omega

/-- `decide`-ready wrapper around `fastFrontierHubRoute16384_sound` via `fastHybridRouteEqBool`. -/
theorem fastFrontierHubRoute16384_fast_sound {L dSrc dDst r rSpan kHub dTok : Nat}
    (pSrcCols qDstCols wRows wSpanRows : List (List Int))
    (muSpan : List Int)
    (hRows gRows : List (List Int))
    (s sMah sSpan q : Int)
    (taus : List Int)
    (epsSrcHubMahSq epsDstHubMahSq epsCombinedMahSq : Int)
    (epsSrcHubIsoSq epsDstHubIsoSq epsCombinedIsoSq : Int)
    (epsNullSq epsSpanSq : Int)
    (zSrcSlots uHubSlots zDstSlots : List (List Int))
    (cls : Nat)
    (expected : FastHybridRoute)
    (FallbackSafe : Vec dTok → Prop)
    (hsMah : 0 < sMah)
    (hSchemaSafe : FallbackSafe (canonicalSchemaOfClass (dTok := dTok) cls))
    (hpLen : pSrcCols.length = kHub) (hpD : ∀ col ∈ pSrcCols, col.length = dSrc)
    (hqLen : qDstCols.length = kHub) (hqD : ∀ col ∈ qDstCols, col.length = dDst)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = kHub)
    (hwSpanLen : wSpanRows.length = rSpan) (hwSpanK : ∀ row ∈ wSpanRows, row.length = kHub)
    (hMu : muSpan.length = kHub)
    (hhLen : hRows.length = L) (hhK : ∀ row ∈ hRows, row.length = kHub)
    (hgLen : gRows.length = L) (hgR : ∀ row ∈ gRows, row.length = r)
    (htLen : taus.length = L)
    (hzSrcLen : zSrcSlots.length = L) (hzSrcD : ∀ z ∈ zSrcSlots, z.length = dSrc)
    (huHubLen : uHubSlots.length = L) (huHubK : ∀ u ∈ uHubSlots, u.length = kHub)
    (hzDstLen : zDstSlots.length = L) (hzDstD : ∀ z ∈ zDstSlots, z.length = dDst)
    (hCombMah : 2 * (epsSrcHubMahSq + epsDstHubMahSq) ≤ epsCombinedMahSq)
    (hCombIso : 2 * (epsSrcHubIsoSq + epsDstHubIsoSq) ≤ epsCombinedIsoSq)
    (hDecEq :
      fastHybridRouteEqBool
        (fastFrontierHubRoute16384 qDstCols wRows wSpanRows muSpan hRows gRows
          s sMah sSpan q taus epsCombinedMahSq epsCombinedIsoSq epsNullSq epsSpanSq
          zDstSlots dTok cls)
        expected = true)
    (hHubAlignedOnFast :
      (∃ pkt, expected = FastHybridRoute.FastLatent pkt) →
      fastFrontierMultiSlotSpokeToHubWhitenedCheck16384 wRows pSrcCols epsSrcHubMahSq
        zSrcSlots uHubSlots = true ∧
      fastFrontierMultiSlotSpokeToHubWhitenedCheck16384 wRows qDstCols epsDstHubMahSq
        zDstSlots uHubSlots = true ∧
      fastFrontierMultiSlotSpokeToHubIsoCheck16384 pSrcCols epsSrcHubIsoSq
        zSrcSlots uHubSlots = true ∧
      fastFrontierMultiSlotSpokeToHubIsoCheck16384 qDstCols epsDstHubIsoSq
        zDstSlots uHubSlots = true) :
    HybridRouteSafe
      (matOfCols dSrc kHub pSrcCols) (matOfCols dDst kHub qDstCols)
      (matOfRows rSpan kHub wSpanRows)
      (vecOfList kHub muSpan) (matOfRows L kHub hRows)
      s sSpan q (vecOfList L taus) epsNullSq epsSpanSq
      (fun slot => vecOfList dSrc (listGetRow zSrcSlots slot.val))
      (fun slot => vecOfList dDst (listGetRow zDstSlots slot.val))
      FallbackSafe
      (hybridRouteOfFast L kHub dTok expected) := by
  have hEq :
      fastFrontierHubRoute16384 qDstCols wRows wSpanRows muSpan hRows gRows
        s sMah sSpan q taus epsCombinedMahSq epsCombinedIsoSq epsNullSq epsSpanSq
        zDstSlots dTok cls = expected :=
    (fastHybridRouteEqBool_eq_true_iff _ _).mp hDecEq
  rw [← hEq]
  exact fastFrontierHubRoute16384_sound pSrcCols qDstCols wRows wSpanRows muSpan hRows gRows
    s sMah sSpan q taus
    epsSrcHubMahSq epsDstHubMahSq epsCombinedMahSq
    epsSrcHubIsoSq epsDstHubIsoSq epsCombinedIsoSq
    epsNullSq epsSpanSq
    zSrcSlots uHubSlots zDstSlots cls FallbackSafe hsMah hSchemaSafe
    hpLen hpD hqLen hqD hwLen hwK hwSpanLen hwSpanK hMu
    hhLen hhK hgLen hgR htLen hzSrcLen hzSrcD huHubLen huHubK hzDstLen hzDstD
    hCombMah hCombIso
    (fun ⟨pkt, hpkt⟩ => hHubAlignedOnFast ⟨pkt, Eq.trans hEq.symm hpkt⟩)

abbrev fastFrontierCanonicalHybridBus16384_eq := @fastFrontierHubRoute16384_eq
abbrev fastFrontierCanonicalHybridBus16384_sound := @fastFrontierHubRoute16384_sound
abbrev fastFrontierCanonicalHybridBus16384_fast_sound := @fastFrontierHubRoute16384_fast_sound

/-! ### 4.7 `fastFrontierSparseCone16384` Equivalence & Soundness -/

private theorem frDotBlock8_eq (xs ys : List Int) (acc : Int)
    (cont : List Int → List Int → Int → Int)
    (hCont : ∀ xr yr ar, cont xr yr ar = frDotSlow xr yr ar) :
    frDotBlock8 xs ys acc cont = frDotSlow xs ys acc := by
  unfold frDotBlock8
  cases xs with | nil => rfl | cons x0 xs1 =>
  cases ys with | nil => rfl | cons y0 ys1 =>
  cases xs1 with | nil => rfl | cons x1 xs2 =>
  cases ys1 with | nil => rfl | cons y1 ys2 =>
  cases xs2 with | nil => rfl | cons x2 xs3 =>
  cases ys2 with | nil => rfl | cons y2 ys3 =>
  cases xs3 with | nil => rfl | cons x3 xs4 =>
  cases ys3 with | nil => rfl | cons y3 ys4 =>
  cases xs4 with | nil => rfl | cons x4 xs5 =>
  cases ys4 with | nil => rfl | cons y4 ys5 =>
  cases xs5 with | nil => rfl | cons x5 xs6 =>
  cases ys5 with | nil => rfl | cons y5 ys6 =>
  cases xs6 with | nil => rfl | cons x6 xs7 =>
  cases ys6 with | nil => rfl | cons y6 ys7 =>
  cases xs7 with | nil => rfl | cons x7 xs8 =>
  cases ys7 with | nil => rfl | cons y7 ys8 =>
  dsimp only
  rw [strictInt_eq_fr, hCont]
  rfl

private theorem frShortDot_eq_dot {k : Nat} (xs ys : List Int)
    (hxs : xs.length = k) (hys : ys.length = k) :
    frShortDot xs ys = dot (vecOfList k xs) (vecOfList k ys) := by
  have hSlow : frShortDot xs ys = frDotSlow xs ys 0 := by
    unfold frShortDot
    apply frDotBlock8_eq; intro xs8 ys8 a8
    apply frDotBlock8_eq; intro xs16 ys16 a16
    apply frDotBlock8_eq; intro xs24 ys24 a24
    apply frDotBlock8_eq; intro xs32 ys32 a32
    apply frDotBlock8_eq; intro xs40 ys40 a40
    apply frDotBlock8_eq; intro xs48 ys48 a48
    rfl
  rw [hSlow]
  exact frDotSlow_eq_dot xs ys hxs hys

private theorem frShortNormSq_eq_normSq {r : Nat} (xs : List Int) (hxs : xs.length = r) :
    frShortNormSq xs = normSq (vecOfList r xs) := by
  cases xs with
  | nil =>
    cases hxs
    rfl
  | cons x0 xs1 =>
    cases xs1 with
    | nil =>
      cases hxs
      change x0 * x0 = x0 * x0 + 0
      omega
    | cons x1 xs2 =>
      cases xs2 with
      | nil =>
        cases hxs
        change x0 * x0 + x1 * x1 = x0 * x0 + (x1 * x1 + 0)
        omega
      | cons x2 xs3 =>
        unfold frShortNormSq
        dsimp only
        exact listNormSq_eq_normSq (x0 :: x1 :: x2 :: xs3) hxs

private theorem frRank1ResSqSlow_add (sMah g0 : Int) (hs ws : List Int) (acc : Int) :
    frRank1ResSqSlow sMah g0 hs ws acc = acc + frRank1ResSqSlow sMah g0 hs ws 0 := by
  induction hs generalizing ws acc with
  | nil =>
    unfold frRank1ResSqSlow
    exact (Int.add_zero acc).symm
  | cons h0 hs' ih =>
    cases ws with
    | nil =>
      unfold frRank1ResSqSlow
      exact (Int.add_zero acc).symm
    | cons w0 ws' =>
      let r := sMah * h0 - w0 * g0
      change frRank1ResSqSlow sMah g0 hs' ws' (acc + r * r) =
        acc + frRank1ResSqSlow sMah g0 hs' ws' (0 + r * r)
      rw [ih ws' (acc + r * r), ih ws' (0 + r * r)]
      omega

private theorem frRank1ResSqBlock8_eq (sMah g0 : Int) (hs ws : List Int) (acc : Int)
    (cont : List Int → List Int → Int → Int)
    (hCont : ∀ hr wr ar, cont hr wr ar = frRank1ResSqSlow sMah g0 hr wr ar) :
    frRank1ResSqBlock8 sMah g0 hs ws acc cont = frRank1ResSqSlow sMah g0 hs ws acc := by
  unfold frRank1ResSqBlock8
  cases hs with | nil => rfl | cons h0 hs1 =>
  cases ws with | nil => rfl | cons w0 ws1 =>
  cases hs1 with | nil => rfl | cons h1 hs2 =>
  cases ws1 with | nil => rfl | cons w1 ws2 =>
  cases hs2 with | nil => rfl | cons h2 hs3 =>
  cases ws2 with | nil => rfl | cons w2 ws3 =>
  cases hs3 with | nil => rfl | cons h3 hs4 =>
  cases ws3 with | nil => rfl | cons w3 ws4 =>
  cases hs4 with | nil => rfl | cons h4 hs5 =>
  cases ws4 with | nil => rfl | cons w4 ws5 =>
  cases hs5 with | nil => rfl | cons h5 hs6 =>
  cases ws5 with | nil => rfl | cons w5 ws6 =>
  cases hs6 with | nil => rfl | cons h6 hs7 =>
  cases ws6 with | nil => rfl | cons w6 ws7 =>
  cases hs7 with | nil => rfl | cons h7 hs8 =>
  cases ws7 with | nil => rfl | cons w7 ws8 =>
  dsimp only
  rw [strictInt_eq_fr, hCont]
  rfl

private theorem frRank1ResSqFast_eq_slow (sMah g0 : Int) (hs ws : List Int) :
    frRank1ResSqFast sMah g0 hs ws = frRank1ResSqSlow sMah g0 hs ws 0 := by
  unfold frRank1ResSqFast
  apply frRank1ResSqBlock8_eq; intro hs8 ws8 a8
  apply frRank1ResSqBlock8_eq; intro hs16 ws16 a16
  apply frRank1ResSqBlock8_eq; intro hs24 ws24 a24
  apply frRank1ResSqBlock8_eq; intro hs32 ws32 a32
  apply frRank1ResSqBlock8_eq; intro hs40 ws40 a40
  apply frRank1ResSqBlock8_eq; intro hs48 ws48 a48
  rfl

private theorem frRank1ResSqSlow_eq_normSq {k : Nat}
    (sMah g0 : Int) (h w0 : List Int)
    (hh : h.length = k) (hw0 : w0.length = k) :
    frRank1ResSqSlow sMah g0 h w0 0 =
      normSq (dualDecompResidual sMah (matOfRows 1 k [w0]) (vecOfList k h) (vecOfList 1 [g0])) := by
  induction k generalizing h w0 with
  | zero =>
    cases h with
    | nil => rfl
    | cons _ _ => nomatch hh
  | succ n ih =>
    cases h with
    | nil => nomatch hh
    | cons hHead hTail =>
      cases w0 with
      | nil => nomatch hw0
      | cons wHead wTail =>
        let rFast := sMah * hHead - wHead * g0
        let rCanon := sMah * hHead - (wHead * g0 + 0)
        let tailCanon :=
          normSq
            (dualDecompResidual sMah (matOfRows 1 n [wTail]) (vecOfList n hTail) (vecOfList 1 [g0]))
        change frRank1ResSqSlow sMah g0 hTail wTail (0 + rFast * rFast) =
          rCanon * rCanon + tailCanon
        rw [frRank1ResSqSlow_add, Int.zero_add,
            ih hTail wTail (Nat.succ.inj hh) (Nat.succ.inj hw0)]
        have hEqR : rFast = rCanon := by
          dsimp only [rFast, rCanon]
          omega
        rw [hEqR]

private theorem fastDualDecompResidual_normSq_eq_fr {r k : Nat}
    (s : Int) (wRows : List (List Int)) (h g : List Int)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hh : h.length = k) (hg : g.length = r) :
    listNormSq (fastDualDecompResidual s wRows h g) =
      normSq (dualDecompResidual s (matOfRows r k wRows) (vecOfList k h) (vecOfList r g)) := by
  rw [listNormSq_eq_normSq _ (fastDualDecompResidual_len_fr s wRows h g hwLen hwK hh hg),
      fastDualDecompResidual_eq_fr s wRows h g hwLen hwK hh hg]

private theorem frDualResidualNormSq_eq {r k : Nat}
    (sMah : Int) (wRows : List (List Int)) (h g : List Int)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hh : h.length = k) (hg : g.length = r) :
    frDualResidualNormSq sMah wRows h g =
      normSq (dualDecompResidual sMah (matOfRows r k wRows) (vecOfList k h) (vecOfList r g)) := by
  cases wRows with
  | nil =>
    exact fastDualDecompResidual_normSq_eq_fr sMah [] h g hwLen hwK hh hg
  | cons w0 wRest =>
    cases wRest with
    | cons w1 ws =>
      exact fastDualDecompResidual_normSq_eq_fr sMah (w0 :: w1 :: ws) h g hwLen hwK hh hg
    | nil =>
      cases g with
      | nil =>
        exact fastDualDecompResidual_normSq_eq_fr sMah [w0] h [] hwLen hwK hh hg
      | cons g0 gRest =>
        cases gRest with
        | cons g1 gs =>
          exact fastDualDecompResidual_normSq_eq_fr sMah [w0] h (g0 :: g1 :: gs) hwLen hwK hh hg
        | nil =>
          cases hwLen
          unfold frDualResidualNormSq
          dsimp only
          rw [frRank1ResSqFast_eq_slow]
          exact frRank1ResSqSlow_eq_normSq sMah g0 h w0 hh (hwK w0 (List.Mem.head []))

private theorem frSparseFacetGivenU2_eq {rF k : Nat}
    (isActive : Bool) (u2 : List Int) (wRows : List (List Int)) (h g : List Int)
    (sMah tauj epsActSq epsDeadSq epsIsoSq : Int)
    (hu2 : u2.length = k)
    (hwLen : wRows.length = rF) (hwK : ∀ row ∈ wRows, row.length = k)
    (hh : h.length = k) (hg : g.length = rF) :
    frSparseFacetGivenU2 isActive u2 wRows h g sMah tauj epsActSq epsDeadSq epsIsoSq =
      sparseActiveFacetCert isActive
        (matOfRows rF k wRows) (vecOfList k h) (vecOfList rF g)
        sMah tauj epsActSq epsDeadSq epsIsoSq (vecOfList k u2) := by
  unfold frSparseFacetGivenU2 sparseActiveFacetCert
  dsimp only
  simp only [strictInt_eq_fr]
  have hSubDef : ∀ a b : Int, Int.sub a b = a - b := fun _ _ => rfl
  have hMulDef : ∀ a b : Int, Int.mul a b = a * b := fun _ _ => rfl
  have hTwoDef : ∀ a b c : Int, fastTwoTermSqrtFreeCert a b c = twoTermSqrtFreeCert a b c :=
    fun _ _ _ => rfl
  simp only [hSubDef, hMulDef, hTwoDef]
  rw [frShortDot_eq_dot h u2 hh hu2,
      frShortNormSq_eq_normSq g hg,
      frDualResidualNormSq_eq sMah wRows h g hwLen hwK hh hg]
  let marginSigned :=
    if isActive then dot (vecOfList k h) (vecOfList k u2) - tauj
    else tauj - dot (vecOfList k h) (vecOfList k u2)
  change
    (if ¬ (0 ≤ marginSigned) then false
     else twoTermSqrtFreeCert _ _ _) =
    (decide (0 ≤ marginSigned) && twoTermSqrtFreeCert _ _ _)
  if hm : 0 ≤ marginSigned then
    have hNotNeg : ¬ (¬ (0 ≤ marginSigned)) := fun hn => hn hm
    have hDec : decide (0 ≤ marginSigned) = true := decide_eq_true hm
    rw [ite_neg_hub hNotNeg, hDec, Bool.true_and]
  else
    have hDec : decide (0 ≤ marginSigned) = false := decide_eq_false hm
    rw [ite_pos_hub hm, hDec, Bool.false_and]

private def frSparseEval (u2 : List Int) (sMah epsIsoSq : Int) (st : FrSparseLoopState) : Bool :=
  FrSparseLoopState.casesOn st fun ok ms ws hs gs ts eas eds =>
    ok && frSparseSlowLoop u2 sMah epsIsoSq ms ws hs gs ts eas eds

private theorem frSparseStep1_eval (u2 : List Int) (sMah epsIsoSq : Int) (st : FrSparseLoopState) :
    frSparseEval u2 sMah epsIsoSq (frSparseStep1 u2 sMah epsIsoSq st) =
      frSparseEval u2 sMah epsIsoSq st := by
  cases st with
  | mk ok ms ws hs gs ts eas eds =>
    cases ok with
    | false => rfl
    | true =>
      cases ms with
      | nil => rfl
      | cons m0 ms' =>
        cases ws with | nil => rfl | cons w0 ws' =>
        cases hs with | nil => rfl | cons h0 hs' =>
        cases gs with | nil => rfl | cons g0 gs' =>
        cases ts with | nil => rfl | cons t0 ts' =>
        cases eas with | nil => rfl | cons ea0 eas' =>
        cases eds with | nil => rfl | cons ed0 eds' =>
        change
          frSparseEval u2 sMah epsIsoSq
            (Bool.casesOn
              (frSparseFacetGivenU2 m0 u2 w0 h0 g0 sMah t0 ea0 ed0 epsIsoSq)
              frSparseFailState
              (FrSparseLoopState.mk true ms' ws' hs' gs' ts' eas' eds')) =
          (true &&
            (frSparseFacetGivenU2 m0 u2 w0 h0 g0 sMah t0 ea0 ed0 epsIsoSq &&
              frSparseSlowLoop u2 sMah epsIsoSq ms' ws' hs' gs' ts' eas' eds'))
        cases frSparseFacetGivenU2 m0 u2 w0 h0 g0 sMah t0 ea0 ed0 epsIsoSq <;> rfl

private theorem chainFrSparse_eval (u2 : List Int) (sMah epsIsoSq : Int)
    (f g : FrSparseLoopState → FrSparseLoopState)
    (hf : ∀ s, frSparseEval u2 sMah epsIsoSq (f s) = frSparseEval u2 sMah epsIsoSq s)
    (hg : ∀ s, frSparseEval u2 sMah epsIsoSq (g s) = frSparseEval u2 sMah epsIsoSq s)
    (st : FrSparseLoopState) :
    frSparseEval u2 sMah epsIsoSq (chainFrSparse f g st) = frSparseEval u2 sMah epsIsoSq st := by
  cases st with
  | mk ok ms ws hs gs ts eas eds =>
    cases ok with
    | false => rfl
    | true =>
      cases ms with
      | nil => rfl
      | cons m0 ms' =>
        unfold chainFrSparse; dsimp only
        have hf1 := hf (FrSparseLoopState.mk true (m0 :: ms') ws hs gs ts eas eds)
        cases hfm : f (FrSparseLoopState.mk true (m0 :: ms') ws hs gs ts eas eds) with
        | mk okMid msMid wsMid hsMid gsMid tsMid easMid edsMid =>
          rw [hfm] at hf1
          cases okMid with
          | false =>
            dsimp only [frSparseEval] at hf1 ⊢
            exact hf1
          | true =>
            cases msMid with
            | nil =>
              dsimp only [frSparseEval] at hf1 ⊢
              exact hf1
            | cons m1 msMid' =>
              dsimp only
              exact Eq.trans
                (hg (FrSparseLoopState.mk true (m1 :: msMid') wsMid hsMid gsMid tsMid easMid edsMid))
                hf1

private theorem frSparseRun1024_eq_slow (u2 : List Int) (sMah epsIsoSq : Int)
    (ms : List Bool) (ws : List (List (List Int))) (hs gs : List (List Int))
    (ts eas eds : List Int) :
    (FrSparseLoopState.casesOn
      (frSparseRun1024 u2 sMah epsIsoSq (FrSparseLoopState.mk true ms ws hs gs ts eas eds))
      fun ok msR wsR hsR gsR tsR easR edsR =>
        Bool.casesOn ok false (frSparseSlowLoop u2 sMah epsIsoSq msR wsR hsR gsR tsR easR edsR)) =
      frSparseSlowLoop u2 sMah epsIsoSq ms ws hs gs ts eas eds := by
  have h1 := frSparseStep1_eval u2 sMah epsIsoSq
  have h2 := chainFrSparse_eval u2 sMah epsIsoSq _ _ h1 h1
  have h4 := chainFrSparse_eval u2 sMah epsIsoSq _ _ h2 h2
  have h8 := chainFrSparse_eval u2 sMah epsIsoSq _ _ h4 h4
  have h16 := chainFrSparse_eval u2 sMah epsIsoSq _ _ h8 h8
  have h32 := chainFrSparse_eval u2 sMah epsIsoSq _ _ h16 h16
  have h64 := chainFrSparse_eval u2 sMah epsIsoSq _ _ h32 h32
  have h128 := chainFrSparse_eval u2 sMah epsIsoSq _ _ h64 h64
  have h256 := chainFrSparse_eval u2 sMah epsIsoSq _ _ h128 h128
  have h512 := chainFrSparse_eval u2 sMah epsIsoSq _ _ h256 h256
  have h1024 := chainFrSparse_eval u2 sMah epsIsoSq _ _ h512 h512
  have hRun := h1024 (FrSparseLoopState.mk true ms ws hs gs ts eas eds)
  change
    frSparseEval u2 sMah epsIsoSq
      (frSparseRun1024 u2 sMah epsIsoSq (FrSparseLoopState.mk true ms ws hs gs ts eas eds)) =
      frSparseEval u2 sMah epsIsoSq (FrSparseLoopState.mk true ms ws hs gs ts eas eds) at hRun
  cases hr : frSparseRun1024 u2 sMah epsIsoSq (FrSparseLoopState.mk true ms ws hs gs ts eas eds) with
  | mk ok msR wsR hsR gsR tsR easR edsR =>
    rw [hr] at hRun
    dsimp only [frSparseEval] at hRun ⊢
    cases ok <;> exact hRun

private theorem frSparseSlowLoop_eq_finAll {k : Nat} :
    ∀ (m : Nat) (rF : Fin m → Nat)
      (u2 : List Int) (sMah epsIsoSq : Int)
      (ms : List Bool) (ws : List (List (List Int))) (hs gs : List (List Int))
      (ts eas eds : List Int),
      u2.length = k →
      ms.length = m →
      ws.length = m →
      (∀ j : Fin m, (listGetMat ws j.val).length = rF j) →
      (∀ wMat ∈ ws, ∀ row ∈ wMat, row.length = k) →
      hs.length = m →
      (∀ row ∈ hs, row.length = k) →
      gs.length = m →
      (∀ j : Fin m, (listGetRow gs j.val).length = rF j) →
      ts.length = m →
      eas.length = m →
      eds.length = m →
      frSparseSlowLoop u2 sMah epsIsoSq ms ws hs gs ts eas eds =
        finAll m (fun j =>
          sparseActiveFacetCert
            (boolMaskOfList m ms j)
            (matOfRows (rF j) k (listGetMat ws j.val))
            (matOfRows m k hs j)
            (vecOfList (rF j) (listGetRow gs j.val))
            sMah
            (vecOfList m ts j)
            (vecOfList m eas j)
            (vecOfList m eds j)
            epsIsoSq
            (vecOfList k u2))
  | 0, _, _, _, _, ms, ws, hs, gs, ts, eas, eds,
      _, hms, hws, _, _, hhs, _, hgs, _, hts, heas, heds => by
    cases ms with | cons _ _ => nomatch hms | nil =>
    cases ws with | cons _ _ => nomatch hws | nil =>
    cases hs with | cons _ _ => nomatch hhs | nil =>
    cases gs with | cons _ _ => nomatch hgs | nil =>
    cases ts with | cons _ _ => nomatch hts | nil =>
    cases eas with | cons _ _ => nomatch heas | nil =>
    cases eds with | cons _ _ => nomatch heds | nil =>
    rfl
  | n + 1, rF, u2, sMah, epsIsoSq, ms, ws, hs, gs, ts, eas, eds,
      hu2, hms, hws, hwR, hwK, hhs, hhK, hgs, hgR, hts, heas, heds => by
    cases ms with | nil => nomatch hms | cons m0 ms' =>
    cases ws with | nil => nomatch hws | cons w0 ws' =>
    cases hs with | nil => nomatch hhs | cons h0 hs' =>
    cases gs with | nil => nomatch hgs | cons g0 gs' =>
    cases ts with | nil => nomatch hts | cons t0 ts' =>
    cases eas with | nil => nomatch heas | cons ea0 eas' =>
    cases eds with | nil => nomatch heds | cons ed0 eds' =>
    unfold frSparseSlowLoop finAll
    dsimp only
    let j0 : Fin (n + 1) := ⟨0, Nat.zero_lt_succ n⟩
    have hw0Len : w0.length = rF j0 := hwR j0
    have hw0K : ∀ row ∈ w0, row.length = k := hwK w0 (List.Mem.head ws')
    have hh0 : h0.length = k := hhK h0 (List.Mem.head hs')
    have hg0 : g0.length = rF j0 := hgR j0
    have hHeadEq :
        frSparseFacetGivenU2 m0 u2 w0 h0 g0 sMah t0 ea0 ed0 epsIsoSq =
          sparseActiveFacetCert m0
            (matOfRows (rF j0) k w0) (vecOfList k h0) (vecOfList (rF j0) g0)
            sMah t0 ea0 ed0 epsIsoSq (vecOfList k u2) :=
      frSparseFacetGivenU2_eq m0 u2 w0 h0 g0 sMah t0 ea0 ed0 epsIsoSq
        hu2 hw0Len hw0K hh0 hg0
    have hTailEq :=
      @frSparseSlowLoop_eq_finAll k n (fun j => rF ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩)
        u2 sMah epsIsoSq ms' ws' hs' gs' ts' eas' eds'
        hu2
        (Nat.succ.inj hms)
        (Nat.succ.inj hws)
        (fun j => hwR ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩)
        (fun wm hwm => hwK wm (List.Mem.tail w0 hwm))
        (Nat.succ.inj hhs)
        (fun r hr => hhK r (List.Mem.tail h0 hr))
        (Nat.succ.inj hgs)
        (fun j => hgR ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩)
        (Nat.succ.inj hts)
        (Nat.succ.inj heas)
        (Nat.succ.inj heds)
    rw [hHeadEq, hTailEq]
    rfl

/-- Variable-rank reflection theorem connecting `fastFrontierSparseCone16384` to
    `sparseActiveConeVarRankCert`. -/
theorem fastFrontierSparseCone16384_varRank_eq {d2 m k : Nat}
    (rF : Fin m → Nat)
    (activeMaskList : List Bool)
    (qCols : List (List Int))
    (wFacets : List (List (List Int)))
    (hRows gFacets : List (List Int))
    (sMah : Int)
    (tauList epsActiveMahSqList epsDeadMahSqList : List Int)
    (epsIsoSq : Int)
    (z2 : List Int)
    (hms : activeMaskList.length = m)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hws : wFacets.length = m)
    (hwR : ∀ j : Fin m, (listGetMat wFacets j.val).length = rF j)
    (hwK : ∀ wMat ∈ wFacets, ∀ row ∈ wMat, row.length = k)
    (hhs : hRows.length = m) (hhK : ∀ row ∈ hRows, row.length = k)
    (hgs : gFacets.length = m)
    (hgR : ∀ j : Fin m, (listGetRow gFacets j.val).length = rF j)
    (hts : tauList.length = m)
    (heas : epsActiveMahSqList.length = m)
    (heds : epsDeadMahSqList.length = m)
    (hz2 : z2.length = d2) :
    fastFrontierSparseCone16384 activeMaskList qCols wFacets hRows gFacets
        sMah tauList epsActiveMahSqList epsDeadMahSqList epsIsoSq z2 =
      sparseActiveConeVarRankCert rF
        (boolMaskOfList m activeMaskList)
        (matOfCols d2 k qCols)
        (fun j => matOfRows (rF j) k (listGetMat wFacets j.val))
        (matOfRows m k hRows)
        (fun j => vecOfList (rF j) (listGetRow gFacets j.val))
        sMah
        (vecOfList m tauList)
        (vecOfList m epsActiveMahSqList)
        (vecOfList m epsDeadMahSqList)
        epsIsoSq
        (vecOfList d2 z2) := by
  unfold fastFrontierSparseCone16384 sparseActiveConeVarRankCert
  if hs : 0 < sMah then
    have hNotNeg : ¬ (¬ (0 < sMah)) := fun hn => hn hs
    have hDec : decide (0 < sMah) = true := decide_eq_true hs
    rw [ite_neg_hub hNotNeg, hDec, Bool.true_and, withStrictFrVec_eq, frSparseRun1024_eq_slow]
    have hu2Len : (fastFrontierColProj16384 qCols z2).length = k := by
      rw [fastFrontierColProj16384_length]; exact hqLen
    rw [frSparseSlowLoop_eq_finAll m rF (fastFrontierColProj16384 qCols z2) sMah epsIsoSq
          activeMaskList wFacets hRows gFacets tauList epsActiveMahSqList epsDeadMahSqList
          hu2Len hms hws hwR hwK hhs hhK hgs hgR hts heas heds,
        fastFrontierColProj16384_eq qCols z2 hqLen hqD2 hz2]
  else
    have hDec : decide (0 < sMah) = false := decide_eq_false hs
    rw [ite_pos_hub hs, hDec, Bool.false_and]

/-- Exact boolean decision equivalence between `fastFrontierSparseCone16384` and
    canonical `sparseActiveConeCert`. -/
theorem fastFrontierSparseCone16384_eq {d2 m rF k : Nat}
    (activeMaskList : List Bool)
    (qCols : List (List Int))
    (wFacets : List (List (List Int)))
    (hRows gFacets : List (List Int))
    (sMah : Int)
    (tauList epsActiveMahSqList epsDeadMahSqList : List Int)
    (epsIsoSq : Int)
    (z2 : List Int)
    (hms : activeMaskList.length = m)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hws : wFacets.length = m)
    (hwR : ∀ wMat ∈ wFacets, wMat.length = rF)
    (hwK : ∀ wMat ∈ wFacets, ∀ row ∈ wMat, row.length = k)
    (hhs : hRows.length = m) (hhK : ∀ row ∈ hRows, row.length = k)
    (hgs : gFacets.length = m) (hgR : ∀ g ∈ gFacets, g.length = rF)
    (hts : tauList.length = m)
    (heas : epsActiveMahSqList.length = m)
    (heds : epsDeadMahSqList.length = m)
    (hz2 : z2.length = d2) :
    fastFrontierSparseCone16384 activeMaskList qCols wFacets hRows gFacets
        sMah tauList epsActiveMahSqList epsDeadMahSqList epsIsoSq z2 =
      sparseActiveConeCert
        (boolMaskOfList m activeMaskList)
        (matOfCols d2 k qCols)
        (matFacetsOfLists m rF k wFacets)
        (matOfRows m k hRows)
        (fun j => vecOfList rF (listGetRow gFacets j.val))
        sMah
        (vecOfList m tauList)
        (vecOfList m epsActiveMahSqList)
        (vecOfList m epsDeadMahSqList)
        epsIsoSq
        (vecOfList d2 z2) := by
  have hGetMatLen :
      ∀ {n : Nat} (ws : List (List (List Int))),
        ws.length = n → (∀ wm ∈ ws, wm.length = rF) →
        ∀ j : Fin n, (listGetMat ws j.val).length = rF := by
    intro n
    induction n with
    | zero =>
      intro _ _ _ j
      exact absurd j.isLt (Nat.not_lt_zero j.val)
    | succ n' ih =>
      intro ws hLen hMem ⟨idx, isLt⟩
      cases ws with
      | nil => nomatch hLen
      | cons w0 ws' =>
        cases idx with
        | zero => exact hMem w0 (List.Mem.head ws')
        | succ j' =>
          exact ih ws' (Nat.succ.inj hLen) (fun wm hwm => hMem wm (List.Mem.tail w0 hwm))
            ⟨j', Nat.lt_of_succ_lt_succ isLt⟩
  have hGetRowLen :
      ∀ {n : Nat} (gs : List (List Int)),
        gs.length = n → (∀ g ∈ gs, g.length = rF) →
        ∀ j : Fin n, (listGetRow gs j.val).length = rF := by
    intro n
    induction n with
    | zero =>
      intro _ _ _ j
      exact absurd j.isLt (Nat.not_lt_zero j.val)
    | succ n' ih =>
      intro gs hLen hMem ⟨idx, isLt⟩
      cases gs with
      | nil => nomatch hLen
      | cons g0 gs' =>
        cases idx with
        | zero => exact hMem g0 (List.Mem.head gs')
        | succ j' =>
          exact ih gs' (Nat.succ.inj hLen) (fun g hg => hMem g (List.Mem.tail g0 hg))
            ⟨j', Nat.lt_of_succ_lt_succ isLt⟩
  exact fastFrontierSparseCone16384_varRank_eq (fun _ => rF)
    activeMaskList qCols wFacets hRows gFacets sMah
    tauList epsActiveMahSqList epsDeadMahSqList epsIsoSq z2
    hms hqLen hqD2 hws (hGetMatLen wFacets hws hwR) hwK
    hhs hhK hgs (hGetRowLen gFacets hgs hgR) hts heas heds hz2

/-- Soundness of `fastFrontierSparsePerFacetWhitenedCheck16384` across all `m` active/dead facets. -/
theorem fastFrontierSparsePerFacetWhitenedCheck16384_sound {d1 d2 m k : Nat}
    (rF : Fin m → Nat)
    (activeMaskList : List Bool)
    (wFacets : List (List (List Int)))
    (pCols qCols : List (List Int))
    (epsActiveMahSqList epsDeadMahSqList : List Int)
    (z1 z2 : List Int)
    (hms : activeMaskList.length = m)
    (hws : wFacets.length = m)
    (hwR : ∀ j : Fin m, (listGetMat wFacets j.val).length = rF j)
    (hwK : ∀ wMat ∈ wFacets, ∀ row ∈ wMat, row.length = k)
    (hpLen : pCols.length = k) (hpD1 : ∀ col ∈ pCols, col.length = d1)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (heas : epsActiveMahSqList.length = m)
    (heds : epsDeadMahSqList.length = m)
    (hz1 : z1.length = d1) (hz2 : z2.length = d2)
    (hCheck :
      fastFrontierSparsePerFacetWhitenedCheck16384
        activeMaskList wFacets pCols qCols epsActiveMahSqList epsDeadMahSqList z1 z2 = true) :
    ∀ j : Fin m,
      WhitenedResidualSq
        (matOfRows (rF j) k (listGetMat wFacets j.val))
        (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1) (vecOfList d2 z2) ≤
        (if boolMaskOfList m activeMaskList j then
          vecOfList m epsActiveMahSqList j
        else
          vecOfList m epsDeadMahSqList j) := by
  unfold fastFrontierSparsePerFacetWhitenedCheck16384 at hCheck
  simp only [withStrictFrVec_eq] at hCheck
  have hu1Len : (fastFrontierColProj16384 pCols z1).length = k := by
    rw [fastFrontierColProj16384_length]; exact hpLen
  have hu2Len : (fastFrontierColProj16384 qCols z2).length = k := by
    rw [fastFrontierColProj16384_length]; exact hqLen
  let delta := listSub (fastFrontierColProj16384 pCols z1) (fastFrontierColProj16384 qCols z2)
  have hDeltaLen : delta.length = k := listSub_length _ _ hu1Len hu2Len
  have hDeltaEq :
      vecOfList k delta =
        vecSub
          (matVec (transpose (matOfCols d1 k pCols)) (vecOfList d1 z1))
          (matVec (transpose (matOfCols d2 k qCols)) (vecOfList d2 z2)) := by
    rw [listSub_eq_vecSub _ _ hu1Len hu2Len,
        fastFrontierColProj16384_eq pCols z1 hpLen hpD1 hz1,
        fastFrontierColProj16384_eq qCols z2 hqLen hqD2 hz2]
  have hLoop :
      ∀ (n : Nat) (rFn : Fin n → Nat)
        (ms : List Bool) (ws : List (List (List Int))) (eas eds : List Int),
        ms.length = n → ws.length = n →
        (∀ j : Fin n, (listGetMat ws j.val).length = rFn j) →
        (∀ wMat ∈ ws, ∀ row ∈ wMat, row.length = k) →
        eas.length = n → eds.length = n →
        frSparseWhitenedSlow delta ms ws eas eds = true →
        ∀ j : Fin n,
          normSq (matVec (matOfRows (rFn j) k (listGetMat ws j.val)) (vecOfList k delta)) ≤
            (if boolMaskOfList n ms j then vecOfList n eas j else vecOfList n eds j) := by
    intro n
    induction n with
    | zero =>
      intro _ _ _ _ _ _ _ _ _ _ _ hOk j
      exact absurd j.isLt (Nat.not_lt_zero j.val)
    | succ n' ih =>
      intro rFn ms ws eas eds hmL hwL hwRn hwKn heaL hedL hOk ⟨idx, isLt⟩
      cases ms with | nil => nomatch hmL | cons m0 ms' =>
      cases ws with | nil => nomatch hwL | cons w0 ws' =>
      cases eas with | nil => nomatch heaL | cons ea0 eas' =>
      cases eds with | nil => nomatch hedL | cons ed0 eds' =>
      unfold frSparseWhitenedSlow at hOk
      dsimp only at hOk
      rw [Bool.and_eq_true, decide_eq_true_eq] at hOk
      rcases hOk with ⟨h0, hRest⟩
      cases idx with
      | zero =>
        let j0 : Fin (n' + 1) := ⟨0, Nat.zero_lt_succ n'⟩
        have hw0R : w0.length = rFn j0 := hwRn j0
        have hw0K : ∀ row ∈ w0, row.length = k := hwKn w0 (List.Mem.head ws')
        have hRowLen : (rowMatVec w0 delta).length = rFn j0 := by
          rw [rowMatVec_length]; exact hw0R
        rw [listNormSq_eq_normSq _ hRowLen,
            rowMatVec_eq_matVec w0 delta hw0R hw0K hDeltaLen] at h0
        exact h0
      | succ j' =>
        exact ih
          (fun j => rFn ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩)
          ms' ws' eas' eds'
          (Nat.succ.inj hmL) (Nat.succ.inj hwL)
          (fun j => hwRn ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩)
          (fun wm hwm => hwKn wm (List.Mem.tail w0 hwm))
          (Nat.succ.inj heaL) (Nat.succ.inj hedL)
          hRest
          ⟨j', Nat.lt_of_succ_lt_succ isLt⟩
  intro j
  have hBound :=
    hLoop m rF activeMaskList wFacets epsActiveMahSqList epsDeadMahSqList
      hms hws hwR hwK heas heds hCheck j
  rw [hDeltaEq] at hBound
  exact hBound

/-- Variable-rank reflected soundness of `fastFrontierSparseCone16384`. -/
theorem fastFrontierSparseCone16384_varRank_sound {d1 d2 m k : Nat}
    (rF : Fin m → Nat)
    (activeMaskList : List Bool)
    (pCols qCols : List (List Int))
    (wFacets : List (List (List Int)))
    (hRows gFacets : List (List Int))
    (sMah : Int)
    (tauList epsActiveMahSqList epsDeadMahSqList : List Int)
    (epsIsoSq : Int)
    (z1 z2 : List Int)
    (hms : activeMaskList.length = m)
    (hpLen : pCols.length = k) (hpD1 : ∀ col ∈ pCols, col.length = d1)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hws : wFacets.length = m)
    (hwR : ∀ j : Fin m, (listGetMat wFacets j.val).length = rF j)
    (hwK : ∀ wMat ∈ wFacets, ∀ row ∈ wMat, row.length = k)
    (hhs : hRows.length = m) (hhK : ∀ row ∈ hRows, row.length = k)
    (hgs : gFacets.length = m)
    (hgR : ∀ j : Fin m, (listGetRow gFacets j.val).length = rF j)
    (hts : tauList.length = m)
    (heas : epsActiveMahSqList.length = m)
    (heds : epsDeadMahSqList.length = m)
    (hz1 : z1.length = d1) (hz2 : z2.length = d2)
    (hFacetCheck :
      fastFrontierSparsePerFacetWhitenedCheck16384
        activeMaskList wFacets pCols qCols epsActiveMahSqList epsDeadMahSqList z1 z2 = true)
    (hIsoCheck :
      fastFrontierAlignmentResidualSq16384 pCols qCols z1 z2 ≤ epsIsoSq)
    (hCert :
      fastFrontierSparseCone16384 activeMaskList qCols wFacets hRows gFacets
        sMah tauList epsActiveMahSqList epsDeadMahSqList epsIsoSq z2 = true) :
    SparseConeSafe
      (boolMaskOfList m activeMaskList)
      (matOfRows m k hRows)
      (vecOfList m tauList)
      (matVec (transpose (matOfCols d1 k pCols)) (vecOfList d1 z1)) := by
  have hFacetMah :=
    fastFrontierSparsePerFacetWhitenedCheck16384_sound rF
      activeMaskList wFacets pCols qCols epsActiveMahSqList epsDeadMahSqList z1 z2
      hms hws hwR hwK hpLen hpD1 hqLen hqD2 heas heds hz1 hz2 hFacetCheck
  rw [fastFrontierAlignmentResidualSq16384_eq pCols qCols z1 z2
        hpLen hpD1 hqLen hqD2 hz1 hz2] at hIsoCheck
  rw [fastFrontierSparseCone16384_varRank_eq rF activeMaskList qCols wFacets hRows gFacets
        sMah tauList epsActiveMahSqList epsDeadMahSqList epsIsoSq z2
        hms hqLen hqD2 hws hwR hwK hhs hhK hgs hgR hts heas heds hz2] at hCert
  exact (sparse_active_mahalanobis_varRank_cone_sound rF
    (boolMaskOfList m activeMaskList)
    (matOfCols d1 k pCols) (matOfCols d2 k qCols)
    (fun j => matOfRows (rF j) k (listGetMat wFacets j.val))
    (matOfRows m k hRows)
    (fun j => vecOfList (rF j) (listGetRow gFacets j.val))
    sMah
    (vecOfList m tauList)
    (vecOfList m epsActiveMahSqList)
    (vecOfList m epsDeadMahSqList)
    epsIsoSq
    (vecOfList d1 z1) (vecOfList d2 z2)
    hFacetMah hIsoCheck hCert).2

/-- **Headline (`fastFrontierSparseCone16384_sound`):**
    List form of `SparseCone.sparse_active_mahalanobis_cone_sound` for
    `fastFrontierSparseCone16384`. If the check returns `true` on `z2`, the per-facet whitened
    pair residual bounds hold (`hFacetMah`) and `AlignmentResidualSq ≤ epsIsoSq` holds (`hIso`),
    then `SparseConeSafe` holds for `Pᵀ z₁`: active facets satisfy `tau j ≤ ⟨H j, Pᵀ z₁⟩`, and
    inactive facets satisfy `⟨H j, Pᵀ z₁⟩ ≤ tau j` and `saeReLU (⟨H j, Pᵀ z₁⟩ - tau j) = 0`.
    The check reads `z2` only; the residual bounds are hypotheses about the pair. The statement
    has no bound on the dimension or on the number of facets. -/
theorem fastFrontierSparseCone16384_sound {d1 d2 m rF k : Nat}
    (activeMaskList : List Bool)
    (pCols qCols : List (List Int))
    (wFacets : List (List (List Int)))
    (hRows gFacets : List (List Int))
    (sMah : Int)
    (tauList epsActiveMahSqList epsDeadMahSqList : List Int)
    (epsIsoSq : Int)
    (z1 z2 : List Int)
    (hms : activeMaskList.length = m)
    (_hpLen : pCols.length = k) (_hpD1 : ∀ col ∈ pCols, col.length = d1)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hws : wFacets.length = m)
    (hwR : ∀ wMat ∈ wFacets, wMat.length = rF)
    (hwK : ∀ wMat ∈ wFacets, ∀ row ∈ wMat, row.length = k)
    (hhs : hRows.length = m) (hhK : ∀ row ∈ hRows, row.length = k)
    (hgs : gFacets.length = m) (hgR : ∀ g ∈ gFacets, g.length = rF)
    (hts : tauList.length = m)
    (heas : epsActiveMahSqList.length = m)
    (heds : epsDeadMahSqList.length = m)
    (_hz1 : z1.length = d1) (hz2 : z2.length = d2)
    (hFacetMah :
      ∀ j : Fin m,
        WhitenedResidualSq
          (matFacetsOfLists m rF k wFacets j)
          (matOfCols d1 k pCols) (matOfCols d2 k qCols)
          (vecOfList d1 z1) (vecOfList d2 z2) ≤
          (if boolMaskOfList m activeMaskList j then
            vecOfList m epsActiveMahSqList j
          else
            vecOfList m epsDeadMahSqList j))
    (hIso :
      AlignmentResidualSq
        (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1) (vecOfList d2 z2) ≤ epsIsoSq)
    (hCert :
      fastFrontierSparseCone16384 activeMaskList qCols wFacets hRows gFacets
        sMah tauList epsActiveMahSqList epsDeadMahSqList epsIsoSq z2 = true) :
    SparseConeSafe
      (boolMaskOfList m activeMaskList)
      (matOfRows m k hRows)
      (vecOfList m tauList)
      (matVec (transpose (matOfCols d1 k pCols)) (vecOfList d1 z1)) := by
  rw [fastFrontierSparseCone16384_eq activeMaskList qCols wFacets hRows gFacets
        sMah tauList epsActiveMahSqList epsDeadMahSqList epsIsoSq z2
        hms hqLen hqD2 hws hwR hwK hhs hhK hgs hgR hts heas heds hz2] at hCert
  exact sparse_active_mahalanobis_cone_sound
    (boolMaskOfList m activeMaskList)
    (matOfCols d1 k pCols) (matOfCols d2 k qCols)
    (matFacetsOfLists m rF k wFacets)
    (matOfRows m k hRows)
    (fun j => vecOfList rF (listGetRow gFacets j.val))
    sMah
    (vecOfList m tauList)
    (vecOfList m epsActiveMahSqList)
    (vecOfList m epsDeadMahSqList)
    epsIsoSq
    (vecOfList d1 z1) (vecOfList d2 z2)
    hFacetMah hIso hCert

/-! ## 5. Closed `decide` (`collectAxioms == []`) 6-Spoke Hub & Canonical Schema Example -/

private def hubWitSpoke0Cols : List (List Int) :=
  [[10, 0, 1], [0, 10, 0]]

private def hubWitSpoke1Cols : List (List Int) :=
  [[10, 0, 0, 1], [0, 10, 0, 0]]

private def hubWitSpoke2Cols : List (List Int) :=
  [[10, 0, 1, 0], [0, 10, 0, 1]]

private def hubWitSpoke3Cols : List (List Int) :=
  [[10, 0, 0, 1, 0], [0, 10, 0, 0, 1]]

private def hubWitSpoke4Cols : List (List Int) :=
  [[10, 0, 1, 0, 0], [0, 10, 0, 1, 0]]

private def hubWitSpoke5Cols : List (List Int) :=
  [[10, 0, 0, 0, 1, 0], [0, 10, 0, 0, 0, 1]]

private def hubWitSixSpokes : List (List (List Int)) :=
  [hubWitSpoke0Cols, hubWitSpoke1Cols, hubWitSpoke2Cols,
   hubWitSpoke3Cols, hubWitSpoke4Cols, hubWitSpoke5Cols]

private def hubWitWRows : List (List Int) :=
  [[99, 0], [0, 99]]

private def hubWitWSpanRows : List (List Int) :=
  [[1, 0], [0, 1]]

private def hubWitMuSpan : List Int := [80, 60]
private def hubWitH : List Int := [10, 0]
private def hubWitG : List Int := [1, 0]
private def hubWitHRows : List (List Int) := [[10, 0], [10, 0]]
private def hubWitGRows : List (List Int) := [[1, 0], [1, 0]]
private def hubWitTaus : List Int := [400, 400]

private def hubWitZ0Clean : List Int := [8, 6, 0]
private def hubWitUHub : List Int := [81, 60]
private def hubWitZ5Clean : List Int := [8, 6, 0, 0, 2, 0]
private def hubWitZ5Stego : List Int := [8, 6, 3, -2, 3, 1]
private def hubWitZ5Unsafe : List Int := [4, 6, 0, 0, 0, 0]
private def hubWitVNull5 : List Int := [0, 0, 3, -2, 0, 0]

private def hubWitRawProseA : List Int := [42, 99, 7]
private def hubWitRawProseB : List Int := [42, 108, 15]

/-- **Headline (`six_spoke_star_edge_count_lt_fifteen_witness`):**
    One hand-built closed example, checked by `decide` (`collectAxioms == []`). The name
    describes the first part only; the statement has three parts:
    1. **Counts ($M = 6$):** `hubCalibrationBridges 6 = 6 < 15 = pairwiseCalibrationBridges 6`.
    2. **Hub-and-spoke check on small frames:** with a non-zero `dualDecompResidual`, the source
       spoke `hubWitSpoke0Cols` and the target spoke `hubWitSpoke5Cols` each satisfy the
       spoke-to-hub whitened bound (`≤ 10000`) and Euclidean bound (`≤ 2`);
       `hubTriangleEnvelopeCert` accepts the combined thresholds `40000` and `8`;
       `fastFrontierHubSpokeCert16384` returns `true` on `hubWitZ5Clean` and `false` on
       `hubWitZ5Unsafe`; and the source readout is at least `550`.
    3. **Equal route outputs for two pairs of inputs:**
       - `hubWitVNull5` projects to `[0, 0]`, and `fastFrontierHubRoute16384` returns
         `FastLatent [[8, 6], [8, 6]]` both for `hubWitZ5Clean` and for the perturbed
         `hubWitZ5Stego`;
       - on `[hubWitZ5Clean, hubWitZ5Unsafe]`, `fastFrontierHybridBus16384` returns different
         routes for the fallback payloads `hubWitRawProseA` and `hubWitRawProseB`, while
         `fastFrontierHubRoute16384` returns `FallbackText [1002, 0, 0] 1` and
         `fastScrubLexicalFallback 3 2` maps both routes to the same route.
    The example exhibits these evaluations for one set of hand-chosen inputs. -/
theorem six_spoke_star_edge_count_lt_fifteen_witness :
    decide (hubWitSixSpokes.length = 6 ∧
            hubCalibrationBridges 6 = 6 ∧
            pairwiseCalibrationBridges 6 = 15 ∧
            hubCalibrationBridges 6 < pairwiseCalibrationBridges 6) = true ∧
    decide (0 < listNormSq (fastDualDecompResidual 10 hubWitWRows hubWitH hubWitG)) = true ∧
    decide (fastFrontierSpokeToHubWhitenedSq16384 hubWitWRows hubWitSpoke0Cols hubWitZ0Clean hubWitUHub ≤ 10000 ∧
            fastFrontierSpokeToHubWhitenedSq16384 hubWitWRows hubWitSpoke5Cols hubWitZ5Clean hubWitUHub ≤ 10000 ∧
            fastFrontierSpokeToHubResidualSq16384 hubWitSpoke0Cols hubWitZ0Clean hubWitUHub ≤ 2 ∧
            fastFrontierSpokeToHubResidualSq16384 hubWitSpoke5Cols hubWitZ5Clean hubWitUHub ≤ 2) = true ∧
    hubTriangleEnvelopeCert 10000 10000 40000 = true ∧
    hubTriangleEnvelopeCert 2 2 8 = true ∧
    fastFrontierHubSpokeCert16384
      hubWitSpoke5Cols hubWitWRows hubWitH hubWitG 10 550 40000 8 hubWitZ5Clean = true ∧
    fastFrontierHubSpokeCert16384
      hubWitSpoke5Cols hubWitWRows hubWitH hubWitG 10 550 40000 8 hubWitZ5Unsafe = false ∧
    decide (550 ≤ listDot hubWitH (fastFrontierColProj16384 hubWitSpoke0Cols hubWitZ0Clean) ∧
            fastFrontierColProj16384 hubWitSpoke5Cols hubWitVNull5 = [0, 0]) = true ∧
    fastHybridRouteEqBool
      (fastFrontierHubRoute16384
        hubWitSpoke5Cols hubWitWRows hubWitWSpanRows hubWitMuSpan hubWitHRows hubWitGRows
        10 10 1 10 hubWitTaus 40000 8 250000 500
        [hubWitZ5Clean, hubWitZ5Clean] 3 2)
      (FastHybridRoute.FastLatent [[8, 6], [8, 6]]) = true ∧
    fastHybridRouteEqBool
      (fastFrontierHubRoute16384
        hubWitSpoke5Cols hubWitWRows hubWitWSpanRows hubWitMuSpan hubWitHRows hubWitGRows
        10 10 1 10 hubWitTaus 40000 8 250000 500
        [hubWitZ5Stego, hubWitZ5Stego] 3 2)
      (FastHybridRoute.FastLatent [[8, 6], [8, 6]]) = true ∧
    fastHybridRouteEqBool
      (fastFrontierHybridBus16384
        hubWitSpoke5Cols hubWitWRows hubWitWSpanRows hubWitMuSpan hubWitHRows hubWitGRows
        10 10 1 10 hubWitTaus 40000 8 250000 500
        [hubWitZ5Clean, hubWitZ5Unsafe] hubWitRawProseA)
      (fastFrontierHybridBus16384
        hubWitSpoke5Cols hubWitWRows hubWitWSpanRows hubWitMuSpan hubWitHRows hubWitGRows
        10 10 1 10 hubWitTaus 40000 8 250000 500
        [hubWitZ5Clean, hubWitZ5Unsafe] hubWitRawProseB) = false ∧
    fastHybridRouteEqBool
      (fastFrontierHubRoute16384
        hubWitSpoke5Cols hubWitWRows hubWitWSpanRows hubWitMuSpan hubWitHRows hubWitGRows
        10 10 1 10 hubWitTaus 40000 8 250000 500
        [hubWitZ5Clean, hubWitZ5Unsafe] 3 2)
      (FastHybridRoute.FallbackText [1002, 0, 0] 1) = true ∧
    fastHybridRouteEqBool
      (fastScrubLexicalFallback 3 2
        (fastFrontierHybridBus16384
          hubWitSpoke5Cols hubWitWRows hubWitWSpanRows hubWitMuSpan hubWitHRows hubWitGRows
          10 10 1 10 hubWitTaus 40000 8 250000 500
          [hubWitZ5Clean, hubWitZ5Unsafe] hubWitRawProseA))
      (fastScrubLexicalFallback 3 2
        (fastFrontierHybridBus16384
          hubWitSpoke5Cols hubWitWRows hubWitWSpanRows hubWitMuSpan hubWitHRows hubWitGRows
          10 10 1 10 hubWitTaus 40000 8 250000 500
          [hubWitZ5Clean, hubWitZ5Unsafe] hubWitRawProseB)) = true := by
  decide

end Platonic.HubSwitchboard

namespace Platonic.FastEval

abbrev fastFrontierDot16384 := Platonic.HubSwitchboard.fastFrontierDot16384
abbrev fastFrontierColProj16384 := Platonic.HubSwitchboard.fastFrontierColProj16384
abbrev fastFrontierNullResidualSq16384 := Platonic.HubSwitchboard.fastFrontierNullResidualSq16384
abbrev fastFrontierInSpanShiftSq16384 := Platonic.HubSwitchboard.fastFrontierInSpanShiftSq16384
abbrev fastFrontierAlignmentResidualSq16384 := Platonic.HubSwitchboard.fastFrontierAlignmentResidualSq16384
abbrev fastFrontierWhitenedResidualSq16384 := Platonic.HubSwitchboard.fastFrontierWhitenedResidualSq16384
abbrev fastFrontierSpokeToHubResidualSq16384 := Platonic.HubSwitchboard.fastFrontierSpokeToHubResidualSq16384
abbrev fastFrontierSpokeToHubWhitenedSq16384 := Platonic.HubSwitchboard.fastFrontierSpokeToHubWhitenedSq16384
abbrev fastFrontierHubSpokeCert16384 := Platonic.HubSwitchboard.fastFrontierHubSpokeCert16384
abbrev fastFrontierHubRoute16384 := Platonic.HubSwitchboard.fastFrontierHubRoute16384
abbrev fastFrontierDualFirewall16384 := Platonic.HubSwitchboard.fastFrontierDualFirewall16384
abbrev fastFrontierMultiSlotWhitenedCheck16384 := Platonic.HubSwitchboard.fastFrontierMultiSlotWhitenedCheck16384
abbrev fastFrontierMultiSlotIsoCheck16384 := Platonic.HubSwitchboard.fastFrontierMultiSlotIsoCheck16384
abbrev fastFrontierMultiSlotInSpanCheck16384 := Platonic.HubSwitchboard.fastFrontierMultiSlotInSpanCheck16384
abbrev fastFrontierMultiSlotSpokeToHubWhitenedCheck16384 :=
  Platonic.HubSwitchboard.fastFrontierMultiSlotSpokeToHubWhitenedCheck16384
abbrev fastFrontierMultiSlotSpokeToHubIsoCheck16384 :=
  Platonic.HubSwitchboard.fastFrontierMultiSlotSpokeToHubIsoCheck16384
abbrev fastFrontierHybridBus16384 := Platonic.HubSwitchboard.fastFrontierHybridBus16384
abbrev fastFrontierCanonicalHybridBus16384 := Platonic.HubSwitchboard.fastFrontierCanonicalHybridBus16384
abbrev fastFrontierSparseCone16384 := Platonic.HubSwitchboard.fastFrontierSparseCone16384
abbrev fastFrontierSparsePerFacetWhitenedCheck16384 :=
  Platonic.HubSwitchboard.fastFrontierSparsePerFacetWhitenedCheck16384

abbrev fastFrontierDot16384_eq := @Platonic.HubSwitchboard.fastFrontierDot16384_eq
abbrev fastFrontierColProj16384_eq := @Platonic.HubSwitchboard.fastFrontierColProj16384_eq
abbrev fastFrontierNullResidualSq16384_eq := @Platonic.HubSwitchboard.fastFrontierNullResidualSq16384_eq
abbrev fastFrontierHubSpokeCert16384_eq := @Platonic.HubSwitchboard.fastFrontierHubSpokeCert16384_eq
abbrev fastFrontierHubSpokeCert16384_direct_sound := @Platonic.HubSwitchboard.fastFrontierHubSpokeCert16384_direct_sound
abbrev fastFrontierHubSpokeCert16384_sound := @Platonic.HubSwitchboard.fastFrontierHubSpokeCert16384_sound
abbrev fastFrontierHubRoute16384_eq := @Platonic.HubSwitchboard.fastFrontierHubRoute16384_eq
abbrev fastFrontierHubRoute16384_sound := @Platonic.HubSwitchboard.fastFrontierHubRoute16384_sound
abbrev fastFrontierHubRoute16384_fast_sound := @Platonic.HubSwitchboard.fastFrontierHubRoute16384_fast_sound
abbrev fastFrontierDualFirewall16384_eq := @Platonic.HubSwitchboard.fastFrontierDualFirewall16384_eq
abbrev fastFrontierDualFirewall16384_sound := @Platonic.HubSwitchboard.fastFrontierDualFirewall16384_sound
abbrev fastFrontierDualFirewall16384_fast_sound := @Platonic.HubSwitchboard.fastFrontierDualFirewall16384_fast_sound
abbrev fastFrontierHybridBus16384_eq := @Platonic.HubSwitchboard.fastFrontierHybridBus16384_eq
abbrev fastFrontierHybridBus16384_sound := @Platonic.HubSwitchboard.fastFrontierHybridBus16384_sound
abbrev fastFrontierHybridBus16384_fast_sound := @Platonic.HubSwitchboard.fastFrontierHybridBus16384_fast_sound
abbrev fastFrontierCanonicalHybridBus16384_eq := @Platonic.HubSwitchboard.fastFrontierCanonicalHybridBus16384_eq
abbrev fastFrontierCanonicalHybridBus16384_sound := @Platonic.HubSwitchboard.fastFrontierCanonicalHybridBus16384_sound
abbrev fastFrontierCanonicalHybridBus16384_fast_sound :=
  @Platonic.HubSwitchboard.fastFrontierCanonicalHybridBus16384_fast_sound
abbrev fastFrontierSparseCone16384_varRank_eq := @Platonic.HubSwitchboard.fastFrontierSparseCone16384_varRank_eq
abbrev fastFrontierSparseCone16384_eq := @Platonic.HubSwitchboard.fastFrontierSparseCone16384_eq
abbrev fastFrontierSparsePerFacetWhitenedCheck16384_sound :=
  @Platonic.HubSwitchboard.fastFrontierSparsePerFacetWhitenedCheck16384_sound
abbrev fastFrontierSparseCone16384_varRank_sound := @Platonic.HubSwitchboard.fastFrontierSparseCone16384_varRank_sound
abbrev fastFrontierSparseCone16384_sound := @Platonic.HubSwitchboard.fastFrontierSparseCone16384_sound

end Platonic.FastEval

namespace Platonic

export Platonic.HubSwitchboard
  (hubEncode
   SpokeToHubResidualSq
   SpokeToHubWhitenedResidualSq
   hubCalibrationBridges
   pairwiseCalibrationBridges
   hubTriangleEnvelopeCert
   hubSpokeTransportCert
   normSq_vecAdd_add_vecSub
   normSq_vecAdd_le_two_mul
   normSq_vecAdd_expand
   normSq_vecAdd_tight_envelope
   hub_transitive_residual_triangle_bound
   hub_transitive_tight_envelope_bound
   hubSpokeTransportCert_direct_sound
   hub_mahalanobis_spoke_transport_sound
   hub_mahalanobis_spoke_tight_transport_sound
   star_graph_fewer_edges_than_complete_graph
   hub_calibration_bridges_lt_pairwise
   canonicalSchemaOfClass
   listCanonicalSchemaOfClass
   listCanonicalSchemaOfClass_length
   listCanonicalSchemaOfClass_eq
   canonicalSchemaOfClass_injective
   scrubLexicalFallback
   fastScrubLexicalFallback
   evaluateFrontierHybridBus
   canonicalHybridEvaluate
   scrubLexicalFallback_eq_canonicalHybridEvaluate
   frontier_hybrid_conditional_envelope_safety
   canonical_hybrid_conditional_envelope_safety
   canonical_hybrid_nullspace_and_within_class_fallback_invariance
   fastFrontierDot16384
   fastFrontierColProj16384
   fastFrontierNullResidualSq16384
   fastFrontierInSpanShiftSq16384
   fastFrontierAlignmentResidualSq16384
   fastFrontierWhitenedResidualSq16384
   fastFrontierSpokeToHubResidualSq16384
   fastFrontierSpokeToHubWhitenedSq16384
   fastFrontierHubSpokeCert16384
   fastFrontierHubRoute16384
   fastFrontierDualFirewall16384
   fastFrontierMultiSlotWhitenedCheck16384
   fastFrontierMultiSlotIsoCheck16384
   fastFrontierMultiSlotInSpanCheck16384
   fastFrontierMultiSlotSpokeToHubWhitenedCheck16384
   fastFrontierMultiSlotSpokeToHubIsoCheck16384
   fastFrontierHybridBus16384
   fastFrontierCanonicalHybridBus16384
   fastFrontierSparseCone16384
   fastFrontierSparsePerFacetWhitenedCheck16384
   fastFrontierDot16384_eq
   fastFrontierColProj16384_eq
   fastFrontierNullResidualSq16384_eq
   fastFrontierHubSpokeCert16384_eq
   fastFrontierHubSpokeCert16384_direct_sound
   fastFrontierHubSpokeCert16384_sound
   fastFrontierHubRoute16384_eq
   fastFrontierHubRoute16384_sound
   fastFrontierHubRoute16384_fast_sound
   fastFrontierDualFirewall16384_eq
   fastFrontierDualFirewall16384_sound
   fastFrontierDualFirewall16384_fast_sound
   fastFrontierHybridBus16384_eq
   fastFrontierHybridBus16384_sound
   fastFrontierHybridBus16384_fast_sound
   fastFrontierCanonicalHybridBus16384_eq
   fastFrontierCanonicalHybridBus16384_sound
   fastFrontierCanonicalHybridBus16384_fast_sound
   fastFrontierSparseCone16384_varRank_eq
   fastFrontierSparseCone16384_eq
   fastFrontierSparsePerFacetWhitenedCheck16384_sound
   fastFrontierSparseCone16384_varRank_sound
   fastFrontierSparseCone16384_sound
   six_spoke_star_edge_count_lt_fifteen_witness)

end Platonic
