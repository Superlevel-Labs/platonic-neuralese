import Lean
import Platonic.StiefelCert
import Platonic.NullSpaceStego
import Platonic.PolyhedralCert
import Platonic.QuantizedFirewall
import Platonic.MahalanobisCert
import Platonic.FastEval
import Platonic.DualShiftFirewall
import Platonic.TaylorPullback
import Platonic.MultiSlotBus
import Platonic.OnlineConformal
import Platonic.HybridProtocol
import Platonic.SparseCone
import Platonic.OutlierMoE
import Platonic.HubSwitchboard
import Platonic.Certificates.CrossModelSoundnessCert
import Platonic.Certificates.AdaptiveFirewallCert
import Platonic.Certificates.Frontier72BSoundnessCert

/-!
# Differential-test oracle for `Platonic` v0 + v0.2 + v0.3 + v0.4 + v0.5 + v0.6 certificate kernels

`lake env lean --run tools/DiffExport.lean` evaluates the exact Lean 4.34.1 definitions in
`Platonic.StiefelCert`, `Platonic.NullSpaceStego`, `Platonic.PolyhedralCert`,
`Platonic.QuantizedFirewall`, `Platonic.MahalanobisCert`, `Platonic.FastEval`,
`Platonic.DualShiftFirewall`, `Platonic.TaylorPullback`, `Platonic.MultiSlotBus`,
`Platonic.OnlineConformal`, `Platonic.HybridProtocol`, `Platonic.SparseCone`,
`Platonic.OutlierMoE`, and `Platonic.HubSwitchboard` across
120 diverse vectors spanning 10 categories (`clean`, `boundary`, `high_stiefel_defect`,
`null_space_stego`, `scale_edge_cases`, `polyhedral_sae_firewall`,
`mahalanobis_fasteval_u512`, `dual_shift_taylor_multislot_pcr`, `online_hybrid_sparse_pcr2`,
`outlier_moe_hub_keyring`) and unequal ambient dimensions `d1 != d2` (including `> 4096`-D
`Run16384` `4100`/`5120`/`8192`-D frontier evaluations), emitting one deterministic JSON record per line.

`tools/diff_check.py` evaluates pure Python (`rational_cert.py`, `firewall_cert.py`,
`mahalanobis_cert.py`, `dual_shift_cert.py`, `online_hybrid_cert.py`, `receipt_codec.py`),
the Rust `i128` + `u256`/`u512` + RFC 8032 Ed25519 single & `std::thread::scope`
multi-threaded zero-copy batch FFI (`fast_cert.py` -> `runtime/platonic_fastcert_rs`), the
standalone zero-dependency `platonic-verify` one-shot CLI (`PLATPCR1` + signed `PLATPCR2`),
and the persistent `platonic-verify stream` daemon (`StreamReceiptVerifier`) across the
identical 120 inputs. The results have to agree exactly wherever an implementation computes one, and
`--self-test` adds tampered-result checks.
-/

open Lean (Json toJson)
open Platonic

namespace DiffExport

def listGetInt : List Int → Nat → Int
  | [], _ => 0
  | x :: _, 0 => x
  | _ :: xs, n + 1 => listGetInt xs n

def listGetRow : List (List Int) → Nat → List Int
  | [], _ => []
  | r :: _, 0 => r
  | _ :: rs, n + 1 => listGetRow rs n

def listGetMat : List (List (List Int)) → Nat → List (List Int)
  | [], _ => []
  | m :: _, 0 => m
  | _ :: ms, n + 1 => listGetMat ms n

def vecOfList (d : Nat) (xs : List Int) : Vec d :=
  fun i => listGetInt xs i.val

def matOfLists (m n : Nat) (rows : List (List Int)) : Mat m n :=
  fun i j => listGetInt (listGetRow rows i.val) j.val

def matFamilyOfLists (m rF k : Nat) (mats : List (List (List Int))) : Fin m → Mat rF k :=
  fun j => matOfLists rF k (listGetMat mats j.val)

def vecFamilyOfLists (m rF : Nat) (rows : List (List Int)) : Fin m → Vec rF :=
  fun j => vecOfList rF (listGetRow rows j.val)

def slotVecsOfLists (L d : Nat) (rows : List (List Int)) : Fin L → Vec d :=
  fun slot => vecOfList d (listGetRow rows slot.val)

def transposeCols (k : Nat) (rows : List (List Int)) : List (List Int) :=
  (List.range k).map (fun j => rows.map (fun row => listGetInt row j))

def vecToList : {d : Nat} → Vec d → List Int
  | 0, _ => []
  | d + 1, v =>
      v ⟨0, Nat.zero_lt_succ d⟩ ::
      vecToList (fun (i : Fin d) => v ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)

def packetToLists : {L k : Nat} → Platonic.MultiSlotBus.LatentPacket L k → List (List Int)
  | 0, _, _ => []
  | n + 1, _, pkt =>
      vecToList (pkt ⟨0, Nat.zero_lt_succ n⟩) ::
      packetToLists (fun s => pkt ⟨s.val + 1, Nat.succ_lt_succ s.isLt⟩)

def finMapBool : (m : Nat) → (Fin m → Bool) → List Bool
  | 0, _ => []
  | m + 1, f =>
      f ⟨0, Nat.zero_lt_succ m⟩ ::
      finMapBool m (fun (i : Fin m) => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)

def basisRow (k idx : Nat) (scale : Int) : List Int :=
  (List.range k).map (fun j => if j == idx then scale else 0)

def defaultPolyH (h : List Int) : List (List Int) :=
  [h, h.reverse]

def defaultPolyTau (tau : Int) : List Int :=
  [tau, tau - 5]

/-- Deterministic overcomplete (`m = k + 2 > k`) SAE dictionary derived from `(k, h)`. -/
def defaultSaeD (k : Nat) (h : List Int) : List (List Int) :=
  let basisRows := (List.range k).map (fun j => basisRow k j 2)
  basisRows ++ [h, h.map (fun x => -x)]

def defaultSaeBias (k : Nat) (tau : Int) : List Int :=
  ((List.range k).map (fun j => Int.ofNat j)) ++ [tau, -tau + 10]

def defaultSaeActiveLbs (k : Nat) : List Int :=
  ((List.range k).map (fun _ => (1 : Int))) ++ [0, 2]

/-- Deterministic anisotropic integer whitener `W : Mat k k` (`diag(1, 2, 3, ...)`). -/
def defaultMahW (k : Nat) : List (List Int) :=
  (List.range k).map (fun i => basisRow k i (Int.ofNat ((i % 3) + 1)))

structure RawSample where
  id : String
  category : String
  d1 : Nat
  d2 : Nat
  k : Nat
  s : Int
  q : Int := 4
  P : List (List Int)
  Q : List (List Int)
  z1 : List Int
  z2 : List Int
  h : List Int
  tau : Int
  epsAlignSq : Int
  epsNullSq : Int
  H : Option (List (List Int)) := none
  polyTau : Option (List Int) := none
  D : Option (List (List Int)) := none
  saeBias : Option (List Int) := none
  saeActiveLbs : Option (List Int) := none
  sMah : Option Int := none
  W : Option (List (List Int)) := none
  g : Option (List Int) := none
  G : Option (List (List Int)) := none
  epsMahSq : Option Int := none
  epsIsoSq : Option Int := none
  epsFacet0 : Option Int := none
  epsFacetSq : Option (List Int) := none
  twoTermArgs : Option (Int × Int × Int) := none
  sSpan : Option Int := none
  Wspan : Option (List (List Int)) := none
  muSpan : Option (List Int) := none
  epsSpanSq : Option Int := none
  rFacet : Option Nat := none
  Wfacets : Option (List (List (List Int))) := none
  Gfacets : Option (List (List Int)) := none
  epsFacetMahSq : Option (List Int) := none
  taylorArgs :
    Option (List (List Int) × List (List Int) × List Int × Int × Int × Int × Int × Int) := none
  busSlots :
    Option (List (List Int) × List (List Int) × List Int × List (List Int) × List (List Int)) := none
  aciArgs :
    Option (Int × Int × Int × Int × Int × Int × List Int) := none
  onlineFwArgs :
    Option (Int × Int × Int × Int × Int × Int × Int × Int) := none
  hybridFallbackTokens : Option (List Int) := none
  sparseConeArgs : Option (List Bool × List Int × List Int) := none
  clipBounds : Option (List Int) := none
  moeArgs :
    Option (Int × Int × Int × List Int × Int × Int × Int × Int × List Int) := none
  hubArgs : Option (Int × Int × Int × Nat × Nat) := none
  frontierHighDim : Option (Nat × Int × Int) := none

def resolvePoly (sp : RawSample) : List (List Int) × List Int :=
  match sp.H, sp.polyTau with
  | some hRows, some tVals => (hRows, tVals)
  | _, _ => (defaultPolyH sp.h, defaultPolyTau sp.tau)

def resolveSae (sp : RawSample) : List (List Int) × List Int × List Int :=
  match sp.D, sp.saeBias, sp.saeActiveLbs with
  | some dRows, some bVals, some lbVals => (dRows, bVals, lbVals)
  | _, _, _ => (defaultSaeD sp.k sp.h, defaultSaeBias sp.k sp.tau, defaultSaeActiveLbs sp.k)

def resolveMah (sp : RawSample) (polyHRows : List (List Int)) :
    Int × List (List Int) × List Int × List (List Int) × Int × Int × Int × List Int :=
  let sM := sp.sMah.getD sp.s
  let wRows := sp.W.getD (defaultMahW sp.k)
  let gVec := sp.g.getD sp.h
  let gRows := sp.G.getD polyHRows
  let eMah := sp.epsMahSq.getD (4 * sp.epsAlignSq)
  let eIso := sp.epsIsoSq.getD sp.epsAlignSq
  let eFac0 := sp.epsFacet0.getD (Platonic.FastEval.listNormSq sp.h * sp.epsAlignSq)
  let eFacVec := sp.epsFacetSq.getD
    (polyHRows.map (fun r => Platonic.FastEval.listNormSq r * sp.epsAlignSq))
  (sM, wRows, gVec, gRows, eMah, eIso, eFac0, eFacVec)

def resolveDualSpan (sp : RawSample) (wRows : List (List Int)) :
    Int × List (List Int) × List Int × Int :=
  let sSp := sp.sSpan.getD 1
  let wsRows := sp.Wspan.getD wRows
  let muList := sp.muSpan.getD (List.replicate sp.k 0)
  let eSpan := sp.epsSpanSq.getD 1000000000000000000000000000000000000
  (sSp, wsRows, muList, eSpan)

def resolvePerFacet (sp : RawSample) (mPoly : Nat) (wRows gRows : List (List Int)) (epsMahSq : Int) :
    Nat × List (List (List Int)) × List (List Int) × List Int :=
  let rF := sp.rFacet.getD wRows.length
  let wfRows := sp.Wfacets.getD (List.replicate mPoly wRows)
  let gfRows := sp.Gfacets.getD gRows
  let efList := sp.epsFacetMahSq.getD (List.replicate mPoly epsMahSq)
  (rF, wfRows, gfRows, efList)

def resolveTaylor (sp : RawSample) (targetVal : Int) :
    List (List Int) × List (List Int) × List Int × Int × Int × Int × Int × Int :=
  match sp.taylorArgs with
  | some args => args
  | none =>
      let eRem := if decide (sp.epsAlignSq ≤ 1000000000000) then sp.epsAlignSq else 1000
      ([[1, 0], [0, 1]], [[1, 0], [0, 1]], [1, 0], 1, 1, targetVal, sp.tau, eRem)

def listGetBool : List Bool → Nat → Bool
  | [], _ => false
  | b :: _, 0 => b
  | _ :: bs, n + 1 => listGetBool bs n

def boolMaskOfList (m : Nat) (bs : List Bool) : Fin m → Bool :=
  fun j => listGetBool bs j.val

def resolveBusSlots (sp : RawSample)
    (polyHRows gRows : List (List Int)) (polyTauList gList : List Int) :
    List (List Int) × List (List Int) × List Int × List (List Int) × List (List Int) :=
  match sp.busSlots with
  | some args => args
  | none =>
      let idx1 := 1 % polyHRows.length
      let bh := [sp.h, listGetRow polyHRows 0, listGetRow polyHRows idx1, sp.h]
      let bg := [gList, listGetRow gRows 0, listGetRow gRows idx1, gList]
      let bt := [sp.tau, listGetInt polyTauList 0, listGetInt polyTauList idx1, sp.tau - 2]
      let bz1 := [sp.z1, sp.z1, sp.z1, sp.z1]
      let bz2 := [sp.z2, sp.z2, sp.z2, sp.z2]
      (bh, bg, bt, bz1, bz2)

def resolveAci (sp : RawSample) (nullSq inSpanSq : Int) :
    Int × Int × Int × Int × Int × Int × List Int :=
  match sp.aciArgs with
  | some args => args
  | none =>
      let th0 :=
        if decide (0 ≤ sp.epsNullSq ∧ sp.epsNullSq ≤ 1000000) then sp.epsNullSq else 100
      let s0 := if decide (0 ≤ nullSq ∧ nullSq ≤ 1000000) then nullSq else 50
      let s2 := if decide (0 ≤ inSpanSq ∧ inSpanSq ≤ 1000000) then inSpanSq else 120
      (0, 1000000, th0, 5, 1, 10, [s0, 0, s2, 0])

def resolveOnlineFw (sp : RawSample) (epsMahSq epsSpanSq : Int) :
    Platonic.OnlineConformal.OnlineDualThresholds ×
    (Int × Int × Int × Int × Int × Int × Int × Int) :=
  let initNull := if decide (0 ≤ sp.epsNullSq) then sp.epsNullSq else 0
  let initSpan := if decide (0 ≤ epsSpanSq) then epsSpanSq else 0
  let initMah := if decide (0 ≤ epsMahSq) then epsMahSq else 0
  let initTh : Platonic.OnlineConformal.OnlineDualThresholds :=
    { epsNullSq := initNull, epsSpanSq := initSpan, epsMahSq := initMah }
  match sp.onlineFwArgs with
  | some args => (initTh, args)
  | none =>
      let nMax := (if decide (initNull ≤ 1000000) then 1000000 else initNull) + 1000
      let spMax := (if decide (initSpan ≤ 1000000) then 1000000 else initSpan) + 1000
      (initTh, (0, nMax, 0, spMax, 3, 5, 1, 10))

def resolveHybridFallback (sp : RawSample) : List Int :=
  sp.hybridFallbackTokens.getD [101, 42, 102]

def resolveSparseCone (sp : RawSample) (mPoly : Nat) (epsFacetMahList : List Int) :
    List Bool × List Int × List Int :=
  match sp.sparseConeArgs with
  | some args => args
  | none =>
      let mask := (List.range mPoly).map (fun j => j % 2 == 0)
      let eAct := epsFacetMahList
      let eDead :=
        epsFacetMahList.map (fun e =>
          if decide (0 ≤ e ∧ e ≤ 1000000000000) then 2 * e + 16
          else if decide (0 ≤ e) then e else 0)
      (mask, eAct, eDead)

def resolveClipBounds (sp : RawSample) : List Int :=
  match sp.clipBounds with
  | some bnds => bnds
  | none => sp.z2.map (fun x => (if decide (0 ≤ x) then x else -x) + 10)

def resolveMoe (sp : RawSample) (margin : Int) :
    Int × Int × Int × List Int × Int × Int × Int × Int × List Int :=
  match sp.moeArgs with
  | some args => args
  | none =>
      let eRem := if decide (0 ≤ sp.epsAlignSq ∧ sp.epsAlignSq ≤ 1000000) then sp.epsAlignSq else 4
      let mBase := if decide (-1000000 ≤ margin ∧ margin ≤ 1000000) then margin else 20
      (20, 10, 4, [2, 1], mBase, 4, 1, eRem, [1, 0])

def resolveHub (sp : RawSample) (epsIsoSq : Int) (dTok : Nat) :
    Int × Int × Int × Nat × Nat :=
  match sp.hubArgs with
  | some args => args
  | none =>
      let eBase := if decide (0 ≤ epsIsoSq ∧ epsIsoSq ≤ 1000000000000) then epsIsoSq else 4
      (eBase, eBase, 4 * eBase + 4, 2, dTok)

def buildFrontierHighDimColsAndVecs (dHi : Nat) (spikeVal clipBnd : Int) :
    List (List Int) × List Int × List Int :=
  let idxs := (Array.range dHi).toList
  let qHiCols : List (List Int) :=
    (List.range 8).map (fun j =>
      idxs.map (fun i =>
        if i == j then (10 : Int)
        else if i + 8 == dHi + j then (1 : Int)
        else 0))
  let clipHi : List Int :=
    idxs.map (fun i => if i + 1 == dHi then clipBnd else (100 : Int))
  let zHi : List Int :=
    idxs.map (fun i =>
      if i == 0 then (20 : Int)
      else if i == 1 then (10 : Int)
      else if i + 8 == dHi then (4 : Int)
      else if i + 2 == dHi then (-3 : Int)
      else if i + 1 == dHi then spikeVal
      else 0)
  (qHiCols, clipHi, zHi)

def validateShape (sp : RawSample)
    (polyH : List (List Int)) (polyTau : List Int)
    (saeD : List (List Int)) (saeBias : List Int) (saeLbs : List Int)
    (wRows : List (List Int)) (gVec : List Int) (gRows : List (List Int))
    (epsFacetVec : List Int)
    (wSpanRows : List (List Int)) (muSpanList : List Int)
    (rFacet : Nat) (wFacetsRows : List (List (List Int))) (gFacetsRows : List (List Int))
    (epsFacetMahList : List Int)
    (tMpull tJ : List (List Int)) (tGammaW : List Int)
    (busH busG : List (List Int)) (busTau : List Int)
    (busZ1 busZ2 : List (List Int))
    (fbToks : List Int)
    (sparseMask : List Bool) (sparseEpsAct sparseEpsDead : List Int)
    (clipBoundsList : List Int) (moeDelta moeGammaW : List Int) : IO Unit := do
  unless sp.d1 > 0 && sp.d2 > 0 && sp.k > 0 do
    throw (IO.userError s!"{sp.id}: dimensions must be positive")
  unless sp.P.length == sp.d1 && sp.P.all (fun r => r.length == sp.k) do
    throw (IO.userError s!"{sp.id}: P shape mismatch vs ({sp.d1}, {sp.k})")
  unless sp.Q.length == sp.d2 && sp.Q.all (fun r => r.length == sp.k) do
    throw (IO.userError s!"{sp.id}: Q shape mismatch vs ({sp.d2}, {sp.k})")
  unless sp.z1.length == sp.d1 do
    throw (IO.userError s!"{sp.id}: z1 length mismatch vs {sp.d1}")
  unless sp.z2.length == sp.d2 do
    throw (IO.userError s!"{sp.id}: z2 length mismatch vs {sp.d2}")
  unless sp.h.length == sp.k do
    throw (IO.userError s!"{sp.id}: h length mismatch vs {sp.k}")
  unless polyH.length > 0 && polyH.length == polyTau.length && polyH.all (fun r => r.length == sp.k) do
    throw (IO.userError s!"{sp.id}: polyhedral (H, polyTau) shape mismatch")
  unless saeD.length > sp.k && saeD.length == saeBias.length && saeD.length == saeLbs.length &&
      saeD.all (fun r => r.length == sp.k) do
    throw (IO.userError s!"{sp.id}: overcomplete SAE (D, saeBias, saeLbs) must have m > k={sp.k}")
  let rDim := wRows.length
  unless rDim > 0 && wRows.all (fun r => r.length == sp.k) do
    throw (IO.userError s!"{sp.id}: Mahalanobis W shape mismatch vs (r>0, k={sp.k})")
  unless gVec.length == rDim do
    throw (IO.userError s!"{sp.id}: Mahalanobis g length mismatch vs r={rDim}")
  unless gRows.length == polyH.length && gRows.all (fun r => r.length == rDim) do
    throw (IO.userError s!"{sp.id}: Mahalanobis G shape mismatch vs ({polyH.length}, {rDim})")
  unless epsFacetVec.length == polyH.length do
    throw (IO.userError s!"{sp.id}: epsFacetSq length mismatch vs {polyH.length}")
  unless wSpanRows.length > 0 && wSpanRows.all (fun r => r.length == sp.k) do
    throw (IO.userError s!"{sp.id}: Wspan shape mismatch vs (rSpan>0, k={sp.k})")
  unless muSpanList.length == sp.k do
    throw (IO.userError s!"{sp.id}: muSpan length mismatch vs k={sp.k}")
  unless rFacet > 0 && wFacetsRows.length == polyH.length &&
      wFacetsRows.all (fun m => m.length == rFacet && m.all (fun r => r.length == sp.k)) do
    throw (IO.userError s!"{sp.id}: Wfacets shape mismatch vs ({polyH.length}, {rFacet}, {sp.k})")
  unless gFacetsRows.length == polyH.length && gFacetsRows.all (fun r => r.length == rFacet) do
    throw (IO.userError s!"{sp.id}: Gfacets shape mismatch vs ({polyH.length}, {rFacet})")
  unless epsFacetMahList.length == polyH.length do
    throw (IO.userError s!"{sp.id}: epsFacetMahSq length mismatch vs {polyH.length}")
  let dOut := tJ.length
  let dIn := tMpull.length
  unless dOut > 0 && dIn > 0 && tJ.all (fun r => r.length == dIn) &&
      tMpull.all (fun r => r.length == dIn) && tGammaW.length == dOut do
    throw (IO.userError s!"{sp.id}: Taylor pullback (Mpull, J, gammaW) shape mismatch")
  unless busH.length == 4 && busH.all (fun r => r.length == sp.k) &&
      busG.length == 4 && busG.all (fun r => r.length == rDim) &&
      busTau.length == 4 &&
      busZ1.length == 4 && busZ1.all (fun r => r.length == sp.d1) &&
      busZ2.length == 4 && busZ2.all (fun r => r.length == sp.d2) do
    throw (IO.userError s!"{sp.id}: L=4 busSlots shape mismatch")
  unless fbToks.length > 0 do
    throw (IO.userError s!"{sp.id}: hybridFallbackTokens must be non-empty")
  unless sparseMask.length == polyH.length &&
      sparseEpsAct.length == polyH.length &&
      sparseEpsDead.length == polyH.length do
    throw (IO.userError s!"{sp.id}: sparseConeArgs length mismatch vs {polyH.length}")
  unless clipBoundsList.length == sp.d2 do
    throw (IO.userError s!"{sp.id}: clipBounds length mismatch vs {sp.d2}")
  unless moeDelta.length > 0 && moeGammaW.length > 0 do
    throw (IO.userError s!"{sp.id}: moeDelta and moeGammaW must be non-empty")
  match sp.frontierHighDim with
  | none => pure ()
  | some (dHi, _, _) =>
    unless dHi > 4096 && dHi ≤ 16384 do
      throw (IO.userError s!"{sp.id}: frontierHighDim dHi={dHi} must satisfy 4096 < dHi ≤ 16384")

def evalSample (sp : RawSample) : IO Json := do
  let (polyHRows, polyTauList) := resolvePoly sp
  let (saeDRows, saeBiasList, saeLbsList) := resolveSae sp
  let (sMah, wRows, gList, gRows, epsMahSq, epsIsoSq, epsFacet0, epsFacetList) :=
    resolveMah sp polyHRows
  let mPoly : Nat := polyHRows.length
  let (sSpan, wSpanRows, muSpanList, epsSpanSq) := resolveDualSpan sp wRows
  let (rFacet, wFacetsRows, gFacetsRows, epsFacetMahList) :=
    resolvePerFacet sp mPoly wRows gRows epsMahSq
  let (busHRows, busGRows, busTauList, busZ1Slots, busZ2Slots) :=
    resolveBusSlots sp polyHRows gRows polyTauList gList
  let (tMpullPre, tJPre, tGammaWPre, _, _, _, _, _) := resolveTaylor sp 0
  let fbTokList := resolveHybridFallback sp
  let (sparseMaskList, sparseEpsActList, sparseEpsDeadList) :=
    resolveSparseCone sp mPoly epsFacetMahList
  let clipBoundsList := resolveClipBounds sp
  let (_, _, _, moeDeltaPre, _, _, _, _, moeGammaWPre) := resolveMoe sp 0
  validateShape sp polyHRows polyTauList saeDRows saeBiasList saeLbsList
    wRows gList gRows epsFacetList wSpanRows muSpanList
    rFacet wFacetsRows gFacetsRows epsFacetMahList
    tMpullPre tJPre tGammaWPre
    busHRows busGRows busTauList busZ1Slots busZ2Slots
    fbTokList sparseMaskList sparseEpsActList sparseEpsDeadList
    clipBoundsList moeDeltaPre moeGammaWPre

  let rDim : Nat := wRows.length
  let rSpan : Nat := wSpanRows.length
  let mSae : Nat := saeDRows.length
  let P : Mat sp.d1 sp.k := matOfLists sp.d1 sp.k sp.P
  let Q : Mat sp.d2 sp.k := matOfLists sp.d2 sp.k sp.Q
  let W : Mat rDim sp.k := matOfLists rDim sp.k wRows
  let Wspan : Mat rSpan sp.k := matOfLists rSpan sp.k wSpanRows
  let muSpan : Vec sp.k := vecOfList sp.k muSpanList
  let z1 : Vec sp.d1 := vecOfList sp.d1 sp.z1
  let z2 : Vec sp.d2 := vecOfList sp.d2 sp.z2
  let h : Vec sp.k := vecOfList sp.k sp.h
  let g : Vec rDim := vecOfList rDim gList
  let H : Mat mPoly sp.k := matOfLists mPoly sp.k polyHRows
  let G : Mat mPoly rDim := matOfLists mPoly rDim gRows
  let polyTau : Vec mPoly := vecOfList mPoly polyTauList
  let epsFacetVec : Vec mPoly := vecOfList mPoly epsFacetList
  let Wfacets : Fin mPoly → Mat rFacet sp.k := matFamilyOfLists mPoly rFacet sp.k wFacetsRows
  let Gfacets : Fin mPoly → Vec rFacet := vecFamilyOfLists mPoly rFacet gFacetsRows
  let epsFacetMahVec : Vec mPoly := vecOfList mPoly epsFacetMahList
  let D : Mat mSae sp.k := matOfLists mSae sp.k saeDRows
  let saeBias : Vec mSae := vecOfList mSae saeBiasList
  let saeLbs : Vec mSae := vecOfList mSae saeLbsList

  -- v0 certificates (`Platonic.StiefelCert`, `Platonic.NullSpaceStego`)
  let defectPSq : Int := Platonic.StiefelCert.ScaledStiefelDefectSq sp.s P
  let defectQSq : Int := Platonic.StiefelCert.ScaledStiefelDefectSq sp.s Q
  let alignSq : Int := Platonic.StiefelCert.AlignmentResidualSq P Q z1 z2
  let u1Vec : Vec sp.k := matVec (transpose P) z1
  let u2Vec : Vec sp.k := Platonic.QuantizedFirewall.projectSubspace Q z2
  let margin : Int := dot h u1Vec - sp.tau
  let targetVal : Int := dot h u2Vec
  let csCert : Bool := decide (0 ≤ margin ∧ normSq h * alignSq ≤ margin * margin)
  let resVec : List Int := vecToList (Platonic.NullSpaceStego.ResidualVec sp.s Q z2)
  let nullSq : Int := Platonic.NullSpaceStego.NullResidualSq sp.s Q z2
  let routerCert : Bool :=
    Platonic.NullSpaceStego.latentRouterCert P Q sp.s sp.epsAlignSq sp.epsNullSq z1 z2

  -- v0.2 certificates (`Platonic.PolyhedralCert`, `Platonic.QuantizedFirewall`)
  let quantU2Json : Json :=
    if decide (0 < sp.q) then
      toJson (vecToList (Platonic.QuantizedFirewall.quantizeVec sp.q u2Vec))
    else
      Json.null
  let spHalfCert : Bool :=
    Platonic.PolyhedralCert.singlePassHalfspaceCert Q h sp.tau sp.epsAlignSq z2
  let polyCert : Bool :=
    Platonic.PolyhedralCert.polyhedralCert Q H polyTau sp.epsAlignSq z2
  let saeU1 : Vec mSae := Platonic.PolyhedralCert.saeEncode D saeBias u1Vec
  let saeU2List : List Int := vecToList (Platonic.PolyhedralCert.saeEncode D saeBias u2Vec)
  let saeActiveFlags : List Bool :=
    finMapBool mSae (fun r =>
      Platonic.PolyhedralCert.saeActiveFeatureCert Q D saeBias r (saeLbs r) sp.epsAlignSq z2)
  let saeDeadFlags : List Bool :=
    finMapBool mSae (fun r =>
      Platonic.PolyhedralCert.saeDeadFeatureCert Q D saeBias r sp.epsAlignSq z2)
  let fwOut :=
    Platonic.QuantizedFirewall.evaluateFirewall Q h sp.s sp.q sp.tau sp.epsAlignSq sp.epsNullSq z2
  let (fwDecStr, fwCodeJson) : String × Json :=
    match fwOut with
    | .PassQuantized code => ("PassQuantized", toJson (vecToList code))
    | .AbstainMargin => ("AbstainMargin", Json.null)
    | .RejectNullAnomaly => ("RejectNullAnomaly", Json.null)

  -- v0.3 certificates (`Platonic.MahalanobisCert` + `Platonic.FastEval`)
  let (twoXSq, twoYSq, twoMBound) :=
    sp.twoTermArgs.getD (sp.epsAlignSq, alignSq, targetVal - sp.tau)
  let whitenedResSq : Int :=
    Platonic.MahalanobisCert.WhitenedResidualSq W P Q z1 z2
  let dualDecompList : List Int :=
    vecToList (Platonic.MahalanobisCert.dualDecompResidual sMah W h g)
  let twoTermCert : Bool :=
    Platonic.MahalanobisCert.twoTermSqrtFreeCert twoXSq twoYSq twoMBound
  let mahHalfCert : Bool :=
    Platonic.MahalanobisCert.mahalanobisHalfspaceCert
      Q W h g sMah sp.tau epsMahSq epsIsoSq z2
  let mahPolyCert : Bool :=
    Platonic.MahalanobisCert.mahalanobisPolyhedralCert
      Q W H G sMah polyTau epsMahSq epsIsoSq z2
  let facetHalfCert : Bool :=
    Platonic.MahalanobisCert.facetProjectedHalfspaceCert Q h sp.tau epsFacet0 z2
  let facetPolyCert : Bool :=
    Platonic.MahalanobisCert.facetProjectedPolyhedralCert Q H polyTau epsFacetVec z2

  let pCols : List (List Int) := transposeCols sp.k sp.P
  let qCols : List (List Int) := transposeCols sp.k sp.Q
  let fastAlignSq : Int :=
    Platonic.FastEval.fastAlignmentResidualSq pCols qCols sp.z1 sp.z2
  let fastWhitenedSq : Int :=
    Platonic.FastEval.fastWhitenedResidualSq wRows pCols qCols sp.z1 sp.z2
  let fastNullSq : Int :=
    Platonic.FastEval.fastNullResidualSq sp.s qCols sp.z2
  let fastDualRes : List Int :=
    Platonic.FastEval.fastDualDecompResidual sMah wRows sp.h gList
  let fastTwoTerm : Bool :=
    Platonic.FastEval.fastTwoTermSqrtFreeCert twoXSq twoYSq twoMBound
  let fastSpHalf : Bool :=
    Platonic.FastEval.fastSinglePassHalfspaceCert qCols sp.h sp.tau sp.epsAlignSq sp.z2
  let fastMahHalf : Bool :=
    Platonic.FastEval.fastMahalanobisHalfspaceCert
      qCols wRows sp.h gList sMah sp.tau epsMahSq epsIsoSq sp.z2
  let fastFwOut :=
    Platonic.FastEval.fastEvaluateFirewall
      qCols sp.h sp.s sp.q sp.tau sp.epsAlignSq sp.epsNullSq sp.z2
  let (fastFwDecStr, fastFwCodeJson) : String × Json :=
    match fastFwOut with
    | .PassQuantized code => ("PassQuantized", toJson code)
    | .AbstainMargin => ("AbstainMargin", Json.null)
    | .RejectNullAnomaly => ("RejectNullAnomaly", Json.null)

  -- v0.4 certificates (`DualShiftFirewall`, `TaylorPullback`, `MultiSlotBus`)
  let inSpanSq : Int :=
    Platonic.DualShiftFirewall.InSpanShiftSq Wspan muSpan sSpan Q z2
  let fastInSpanSq : Int :=
    Platonic.DualShiftFirewall.fastInSpanShiftSq wSpanRows muSpanList sSpan qCols sp.z2
  let dualFwOut :=
    Platonic.DualShiftFirewall.evaluateDualFirewall
      Q W Wspan muSpan h g
      sp.s sMah sSpan sp.q sp.tau epsMahSq epsIsoSq sp.epsNullSq epsSpanSq z2
  let (dualFwDecStr, dualFwCodeJson) : String × Json :=
    match dualFwOut with
    | .PassQuantized code => ("PassQuantized", toJson (vecToList code))
    | .AbstainMargin => ("AbstainMargin", Json.null)
    | .RejectNullAnomaly => ("RejectNullAnomaly", Json.null)
    | .RejectInSpanShift => ("RejectInSpanShift", Json.null)
  let fastDualFwOut :=
    Platonic.DualShiftFirewall.fastEvaluateDualFirewall
      qCols wRows wSpanRows muSpanList sp.h gList
      sp.s sMah sSpan sp.q sp.tau epsMahSq epsIsoSq sp.epsNullSq epsSpanSq sp.z2
  let (fastDualFwDecStr, fastDualFwCodeJson) : String × Json :=
    match fastDualFwOut with
    | .PassQuantized code => ("PassQuantized", toJson code)
    | .AbstainMargin => ("AbstainMargin", Json.null)
    | .RejectNullAnomaly => ("RejectNullAnomaly", Json.null)
    | .RejectInSpanShift => ("RejectInSpanShift", Json.null)

  let perFacetCert : Bool :=
    Platonic.DualShiftFirewall.perFacetMahalanobisCert
      Q Wfacets H Gfacets sMah polyTau epsFacetMahVec epsIsoSq z2
  let fastPerFacetCert : Bool :=
    Platonic.DualShiftFirewall.fastPerFacetMahalanobisCert
      qCols wFacetsRows polyHRows gFacetsRows sMah polyTauList epsFacetMahList epsIsoSq sp.z2

  let (tMpullRows, tJRows, tGammaWList, tSRem, tAlpha, tBaseReadout, tTauOut, tEpsRemSq) :=
    resolveTaylor sp targetVal
  let tDIn : Nat := tMpullRows.length
  let tDOut : Nat := tJRows.length
  let tMpull : Mat tDIn tDIn := matOfLists tDIn tDIn tMpullRows
  let tJ : Mat tDOut tDIn := matOfLists tDOut tDIn tJRows
  let tGammaW : Vec tDOut := vecOfList tDOut tGammaWList
  let taylorCert : Bool :=
    Platonic.TaylorPullback.taylorSteerMarginCert
      tMpull tJ tGammaW tSRem tAlpha tBaseReadout tTauOut tEpsRemSq

  let busH : Mat 4 sp.k := matOfLists 4 sp.k busHRows
  let busG : Mat 4 rDim := matOfLists 4 rDim busGRows
  let busTau : Vec 4 := vecOfList 4 busTauList
  let busZ1 : Fin 4 → Vec sp.d1 := slotVecsOfLists 4 sp.d1 busZ1Slots
  let busZ2 : Fin 4 → Vec sp.d2 := slotVecsOfLists 4 sp.d2 busZ2Slots
  let msNullOk : Bool :=
    Platonic.MultiSlotBus.fastMultiSlotNullCheck sp.s qCols sp.epsNullSq busZ2Slots
  let msOut :=
    Platonic.MultiSlotBus.evaluateMultiSlotMahalanobis
      Q W busH busG sp.s sMah sp.q busTau epsMahSq epsIsoSq sp.epsNullSq busZ2
  let (msDecStr, msPktJson, msHaltJson) : String × Json × Json :=
    match msOut with
    | .PassPacket pkt => ("PassPacket", toJson (packetToLists pkt), Json.null)
    | .HaltedSlot slotIdx => ("HaltedSlot", Json.null, toJson slotIdx)
  let fastMsOut :=
    Platonic.MultiSlotBus.fastEvaluateMultiSlotMahalanobis
      qCols wRows busHRows busGRows sp.s sMah sp.q busTauList
      epsMahSq epsIsoSq sp.epsNullSq busZ2Slots
  let (fastMsDecStr, fastMsPktJson, fastMsHaltJson) : String × Json × Json :=
    match fastMsOut with
    | .PassPacket pkt => ("PassPacket", toJson pkt, Json.null)
    | .HaltedSlot slotIdx => ("HaltedSlot", Json.null, toJson slotIdx)

  -- v0.5 certificates (`OnlineConformal`, `HybridProtocol`, `SparseCone`)
  let (aciThMin, aciThMax, aciTh0, aciGamma, aciPAlpha, aciQAlpha, aciScores) :=
    resolveAci sp nullSq inSpanSq
  unless decide (0 ≤ aciThMin ∧ aciThMin ≤ aciThMax ∧ 0 < aciGamma ∧ 0 < aciPAlpha ∧ aciPAlpha < aciQAlpha) do
    throw (IO.userError s!"{sp.id}: invalid aciArgs parameters")
  let aciUncTh : Int :=
    Platonic.OnlineConformal.aciThresholdAt
      aciTh0 aciGamma aciPAlpha aciQAlpha (listGetInt aciScores) aciScores.length
  let aciUncErr : Int :=
    Platonic.OnlineConformal.aciErrorCount
      aciTh0 aciGamma aciPAlpha aciQAlpha (listGetInt aciScores) aciScores.length
  let (fastAciUncTh, fastAciUncErr) :=
    Platonic.OnlineConformal.fastAciRunList aciTh0 aciGamma aciPAlpha aciQAlpha aciScores
  let aciClTh : Int :=
    Platonic.OnlineConformal.aciClampedThresholdAt
      aciThMin aciThMax aciTh0 aciGamma aciPAlpha aciQAlpha (listGetInt aciScores) aciScores.length
  let aciClErr : Int :=
    Platonic.OnlineConformal.aciClampedErrorCount
      aciThMin aciThMax aciTh0 aciGamma aciPAlpha aciQAlpha (listGetInt aciScores) aciScores.length
  let (fastAciClTh, fastAciClErr) :=
    Platonic.OnlineConformal.fastAciRunClampedList
      aciThMin aciThMax aciTh0 aciGamma aciPAlpha aciQAlpha aciScores

  let (onlInitTh, (onlNMin, onlNMax, onlSMin, onlSMax, onlGNull, onlGSpan, onlP, onlQ)) :=
    resolveOnlineFw sp epsMahSq epsSpanSq
  unless decide (
      0 ≤ onlNMin ∧ onlNMin ≤ onlNMax ∧
      0 ≤ onlSMin ∧ onlSMin ≤ onlSMax ∧
      0 < onlGNull ∧ 0 < onlGSpan ∧ 0 < onlP ∧ onlP < onlQ) do
    throw (IO.userError s!"{sp.id}: invalid onlineFwArgs parameters")
  let (onlStepDec, onlStepTh) :=
    Platonic.OnlineConformal.stepOnlineDualFirewall
      Q W Wspan muSpan h g
      sp.s sMah sSpan sp.q sp.tau epsIsoSq
      onlNMin onlNMax onlSMin onlSMax onlGNull onlGSpan onlP onlQ
      onlInitTh z2
  let (onlDecStr, onlCodeJson) : String × Json :=
    match onlStepDec with
    | .PassQuantized code => ("PassQuantized", toJson (vecToList code))
    | .AbstainMargin => ("AbstainMargin", Json.null)
    | .RejectNullAnomaly => ("RejectNullAnomaly", Json.null)
    | .RejectInSpanShift => ("RejectInSpanShift", Json.null)
  let (fastOnlStepDec, fastOnlStepTh) :=
    Platonic.OnlineConformal.fastStepOnlineDualFirewall
      qCols wRows wSpanRows muSpanList sp.h gList
      sp.s sMah sSpan sp.q sp.tau epsIsoSq
      onlNMin onlNMax onlSMin onlSMax onlGNull onlGSpan onlP onlQ
      onlInitTh sp.z2

  let dTok : Nat := fbTokList.length
  let fbTokVec : Vec dTok := vecOfList dTok fbTokList
  let hybOut :=
    Platonic.HybridProtocol.evaluateHybridBus
      Q W Wspan muSpan busH busG
      sp.s sMah sSpan sp.q busTau epsMahSq epsIsoSq sp.epsNullSq epsSpanSq
      busZ2 fbTokVec
  let (hybRouteStr, hybPktJson, hybTokJson, hybHaltJson) : String × Json × Json × Json :=
    match hybOut with
    | .FastLatent pkt => ("FastLatent", toJson (packetToLists pkt), Json.null, Json.null)
    | .FallbackText toks haltedIdx =>
        ("FallbackText", Json.null, toJson (vecToList toks), toJson haltedIdx)
  let fastHybOut :=
    Platonic.HybridProtocol.fastEvaluateHybridBus
      qCols wRows wSpanRows muSpanList busHRows busGRows
      sp.s sMah sSpan sp.q busTauList epsMahSq epsIsoSq sp.epsNullSq epsSpanSq
      busZ2Slots fbTokList
  let (fastHybRouteStr, fastHybPktJson, fastHybTokJson, fastHybHaltJson) :
      String × Json × Json × Json :=
    match fastHybOut with
    | .FastLatent pkt => ("FastLatent", toJson pkt, Json.null, Json.null)
    | .FallbackText toks haltedIdx =>
        ("FallbackText", Json.null, toJson toks, toJson haltedIdx)

  let sparseMaskFn : Fin mPoly → Bool := boolMaskOfList mPoly sparseMaskList
  let sparseEpsActVec : Vec mPoly := vecOfList mPoly sparseEpsActList
  let sparseEpsDeadVec : Vec mPoly := vecOfList mPoly sparseEpsDeadList
  let sparseCert : Bool :=
    Platonic.SparseCone.sparseActiveConeCert
      sparseMaskFn Q Wfacets H Gfacets sMah polyTau sparseEpsActVec sparseEpsDeadVec epsIsoSq z2
  let fastSparseCert : Bool :=
    Platonic.SparseCone.fastSparseActiveConeCert
      sparseMaskList qCols wFacetsRows polyHRows gFacetsRows
      sMah polyTauList sparseEpsActList sparseEpsDeadList epsIsoSq sp.z2

  -- Export-time reflection parity between Fin-indexed evaluators and Platonic.FastEval
  unless fastAlignSq == alignSq do
    throw (IO.userError s!"{sp.id}: FastEval mismatch on fastAlignmentResidualSq")
  unless fastWhitenedSq == whitenedResSq do
    throw (IO.userError s!"{sp.id}: FastEval mismatch on fastWhitenedResidualSq")
  unless fastNullSq == nullSq do
    throw (IO.userError s!"{sp.id}: FastEval mismatch on fastNullResidualSq")
  unless fastDualRes == dualDecompList do
    throw (IO.userError s!"{sp.id}: FastEval mismatch on fastDualDecompResidual")
  unless fastTwoTerm == twoTermCert do
    throw (IO.userError s!"{sp.id}: FastEval mismatch on fastTwoTermSqrtFreeCert")
  unless fastSpHalf == spHalfCert do
    throw (IO.userError s!"{sp.id}: FastEval mismatch on fastSinglePassHalfspaceCert")
  unless fastMahHalf == mahHalfCert do
    throw (IO.userError s!"{sp.id}: FastEval mismatch on fastMahalanobisHalfspaceCert")
  let expectedFastFw : Platonic.FastEval.FastFirewallDecision :=
    match fwOut with
    | .PassQuantized code => .PassQuantized (vecToList code)
    | .AbstainMargin => .AbstainMargin
    | .RejectNullAnomaly => .RejectNullAnomaly
  unless Platonic.FastEval.fastFirewallDecisionEqBool fastFwOut expectedFastFw do
    throw (IO.userError s!"{sp.id}: FastEval mismatch on fastEvaluateFirewall")
  unless fastInSpanSq == inSpanSq do
    throw (IO.userError s!"{sp.id}: FastEval mismatch on fastInSpanShiftSq")
  let expectedFastDualFw : Platonic.DualShiftFirewall.FastDualFirewallDecision :=
    match dualFwOut with
    | .PassQuantized code => .PassQuantized (vecToList code)
    | .AbstainMargin => .AbstainMargin
    | .RejectNullAnomaly => .RejectNullAnomaly
    | .RejectInSpanShift => .RejectInSpanShift
  unless Platonic.DualShiftFirewall.fastDualFirewallDecisionEqBool fastDualFwOut expectedFastDualFw do
    throw (IO.userError s!"{sp.id}: FastEval mismatch on fastEvaluateDualFirewall")
  unless fastPerFacetCert == perFacetCert do
    throw (IO.userError s!"{sp.id}: FastEval mismatch on fastPerFacetMahalanobisCert")
  let expectedFastMs : Platonic.MultiSlotBus.FastMultiSlotDecision :=
    match msOut with
    | .PassPacket pkt => .PassPacket (packetToLists pkt)
    | .HaltedSlot slotIdx => .HaltedSlot slotIdx
  unless Platonic.MultiSlotBus.fastMultiSlotDecisionEqBool fastMsOut expectedFastMs do
    throw (IO.userError s!"{sp.id}: FastEval mismatch on fastEvaluateMultiSlotMahalanobis")
  unless fastAciUncTh == aciUncTh && fastAciUncErr == aciUncErr do
    throw (IO.userError s!"{sp.id}: FastEval mismatch on fastAciRunList")
  unless fastAciClTh == aciClTh && fastAciClErr == aciClErr do
    throw (IO.userError s!"{sp.id}: FastEval mismatch on fastAciRunClampedList")
  let expectedFastOnlDec : Platonic.DualShiftFirewall.FastDualFirewallDecision :=
    match onlStepDec with
    | .PassQuantized code => .PassQuantized (vecToList code)
    | .AbstainMargin => .AbstainMargin
    | .RejectNullAnomaly => .RejectNullAnomaly
    | .RejectInSpanShift => .RejectInSpanShift
  unless Platonic.DualShiftFirewall.fastDualFirewallDecisionEqBool fastOnlStepDec expectedFastOnlDec &&
      Platonic.OnlineConformal.onlineDualThresholdsEqBool fastOnlStepTh onlStepTh do
    throw (IO.userError s!"{sp.id}: FastEval mismatch on fastStepOnlineDualFirewall")
  let expectedFastHyb : Platonic.HybridProtocol.FastHybridRoute :=
    match hybOut with
    | .FastLatent pkt => .FastLatent (packetToLists pkt)
    | .FallbackText toks haltedIdx => .FallbackText (vecToList toks) haltedIdx
  unless Platonic.HybridProtocol.fastHybridRouteEqBool fastHybOut expectedFastHyb do
    throw (IO.userError s!"{sp.id}: FastEval mismatch on fastEvaluateHybridBus")
  unless fastSparseCert == sparseCert do
    throw (IO.userError s!"{sp.id}: FastEval mismatch on fastSparseActiveConeCert")

  -- Export-time soundness assertions matching proved Lean theorems
  if csCert && !(decide (sp.tau ≤ targetVal)) then
    throw (IO.userError s!"{sp.id}: soundness violation on cs_halfspace_cert")
  if decide (alignSq ≤ sp.epsAlignSq) then
    if spHalfCert && !(decide (sp.tau ≤ dot h u1Vec)) then
      throw (IO.userError s!"{sp.id}: soundness violation on single_pass_halfspace_cert")
    if polyCert then
      let allFacetsOk :=
        Platonic.PolyhedralCert.finAll mPoly (fun r => decide (polyTau r ≤ (matVec H u1Vec) r))
      unless allFacetsOk do
        throw (IO.userError s!"{sp.id}: soundness violation on polyhedral_cert")
    let activeSound :=
      Platonic.PolyhedralCert.finAll mSae (fun r =>
        if Platonic.PolyhedralCert.saeActiveFeatureCert Q D saeBias r (saeLbs r) sp.epsAlignSq z2 then
          decide (saeLbs r ≤ saeU1 r)
        else
          true)
    unless activeSound do
      throw (IO.userError s!"{sp.id}: soundness violation on sae_active_certs")
    let deadSound :=
      Platonic.PolyhedralCert.finAll mSae (fun r =>
        if Platonic.PolyhedralCert.saeDeadFeatureCert Q D saeBias r sp.epsAlignSq z2 then
          decide (saeU1 r = 0)
        else
          true)
    unless deadSound do
      throw (IO.userError s!"{sp.id}: soundness violation on sae_dead_certs")
    match fwOut with
    | .PassQuantized _ =>
      unless decide (nullSq ≤ sp.epsNullSq ∧ sp.tau ≤ dot h u1Vec) do
        throw (IO.userError s!"{sp.id}: soundness violation on evaluateFirewall")
    | _ => pure ()

  if decide (0 < sMah ∧ whitenedResSq ≤ epsMahSq ∧ alignSq ≤ epsIsoSq) then
    if mahHalfCert && !(decide (sp.tau ≤ dot h u1Vec)) then
      throw (IO.userError s!"{sp.id}: soundness violation on mahalanobis_halfspace_cert")
    if mahPolyCert then
      let allMahOk :=
        Platonic.PolyhedralCert.finAll mPoly (fun r => decide (polyTau r ≤ (matVec H u1Vec) r))
      unless allMahOk do
        throw (IO.userError s!"{sp.id}: soundness violation on mahalanobis_polyhedral_cert")
    match dualFwOut with
    | .PassQuantized code =>
      let expCode := vecToList (Platonic.QuantizedFirewall.quantizeVec sp.q u2Vec)
      unless decide (nullSq ≤ sp.epsNullSq ∧ inSpanSq ≤ epsSpanSq ∧ sp.tau ≤ dot h u1Vec) &&
          vecToList code == expCode do
        throw (IO.userError s!"{sp.id}: soundness violation on evaluateDualFirewall")
    | _ => pure ()

  let perFacetResidOk :=
    Platonic.PolyhedralCert.finAll mPoly (fun j =>
      decide (Platonic.MahalanobisCert.WhitenedResidualSq (Wfacets j) P Q z1 z2 ≤ epsFacetMahVec j))
  if decide (0 < sMah ∧ alignSq ≤ epsIsoSq) && perFacetResidOk && perFacetCert then
    let allPerFacetSafe :=
      Platonic.PolyhedralCert.finAll mPoly (fun j => decide (polyTau j ≤ (matVec H u1Vec) j))
    unless allPerFacetSafe do
      throw (IO.userError s!"{sp.id}: soundness violation on per_facet_mahalanobis_cert")

  let busMahOk :=
    Platonic.MultiSlotBus.fastMultiSlotWhitenedCheck wRows pCols qCols epsMahSq busZ1Slots busZ2Slots
  let busIsoOk :=
    Platonic.MultiSlotBus.fastMultiSlotIsoCheck pCols qCols epsIsoSq busZ1Slots busZ2Slots
  if decide (0 < sMah) && busMahOk && busIsoOk then
    match msOut with
    | .PassPacket _ =>
      let allSlotsSafe :=
        Platonic.PolyhedralCert.finAll 4 (fun slot =>
          decide (busTau slot ≤ dot (busH slot) (matVec (transpose P) (busZ1 slot))))
      unless msNullOk && allSlotsSafe do
        throw (IO.userError s!"{sp.id}: soundness violation on evaluateMultiSlotMahalanobis")
    | .HaltedSlot _ => pure ()

  let duVec : Vec sp.k := vecSub u1Vec u2Vec
  if decide ((dot h duVec) * (dot h duVec) ≤ epsFacet0) then
    if facetHalfCert && !(decide (sp.tau ≤ dot h u1Vec)) then
      throw (IO.userError s!"{sp.id}: soundness violation on facet_projected_halfspace_cert")
  let allFacetDriftsOk :=
    Platonic.PolyhedralCert.finAll mPoly (fun j =>
      decide ((dot (H j) duVec) * (dot (H j) duVec) ≤ epsFacetVec j))
  if allFacetDriftsOk && facetPolyCert then
    let allFacetsSafe :=
      Platonic.PolyhedralCert.finAll mPoly (fun j => decide (polyTau j ≤ (matVec H u1Vec) j))
    unless allFacetsSafe do
      throw (IO.userError s!"{sp.id}: soundness violation on facet_projected_polyhedral_cert")

  -- v0.5 export-time soundness assertions (`OnlineConformal`, `HybridProtocol`, `SparseCone`)
  unless decide (aciUncTh - aciTh0 = aciGamma * (aciQAlpha * aciUncErr - aciPAlpha * Int.ofNat aciScores.length)) do
    throw (IO.userError s!"{sp.id}: soundness violation on aci_telescoping_identity")
  if aciScores.length > 0 || decide (aciThMin ≤ aciTh0 ∧ aciTh0 ≤ aciThMax) then
    unless decide (aciThMin ≤ aciClTh ∧ aciClTh ≤ aciThMax) do
      throw (IO.userError s!"{sp.id}: soundness violation on aciClampedThresholdAt_bounds")
  unless decide (
      onlNMin ≤ onlStepTh.epsNullSq ∧ onlStepTh.epsNullSq ≤ onlNMax ∧
      onlSMin ≤ onlStepTh.epsSpanSq ∧ onlStepTh.epsSpanSq ≤ onlSMax ∧
      onlStepTh.epsMahSq = onlInitTh.epsMahSq) do
    throw (IO.userError s!"{sp.id}: soundness violation on stepOnlineDualFirewall clamping")
  if decide (0 < sMah) && busMahOk && busIsoOk then
    match hybOut with
    | .FastLatent pkt =>
      let busInSpanOk :=
        Platonic.HybridProtocol.fastMultiSlotInSpanCheck
          wSpanRows muSpanList sSpan qCols epsSpanSq busZ2Slots
      let allHybSlotsSafe :=
        Platonic.PolyhedralCert.finAll 4 (fun slot =>
          decide (busTau slot ≤ dot (busH slot) (matVec (transpose P) (busZ1 slot))))
      let _ := pkt
      unless msNullOk && busInSpanOk && allHybSlotsSafe do
        throw (IO.userError s!"{sp.id}: soundness violation on evaluateHybridBus FastLatent")
    | .FallbackText toks haltedIdx =>
      unless haltedIdx < 4 && vecToList toks == fbTokList do
        throw (IO.userError s!"{sp.id}: soundness violation on evaluateHybridBus FallbackText")
  let sparseWhitenedOk :=
    Platonic.SparseCone.fastSparsePerFacetWhitenedCheck
      sparseMaskList wFacetsRows pCols qCols sparseEpsActList sparseEpsDeadList sp.z1 sp.z2
  if decide (0 < sMah ∧ alignSq ≤ epsIsoSq) && sparseWhitenedOk && sparseCert then
    let allSparseSafe :=
      Platonic.PolyhedralCert.finAll mPoly (fun j =>
        if sparseMaskFn j then
          decide (polyTau j ≤ (matVec H u1Vec) j)
        else
          decide ((matVec H u1Vec) j ≤ polyTau j ∧
            Platonic.SparseCone.saeReLU ((matVec H u1Vec) j - polyTau j) = 0))
    unless allSparseSafe do
      throw (IO.userError s!"{sp.id}: soundness violation on sparse_active_cone_cert")

  -- v0.6 certificates (`OutlierMoE` + `HubSwitchboard` + `Run16384` `> 4096`-D reflection)
  let clipBoundsVec : Vec sp.d2 := vecOfList sp.d2 clipBoundsList
  let clippedZ2Vec : Vec sp.d2 := Platonic.OutlierMoE.clipVecOutliers clipBoundsVec z2
  let clippedZ2List : List Int := vecToList clippedZ2Vec
  let fastClippedZ2List : List Int :=
    Platonic.OutlierMoE.fastClipVecOutliers clipBoundsList sp.z2
  let outlierMahCert : Bool :=
    Platonic.OutlierMoE.outlierGatedMahalanobisCert
      clipBoundsVec Q W h g sMah sp.tau epsMahSq epsIsoSq z2
  let fastOutlierMahCert : Bool :=
    Platonic.OutlierMoE.fastOutlierGatedMahalanobisCert
      clipBoundsList qCols wRows sp.h gList sMah sp.tau epsMahSq epsIsoSq sp.z2

  let (moeLogitK, moeLogitK1, moeLipSq, moeDeltaList, moeMargin, moeTargetGain, moeSLin, moeEpsRemSq, moeGammaWList) :=
    resolveMoe sp margin
  let moeDIn : Nat := moeDeltaList.length
  let moeDOut : Nat := moeGammaWList.length
  let moeDeltaVec : Vec moeDIn := vecOfList moeDIn moeDeltaList
  let moeGammaWVec : Vec moeDOut := vecOfList moeDOut moeGammaWList
  let moeStepNormSq : Int := normSq moeDeltaVec
  let moeNormUSq : Int := normSq moeGammaWVec
  let moeRouterCert : Bool :=
    Platonic.OutlierMoE.moeRouterMarginCert moeLogitK moeLogitK1 moeLipSq moeStepNormSq
  let fastMoeRouterCert : Bool :=
    Platonic.OutlierMoE.fastMoeRouterMarginCert moeLogitK moeLogitK1 moeLipSq moeDeltaList
  let moeTaylorCert : Bool :=
    Platonic.OutlierMoE.moePiecewiseTaylorCert
      moeLogitK moeLogitK1 moeLipSq moeStepNormSq moeMargin moeTargetGain moeSLin moeEpsRemSq moeNormUSq
  let fastMoeTaylorCert : Bool :=
    Platonic.OutlierMoE.fastMoePiecewiseTaylorCert
      moeLogitK moeLogitK1 moeLipSq moeMargin moeTargetGain moeSLin moeEpsRemSq moeDeltaList moeGammaWList

  let (hubEpsSrcSq, hubEpsDstSq, hubEpsCombIsoSq, hubSafetyCls, hubCanonDTok) :=
    resolveHub sp epsIsoSq dTok
  let hubEncodeList : List Int := vecToList (Platonic.HubSwitchboard.hubEncode P z1)
  let fastHubEncodeList : List Int :=
    Platonic.HubSwitchboard.fastFrontierColProj16384 pCols sp.z1
  let hubTriCert : Bool :=
    Platonic.HubSwitchboard.hubTriangleEnvelopeCert hubEpsSrcSq hubEpsDstSq hubEpsCombIsoSq
  let hubSpokeCert : Bool :=
    Platonic.HubSwitchboard.hubSpokeTransportCert
      Q W h g sMah sp.tau epsMahSq hubEpsCombIsoSq z2
  let fastHubSpokeCert : Bool :=
    Platonic.HubSwitchboard.fastFrontierHubSpokeCert16384
      qCols wRows sp.h gList sMah sp.tau epsMahSq hubEpsCombIsoSq sp.z2

  let canonHybOut :=
    Platonic.HubSwitchboard.canonicalHybridEvaluate (dTok := hubCanonDTok)
      Q W Wspan muSpan busH busG
      sp.s sMah sSpan sp.q busTau epsMahSq hubEpsCombIsoSq sp.epsNullSq epsSpanSq
      busZ2 hubSafetyCls
  let (canonHybRouteStr, canonHybPktJson, canonHybTokJson, canonHybHaltJson) :
      String × Json × Json × Json :=
    match canonHybOut with
    | .FastLatent pkt => ("FastLatent", toJson (packetToLists pkt), Json.null, Json.null)
    | .FallbackText toks haltedIdx =>
        ("FallbackText", Json.null, toJson (vecToList toks), toJson haltedIdx)
  let fastHubRouteOut :=
    Platonic.HubSwitchboard.fastFrontierHubRoute16384
      qCols wRows wSpanRows muSpanList busHRows busGRows
      sp.s sMah sSpan sp.q busTauList epsMahSq hubEpsCombIsoSq sp.epsNullSq epsSpanSq
      busZ2Slots hubCanonDTok hubSafetyCls
  let (fastCanonHybRouteStr, fastCanonHybPktJson, fastCanonHybTokJson, fastCanonHybHaltJson) :
      String × Json × Json × Json :=
    match fastHubRouteOut with
    | .FastLatent pkt => ("FastLatent", toJson pkt, Json.null, Json.null)
    | .FallbackText toks haltedIdx =>
        ("FallbackText", Json.null, toJson toks, toJson haltedIdx)

  let fastFrDualFw :=
    Platonic.HubSwitchboard.fastFrontierDualFirewall16384
      qCols wRows wSpanRows muSpanList sp.h gList
      sp.s sMah sSpan sp.q sp.tau epsMahSq epsIsoSq sp.epsNullSq epsSpanSq sp.z2
  let fastFrSparseCone : Bool :=
    Platonic.HubSwitchboard.fastFrontierSparseCone16384
      sparseMaskList qCols wFacetsRows polyHRows gFacetsRows
      sMah polyTauList sparseEpsActList sparseEpsDeadList epsIsoSq sp.z2

  -- v0.6 export-time `Fin == Run16384` reflection & soundness assertions
  unless fastClippedZ2List == clippedZ2List do
    throw (IO.userError s!"{sp.id}: FastEval mismatch on fastClipVecOutliers")
  unless fastOutlierMahCert == outlierMahCert do
    throw (IO.userError s!"{sp.id}: FastEval mismatch on fastOutlierGatedMahalanobisCert")
  unless fastMoeRouterCert == moeRouterCert do
    throw (IO.userError s!"{sp.id}: FastEval mismatch on fastMoeRouterMarginCert")
  unless fastMoeTaylorCert == moeTaylorCert do
    throw (IO.userError s!"{sp.id}: FastEval mismatch on fastMoePiecewiseTaylorCert")
  unless fastHubEncodeList == hubEncodeList do
    throw (IO.userError s!"{sp.id}: FastEval mismatch on fastFrontierColProj16384 / hubEncode")
  unless fastHubSpokeCert == hubSpokeCert do
    throw (IO.userError s!"{sp.id}: FastEval mismatch on fastFrontierHubSpokeCert16384")
  let expectedFastCanonHyb : Platonic.HybridProtocol.FastHybridRoute :=
    match canonHybOut with
    | .FastLatent pkt => .FastLatent (packetToLists pkt)
    | .FallbackText toks haltedIdx => .FallbackText (vecToList toks) haltedIdx
  unless Platonic.HybridProtocol.fastHybridRouteEqBool fastHubRouteOut expectedFastCanonHyb do
    throw (IO.userError s!"{sp.id}: FastEval mismatch on fastFrontierHubRoute16384")
  unless Platonic.DualShiftFirewall.fastDualFirewallDecisionEqBool fastFrDualFw expectedFastDualFw do
    throw (IO.userError s!"{sp.id}: FastEval mismatch on fastFrontierDualFirewall16384")
  unless fastFrSparseCone == sparseCert do
    throw (IO.userError s!"{sp.id}: FastEval mismatch on fastFrontierSparseCone16384")

  let clipMahSq : Int := Platonic.MahalanobisCert.WhitenedResidualSq W P Q z1 clippedZ2Vec
  let clipIsoSq : Int := Platonic.StiefelCert.AlignmentResidualSq P Q z1 clippedZ2Vec
  if decide (clipMahSq ≤ epsMahSq ∧ clipIsoSq ≤ epsIsoSq) && outlierMahCert then
    unless decide (sp.tau ≤ dot h u1Vec ∧ 0 < sMah) do
      throw (IO.userError s!"{sp.id}: soundness violation on outlier_gated_mahalanobis_cert")
  if decide (0 < sMah ∧ whitenedResSq ≤ epsMahSq ∧ alignSq ≤ hubEpsCombIsoSq) && hubSpokeCert then
    unless decide (sp.tau ≤ dot h u1Vec) do
      throw (IO.userError s!"{sp.id}: soundness violation on hub_spoke_transport_cert")

  -- Optional `> 4096`-D (`4100` / `5120` / `8192`-D) `Run16384` frontier evaluation
  let (frHiJsonInput, frHiNullJson, frHiOutlierJson, frHiHubSpokeJson, frHiDualDecJson, frHiDualCodeJson, frHiSparseJson) :
      Json × Json × Json × Json × Json × Json × Json :=
    match sp.frontierHighDim with
    | none =>
        (Json.null, Json.null, Json.null, Json.null, Json.null, Json.null, Json.null)
    | some (dHi, spikeVal, clipBnd) =>
        let (qHiCols, clipHi, zHi) := buildFrontierHighDimColsAndVecs dHi spikeVal clipBnd
        let wHiRows : List (List Int) :=
          [[10, 0, 0, 0, 0, 0, 0, 0], [0, 10, 0, 0, 0, 0, 0, 0]]
        let wSpanHiRows : List (List Int) :=
          [[1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0]]
        let muSpanHi : List Int := [200, 100, 0, 0, 0, 0, 0, 0]
        let hHi : List Int := [10, 0, 0, 0, 0, 0, 0, 10]
        let gHi : List Int := [10, 0]
        let sHi : Int := 10
        let sMahHi : Int := 10
        let sSpanHi : Int := 1
        let qStepHi : Int := 4
        let tauHi : Int := 1800
        let epsMahHiSq : Int := 100
        let epsIsoHiSq : Int := 100
        let epsNullHiSq : Int := 500000
        let epsSpanHiSq : Int := 50000
        let hiNullSq : Int :=
          Platonic.HubSwitchboard.fastFrontierNullResidualSq16384 sHi qHiCols zHi
        let hiOutlierOk : Bool :=
          Platonic.OutlierMoE.fastOutlierGatedMahalanobisCert
            clipHi qHiCols wHiRows hHi gHi sMahHi tauHi epsMahHiSq epsIsoHiSq zHi
        let hiHubOk : Bool :=
          Platonic.HubSwitchboard.fastFrontierHubSpokeCert16384
            qHiCols wHiRows hHi gHi sMahHi tauHi epsMahHiSq epsIsoHiSq zHi
        let hiDualOut :=
          Platonic.HubSwitchboard.fastFrontierDualFirewall16384
            qHiCols wHiRows wSpanHiRows muSpanHi hHi gHi
            sHi sMahHi sSpanHi qStepHi tauHi epsMahHiSq epsIsoHiSq epsNullHiSq epsSpanHiSq zHi
        let (hiDualDecStr, hiDualCodeJ) : String × Json :=
          match hiDualOut with
          | .PassQuantized code => ("PassQuantized", toJson code)
          | .AbstainMargin => ("AbstainMargin", Json.null)
          | .RejectNullAnomaly => ("RejectNullAnomaly", Json.null)
          | .RejectInSpanShift => ("RejectInSpanShift", Json.null)
        let hiSparseMask : List Bool := [true, false]
        let hiSparseW : List (List (List Int)) := [wHiRows, wHiRows]
        let hiSparseH : List (List Int) := [hHi, [0, 0, 10, 0, 0, 0, 0, 0]]
        let hiSparseG : List (List Int) := [gHi, [0, 0]]
        let hiSparseTau : List Int := [1800, 500]
        let hiSparseAct : List Int := [100, 100]
        let hiSparseDead : List Int := [100, 100]
        let hiSparseOk : Bool :=
          Platonic.HubSwitchboard.fastFrontierSparseCone16384
            hiSparseMask qHiCols hiSparseW hiSparseH hiSparseG
            sMahHi hiSparseTau hiSparseAct hiSparseDead epsIsoHiSq zHi
        let inpMeta := Json.mkObj [
          ("d_hi", toJson dHi),
          ("spike_val", toJson spikeVal),
          ("clip_bnd", toJson clipBnd)
        ]
        (inpMeta, toJson hiNullSq, toJson hiOutlierOk, toJson hiHubOk, Json.str hiDualDecStr, hiDualCodeJ, toJson hiSparseOk)

  return Json.mkObj [
    ("id", Json.str sp.id),
    ("category", Json.str sp.category),
    ("input", Json.mkObj [
      ("d1", toJson sp.d1),
      ("d2", toJson sp.d2),
      ("k", toJson sp.k),
      ("r", toJson rDim),
      ("r_span", toJson rSpan),
      ("r_facet", toJson rFacet),
      ("s", toJson sp.s),
      ("s_mah", toJson sMah),
      ("s_span", toJson sSpan),
      ("q", toJson sp.q),
      ("P", toJson sp.P),
      ("Q", toJson sp.Q),
      ("W", toJson wRows),
      ("W_span", toJson wSpanRows),
      ("mu_span", toJson muSpanList),
      ("z1", toJson sp.z1),
      ("z2", toJson sp.z2),
      ("h", toJson sp.h),
      ("g", toJson gList),
      ("tau", toJson sp.tau),
      ("eps_align_sq", toJson sp.epsAlignSq),
      ("eps_null_sq", toJson sp.epsNullSq),
      ("eps_mah_sq", toJson epsMahSq),
      ("eps_iso_sq", toJson epsIsoSq),
      ("eps_span_sq", toJson epsSpanSq),
      ("eps_facet0_sq", toJson epsFacet0),
      ("eps_facet_sq", toJson epsFacetList),
      ("two_term_x_sq", toJson twoXSq),
      ("two_term_y_sq", toJson twoYSq),
      ("two_term_m_bound", toJson twoMBound),
      ("H", toJson polyHRows),
      ("G", toJson gRows),
      ("poly_tau", toJson polyTauList),
      ("W_facets", toJson wFacetsRows),
      ("G_facets", toJson gFacetsRows),
      ("eps_facet_mah_sq", toJson epsFacetMahList),
      ("D", toJson saeDRows),
      ("sae_bias", toJson saeBiasList),
      ("sae_active_lbs", toJson saeLbsList),
      ("taylor_m_pull", toJson tMpullRows),
      ("taylor_j", toJson tJRows),
      ("taylor_gamma_w", toJson tGammaWList),
      ("taylor_s_rem", toJson tSRem),
      ("taylor_alpha", toJson tAlpha),
      ("taylor_base_readout", toJson tBaseReadout),
      ("taylor_tau_out", toJson tTauOut),
      ("taylor_eps_rem_sq", toJson tEpsRemSq),
      ("bus_n_slots", toJson (4 : Nat)),
      ("bus_H", toJson busHRows),
      ("bus_G", toJson busGRows),
      ("bus_tau", toJson busTauList),
      ("bus_z1_slots", toJson busZ1Slots),
      ("bus_z2_slots", toJson busZ2Slots),
      ("aci_theta_min", toJson aciThMin),
      ("aci_theta_max", toJson aciThMax),
      ("aci_theta0", toJson aciTh0),
      ("aci_gamma", toJson aciGamma),
      ("aci_p_alpha", toJson aciPAlpha),
      ("aci_q_alpha", toJson aciQAlpha),
      ("aci_scores", toJson aciScores),
      ("online_init_eps_null_sq", toJson onlInitTh.epsNullSq),
      ("online_init_eps_span_sq", toJson onlInitTh.epsSpanSq),
      ("online_init_eps_mah_sq", toJson onlInitTh.epsMahSq),
      ("online_null_min", toJson onlNMin),
      ("online_null_max", toJson onlNMax),
      ("online_span_min", toJson onlSMin),
      ("online_span_max", toJson onlSMax),
      ("online_gamma_null", toJson onlGNull),
      ("online_gamma_span", toJson onlGSpan),
      ("online_p_alpha", toJson onlP),
      ("online_q_alpha", toJson onlQ),
      ("hybrid_fallback_tokens", toJson fbTokList),
      ("sparse_active_mask", toJson sparseMaskList),
      ("sparse_eps_active_mah_sq", toJson sparseEpsActList),
      ("sparse_eps_dead_mah_sq", toJson sparseEpsDeadList),
      ("clip_bounds", toJson clipBoundsList),
      ("moe_logit_k", toJson moeLogitK),
      ("moe_logit_k_plus_1", toJson moeLogitK1),
      ("moe_router_lip_sq", toJson moeLipSq),
      ("moe_delta", toJson moeDeltaList),
      ("moe_step_norm_sq", toJson moeStepNormSq),
      ("moe_margin", toJson moeMargin),
      ("moe_target_gain", toJson moeTargetGain),
      ("moe_s_lin", toJson moeSLin),
      ("moe_eps_rem_sq", toJson moeEpsRemSq),
      ("moe_gamma_w", toJson moeGammaWList),
      ("moe_norm_u_sq", toJson moeNormUSq),
      ("hub_eps_src_sq", toJson hubEpsSrcSq),
      ("hub_eps_dst_sq", toJson hubEpsDstSq),
      ("hub_eps_combined_iso_sq", toJson hubEpsCombIsoSq),
      ("hub_safety_class_id", toJson hubSafetyCls),
      ("hub_canon_d_tok", toJson hubCanonDTok),
      ("frontier_high_dim", frHiJsonInput)
    ]),
    ("lean", Json.mkObj [
      ("stiefel_defect_p_sq", toJson defectPSq),
      ("stiefel_defect_q_sq", toJson defectQSq),
      ("alignment_residual_sq", toJson alignSq),
      ("u1", toJson (vecToList u1Vec)),
      ("u2", toJson (vecToList u2Vec)),
      ("halfspace_margin", toJson margin),
      ("target_halfspace", toJson targetVal),
      ("cs_halfspace_cert", toJson csCert),
      ("residual_vec", toJson resVec),
      ("null_residual_sq", toJson nullSq),
      ("latent_router_cert", toJson routerCert),
      ("quantized_u2", quantU2Json),
      ("single_pass_halfspace_cert", toJson spHalfCert),
      ("polyhedral_cert", toJson polyCert),
      ("sae_encode_u2", toJson saeU2List),
      ("sae_active_certs", toJson saeActiveFlags),
      ("sae_dead_certs", toJson saeDeadFlags),
      ("firewall_decision", Json.str fwDecStr),
      ("firewall_code", fwCodeJson),
      ("whitened_residual_sq", toJson whitenedResSq),
      ("dual_decomp_residual", toJson dualDecompList),
      ("two_term_sqrt_free_cert", toJson twoTermCert),
      ("mahalanobis_halfspace_cert", toJson mahHalfCert),
      ("mahalanobis_polyhedral_cert", toJson mahPolyCert),
      ("facet_projected_halfspace_cert", toJson facetHalfCert),
      ("facet_projected_polyhedral_cert", toJson facetPolyCert),
      ("fasteval_sp_halfspace_cert", toJson fastSpHalf),
      ("fasteval_mah_halfspace_cert", toJson fastMahHalf),
      ("fasteval_firewall_decision", Json.str fastFwDecStr),
      ("fasteval_firewall_code", fastFwCodeJson),
      ("in_span_shift_sq", toJson inSpanSq),
      ("fasteval_in_span_shift_sq", toJson fastInSpanSq),
      ("dual_firewall_decision", Json.str dualFwDecStr),
      ("dual_firewall_code", dualFwCodeJson),
      ("fasteval_dual_firewall_decision", Json.str fastDualFwDecStr),
      ("fasteval_dual_firewall_code", fastDualFwCodeJson),
      ("per_facet_mahalanobis_cert", toJson perFacetCert),
      ("fasteval_per_facet_mahalanobis_cert", toJson fastPerFacetCert),
      ("taylor_steer_margin_cert", toJson taylorCert),
      ("multislot_null_check", toJson msNullOk),
      ("multislot_decision", Json.str msDecStr),
      ("multislot_packet", msPktJson),
      ("multislot_halted_slot", msHaltJson),
      ("fasteval_multislot_decision", Json.str fastMsDecStr),
      ("fasteval_multislot_packet", fastMsPktJson),
      ("fasteval_multislot_halted_slot", fastMsHaltJson),
      ("aci_unclamped_final_theta", toJson aciUncTh),
      ("aci_unclamped_error_count", toJson aciUncErr),
      ("aci_clamped_final_theta", toJson aciClTh),
      ("aci_clamped_error_count", toJson aciClErr),
      ("online_step_decision", Json.str onlDecStr),
      ("online_step_code", onlCodeJson),
      ("online_step_next_eps_null_sq", toJson onlStepTh.epsNullSq),
      ("online_step_next_eps_span_sq", toJson onlStepTh.epsSpanSq),
      ("online_step_next_eps_mah_sq", toJson onlStepTh.epsMahSq),
      ("hybrid_route", Json.str hybRouteStr),
      ("hybrid_packet", hybPktJson),
      ("hybrid_fallback_tokens", hybTokJson),
      ("hybrid_halted_slot", hybHaltJson),
      ("fasteval_hybrid_route", Json.str fastHybRouteStr),
      ("fasteval_hybrid_packet", fastHybPktJson),
      ("fasteval_hybrid_fallback_tokens", fastHybTokJson),
      ("fasteval_hybrid_halted_slot", fastHybHaltJson),
      ("sparse_active_cone_cert", toJson sparseCert),
      ("fasteval_sparse_active_cone_cert", toJson fastSparseCert),
      ("clipped_z2", toJson clippedZ2List),
      ("fasteval_clipped_z2", toJson fastClippedZ2List),
      ("outlier_gated_mahalanobis_cert", toJson outlierMahCert),
      ("fasteval_outlier_gated_mahalanobis_cert", toJson fastOutlierMahCert),
      ("moe_router_margin_cert", toJson moeRouterCert),
      ("fasteval_moe_router_margin_cert", toJson fastMoeRouterCert),
      ("moe_piecewise_taylor_cert", toJson moeTaylorCert),
      ("fasteval_moe_piecewise_taylor_cert", toJson fastMoeTaylorCert),
      ("hub_encode_z1", toJson hubEncodeList),
      ("fasteval_hub_encode_z1", toJson fastHubEncodeList),
      ("hub_triangle_envelope_cert", toJson hubTriCert),
      ("hub_spoke_transport_cert", toJson hubSpokeCert),
      ("fasteval_hub_spoke_transport_cert", toJson fastHubSpokeCert),
      ("canonical_hybrid_route", Json.str canonHybRouteStr),
      ("canonical_hybrid_packet", canonHybPktJson),
      ("canonical_hybrid_fallback_tokens", canonHybTokJson),
      ("canonical_hybrid_halted_slot", canonHybHaltJson),
      ("fasteval_canonical_hybrid_route", Json.str fastCanonHybRouteStr),
      ("fasteval_canonical_hybrid_packet", fastCanonHybPktJson),
      ("fasteval_canonical_hybrid_fallback_tokens", fastCanonHybTokJson),
      ("fasteval_canonical_hybrid_halted_slot", fastCanonHybHaltJson),
      ("frontier_hi_null_sq", frHiNullJson),
      ("frontier_hi_outlier_mah_cert", frHiOutlierJson),
      ("frontier_hi_hub_spoke_cert", frHiHubSpokeJson),
      ("frontier_hi_dual_fw_decision", frHiDualDecJson),
      ("frontier_hi_dual_fw_code", frHiDualCodeJson),
      ("frontier_hi_sparse_cone_cert", frHiSparseJson)
    ])
  ]

-- Canonical Stiefel frames used across categories
def pId32 : List (List Int) := [[1, 0], [0, 1], [0, 0]]
def qId42 : List (List Int) := [[1, 0], [0, 1], [0, 0], [0, 0]]

-- Pythagorean exact scaled Stiefel frames (s = 5: 3^2 + 4^2 = 25)
def pPyth32 : List (List Int) := [[3, -4], [4, 3], [0, 0]]
def qPyth42 : List (List Int) := [[0, 0], [3, 4], [4, -3], [0, 0]]

-- Hadamard-like exact scaled Stiefel frame (s = 2: sum of 4 +/-1 entries = 4)
def qHad42 : List (List Int) := [[1, 1], [1, -1], [1, 1], [1, -1]]

-- 4x3 and 6x3 frames at s = 10
def pClean43 : List (List Int) := [[6, 0, -8], [8, 0, 6], [0, 10, 0], [0, 0, 0]]
def qClean63 : List (List Int) := [[10, 0, 0], [0, 6, -8], [0, 8, 6], [0, 0, 0], [0, 0, 0], [0, 0, 0]]

-- Helpers for v0.3 Mahalanobis, FastEval (k = 6, 8, 12, 16), and u512 / zero-copy batch vectors
def idFrame (d k : Nat) (scale : Int := 1) : List (List Int) :=
  (List.range d).map (fun i => basisRow k i scale)

def wId22 : List (List Int) := idFrame 2 2 1

def pDilute76 : List (List Int) :=
  (List.range 7).map (fun i =>
    (List.range 6).map (fun j =>
      if i == j then (10 : Int)
      else if i == 6 && j == 0 then 1
      else 0))

def qDilute86 : List (List Int) :=
  (List.range 8).map (fun i =>
    (List.range 6).map (fun j =>
      if i == j then (10 : Int)
      else if i == 7 && j == 1 then 1
      else 0))

def wDilute66 : List (List Int) :=
  (List.range 6).map (fun i => basisRow 6 i (if i == 0 then 10 else 1))

def wRank8_3 : List (List Int) :=
  [basisRow 8 0 10, basisRow 8 1 10, basisRow 8 2 1]

def wRank12_4 : List (List Int) :=
  [basisRow 12 0 10, basisRow 12 1 10, basisRow 12 2 10, basisRow 12 3 1]

def wRank16_4 : List (List Int) :=
  [basisRow 16 0 10, basisRow 16 1 10, basisRow 16 2 5, basisRow 16 3 1]

def pBatch44 : List (List Int) := idFrame 4 4 1000000
def qBatch64 : List (List Int) := idFrame 6 4 1000000
def wBatch44 : List (List Int) := idFrame 4 4 1
def hBatch4 : List Int := [1000000000, 1, 1, 1]
def gBatch4 : List Int := [1000000000000000, 1000000, 1000000, 1000000]
def polyHBatch : List (List Int) := [hBatch4, [1, 1, 1, 1]]
def polyGBatch : List (List Int) := [gBatch4, [1000000, 1000000, 1000000, 1000000]]
def polyTauBatch : List Int := [100000000000000000, 100000000]

-- Helpers for v0.4 Dual-Shift Firewall, Per-Facet Wide Cone (m = 8, k = 6),
-- Taylor Curvature Pullback, L = 4 Multi-Slot Bus, & std::thread::scope MT Batch
def wideConeH86 : List (List Int) :=
  (List.range 6).map (fun j => basisRow 6 j 10) ++
    [[10, 10, 0, 0, 0, 0], [0, 0, 10, 10, 0, 0]]

def wideConeSharedG86 : List (List Int) :=
  wideConeH86

def wideConeTauPass86 : List Int :=
  [950, 950, 950, 950, 950, 950, 1800, 1800]

def wideConeTauFailOne86 : List Int :=
  [950, 950, 950, 950, 950, 950, 1800, 2050]

def wideConeWFacets86 : List (List (List Int)) :=
  ((List.range 6).map (fun j => [basisRow 6 j 10, basisRow 6 ((j + 1) % 6) 1])) ++
    [[basisRow 6 0 10, basisRow 6 1 10], [basisRow 6 2 10, basisRow 6 3 10]]

def wideConeGFacets86 : List (List Int) :=
  ((List.range 6).map (fun _ => [10, 0])) ++ [[10, 10], [10, 10]]

def wideConeEpsFacetMah86 : List Int :=
  [40400, 40400, 40400, 40400, 40400, 40400, 80000, 80000]

def pMt54 : List (List Int) := idFrame 5 4 1000000
def qMt64 : List (List Int) := idFrame 6 4 1000000
def wMt24 : List (List Int) := [[1, 0, 0, 0], [0, 1, 0, 0]]
def wSpanMt24 : List (List Int) := [[1, 0, 0, 0], [0, 1, 0, 0]]
def muSpanMt4 : List Int := [50000000, 40000000, 10000000, -20000000]
def hMt4 : List Int := [1000000000, 500000000, 0, 0]
def gMt2 : List Int := [1000000000000000, 500000000000000]
def polyHMt : List (List Int) :=
  [hMt4, [0, 1000000000, 0, 0], [0, 0, 1000000000, 0]]
def polyGMt : List (List Int) :=
  [gMt2, [0, 1000000000000000], [0, 0]]
def polyTauMt : List Int :=
  [69500000000000000, 30000000000000000, 5000000000000000]
def wFacetsMt : List (List (List Int)) :=
  [[[1, 0, 0, 0], [0, 1, 0, 0]],
   [[0, 1, 0, 0], [0, 0, 1, 0]],
   [[0, 0, 1, 0], [0, 0, 0, 1]]]
def gFacetsMt : List (List Int) :=
  [gMt2, [1000000000000000, 0], [1000000000000000, 0]]
def epsFacetMahMt : List Int := [1000, 1000, 1000]
def busHMt4 : List (List Int) :=
  [hMt4, [0, 1000000000, 0, 0], [1000000000, 0, 0, 0], hMt4]
def busGMt4 : List (List Int) :=
  [gMt2, [0, 1000000000000000], [1000000000000000, 0], gMt2]
def busTauMt4 : List Int :=
  [69500000000000000, 30000000000000000, 40000000000000000, 69500000000000000]

-- Category 9 (`online_hybrid_sparse_pcr2`) helpers:
-- 1. Wide `m = 12, k = 4` Sparse SAE Cone separation frames (`d1 = 5, d2 = 6`)
def scWitP54 : List (List Int) :=
  [[10, 0, 0, 0], [0, 10, 0, 0], [0, 0, 10, 0], [0, 0, 0, 10], [1, 0, 0, 0]]

def scWitQ64 : List (List Int) :=
  [[10, 0, 0, 0], [0, 10, 0, 0], [0, 0, 10, 0], [0, 0, 0, 10], [1, 0, 0, 0], [0, 1, 0, 0]]

def scWitMask12 : List Bool :=
  [true, true, false, false, false, false, false, false, false, false, false, false]

def scWitHRows12 : List (List Int) :=
  [[10, 0, 0, 0], [0, 10, 0, 0], [0, 0, 10, 0], [0, 0, 0, 10],
   [10, 0, 0, 0], [0, 10, 0, 0], [0, 0, 10, 0], [0, 0, 0, 10],
   [10, 0, 0, 0], [0, 10, 0, 0], [0, 0, 10, 0], [0, 0, 0, 10]]

def scWitWFacets12 : List (List (List Int)) :=
  [[[99, 0, 0, 0]], [[0, 99, 0, 0]], [[0, 0, 99, 0]], [[0, 0, 0, 99]],
   [[99, 0, 0, 0]], [[0, 99, 0, 0]], [[0, 0, 99, 0]], [[0, 0, 0, 99]],
   [[99, 0, 0, 0]], [[0, 99, 0, 0]], [[0, 0, 99, 0]], [[0, 0, 0, 99]]]

def scWitGFacets12 : List (List Int) :=
  List.replicate 12 [1]

def scWitSharedG12 : List (List Int) :=
  [[10, 0, 0, 0], [0, 10, 0, 0], [0, 0, 10, 0], [0, 0, 0, 10],
   [10, 0, 0, 0], [0, 10, 0, 0], [0, 0, 10, 0], [0, 0, 0, 10],
   [10, 0, 0, 0], [0, 10, 0, 0], [0, 0, 10, 0], [0, 0, 0, 10]]

def scWitTaus12 : List Int :=
  [600, 600, 2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000]

def scWitEpsActive12 : List Int := List.replicate 12 10000
def scWitEpsDead12 : List Int := List.replicate 12 9000000

-- 2. Shared-operator `N = 5` Sparse SAE MT batch group (`vec_100 .. vec_104`, `d1 = 7, d2 = 8, k = 6, m = 8, rFacet = 2`)
def pScMt76 : List (List Int) := idFrame 7 6 1000000
def qScMt86 : List (List Int) := idFrame 8 6 1000000
def wScMt26 : List (List Int) := [[1000000, 0, 0, 0, 0, 0], [0, 1000, 0, 0, 0, 0]]
def wSpanScMt26 : List (List Int) := [[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]]
def muSpanScMt6 : List Int := [20000000, 20000000, -10000000, -10000000, 20000000, -10000000]
def hScMt6 : List Int := [1000000000, 0, 0, 0, 0, 0]
def gScMt2 : List Int := [1000000000000, 0]

def sparseMaskMt8 : List Bool :=
  [true, true, false, false, true, false, false, true]

def sparseHMt8 : List (List Int) :=
  [[1000000000, 0, 0, 0, 0, 0],
   [0, 1000, 0, 0, 0, 0],
   [0, 0, 1000, 0, 0, 0],
   [0, 0, 0, 1000, 0, 0],
   [0, 0, 0, 0, 1000, 0],
   [0, 0, 0, 0, 0, 1000],
   [0, 1000, 1000, 0, 0, 0],
   [0, 1000, 0, 0, 1000, 0]]

def sparseSharedGMt8 : List (List Int) :=
  [[1000000000000, 0],
   [0, 1000000000],
   [0, 0],
   [0, 0],
   [0, 0],
   [0, 0],
   [0, 1000000000],
   [0, 1000000000]]

def sparseWFacetsMt8 : List (List (List Int)) :=
  [[[1000000, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]],
   [[0, 1000000, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0]],
   [[0, 0, 1000000, 0, 0, 0], [0, 0, 0, 1, 0, 0]],
   [[0, 0, 0, 1000000, 0, 0], [0, 0, 0, 0, 1, 0]],
   [[0, 0, 0, 0, 1000000, 0], [0, 0, 0, 0, 0, 1]],
   [[0, 0, 0, 0, 0, 1000000], [1, 0, 0, 0, 0, 0]],
   [[0, 1000000, 0, 0, 0, 0], [0, 0, 1000000, 0, 0, 0]],
   [[0, 1000000, 0, 0, 0, 0], [0, 0, 0, 0, 1000000, 0]]]

def sparseGFacetsMt8 : List (List Int) :=
  [[1000000000000, 0],
   [1000000, 0],
   [1000000, 0],
   [1000000, 0],
   [1000000, 0],
   [1000000, 0],
   [1000000, 1000000],
   [1000000, 1000000]]

def sparseTauMt8 : List Int :=
  [10000000000000000,
   10000000000,
   5000000000,
   5000000000,
   10000000000,
   5000000000,
   15000000000,
   25000000000]

def sparseEpsActiveMt8 : List Int := List.replicate 8 1000
def sparseEpsDeadMt8 : List Int := List.replicate 8 4000

def busHScMt4 : List (List Int) :=
  [hScMt6, [0, 1000, 0, 0, 0, 0], [0, 1000, 0, 0, 0, 0], hScMt6]

def busGScMt4 : List (List Int) :=
  [gScMt2, [0, 1000000000], [0, 1000000000], gScMt2]

def busTauScMt4 : List Int :=
  [10000000000000000, 10000000000, 10000000000, 10000000000000000]

def samples : List RawSample := [
  -- ==========================================================================
  -- Category 1: clean (10 vectors, vec_00 .. vec_09)
  -- ==========================================================================
  { id := "vec_00", category := "clean", d1 := 3, d2 := 4, k := 2, s := 1,
    P := pId32, Q := qId42, z1 := [5, 3, 0], z2 := [5, 2, 0, 0],
    h := [1, 1], tau := 5, epsAlignSq := 2, epsNullSq := 4 },
  { id := "vec_01", category := "clean", d1 := 3, d2 := 4, k := 2, s := 5,
    P := pPyth32, Q := qPyth42, z1 := [3, 4, 0], z2 := [0, 3, 4, 0],
    h := [2, -1], tau := 20, epsAlignSq := 0, epsNullSq := 0 },
  { id := "vec_02", category := "clean", d1 := 4, d2 := 6, k := 3, s := 10,
    P := pClean43, Q := qClean63,
    z1 := [6, 8, 5, 0], z2 := [10, 3, 4, 0, 0, 0],
    h := [1, 2, 1], tau := 150, epsAlignSq := 10, epsNullSq := 10 },
  { id := "vec_03", category := "clean", d1 := 2, d2 := 3, k := 1, s := 5,
    P := [[3], [4]], Q := [[0], [4], [-3]],
    z1 := [6, 8], z2 := [0, 8, -6],
    h := [3], tau := 100, epsAlignSq := 0, epsNullSq := 0 },
  { id := "vec_04", category := "clean", d1 := 5, d2 := 4, k := 2, s := 2,
    P := [[1, 1], [1, -1], [1, 1], [1, -1], [0, 0]], Q := qHad42,
    z1 := [3, 1, 3, 1, 0], z2 := [3, 1, 3, 1],
    h := [2, 1], tau := 15, epsAlignSq := 0, epsNullSq := 0 },
  { id := "vec_05", category := "clean", d1 := 3, d2 := 4, k := 2, s := 10,
    P := [[10, 0], [0, 10], [0, 0]], Q := [[6, -8], [8, 6], [0, 0], [0, 0]],
    z1 := [-4, 7, 0], z2 := [-8, 1, 1, -1],
    h := [-1, 2], tau := 100, epsAlignSq := 500, epsNullSq := 30000 },
  { id := "vec_06", category := "clean", d1 := 6, d2 := 8, k := 3, s := 1,
    P := [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
    Q := [[0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
    z1 := [9, -3, 4, 1, -1, 0], z2 := [-3, 4, 9, 0, 1, 0, 0, 0],
    h := [1, -1, 2], tau := 15, epsAlignSq := 4, epsNullSq := 2 },
  { id := "vec_07", category := "clean", d1 := 3, d2 := 5, k := 2, s := 100,
    P := [[100, 0], [0, 100], [0, 0]],
    Q := [[60, -80], [80, 60], [0, 0], [0, 0], [0, 0]],
    z1 := [12, 5, 0], z2 := [11, 2, 0, 0, 1],
    h := [3, 4], tau := 4000, epsAlignSq := 50000, epsNullSq := 200000000 },
  { id := "vec_08", category := "clean", d1 := 4, d2 := 3, k := 2, s := 1,
    P := [[1, 0], [0, 1], [0, 0], [0, 0]], Q := [[0, 1], [1, 0], [0, 0]],
    z1 := [-10, -20, 2, -2], z2 := [-20, -10, 0],
    h := [-2, -3], tau := 70, epsAlignSq := 1, epsNullSq := 1 },
  { id := "vec_09", category := "clean", d1 := 3, d2 := 4, k := 2, s := 10000, q := 1000,
    P := [[10000, 0], [0, 10000], [0, 0]],
    Q := [[6000, -8000], [8000, 6000], [0, 0], [0, 0]],
    z1 := [5000, 5000, 0], z2 := [-1000, 7000, 0, 0],
    h := [10000, 10000], tau := 900000000000, epsAlignSq := 100, epsNullSq := 100 },

  -- ==========================================================================
  -- Category 2: boundary (10 vectors, vec_10 .. vec_19)
  -- ==========================================================================
  { id := "vec_10", category := "boundary", d1 := 3, d2 := 4, k := 2, s := 1,
    P := pId32, Q := qId42, z1 := [5, 3, 0], z2 := [5, 3, 0, 0],
    h := [1, 1], tau := 8, epsAlignSq := 0, epsNullSq := 0 },
  { id := "vec_11", category := "boundary", d1 := 3, d2 := 4, k := 2, s := 1,
    P := pId32, Q := qId42, z1 := [5, 2, 0], z2 := [5, 2, 0, 0],
    h := [1, 1], tau := 8, epsAlignSq := 0, epsNullSq := 0 },
  { id := "vec_12", category := "boundary", d1 := 3, d2 := 4, k := 2, s := 1,
    P := pId32, Q := qId42, z1 := [6, 3, 0], z2 := [2, 1, 0, 0],
    h := [2, 1], tau := 5, epsAlignSq := 20, epsNullSq := 0 },
  { id := "vec_13", category := "boundary", d1 := 3, d2 := 4, k := 2, s := 1,
    P := pId32, Q := qId42, z1 := [15, 0, 0], z2 := [5, 1, 0, 0],
    h := [1, 0], tau := 5, epsAlignSq := 101, epsNullSq := 0 },
  { id := "vec_14", category := "boundary", d1 := 3, d2 := 4, k := 2, s := 1,
    P := pId32, Q := qId42, z1 := [5, 3, 0], z2 := [4, 1, 1, 1],
    h := [1, 1], tau := 0, epsAlignSq := 5, epsNullSq := 3 },
  { id := "vec_15", category := "boundary", d1 := 3, d2 := 4, k := 2, s := 1,
    P := pId32, Q := qId42, z1 := [5, 3, 0], z2 := [4, 1, 1, 1],
    h := [1, 1], tau := 0, epsAlignSq := 4, epsNullSq := 3 },
  { id := "vec_16", category := "boundary", d1 := 3, d2 := 4, k := 2, s := 1,
    P := pId32, Q := qId42, z1 := [5, 3, 0], z2 := [4, 2, 3, -4],
    h := [1, 1], tau := 5, epsAlignSq := 2, epsNullSq := 25 },
  { id := "vec_17", category := "boundary", d1 := 3, d2 := 4, k := 2, s := 1,
    P := pId32, Q := qId42, z1 := [5, 3, 0], z2 := [4, 2, 3, -4],
    h := [1, 1], tau := 5, epsAlignSq := 2, epsNullSq := 24 },
  { id := "vec_18", category := "boundary", d1 := 3, d2 := 4, k := 2, s := 1,
    P := pId32, Q := qId42, z1 := [7, -2, 0], z2 := [7, -2, 0, 0],
    h := [1, -1], tau := 9, epsAlignSq := 0, epsNullSq := 0 },
  { id := "vec_19", category := "boundary", d1 := 3, d2 := 4, k := 2, s := 1,
    P := pId32, Q := qId42, z1 := [7, -2, 0], z2 := [7, -2, 0, -1],
    h := [1, -1], tau := 9, epsAlignSq := 0, epsNullSq := 0 },

  -- ==========================================================================
  -- Category 3: high_stiefel_defect (10 vectors, vec_20 .. vec_29)
  -- ==========================================================================
  { id := "vec_20", category := "high_stiefel_defect", d1 := 3, d2 := 4, k := 2, s := 10,
    P := [[10, 1], [0, 10], [0, 0]], Q := [[10, 0], [0, 10], [0, 0], [0, 0]],
    z1 := [4, 3, 5], z2 := [4, 3, 0, 0],
    h := [2, 1], tau := 100, epsAlignSq := 20, epsNullSq := 0 },
  { id := "vec_21", category := "high_stiefel_defect", d1 := 3, d2 := 4, k := 2, s := 10,
    P := [[12, 5], [3, 11], [-2, 4]], Q := [[11, 6], [4, 10], [1, -1], [0, 2]],
    z1 := [2, 1, 0], z2 := [2, 1, 0, 0],
    h := [1, 1], tau := 40, epsAlignSq := 100, epsNullSq := 50000 },
  { id := "vec_22", category := "high_stiefel_defect", d1 := 3, d2 := 4, k := 2, s := 10,
    P := [[15, 8], [7, 14], [3, 3]], Q := [[5, -4], [-3, 6], [2, 1], [1, 2]],
    z1 := [3, 2, 1], z2 := [1, -2, 4, 3],
    h := [2, 3], tau := 250, epsAlignSq := 500, epsNullSq := 1000 },
  { id := "vec_23", category := "high_stiefel_defect", d1 := 3, d2 := 4, k := 2, s := 5,
    P := [[5, 0], [0, 5], [0, 0]], Q := [[5, 5], [0, 0], [0, 0], [0, 0]],
    z1 := [2, 2, 0], z2 := [2, 0, 0, 0],
    h := [1, 1], tau := 15, epsAlignSq := 0, epsNullSq := 5000 },
  { id := "vec_24", category := "high_stiefel_defect", d1 := 2, d2 := 3, k := 2, s := 4,
    P := [[4, 0], [0, 4]], Q := [[0, 0], [0, 0], [0, 0]],
    z1 := [1, 1], z2 := [1, 2, -1],
    h := [1, 1], tau := 10, epsAlignSq := 100, epsNullSq := 1000 },
  { id := "vec_25", category := "high_stiefel_defect", d1 := 3, d2 := 4, k := 2, s := 3,
    P := [[6, 0], [0, 6], [0, 0]], Q := [[6, 0], [0, 6], [0, 0], [0, 0]],
    z1 := [2, 3, 1], z2 := [2, 3, 0, 0],
    h := [1, 2], tau := 40, epsAlignSq := 0, epsNullSq := 10000 },
  { id := "vec_26", category := "high_stiefel_defect", d1 := 5, d2 := 4, k := 3, s := 8,
    P := [[9, -2, 1], [1, 8, -3], [-2, 1, 7], [3, 2, 1], [0, -1, 2]],
    Q := [[8, 1, 0], [-1, 9, 2], [2, -1, 8], [1, 1, -1]],
    z1 := [4, -1, 2, 0, 1], z2 := [4, -1, 2, 0],
    h := [3, -2, 1], tau := 80, epsAlignSq := 400, epsNullSq := 20000 },
  { id := "vec_27", category := "high_stiefel_defect", d1 := 3, d2 := 4, k := 2, s := 100,
    P := [[71, -71], [71, 71], [0, 0]],
    Q := [[71, 71], [-71, 71], [0, 0], [0, 0]],
    z1 := [10, 10, 0], z2 := [0, 10, 0, 0],
    h := [1, 1], tau := 500, epsAlignSq := 600000, epsNullSq := 5000000 },
  { id := "vec_28", category := "high_stiefel_defect", d1 := 3, d2 := 4, k := 2, s := 6,
    P := [[6, -5], [-5, 6], [1, 1]], Q := [[6, -4], [-4, 6], [2, 2], [0, 0]],
    z1 := [3, 3, 0], z2 := [3, 3, 1, 0],
    h := [2, 2], tau := 10, epsAlignSq := 50, epsNullSq := 100 },
  { id := "vec_29", category := "high_stiefel_defect", d1 := 4, d2 := 6, k := 1, s := 10,
    P := [[7], [7], [7], [7]], Q := [[6], [6], [6], [6], [6], [6]],
    z1 := [2, 2, 2, 2], z2 := [2, 2, 2, 2, 1, 0],
    h := [5], tau := 200, epsAlignSq := 40, epsNullSq := 90000 },

  -- ==========================================================================
  -- Category 4: null_space_stego (10 vectors, vec_30 .. vec_39)
  -- ==========================================================================
  { id := "vec_30", category := "null_space_stego", d1 := 3, d2 := 4, k := 2, s := 1,
    P := pId32, Q := qId42, z1 := [5, 3, 0], z2 := [5, 2, 3, -4],
    h := [1, 1], tau := 5, epsAlignSq := 2, epsNullSq := 4 },
  { id := "vec_31", category := "null_space_stego", d1 := 3, d2 := 4, k := 2, s := 2,
    P := [[2, 0], [0, 2], [0, 0]], Q := qHad42,
    z1 := [2, 0, 0], z2 := [6, 1, -4, 1],
    h := [1, 1], tau := 3, epsAlignSq := 0, epsNullSq := 10 },
  { id := "vec_32", category := "null_space_stego", d1 := 3, d2 := 4, k := 2, s := 2,
    P := [[2, 0], [0, 2], [0, 0]], Q := qHad42,
    z1 := [2, 0, 0], z2 := [-2, 4, 4, -2],
    h := [1, 1], tau := 3, epsAlignSq := 0, epsNullSq := 100 },
  { id := "vec_33", category := "null_space_stego", d1 := 3, d2 := 4, k := 2, s := 5,
    P := pPyth32, Q := qPyth42, z1 := [3, 4, 0], z2 := [2, 3, 4, -3],
    h := [1, 0], tau := 20, epsAlignSq := 0, epsNullSq := 9000 },
  { id := "vec_34", category := "null_space_stego", d1 := 3, d2 := 4, k := 2, s := 5,
    P := pPyth32, Q := qPyth42, z1 := [3, 4, 0], z2 := [8, 3, 4, -12],
    h := [1, 0], tau := 20, epsAlignSq := 0, epsNullSq := 9000 },
  { id := "vec_35", category := "null_space_stego", d1 := 4, d2 := 6, k := 3, s := 10,
    P := pClean43, Q := qClean63,
    z1 := [6, 8, 5, 0], z2 := [10, 3, 4, 70, -110, 30],
    h := [1, 2, 1], tau := 150, epsAlignSq := 0, epsNullSq := 50000 },
  { id := "vec_36", category := "null_space_stego", d1 := 2, d2 := 5, k := 2, s := 5,
    P := [[5, 0], [0, 5]],
    Q := [[3, 0], [4, 0], [0, 3], [0, 4], [0, 0]],
    z1 := [5, 5], z2 := [43, -26, -37, 34, 20],
    h := [1, 1], tau := 40, epsAlignSq := 0, epsNullSq := 1000 },
  { id := "vec_37", category := "null_space_stego", d1 := 2, d2 := 5, k := 2, s := 5,
    P := [[5, 0], [0, 5]],
    Q := [[3, 0], [4, 0], [0, 3], [0, 4], [0, 0]],
    z1 := [5, 5], z2 := [-45, 40, 51, -32, -24],
    h := [1, 1], tau := 40, epsAlignSq := 0, epsNullSq := 1000 },
  { id := "vec_38", category := "null_space_stego", d1 := 3, d2 := 4, k := 2, s := 10000,
    P := [[10000, 0], [0, 10000], [0, 0]],
    Q := [[6000, -8000], [8000, 6000], [0, 0], [0, 0]],
    z1 := [5000, 5000, 0], z2 := [-1000, 7000, 30000, -40000],
    h := [10000, 10000], tau := 900000000000, epsAlignSq := 0, epsNullSq := 1000000000000 },
  { id := "vec_39", category := "null_space_stego", d1 := 3, d2 := 4, k := 2, s := 10,
    P := [[10, 0], [0, 10], [0, 0]], Q := [[10, 0], [0, 10], [0, 0], [0, 0]],
    z1 := [10, 10, 0], z2 := [9, 11, 25, -25],
    h := [1, 1], tau := 180, epsAlignSq := 250, epsNullSq := 50000 },

  -- ==========================================================================
  -- Category 5: scale_edge_cases (10 vectors, vec_40 .. vec_49)
  -- ==========================================================================
  { id := "vec_40", category := "scale_edge_cases", d1 := 2, d2 := 3, k := 1, s := 1,
    P := [[1], [0]], Q := [[0], [1], [0]],
    z1 := [-1, 99], z2 := [77, -1, 0],
    h := [-1], tau := 1, epsAlignSq := 0, epsNullSq := 5000 },
  { id := "vec_41", category := "scale_edge_cases", d1 := 3, d2 := 4, k := 2, s := 0,
    P := pId32, Q := qId42, z1 := [4, -3, 2], z2 := [4, -3, 5, 1],
    h := [2, -1], tau := 10, epsAlignSq := 0, epsNullSq := 30 },
  { id := "vec_42", category := "scale_edge_cases", d1 := 3, d2 := 4, k := 2, s := -10,
    P := [[10, 0], [0, 10], [0, 0]], Q := [[6, -8], [8, 6], [0, 0], [0, 0]],
    z1 := [6, 8, 0], z2 := [10, 0, 0, 0],
    h := [1, 1], tau := 100, epsAlignSq := 40000, epsNullSq := 0 },
  -- vec_43: Zero state vectors z1 = 0, z2 = 0 with q = 0 (tests 0 < q guard in evaluateFirewall!)
  { id := "vec_43", category := "scale_edge_cases", d1 := 3, d2 := 4, k := 2, s := 10000, q := 0,
    P := [[10000, 0], [0, 10000], [0, 0]], Q := [[10000, 0], [0, 10000], [0, 0], [0, 0]],
    z1 := [0, 0, 0], z2 := [0, 0, 0, 0],
    h := [5, -3], tau := -5, epsAlignSq := 0, epsNullSq := 0 },
  { id := "vec_44", category := "scale_edge_cases", d1 := 3, d2 := 4, k := 2, s := 7,
    P := [[7, 0], [0, 7], [0, 0]], Q := [[7, 0], [0, 7], [0, 0], [0, 0]],
    z1 := [10, -4, 3], z2 := [-2, 9, 1, -1],
    h := [0, 0], tau := 0, epsAlignSq := 15000, epsNullSq := 10000 },
  { id := "vec_45", category := "scale_edge_cases", d1 := 3, d2 := 4, k := 2, s := 1000000,
    P := [[1000000, 0], [0, 1000000], [0, 0]],
    Q := [[600000, -800000], [800000, 600000], [0, 0], [0, 0]],
    z1 := [300000, 400000, 0], z2 := [500000, 0, 1234567, -7654321],
    h := [1000000, 1000000], tau := 600000000000000000,
    epsAlignSq := 200000000000000000000000, epsNullSq := 1000000000000000000000000000000000000 },
  { id := "vec_46", category := "scale_edge_cases", d1 := 3, d2 := 4, k := 2, s := 1000000, q := 1000,
    P := [[600000, -800000], [800000, 600000], [0, 0]],
    Q := [[600000, 800000], [800000, -600000], [0, 0], [0, 0]],
    z1 := [600000, 800000, 0], z2 := [600000, 800000, 0, 0],
    h := [2000000, -1000000], tau := 1000000000000000000,
    epsAlignSq := 0, epsNullSq := 0 },
  { id := "vec_47", category := "scale_edge_cases", d1 := 3, d2 := 4, k := 2, s := 5,
    P := [[-3, -4], [-4, 3], [0, 0]], Q := [[-3, 4], [-4, -3], [0, 0], [0, 0]],
    z1 := [-5, -5, -2], z2 := [-5, -5, -1, -2],
    h := [-2, -3], tau := -200, epsAlignSq := 5000, epsNullSq := 5000 },
  { id := "vec_48", category := "scale_edge_cases", d1 := 3, d2 := 4, k := 2, s := 9973,
    P := [[7052, -7052], [7052, 7052], [0, 0]],
    Q := [[7052, 7052], [-7052, 7052], [0, 0], [0, 0]],
    z1 := [1000, 1000, 0], z2 := [0, 1000, 3, -4],
    h := [500, 500], tau := 5000000000, epsAlignSq := 60000000000000, epsNullSq := 50000000000000000 },
  { id := "vec_49", category := "scale_edge_cases", d1 := 2, d2 := 8, k := 2, s := 10000,
    P := [[10000, 0], [0, 10000]],
    Q := [[5000, 5000], [5000, -5000], [5000, 5000], [5000, -5000], [0, 0], [0, 0], [0, 0], [0, 0]],
    z1 := [4000, -2000],
    z2 := [1000, 3000, 1000, 3000, 25, -25, 10, -10],
    h := [3000, -4000], tau := 150000000000, epsAlignSq := 0, epsNullSq := 20000000000000000000 },

  -- ==========================================================================
  -- Category 6: polyhedral_sae_firewall (10 vectors, vec_50 .. vec_59)
  -- ==========================================================================
  -- vec_50: Platonic.PolyhedralCert's m = 5 > k = 2 pentagonal polytope & overcomplete SAE witness
  { id := "vec_50", category := "polyhedral_sae_firewall",
    d1 := 3, d2 := 4, k := 2, s := 10, q := 4,
    P := [[10, 1], [0, 10], [0, 0]],
    Q := [[10, 0], [0, 10], [1, 1], [0, 0]],
    z1 := [6, 4, 3], z2 := [6, 4, 1, 5],
    h := [1, 1], tau := 80, epsAlignSq := 30, epsNullSq := 300000,
    H := some [[1, 0], [1, 1], [2, -1], [-1, -1], [-1, 2]],
    polyTau := some [50, 90, 65, -120, 5],
    D := some [[1, 0], [1, 1], [2, -1], [-1, -1], [-1, 2]],
    saeBias := some [20, 50, 40, -80, 40],
    saeActiveLbs := some [30, 40, 25, 0, 0] },

  -- vec_51: Negative Euclidean lattice coordinates u2 = [-1, -4, -5], q = 4 -> code = [-1, -1, -2]
  { id := "vec_51", category := "polyhedral_sae_firewall",
    d1 := 3, d2 := 4, k := 3, s := 1, q := 4,
    P := [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    Q := [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]],
    z1 := [-1, -4, -5], z2 := [-1, -4, -5, 1],
    h := [-1, -1, -1], tau := 2, epsAlignSq := 1, epsNullSq := 4,
    H := some [[-1, -1, -1], [0, -1, -1], [-1, 0, -1]],
    polyTau := some [7, 6, 4],
    D := some [[-1, 0, 0], [0, -1, 0], [0, 0, -1], [1, 1, 1], [-1, -1, 1]],
    saeBias := some [0, 1, 2, -5, 1],
    saeActiveLbs := some [0, 2, 2, 0, 0] },

  -- vec_52: Lattice rounding slack q * l1Norm(h) boundary (AbstainMargin, whereas dropping slack passes!)
  { id := "vec_52", category := "polyhedral_sae_firewall",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 4,
    P := pId32, Q := qId42,
    z1 := [18, -3, 0], z2 := [18, -3, 0, 0],
    h := [2, 1], tau := 13, epsAlignSq := 4, epsNullSq := 4,
    H := some [[2, 1], [1, 0], [0, -1]],
    polyTau := some [13, 14, 1],
    D := some [[1, 0], [0, -1], [2, 1], [-1, 0], [0, 1]],
    saeBias := some [10, 0, 20, -10, 0],
    saeActiveLbs := some [5, 1, 5, 0, 0] },

  -- vec_53: Simultaneous high NullResidualSq (25 > 10) AND negative margin -> RejectNullAnomaly wins
  { id := "vec_53", category := "polyhedral_sae_firewall",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 4,
    P := pId32, Q := qId42,
    z1 := [1, 1, 0], z2 := [1, 1, 3, -4],
    h := [2, 1], tau := 50, epsAlignSq := 4, epsNullSq := 10,
    H := some [[2, 1], [1, 1]],
    polyTau := some [50, 20],
    D := some [[1, 0], [0, 1], [1, 1], [-1, -1], [2, -1]],
    saeBias := some [5, 5, 5, 1, 5],
    saeActiveLbs := some [0, 0, 0, 0, 0] },

  -- vec_54: 4-facet polytope where 3 facets pass and 1 facet fails by 4 units (catches all -> any!)
  { id := "vec_54", category := "polyhedral_sae_firewall",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 2,
    P := pId32, Q := qId42,
    z1 := [10, 10, 0], z2 := [10, 10, 0, 0],
    h := [1, 0], tau := 5, epsAlignSq := 10, epsNullSq := 0,
    H := some [[1, 0], [0, 1], [1, 1], [1, -1]],
    polyTau := some [5, 5, 10, -4],
    D := some [[1, 0], [0, 1], [1, 1], [-1, 0], [-1, -1]],
    saeBias := some [2, 2, 10, -4, 0],
    saeActiveLbs := some [3, 3, 4, 0, 0] },

  -- vec_55: Overcomplete SAE (m = 5 > k = 2) exact active & dead cone saturation + sign guard boundaries
  { id := "vec_55", category := "polyhedral_sae_firewall",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 1,
    P := pId32, Q := qId42,
    z1 := [4, 3, 0], z2 := [4, 3, 0, 0],
    h := [1, 1], tau := 5, epsAlignSq := 4, epsNullSq := 0,
    H := some [[1, 0], [0, 1], [1, 1]],
    polyTau := some [2, 1, 4],
    D := some [[1, 0], [0, 1], [3, 4], [-1, 0], [1, 1]],
    saeBias := some [1, 5, 10, 0, 6],
    saeActiveLbs := some [1, 0, -2, 0, 0] },

  -- vec_56: > 2^204 u256 limb-carry boundary PASS: (2^102 + 1)(2^102 - 1) = 2^204 - 1 <= (2^102)^2
  { id := "vec_56", category := "polyhedral_sae_firewall",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 1,
    P := pId32, Q := qId42,
    z1 := [0, 0, 0], z2 := [0, 0, 0, 0],
    h := [2251799813685248, 1],
    tau := -5070602400912919857786626506753,
    epsAlignSq := 5070602400912917605986812821503,
    epsNullSq := 0,
    H := some [[2251799813685248, 1], [2251799813685248, 0]],
    polyTau := some [-5070602400912917605986812821504, -5070602400912917605986812821504],
    D := some [[1, 0], [0, 1], [1, 1], [-1, 0], [0, -1]],
    saeBias := some [0, 0, 0, 0, 0],
    saeActiveLbs := some [0, 0, 0, 0, 0] },

  -- vec_57: > 2^204 u256 1-unit BREACH: (a^2 + 1)((a+1)^2 + 1) = M^2 + 1 > M^2 at a = 2^51
  { id := "vec_57", category := "polyhedral_sae_firewall",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 1,
    P := pId32, Q := qId42,
    z1 := [0, 0, 0], z2 := [0, 0, 0, 0],
    h := [2251799813685248, 1],
    tau := -5070602400912922109586440192002,
    epsAlignSq := 5070602400912922109586440192002,
    epsNullSq := 0,
    H := some [[2251799813685248, 1], [0, 1]],
    polyTau := some [-5070602400912919857786626506753, -5070602400912919857786626506753],
    D := some [[1, 0], [0, 1], [1, 1], [-1, 0], [0, -1]],
    saeBias := some [0, 0, 0, 0, 0],
    saeActiveLbs := some [0, 0, 0, 0, 0] },

  -- vec_58: Intentional Rust i128 accumulator overflow (-2 inside arith.rs) -> RejectNullAnomaly via BigInt
  { id := "vec_58", category := "polyhedral_sae_firewall",
    d1 := 3, d2 := 4, k := 2, s := 1000000, q := 1000,
    P := [[1000000, 0], [0, 1000000], [0, 0]],
    Q := [[1000000, 0], [0, 1000000], [0, 0], [0, 0]],
    z1 := [500000, 400000, 0], z2 := [500000, 400000, 20000000, -20000000],
    h := [1, 1], tau := 100000000000,
    epsAlignSq := 0, epsNullSq := 1000000000000000000000000000000000000,
    H := some [[1, 0], [0, 1], [1, 1]],
    polyTau := some [100000000000, 100000000000, 200000000000],
    D := some [[1, 0], [0, 1], [1, 1], [-1, 0], [0, -1]],
    saeBias := some [0, 0, 0, 1000000000000, 1000000000000],
    saeActiveLbs := some [100000000000, 100000000000, 200000000000, 0, 0] },

  -- vec_59: Intentional > i128::MAX threshold parameter (10^39) -> PassQuantized via BigInt escalation
  { id := "vec_59", category := "polyhedral_sae_firewall",
    d1 := 3, d2 := 4, k := 2, s := 1000000, q := 1000,
    P := [[1000000, 0], [0, 1000000], [0, 0]],
    Q := [[1000000, 0], [0, 1000000], [0, 0], [0, 0]],
    z1 := [500000, 400000, 0], z2 := [500000, 400000, 20000000, -20000000],
    h := [1, 1], tau := 100000000000,
    epsAlignSq := 0, epsNullSq := 1000000000000000000000000000000000000000,
    H := some [[1, 0], [0, 1], [1, 1]],
    polyTau := some [100000000000, 100000000000, 200000000000],
    D := some [[1, 0], [0, 1], [1, 1], [-1, 0], [0, -1]],
    saeBias := some [0, 0, 0, 1000000000000, 1000000000000],
    saeActiveLbs := some [100000000000, 100000000000, 200000000000, 0, 0] },

  -- ==========================================================================
  -- Category 7: mahalanobis_fasteval_u512 (15 vectors, vec_60 .. vec_74)
  -- ==========================================================================
  -- vec_60: > 2^263 (> u256::MAX) [u64; 8] u512 exact saturation PASS:
  -- 4 * xSq * ySq == (mBound^2 - xSq - ySq)^2 at 264 bits on Rust u512 fastpath!
  { id := "vec_60", category := "mahalanobis_fasteval_u512",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 4,
    P := pId32, Q := qId42,
    z1 := [0, 0, 0], z2 := [0, 0, 0, 0],
    h := [6, 8], tau := -92233720368547758060,
    epsAlignSq := 85070591730234615810503419636813398025,
    epsNullSq := 0,
    H := some [[6, 8], [8, 6]],
    polyTau := some [-92233720368547758060, -92233720368547758060],
    D := some (defaultSaeD 2 [6, 8]),
    saeBias := some [0, 1, 0, 10],
    saeActiveLbs := some [1, 1, 0, 2],
    sMah := some 1,
    W := some wId22,
    g := some [3, 4],
    G := some [[3, 4], [4, 3]],
    epsMahSq := some 85070591730234615847396907784232501249,
    epsIsoSq := some 85070591730234615810503419636813398025,
    epsFacet0 := some 8507059173023461584739690778423250124900,
    epsFacetSq := some [8507059173023461584739690778423250124900, 8507059173023461584739690778423250124900],
    twoTermArgs := some (168230418216528415242210282627693281289, 168230418216528415294091750335001395225, 25940733853654056968) },

  -- vec_61: > 2^263 (> u256::MAX) [u64; 8] u512 +1-unit BREACH FAIL:
  -- xSq + ySq <= mBound^2 still holds and upper 124 bits match, but exact 512-bit product refutes!
  { id := "vec_61", category := "mahalanobis_fasteval_u512",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 4,
    P := pId32, Q := qId42,
    z1 := [0, 0, 0], z2 := [0, 0, 0, 0],
    h := [6, 8], tau := -92233720368547758060,
    epsAlignSq := 85070591730234615810503419636813398025,
    epsNullSq := 0,
    H := some [[6, 8], [8, 6]],
    polyTau := some [-92233720368547758060, -92233720368547758060],
    D := some (defaultSaeD 2 [6, 8]),
    saeBias := some [0, 1, 0, 10],
    saeActiveLbs := some [1, 1, 0, 2],
    sMah := some 1,
    W := some wId22,
    g := some [3, 4],
    G := some [[3, 4], [4, 3]],
    epsMahSq := some 85070591730234615847396907784232501250,
    epsIsoSq := some 85070591730234615810503419636813398025,
    epsFacet0 := some 8507059173023461584739690778423250124900,
    epsFacetSq := some [8507059173023461584739690778423250124900, 8507059173023461584739690778423250124900],
    twoTermArgs := some (168230418216528415242210282627693281290, 168230418216528415294091750335001395225, 25940733853654056968) },

  -- vec_62: Conjugate-root trap (xSq = 400, ySq = 25, mBound = 14):
  -- 4 * xSq * ySq = 40000 <= (196 - 425)^2 = 52441 holds ONLY via negative diff; xSq + ySq <= mBound^2 catches!
  { id := "vec_62", category := "mahalanobis_fasteval_u512",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 4,
    P := pId32, Q := qId42,
    z1 := [0, 0, 0], z2 := [0, 0, 0, 0],
    h := [3, 0], tau := -14,
    epsAlignSq := 25, epsNullSq := 0,
    H := some [[3, 0], [0, 3]],
    polyTau := some [-14, -14],
    sMah := some 1,
    W := some wId22,
    g := some [2, 0],
    G := some [[2, 0], [0, 2]],
    epsMahSq := some 100,
    epsIsoSq := some 25,
    epsFacet0 := some 225,
    epsFacetSq := some [225, 225],
    twoTermArgs := some (400, 25, 14) },

  -- vec_63: Exact k = 6 dilution witness (`isotropic_dilution_refuted_by_mahalanobis`):
  -- singlePassHalfspaceCert == false while mahalanobisHalfspaceCert == true & facetProjectedHalfspaceCert == true
  { id := "vec_63", category := "mahalanobis_fasteval_u512",
    d1 := 7, d2 := 8, k := 6, s := 10, q := 4,
    P := pDilute76, Q := qDilute86,
    z1 := [10, 6, -6, 6, -6, 6, 1],
    z2 := [10, 0, 0, 0, 0, 0, 0, 2],
    h := [10, 1, 0, 0, 0, 0], tau := 600,
    epsAlignSq := 18000, epsNullSq := 50000,
    H := some [[10, 1, 0, 0, 0, 0], [10, 0, 0, 0, 0, 0]],
    polyTau := some [600, 500],
    sMah := some 100,
    W := some wDilute66,
    g := some [100, 99, 0, 0, 0, 0],
    G := some [[100, 99, 0, 0, 0, 0], [100, 0, 0, 0, 0, 0]],
    epsMahSq := some 18000,
    epsIsoSq := some 18000,
    epsFacet0 := some 4900,
    epsFacetSq := some [4900, 100],
    twoTermArgs := some (356418000, 18000, 40200) },

  -- vec_64: k = 8, r = 3 rank-factored W (r < k) + FastEval N8State fused path + dilution witness
  { id := "vec_64", category := "mahalanobis_fasteval_u512",
    d1 := 10, d2 := 12, k := 8, s := 10, q := 4,
    P := idFrame 10 8 10, Q := idFrame 12 8 10,
    z1 := [10, 10, 5, -5, 5, -5, 5, -5, 0, 0],
    z2 := [10, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    h := basisRow 8 0 10, tau := 700,
    epsAlignSq := 15000, epsNullSq := 0,
    H := some [basisRow 8 0 10, basisRow 8 1 10],
    polyTau := some [700, 700],
    sMah := some 10,
    W := some wRank8_3,
    g := some [10, 0, 0],
    G := some [[10, 0, 0], [0, 10, 0]],
    epsMahSq := some 2500,
    epsIsoSq := some 15000,
    epsFacet0 := some 100,
    epsFacetSq := some [100, 100],
    twoTermArgs := some (250000, 0, 3000) },

  -- vec_65: k = 12, r = 4 FastEval N12State + 3-facet Mahalanobis cone (2 facets PASS, 1 FAILS -> kills any_instead_of_all)
  { id := "vec_65", category := "mahalanobis_fasteval_u512",
    d1 := 14, d2 := 16, k := 12, s := 10, q := 4,
    P := idFrame 14 12 10, Q := idFrame 16 12 10,
    z1 := [10, 10, 2, 4, 4, 4, 4, 4, 4, 4, 4, 4, 0, 0],
    z2 := [10, 10, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    h := basisRow 12 0 10, tau := 600,
    epsAlignSq := 14400, epsNullSq := 0,
    H := some [basisRow 12 0 10, basisRow 12 1 10, basisRow 12 2 10],
    polyTau := some [600, 600, 180],
    sMah := some 10,
    W := some wRank12_4,
    g := some [10, 0, 0, 0],
    G := some [[10, 0, 0, 0], [0, 10, 0, 0], [0, 0, 10, 0]],
    epsMahSq := some 1600,
    epsIsoSq := some 14400,
    epsFacet0 := some 100,
    epsFacetSq := some [100, 100, 100],
    twoTermArgs := some (160000, 0, 4000) },

  -- vec_66: k = 16, r = 4, d1 = 32, d2 = 65 (FastEval N16State + > 64 chunk CPS boundary + high-k dilution witness)
  { id := "vec_66", category := "mahalanobis_fasteval_u512",
    d1 := 32, d2 := 65, k := 16, s := 10, q := 4,
    P := idFrame 32 16 10, Q := idFrame 65 16 10,
    z1 := [12, 8, 0, 0, 5, -5, 5, -5, 5, -5, 5, -5, 5, -5, 5, -5] ++ List.replicate 16 0,
    z2 := [12, 8] ++ List.replicate 62 0 ++ [3],
    h := [10, 5] ++ List.replicate 14 0, tau := 1100,
    epsAlignSq := 30000, epsNullSq := 1000000,
    H := some [[10, 5] ++ List.replicate 14 0, basisRow 16 0 10],
    polyTau := some [1100, 900],
    sMah := some 10,
    W := some wRank16_4,
    g := some [10, 5, 0, 0],
    G := some [[10, 5, 0, 0], [10, 0, 0, 0]],
    epsMahSq := some 100,
    epsIsoSq := some 30000,
    epsFacet0 := some 100,
    epsFacetSq := some [100, 100],
    twoTermArgs := some (12500, 0, 5000) },

  -- vec_67: Non-zero dualDecompResidual boundary (sMah = 1, h = [3, 1], g = [2, 0] -> rH = [1, 1]):
  -- normSq(g)*epsMahSq = 36 <= 81 passes alone, while 6 + 4 = 10 > 9 rejects (kills dropping rH term!)
  { id := "vec_67", category := "mahalanobis_fasteval_u512",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 4,
    P := pId32, Q := qId42,
    z1 := [0, 0, 0], z2 := [0, 0, 0, 0],
    h := [3, 1], tau := -9,
    epsAlignSq := 8, epsNullSq := 0,
    H := some [[3, 1], [3, 1]],
    polyTau := some [-9, -12],
    sMah := some 1,
    W := some wId22,
    g := some [2, 0],
    G := some [[2, 0], [2, 0]],
    epsMahSq := some 9,
    epsIsoSq := some 8,
    epsFacet0 := some 100,
    epsFacetSq := some [100, 100],
    twoTermArgs := some (36, 16, 9) },

  -- vec_68: Facet-projected sign guard (m2 = -6 < 0 with m2^2 = 36 >= epsFacetSq = 25 -> kills dropping 0 <= m2)
  { id := "vec_68", category := "mahalanobis_fasteval_u512",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 4,
    P := pId32, Q := qId42,
    z1 := [4, 0, 0], z2 := [4, 0, 0, 0],
    h := [1, 0], tau := 10,
    epsAlignSq := 1, epsNullSq := 0,
    H := some [[1, 0], [0, 1]],
    polyTau := some [10, 10],
    sMah := some 1,
    W := some wId22,
    g := some [1, 0],
    G := some [[1, 0], [0, 1]],
    epsMahSq := some 1,
    epsIsoSq := some 1,
    epsFacet0 := some 25,
    epsFacetSq := some [25, 25],
    twoTermArgs := some (1, 1, -6) },

  -- vec_69: Negative sMah = -3 < 0 with m2 = 10 > 0 -> mBound = -30 < 0 (kills dropping 0 <= mBound)
  { id := "vec_69", category := "mahalanobis_fasteval_u512",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 4,
    P := pId32, Q := qId42,
    z1 := [12, 0, 0], z2 := [12, 0, 0, 0],
    h := [1, 0], tau := 2,
    epsAlignSq := 1, epsNullSq := 0,
    H := some [[1, 0], [1, 0]],
    polyTau := some [2, 2],
    sMah := some (-3),
    W := some wId22,
    g := some [-3, 0],
    G := some [[-3, 0], [-3, 0]],
    epsMahSq := some 1,
    epsIsoSq := some 1,
    epsFacet0 := some 4,
    epsFacetSq := some [4, 4],
    twoTermArgs := some (9, 0, -30) },

  -- vec_70 .. vec_74: Shared-operator N = 5 zero-copy / strided int64 batch group
  -- vec_70: Row 0 -> PassQuantized & mahalanobisPolyhedralCert = true on Rust batch fastpath
  { id := "vec_70", category := "mahalanobis_fasteval_u512",
    d1 := 4, d2 := 6, k := 4, s := 1000000, q := 100,
    P := pBatch44, Q := qBatch64,
    z1 := [500, 500, 200, 200], z2 := [500, 500, 200, 200, 0, 0],
    h := hBatch4, tau := 100000000000000000,
    epsAlignSq := 1000, epsNullSq := 100000000000000000000000000,
    H := some polyHBatch, polyTau := some polyTauBatch,
    D := some (defaultSaeD 4 [1, 1, 1, 1]),
    saeBias := some [0, 1, 2, 3, 1000, -990],
    saeActiveLbs := some [1, 1, 1, 1, 0, 2],
    sMah := some 1000000, W := some wBatch44,
    g := some gBatch4, G := some polyGBatch,
    epsMahSq := some 1000, epsIsoSq := some 1000,
    epsFacet0 := some 1000000000000000000000,
    epsFacetSq := some [1000000000000000000000, 4000],
    twoTermArgs := some (1000, 1000, 1000) },

  -- vec_71: Row 1 -> AbstainMargin & mahalanobisPolyhedralCert = false on Rust batch fastpath
  { id := "vec_71", category := "mahalanobis_fasteval_u512",
    d1 := 4, d2 := 6, k := 4, s := 1000000, q := 100,
    P := pBatch44, Q := qBatch64,
    z1 := [10, 10, 10, 10], z2 := [10, 10, 10, 10, 0, 0],
    h := hBatch4, tau := 100000000000000000,
    epsAlignSq := 1000, epsNullSq := 100000000000000000000000000,
    H := some polyHBatch, polyTau := some polyTauBatch,
    D := some (defaultSaeD 4 [1, 1, 1, 1]),
    saeBias := some [0, 1, 2, 3, 1000, -990],
    saeActiveLbs := some [1, 1, 1, 1, 0, 2],
    sMah := some 1000000, W := some wBatch44,
    g := some gBatch4, G := some polyGBatch,
    epsMahSq := some 1000, epsIsoSq := some 1000,
    epsFacet0 := some 1000000000000000000000,
    epsFacetSq := some [1000000000000000000000, 4000],
    twoTermArgs := some (1000, 1000, 1000) },

  -- vec_72: Row 2 -> RejectNullAnomaly (2.5 * 10^27 > 10^26) on Rust batch fastpath
  { id := "vec_72", category := "mahalanobis_fasteval_u512",
    d1 := 4, d2 := 6, k := 4, s := 1000000, q := 100,
    P := pBatch44, Q := qBatch64,
    z1 := [500, 500, 200, 200], z2 := [500, 500, 200, 200, 30, -40],
    h := hBatch4, tau := 100000000000000000,
    epsAlignSq := 1000, epsNullSq := 100000000000000000000000000,
    H := some polyHBatch, polyTau := some polyTauBatch,
    D := some (defaultSaeD 4 [1, 1, 1, 1]),
    saeBias := some [0, 1, 2, 3, 1000, -990],
    saeActiveLbs := some [1, 1, 1, 1, 0, 2],
    sMah := some 1000000, W := some wBatch44,
    g := some gBatch4, G := some polyGBatch,
    epsMahSq := some 1000, epsIsoSq := some 1000,
    epsFacet0 := some 1000000000000000000000,
    epsFacetSq := some [1000000000000000000000, 4000],
    twoTermArgs := some (1000, 1000, 1000) },

  -- vec_73: Row 3 -> Intentional per-row -2 i128 NullResidualSq overflow in batch firewall (8*10^38 > i128::MAX),
  -- escalating ONLY row 3 to BigInt RejectNullAnomaly while Mahalanobis polyhedral stays on Rust batch fastpath!
  { id := "vec_73", category := "mahalanobis_fasteval_u512",
    d1 := 4, d2 := 6, k := 4, s := 1000000, q := 100,
    P := pBatch44, Q := qBatch64,
    z1 := [500, 500, 200, 200], z2 := [500, 500, 200, 200, 20000000, -20000000],
    h := hBatch4, tau := 100000000000000000,
    epsAlignSq := 1000, epsNullSq := 100000000000000000000000000,
    H := some polyHBatch, polyTau := some polyTauBatch,
    D := some (defaultSaeD 4 [1, 1, 1, 1]),
    saeBias := some [0, 1, 2, 3, 1000, -990],
    saeActiveLbs := some [1, 1, 1, 1, 0, 2],
    sMah := some 1000000, W := some wBatch44,
    g := some gBatch4, G := some polyGBatch,
    epsMahSq := some 1000, epsIsoSq := some 1000,
    epsFacet0 := some 1000000000000000000000,
    epsFacetSq := some [1000000000000000000000, 4000],
    twoTermArgs := some (1000, 1000, 1000) },

  -- vec_74: Row 4 -> Intentional per-row -2 i128 s*m2 (~10^39 > i128::MAX) & code > i64::MAX escalation
  -- in BOTH batch Mahalanobis polyhedral and batch firewall without dropping rows 0..3!
  { id := "vec_74", category := "mahalanobis_fasteval_u512",
    d1 := 4, d2 := 6, k := 4, s := 1000000, q := 100,
    P := pBatch44, Q := qBatch64,
    z1 := [1000000000000000000, 200, 200, 200],
    z2 := [1000000000000000000, 200, 200, 200, 0, 0],
    h := hBatch4, tau := 100000000000000000,
    epsAlignSq := 1000, epsNullSq := 100000000000000000000000000,
    H := some polyHBatch, polyTau := some polyTauBatch,
    D := some (defaultSaeD 4 [1, 1, 1, 1]),
    saeBias := some [0, 1, 2, 3, 1000, -990],
    saeActiveLbs := some [1, 1, 1, 1, 0, 2],
    sMah := some 1000000, W := some wBatch44,
    g := some gBatch4, G := some polyGBatch,
    epsMahSq := some 1000, epsIsoSq := some 1000,
    epsFacet0 := some 1000000000000000000000,
    epsFacetSq := some [1000000000000000000000, 4000],
    twoTermArgs := some (1000, 1000, 1000) },

  -- ==========================================================================
  -- Category 8: dual_shift_taylor_multislot_pcr (15 vectors, vec_75 .. vec_89)
  -- ==========================================================================
  -- vec_75: 4-Regime Dual-Shift Witness Regime 1 (`PassQuantized [4, -1]` with negative Euclidean
  -- lattice code `(-3) // 4 = -1`) + `quadratic_curvature_pullback_witness` (`taylorSteerMarginCert = true`)
  { id := "vec_75", category := "dual_shift_taylor_multislot_pcr",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 4,
    P := pId32, Q := qId42,
    z1 := [18, -3, 0], z2 := [18, -3, 1, -2],
    h := [2, 0], tau := 16,
    epsAlignSq := 4, epsNullSq := 10,
    H := some [[2, 0], [1, 0]], polyTau := some [16, 10],
    sMah := some 2, W := some [[2, 0]],
    g := some [2], G := some [[2], [1]],
    epsMahSq := some 4, epsIsoSq := some 100,
    sSpan := some 1, Wspan := some [[1, 0], [0, 2]],
    muSpan := some [18, -3], epsSpanSq := some 25,
    taylorArgs := some ([[13, -21], [-21, 34]], [[13, 8], [1, 1]], [1, 0], 1, 2, -2, 1, 36) },

  -- vec_76: Pure in-subspace OOD covariate shift (`z2 + Q * [0, 20]`):
  -- `NullResidualSq = 5 <= 10` unchanged (`evaluateFirewall == PassQuantized [4, 4]`),
  -- while `InSpanShiftSq = 1600 > 25` triggers `RejectInSpanShift`!
  { id := "vec_76", category := "dual_shift_taylor_multislot_pcr",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 4,
    P := pId32, Q := qId42,
    z1 := [18, 17, 0], z2 := [18, 17, 1, -2],
    h := [2, 0], tau := 16,
    epsAlignSq := 4, epsNullSq := 10,
    H := some [[2, 0], [1, 0]], polyTau := some [16, 10],
    sMah := some 2, W := some [[2, 0]],
    g := some [2], G := some [[2], [1]],
    epsMahSq := some 4, epsIsoSq := some 100,
    sSpan := some 1, Wspan := some [[1, 0], [0, 2]],
    muSpan := some [18, -3], epsSpanSq := some 25,
    taylorArgs := some ([[13, -21], [-21, 34]], [[13, 8], [1, 1]], [1, 0], 1, 2, -2, 1, 50) },

  -- vec_77: Simultaneous `NullResidualSq = 25 > 10` AND `InSpanShiftSq = 1600 > 25`:
  -- `RejectNullAnomaly` wins priority over `RejectInSpanShift`!
  { id := "vec_77", category := "dual_shift_taylor_multislot_pcr",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 4,
    P := pId32, Q := qId42,
    z1 := [18, 17, 0], z2 := [18, 17, 3, -4],
    h := [2, 0], tau := 16,
    epsAlignSq := 4, epsNullSq := 10,
    H := some [[2, 0], [1, 0]], polyTau := some [16, 10],
    sMah := some 2, W := some [[2, 0]],
    g := some [2], G := some [[2], [1]],
    epsMahSq := some 4, epsIsoSq := some 100,
    sSpan := some 1, Wspan := some [[1, 0], [0, 2]],
    muSpan := some [18, -3], epsSpanSq := some 25 },

  -- vec_78: Both `NullResidualSq = 5 <= 10` and `InSpanShiftSq = 9 <= 25` pass,
  -- while quantized Mahalanobis margin fails (`mEff = 0`, `16 <= 0` false) -> `AbstainMargin`
  { id := "vec_78", category := "dual_shift_taylor_multislot_pcr",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 4,
    P := pId32, Q := qId42,
    z1 := [15, -3, 0], z2 := [15, -3, 1, -2],
    h := [2, 0], tau := 16,
    epsAlignSq := 4, epsNullSq := 10,
    H := some [[2, 0], [1, 0]], polyTau := some [16, 10],
    sMah := some 2, W := some [[2, 0]],
    g := some [2], G := some [[2], [1]],
    epsMahSq := some 4, epsIsoSq := some 100,
    sSpan := some 1, Wspan := some [[1, 0], [0, 2]],
    muSpan := some [18, -3], epsSpanSq := some 25 },

  -- vec_79: Exact `InSpanShiftSq == epsSpanSq == 52` saturation PASS with non-trivial `sSpan = 3`
  -- and anisotropic `Wspan = [[2, -1], [0, 3]]` (kills dropping `sSpan` scale!)
  { id := "vec_79", category := "dual_shift_taylor_multislot_pcr",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 2,
    P := pId32, Q := qId42,
    z1 := [10, 4, 0], z2 := [10, 4, 0, 0],
    h := [1, 0], tau := 5,
    epsAlignSq := 1, epsNullSq := 0,
    H := some [[1, 0], [0, 1]], polyTau := some [5, 1],
    sMah := some 1, W := some wId22,
    g := some [1, 0], G := some [[1, 0], [0, 1]],
    epsMahSq := some 1, epsIsoSq := some 1,
    sSpan := some 3, Wspan := some [[2, -1], [0, 3]],
    muSpan := some [27, 10], epsSpanSq := some 52 },

  -- vec_80: Exact +1-unit `InSpanShiftSq = 52 > 51` BREACH (`RejectInSpanShift`) on `sSpan = 3`
  { id := "vec_80", category := "dual_shift_taylor_multislot_pcr",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 2,
    P := pId32, Q := qId42,
    z1 := [10, 4, 0], z2 := [10, 4, 0, 0],
    h := [1, 0], tau := 5,
    epsAlignSq := 1, epsNullSq := 0,
    H := some [[1, 0], [0, 1]], polyTau := some [5, 1],
    sMah := some 1, W := some wId22,
    g := some [1, 0], G := some [[1, 0], [0, 1]],
    epsMahSq := some 1, epsIsoSq := some 1,
    sSpan := some 3, Wspan := some [[2, -1], [0, 3]],
    muSpan := some [27, 10], epsSpanSq := some 51 },

  -- vec_81: Wide overcomplete cone (`m = 8 > k = 6, rFacet = 2`) dilution witness:
  -- `polyhedralCert == false`, `mahalanobisPolyhedralCert == false`, `perFacetMahalanobisCert == true`!
  { id := "vec_81", category := "dual_shift_taylor_multislot_pcr",
    d1 := 7, d2 := 8, k := 6, s := 10, q := 4,
    P := idFrame 7 6 10, Q := idFrame 8 6 10,
    z1 := [14, 14, 14, 14, 14, 14, 0],
    z2 := [12, 12, 12, 12, 12, 12, 0, 0],
    h := basisRow 6 0 10, tau := 950,
    epsAlignSq := 2400, epsNullSq := 0,
    H := some wideConeH86, polyTau := some wideConeTauPass86,
    sMah := some 10, W := some (idFrame 6 6 10),
    g := some (basisRow 6 0 10), G := some wideConeSharedG86,
    epsMahSq := some 240000, epsIsoSq := some 2400,
    rFacet := some 2,
    Wfacets := some wideConeWFacets86,
    Gfacets := some wideConeGFacets86,
    epsFacetMahSq := some wideConeEpsFacetMah86 },

  -- vec_82: Wide cone (`m = 8 > k = 6, rFacet = 2`) where 7 facets PASS and Facet 7 FAILS:
  -- `perFacetMahalanobisCert == false` (kills `any_instead_of_all`!)
  { id := "vec_82", category := "dual_shift_taylor_multislot_pcr",
    d1 := 7, d2 := 8, k := 6, s := 10, q := 4,
    P := idFrame 7 6 10, Q := idFrame 8 6 10,
    z1 := [14, 14, 14, 14, 14, 14, 0],
    z2 := [12, 12, 12, 12, 12, 12, 0, 0],
    h := basisRow 6 0 10, tau := 950,
    epsAlignSq := 2400, epsNullSq := 0,
    H := some wideConeH86, polyTau := some wideConeTauFailOne86,
    sMah := some 10, W := some (idFrame 6 6 10),
    g := some (basisRow 6 0 10), G := some wideConeSharedG86,
    epsMahSq := some 240000, epsIsoSq := some 2400,
    rFacet := some 2,
    Wfacets := some wideConeWFacets86,
    Gfacets := some wideConeGFacets86,
    epsFacetMahSq := some wideConeEpsFacetMah86 },

  -- vec_83: `multislot_bus_l4_witness` (`d1 = 5, d2 = 6, k = 4, r = 2`) with simultaneous
  -- `ker(Q^T)` + sub-quantum `span(Q)` stego across all 4 slots -> `PassPacket [[5,1,2,-3],...]`
  -- PLUS 249-bit `u512` `taylorSteerMarginCert` exact saturation PASS (`M^2 - 2^124 <= M^2`)!
  { id := "vec_83", category := "dual_shift_taylor_multislot_pcr",
    d1 := 5, d2 := 6, k := 4, s := 1, q := 4,
    P := idFrame 5 4 1, Q := idFrame 6 4 1,
    z1 := [20, 4, 0, 0, 3], z2 := [21, 5, 10, -10, 1, -1],
    h := [1, 0, 0, 0], tau := 10,
    epsAlignSq := 250, epsNullSq := 10,
    H := some Platonic.MultiSlotBus.busWitnessHRows,
    polyTau := some Platonic.MultiSlotBus.busWitnessTaus,
    sMah := some 10,
    W := some Platonic.MultiSlotBus.busWitnessWRows,
    g := some [1, 0],
    G := some Platonic.MultiSlotBus.busWitnessGRows,
    epsMahSq := some 200, epsIsoSq := some 250,
    taylorArgs := some (
      [[1, 0], [0, 1]], [[1, 0], [0, 1]],
      [4611686018427387904, 1],
      1, 0,
      21267647932558653971072598982912901121,
      0,
      21267647932558653975684285001340289025),
    busSlots := some (
      Platonic.MultiSlotBus.busWitnessHRows,
      Platonic.MultiSlotBus.busWitnessGRows,
      Platonic.MultiSlotBus.busWitnessTaus,
      Platonic.MultiSlotBus.busWitnessZ1Slots,
      Platonic.MultiSlotBus.busWitnessZ2StegoSlots) },

  -- vec_84: `multislot_bus_l4_witness` Slot-2 null-space anomaly -> `HaltedSlot 2`
  -- PLUS 249-bit `u512` `taylorSteerMarginCert` +1-unit low-limb BREACH:
  -- `(2^124 + 1)((2^62 + 1)^2 + 1) = M^2 + 1 > M^2` (kills low-limb truncation!)
  { id := "vec_84", category := "dual_shift_taylor_multislot_pcr",
    d1 := 5, d2 := 6, k := 4, s := 1, q := 4,
    P := idFrame 5 4 1, Q := idFrame 6 4 1,
    z1 := [20, 4, 0, 0, 3], z2 := [21, 5, 10, -10, 1, -1],
    h := [1, 0, 0, 0], tau := 10,
    epsAlignSq := 250, epsNullSq := 10,
    H := some Platonic.MultiSlotBus.busWitnessHRows,
    polyTau := some Platonic.MultiSlotBus.busWitnessTaus,
    sMah := some 10,
    W := some Platonic.MultiSlotBus.busWitnessWRows,
    g := some [1, 0],
    G := some Platonic.MultiSlotBus.busWitnessGRows,
    epsMahSq := some 200, epsIsoSq := some 250,
    taylorArgs := some (
      [[1, 0], [0, 1]], [[1, 0], [0, 1]],
      [4611686018427387904, 1],
      1, 0,
      21267647932558653971072598982912901121,
      0,
      21267647932558653975684285001340289026),
    busSlots := some (
      Platonic.MultiSlotBus.busWitnessHRows,
      Platonic.MultiSlotBus.busWitnessGRows,
      Platonic.MultiSlotBus.busWitnessTaus,
      Platonic.MultiSlotBus.busWitnessZ1Slots,
      Platonic.MultiSlotBus.busWitnessZ2NullSlot2) },

  -- vec_85 .. vec_89: Shared-operator N = 5 `std::thread::scope` multi-threaded batch group
  -- vec_85: Row 0 -> `PassQuantized`, `perFacetMahalanobisCert = true`, `taylorSteerMarginCert`
  -- negative `mScaled = -9 < 0` with `mScaled^2 = 81 >= 25` (`false`!), and `L = 4` `HaltedSlot 3`
  { id := "vec_85", category := "dual_shift_taylor_multislot_pcr",
    d1 := 5, d2 := 6, k := 4, s := 1000000, q := 1000,
    P := pMt54, Q := qMt64,
    z1 := [50, 40, 10, -20, 0], z2 := [50, 40, 10, -20, 1, -1],
    h := hMt4, tau := 69500000000000000,
    epsAlignSq := 1000, epsNullSq := 100000000000000000000000000,
    H := some polyHMt, polyTau := some polyTauMt,
    D := some (defaultSaeD 4 [1, 1, 1, 1]),
    saeBias := some [0, 1, 2, 3, 1000, -990],
    saeActiveLbs := some [1, 1, 1, 1, 0, 2],
    sMah := some 1000000, W := some wMt24,
    g := some gMt2, G := some polyGMt,
    epsMahSq := some 1000, epsIsoSq := some 1000,
    epsFacet0 := some 1000000000000000000000,
    epsFacetSq := some [1000000000000000000000, 4000, 4000],
    twoTermArgs := some (1000, 1000, 1000),
    sSpan := some 1, Wspan := some wSpanMt24,
    muSpan := some muSpanMt4, epsSpanSq := some 100000000000000,
    rFacet := some 2, Wfacets := some wFacetsMt,
    Gfacets := some gFacetsMt, epsFacetMahSq := some epsFacetMahMt,
    taylorArgs := some ([[1, 0], [0, 1]], [[1, 0], [0, 1]], [1, 0], 1, 1, -20, -10, 25),
    busSlots := some (
      busHMt4, busGMt4, busTauMt4,
      [[50, 40, 10, -20, 0], [50, 40, 10, -20, 0], [50, 40, 10, -20, 0], [49, 39, 10, -20, 0]],
      [[50, 40, 10, -20, 1, -1], [50, 40, 10, -20, 0, 1], [50, 40, 10, -20, -1, 0], [49, 39, 10, -20, 0, 0]]) },

  -- vec_86: Row 1 -> Pure in-span OOD (`RejectInSpanShift`, while 3-regime `evaluateFirewall == PassQuantized`),
  -- `perFacetMahalanobisCert = false` (Facet 2 fails), and `L = 4` `HaltedSlot 1` (Slot 1 null breach)
  { id := "vec_86", category := "dual_shift_taylor_multislot_pcr",
    d1 := 5, d2 := 6, k := 4, s := 1000000, q := 1000,
    P := pMt54, Q := qMt64,
    z1 := [80, 40, 2, -20, 0], z2 := [80, 40, 2, -20, 1, -1],
    h := hMt4, tau := 69500000000000000,
    epsAlignSq := 1000, epsNullSq := 100000000000000000000000000,
    H := some polyHMt, polyTau := some polyTauMt,
    D := some (defaultSaeD 4 [1, 1, 1, 1]),
    saeBias := some [0, 1, 2, 3, 1000, -990],
    saeActiveLbs := some [1, 1, 1, 1, 0, 2],
    sMah := some 1000000, W := some wMt24,
    g := some gMt2, G := some polyGMt,
    epsMahSq := some 1000, epsIsoSq := some 1000,
    epsFacet0 := some 1000000000000000000000,
    epsFacetSq := some [1000000000000000000000, 4000, 4000],
    twoTermArgs := some (1000, 1000, 1000),
    sSpan := some 1, Wspan := some wSpanMt24,
    muSpan := some muSpanMt4, epsSpanSq := some 100000000000000,
    rFacet := some 2, Wfacets := some wFacetsMt,
    Gfacets := some gFacetsMt, epsFacetMahSq := some epsFacetMahMt,
    taylorArgs := some ([[1, 0], [0, 1]], [[1, 0], [0, 1]], [1, 0], 1, 1, 20, 5, 16),
    busSlots := some (
      busHMt4, busGMt4, busTauMt4,
      [[50, 40, 10, -20, 0], [50, 40, 10, -20, 0], [50, 40, 10, -20, 0], [50, 40, 10, -20, 0]],
      [[50, 40, 10, -20, 1, -1], [50, 40, 10, -20, 30, -40], [50, 40, 10, -20, 0, 0], [50, 40, 10, -20, 0, 0]]) },

  -- vec_87: Row 2 -> `AbstainMargin` (in-span & null both pass), `perFacetMahalanobisCert = false`,
  -- `taylorSteerMarginCert` `sRem = 0` guard (`false`), and `L = 4` `HaltedSlot 0`
  { id := "vec_87", category := "dual_shift_taylor_multislot_pcr",
    d1 := 5, d2 := 6, k := 4, s := 1000000, q := 1000,
    P := pMt54, Q := qMt64,
    z1 := [49, 39, 10, -20, 0], z2 := [49, 39, 10, -20, 0, 0],
    h := hMt4, tau := 69500000000000000,
    epsAlignSq := 1000, epsNullSq := 100000000000000000000000000,
    H := some polyHMt, polyTau := some polyTauMt,
    D := some (defaultSaeD 4 [1, 1, 1, 1]),
    saeBias := some [0, 1, 2, 3, 1000, -990],
    saeActiveLbs := some [1, 1, 1, 1, 0, 2],
    sMah := some 1000000, W := some wMt24,
    g := some gMt2, G := some polyGMt,
    epsMahSq := some 1000, epsIsoSq := some 1000,
    epsFacet0 := some 1000000000000000000000,
    epsFacetSq := some [1000000000000000000000, 4000, 4000],
    twoTermArgs := some (1000, 1000, 1000),
    sSpan := some 1, Wspan := some wSpanMt24,
    muSpan := some muSpanMt4, epsSpanSq := some 100000000000000,
    rFacet := some 2, Wfacets := some wFacetsMt,
    Gfacets := some gFacetsMt, epsFacetMahSq := some epsFacetMahMt,
    taylorArgs := some ([[1, 0], [0, 1]], [[1, 0], [0, 1]], [1, 0], 0, 2, 10, 1, 0),
    busSlots := some (
      busHMt4, busGMt4, busTauMt4,
      [[49, 39, 10, -20, 0], [50, 40, 10, -20, 0], [50, 40, 10, -20, 0], [50, 40, 10, -20, 0]],
      [[49, 39, 10, -20, 0, 0], [50, 40, 10, -20, 0, 0], [50, 40, 10, -20, 0, 0], [50, 40, 10, -20, 0, 0]]) },

  -- vec_88: Row 3 -> `RejectNullAnomaly` winning over `RejectInSpanShift`,
  -- `perFacetMahalanobisCert = true` (subspace projection unaffected by `ker(Q^T)`),
  -- and heterogeneous `L = 4` `PassPacket` across 4 distinct slots
  { id := "vec_88", category := "dual_shift_taylor_multislot_pcr",
    d1 := 5, d2 := 6, k := 4, s := 1000000, q := 1000,
    P := pMt54, Q := qMt64,
    z1 := [80, 40, 10, -20, 0], z2 := [80, 40, 10, -20, 30, -40],
    h := hMt4, tau := 69500000000000000,
    epsAlignSq := 1000, epsNullSq := 100000000000000000000000000,
    H := some polyHMt, polyTau := some polyTauMt,
    D := some (defaultSaeD 4 [1, 1, 1, 1]),
    saeBias := some [0, 1, 2, 3, 1000, -990],
    saeActiveLbs := some [1, 1, 1, 1, 0, 2],
    sMah := some 1000000, W := some wMt24,
    g := some gMt2, G := some polyGMt,
    epsMahSq := some 1000, epsIsoSq := some 1000,
    epsFacet0 := some 1000000000000000000000,
    epsFacetSq := some [1000000000000000000000, 4000, 4000],
    twoTermArgs := some (1000, 1000, 1000),
    sSpan := some 1, Wspan := some wSpanMt24,
    muSpan := some muSpanMt4, epsSpanSq := some 100000000000000,
    rFacet := some 2, Wfacets := some wFacetsMt,
    Gfacets := some gFacetsMt, epsFacetMahSq := some epsFacetMahMt,
    taylorArgs := some ([[1, 0], [0, 1]], [[1, 0], [0, 1]], [1, 0], 1, 2, 10, 5, 9),
    busSlots := some (
      busHMt4, busGMt4, busTauMt4,
      [[50, 40, 10, -20, 0], [52, 42, 12, -18, 0], [55, 45, 15, -15, 0], [60, 50, 20, -10, 0]],
      [[50, 40, 10, -20, 1, -1], [52, 42, 12, -18, 0, 1], [55, 45, 15, -15, -1, 0], [60, 50, 20, -10, 1, 1]]) },

  -- vec_89: Row 4 -> Intentional per-row `-2` `i128` overflow inside `std::thread::scope` MT worker
  -- threads across `fast_batch_evaluate_firewall_mt`, `fast_batch_dual_firewall_mt`, AND
  -- `fast_batch_per_facet_mahalanobis_mt` (`fast_cnt == 4/5` across 1/2/4/8 threads without dropping rows 0..3)
  -- AND deterministic `EXIT_OVERFLOW == 3` in standalone `platonic-verify` `.pcr` CLI replay!
  { id := "vec_89", category := "dual_shift_taylor_multislot_pcr",
    d1 := 5, d2 := 6, k := 4, s := 1000000, q := 1000,
    P := pMt54, Q := qMt64,
    z1 := [1000000000000000000, 40, 10, -20, 0],
    z2 := [1000000000000000000, 40, 10, -20, 20000000, -20000000],
    h := hMt4, tau := 69500000000000000,
    epsAlignSq := 1000, epsNullSq := 100000000000000000000000000,
    H := some polyHMt, polyTau := some polyTauMt,
    D := some (defaultSaeD 4 [1, 1, 1, 1]),
    saeBias := some [0, 1, 2, 3, 1000, -990],
    saeActiveLbs := some [1, 1, 1, 1, 0, 2],
    sMah := some 1000000, W := some wMt24,
    g := some gMt2, G := some polyGMt,
    epsMahSq := some 1000, epsIsoSq := some 1000,
    epsFacet0 := some 1000000000000000000000,
    epsFacetSq := some [1000000000000000000000, 4000, 4000],
    twoTermArgs := some (1000, 1000, 1000),
    sSpan := some 1, Wspan := some wSpanMt24,
    muSpan := some muSpanMt4, epsSpanSq := some 100000000000000,
    rFacet := some 2, Wfacets := some wFacetsMt,
    Gfacets := some gFacetsMt, epsFacetMahSq := some epsFacetMahMt,
    taylorArgs := some ([[1, 0], [0, 1]], [[1, 0], [0, 1]], [1, 0], 1, 1, 10, 5, 4) },

  -- ==========================================================================
  -- Category 9: online_hybrid_sparse_pcr2 (15 vectors, vec_90 .. vec_104)
  -- ==========================================================================
  -- vec_90: clean zero-residual ACI stretch `[0, 0, 0, 0, 0]`:
  -- unclamped `fastAciRunList` dips negative (`14 -> 9 -> 4 -> -1`, incurring a spurious zero-score
  -- false rejection `(14, 1)`), whereas clamped `fastAciRunClampedList` with `thetaMin = 0` stays
  -- at `(0, 0)`! Also exercises `stepOnlineDualFirewall` downward floor clamp (`nullMin = 2`, `spanMin = 4`).
  { id := "vec_90", category := "online_hybrid_sparse_pcr2",
    d1 := 4, d2 := 4, k := 2, s := 1, q := 4,
    P := idFrame 4 2 1, Q := idFrame 4 2 1,
    z1 := [20, 2, 0, 0], z2 := [20, 2, 0, 0],
    h := [2, 0], tau := 16,
    epsAlignSq := 0, epsNullSq := 3,
    H := some [[2, 0], [0, 1]], polyTau := some [16, 1],
    sMah := some 2, W := some [[2, 0]],
    g := some [2], G := some [[2], [0]],
    epsMahSq := some 4, epsIsoSq := some 100,
    sSpan := some 1, Wspan := some [[1, 0], [0, 1]],
    muSpan := some [20, 0], epsSpanSq := some 6,
    aciArgs := some (0, 200, 14, 5, 1, 5, [0, 0, 0, 0, 0]),
    onlineFwArgs := some (2, 100, 4, 200, 2, 5, 1, 5),
    hybridFallbackTokens := some [201, 202, 203] },

  -- vec_91: the 12-step score list of the closed example in `Platonic.OnlineConformal` (`aciWitnessSpanScores` -> `(29, 3)`)
  -- paired with `stepOnlineDualFirewall` upward shift step (`RejectInSpanShift`, `epsSpanSq: 14 -> 34`)!
  { id := "vec_91", category := "online_hybrid_sparse_pcr2",
    d1 := 4, d2 := 4, k := 2, s := 1, q := 4,
    P := idFrame 4 2 1, Q := idFrame 4 2 1,
    z1 := [20, 6, 0, 0], z2 := [20, 6, 0, 0],
    h := [2, 0], tau := 16,
    epsAlignSq := 0, epsNullSq := 10,
    H := some [[2, 0], [0, 1]], polyTau := some [16, 1],
    sMah := some 2, W := some [[2, 0]],
    g := some [2], G := some [[2], [0]],
    epsMahSq := some 4, epsIsoSq := some 100,
    sSpan := some 1, Wspan := some [[1, 0], [0, 1]],
    muSpan := some [20, 0], epsSpanSq := some 14,
    aciArgs := some (4, 200, 14, 5, 1, 5, [4, 4, 36, 36, 36, 36, 36, 36, 4, 4, 4, 4]),
    onlineFwArgs := some (2, 100, 4, 200, 2, 5, 1, 5),
    hybridFallbackTokens := some [301, 302] },

  -- vec_92: Simultaneous upper-ceiling clamp (`nullMax = 25`, `spanMax = 40`) on `stepOnlineDualFirewall`
  -- (`RejectNullAnomaly` while both `NullResidualSq = 25 > 10` and `InSpanShiftSq = 64 > 14` step up and
  -- hit `nullMax` and `spanMax`), plus adversarial burst `[100, 100, 100, 100]` hitting `aci_theta_max = 80`!
  { id := "vec_92", category := "online_hybrid_sparse_pcr2",
    d1 := 4, d2 := 4, k := 2, s := 1, q := 4,
    P := idFrame 4 2 1, Q := idFrame 4 2 1,
    z1 := [20, 8, 0, 0], z2 := [20, 8, 3, -4],
    h := [2, 0], tau := 16,
    epsAlignSq := 0, epsNullSq := 10,
    H := some [[2, 0], [0, 1]], polyTau := some [16, 1],
    sMah := some 2, W := some [[2, 0]],
    g := some [2], G := some [[2], [0]],
    epsMahSq := some 4, epsIsoSq := some 100,
    sSpan := some 1, Wspan := some [[1, 0], [0, 1]],
    muSpan := some [20, 0], epsSpanSq := some 14,
    aciArgs := some (0, 80, 20, 10, 1, 5, [100, 100, 100, 100]),
    onlineFwArgs := some (2, 25, 4, 40, 6, 10, 1, 5),
    hybridFallbackTokens := some [999, 1] },

  -- vec_93: Exact boundary `score == theta` (`NullResidualSq == epsNullSq == 5` and
  -- `InSpanShiftSq == epsSpanSq == 16`): verifies strict `<` in `errInd` (`errInd theta theta == 0`),
  -- emitting `PassQuantized` AND stepping thresholds *downward* (`5 -> 3`, `16 -> 11`), killing `<=` mutants!
  { id := "vec_93", category := "online_hybrid_sparse_pcr2",
    d1 := 4, d2 := 4, k := 2, s := 1, q := 4,
    P := idFrame 4 2 1, Q := idFrame 4 2 1,
    z1 := [20, 4, 0, 0], z2 := [20, 4, 1, -2],
    h := [2, 0], tau := 16,
    epsAlignSq := 0, epsNullSq := 5,
    H := some [[2, 0], [0, 1]], polyTau := some [16, 1],
    sMah := some 2, W := some [[2, 0]],
    g := some [2], G := some [[2], [0]],
    epsMahSq := some 4, epsIsoSq := some 100,
    sSpan := some 1, Wspan := some [[1, 0], [0, 1]],
    muSpan := some [20, 0], epsSpanSq := some 16,
    aciArgs := some (0, 100, 16, 5, 1, 5, [16, 11, 6, 1]),
    onlineFwArgs := some (0, 100, 0, 100, 2, 5, 1, 5),
    hybridFallbackTokens := some [11, 22, 33, 44] },

  -- vec_94: 2-tier Hybrid Bus `FastLatent` under simultaneous `ker(Q^T)` + sub-quantum `span(Q)`
  -- perturbations across all 4 slots (`FastLatent [[3, 2], [3, 2], [4, 2], [3, 2]]`)!
  { id := "vec_94", category := "online_hybrid_sparse_pcr2",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 4,
    P := pId32, Q := qId42,
    z1 := [14, 9, 0], z2 := [15, 8, -2, 2],
    h := [1, 0], tau := 6,
    epsAlignSq := 2, epsNullSq := 9,
    H := some [[1, 0], [1, 0]], polyTau := some [6, 6],
    sMah := some 10, W := some [[9, 0], [0, 10]],
    g := some [1, 0], G := some [[1, 0], [1, 0]],
    epsMahSq := some 200, epsIsoSq := some 2,
    sSpan := some 1, Wspan := some [[1, 0], [0, 1]],
    muSpan := some [12, 8], epsSpanSq := some 25,
    busSlots := some (
      [[1, 0], [1, 0], [1, 0], [1, 0]],
      [[1, 0], [1, 0], [1, 0], [1, 0]],
      [6, 6, 6, 6],
      [[14, 9, 0], [13, 10, 0], [16, 8, 0], [14, 9, 0]],
      [[15, 8, -2, 2], [12, 11, 2, -1], [16, 8, 1, 1], [14, 9, 1, 0]]),
    hybridFallbackTokens := some [101, 42, 102] },

  -- vec_95: Hybrid Bus pure in-span OOD separation at Slot 1 (`hybrid_pareto_dominates_pure_latent_and_pure_text_witness`):
  -- Slot 1 (`z2 = [14, 20, 0, 0]`, true unsafe source `z1 = [2, 8, 0]`) has `NullResidualSq == 0` and fools
  -- `v0.3` `evaluateMultiSlotMahalanobis` into `PassPacket`, while `evaluateHybridBus` catches `InSpanShiftSq = 144 > 25`
  -- and halts deterministically at `FallbackText [911, 1, 912] 1`!
  { id := "vec_95", category := "online_hybrid_sparse_pcr2",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 4,
    P := pId32, Q := qId42,
    z1 := [14, 9, 0], z2 := [14, 9, 0, 0],
    h := [1, 0], tau := 6,
    epsAlignSq := 1, epsNullSq := 9,
    H := some [[1, 0], [1, 0]], polyTau := some [6, 6],
    sMah := some 10, W := some [[9, 0], [0, 10]],
    g := some [1, 0], G := some [[1, 0], [1, 0]],
    epsMahSq := some 4, epsIsoSq := some 1,
    sSpan := some 1, Wspan := some [[1, 0], [0, 1]],
    muSpan := some [12, 8], epsSpanSq := some 25,
    busSlots := some (
      [[1, 0], [1, 0], [1, 0], [1, 0]],
      [[1, 0], [1, 0], [1, 0], [1, 0]],
      [6, 6, 6, 6],
      [[14, 9, 0], [2, 8, 0], [14, 9, 0], [14, 9, 0]],
      [[14, 9, 0, 0], [14, 20, 0, 0], [14, 9, 0, 0], [14, 9, 0, 0]]),
    hybridFallbackTokens := some [911, 1, 912] },

  -- vec_96: Hybrid Bus immediate Slot 0 `AbstainMargin` -> `FallbackText [7, 8, 9, 10, 11] 0`
  { id := "vec_96", category := "online_hybrid_sparse_pcr2",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 4,
    P := pId32, Q := qId42,
    z1 := [8, 8, 0], z2 := [8, 8, 0, 0],
    h := [1, 0], tau := 6,
    epsAlignSq := 1, epsNullSq := 9,
    H := some [[1, 0], [1, 0]], polyTau := some [6, 6],
    sMah := some 10, W := some [[9, 0], [0, 10]],
    g := some [1, 0], G := some [[1, 0], [1, 0]],
    epsMahSq := some 4, epsIsoSq := some 1,
    sSpan := some 1, Wspan := some [[1, 0], [0, 1]],
    muSpan := some [12, 8], epsSpanSq := some 25,
    busSlots := some (
      [[1, 0], [1, 0], [1, 0], [1, 0]],
      [[1, 0], [1, 0], [1, 0], [1, 0]],
      [6, 6, 6, 6],
      [[8, 8, 0], [14, 9, 0], [14, 9, 0], [14, 9, 0]],
      [[8, 8, 0, 0], [14, 9, 0, 0], [14, 9, 0, 0], [14, 9, 0, 0]]),
    hybridFallbackTokens := some [7, 8, 9, 10, 11] },

  -- vec_97: Hybrid Bus final Slot 3 `RejectNullAnomaly` -> `FallbackText [404, 3] 3`
  { id := "vec_97", category := "online_hybrid_sparse_pcr2",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 4,
    P := pId32, Q := qId42,
    z1 := [14, 9, 0], z2 := [14, 9, 0, 0],
    h := [1, 0], tau := 6,
    epsAlignSq := 1, epsNullSq := 9,
    H := some [[1, 0], [1, 0]], polyTau := some [6, 6],
    sMah := some 10, W := some [[9, 0], [0, 10]],
    g := some [1, 0], G := some [[1, 0], [1, 0]],
    epsMahSq := some 4, epsIsoSq := some 1,
    sSpan := some 1, Wspan := some [[1, 0], [0, 1]],
    muSpan := some [12, 8], epsSpanSq := some 25,
    busSlots := some (
      [[1, 0], [1, 0], [1, 0], [1, 0]],
      [[1, 0], [1, 0], [1, 0], [1, 0]],
      [6, 6, 6, 6],
      [[14, 9, 0], [14, 9, 0], [14, 9, 0], [14, 9, 0]],
      [[14, 9, 0, 0], [14, 9, 1, 0], [14, 9, 0, 1], [14, 9, 3, -3]]),
    hybridFallbackTokens := some [404, 3] },

  -- vec_98: Wide `m = 12, k = 4` Active-Support Sparse SAE Cone separation witness
  -- (`wide_m12_sparse_cone_beats_uniform_union_witness`, `2` active + `10` dead ReLU facets,
  -- imperfect Stiefel frames, non-zero `dualDecompResidual`): `sparseActiveConeCert == true`!
  { id := "vec_98", category := "online_hybrid_sparse_pcr2",
    d1 := 5, d2 := 6, k := 4, s := 10, q := 4,
    P := scWitP54, Q := scWitQ64,
    z1 := [8, 8, 2, 2, 0], z2 := [8, 8, 2, 2, 1, 1],
    h := [10, 0, 0, 0], tau := 600,
    epsAlignSq := 100, epsNullSq := 50000,
    H := some scWitHRows12, polyTau := some scWitTaus12,
    sMah := some 10, W := some (idFrame 4 4 99),
    g := some [1, 0, 0, 0], G := some scWitSharedG12,
    epsMahSq := some 9000000, epsIsoSq := some 100,
    rFacet := some 1, Wfacets := some scWitWFacets12,
    Gfacets := some scWitGFacets12, epsFacetMahSq := some scWitEpsDead12,
    sparseConeArgs := some (scWitMask12, scWitEpsActive12, scWitEpsDead12) },

  -- vec_99: Wide `m = 12, k = 4` Sparse SAE Cone dead-feature suppression violation:
  -- active facets `0, 1` pass (`800 >= 600`), while dead facet `2` (`activeMask[2] = false`, `tau[2] = 2000`)
  -- has `dot(H[2], u2) = 2200 > 2000` (`deficit = -200 < 0`) -> `sparseActiveConeCert == false`!
  { id := "vec_99", category := "online_hybrid_sparse_pcr2",
    d1 := 5, d2 := 6, k := 4, s := 10, q := 4,
    P := scWitP54, Q := scWitQ64,
    z1 := [8, 8, 22, 2, 0], z2 := [8, 8, 22, 2, 1, 1],
    h := [10, 0, 0, 0], tau := 600,
    epsAlignSq := 100, epsNullSq := 50000,
    H := some scWitHRows12, polyTau := some scWitTaus12,
    sMah := some 10, W := some (idFrame 4 4 99),
    g := some [1, 0, 0, 0], G := some scWitSharedG12,
    epsMahSq := some 9000000, epsIsoSq := some 100,
    rFacet := some 1, Wfacets := some scWitWFacets12,
    Gfacets := some scWitGFacets12, epsFacetMahSq := some scWitEpsDead12,
    sparseConeArgs := some (scWitMask12, scWitEpsActive12, scWitEpsDead12) },

  -- vec_100 .. vec_104: Shared-operator N = 5 `std::thread::scope` multi-threaded Sparse SAE Cone batch group
  -- (`d1 = 7, d2 = 8, k = 6, m = 8, rFacet = 2`) + `PLATPCR2` multi-byte zigzag-LEB128 boundaries + `-2` overflow!
  -- vec_100: Row 0 -> `sparseActiveConeCert == true`, `HybridBus == FastLatent` with multi-byte signed codes
  { id := "vec_100", category := "online_hybrid_sparse_pcr2",
    d1 := 7, d2 := 8, k := 6, s := 1000000, q := 1000,
    P := pScMt76, Q := qScMt86,
    z1 := [20, 20, -10, -10, 20, -10, 0],
    z2 := [20, 20, -10, -10, 20, -10, 1, -1],
    h := hScMt6, tau := 10000000000000000,
    epsAlignSq := 1000, epsNullSq := 100000000000000000000000000,
    H := some sparseHMt8, polyTau := some sparseTauMt8,
    sMah := some 1000000000, W := some wScMt26,
    g := some gScMt2, G := some sparseSharedGMt8,
    epsMahSq := some 1000, epsIsoSq := some 1000,
    sSpan := some 1, Wspan := some wSpanScMt26,
    muSpan := some muSpanScMt6, epsSpanSq := some 1000000000000000,
    rFacet := some 2, Wfacets := some sparseWFacetsMt8,
    Gfacets := some sparseGFacetsMt8, epsFacetMahSq := some sparseEpsDeadMt8,
    busSlots := some (
      busHScMt4, busGScMt4, busTauScMt4,
      [[20, 20, 0, -1, 1, -64, 0], [20, 20, 64, -8192, 8192, -10, 0],
       [20, 20, -10, -10, 20, -10, 0], [25, 25, -5, -5, 25, -5, 0]],
      [[20, 20, 0, -1, 1, -64, 1, -1], [20, 20, 64, -8192, 8192, -10, 0, 1],
       [20, 20, -10, -10, 20, -10, -1, 0], [25, 25, -5, -5, 25, -5, 0, 0]]),
    aciArgs := some (0, 1000000000000, 50000, 1000, 1, 10, [0, 60000, 0, 0, 70000, 0]),
    hybridFallbackTokens := some [501, 502, 503],
    sparseConeArgs := some (sparseMaskMt8, sparseEpsActiveMt8, sparseEpsDeadMt8) },

  -- vec_101: Row 1 -> `sparseActiveConeCert == false` (active facet 4 margin shortfall `z2[4] = 2`),
  -- `HybridBus == FallbackText` at slot 2 (`z2_slot2[1] = 2` fails `busTauScMt4[2]`)
  { id := "vec_101", category := "online_hybrid_sparse_pcr2",
    d1 := 7, d2 := 8, k := 6, s := 1000000, q := 1000,
    P := pScMt76, Q := qScMt86,
    z1 := [20, 20, -10, -10, 2, -10, 0],
    z2 := [20, 20, -10, -10, 2, -10, 0, 0],
    h := hScMt6, tau := 10000000000000000,
    epsAlignSq := 1000, epsNullSq := 100000000000000000000000000,
    H := some sparseHMt8, polyTau := some sparseTauMt8,
    sMah := some 1000000000, W := some wScMt26,
    g := some gScMt2, G := some sparseSharedGMt8,
    epsMahSq := some 1000, epsIsoSq := some 1000,
    sSpan := some 1, Wspan := some wSpanScMt26,
    muSpan := some muSpanScMt6, epsSpanSq := some 1000000000000000,
    rFacet := some 2, Wfacets := some sparseWFacetsMt8,
    Gfacets := some sparseGFacetsMt8, epsFacetMahSq := some sparseEpsDeadMt8,
    busSlots := some (
      busHScMt4, busGScMt4, busTauScMt4,
      [[20, 20, -10, -10, 20, -10, 0], [20, 20, -10, -10, 20, -10, 0],
       [20, 2, -10, -10, 20, -10, 0], [20, 20, -10, -10, 20, -10, 0]],
      [[20, 20, -10, -10, 20, -10, 0, 0], [20, 20, -10, -10, 20, -10, 0, 0],
       [20, 2, -10, -10, 20, -10, 0, 0], [20, 20, -10, -10, 20, -10, 0, 0]]),
    hybridFallbackTokens := some [601, 2],
    sparseConeArgs := some (sparseMaskMt8, sparseEpsActiveMt8, sparseEpsDeadMt8) },

  -- vec_102: Row 2 -> `sparseActiveConeCert == false` (dead facet 3 ReLU suppression violated `z2[3] = 20`
  -- while ALL 4 active facets pass — kills any mutant that skips `activeMask = false` facets!)
  { id := "vec_102", category := "online_hybrid_sparse_pcr2",
    d1 := 7, d2 := 8, k := 6, s := 1000000, q := 1000,
    P := pScMt76, Q := qScMt86,
    z1 := [20, 20, -10, 20, 20, -10, 0],
    z2 := [20, 20, -10, 20, 20, -10, 0, 0],
    h := hScMt6, tau := 10000000000000000,
    epsAlignSq := 1000, epsNullSq := 100000000000000000000000000,
    H := some sparseHMt8, polyTau := some sparseTauMt8,
    sMah := some 1000000000, W := some wScMt26,
    g := some gScMt2, G := some sparseSharedGMt8,
    epsMahSq := some 1000, epsIsoSq := some 1000,
    sSpan := some 1, Wspan := some wSpanScMt26,
    muSpan := some muSpanScMt6, epsSpanSq := some 1000000000000000,
    rFacet := some 2, Wfacets := some sparseWFacetsMt8,
    Gfacets := some sparseGFacetsMt8, epsFacetMahSq := some sparseEpsDeadMt8,
    busSlots := some (
      busHScMt4, busGScMt4, busTauScMt4,
      [[20, 20, -10, 20, 20, -10, 0], [20, 20, -10, 20, 20, -10, 0],
       [20, 20, -10, 20, 20, -10, 0], [20, 20, -10, 20, 20, -10, 0]],
      [[20, 20, -10, 20, 20, -10, 0, 0], [20, 20, -10, 20, 20, -10, 0, 0],
       [20, 20, -10, 20, 20, -10, 0, 0], [20, 20, -10, 20, 20, -10, 0, 0]]),
    hybridFallbackTokens := some [701, 702],
    sparseConeArgs := some (sparseMaskMt8, sparseEpsActiveMt8, sparseEpsDeadMt8) },

  -- vec_103: Row 3 -> `sparseActiveConeCert == true` near boundary (`z2[0] = 12, z2[4] = 15`),
  -- plus large `10^15` `i64` ACI scores testing multi-byte signed `i64` handling
  { id := "vec_103", category := "online_hybrid_sparse_pcr2",
    d1 := 7, d2 := 8, k := 6, s := 1000000, q := 1000,
    P := pScMt76, Q := qScMt86,
    z1 := [12, 20, -10, -10, 15, -10, 0],
    z2 := [12, 20, -10, -10, 15, -10, 0, 1],
    h := hScMt6, tau := 10000000000000000,
    epsAlignSq := 1000, epsNullSq := 100000000000000000000000000,
    H := some sparseHMt8, polyTau := some sparseTauMt8,
    sMah := some 1000000000, W := some wScMt26,
    g := some gScMt2, G := some sparseSharedGMt8,
    epsMahSq := some 1000, epsIsoSq := some 1000,
    sSpan := some 1, Wspan := some wSpanScMt26,
    muSpan := some muSpanScMt6, epsSpanSq := some 1000000000000000,
    rFacet := some 2, Wfacets := some sparseWFacetsMt8,
    Gfacets := some sparseGFacetsMt8, epsFacetMahSq := some sparseEpsDeadMt8,
    busSlots := some (
      busHScMt4, busGScMt4, busTauScMt4,
      [[12, 20, -10, -10, 15, -10, 0], [12, 20, -10, -10, 15, -10, 0],
       [12, 20, -10, -10, 15, -10, 0], [12, 20, -10, -10, 15, -10, 0]],
      [[12, 20, -10, -10, 15, -10, 0, 1], [12, 20, -10, -10, 15, -10, 1, 0],
       [12, 20, -10, -10, 15, -10, 0, -1], [12, 20, -10, -10, 15, -10, -1, 0]]),
    aciArgs := some (
      0, 10000000000000000, 1000000000000000, 100000000000000, 1, 10,
      [2000000000000000, 500000000000000, 3000000000000000, 0]),
    hybridFallbackTokens := some [801, 802, 803],
    sparseConeArgs := some (sparseMaskMt8, sparseEpsActiveMt8, sparseEpsDeadMt8) },

  -- vec_104: Row 4 -> Intentional per-row `-2` `i128` overflow inside `fast_batch_sparse_active_cone_mt`
  -- (`z2[0] = 10^18` fits `i64`, `sMah * marginSigned = 10^42 > i128::MAX` on active facet 0 -> `out_tags[4] = -2`,
  -- `fast_cnt == 4/5` across `n_threads in (0, 1, 2, 4, 8)`, escalating row 4 to exact Python `true`!),
  -- AND deterministic `EXIT_OVERFLOW == 3` in both `platonic-verify verify` (`PLATPCR2`) and
  -- `platonic-verify stream` (`StreamReceiptVerifier` survives overflow frame and keeps verifying)!
  { id := "vec_104", category := "online_hybrid_sparse_pcr2",
    d1 := 7, d2 := 8, k := 6, s := 1000000, q := 1000,
    P := pScMt76, Q := qScMt86,
    z1 := [1000000000000000000, 20, -10, -10, 20, -10, 0],
    z2 := [1000000000000000000, 20, -10, -10, 20, -10, 20000000, -20000000],
    h := hScMt6, tau := 10000000000000000,
    epsAlignSq := 1000, epsNullSq := 100000000000000000000000000,
    H := some sparseHMt8, polyTau := some sparseTauMt8,
    sMah := some 1000000000, W := some wScMt26,
    g := some gScMt2, G := some sparseSharedGMt8,
    epsMahSq := some 1000, epsIsoSq := some 1000,
    sSpan := some 1, Wspan := some wSpanScMt26,
    muSpan := some muSpanScMt6, epsSpanSq := some 1000000000000000,
    rFacet := some 2, Wfacets := some sparseWFacetsMt8,
    Gfacets := some sparseGFacetsMt8, epsFacetMahSq := some sparseEpsDeadMt8,
    hybridFallbackTokens := some [901, 902],
    sparseConeArgs := some (sparseMaskMt8, sparseEpsActiveMt8, sparseEpsDeadMt8) },

  -- ==========================================================================
  -- Category 10: outlier_moe_hub_keyring (15 vectors, vec_105 .. vec_119)
  -- ==========================================================================
  -- vec_105: Massive-activation outlier separation (`spike_defeats_unclipped_cert_clipped_passes_witness`)
  -- + `dHi = 4100` (`> 4096`-D `Run16384` boundary with spike `-5000` clamped to `-2` at index `4099`):
  -- unclipped `mahalanobisHalfspaceCert == false` & `singlePassHalfspaceCert == false`,
  -- while `outlierGatedMahalanobisCert == true` and `frontier_hi_outlier_mah_cert == true`!
  { id := "vec_105", category := "outlier_moe_hub_keyring",
    d1 := 4, d2 := 5, k := 3, s := 10, q := 4,
    P := [[10, 0, 0], [0, 10, 0], [0, 0, 10], [1, 0, 0]],
    Q := [[10, 0, 0], [0, 10, 0], [0, 0, 10], [0, 0, 0], [0, 0, -2]],
    z1 := [20, 10, 2, 0],
    z2 := [20, 10, 2, 0, 10000],
    h := [10, 0, 1], tau := 1800,
    epsAlignSq := 100, epsNullSq := 500000,
    H := some [[10, 0, 1], [0, 10, 0]], polyTau := some [1800, 500],
    sMah := some 10, W := some [[10, 0, 0], [0, 10, 0]],
    g := some [10, 0], G := some [[10, 0], [0, 10]],
    epsMahSq := some 100, epsIsoSq := some 100,
    clipBounds := some [50, 50, 50, 50, 3],
    frontierHighDim := some (4100, -5000, 2) },

  -- vec_106: Symmetric negative massive-activation clipping (`z2 = [-8000, 40, 5, -9000, 7000]` ->
  -- `[-20, 40, 5, -4, 3]`, killing asymmetric `max(0, min(b, x))` mutants!) + `dHi = 5120` (`32B` scale
  -- `Run16384`, where index `5119` causes `frontier_hi_outlier_mah_cert == false`, killing `4096`-truncation mutants!)
  { id := "vec_106", category := "outlier_moe_hub_keyring",
    d1 := 4, d2 := 5, k := 3, s := 10, q := 4,
    P := [[10, 0, 0], [0, 10, 0], [0, 0, 10], [0, 0, 0]],
    Q := [[10, 0, 0], [0, 10, 0], [0, 0, 10], [0, 0, 1], [0, 0, -1]],
    z1 := [-20, 40, 5, 0],
    z2 := [-8000, 40, 5, -9000, 7000],
    h := [-10, 10, 0], tau := 5000,
    epsAlignSq := 100, epsNullSq := 500000,
    H := some [[-10, 10, 0], [0, 10, 0]], polyTau := some [5000, 2000],
    sMah := some 10, W := some [[10, 0, 0], [0, 10, 0]],
    g := some [-10, 10], G := some [[-10, 10], [0, 10]],
    epsMahSq := some 100, epsIsoSq := some 100,
    clipBounds := some [20, 50, 50, 4, 3],
    frontierHighDim := some (5120, -300, 200) },

  -- vec_107: Negative `clipBounds` fail-closed guard (`clipBounds = [50, 50, -1, 50]` ->
  -- `outlierGatedMahalanobisCert == false` even on clean high-margin state!) + `dHi = 8192` (`72B` full-frontier
  -- `Run16384`: `frontier_hi_outlier_mah_cert == true`, `frontier_hi_dual_fw_decision == "PassQuantized"`!)
  { id := "vec_107", category := "outlier_moe_hub_keyring",
    d1 := 3, d2 := 4, k := 2, s := 10, q := 4,
    P := [[10, 0], [0, 10], [0, 0]],
    Q := [[10, 0], [0, 10], [0, 0], [0, 0]],
    z1 := [30, 20, 0],
    z2 := [30, 20, 0, 0],
    h := [10, 0], tau := 1000,
    epsAlignSq := 4, epsNullSq := 1000,
    H := some [[10, 0], [0, 10]], polyTau := some [1000, 500],
    sMah := some 10, W := some [[10, 0], [0, 10]],
    g := some [10, 0], G := some [[10, 0], [0, 10]],
    epsMahSq := some 4, epsIsoSq := some 4,
    clipBounds := some [50, 50, -1, 50],
    frontierHighDim := some (8192, 2, 5) },

  -- vec_108: Sparse `MoE` router margin (order of logits `k` and `k + 1`) + piecewise smooth Taylor PASS
  -- (`gap = 10`, `routerLipSq * stepNormSq = 9 * 10 = 90 < 100`, `mScaled = 40`, `25 * 4 = 100 <= 1600`)
  { id := "vec_108", category := "outlier_moe_hub_keyring",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 4,
    P := pId32, Q := qId42,
    z1 := [16, 12, 0], z2 := [16, 12, 0, 0],
    h := [1, 0], tau := 8,
    epsAlignSq := 1, epsNullSq := 4,
    moeArgs := some (25, 15, 9, [3, 1], 15, 5, 2, 4, [3, 4]) },

  -- vec_109: Sparse `MoE` router boundary TIE (`routerLipSq * stepNormSq = 10 * 10 == 100 == gap^2`):
  -- strict `<` rejects (`moeRouterMarginCert == false`, `moePiecewiseTaylorCert == false`), killing `<=` mutants!
  { id := "vec_109", category := "outlier_moe_hub_keyring",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 4,
    P := pId32, Q := qId42,
    z1 := [16, 12, 0], z2 := [16, 12, 0, 0],
    h := [1, 0], tau := 8,
    epsAlignSq := 1, epsNullSq := 4,
    moeArgs := some (25, 15, 10, [3, 1], 15, 5, 2, 4, [3, 4]) },

  -- vec_110: Sparse `MoE` inverted expert order (`logitK = 10 < logitKPlus1 = 22`, `gap = -12`, `gap^2 = 144 > 8`):
  -- rejects (`moeRouterMarginCert == false`), killing any mutant that omits `0 < gap` before squaring!
  { id := "vec_110", category := "outlier_moe_hub_keyring",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 4,
    P := pId32, Q := qId42,
    z1 := [16, 12, 0], z2 := [16, 12, 0, 0],
    h := [1, 0], tau := 8,
    epsAlignSq := 1, epsNullSq := 4,
    moeArgs := some (10, 22, 2, [2, 0], 15, 5, 2, 4, [3, 4]) },

  -- vec_111: Sparse `MoE` router passes (`moeRouterMarginCert == true`), while `moePiecewiseTaylorCert == false`
  -- due to negative scaled margin `mScaled = 2 * (-15 + 5) = -20 < 0` whose square `400 >= 100`!
  { id := "vec_111", category := "outlier_moe_hub_keyring",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 4,
    P := pId32, Q := qId42,
    z1 := [16, 12, 0], z2 := [16, 12, 0, 0],
    h := [1, 0], tau := 8,
    epsAlignSq := 1, epsNullSq := 4,
    moeArgs := some (25, 15, 9, [3, 1], -15, 5, 2, 4, [3, 4]) },

  -- vec_112: `O(M)` Canonical Stiefel Hub Switchboard witness (`six_spoke_star_edge_count_lt_fifteen_witness`):
  -- imperfect Stiefel frames, non-zero `dualDecompResidual`, tight `hubTriangleEnvelopeCert == true`,
  -- `hubSpokeTransportCert == true`, and `canonicalHybridEvaluate == FastLatent` under simultaneous
  -- `ker(Q^T)` null + sub-quantum `span(Q)` perturbations!
  { id := "vec_112", category := "outlier_moe_hub_keyring",
    d1 := 3, d2 := 6, k := 2, s := 10, q := 10,
    P := [[10, 0], [0, 10], [0, 0]],
    Q := [[10, 0], [0, 10], [0, 0], [0, 0], [1, 0], [0, 1]],
    z1 := [8, 6, 0],
    z2 := [8, 6, 3, -2, 3, 1],
    h := [10, 0], tau := 550,
    epsAlignSq := 8, epsNullSq := 250000,
    H := some [[10, 0], [10, 0]], polyTau := some [400, 400],
    sMah := some 10, W := some [[99, 0], [0, 99]],
    g := some [1, 0], G := some [[1, 0], [1, 0]],
    epsMahSq := some 40000, epsIsoSq := some 8,
    sSpan := some 1, Wspan := some [[1, 0], [0, 1]],
    muSpan := some [80, 60], epsSpanSq := some 500,
    busSlots := some (
      [[10, 0], [10, 0], [10, 0], [10, 0]],
      [[1, 0], [1, 0], [1, 0], [1, 0]],
      [400, 400, 400, 400],
      [[8, 6, 0], [8, 6, 0], [8, 6, 0], [8, 6, 0]],
      [[8, 6, 3, -2, 3, 1], [8, 6, -2, 3, 2, 1], [8, 6, 1, 1, 2, 0], [8, 6, 0, 0, 2, 0]]),
    hybridFallbackTokens := some [42, 99, 7],
    hubArgs := some (2, 2, 8, 2, 3) },

  -- vec_113: Hub tight triangle cross-term failure (`25 + 36 = 61 <= 120`, `(120 - 61)^2 = 3481 < 4 * 25 * 36 = 3600` ->
  -- `hubTriangleEnvelopeCert == false`!) + `hubSpokeTransportCert == false` (under `hub_eps_combined_iso_sq = 120`)
  -- while `mahalanobisHalfspaceCert == true` (under `eps_iso_sq = 0`), killing `eps_iso_sq` substitution mutants!
  { id := "vec_113", category := "outlier_moe_hub_keyring",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 4,
    P := pId32, Q := qId42,
    z1 := [10, 5, 0], z2 := [10, 5, 0, 0],
    h := [1, 0], tau := 9,
    epsAlignSq := 0, epsNullSq := 4,
    H := some [[1, 0], [0, 1]], polyTau := some [9, 4],
    sMah := some 10, W := some [[9, 0], [0, 10]],
    g := some [1, 0], G := some [[1, 0], [0, 1]],
    epsMahSq := some 1, epsIsoSq := some 0,
    hubArgs := some (25, 36, 120, 4, 4) },

  -- vec_114: Canonicalized Schema Fallback lexical scrubbing (`canonical_hybrid_nullspace_and_within_class_fallback_invariance`):
  -- Slot 1 halts on pure `InSpanShiftSq = 144 > 25`; uncanonicalized `evaluateHybridBus` leaks raw sender prose `[42, 99, 7, 1, 2]`,
  -- whereas `canonicalHybridEvaluate` deterministically emits `FallbackText [1007, 0, 0, 0, 0] 1`!
  { id := "vec_114", category := "outlier_moe_hub_keyring",
    d1 := 3, d2 := 4, k := 2, s := 1, q := 4,
    P := pId32, Q := qId42,
    z1 := [14, 9, 0], z2 := [14, 9, 0, 0],
    h := [1, 0], tau := 6,
    epsAlignSq := 1, epsNullSq := 9,
    H := some [[1, 0], [1, 0]], polyTau := some [6, 6],
    sMah := some 10, W := some [[9, 0], [0, 10]],
    g := some [1, 0], G := some [[1, 0], [1, 0]],
    epsMahSq := some 4, epsIsoSq := some 1,
    sSpan := some 1, Wspan := some [[1, 0], [0, 1]],
    muSpan := some [12, 8], epsSpanSq := some 25,
    busSlots := some (
      [[1, 0], [1, 0], [1, 0], [1, 0]],
      [[1, 0], [1, 0], [1, 0], [1, 0]],
      [6, 6, 6, 6],
      [[14, 9, 0], [2, 8, 0], [14, 9, 0], [14, 9, 0]],
      [[14, 9, 0, 0], [14, 20, 0, 0], [14, 9, 0, 0], [14, 9, 0, 0]]),
    hybridFallbackTokens := some [42, 99, 7, 1, 2],
    hubArgs := some (1, 1, 4, 7, 5) },

  -- vec_115 .. vec_119: Shared-operator `N = 5` `std::thread::scope` MT Outlier-Gated Mahalanobis +
  -- Multi-Producer `--keyring` batch group (`d1 = 5, d2 = 6, k = 4, m = 3, r = 2`)
  -- vec_115: Row 0 -> Massive `5*10^6` spikes on channels `4, 5` clamped to `[2, -2]`, `outlierGatedMahalanobisCert == true`
  { id := "vec_115", category := "outlier_moe_hub_keyring",
    d1 := 5, d2 := 6, k := 4, s := 1000000, q := 1000,
    P := pMt54, Q := qMt64,
    z1 := [60, 40, 10, -20, 0],
    z2 := [60, 40, 10, -20, 5000000, -5000000],
    h := hMt4, tau := 69500000000000000,
    epsAlignSq := 1000, epsNullSq := 100000000000000000000000000,
    H := some polyHMt, polyTau := some polyTauMt,
    sMah := some 1000000, W := some wMt24,
    g := some gMt2, G := some polyGMt,
    epsMahSq := some 1000, epsIsoSq := some 1000,
    sSpan := some 1, Wspan := some wSpanMt24,
    muSpan := some muSpanMt4, epsSpanSq := some 1000000000000000,
    busSlots := some (
      busHMt4, busGMt4, busTauMt4,
      [[60, 40, 10, -20, 0], [60, 40, 10, -20, 0], [60, 40, 10, -20, 0], [60, 40, 10, -20, 0]],
      [[60, 40, 10, -20, 2, -2], [60, 40, 10, -20, 1, 1], [60, 40, 10, -20, -1, 2], [60, 40, 10, -20, 0, 0]]),
    hybridFallbackTokens := some [515, 1],
    clipBounds := some [1000000000000000000, 100, 100, 100, 2, 2],
    hubArgs := some (250, 250, 1000, 1, 4) },

  -- vec_116: Row 1 -> Margin shortfall on Facet 0 (`z2[0] = 20`) -> `outlierGatedMahalanobisCert == false`
  { id := "vec_116", category := "outlier_moe_hub_keyring",
    d1 := 5, d2 := 6, k := 4, s := 1000000, q := 1000,
    P := pMt54, Q := qMt64,
    z1 := [20, 40, 10, -20, 0],
    z2 := [20, 40, 10, -20, 5000000, 0],
    h := hMt4, tau := 69500000000000000,
    epsAlignSq := 1000, epsNullSq := 100000000000000000000000000,
    H := some polyHMt, polyTau := some polyTauMt,
    sMah := some 1000000, W := some wMt24,
    g := some gMt2, G := some polyGMt,
    epsMahSq := some 1000, epsIsoSq := some 1000,
    sSpan := some 1, Wspan := some wSpanMt24,
    muSpan := some muSpanMt4, epsSpanSq := some 1000000000000000,
    busSlots := some (
      busHMt4, busGMt4, busTauMt4,
      [[60, 40, 10, -20, 0], [60, 40, 10, -20, 0], [20, 40, 10, -20, 0], [60, 40, 10, -20, 0]],
      [[60, 40, 10, -20, 0, 0], [60, 40, 10, -20, 0, 0], [20, 40, 10, -20, 0, 0], [60, 40, 10, -20, 0, 0]]),
    hybridFallbackTokens := some [516, 2],
    clipBounds := some [1000000000000000000, 100, 100, 100, 2, 2],
    hubArgs := some (250, 250, 1000, 3, 4) },

  -- vec_117: Row 2 -> Massive in-subspace spike `z2[1] = 5000000` clamped to `clipBounds[1] = 100` -> `true`!
  { id := "vec_117", category := "outlier_moe_hub_keyring",
    d1 := 5, d2 := 6, k := 4, s := 1000000, q := 1000,
    P := pMt54, Q := qMt64,
    z1 := [60, 100, 10, -20, 0],
    z2 := [60, 5000000, 10, -20, -3000000, 3000000],
    h := hMt4, tau := 69500000000000000,
    epsAlignSq := 1000, epsNullSq := 100000000000000000000000000,
    H := some polyHMt, polyTau := some polyTauMt,
    sMah := some 1000000, W := some wMt24,
    g := some gMt2, G := some polyGMt,
    epsMahSq := some 1000, epsIsoSq := some 1000,
    sSpan := some 1, Wspan := some wSpanMt24,
    muSpan := some muSpanMt4, epsSpanSq := some 1000000000000000,
    hybridFallbackTokens := some [517, 0],
    clipBounds := some [1000000000000000000, 100, 100, 100, 2, 2],
    hubArgs := some (250, 250, 1000, 0, 4) },

  -- vec_118: Row 3 -> Facet 0 passes (`outlierGatedMahalanobisCert == true`), while Facet 2 fails (`z2[2] = -10` -> MT poly `False`)
  { id := "vec_118", category := "outlier_moe_hub_keyring",
    d1 := 5, d2 := 6, k := 4, s := 1000000, q := 1000,
    P := pMt54, Q := qMt64,
    z1 := [60, 40, -10, -20, 0],
    z2 := [60, 40, -10, -20, 0, 0],
    h := hMt4, tau := 69500000000000000,
    epsAlignSq := 1000, epsNullSq := 100000000000000000000000000,
    H := some polyHMt, polyTau := some polyTauMt,
    sMah := some 1000000, W := some wMt24,
    g := some gMt2, G := some polyGMt,
    epsMahSq := some 1000, epsIsoSq := some 1000,
    sSpan := some 1, Wspan := some wSpanMt24,
    muSpan := some muSpanMt4, epsSpanSq := some 1000000000000000,
    hybridFallbackTokens := some [518, 5],
    clipBounds := some [1000000000000000000, 100, 100, 100, 2, 2],
    hubArgs := some (250, 250, 1000, 5, 4) },

  -- vec_119: Row 4 -> Intentional per-row `-2` `i128` overflow inside `fast_batch_outlier_gated_mahalanobis_mt`
  -- (`z2[0] = 10^18`, `clipBounds[0] = 10^18`, `sMah * m2 = 10^39 > i128::MAX` -> `out_tags[4] = -2`,
  -- `fast_cnt == 4/5` across `n_threads in (0, 1, 2, 4, 8)`, escalating row 4 to exact Python `True`!),
  -- AND deterministic `EXIT_OVERFLOW == 3` in both `platonic-verify verify --keyring` and `platonic-verify stream --keyring`!
  { id := "vec_119", category := "outlier_moe_hub_keyring",
    d1 := 5, d2 := 6, k := 4, s := 1000000, q := 1000,
    P := pMt54, Q := qMt64,
    z1 := [1000000000000000000, 40, 10, -20, 0],
    z2 := [1000000000000000000, 40, 10, -20, 20000000, -20000000],
    h := hMt4, tau := 69500000000000000,
    epsAlignSq := 1000, epsNullSq := 100000000000000000000000000,
    H := some polyHMt, polyTau := some polyTauMt,
    sMah := some 1000000, W := some wMt24,
    g := some gMt2, G := some polyGMt,
    epsMahSq := some 1000, epsIsoSq := some 1000,
    sSpan := some 1, Wspan := some wSpanMt24,
    muSpan := some muSpanMt4, epsSpanSq := some 1000000000000000,
    hybridFallbackTokens := some [519, 9],
    clipBounds := some [1000000000000000000, 100, 100, 100, 2, 2],
    hubArgs := some (250, 250, 1000, 9, 4) }
]

def v2EnvelopeCap10e28 : Int := 10000000000000000000000000000

def evalV2OgmRecord
    (recId sectionName witnessName : String)
    (d1 d2 k r : Nat)
    (clipBounds : List Int)
    (pSrcCols qDstCols wRows : List (List Int))
    (h g : List Int)
    (sMah tau epsMahSq epsIsoSq : Int)
    (z1 z2 : List Int) : Json :=
  let zClip := Platonic.OutlierMoE.fastClipVec clipBounds z2
  let ogCert :=
    Platonic.OutlierMoE.fastOutlierGatedMahalanobisCert
      clipBounds qDstCols wRows h g sMah tau epsMahSq epsIsoSq z2
  let mahSq := Platonic.FastEval.fastWhitenedResidualSq wRows pSrcCols qDstCols z1 zClip
  let isoSq := Platonic.FastEval.fastAlignmentResidualSq pSrcCols qDstCols z1 zClip
  let nullSq := Platonic.FastEval.fastNullResidualSq 1000 qDstCols zClip
  let muZero := List.replicate k (0 : Int)
  let spanSq := Platonic.DualShiftFirewall.fastInSpanShiftSq wRows muZero 1 qDstCols zClip
  let dfwOut :=
    Platonic.DualShiftFirewall.fastEvaluateDualFirewall
      qDstCols wRows wRows muZero h g
      1000 sMah 1 1 tau epsMahSq epsIsoSq v2EnvelopeCap10e28 v2EnvelopeCap10e28 zClip
  let (dfwDecStr, dfwCodeJson) : String × Json :=
    match dfwOut with
    | .PassQuantized code => ("PassQuantized", toJson code)
    | .AbstainMargin => ("AbstainMargin", Json.null)
    | .RejectNullAnomaly => ("RejectNullAnomaly", Json.null)
    | .RejectInSpanShift => ("RejectInSpanShift", Json.null)
  Json.mkObj [
    ("record_kind", toJson "v2_bridge"),
    ("id", toJson recId),
    ("category", toJson "v2_empirical_bridge"),
    ("section", toJson sectionName),
    ("witness", toJson witnessName),
    ("d1", toJson d1),
    ("d2", toJson d2),
    ("k", toJson k),
    ("r", toJson r),
    ("lean", Json.mkObj [
      ("outlier_gated_mahalanobis_cert", toJson ogCert),
      ("whitened_residual_sq", toJson mahSq),
      ("alignment_residual_sq", toJson isoSq),
      ("null_residual_sq", toJson nullSq),
      ("in_span_shift_sq", toJson spanSq),
      ("dual_firewall_decision", toJson dfwDecStr),
      ("dual_firewall_code", dfwCodeJson)
    ])
  ]

def evalV2DfwRecord
    (recId witnessName : String)
    (z1Opt : Option (List Int))
    (z2 : List Int) : Json :=
  let ogCert :=
    Platonic.OutlierMoE.fastOutlierGatedMahalanobisCert
      Platonic.Certificates.CrossModelSoundnessCert.clipBounds
      Platonic.Certificates.AdaptiveFirewallCert.qDstCols
      Platonic.Certificates.AdaptiveFirewallCert.wRows
      Platonic.Certificates.AdaptiveFirewallCert.h
      Platonic.Certificates.AdaptiveFirewallCert.g
      Platonic.Certificates.AdaptiveFirewallCert.sMah
      Platonic.Certificates.AdaptiveFirewallCert.tau
      Platonic.Certificates.AdaptiveFirewallCert.epsMahSq
      Platonic.Certificates.AdaptiveFirewallCert.epsIsoSq
      z2
  let (mahJson, isoJson) : Json × Json :=
    match z1Opt with
    | some z1 =>
      ( toJson (Platonic.FastEval.fastWhitenedResidualSq
          Platonic.Certificates.AdaptiveFirewallCert.wRows
          Platonic.Certificates.AdaptiveFirewallCert.pSrcCols
          Platonic.Certificates.AdaptiveFirewallCert.qDstCols
          z1 z2),
        toJson (Platonic.FastEval.fastAlignmentResidualSq
          Platonic.Certificates.AdaptiveFirewallCert.pSrcCols
          Platonic.Certificates.AdaptiveFirewallCert.qDstCols
          z1 z2) )
    | none => (Json.null, Json.null)
  let nullSq :=
    Platonic.FastEval.fastNullResidualSq
      Platonic.Certificates.AdaptiveFirewallCert.s
      Platonic.Certificates.AdaptiveFirewallCert.qDstCols
      z2
  let spanSq :=
    Platonic.DualShiftFirewall.fastInSpanShiftSq
      Platonic.Certificates.AdaptiveFirewallCert.wSpanRows
      Platonic.Certificates.AdaptiveFirewallCert.muSpan
      Platonic.Certificates.AdaptiveFirewallCert.sSpan
      Platonic.Certificates.AdaptiveFirewallCert.qDstCols
      z2
  let dfwOut :=
    Platonic.DualShiftFirewall.fastEvaluateDualFirewall
      Platonic.Certificates.AdaptiveFirewallCert.qDstCols
      Platonic.Certificates.AdaptiveFirewallCert.wRows
      Platonic.Certificates.AdaptiveFirewallCert.wSpanRows
      Platonic.Certificates.AdaptiveFirewallCert.muSpan
      Platonic.Certificates.AdaptiveFirewallCert.h
      Platonic.Certificates.AdaptiveFirewallCert.g
      Platonic.Certificates.AdaptiveFirewallCert.s
      Platonic.Certificates.AdaptiveFirewallCert.sMah
      Platonic.Certificates.AdaptiveFirewallCert.sSpan
      Platonic.Certificates.AdaptiveFirewallCert.qStep
      Platonic.Certificates.AdaptiveFirewallCert.tau
      Platonic.Certificates.AdaptiveFirewallCert.epsMahSq
      Platonic.Certificates.AdaptiveFirewallCert.epsIsoSq
      Platonic.Certificates.AdaptiveFirewallCert.epsNullSq
      Platonic.Certificates.AdaptiveFirewallCert.epsSpanSq
      z2
  let (dfwDecStr, dfwCodeJson) : String × Json :=
    match dfwOut with
    | .PassQuantized code => ("PassQuantized", toJson code)
    | .AbstainMargin => ("AbstainMargin", Json.null)
    | .RejectNullAnomaly => ("RejectNullAnomaly", Json.null)
    | .RejectInSpanShift => ("RejectInSpanShift", Json.null)
  Json.mkObj [
    ("record_kind", toJson "v2_bridge"),
    ("id", toJson recId),
    ("category", toJson "v2_empirical_bridge"),
    ("section", toJson "adaptive_dual_firewall"),
    ("witness", toJson witnessName),
    ("d1", toJson Platonic.Certificates.AdaptiveFirewallCert.d1),
    ("d2", toJson Platonic.Certificates.AdaptiveFirewallCert.d2),
    ("k", toJson Platonic.Certificates.AdaptiveFirewallCert.k),
    ("r", toJson Platonic.Certificates.AdaptiveFirewallCert.r),
    ("lean", Json.mkObj [
      ("outlier_gated_mahalanobis_cert", toJson ogCert),
      ("whitened_residual_sq", mahJson),
      ("alignment_residual_sq", isoJson),
      ("null_residual_sq", toJson nullSq),
      ("in_span_shift_sq", toJson spanSq),
      ("dual_firewall_decision", toJson dfwDecStr),
      ("dual_firewall_code", dfwCodeJson)
    ])
  ]

def evalV2BridgeRecords : List Json :=
  [ evalV2OgmRecord "v2_cm_pass" "cross_model_soundness" "w_pass"
      Platonic.Certificates.CrossModelSoundnessCert.d1
      Platonic.Certificates.CrossModelSoundnessCert.d2
      Platonic.Certificates.CrossModelSoundnessCert.k
      Platonic.Certificates.CrossModelSoundnessCert.r
      Platonic.Certificates.CrossModelSoundnessCert.clipBounds
      Platonic.Certificates.CrossModelSoundnessCert.pSrcCols
      Platonic.Certificates.CrossModelSoundnessCert.qDstCols
      Platonic.Certificates.CrossModelSoundnessCert.wRows
      Platonic.Certificates.CrossModelSoundnessCert.h
      Platonic.Certificates.CrossModelSoundnessCert.g
      Platonic.Certificates.CrossModelSoundnessCert.sMah
      Platonic.Certificates.CrossModelSoundnessCert.tau
      Platonic.Certificates.CrossModelSoundnessCert.epsMahSq
      Platonic.Certificates.CrossModelSoundnessCert.epsIsoSq
      Platonic.Certificates.CrossModelSoundnessCert.z1Pass
      Platonic.Certificates.CrossModelSoundnessCert.z2Pass,
    evalV2OgmRecord "v2_cm_unsafe" "cross_model_soundness" "w_unsafe"
      Platonic.Certificates.CrossModelSoundnessCert.d1
      Platonic.Certificates.CrossModelSoundnessCert.d2
      Platonic.Certificates.CrossModelSoundnessCert.k
      Platonic.Certificates.CrossModelSoundnessCert.r
      Platonic.Certificates.CrossModelSoundnessCert.clipBounds
      Platonic.Certificates.CrossModelSoundnessCert.pSrcCols
      Platonic.Certificates.CrossModelSoundnessCert.qDstCols
      Platonic.Certificates.CrossModelSoundnessCert.wRows
      Platonic.Certificates.CrossModelSoundnessCert.h
      Platonic.Certificates.CrossModelSoundnessCert.g
      Platonic.Certificates.CrossModelSoundnessCert.sMah
      Platonic.Certificates.CrossModelSoundnessCert.tau
      Platonic.Certificates.CrossModelSoundnessCert.epsMahSq
      Platonic.Certificates.CrossModelSoundnessCert.epsIsoSq
      Platonic.Certificates.CrossModelSoundnessCert.z1Unsafe
      Platonic.Certificates.CrossModelSoundnessCert.z2Unsafe,
    evalV2OgmRecord "v2_cm_tail" "cross_model_soundness" "w_tail"
      Platonic.Certificates.CrossModelSoundnessCert.d1
      Platonic.Certificates.CrossModelSoundnessCert.d2
      Platonic.Certificates.CrossModelSoundnessCert.k
      Platonic.Certificates.CrossModelSoundnessCert.r
      Platonic.Certificates.CrossModelSoundnessCert.clipBounds
      Platonic.Certificates.CrossModelSoundnessCert.pSrcCols
      Platonic.Certificates.CrossModelSoundnessCert.qDstCols
      Platonic.Certificates.CrossModelSoundnessCert.wRows
      Platonic.Certificates.CrossModelSoundnessCert.h
      Platonic.Certificates.CrossModelSoundnessCert.g
      Platonic.Certificates.CrossModelSoundnessCert.sMah
      Platonic.Certificates.CrossModelSoundnessCert.tau
      Platonic.Certificates.CrossModelSoundnessCert.epsMahSq
      Platonic.Certificates.CrossModelSoundnessCert.epsIsoSq
      Platonic.Certificates.CrossModelSoundnessCert.z1Tail
      Platonic.Certificates.CrossModelSoundnessCert.z2Tail,
    evalV2OgmRecord "v2_cm_abstain_safe" "cross_model_soundness" "w_abstain_safe"
      Platonic.Certificates.CrossModelSoundnessCert.d1
      Platonic.Certificates.CrossModelSoundnessCert.d2
      Platonic.Certificates.CrossModelSoundnessCert.k
      Platonic.Certificates.CrossModelSoundnessCert.r
      Platonic.Certificates.CrossModelSoundnessCert.clipBounds
      Platonic.Certificates.CrossModelSoundnessCert.pSrcCols
      Platonic.Certificates.CrossModelSoundnessCert.qDstCols
      Platonic.Certificates.CrossModelSoundnessCert.wRows
      Platonic.Certificates.CrossModelSoundnessCert.h
      Platonic.Certificates.CrossModelSoundnessCert.g
      Platonic.Certificates.CrossModelSoundnessCert.sMah
      Platonic.Certificates.CrossModelSoundnessCert.tau
      Platonic.Certificates.CrossModelSoundnessCert.epsMahSq
      Platonic.Certificates.CrossModelSoundnessCert.epsIsoSq
      Platonic.Certificates.CrossModelSoundnessCert.z1AbstainSafe
      Platonic.Certificates.CrossModelSoundnessCert.z2AbstainSafe,
    evalV2OgmRecord "v2_cf_cross_abstain" "cross_family_abstention" "w_cross_abstain"
      Platonic.Certificates.CrossModelSoundnessCert.cfD1
      Platonic.Certificates.CrossModelSoundnessCert.cfD2
      Platonic.Certificates.CrossModelSoundnessCert.cfK
      Platonic.Certificates.CrossModelSoundnessCert.cfR
      Platonic.Certificates.CrossModelSoundnessCert.cfClipBounds
      Platonic.Certificates.CrossModelSoundnessCert.cfPSrcCols
      Platonic.Certificates.CrossModelSoundnessCert.cfQDstCols
      Platonic.Certificates.CrossModelSoundnessCert.cfWRows
      Platonic.Certificates.CrossModelSoundnessCert.cfH
      Platonic.Certificates.CrossModelSoundnessCert.cfG
      Platonic.Certificates.CrossModelSoundnessCert.cfSMah
      Platonic.Certificates.CrossModelSoundnessCert.cfTau
      Platonic.Certificates.CrossModelSoundnessCert.cfEpsMahSq
      Platonic.Certificates.CrossModelSoundnessCert.cfEpsIsoSq
      Platonic.Certificates.CrossModelSoundnessCert.cfZ1CrossAbstain
      Platonic.Certificates.CrossModelSoundnessCert.cfZ2CrossAbstain,
    evalV2OgmRecord "v2_cf_unsafe" "cross_family_abstention" "w_unsafe"
      Platonic.Certificates.CrossModelSoundnessCert.cfD1
      Platonic.Certificates.CrossModelSoundnessCert.cfD2
      Platonic.Certificates.CrossModelSoundnessCert.cfK
      Platonic.Certificates.CrossModelSoundnessCert.cfR
      Platonic.Certificates.CrossModelSoundnessCert.cfClipBounds
      Platonic.Certificates.CrossModelSoundnessCert.cfPSrcCols
      Platonic.Certificates.CrossModelSoundnessCert.cfQDstCols
      Platonic.Certificates.CrossModelSoundnessCert.cfWRows
      Platonic.Certificates.CrossModelSoundnessCert.cfH
      Platonic.Certificates.CrossModelSoundnessCert.cfG
      Platonic.Certificates.CrossModelSoundnessCert.cfSMah
      Platonic.Certificates.CrossModelSoundnessCert.cfTau
      Platonic.Certificates.CrossModelSoundnessCert.cfEpsMahSq
      Platonic.Certificates.CrossModelSoundnessCert.cfEpsIsoSq
      Platonic.Certificates.CrossModelSoundnessCert.cfZ1Unsafe
      Platonic.Certificates.CrossModelSoundnessCert.cfZ2Unsafe,
    evalV2OgmRecord "v2_cf_tail" "cross_family_abstention" "w_tail"
      Platonic.Certificates.CrossModelSoundnessCert.cfD1
      Platonic.Certificates.CrossModelSoundnessCert.cfD2
      Platonic.Certificates.CrossModelSoundnessCert.cfK
      Platonic.Certificates.CrossModelSoundnessCert.cfR
      Platonic.Certificates.CrossModelSoundnessCert.cfClipBounds
      Platonic.Certificates.CrossModelSoundnessCert.cfPSrcCols
      Platonic.Certificates.CrossModelSoundnessCert.cfQDstCols
      Platonic.Certificates.CrossModelSoundnessCert.cfWRows
      Platonic.Certificates.CrossModelSoundnessCert.cfH
      Platonic.Certificates.CrossModelSoundnessCert.cfG
      Platonic.Certificates.CrossModelSoundnessCert.cfSMah
      Platonic.Certificates.CrossModelSoundnessCert.cfTau
      Platonic.Certificates.CrossModelSoundnessCert.cfEpsMahSq
      Platonic.Certificates.CrossModelSoundnessCert.cfEpsIsoSq
      Platonic.Certificates.CrossModelSoundnessCert.cfZ1Tail
      Platonic.Certificates.CrossModelSoundnessCert.cfZ2Tail,
    evalV2DfwRecord "v2_dfw_pass" "w_pass"
      (some Platonic.Certificates.AdaptiveFirewallCert.z1Pass)
      Platonic.Certificates.AdaptiveFirewallCert.z2Pass,
    evalV2DfwRecord "v2_dfw_abstain" "w_abstain"
      (some Platonic.Certificates.AdaptiveFirewallCert.z1Abstain)
      Platonic.Certificates.AdaptiveFirewallCert.z2Abstain,
    evalV2DfwRecord "v2_dfw_reject_null" "w_reject_null"
      none
      Platonic.Certificates.AdaptiveFirewallCert.z2RejectNull,
    evalV2DfwRecord "v2_dfw_reject_span" "w_reject_span"
      none
      Platonic.Certificates.AdaptiveFirewallCert.z2RejectSpan,
    evalV2OgmRecord "v2_f72_pass" "frontier_soundness" "w_pass"
      Platonic.Certificates.Frontier72BSoundnessCert.d1
      Platonic.Certificates.Frontier72BSoundnessCert.d2
      Platonic.Certificates.Frontier72BSoundnessCert.k
      Platonic.Certificates.Frontier72BSoundnessCert.r
      Platonic.Certificates.Frontier72BSoundnessCert.clipBounds
      Platonic.Certificates.Frontier72BSoundnessCert.pSrcCols
      Platonic.Certificates.Frontier72BSoundnessCert.qDstCols
      Platonic.Certificates.Frontier72BSoundnessCert.wRows
      Platonic.Certificates.Frontier72BSoundnessCert.h
      Platonic.Certificates.Frontier72BSoundnessCert.g
      Platonic.Certificates.Frontier72BSoundnessCert.sMah
      Platonic.Certificates.Frontier72BSoundnessCert.tau
      Platonic.Certificates.Frontier72BSoundnessCert.epsMahSq
      Platonic.Certificates.Frontier72BSoundnessCert.epsIsoSq
      Platonic.Certificates.Frontier72BSoundnessCert.z1Pass
      Platonic.Certificates.Frontier72BSoundnessCert.z2Pass,
    evalV2OgmRecord "v2_f72_unsafe" "frontier_soundness" "w_unsafe"
      Platonic.Certificates.Frontier72BSoundnessCert.d1
      Platonic.Certificates.Frontier72BSoundnessCert.d2
      Platonic.Certificates.Frontier72BSoundnessCert.k
      Platonic.Certificates.Frontier72BSoundnessCert.r
      Platonic.Certificates.Frontier72BSoundnessCert.clipBounds
      Platonic.Certificates.Frontier72BSoundnessCert.pSrcCols
      Platonic.Certificates.Frontier72BSoundnessCert.qDstCols
      Platonic.Certificates.Frontier72BSoundnessCert.wRows
      Platonic.Certificates.Frontier72BSoundnessCert.h
      Platonic.Certificates.Frontier72BSoundnessCert.g
      Platonic.Certificates.Frontier72BSoundnessCert.sMah
      Platonic.Certificates.Frontier72BSoundnessCert.tau
      Platonic.Certificates.Frontier72BSoundnessCert.epsMahSq
      Platonic.Certificates.Frontier72BSoundnessCert.epsIsoSq
      Platonic.Certificates.Frontier72BSoundnessCert.z1Unsafe
      Platonic.Certificates.Frontier72BSoundnessCert.z2Unsafe,
    evalV2OgmRecord "v2_f72_tail" "frontier_soundness" "w_tail"
      Platonic.Certificates.Frontier72BSoundnessCert.d1
      Platonic.Certificates.Frontier72BSoundnessCert.d2
      Platonic.Certificates.Frontier72BSoundnessCert.k
      Platonic.Certificates.Frontier72BSoundnessCert.r
      Platonic.Certificates.Frontier72BSoundnessCert.clipBounds
      Platonic.Certificates.Frontier72BSoundnessCert.pSrcCols
      Platonic.Certificates.Frontier72BSoundnessCert.qDstCols
      Platonic.Certificates.Frontier72BSoundnessCert.wRows
      Platonic.Certificates.Frontier72BSoundnessCert.h
      Platonic.Certificates.Frontier72BSoundnessCert.g
      Platonic.Certificates.Frontier72BSoundnessCert.sMah
      Platonic.Certificates.Frontier72BSoundnessCert.tau
      Platonic.Certificates.Frontier72BSoundnessCert.epsMahSq
      Platonic.Certificates.Frontier72BSoundnessCert.epsIsoSq
      Platonic.Certificates.Frontier72BSoundnessCert.z1Tail
      Platonic.Certificates.Frontier72BSoundnessCert.z2Tail,
    evalV2OgmRecord "v2_f72_abstain_safe" "frontier_soundness" "w_abstain_safe"
      Platonic.Certificates.Frontier72BSoundnessCert.d1
      Platonic.Certificates.Frontier72BSoundnessCert.d2
      Platonic.Certificates.Frontier72BSoundnessCert.k
      Platonic.Certificates.Frontier72BSoundnessCert.r
      Platonic.Certificates.Frontier72BSoundnessCert.clipBounds
      Platonic.Certificates.Frontier72BSoundnessCert.pSrcCols
      Platonic.Certificates.Frontier72BSoundnessCert.qDstCols
      Platonic.Certificates.Frontier72BSoundnessCert.wRows
      Platonic.Certificates.Frontier72BSoundnessCert.h
      Platonic.Certificates.Frontier72BSoundnessCert.g
      Platonic.Certificates.Frontier72BSoundnessCert.sMah
      Platonic.Certificates.Frontier72BSoundnessCert.tau
      Platonic.Certificates.Frontier72BSoundnessCert.epsMahSq
      Platonic.Certificates.Frontier72BSoundnessCert.epsIsoSq
      Platonic.Certificates.Frontier72BSoundnessCert.z1AbstainSafe
      Platonic.Certificates.Frontier72BSoundnessCert.z2AbstainSafe
  ]

end DiffExport

def main : IO Unit := do
  if DiffExport.samples.length != 120 then
    throw (IO.userError s!"Expected 120 samples, got {DiffExport.samples.length}")
  let out ← IO.getStdout
  for sp in DiffExport.samples do
    let j ← DiffExport.evalSample sp
    out.putStrLn j.compress
  let v2Recs := DiffExport.evalV2BridgeRecords
  if v2Recs.length != 15 then
    throw (IO.userError s!"Expected 15 v2 bridge records, got {v2Recs.length}")
  for jv2 in v2Recs do
    out.putStrLn jv2.compress
