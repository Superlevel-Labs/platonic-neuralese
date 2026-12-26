import Platonic.Types
import Platonic.LinAlg
import Platonic.StiefelCert
import Platonic.Bisimulation
import Platonic.NullSpaceStego
import Platonic.PolyhedralCert
import Platonic.QuantizedFirewall
import Platonic.MahalanobisCert

/-!
# $O(d)$ Binary-CPS `List Int` Kernel Reflection (`Platonic.FastEval`)

Provides `List Int` and column/row-major `List (List Int)` evaluators written with bounded
recursion depth, together with reflection and soundness theorems connecting them to the
`Vec d` / `Mat m n` specifications (`Init` only, `0` `Classical.choice`, `0` `native_decide`).

Design note. The evaluators avoid plain structural recursion over a long `List Int` and avoid
`Fin d → Int` closures. They use binary-tree state transitions, 16-step binary-CPS unrolling
with constructor literal normalization (`strictInt`), and single-pass column-major fusion
(`M4State` / `M8State`, `N8State` / `N12State` / `N16State`). The intent is that closed
instances at hidden sizes in the thousands can be checked by `decide`. This file proves the
reflection and soundness theorems only: it makes no statement about the resource limits or
options under which any particular closed certificate compiles.
-/

namespace Platonic.FastEval

open Platonic
open Platonic.LinAlg
open Platonic.StiefelCert
open Platonic.Bisimulation
open Platonic.NullSpaceStego
open Platonic.PolyhedralCert
open Platonic.QuantizedFirewall
open Platonic.MahalanobisCert

/-! ## Canonical `List Int` -> `Vec` / `Mat` Views -/

/-- Zero-axiom (`[]`) structural indexing into `List Int` with `0` out-of-bounds fallback. -/
def listGetInt (xs : List Int) (idx : Nat) : Int :=
  match xs with
  | [] => 0
  | x :: xs' =>
    match idx with
    | 0 => x
    | Nat.succ idx' => listGetInt xs' idx'
termination_by structural xs

/-- Zero-axiom (`[]`) structural indexing into `List (List Int)` with `[]` out-of-bounds fallback. -/
def listGetRow (rows : List (List Int)) (idx : Nat) : List Int :=
  match rows with
  | [] => []
  | r :: rows' =>
    match idx with
    | 0 => r
    | Nat.succ idx' => listGetRow rows' idx'
termination_by structural rows

/-- Canonical `Vec d` view of `xs : List Int`. -/
def vecOfList (d : Nat) (xs : List Int) : Vec d :=
  fun i => listGetInt xs i.val

/-- Canonical `Mat r k` view of row-major `rows : List (List Int)` (`r` rows of length `k`). -/
def matOfRows (r k : Nat) (rows : List (List Int)) : Mat r k :=
  fun i j => listGetInt (listGetRow rows i.val) j.val

/-- Canonical `Mat d k` view of column-major `cols : List (List Int)` (`k` columns of length `d`). -/
def matOfCols (d k : Nat) (cols : List (List Int)) : Mat d k :=
  fun i j => listGetInt (listGetRow cols j.val) i.val

/-! ## Bounded-Depth Binary-CPS Kernel Evaluators (`collectAxioms == []`) -/

/-- Forces `v : Int` to a 2-node canonical constructor literal (`Int.ofNat` / `Int.negSucc`) before
    invoking continuation `k`, preventing unreduced arithmetic AST growth in `whnf`. -/
def strictInt {α : Type} (v : Int) (k : Int → α) : α :=
  Int.casesOn v
    (fun n => Nat.casesOn n (k (Int.ofNat 0)) (fun m => k (Int.ofNat (Nat.succ m))))
    (fun n => Nat.casesOn n (k (Int.negSucc 0)) (fun m => k (Int.negSucc (Nat.succ m))))

private inductive RevState where
  | mk (xs acc : List Int)

private def revStep1 (st : RevState) : RevState :=
  RevState.casesOn st fun xs acc =>
    List.casesOn xs (RevState.mk [] acc) fun x xs1 =>
      strictInt x fun xv => RevState.mk xs1 (xv :: acc)

private def chainRev (f g : RevState → RevState) (st : RevState) : RevState :=
  RevState.casesOn st fun xs acc =>
    List.casesOn xs (RevState.mk [] acc) fun x xs1 =>
      RevState.casesOn (f (RevState.mk (x :: xs1) acc)) fun xsMid accMid =>
        List.casesOn xsMid (RevState.mk [] accMid) fun xm xsMid1 =>
          g (RevState.mk (xm :: xsMid1) accMid)

private def revRun2 (st : RevState) : RevState := chainRev revStep1 revStep1 st
private def revRun4 (st : RevState) : RevState := chainRev revRun2 revRun2 st
private def revRun8 (st : RevState) : RevState := chainRev revRun4 revRun4 st
private def revRun16 (st : RevState) : RevState := chainRev revRun8 revRun8 st
private def revRun32 (st : RevState) : RevState := chainRev revRun16 revRun16 st
private def revRun64 (st : RevState) : RevState := chainRev revRun32 revRun32 st
private def revRun128 (st : RevState) : RevState := chainRev revRun64 revRun64 st
private def revRun256 (st : RevState) : RevState := chainRev revRun128 revRun128 st

private def strictRevSlow (xs : List Int) : List Int → List Int :=
  match xs with
  | [] => fun acc => acc
  | x :: xs' => fun acc => strictInt x fun xv => strictRevSlow xs' (xv :: acc)
termination_by structural xs

private def strictRevFast (xs acc : List Int) : List Int :=
  RevState.casesOn (revRun256 (RevState.mk xs acc)) fun xsRem accMid =>
    strictRevSlow xsRem accMid

/-- Forces a short subspace vector (`k ≤ 64` in `O(k)` zero-`brecOn` steps) to a concrete list of
    normalized `Int` literals so Lean's `whnfCache` shares `Qᵀ z₂` across conjuncts. -/
def forceShortVec (xs : List Int) : List Int :=
  let rev := strictRevFast xs []
  strictRevFast rev []

private def headInt (xs : List Int) : Int :=
  List.casesOn xs 0 fun h _ => h

private def tailInt (xs : List Int) : List Int :=
  List.casesOn xs [] fun _ t => t

private inductive M4State where
  | mk (z c0 c1 c2 c3 : List Int) (a0 a1 a2 a3 : Int)

private def mkStrictM4 (z c0 c1 c2 c3 : List Int) (v0 v1 v2 v3 : Int) : M4State :=
  strictInt v0 fun a0 =>
  strictInt v1 fun a1 =>
  strictInt v2 fun a2 =>
  strictInt v3 fun a3 =>
    M4State.mk z c0 c1 c2 c3 a0 a1 a2 a3

private def m4Step1Raw (z c0 c1 c2 c3 : List Int) (a0 a1 a2 a3 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → Int → Int → Int → Int → M4State) : M4State :=
  List.casesOn z (mkStrictM4 [] c0 c1 c2 c3 a0 a1 a2 a3) fun zv zn =>
  List.casesOn c0 (mkStrictM4 (zv :: zn) [] c1 c2 c3 a0 a1 a2 a3) fun q0 c0n =>
  List.casesOn c1 (mkStrictM4 (zv :: zn) (q0 :: c0n) [] c2 c3 a0 a1 a2 a3) fun q1 c1n =>
  List.casesOn c2 (mkStrictM4 (zv :: zn) (q0 :: c0n) (q1 :: c1n) [] c3 a0 a1 a2 a3) fun q2 c2n =>
  List.casesOn c3 (mkStrictM4 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) [] a0 a1 a2 a3) fun q3 c3n =>
    k zn c0n c1n c2n c3n (Int.add a0 (Int.mul q0 zv)) (Int.add a1 (Int.mul q1 zv)) (Int.add a2 (Int.mul q2 zv)) (Int.add a3 (Int.mul q3 zv))

private def m4Step2Raw (z c0 c1 c2 c3 : List Int) (a0 a1 a2 a3 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → Int → Int → Int → Int → M4State) : M4State :=
  m4Step1Raw z c0 c1 c2 c3 a0 a1 a2 a3 fun z c0 c1 c2 c3 a0 a1 a2 a3 =>
    m4Step1Raw z c0 c1 c2 c3 a0 a1 a2 a3 k

private def m4Step4Raw (z c0 c1 c2 c3 : List Int) (a0 a1 a2 a3 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → Int → Int → Int → Int → M4State) : M4State :=
  m4Step2Raw z c0 c1 c2 c3 a0 a1 a2 a3 fun z c0 c1 c2 c3 a0 a1 a2 a3 =>
    m4Step2Raw z c0 c1 c2 c3 a0 a1 a2 a3 k

private def m4Step8Raw (z c0 c1 c2 c3 : List Int) (a0 a1 a2 a3 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → Int → Int → Int → Int → M4State) : M4State :=
  m4Step4Raw z c0 c1 c2 c3 a0 a1 a2 a3 fun z c0 c1 c2 c3 a0 a1 a2 a3 =>
    m4Step4Raw z c0 c1 c2 c3 a0 a1 a2 a3 k

private def m4Step16 (st : M4State) : M4State :=
  M4State.casesOn st fun z c0 c1 c2 c3 a0 a1 a2 a3 =>
    m4Step8Raw z c0 c1 c2 c3 a0 a1 a2 a3 fun z c0 c1 c2 c3 a0 a1 a2 a3 =>
      m4Step8Raw z c0 c1 c2 c3 a0 a1 a2 a3 mkStrictM4

private def chainM4 (f g : M4State → M4State) (st : M4State) : M4State :=
  M4State.casesOn st fun z c0 c1 c2 c3 a0 a1 a2 a3 =>
    List.casesOn z (M4State.mk [] c0 c1 c2 c3 a0 a1 a2 a3) fun zv zn =>
      M4State.casesOn (f (M4State.mk (zv :: zn) c0 c1 c2 c3 a0 a1 a2 a3))
        fun zm d0 d1 d2 d3 b0 b1 b2 b3 =>
          List.casesOn zm (M4State.mk [] d0 d1 d2 d3 b0 b1 b2 b3) fun zv2 zmn =>
            List.casesOn d0 (M4State.mk (zv2 :: zmn) [] d1 d2 d3 b0 b1 b2 b3) fun q0 d0n =>
              g (M4State.mk (zv2 :: zmn) (q0 :: d0n) d1 d2 d3 b0 b1 b2 b3)

private def m4Run32 (st : M4State) : M4State := chainM4 m4Step16 m4Step16 st
private def m4Run64 (st : M4State) : M4State := chainM4 m4Run32 m4Run32 st
private def m4Run128 (st : M4State) : M4State := chainM4 m4Run64 m4Run64 st
private def m4Run256 (st : M4State) : M4State := chainM4 m4Run128 m4Run128 st
private def m4Run512 (st : M4State) : M4State := chainM4 m4Run256 m4Run256 st
private def m4Run1024 (st : M4State) : M4State := chainM4 m4Run512 m4Run512 st
private def m4Run2048 (st : M4State) : M4State := chainM4 m4Run1024 m4Run1024 st
private def m4Run4096 (st : M4State) : M4State := chainM4 m4Run2048 m4Run2048 st
private def m4Run8192 (st : M4State) : M4State := chainM4 m4Run4096 m4Run4096 st
private def m4Run16384 (st : M4State) : M4State := chainM4 m4Run8192 m4Run8192 st

private inductive M8State where
  | mk (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (a0 a1 a2 a3 a4 a5 a6 a7 : Int)

private def mkStrictM8 (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (v0 v1 v2 v3 v4 v5 v6 v7 : Int) : M8State :=
  strictInt v0 fun a0 =>
  strictInt v1 fun a1 =>
  strictInt v2 fun a2 =>
  strictInt v3 fun a3 =>
  strictInt v4 fun a4 =>
  strictInt v5 fun a5 =>
  strictInt v6 fun a6 =>
  strictInt v7 fun a7 =>
    M8State.mk z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7

private def m8Step1Raw (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (a0 a1 a2 a3 a4 a5 a6 a7 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → Int → Int → Int → Int → Int → Int → Int → M8State) : M8State :=
  List.casesOn z (mkStrictM8 [] c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7) fun zv zn =>
  List.casesOn c0 (mkStrictM8 (zv :: zn) [] c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7) fun q0 c0n =>
  List.casesOn c1 (mkStrictM8 (zv :: zn) (q0 :: c0n) [] c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7) fun q1 c1n =>
  List.casesOn c2 (mkStrictM8 (zv :: zn) (q0 :: c0n) (q1 :: c1n) [] c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7) fun q2 c2n =>
  List.casesOn c3 (mkStrictM8 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) [] c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7) fun q3 c3n =>
  List.casesOn c4 (mkStrictM8 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) [] c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7) fun q4 c4n =>
  List.casesOn c5 (mkStrictM8 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) [] c6 c7 a0 a1 a2 a3 a4 a5 a6 a7) fun q5 c5n =>
  List.casesOn c6 (mkStrictM8 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) [] c7 a0 a1 a2 a3 a4 a5 a6 a7) fun q6 c6n =>
  List.casesOn c7 (mkStrictM8 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) [] a0 a1 a2 a3 a4 a5 a6 a7) fun q7 c7n =>
    k zn c0n c1n c2n c3n c4n c5n c6n c7n (Int.add a0 (Int.mul q0 zv)) (Int.add a1 (Int.mul q1 zv)) (Int.add a2 (Int.mul q2 zv)) (Int.add a3 (Int.mul q3 zv)) (Int.add a4 (Int.mul q4 zv)) (Int.add a5 (Int.mul q5 zv)) (Int.add a6 (Int.mul q6 zv)) (Int.add a7 (Int.mul q7 zv))

private def m8Step2Raw (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (a0 a1 a2 a3 a4 a5 a6 a7 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → Int → Int → Int → Int → Int → Int → Int → M8State) : M8State :=
  m8Step1Raw z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 fun z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 =>
    m8Step1Raw z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 k

private def m8Step4Raw (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (a0 a1 a2 a3 a4 a5 a6 a7 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → Int → Int → Int → Int → Int → Int → Int → M8State) : M8State :=
  m8Step2Raw z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 fun z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 =>
    m8Step2Raw z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 k

private def m8Step8Raw (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (a0 a1 a2 a3 a4 a5 a6 a7 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → Int → Int → Int → Int → Int → Int → Int → M8State) : M8State :=
  m8Step4Raw z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 fun z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 =>
    m8Step4Raw z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 k

private def m8Step16 (st : M8State) : M8State :=
  M8State.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 =>
    m8Step8Raw z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 fun z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 =>
      m8Step8Raw z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 mkStrictM8

private def chainM8 (f g : M8State → M8State) (st : M8State) : M8State :=
  M8State.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 =>
    List.casesOn z (M8State.mk [] c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7) fun zv zn =>
      M8State.casesOn (f (M8State.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7))
        fun zm d0 d1 d2 d3 d4 d5 d6 d7 b0 b1 b2 b3 b4 b5 b6 b7 =>
          List.casesOn zm (M8State.mk [] d0 d1 d2 d3 d4 d5 d6 d7 b0 b1 b2 b3 b4 b5 b6 b7) fun zv2 zmn =>
            List.casesOn d0 (M8State.mk (zv2 :: zmn) [] d1 d2 d3 d4 d5 d6 d7 b0 b1 b2 b3 b4 b5 b6 b7) fun q0 d0n =>
              g (M8State.mk (zv2 :: zmn) (q0 :: d0n) d1 d2 d3 d4 d5 d6 d7 b0 b1 b2 b3 b4 b5 b6 b7)

private def m8Run32 (st : M8State) : M8State := chainM8 m8Step16 m8Step16 st
private def m8Run64 (st : M8State) : M8State := chainM8 m8Run32 m8Run32 st
private def m8Run128 (st : M8State) : M8State := chainM8 m8Run64 m8Run64 st
private def m8Run256 (st : M8State) : M8State := chainM8 m8Run128 m8Run128 st
private def m8Run512 (st : M8State) : M8State := chainM8 m8Run256 m8Run256 st
private def m8Run1024 (st : M8State) : M8State := chainM8 m8Run512 m8Run512 st
private def m8Run2048 (st : M8State) : M8State := chainM8 m8Run1024 m8Run1024 st
private def m8Run4096 (st : M8State) : M8State := chainM8 m8Run2048 m8Run2048 st
private def m8Run8192 (st : M8State) : M8State := chainM8 m8Run4096 m8Run4096 st
private def m8Run16384 (st : M8State) : M8State := chainM8 m8Run8192 m8Run8192 st

private inductive N8State where
  | mk (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Int)

private def mkStrictN8 (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (v : Int) : N8State :=
  strictInt v fun a => N8State.mk z c0 c1 c2 c3 c4 c5 c6 c7 a

private def n8Step1Raw (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → N8State) : N8State :=
  List.casesOn z (mkStrictN8 [] c0 c1 c2 c3 c4 c5 c6 c7 acc) fun zv zn =>
  List.casesOn c0 (mkStrictN8 (zv :: zn) [] c1 c2 c3 c4 c5 c6 c7 acc) fun q0 c0n =>
  List.casesOn c1 (mkStrictN8 (zv :: zn) (q0 :: c0n) [] c2 c3 c4 c5 c6 c7 acc) fun q1 c1n =>
  List.casesOn c2 (mkStrictN8 (zv :: zn) (q0 :: c0n) (q1 :: c1n) [] c3 c4 c5 c6 c7 acc) fun q2 c2n =>
  List.casesOn c3 (mkStrictN8 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) [] c4 c5 c6 c7 acc) fun q3 c3n =>
  List.casesOn c4 (mkStrictN8 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) [] c5 c6 c7 acc) fun q4 c4n =>
  List.casesOn c5 (mkStrictN8 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) [] c6 c7 acc) fun q5 c5n =>
  List.casesOn c6 (mkStrictN8 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) [] c7 acc) fun q6 c6n =>
  List.casesOn c7 (mkStrictN8 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) [] acc) fun q7 c7n =>
    let r := Int.sub (Int.mul s2 zv) (Int.add (Int.add (Int.add (Int.mul u0 q0) (Int.mul u1 q1)) (Int.add (Int.mul u2 q2) (Int.mul u3 q3))) (Int.add (Int.add (Int.mul u4 q4) (Int.mul u5 q5)) (Int.add (Int.mul u6 q6) (Int.mul u7 q7))))
    k zn c0n c1n c2n c3n c4n c5n c6n c7n (Int.add acc (Int.mul r r))

private def n8Step2Raw (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → N8State) : N8State :=
  n8Step1Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    n8Step1Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc k

private def n8Step4Raw (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → N8State) : N8State :=
  n8Step2Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    n8Step2Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc k

private def n8Step8Raw (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → N8State) : N8State :=
  n8Step4Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    n8Step4Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc k

private def n8Step16 (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : N8State) : N8State :=
  N8State.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    n8Step8Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
      n8Step8Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc mkStrictN8

private def chainN8 (f g : N8State → N8State) (st : N8State) : N8State :=
  N8State.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    List.casesOn z (N8State.mk [] c0 c1 c2 c3 c4 c5 c6 c7 acc) fun zv zn =>
      N8State.casesOn (f (N8State.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 acc)) fun zm d0 d1 d2 d3 d4 d5 d6 d7 accMid =>
        List.casesOn zm (N8State.mk [] d0 d1 d2 d3 d4 d5 d6 d7 accMid) fun zv2 zmn =>
          List.casesOn d0 (N8State.mk (zv2 :: zmn) [] d1 d2 d3 d4 d5 d6 d7 accMid) fun q0 d0n =>
            g (N8State.mk (zv2 :: zmn) (q0 :: d0n) d1 d2 d3 d4 d5 d6 d7 accMid)

private def n8Run32 (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : N8State) : N8State := chainN8 (n8Step16 s2 u0 u1 u2 u3 u4 u5 u6 u7) (n8Step16 s2 u0 u1 u2 u3 u4 u5 u6 u7) st
private def n8Run64 (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : N8State) : N8State := chainN8 (n8Run32 s2 u0 u1 u2 u3 u4 u5 u6 u7) (n8Run32 s2 u0 u1 u2 u3 u4 u5 u6 u7) st
private def n8Run128 (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : N8State) : N8State := chainN8 (n8Run64 s2 u0 u1 u2 u3 u4 u5 u6 u7) (n8Run64 s2 u0 u1 u2 u3 u4 u5 u6 u7) st
private def n8Run256 (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : N8State) : N8State := chainN8 (n8Run128 s2 u0 u1 u2 u3 u4 u5 u6 u7) (n8Run128 s2 u0 u1 u2 u3 u4 u5 u6 u7) st
private def n8Run512 (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : N8State) : N8State := chainN8 (n8Run256 s2 u0 u1 u2 u3 u4 u5 u6 u7) (n8Run256 s2 u0 u1 u2 u3 u4 u5 u6 u7) st
private def n8Run1024 (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : N8State) : N8State := chainN8 (n8Run512 s2 u0 u1 u2 u3 u4 u5 u6 u7) (n8Run512 s2 u0 u1 u2 u3 u4 u5 u6 u7) st
private def n8Run2048 (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : N8State) : N8State := chainN8 (n8Run1024 s2 u0 u1 u2 u3 u4 u5 u6 u7) (n8Run1024 s2 u0 u1 u2 u3 u4 u5 u6 u7) st
private def n8Run4096 (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : N8State) : N8State := chainN8 (n8Run2048 s2 u0 u1 u2 u3 u4 u5 u6 u7) (n8Run2048 s2 u0 u1 u2 u3 u4 u5 u6 u7) st
private def n8Run8192 (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : N8State) : N8State := chainN8 (n8Run4096 s2 u0 u1 u2 u3 u4 u5 u6 u7) (n8Run4096 s2 u0 u1 u2 u3 u4 u5 u6 u7) st
private def n8Run16384 (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : N8State) : N8State := chainN8 (n8Run8192 s2 u0 u1 u2 u3 u4 u5 u6 u7) (n8Run8192 s2 u0 u1 u2 u3 u4 u5 u6 u7) st

private def n8SlowTail (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (z : List Int) : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → Int :=
  match z with
  | [] => fun _ _ _ _ _ _ _ _ acc => acc
  | zv :: zn => fun c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    let q0 := headInt c0
    let c0n := tailInt c0
    let q1 := headInt c1
    let c1n := tailInt c1
    let q2 := headInt c2
    let c2n := tailInt c2
    let q3 := headInt c3
    let c3n := tailInt c3
    let q4 := headInt c4
    let c4n := tailInt c4
    let q5 := headInt c5
    let c5n := tailInt c5
    let q6 := headInt c6
    let c6n := tailInt c6
    let q7 := headInt c7
    let c7n := tailInt c7
    let r := Int.sub (Int.mul s2 zv) (Int.add (Int.add (Int.add (Int.mul u0 q0) (Int.mul u1 q1)) (Int.add (Int.mul u2 q2) (Int.mul u3 q3))) (Int.add (Int.add (Int.mul u4 q4) (Int.mul u5 q5)) (Int.add (Int.mul u6 q6) (Int.mul u7 q7))))
    n8SlowTail s2 u0 u1 u2 u3 u4 u5 u6 u7 zn c0n c1n c2n c3n c4n c5n c6n c7n (Int.add acc (Int.mul r r))
termination_by structural z

private inductive N12State where
  | mk (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 : List Int) (acc : Int)

private def mkStrictN12 (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 : List Int) (v : Int) : N12State :=
  strictInt v fun a => N12State.mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 a

private def n12Step1Raw (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → N12State) : N12State :=
  List.casesOn z (mkStrictN12 [] c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc) fun zv zn =>
  List.casesOn c0 (mkStrictN12 (zv :: zn) [] c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc) fun q0 c0n =>
  List.casesOn c1 (mkStrictN12 (zv :: zn) (q0 :: c0n) [] c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc) fun q1 c1n =>
  List.casesOn c2 (mkStrictN12 (zv :: zn) (q0 :: c0n) (q1 :: c1n) [] c3 c4 c5 c6 c7 c8 c9 c10 c11 acc) fun q2 c2n =>
  List.casesOn c3 (mkStrictN12 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) [] c4 c5 c6 c7 c8 c9 c10 c11 acc) fun q3 c3n =>
  List.casesOn c4 (mkStrictN12 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) [] c5 c6 c7 c8 c9 c10 c11 acc) fun q4 c4n =>
  List.casesOn c5 (mkStrictN12 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) [] c6 c7 c8 c9 c10 c11 acc) fun q5 c5n =>
  List.casesOn c6 (mkStrictN12 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) [] c7 c8 c9 c10 c11 acc) fun q6 c6n =>
  List.casesOn c7 (mkStrictN12 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) [] c8 c9 c10 c11 acc) fun q7 c7n =>
  List.casesOn c8 (mkStrictN12 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) [] c9 c10 c11 acc) fun q8 c8n =>
  List.casesOn c9 (mkStrictN12 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) [] c10 c11 acc) fun q9 c9n =>
  List.casesOn c10 (mkStrictN12 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) [] c11 acc) fun q10 c10n =>
  List.casesOn c11 (mkStrictN12 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) (q10 :: c10n) [] acc) fun q11 c11n =>
    let r := Int.sub (Int.mul s2 zv) (Int.add (Int.add (Int.add (Int.add (Int.mul u0 q0) (Int.mul u1 q1)) (Int.add (Int.mul u2 q2) (Int.mul u3 q3))) (Int.add (Int.add (Int.mul u4 q4) (Int.mul u5 q5)) (Int.add (Int.mul u6 q6) (Int.mul u7 q7)))) (Int.add (Int.add (Int.mul u8 q8) (Int.mul u9 q9)) (Int.add (Int.mul u10 q10) (Int.mul u11 q11))))
    k zn c0n c1n c2n c3n c4n c5n c6n c7n c8n c9n c10n c11n (Int.add acc (Int.mul r r))

private def n12Step2Raw (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → N12State) : N12State :=
  n12Step1Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc fun z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc =>
    n12Step1Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc k

private def n12Step4Raw (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → N12State) : N12State :=
  n12Step2Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc fun z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc =>
    n12Step2Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc k

private def n12Step8Raw (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → N12State) : N12State :=
  n12Step4Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc fun z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc =>
    n12Step4Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc k

private def n12Step16 (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 : Int) (st : N12State) : N12State :=
  N12State.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc =>
    n12Step8Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc fun z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc =>
      n12Step8Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc mkStrictN12

private def chainN12 (f g : N12State → N12State) (st : N12State) : N12State :=
  N12State.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc =>
    List.casesOn z (N12State.mk [] c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc) fun zv zn =>
      N12State.casesOn (f (N12State.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc)) fun zm d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 accMid =>
        List.casesOn zm (N12State.mk [] d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 accMid) fun zv2 zmn =>
          List.casesOn d0 (N12State.mk (zv2 :: zmn) [] d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 accMid) fun q0 d0n =>
            g (N12State.mk (zv2 :: zmn) (q0 :: d0n) d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 accMid)

private def n12Run32 (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 : Int) (st : N12State) : N12State := chainN12 (n12Step16 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) (n12Step16 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) st
private def n12Run64 (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 : Int) (st : N12State) : N12State := chainN12 (n12Run32 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) (n12Run32 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) st
private def n12Run128 (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 : Int) (st : N12State) : N12State := chainN12 (n12Run64 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) (n12Run64 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) st
private def n12Run256 (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 : Int) (st : N12State) : N12State := chainN12 (n12Run128 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) (n12Run128 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) st
private def n12Run512 (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 : Int) (st : N12State) : N12State := chainN12 (n12Run256 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) (n12Run256 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) st
private def n12Run1024 (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 : Int) (st : N12State) : N12State := chainN12 (n12Run512 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) (n12Run512 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) st
private def n12Run2048 (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 : Int) (st : N12State) : N12State := chainN12 (n12Run1024 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) (n12Run1024 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) st
private def n12Run4096 (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 : Int) (st : N12State) : N12State := chainN12 (n12Run2048 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) (n12Run2048 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) st
private def n12Run8192 (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 : Int) (st : N12State) : N12State := chainN12 (n12Run4096 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) (n12Run4096 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) st
private def n12Run16384 (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 : Int) (st : N12State) : N12State := chainN12 (n12Run8192 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) (n12Run8192 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) st

private def n12SlowTail (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 : Int) (z : List Int) : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → Int :=
  match z with
  | [] => fun _ _ _ _ _ _ _ _ _ _ _ _ acc => acc
  | zv :: zn => fun c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc =>
    let q0 := headInt c0
    let c0n := tailInt c0
    let q1 := headInt c1
    let c1n := tailInt c1
    let q2 := headInt c2
    let c2n := tailInt c2
    let q3 := headInt c3
    let c3n := tailInt c3
    let q4 := headInt c4
    let c4n := tailInt c4
    let q5 := headInt c5
    let c5n := tailInt c5
    let q6 := headInt c6
    let c6n := tailInt c6
    let q7 := headInt c7
    let c7n := tailInt c7
    let q8 := headInt c8
    let c8n := tailInt c8
    let q9 := headInt c9
    let c9n := tailInt c9
    let q10 := headInt c10
    let c10n := tailInt c10
    let q11 := headInt c11
    let c11n := tailInt c11
    let r := Int.sub (Int.mul s2 zv) (Int.add (Int.add (Int.add (Int.add (Int.mul u0 q0) (Int.mul u1 q1)) (Int.add (Int.mul u2 q2) (Int.mul u3 q3))) (Int.add (Int.add (Int.mul u4 q4) (Int.mul u5 q5)) (Int.add (Int.mul u6 q6) (Int.mul u7 q7)))) (Int.add (Int.add (Int.mul u8 q8) (Int.mul u9 q9)) (Int.add (Int.mul u10 q10) (Int.mul u11 q11))))
    n12SlowTail s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 zn c0n c1n c2n c3n c4n c5n c6n c7n c8n c9n c10n c11n (Int.add acc (Int.mul r r))
termination_by structural z

private inductive N16State where
  | mk (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 : List Int) (acc : Int)

private def mkStrictN16 (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 : List Int) (v : Int) : N16State :=
  strictInt v fun a => N16State.mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 a

private def n16Step1Raw (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → N16State) : N16State :=
  List.casesOn z (mkStrictN16 [] c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc) fun zv zn =>
  List.casesOn c0 (mkStrictN16 (zv :: zn) [] c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc) fun q0 c0n =>
  List.casesOn c1 (mkStrictN16 (zv :: zn) (q0 :: c0n) [] c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc) fun q1 c1n =>
  List.casesOn c2 (mkStrictN16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) [] c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc) fun q2 c2n =>
  List.casesOn c3 (mkStrictN16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) [] c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc) fun q3 c3n =>
  List.casesOn c4 (mkStrictN16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) [] c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc) fun q4 c4n =>
  List.casesOn c5 (mkStrictN16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) [] c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc) fun q5 c5n =>
  List.casesOn c6 (mkStrictN16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) [] c7 c8 c9 c10 c11 c12 c13 c14 c15 acc) fun q6 c6n =>
  List.casesOn c7 (mkStrictN16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) [] c8 c9 c10 c11 c12 c13 c14 c15 acc) fun q7 c7n =>
  List.casesOn c8 (mkStrictN16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) [] c9 c10 c11 c12 c13 c14 c15 acc) fun q8 c8n =>
  List.casesOn c9 (mkStrictN16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) [] c10 c11 c12 c13 c14 c15 acc) fun q9 c9n =>
  List.casesOn c10 (mkStrictN16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) [] c11 c12 c13 c14 c15 acc) fun q10 c10n =>
  List.casesOn c11 (mkStrictN16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) (q10 :: c10n) [] c12 c13 c14 c15 acc) fun q11 c11n =>
  List.casesOn c12 (mkStrictN16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) (q10 :: c10n) (q11 :: c11n) [] c13 c14 c15 acc) fun q12 c12n =>
  List.casesOn c13 (mkStrictN16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) (q10 :: c10n) (q11 :: c11n) (q12 :: c12n) [] c14 c15 acc) fun q13 c13n =>
  List.casesOn c14 (mkStrictN16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) (q10 :: c10n) (q11 :: c11n) (q12 :: c12n) (q13 :: c13n) [] c15 acc) fun q14 c14n =>
  List.casesOn c15 (mkStrictN16 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) (q10 :: c10n) (q11 :: c11n) (q12 :: c12n) (q13 :: c13n) (q14 :: c14n) [] acc) fun q15 c15n =>
    let r := Int.sub (Int.mul s2 zv) (Int.add (Int.add (Int.add (Int.add (Int.mul u0 q0) (Int.mul u1 q1)) (Int.add (Int.mul u2 q2) (Int.mul u3 q3))) (Int.add (Int.add (Int.mul u4 q4) (Int.mul u5 q5)) (Int.add (Int.mul u6 q6) (Int.mul u7 q7)))) (Int.add (Int.add (Int.add (Int.mul u8 q8) (Int.mul u9 q9)) (Int.add (Int.mul u10 q10) (Int.mul u11 q11))) (Int.add (Int.add (Int.mul u12 q12) (Int.mul u13 q13)) (Int.add (Int.mul u14 q14) (Int.mul u15 q15)))))
    k zn c0n c1n c2n c3n c4n c5n c6n c7n c8n c9n c10n c11n c12n c13n c14n c15n (Int.add acc (Int.mul r r))

private def n16Step2Raw (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → N16State) : N16State :=
  n16Step1Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc fun z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc =>
    n16Step1Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc k

private def n16Step4Raw (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → N16State) : N16State :=
  n16Step2Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc fun z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc =>
    n16Step2Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc k

private def n16Step8Raw (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → N16State) : N16State :=
  n16Step4Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc fun z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc =>
    n16Step4Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc k

private def n16Step16 (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 : Int) (st : N16State) : N16State :=
  N16State.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc =>
    n16Step8Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc fun z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc =>
      n16Step8Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc mkStrictN16

private def chainN16 (f g : N16State → N16State) (st : N16State) : N16State :=
  N16State.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc =>
    List.casesOn z (N16State.mk [] c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc) fun zv zn =>
      N16State.casesOn (f (N16State.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc)) fun zm d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 d12 d13 d14 d15 accMid =>
        List.casesOn zm (N16State.mk [] d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 d12 d13 d14 d15 accMid) fun zv2 zmn =>
          List.casesOn d0 (N16State.mk (zv2 :: zmn) [] d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 d12 d13 d14 d15 accMid) fun q0 d0n =>
            g (N16State.mk (zv2 :: zmn) (q0 :: d0n) d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 d12 d13 d14 d15 accMid)

private def n16Run32 (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 : Int) (st : N16State) : N16State := chainN16 (n16Step16 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) (n16Step16 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) st
private def n16Run64 (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 : Int) (st : N16State) : N16State := chainN16 (n16Run32 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) (n16Run32 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) st
private def n16Run128 (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 : Int) (st : N16State) : N16State := chainN16 (n16Run64 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) (n16Run64 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) st
private def n16Run256 (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 : Int) (st : N16State) : N16State := chainN16 (n16Run128 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) (n16Run128 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) st
private def n16Run512 (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 : Int) (st : N16State) : N16State := chainN16 (n16Run256 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) (n16Run256 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) st
private def n16Run1024 (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 : Int) (st : N16State) : N16State := chainN16 (n16Run512 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) (n16Run512 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) st
private def n16Run2048 (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 : Int) (st : N16State) : N16State := chainN16 (n16Run1024 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) (n16Run1024 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) st
private def n16Run4096 (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 : Int) (st : N16State) : N16State := chainN16 (n16Run2048 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) (n16Run2048 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) st
private def n16Run8192 (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 : Int) (st : N16State) : N16State := chainN16 (n16Run4096 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) (n16Run4096 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) st
private def n16Run16384 (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 : Int) (st : N16State) : N16State := chainN16 (n16Run8192 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) (n16Run8192 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) st

private def n16SlowTail (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 : Int) (z : List Int) : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → Int :=
  match z with
  | [] => fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ acc => acc
  | zv :: zn => fun c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc =>
    let q0 := headInt c0
    let c0n := tailInt c0
    let q1 := headInt c1
    let c1n := tailInt c1
    let q2 := headInt c2
    let c2n := tailInt c2
    let q3 := headInt c3
    let c3n := tailInt c3
    let q4 := headInt c4
    let c4n := tailInt c4
    let q5 := headInt c5
    let c5n := tailInt c5
    let q6 := headInt c6
    let c6n := tailInt c6
    let q7 := headInt c7
    let c7n := tailInt c7
    let q8 := headInt c8
    let c8n := tailInt c8
    let q9 := headInt c9
    let c9n := tailInt c9
    let q10 := headInt c10
    let c10n := tailInt c10
    let q11 := headInt c11
    let c11n := tailInt c11
    let q12 := headInt c12
    let c12n := tailInt c12
    let q13 := headInt c13
    let c13n := tailInt c13
    let q14 := headInt c14
    let c14n := tailInt c14
    let q15 := headInt c15
    let c15n := tailInt c15
    let r := Int.sub (Int.mul s2 zv) (Int.add (Int.add (Int.add (Int.add (Int.mul u0 q0) (Int.mul u1 q1)) (Int.add (Int.mul u2 q2) (Int.mul u3 q3))) (Int.add (Int.add (Int.mul u4 q4) (Int.mul u5 q5)) (Int.add (Int.mul u6 q6) (Int.mul u7 q7)))) (Int.add (Int.add (Int.add (Int.mul u8 q8) (Int.mul u9 q9)) (Int.add (Int.mul u10 q10) (Int.mul u11 q11))) (Int.add (Int.add (Int.mul u12 q12) (Int.mul u13 q13)) (Int.add (Int.mul u14 q14) (Int.mul u15 q15)))))
    n16SlowTail s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 zn c0n c1n c2n c3n c4n c5n c6n c7n c8n c9n c10n c11n c12n c13n c14n c15n (Int.add acc (Int.mul r r))
termination_by structural z

private inductive DotState where
  | mk (xs ys : List Int) (acc : Int)

private def mkStrictDotState (xs ys : List Int) (v : Int) : DotState :=
  strictInt v fun vn => DotState.mk xs ys vn

private def dotStep1Raw (xs ys : List Int) (acc : Int)
    (k : List Int → List Int → Int → DotState) : DotState :=
  List.casesOn xs (mkStrictDotState [] [] acc) fun x xs1 =>
    List.casesOn ys (mkStrictDotState [] [] acc) fun y ys1 =>
      k xs1 ys1 (Int.add acc (Int.mul x y))

private def dotStep2Raw (xs ys : List Int) (acc : Int)
    (k : List Int → List Int → Int → DotState) : DotState :=
  dotStep1Raw xs ys acc fun xs ys acc => dotStep1Raw xs ys acc k

private def dotStep4Raw (xs ys : List Int) (acc : Int)
    (k : List Int → List Int → Int → DotState) : DotState :=
  dotStep2Raw xs ys acc fun xs ys acc => dotStep2Raw xs ys acc k

private def dotStep8Raw (xs ys : List Int) (acc : Int)
    (k : List Int → List Int → Int → DotState) : DotState :=
  dotStep4Raw xs ys acc fun xs ys acc => dotStep4Raw xs ys acc k

private def dotStep16 (st : DotState) : DotState :=
  DotState.casesOn st fun xs ys acc =>
    dotStep8Raw xs ys acc fun xs ys acc => dotStep8Raw xs ys acc mkStrictDotState

private def chainDot (f g : DotState → DotState) (st : DotState) : DotState :=
  DotState.casesOn st fun xs ys acc =>
    List.casesOn xs (DotState.mk [] [] acc) fun x xs1 =>
      List.casesOn ys (DotState.mk [] [] acc) fun y ys1 =>
        DotState.casesOn (f (DotState.mk (x :: xs1) (y :: ys1) acc)) fun xsMid ysMid accMid =>
          List.casesOn xsMid (DotState.mk [] [] accMid) fun xm xsMid1 =>
            List.casesOn ysMid (DotState.mk [] [] accMid) fun ym ysMid1 =>
              g (DotState.mk (xm :: xsMid1) (ym :: ysMid1) accMid)

private def dotRun32 (st : DotState) : DotState := chainDot dotStep16 dotStep16 st
private def dotRun64 (st : DotState) : DotState := chainDot dotRun32 dotRun32 st
private def dotRun128 (st : DotState) : DotState := chainDot dotRun64 dotRun64 st
private def dotRun256 (st : DotState) : DotState := chainDot dotRun128 dotRun128 st
private def dotRun512 (st : DotState) : DotState := chainDot dotRun256 dotRun256 st
private def dotRun1024 (st : DotState) : DotState := chainDot dotRun512 dotRun512 st
private def dotRun2048 (st : DotState) : DotState := chainDot dotRun1024 dotRun1024 st
private def dotRun4096 (st : DotState) : DotState := chainDot dotRun2048 dotRun2048 st
private def dotRun8192 (st : DotState) : DotState := chainDot dotRun4096 dotRun4096 st
private def dotRun16384 (st : DotState) : DotState := chainDot dotRun8192 dotRun8192 st

private def strictNat {α : Type} (v : Nat) (k : Nat → α) : α :=
  Nat.casesOn v (k 0) (fun m => k (Nat.succ m))

private inductive LenState where
  | mk (xs : List Int) (acc : Nat)

private def mkStrictLen (xs : List Int) (v : Nat) : LenState :=
  strictNat v fun n => LenState.mk xs n

private def lenStep1Raw (xs : List Int) (acc : Nat)
    (k : List Int → Nat → LenState) : LenState :=
  List.casesOn xs (mkStrictLen [] acc) fun _ xs1 =>
    k xs1 (Nat.succ acc)

private def lenStep2Raw (xs : List Int) (acc : Nat)
    (k : List Int → Nat → LenState) : LenState :=
  lenStep1Raw xs acc fun xs acc => lenStep1Raw xs acc k

private def lenStep4Raw (xs : List Int) (acc : Nat)
    (k : List Int → Nat → LenState) : LenState :=
  lenStep2Raw xs acc fun xs acc => lenStep2Raw xs acc k

private def lenStep8Raw (xs : List Int) (acc : Nat)
    (k : List Int → Nat → LenState) : LenState :=
  lenStep4Raw xs acc fun xs acc => lenStep4Raw xs acc k

private def lenStep16 (st : LenState) : LenState :=
  LenState.casesOn st fun xs acc =>
    lenStep8Raw xs acc fun xs acc => lenStep8Raw xs acc mkStrictLen

private def chainLen (f g : LenState → LenState) (st : LenState) : LenState :=
  LenState.casesOn st fun xs acc =>
    List.casesOn xs (LenState.mk [] acc) fun x xs1 =>
      LenState.casesOn (f (LenState.mk (x :: xs1) acc)) fun xsMid accMid =>
        List.casesOn xsMid (LenState.mk [] accMid) fun xm xsMid1 =>
          g (LenState.mk (xm :: xsMid1) accMid)

private def lenRun32 (st : LenState) : LenState := chainLen lenStep16 lenStep16 st
private def lenRun64 (st : LenState) : LenState := chainLen lenRun32 lenRun32 st
private def lenRun128 (st : LenState) : LenState := chainLen lenRun64 lenRun64 st
private def lenRun256 (st : LenState) : LenState := chainLen lenRun128 lenRun128 st
private def lenRun512 (st : LenState) : LenState := chainLen lenRun256 lenRun256 st
private def lenRun1024 (st : LenState) : LenState := chainLen lenRun512 lenRun512 st
private def lenRun2048 (st : LenState) : LenState := chainLen lenRun1024 lenRun1024 st
private def lenRun4096 (st : LenState) : LenState := chainLen lenRun2048 lenRun2048 st
private def lenRun8192 (st : LenState) : LenState := chainLen lenRun4096 lenRun4096 st
private def lenRun16384 (st : LenState) : LenState := chainLen lenRun8192 lenRun8192 st

private def lenSlow (xs : List Int) : Nat → Nat :=
  match xs with
  | [] => fun acc => acc
  | _ :: xs' => fun acc => lenSlow xs' (Nat.succ acc)
termination_by structural xs

/-- `List Int` length evaluator: a fast path of `16,384` unrolled binary-CPS steps followed by
    plain recursion on any remainder, so it returns the length of every list
    (`fastLen16384_eq_length`). The number in the name is the size of the fast path, not a bound
    on the input. -/
def fastLen16384 (xs : List Int) : Nat :=
  LenState.casesOn (lenRun16384 (LenState.mk xs 0)) fun xsRem acc =>
    lenSlow xsRem acc

/-- Rectangularity check `∀ row ∈ rows, row.length = d`, computed with `fastLen16384`
    (`fastAllRowsLen16384_eq_true_iff`). -/
def fastAllRowsLen16384 (d : Nat) (rows : List (List Int)) : Bool :=
  match rows with
  | [] => true
  | row :: rows' => (fastLen16384 row == d) && fastAllRowsLen16384 d rows'
termination_by structural rows

private def listDotSlow (xs : List Int) : List Int → Int → Int :=
  match xs with
  | [] => fun _ acc => acc
  | x :: xs' => fun ys acc =>
    match ys with
    | [] => acc
    | y :: ys' => listDotSlow xs' ys' (Int.add acc (Int.mul x y))
termination_by structural xs

/-- Exact integer dot product over `List Int` in $O(d)$ bounded-depth kernel steps (`[]` axioms). -/
def listDot (xs ys : List Int) : Int :=
  DotState.casesOn (dotRun16384 (DotState.mk xs ys 0)) fun xsRem ysRem acc =>
    listDotSlow xsRem ysRem acc

private def rowMatVecSlow (u : List Int) (rows : List (List Int)) : List Int :=
  match rows with
  | [] => []
  | row :: rows' => listDot row u :: rowMatVecSlow u rows'
termination_by structural rows

private def eval8Cols (u c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (tail : List Int) : List Int :=
  M8State.casesOn (m8Run16384 (M8State.mk u c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0))
    fun uRem d0 d1 d2 d3 d4 d5 d6 d7 a0 a1 a2 a3 a4 a5 a6 a7 =>
      listDotSlow d0 uRem a0 :: listDotSlow d1 uRem a1 ::
      listDotSlow d2 uRem a2 :: listDotSlow d3 uRem a3 ::
      listDotSlow d4 uRem a4 :: listDotSlow d5 uRem a5 ::
      listDotSlow d6 uRem a6 :: listDotSlow d7 uRem a7 :: tail

private def eval4Cols (u c0 c1 c2 c3 : List Int) (tail : List Int) : List Int :=
  M4State.casesOn (m4Run16384 (M4State.mk u c0 c1 c2 c3 0 0 0 0))
    fun uRem d0 d1 d2 d3 a0 a1 a2 a3 =>
      listDotSlow d0 uRem a0 :: listDotSlow d1 uRem a1 ::
      listDotSlow d2 uRem a2 :: listDotSlow d3 uRem a3 :: tail

private def rowMatVecTail4 (u : List Int) (rows : List (List Int)) : List Int :=
  List.casesOn rows [] fun c0 r1 =>
  List.casesOn r1 [listDot c0 u] fun c1 r2 =>
  List.casesOn r2 [listDot c0 u, listDot c1 u] fun c2 r3 =>
  List.casesOn r3 [listDot c0 u, listDot c1 u, listDot c2 u] fun c3 r4 =>
    eval4Cols u c0 c1 c2 c3 (rowMatVecSlow u r4)

private def rowMatVecBlock (u : List Int) (rows : List (List Int))
    (cont : List (List Int) → List Int) : List Int :=
  List.casesOn rows [] fun c0 r1 =>
  List.casesOn r1 [listDot c0 u] fun c1 r2 =>
  List.casesOn r2 [listDot c0 u, listDot c1 u] fun c2 r3 =>
  List.casesOn r3 [listDot c0 u, listDot c1 u, listDot c2 u] fun c3 r4 =>
  List.casesOn r4 (eval4Cols u c0 c1 c2 c3 []) fun c4 r5 =>
  List.casesOn r5 (eval4Cols u c0 c1 c2 c3 [listDot c4 u]) fun c5 r6 =>
  List.casesOn r6 (eval4Cols u c0 c1 c2 c3 [listDot c4 u, listDot c5 u]) fun c6 r7 =>
  List.casesOn r7 (eval4Cols u c0 c1 c2 c3 [listDot c4 u, listDot c5 u, listDot c6 u]) fun c7 r8 =>
    eval8Cols u c0 c1 c2 c3 c4 c5 c6 c7 (cont r8)

/-- Row-major matrix-vector product `W u` (`rows` has `r` rows of length `k`) using fused 8-row and
    4-row binary-CPS passes (`[]` axioms). -/
def rowMatVec (rows : List (List Int)) (u : List Int) : List Int :=
  forceShortVec (
    rowMatVecBlock u rows fun r8 =>
    rowMatVecBlock u r8 fun r16 =>
    rowMatVecBlock u r16 fun r24 =>
    rowMatVecBlock u r24 fun r32 =>
    rowMatVecBlock u r32 fun r40 =>
    rowMatVecBlock u r40 fun r48 =>
    rowMatVecBlock u r48 fun r56 =>
    rowMatVecBlock u r56 fun r64 =>
      rowMatVecTail4 u r64)

/-- Column-major transpose-matrix-vector product `Qᵀ z` (`cols` has `k` columns of length `d`). -/
def colMatTransposeVec (cols : List (List Int)) (z : List Int) : List Int :=
  rowMatVec cols z

/-- Exact squared Euclidean norm `⟨xs, xs⟩` over `List Int`. -/
def listNormSq (xs : List Int) : Int :=
  listDot xs xs

/-- Exact $\ell_1$ norm `∑_i |xs_i|` over `List Int` (`[]` axioms). -/
def listL1Norm (xs : List Int) : Int :=
  match xs with
  | [] => 0
  | x :: xs' => Int.add (intAbs x) (listL1Norm xs')
termination_by structural xs

/-- Coordinatewise difference `xs - ys` over `List Int`. -/
def listSub (xs : List Int) : List Int → List Int :=
  match xs with
  | [] => fun _ => []
  | x :: xs' => fun ys =>
    match ys with
    | [] => []
    | y :: ys' => Int.sub x y :: listSub xs' ys'
termination_by structural xs

/-- Scalar multiplication `c · xs` over `List Int`. -/
def listScale (c : Int) (xs : List Int) : List Int :=
  match xs with
  | [] => []
  | x :: xs' => Int.mul c x :: listScale c xs'
termination_by structural xs

/-- Subtracts `c · col` coordinatewise from `acc` (`acc_i - c * col_i`). -/
def listSubScaled (acc col : List Int) (c : Int) : List Int :=
  match acc with
  | [] => []
  | a :: acc' =>
    match col with
    | [] => a :: acc'
    | q :: col' => Int.sub a (Int.mul c q) :: listSubScaled acc' col' c
termination_by structural acc

/-- Linear pass subtracting `∑_j u_j · cols_j` from `acc` (`[]` axioms). -/
def subColsScaled (cols : List (List Int)) : List Int → List Int → List Int :=
  match cols with
  | [] => fun _ acc => acc
  | col :: cols' => fun u acc =>
    match u with
    | [] => acc
    | c :: u' => subColsScaled cols' u' (listSubScaled acc col c)
termination_by structural cols

/-- Dual decomposition residual `s · h - Wᵀ g` over row-major `wRows` (`r` rows of length `k`). -/
def fastDualDecompResidual (s : Int) (wRows : List (List Int)) (h g : List Int) : List Int :=
  forceShortVec (subColsScaled wRows g (listScale s h))

/-- Orthogonal-complement residual vector `(s² · z₂) - Q (Qᵀ z₂)` over `List Int`. -/
def fastResidualVec (s : Int) (qCols : List (List Int)) (z2 : List Int) : List Int :=
  let u2 := colMatTransposeVec qCols z2
  subColsScaled qCols u2 (listScale (Int.mul s s) z2)

/-! ## Fast Residual, Halfspace, Mahalanobis, & Quantized Firewall Evaluators -/

/-- Fast $O(k (d_1 + d_2))$ shared-subspace squared alignment residual `‖Pᵀ z₁ - Qᵀ z₂‖₂²`. -/
def fastAlignmentResidualSq (pCols qCols : List (List Int)) (z1 z2 : List Int) : Int :=
  let u1 := colMatTransposeVec pCols z1
  let u2 := colMatTransposeVec qCols z2
  listNormSq (forceShortVec (listSub u1 u2))

/-- Fast $O(k (d_1 + d_2 + r))$ whitened squared residual `‖W (Pᵀ z₁ - Qᵀ z₂)‖₂²`. -/
def fastWhitenedResidualSq (wRows pCols qCols : List (List Int)) (z1 z2 : List Int) : Int :=
  let u1 := colMatTransposeVec pCols z1
  let u2 := colMatTransposeVec qCols z2
  let delta := forceShortVec (listSub u1 u2)
  listNormSq (rowMatVec wRows delta)

/-- Square-root-free two-term Cauchy–Schwarz certificate deciding `(√xSq + √ySq)² ≤ mBound²`. -/
def fastTwoTermSqrtFreeCert (xSq ySq mBound : Int) : Bool :=
  decide
    (0 ≤ mBound ∧
     0 ≤ xSq ∧
     0 ≤ ySq ∧
     xSq + ySq ≤ mBound * mBound ∧
     4 * xSq * ySq ≤ (mBound * mBound - xSq - ySq) * (mBound * mBound - xSq - ySq))

/-- Fast $O(k \cdot d_2)$ isotropic single-pass halfspace certificate on target `z₂`. -/
def fastSinglePassHalfspaceCert (qCols : List (List Int)) (h : List Int)
    (tau epsAlignSq : Int) (z2 : List Int) : Bool :=
  let u2 := colMatTransposeVec qCols z2
  let m2 := listDot h u2 - tau
  decide (0 ≤ m2 ∧ listNormSq h * epsAlignSq ≤ m2 * m2)

/-- Fast $O(k (d_2 + r))$ dilution-free Mahalanobis single-pass halfspace certificate on `z₂`. -/
def fastMahalanobisHalfspaceCert (qCols wRows : List (List Int)) (h g : List Int)
    (s tau epsMahSq epsIsoSq : Int) (z2 : List Int) : Bool :=
  let u2 := colMatTransposeVec qCols z2
  let m2 := listDot h u2 - tau
  let rH := fastDualDecompResidual s wRows h g
  decide (0 ≤ m2) &&
    fastTwoTermSqrtFreeCert (listNormSq g * epsMahSq) (listNormSq rH * epsIsoSq) (s * m2)

private def fastNullResidualSqSlow (s : Int) (qCols : List (List Int)) (u2 z2 : List Int) : Int :=
  listNormSq (subColsScaled qCols u2 (listScale (Int.mul s s) z2))

private def colsDotHead (cols : List (List Int)) : List Int → Int :=
  match cols with
  | [] => fun _ => 0
  | col :: cols' => fun u =>
    match u with
    | [] => 0
    | c :: u' => c * headInt col + colsDotHead cols' u'
termination_by structural cols

private def colsTail (cols : List (List Int)) : List (List Int) :=
  match cols with
  | [] => []
  | col :: cols' => tailInt col :: colsTail cols'
termination_by structural cols

private def withForcedList {α : Type} (xs : List Int) (k : List Int → α) : α :=
  List.casesOn xs (k []) fun x xs' => k (x :: xs')

private def cdhStep1 (f : List (List Int) → List Int → Int)
    (cols : List (List Int)) (u : List Int) : Int :=
  List.casesOn cols 0 fun col cols' =>
    List.casesOn u 0 fun c u' =>
      Int.add (Int.mul c (headInt col)) (f cols' u')

private def cdh4 (f : List (List Int) → List Int → Int) : List (List Int) → List Int → Int :=
  cdhStep1 (cdhStep1 (cdhStep1 (cdhStep1 f)))

private def cdh16 (f : List (List Int) → List Int → Int) : List (List Int) → List Int → Int :=
  cdh4 (cdh4 (cdh4 (cdh4 f)))

private def colsDotHeadFast (cols : List (List Int)) (u : List Int) : Int :=
  cdh16 (cdh16 (cdh16 (cdh16 colsDotHead))) cols u

private def scsSlow {α : Type} (cols : List (List Int)) :
    (List (List Int) → α) → α :=
  match cols with
  | [] => fun k => k []
  | col :: cols' => fun k =>
    List.casesOn col
      (scsSlow cols' fun rest => k ([] :: rest))
      (fun h t => scsSlow cols' fun rest => k ((h :: t) :: rest))
termination_by structural cols

private def scsStep1 {α : Type}
    (f : List (List Int) → (List (List Int) → α) → α)
    (cols : List (List Int)) (k : List (List Int) → α) : α :=
  List.casesOn cols (k []) fun col cols' =>
    List.casesOn col
      (f cols' fun rest => k ([] :: rest))
      (fun h t => f cols' fun rest => k ((h :: t) :: rest))

private def scs4 {α : Type} (f : List (List Int) → (List (List Int) → α) → α) :
    List (List Int) → (List (List Int) → α) → α :=
  scsStep1 (scsStep1 (scsStep1 (scsStep1 f)))

private def scs16 {α : Type} (f : List (List Int) → (List (List Int) → α) → α) :
    List (List Int) → (List (List Int) → α) → α :=
  scs4 (scs4 (scs4 (scs4 f)))

private def withStrictColsSpine {α : Type} (cols : List (List Int))
    (k : List (List Int) → α) : α :=
  scs16 (scs16 (scs16 (scs16 scsSlow))) cols k

private def ctsSlow {α : Type} (cols : List (List Int)) :
    (List (List Int) → α) → α :=
  match cols with
  | [] => fun k => k []
  | col :: cols' => fun k =>
    List.casesOn (tailInt col)
      (ctsSlow cols' fun rest => k ([] :: rest))
      (fun h t => ctsSlow cols' fun rest => k ((h :: t) :: rest))
termination_by structural cols

private def ctsStep1 {α : Type}
    (f : List (List Int) → (List (List Int) → α) → α)
    (cols : List (List Int)) (k : List (List Int) → α) : α :=
  List.casesOn cols (k []) fun col cols' =>
    List.casesOn (tailInt col)
      (f cols' fun rest => k ([] :: rest))
      (fun h t => f cols' fun rest => k ((h :: t) :: rest))

private def cts4 {α : Type} (f : List (List Int) → (List (List Int) → α) → α) :
    List (List Int) → (List (List Int) → α) → α :=
  ctsStep1 (ctsStep1 (ctsStep1 (ctsStep1 f)))

private def cts16 {α : Type} (f : List (List Int) → (List (List Int) → α) → α) :
    List (List Int) → (List (List Int) → α) → α :=
  cts4 (cts4 (cts4 (cts4 f)))

private def colsTailStrict {α : Type} (cols : List (List Int))
    (k : List (List Int) → α) : α :=
  cts16 (cts16 (cts16 (cts16 ctsSlow))) cols k

private inductive NGenState where
  | mk (z : List Int) (cols : List (List Int)) (acc : Int)

private def mkStrictNGen (z : List Int) (cols : List (List Int)) (v : Int) : NGenState :=
  strictInt v fun a => NGenState.mk z cols a

private def nGenStep1Raw (s2 : Int) (u : List Int)
    (z : List Int) (cols : List (List Int)) (acc : Int)
    (k : List Int → List (List Int) → Int → NGenState) : NGenState :=
  List.casesOn z (mkStrictNGen [] cols acc) fun zv zn =>
    strictInt (Int.sub (Int.mul s2 zv) (colsDotHeadFast cols u)) fun r =>
    strictInt (Int.add acc (Int.mul r r)) fun acc1 =>
      colsTailStrict cols fun cols1 =>
        k zn cols1 acc1

private def nGenStep1 (s2 : Int) (u : List Int) (st : NGenState) : NGenState :=
  NGenState.casesOn st fun z cols acc =>
    nGenStep1Raw s2 u z cols acc mkStrictNGen

private def chainNGen (f g : NGenState → NGenState) (st : NGenState) : NGenState :=
  NGenState.casesOn st fun z cols acc =>
    List.casesOn z (NGenState.mk [] cols acc) fun zv zn =>
      NGenState.casesOn (f (NGenState.mk (zv :: zn) cols acc)) fun zm colsm accm =>
        List.casesOn zm (NGenState.mk [] colsm accm) fun zv2 zmn =>
          g (NGenState.mk (zv2 :: zmn) colsm accm)

private def nGenRun2 (s2 : Int) (u : List Int) (st : NGenState) : NGenState := chainNGen (nGenStep1 s2 u) (nGenStep1 s2 u) st
private def nGenRun4 (s2 : Int) (u : List Int) (st : NGenState) : NGenState := chainNGen (nGenRun2 s2 u) (nGenRun2 s2 u) st
private def nGenRun8 (s2 : Int) (u : List Int) (st : NGenState) : NGenState := chainNGen (nGenRun4 s2 u) (nGenRun4 s2 u) st
private def nGenRun16 (s2 : Int) (u : List Int) (st : NGenState) : NGenState := chainNGen (nGenRun8 s2 u) (nGenRun8 s2 u) st
private def nGenRun32 (s2 : Int) (u : List Int) (st : NGenState) : NGenState := chainNGen (nGenRun16 s2 u) (nGenRun16 s2 u) st
private def nGenRun64 (s2 : Int) (u : List Int) (st : NGenState) : NGenState := chainNGen (nGenRun32 s2 u) (nGenRun32 s2 u) st
private def nGenRun128 (s2 : Int) (u : List Int) (st : NGenState) : NGenState := chainNGen (nGenRun64 s2 u) (nGenRun64 s2 u) st
private def nGenRun256 (s2 : Int) (u : List Int) (st : NGenState) : NGenState := chainNGen (nGenRun128 s2 u) (nGenRun128 s2 u) st
private def nGenRun512 (s2 : Int) (u : List Int) (st : NGenState) : NGenState := chainNGen (nGenRun256 s2 u) (nGenRun256 s2 u) st
private def nGenRun1024 (s2 : Int) (u : List Int) (st : NGenState) : NGenState := chainNGen (nGenRun512 s2 u) (nGenRun512 s2 u) st
private def nGenRun2048 (s2 : Int) (u : List Int) (st : NGenState) : NGenState := chainNGen (nGenRun1024 s2 u) (nGenRun1024 s2 u) st
private def nGenRun4096 (s2 : Int) (u : List Int) (st : NGenState) : NGenState := chainNGen (nGenRun2048 s2 u) (nGenRun2048 s2 u) st
private def nGenRun8192 (s2 : Int) (u : List Int) (st : NGenState) : NGenState := chainNGen (nGenRun4096 s2 u) (nGenRun4096 s2 u) st
private def nGenRun16384 (s2 : Int) (u : List Int) (st : NGenState) : NGenState := chainNGen (nGenRun8192 s2 u) (nGenRun8192 s2 u) st

private def nullSlowGen (s2 : Int) (z : List Int)
    (cols : List (List Int)) (u : List Int) (acc : Int) : Int :=
  match z with
  | [] => acc
  | zv :: zn =>
    let r := s2 * zv - colsDotHead cols u
    nullSlowGen s2 zn (colsTail cols) u (acc + r * r)
termination_by structural z

private def nGenFast (s2 : Int) (cols : List (List Int)) (u2 z2 : List Int) : Int :=
  withForcedList u2 fun u2Strict =>
  withStrictColsSpine cols fun colsStrict =>
    NGenState.casesOn (nGenRun16384 s2 u2Strict (NGenState.mk z2 colsStrict 0)) fun zRem colsRem acc =>
      nullSlowGen s2 zRem colsRem u2Strict acc

/-- Fast zero-allocation $O(k \cdot d_2)$ orthogonal null-space squared energy `‖(s² · z₂) - Q (Qᵀ z₂)‖₂²`
    with fused `16,384`-step streaming accumulators for `k ∈ {8, 12, 16}` and bounded-depth `16,384`-step
    binary-CPS fallback for arbitrary `k : Nat`. -/
def fastNullResidualSq (s : Int) (qCols : List (List Int)) (z2 : List Int) : Int :=
  let u2 := colMatTransposeVec qCols z2
  strictInt (Int.mul s s) fun s2 =>
  List.casesOn qCols (nGenFast s2 qCols u2 z2) fun c0 r1 =>
  List.casesOn r1 (nGenFast s2 qCols u2 z2) fun c1 r2 =>
  List.casesOn r2 (nGenFast s2 qCols u2 z2) fun c2 r3 =>
  List.casesOn r3 (nGenFast s2 qCols u2 z2) fun c3 r4 =>
  List.casesOn r4 (nGenFast s2 qCols u2 z2) fun c4 r5 =>
  List.casesOn r5 (nGenFast s2 qCols u2 z2) fun c5 r6 =>
  List.casesOn r6 (nGenFast s2 qCols u2 z2) fun c6 r7 =>
  List.casesOn r7 (nGenFast s2 qCols u2 z2) fun c7 r8 =>
  List.casesOn r8
    (List.casesOn u2 (nGenFast s2 qCols u2 z2) fun u0 w1 =>
     List.casesOn w1 (nGenFast s2 qCols u2 z2) fun u1 w2 =>
     List.casesOn w2 (nGenFast s2 qCols u2 z2) fun u2_ w3 =>
     List.casesOn w3 (nGenFast s2 qCols u2 z2) fun u3 w4 =>
     List.casesOn w4 (nGenFast s2 qCols u2 z2) fun u4 w5 =>
     List.casesOn w5 (nGenFast s2 qCols u2 z2) fun u5 w6 =>
     List.casesOn w6 (nGenFast s2 qCols u2 z2) fun u6 w7 =>
     List.casesOn w7 (nGenFast s2 qCols u2 z2) fun u7 w8 =>
     List.casesOn w8
       (N8State.casesOn (n8Run16384 s2 u0 u1 u2_ u3 u4 u5 u6 u7 (N8State.mk z2 c0 c1 c2 c3 c4 c5 c6 c7 0))
         fun zRem d0 d1 d2 d3 d4 d5 d6 d7 acc =>
           n8SlowTail s2 u0 u1 u2_ u3 u4 u5 u6 u7 zRem d0 d1 d2 d3 d4 d5 d6 d7 acc)
       fun _ _ => nGenFast s2 qCols u2 z2)
    fun c8 r9 =>
    List.casesOn r9 (nGenFast s2 qCols u2 z2) fun c9 r10 =>
    List.casesOn r10 (nGenFast s2 qCols u2 z2) fun c10 r11 =>
    List.casesOn r11 (nGenFast s2 qCols u2 z2) fun c11 r12 =>
    List.casesOn r12
      (List.casesOn u2 (nGenFast s2 qCols u2 z2) fun u0 w1 =>
       List.casesOn w1 (nGenFast s2 qCols u2 z2) fun u1 w2 =>
       List.casesOn w2 (nGenFast s2 qCols u2 z2) fun u2_ w3 =>
       List.casesOn w3 (nGenFast s2 qCols u2 z2) fun u3 w4 =>
       List.casesOn w4 (nGenFast s2 qCols u2 z2) fun u4 w5 =>
       List.casesOn w5 (nGenFast s2 qCols u2 z2) fun u5 w6 =>
       List.casesOn w6 (nGenFast s2 qCols u2 z2) fun u6 w7 =>
       List.casesOn w7 (nGenFast s2 qCols u2 z2) fun u7 w8 =>
       List.casesOn w8 (nGenFast s2 qCols u2 z2) fun u8 w9 =>
       List.casesOn w9 (nGenFast s2 qCols u2 z2) fun u9 w10 =>
       List.casesOn w10 (nGenFast s2 qCols u2 z2) fun u10 w11 =>
       List.casesOn w11 (nGenFast s2 qCols u2 z2) fun u11 w12 =>
       List.casesOn w12
         (N12State.casesOn (n12Run16384 s2 u0 u1 u2_ u3 u4 u5 u6 u7 u8 u9 u10 u11 (N12State.mk z2 c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 0))
           fun zRem d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 acc =>
             n12SlowTail s2 u0 u1 u2_ u3 u4 u5 u6 u7 u8 u9 u10 u11 zRem d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 acc)
         fun _ _ => nGenFast s2 qCols u2 z2)
      fun c12 r13 =>
      List.casesOn r13 (nGenFast s2 qCols u2 z2) fun c13 r14 =>
      List.casesOn r14 (nGenFast s2 qCols u2 z2) fun c14 r15 =>
      List.casesOn r15 (nGenFast s2 qCols u2 z2) fun c15 r16 =>
      List.casesOn r16
        (List.casesOn u2 (nGenFast s2 qCols u2 z2) fun u0 w1 =>
         List.casesOn w1 (nGenFast s2 qCols u2 z2) fun u1 w2 =>
         List.casesOn w2 (nGenFast s2 qCols u2 z2) fun u2_ w3 =>
         List.casesOn w3 (nGenFast s2 qCols u2 z2) fun u3 w4 =>
         List.casesOn w4 (nGenFast s2 qCols u2 z2) fun u4 w5 =>
         List.casesOn w5 (nGenFast s2 qCols u2 z2) fun u5 w6 =>
         List.casesOn w6 (nGenFast s2 qCols u2 z2) fun u6 w7 =>
         List.casesOn w7 (nGenFast s2 qCols u2 z2) fun u7 w8 =>
         List.casesOn w8 (nGenFast s2 qCols u2 z2) fun u8 w9 =>
         List.casesOn w9 (nGenFast s2 qCols u2 z2) fun u9 w10 =>
         List.casesOn w10 (nGenFast s2 qCols u2 z2) fun u10 w11 =>
         List.casesOn w11 (nGenFast s2 qCols u2 z2) fun u11 w12 =>
         List.casesOn w12 (nGenFast s2 qCols u2 z2) fun u12 w13 =>
         List.casesOn w13 (nGenFast s2 qCols u2 z2) fun u13 w14 =>
         List.casesOn w14 (nGenFast s2 qCols u2 z2) fun u14 w15 =>
         List.casesOn w15 (nGenFast s2 qCols u2 z2) fun u15 w16 =>
         List.casesOn w16
           (N16State.casesOn (n16Run16384 s2 u0 u1 u2_ u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (N16State.mk z2 c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 0))
             fun zRem d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 d12 d13 d14 d15 acc =>
               n16SlowTail s2 u0 u1 u2_ u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 zRem d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 d12 d13 d14 d15 acc)
           fun _ _ => nGenFast s2 qCols u2 z2)
        fun _ _ => nGenFast s2 qCols u2 z2

/-- Coordinatewise Euclidean lattice quantizer `⌊x / q⌋` over `List Int`. -/
def listQuantize (q : Int) (xs : List Int) : List Int :=
  match xs with
  | [] => []
  | x :: xs' => quantizeCoord q x :: listQuantize q xs'
termination_by structural xs

/-- List-backed 3-way decision of the quantized `Q Qᵀ` concept-subspace firewall. -/
inductive FastFirewallDecision where
  | PassQuantized (code : List Int)
  | AbstainMargin
  | RejectNullAnomaly
  deriving DecidableEq, Repr

/-- Zero-axiom (`[]`) structural boolean equality on `List Int`. -/
def listEqBool (xs : List Int) : List Int → Bool :=
  match xs with
  | [] => fun ys =>
    match ys with
    | [] => true
    | _ :: _ => false
  | x :: xs' => fun ys =>
    match ys with
    | [] => false
    | y :: ys' => decide (x = y) && listEqBool xs' ys'
termination_by structural xs

/-- Zero-axiom (`[]`) structural boolean equality on `FastFirewallDecision` for closed `decide`
    instances. -/
def fastFirewallDecisionEqBool (d1 d2 : FastFirewallDecision) : Bool :=
  FastFirewallDecision.casesOn d1
    (fun c1 => FastFirewallDecision.casesOn d2 (fun c2 => listEqBool c1 c2) false false)
    (FastFirewallDecision.casesOn d2 (fun _ => false) true false)
    (FastFirewallDecision.casesOn d2 (fun _ => false) false true)

/-- Fast $O(k \cdot d_2)$ 3-regime quantized `Q Qᵀ` firewall sharing the projection `u₂ = Qᵀ z₂`
    via `whnfCache` between `fastNullResidualSq` and lattice quantization (`[]` axioms). -/
def fastEvaluateFirewall
    (qCols : List (List Int)) (h : List Int)
    (s q tau epsAlignSq epsNullSq : Int)
    (z2 : List Int) : FastFirewallDecision :=
  let nullSq := fastNullResidualSq s qCols z2
  if ¬ (nullSq ≤ epsNullSq) then
    FastFirewallDecision.RejectNullAnomaly
  else
    let u2 := colMatTransposeVec qCols z2
    let code := forceShortVec (listQuantize q u2)
    let mEff := listDot h (listScale q code) - q * listL1Norm h - tau
    if 0 < q ∧ 0 ≤ mEff ∧ listNormSq h * epsAlignSq ≤ mEff * mEff then
      FastFirewallDecision.PassQuantized code
    else
      FastFirewallDecision.AbstainMargin

/-- Converts a `FastFirewallDecision` into its canonical `FirewallDecision k` counterpart. -/
def firewallDecisionOfFast (k : Nat) (d : FastFirewallDecision) : FirewallDecision k :=
  match d with
  | .PassQuantized code => .PassQuantized (vecOfList k code)
  | .AbstainMargin => .AbstainMargin
  | .RejectNullAnomaly => .RejectNullAnomaly

/-! ## Constructive Binary-CPS Equivalence & Reflection Lemmas (`0` `Classical.choice`) -/

private theorem strictInt_eq {α : Type} (v : Int) (k : Int → α) :
    strictInt v k = k v := by
  cases v with
  | ofNat n => cases n <;> rfl
  | negSucc n => cases n <;> rfl

private def revEval (st : RevState) : List Int :=
  RevState.casesOn st fun xs acc => List.reverseAux xs acc

private theorem revStep1_eval (st : RevState) : revEval (revStep1 st) = revEval st := by
  cases st with
  | mk xs acc =>
    cases xs with
    | nil => rfl
    | cons x xs1 =>
      unfold revStep1
      dsimp only
      rw [strictInt_eq]
      rfl

private theorem chainRev_eval (f g : RevState → RevState)
    (hf : ∀ s, revEval (f s) = revEval s)
    (hg : ∀ s, revEval (g s) = revEval s)
    (st : RevState) : revEval (chainRev f g st) = revEval st := by
  cases st with
  | mk xs acc =>
    cases xs with
    | nil => rfl
    | cons x xs1 =>
      unfold chainRev
      dsimp only
      have hf1 := hf (RevState.mk (x :: xs1) acc)
      cases hfm : f (RevState.mk (x :: xs1) acc) with
      | mk xsMid accMid =>
        rw [hfm] at hf1
        dsimp only [revEval] at hf1 ⊢
        cases xsMid with
        | nil => exact hf1
        | cons xm xsMid1 =>
          dsimp only
          exact Eq.trans (hg (RevState.mk (xm :: xsMid1) accMid)) hf1

private theorem strictRevSlow_eq (xs acc : List Int) :
    strictRevSlow xs acc = List.reverseAux xs acc := by
  induction xs generalizing acc with
  | nil => rfl
  | cons x xs' ih =>
    unfold strictRevSlow
    rw [strictInt_eq]
    exact ih (x :: acc)

private theorem strictRevFast_eq (xs acc : List Int) :
    strictRevFast xs acc = List.reverseAux xs acc := by
  have h1 := revStep1_eval
  have h2 := chainRev_eval revStep1 revStep1 h1 h1
  have h4 := chainRev_eval revRun2 revRun2 h2 h2
  have h8 := chainRev_eval revRun4 revRun4 h4 h4
  have h16 := chainRev_eval revRun8 revRun8 h8 h8
  have h32 := chainRev_eval revRun16 revRun16 h16 h16
  have h64 := chainRev_eval revRun32 revRun32 h32 h32
  have h128 := chainRev_eval revRun64 revRun64 h64 h64
  have h256 := chainRev_eval revRun128 revRun128 h128 h128
  have hRun : revEval (revRun256 (RevState.mk xs acc)) = revEval (RevState.mk xs acc) :=
    h256 (RevState.mk xs acc)
  unfold strictRevFast
  cases hr : revRun256 (RevState.mk xs acc) with
  | mk xsRem accMid =>
    rw [hr] at hRun
    dsimp only [revEval] at hRun ⊢
    rw [strictRevSlow_eq]
    exact hRun

private theorem strictNat_eq {α : Type} (v : Nat) (k : Nat → α) :
    strictNat v k = k v := by
  cases v <;> rfl

private def lenEval (st : LenState) : Nat :=
  LenState.casesOn st fun xs acc => lenSlow xs acc

private theorem mkStrictLen_eval (xs : List Int) (v : Nat) :
    lenEval (mkStrictLen xs v) = lenSlow xs v := by
  unfold mkStrictLen
  rw [strictNat_eq]
  rfl

private theorem lenStep1Raw_eval (xs : List Int) (acc : Nat)
    (k : List Int → Nat → LenState)
    (hk : ∀ a b, lenEval (k a b) = lenSlow a b) :
    lenEval (lenStep1Raw xs acc k) = lenSlow xs acc := by
  cases xs with
  | nil =>
    unfold lenStep1Raw
    dsimp only
    exact mkStrictLen_eval [] acc
  | cons _ xs1 =>
    unfold lenStep1Raw lenSlow
    dsimp only
    exact hk xs1 (Nat.succ acc)

private theorem lenStep2Raw_eval (xs : List Int) (acc : Nat)
    (k : List Int → Nat → LenState)
    (hk : ∀ a b, lenEval (k a b) = lenSlow a b) :
    lenEval (lenStep2Raw xs acc k) = lenSlow xs acc :=
  lenStep1Raw_eval xs acc _ fun a b => lenStep1Raw_eval a b k hk

private theorem lenStep4Raw_eval (xs : List Int) (acc : Nat)
    (k : List Int → Nat → LenState)
    (hk : ∀ a b, lenEval (k a b) = lenSlow a b) :
    lenEval (lenStep4Raw xs acc k) = lenSlow xs acc :=
  lenStep2Raw_eval xs acc _ fun a b => lenStep2Raw_eval a b k hk

private theorem lenStep8Raw_eval (xs : List Int) (acc : Nat)
    (k : List Int → Nat → LenState)
    (hk : ∀ a b, lenEval (k a b) = lenSlow a b) :
    lenEval (lenStep8Raw xs acc k) = lenSlow xs acc :=
  lenStep4Raw_eval xs acc _ fun a b => lenStep4Raw_eval a b k hk

private theorem lenStep16_eval (st : LenState) : lenEval (lenStep16 st) = lenEval st := by
  cases st with
  | mk xs acc =>
    exact lenStep8Raw_eval xs acc _ fun a b =>
      lenStep8Raw_eval a b mkStrictLen mkStrictLen_eval

private theorem chainLen_eval (f g : LenState → LenState)
    (hf : ∀ s, lenEval (f s) = lenEval s)
    (hg : ∀ s, lenEval (g s) = lenEval s)
    (st : LenState) : lenEval (chainLen f g st) = lenEval st := by
  cases st with
  | mk xs acc =>
    cases xs with
    | nil => rfl
    | cons x xs1 =>
      unfold chainLen
      dsimp only
      have hf1 := hf (LenState.mk (x :: xs1) acc)
      cases hfm : f (LenState.mk (x :: xs1) acc) with
      | mk xsMid accMid =>
        rw [hfm] at hf1
        dsimp only [lenEval] at hf1 ⊢
        cases xsMid with
        | nil => exact hf1
        | cons xm xsMid1 =>
          dsimp only
          exact Eq.trans (hg (LenState.mk (xm :: xsMid1) accMid)) hf1

private theorem lenSlow_eq (xs : List Int) (acc : Nat) :
    lenSlow xs acc = acc + xs.length := by
  induction xs generalizing acc with
  | nil =>
    unfold lenSlow
    exact (Nat.add_zero acc).symm
  | cons _ xs' ih =>
    unfold lenSlow
    rw [ih (Nat.succ acc), List.length_cons]
    omega

/-- Reflection of `fastLen16384` onto `List.length`. -/
theorem fastLen16384_eq_length (xs : List Int) :
    fastLen16384 xs = xs.length := by
  have h16 := lenStep16_eval
  have h32 := chainLen_eval lenStep16 lenStep16 h16 h16
  have h64 := chainLen_eval lenRun32 lenRun32 h32 h32
  have h128 := chainLen_eval lenRun64 lenRun64 h64 h64
  have h256 := chainLen_eval lenRun128 lenRun128 h128 h128
  have h512 := chainLen_eval lenRun256 lenRun256 h256 h256
  have h1024 := chainLen_eval lenRun512 lenRun512 h512 h512
  have h2048 := chainLen_eval lenRun1024 lenRun1024 h1024 h1024
  have h4096 := chainLen_eval lenRun2048 lenRun2048 h2048 h2048
  have h8192 := chainLen_eval lenRun4096 lenRun4096 h4096 h4096
  have h16384 := chainLen_eval lenRun8192 lenRun8192 h8192 h8192
  have hRun : lenEval (lenRun16384 (LenState.mk xs 0)) = lenEval (LenState.mk xs 0) :=
    h16384 (LenState.mk xs 0)
  unfold fastLen16384
  cases hr : lenRun16384 (LenState.mk xs 0) with
  | mk xsRem acc =>
    rw [hr] at hRun
    dsimp only [lenEval] at hRun ⊢
    rw [hRun, lenSlow_eq, Nat.zero_add]

/-- Equivalence between `fastAllRowsLen16384 d rows = true` and `∀ row ∈ rows, row.length = d`. -/
theorem fastAllRowsLen16384_eq_true_iff (d : Nat) (rows : List (List Int)) :
    fastAllRowsLen16384 d rows = true ↔ ∀ row ∈ rows, row.length = d := by
  induction rows with
  | nil =>
    refine ⟨?_, ?_⟩
    · intro _ row hMem
      nomatch hMem
    · intro _
      rfl
  | cons r rs ih =>
    unfold fastAllRowsLen16384
    refine ⟨?_, ?_⟩
    · intro h
      rcases bool_and_elim h with ⟨hHead, hTail⟩
      have hrLen : r.length = d := by
        rw [← fastLen16384_eq_length r]
        exact beq_iff_eq.mp hHead
      have hrs := ih.mp hTail
      intro row hMem
      cases hMem with
      | head _ => exact hrLen
      | tail _ hIn => exact hrs row hIn
    · intro hAll
      have hrLen : fastLen16384 r = d := by
        rw [fastLen16384_eq_length r]
        exact hAll r (List.Mem.head rs)
      have hHead : (fastLen16384 r == d) = true := beq_iff_eq.mpr hrLen
      have hTail : fastAllRowsLen16384 d rs = true :=
        ih.mpr (fun row hIn => hAll row (List.Mem.tail r hIn))
      rw [hHead, hTail]
      rfl

/-- `forceShortVec xs` is propositionally identical to `xs`. -/
theorem forceShortVec_eq (xs : List Int) : forceShortVec xs = xs := by
  unfold forceShortVec
  dsimp only
  rw [strictRevFast_eq, strictRevFast_eq]
  change xs.reverse.reverse = xs
  exact List.reverse_reverse xs

private def dotEval (st : DotState) : Int :=
  DotState.casesOn st fun xs ys acc => listDotSlow xs ys acc

private theorem mkStrictDotState_eval (xs ys : List Int) (v : Int) :
    dotEval (mkStrictDotState xs ys v) = listDotSlow xs ys v := by
  unfold mkStrictDotState
  rw [strictInt_eq]
  rfl

private theorem dotStep1Raw_eval (xs ys : List Int) (acc : Int)
    (k : List Int → List Int → Int → DotState)
    (hk : ∀ a b c, dotEval (k a b c) = listDotSlow a b c) :
    dotEval (dotStep1Raw xs ys acc k) = listDotSlow xs ys acc := by
  cases xs with
  | nil =>
    unfold dotStep1Raw
    dsimp only
    exact mkStrictDotState_eval [] [] acc
  | cons x xs1 =>
    cases ys with
    | nil =>
      unfold dotStep1Raw
      dsimp only
      exact mkStrictDotState_eval [] [] acc
    | cons y ys1 =>
      unfold dotStep1Raw
      dsimp only
      rw [hk]
      rfl

private theorem dotStep2Raw_eval (xs ys : List Int) (acc : Int)
    (k : List Int → List Int → Int → DotState)
    (hk : ∀ a b c, dotEval (k a b c) = listDotSlow a b c) :
    dotEval (dotStep2Raw xs ys acc k) = listDotSlow xs ys acc :=
  dotStep1Raw_eval xs ys acc _ fun a b c => dotStep1Raw_eval a b c k hk

private theorem dotStep4Raw_eval (xs ys : List Int) (acc : Int)
    (k : List Int → List Int → Int → DotState)
    (hk : ∀ a b c, dotEval (k a b c) = listDotSlow a b c) :
    dotEval (dotStep4Raw xs ys acc k) = listDotSlow xs ys acc :=
  dotStep2Raw_eval xs ys acc _ fun a b c => dotStep2Raw_eval a b c k hk

private theorem dotStep8Raw_eval (xs ys : List Int) (acc : Int)
    (k : List Int → List Int → Int → DotState)
    (hk : ∀ a b c, dotEval (k a b c) = listDotSlow a b c) :
    dotEval (dotStep8Raw xs ys acc k) = listDotSlow xs ys acc :=
  dotStep4Raw_eval xs ys acc _ fun a b c => dotStep4Raw_eval a b c k hk

private theorem dotStep16_eval (st : DotState) : dotEval (dotStep16 st) = dotEval st := by
  cases st with
  | mk xs ys acc =>
    exact dotStep8Raw_eval xs ys acc _ fun a b c =>
      dotStep8Raw_eval a b c mkStrictDotState mkStrictDotState_eval

private theorem chainDot_eval (f g : DotState → DotState)
    (hf : ∀ s, dotEval (f s) = dotEval s)
    (hg : ∀ s, dotEval (g s) = dotEval s)
    (st : DotState) : dotEval (chainDot f g st) = dotEval st := by
  cases st with
  | mk xs ys acc =>
    cases xs with
    | nil => rfl
    | cons x xs1 =>
      cases ys with
      | nil => rfl
      | cons y ys1 =>
        unfold chainDot
        dsimp only
        have hf1 := hf (DotState.mk (x :: xs1) (y :: ys1) acc)
        cases hfm : f (DotState.mk (x :: xs1) (y :: ys1) acc) with
        | mk xsMid ysMid accMid =>
          rw [hfm] at hf1
          dsimp only [dotEval] at hf1 ⊢
          cases xsMid with
          | nil => exact hf1
          | cons xm xsMid1 =>
            dsimp only
            cases ysMid with
            | nil => exact hf1
            | cons ym ysMid1 =>
              dsimp only
              exact Eq.trans (hg (DotState.mk (xm :: xsMid1) (ym :: ysMid1) accMid)) hf1

private theorem listDot_eq_slow (xs ys : List Int) :
    listDot xs ys = listDotSlow xs ys 0 := by
  have h16 := dotStep16_eval
  have h32 := chainDot_eval dotStep16 dotStep16 h16 h16
  have h64 := chainDot_eval dotRun32 dotRun32 h32 h32
  have h128 := chainDot_eval dotRun64 dotRun64 h64 h64
  have h256 := chainDot_eval dotRun128 dotRun128 h128 h128
  have h512 := chainDot_eval dotRun256 dotRun256 h256 h256
  have h1024 := chainDot_eval dotRun512 dotRun512 h512 h512
  have h2048 := chainDot_eval dotRun1024 dotRun1024 h1024 h1024
  have h4096 := chainDot_eval dotRun2048 dotRun2048 h2048 h2048
  have h8192 := chainDot_eval dotRun4096 dotRun4096 h4096 h4096
  have h16384 := chainDot_eval dotRun8192 dotRun8192 h8192 h8192
  have hRun : dotEval (dotRun16384 (DotState.mk xs ys 0)) = dotEval (DotState.mk xs ys 0) :=
    h16384 (DotState.mk xs ys 0)
  unfold listDot
  cases hr : dotRun16384 (DotState.mk xs ys 0) with
  | mk xsRem ysRem acc =>
    rw [hr] at hRun
    dsimp only [dotEval] at hRun ⊢
    exact hRun

private theorem listDotSlow_add (xs ys : List Int) (acc : Int) :
    listDotSlow xs ys acc = acc + listDotSlow xs ys 0 := by
  induction xs generalizing ys acc with
  | nil =>
    unfold listDotSlow
    exact (Int.add_zero acc).symm
  | cons x xs' ih =>
    cases ys with
    | nil =>
      unfold listDotSlow
      exact (Int.add_zero acc).symm
    | cons y ys' =>
      change listDotSlow xs' ys' (acc + x * y) = acc + listDotSlow xs' ys' (0 + x * y)
      rw [ih ys' (acc + x * y), ih ys' (0 + x * y)]
      omega

private def m4Eval (tail : List Int) (st : M4State) : List Int :=
  M4State.casesOn st fun z c0 c1 c2 c3 a0 a1 a2 a3 =>
    listDotSlow c0 z a0 :: listDotSlow c1 z a1 :: listDotSlow c2 z a2 :: listDotSlow c3 z a3 :: tail

private theorem mkStrictM4_eval (tail : List Int) (z c0 c1 c2 c3 : List Int) (v0 v1 v2 v3 : Int) :
    m4Eval tail (mkStrictM4 z c0 c1 c2 c3 v0 v1 v2 v3) =
      m4Eval tail (M4State.mk z c0 c1 c2 c3 v0 v1 v2 v3) := by
  unfold mkStrictM4
  simp only [strictInt_eq]

private theorem m4Step1Raw_eval (tail : List Int) (z c0 c1 c2 c3 : List Int) (a0 a1 a2 a3 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → Int → Int → Int → Int → M4State)
    (hk : ∀ z' c0_ c1_ c2_ c3_ a0_ a1_ a2_ a3_,
      m4Eval tail (k z' c0_ c1_ c2_ c3_ a0_ a1_ a2_ a3_) =
        m4Eval tail (M4State.mk z' c0_ c1_ c2_ c3_ a0_ a1_ a2_ a3_)) :
    m4Eval tail (m4Step1Raw z c0 c1 c2 c3 a0 a1 a2 a3 k) =
      m4Eval tail (M4State.mk z c0 c1 c2 c3 a0 a1 a2 a3) := by
  cases z with
  | nil =>
    unfold m4Step1Raw
    dsimp only
    exact mkStrictM4_eval tail [] c0 c1 c2 c3 a0 a1 a2 a3
  | cons zv zn =>
    cases c0 with
    | nil =>
      unfold m4Step1Raw
      dsimp only
      exact mkStrictM4_eval tail (zv :: zn) [] c1 c2 c3 a0 a1 a2 a3
    | cons q0 c0n =>
      cases c1 with
      | nil =>
        unfold m4Step1Raw
        dsimp only
        exact mkStrictM4_eval tail (zv :: zn) (q0 :: c0n) [] c2 c3 a0 a1 a2 a3
      | cons q1 c1n =>
        cases c2 with
        | nil =>
          unfold m4Step1Raw
          dsimp only
          exact mkStrictM4_eval tail (zv :: zn) (q0 :: c0n) (q1 :: c1n) [] c3 a0 a1 a2 a3
        | cons q2 c2n =>
          cases c3 with
          | nil =>
            unfold m4Step1Raw
            dsimp only
            exact mkStrictM4_eval tail (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) [] a0 a1 a2 a3
          | cons q3 c3n =>
            unfold m4Step1Raw
            dsimp only
            rw [hk]
            rfl

private theorem m4Step2Raw_eval (tail : List Int) (z c0 c1 c2 c3 : List Int) (a0 a1 a2 a3 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → Int → Int → Int → Int → M4State)
    (hk : ∀ z' c0_ c1_ c2_ c3_ a0_ a1_ a2_ a3_,
      m4Eval tail (k z' c0_ c1_ c2_ c3_ a0_ a1_ a2_ a3_) =
        m4Eval tail (M4State.mk z' c0_ c1_ c2_ c3_ a0_ a1_ a2_ a3_)) :
    m4Eval tail (m4Step2Raw z c0 c1 c2 c3 a0 a1 a2 a3 k) =
      m4Eval tail (M4State.mk z c0 c1 c2 c3 a0 a1 a2 a3) :=
  m4Step1Raw_eval tail z c0 c1 c2 c3 a0 a1 a2 a3 _ fun z' c0_ c1_ c2_ c3_ a0_ a1_ a2_ a3_ =>
    m4Step1Raw_eval tail z' c0_ c1_ c2_ c3_ a0_ a1_ a2_ a3_ k hk

private theorem m4Step4Raw_eval (tail : List Int) (z c0 c1 c2 c3 : List Int) (a0 a1 a2 a3 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → Int → Int → Int → Int → M4State)
    (hk : ∀ z' c0_ c1_ c2_ c3_ a0_ a1_ a2_ a3_,
      m4Eval tail (k z' c0_ c1_ c2_ c3_ a0_ a1_ a2_ a3_) =
        m4Eval tail (M4State.mk z' c0_ c1_ c2_ c3_ a0_ a1_ a2_ a3_)) :
    m4Eval tail (m4Step4Raw z c0 c1 c2 c3 a0 a1 a2 a3 k) =
      m4Eval tail (M4State.mk z c0 c1 c2 c3 a0 a1 a2 a3) :=
  m4Step2Raw_eval tail z c0 c1 c2 c3 a0 a1 a2 a3 _ fun z' c0_ c1_ c2_ c3_ a0_ a1_ a2_ a3_ =>
    m4Step2Raw_eval tail z' c0_ c1_ c2_ c3_ a0_ a1_ a2_ a3_ k hk

private theorem m4Step8Raw_eval (tail : List Int) (z c0 c1 c2 c3 : List Int) (a0 a1 a2 a3 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → Int → Int → Int → Int → M4State)
    (hk : ∀ z' c0_ c1_ c2_ c3_ a0_ a1_ a2_ a3_,
      m4Eval tail (k z' c0_ c1_ c2_ c3_ a0_ a1_ a2_ a3_) =
        m4Eval tail (M4State.mk z' c0_ c1_ c2_ c3_ a0_ a1_ a2_ a3_)) :
    m4Eval tail (m4Step8Raw z c0 c1 c2 c3 a0 a1 a2 a3 k) =
      m4Eval tail (M4State.mk z c0 c1 c2 c3 a0 a1 a2 a3) :=
  m4Step4Raw_eval tail z c0 c1 c2 c3 a0 a1 a2 a3 _ fun z' c0_ c1_ c2_ c3_ a0_ a1_ a2_ a3_ =>
    m4Step4Raw_eval tail z' c0_ c1_ c2_ c3_ a0_ a1_ a2_ a3_ k hk

private theorem m4Step16_eval (tail : List Int) (st : M4State) :
    m4Eval tail (m4Step16 st) = m4Eval tail st := by
  cases st with
  | mk z c0 c1 c2 c3 a0 a1 a2 a3 =>
    exact m4Step8Raw_eval tail z c0 c1 c2 c3 a0 a1 a2 a3 _ fun z' c0_ c1_ c2_ c3_ a0_ a1_ a2_ a3_ =>
      m4Step8Raw_eval tail z' c0_ c1_ c2_ c3_ a0_ a1_ a2_ a3_ mkStrictM4 (mkStrictM4_eval tail)

private theorem chainM4_eval (tail : List Int) (f g : M4State → M4State)
    (hf : ∀ s, m4Eval tail (f s) = m4Eval tail s)
    (hg : ∀ s, m4Eval tail (g s) = m4Eval tail s)
    (st : M4State) : m4Eval tail (chainM4 f g st) = m4Eval tail st := by
  cases st with
  | mk z c0 c1 c2 c3 a0 a1 a2 a3 =>
    cases z with
    | nil => rfl
    | cons zv zn =>
      unfold chainM4
      dsimp only
      have hf1 := hf (M4State.mk (zv :: zn) c0 c1 c2 c3 a0 a1 a2 a3)
      cases hfm : f (M4State.mk (zv :: zn) c0 c1 c2 c3 a0 a1 a2 a3) with
      | mk zm d0 d1 d2 d3 b0 b1 b2 b3 =>
        rw [hfm] at hf1
        dsimp only at hf1 ⊢
        cases zm with
        | nil => exact hf1
        | cons zv2 zmn =>
          dsimp only
          cases d0 with
          | nil => exact hf1
          | cons q0 d0n =>
            dsimp only
            exact Eq.trans (hg (M4State.mk (zv2 :: zmn) (q0 :: d0n) d1 d2 d3 b0 b1 b2 b3)) hf1

private theorem eval4Cols_eq (u c0 c1 c2 c3 : List Int) (tail : List Int) :
    eval4Cols u c0 c1 c2 c3 tail = listDot c0 u :: listDot c1 u :: listDot c2 u :: listDot c3 u :: tail := by
  have h16 := m4Step16_eval tail
  have h32 := chainM4_eval tail m4Step16 m4Step16 h16 h16
  have h64 := chainM4_eval tail m4Run32 m4Run32 h32 h32
  have h128 := chainM4_eval tail m4Run64 m4Run64 h64 h64
  have h256 := chainM4_eval tail m4Run128 m4Run128 h128 h128
  have h512 := chainM4_eval tail m4Run256 m4Run256 h256 h256
  have h1024 := chainM4_eval tail m4Run512 m4Run512 h512 h512
  have h2048 := chainM4_eval tail m4Run1024 m4Run1024 h1024 h1024
  have h4096 := chainM4_eval tail m4Run2048 m4Run2048 h2048 h2048
  have h8192 := chainM4_eval tail m4Run4096 m4Run4096 h4096 h4096
  have h16384 := chainM4_eval tail m4Run8192 m4Run8192 h8192 h8192
  have hRun : m4Eval tail (m4Run16384 (M4State.mk u c0 c1 c2 c3 0 0 0 0)) =
      m4Eval tail (M4State.mk u c0 c1 c2 c3 0 0 0 0) := h16384 (M4State.mk u c0 c1 c2 c3 0 0 0 0)
  unfold eval4Cols
  cases hr : m4Run16384 (M4State.mk u c0 c1 c2 c3 0 0 0 0) with
  | mk uRem d0 d1 d2 d3 a0 a1 a2 a3 =>
    rw [hr] at hRun
    dsimp only [m4Eval] at hRun ⊢
    rw [hRun]
    simp only [← listDot_eq_slow]

private def m8Eval (tail : List Int) (st : M8State) : List Int :=
  M8State.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 =>
    listDotSlow c0 z a0 :: listDotSlow c1 z a1 :: listDotSlow c2 z a2 :: listDotSlow c3 z a3 :: listDotSlow c4 z a4 :: listDotSlow c5 z a5 :: listDotSlow c6 z a6 :: listDotSlow c7 z a7 :: tail

private theorem mkStrictM8_eval (tail : List Int) (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (v0 v1 v2 v3 v4 v5 v6 v7 : Int) :
    m8Eval tail (mkStrictM8 z c0 c1 c2 c3 c4 c5 c6 c7 v0 v1 v2 v3 v4 v5 v6 v7) =
      m8Eval tail (M8State.mk z c0 c1 c2 c3 c4 c5 c6 c7 v0 v1 v2 v3 v4 v5 v6 v7) := by
  unfold mkStrictM8
  simp only [strictInt_eq]

private theorem m8Step1Raw_eval (tail : List Int) (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (a0 a1 a2 a3 a4 a5 a6 a7 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → Int → Int → Int → Int → Int → Int → Int → M8State)
    (hk : ∀ z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_,
      m8Eval tail (k z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_) =
        m8Eval tail (M8State.mk z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_)) :
    m8Eval tail (m8Step1Raw z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 k) =
      m8Eval tail (M8State.mk z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7) := by
  cases z with
  | nil =>
    unfold m8Step1Raw
    dsimp only
    exact mkStrictM8_eval tail [] c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7
  | cons zv zn =>
    cases c0 with
    | nil =>
      unfold m8Step1Raw
      dsimp only
      exact mkStrictM8_eval tail (zv :: zn) [] c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7
    | cons q0 c0n =>
      cases c1 with
      | nil =>
        unfold m8Step1Raw
        dsimp only
        exact mkStrictM8_eval tail (zv :: zn) (q0 :: c0n) [] c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7
      | cons q1 c1n =>
        cases c2 with
        | nil =>
          unfold m8Step1Raw
          dsimp only
          exact mkStrictM8_eval tail (zv :: zn) (q0 :: c0n) (q1 :: c1n) [] c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7
        | cons q2 c2n =>
          cases c3 with
          | nil =>
            unfold m8Step1Raw
            dsimp only
            exact mkStrictM8_eval tail (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) [] c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7
          | cons q3 c3n =>
            cases c4 with
            | nil =>
              unfold m8Step1Raw
              dsimp only
              exact mkStrictM8_eval tail (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) [] c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7
            | cons q4 c4n =>
              cases c5 with
              | nil =>
                unfold m8Step1Raw
                dsimp only
                exact mkStrictM8_eval tail (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) [] c6 c7 a0 a1 a2 a3 a4 a5 a6 a7
              | cons q5 c5n =>
                cases c6 with
                | nil =>
                  unfold m8Step1Raw
                  dsimp only
                  exact mkStrictM8_eval tail (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) [] c7 a0 a1 a2 a3 a4 a5 a6 a7
                | cons q6 c6n =>
                  cases c7 with
                  | nil =>
                    unfold m8Step1Raw
                    dsimp only
                    exact mkStrictM8_eval tail (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) [] a0 a1 a2 a3 a4 a5 a6 a7
                  | cons q7 c7n =>
                    unfold m8Step1Raw
                    dsimp only
                    rw [hk]
                    rfl

private theorem m8Step2Raw_eval (tail : List Int) (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (a0 a1 a2 a3 a4 a5 a6 a7 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → Int → Int → Int → Int → Int → Int → Int → M8State)
    (hk : ∀ z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_,
      m8Eval tail (k z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_) =
        m8Eval tail (M8State.mk z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_)) :
    m8Eval tail (m8Step2Raw z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 k) =
      m8Eval tail (M8State.mk z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7) :=
  m8Step1Raw_eval tail z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 _ fun z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ =>
    m8Step1Raw_eval tail z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ k hk

private theorem m8Step4Raw_eval (tail : List Int) (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (a0 a1 a2 a3 a4 a5 a6 a7 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → Int → Int → Int → Int → Int → Int → Int → M8State)
    (hk : ∀ z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_,
      m8Eval tail (k z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_) =
        m8Eval tail (M8State.mk z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_)) :
    m8Eval tail (m8Step4Raw z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 k) =
      m8Eval tail (M8State.mk z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7) :=
  m8Step2Raw_eval tail z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 _ fun z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ =>
    m8Step2Raw_eval tail z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ k hk

private theorem m8Step8Raw_eval (tail : List Int) (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (a0 a1 a2 a3 a4 a5 a6 a7 : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → Int → Int → Int → Int → Int → Int → Int → M8State)
    (hk : ∀ z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_,
      m8Eval tail (k z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_) =
        m8Eval tail (M8State.mk z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_)) :
    m8Eval tail (m8Step8Raw z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 k) =
      m8Eval tail (M8State.mk z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7) :=
  m8Step4Raw_eval tail z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 _ fun z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ =>
    m8Step4Raw_eval tail z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ k hk

private theorem m8Step16_eval (tail : List Int) (st : M8State) :
    m8Eval tail (m8Step16 st) = m8Eval tail st := by
  cases st with
  | mk z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 =>
    exact m8Step8Raw_eval tail z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 _ fun z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ =>
      m8Step8Raw_eval tail z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ a0_ a1_ a2_ a3_ a4_ a5_ a6_ a7_ mkStrictM8 (mkStrictM8_eval tail)

private theorem chainM8_eval (tail : List Int) (f g : M8State → M8State)
    (hf : ∀ s, m8Eval tail (f s) = m8Eval tail s)
    (hg : ∀ s, m8Eval tail (g s) = m8Eval tail s)
    (st : M8State) : m8Eval tail (chainM8 f g st) = m8Eval tail st := by
  cases st with
  | mk z c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7 =>
    cases z with
    | nil => rfl
    | cons zv zn =>
      unfold chainM8
      dsimp only
      have hf1 := hf (M8State.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7)
      cases hfm : f (M8State.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 a0 a1 a2 a3 a4 a5 a6 a7) with
      | mk zm d0 d1 d2 d3 d4 d5 d6 d7 b0 b1 b2 b3 b4 b5 b6 b7 =>
        rw [hfm] at hf1
        dsimp only at hf1 ⊢
        cases zm with
        | nil => exact hf1
        | cons zv2 zmn =>
          dsimp only
          cases d0 with
          | nil => exact hf1
          | cons q0 d0n =>
            dsimp only
            exact Eq.trans (hg (M8State.mk (zv2 :: zmn) (q0 :: d0n) d1 d2 d3 d4 d5 d6 d7 b0 b1 b2 b3 b4 b5 b6 b7)) hf1

private theorem eval8Cols_eq (u c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (tail : List Int) :
    eval8Cols u c0 c1 c2 c3 c4 c5 c6 c7 tail = listDot c0 u :: listDot c1 u :: listDot c2 u :: listDot c3 u :: listDot c4 u :: listDot c5 u :: listDot c6 u :: listDot c7 u :: tail := by
  have h16 := m8Step16_eval tail
  have h32 := chainM8_eval tail m8Step16 m8Step16 h16 h16
  have h64 := chainM8_eval tail m8Run32 m8Run32 h32 h32
  have h128 := chainM8_eval tail m8Run64 m8Run64 h64 h64
  have h256 := chainM8_eval tail m8Run128 m8Run128 h128 h128
  have h512 := chainM8_eval tail m8Run256 m8Run256 h256 h256
  have h1024 := chainM8_eval tail m8Run512 m8Run512 h512 h512
  have h2048 := chainM8_eval tail m8Run1024 m8Run1024 h1024 h1024
  have h4096 := chainM8_eval tail m8Run2048 m8Run2048 h2048 h2048
  have h8192 := chainM8_eval tail m8Run4096 m8Run4096 h4096 h4096
  have h16384 := chainM8_eval tail m8Run8192 m8Run8192 h8192 h8192
  have hRun : m8Eval tail (m8Run16384 (M8State.mk u c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0)) =
      m8Eval tail (M8State.mk u c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0) := h16384 (M8State.mk u c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0)
  unfold eval8Cols
  cases hr : m8Run16384 (M8State.mk u c0 c1 c2 c3 c4 c5 c6 c7 0 0 0 0 0 0 0 0) with
  | mk uRem d0 d1 d2 d3 d4 d5 d6 d7 a0 a1 a2 a3 a4 a5 a6 a7 =>
    rw [hr] at hRun
    dsimp only [m8Eval] at hRun ⊢
    rw [hRun]
    simp only [← listDot_eq_slow]

private theorem rowMatVecTail4_eq (u : List Int) (rows : List (List Int)) :
    rowMatVecTail4 u rows = rowMatVecSlow u rows := by
  cases rows with
  | nil => rfl
  | cons c0 r1 =>
    cases r1 with
    | nil => rfl
    | cons c1 r2 =>
      cases r2 with
      | nil => rfl
      | cons c2 r3 =>
        cases r3 with
        | nil => rfl
        | cons c3 r4 =>
          unfold rowMatVecTail4
          dsimp only
          rw [eval4Cols_eq]
          rfl

private theorem rowMatVecBlock_eq (u : List Int) (rows : List (List Int))
    (cont : List (List Int) → List Int)
    (hCont : ∀ r, cont r = rowMatVecSlow u r) :
    rowMatVecBlock u rows cont = rowMatVecSlow u rows := by
  cases rows with
  | nil => rfl
  | cons c0 r1 =>
    cases r1 with
    | nil => rfl
    | cons c1 r2 =>
      cases r2 with
      | nil => rfl
      | cons c2 r3 =>
        cases r3 with
        | nil => rfl
        | cons c3 r4 =>
          cases r4 with
          | nil =>
            unfold rowMatVecBlock; dsimp only; rw [eval4Cols_eq]; rfl
          | cons c4 r5 =>
            cases r5 with
            | nil =>
              unfold rowMatVecBlock; dsimp only; rw [eval4Cols_eq]; rfl
            | cons c5 r6 =>
              cases r6 with
              | nil =>
                unfold rowMatVecBlock; dsimp only; rw [eval4Cols_eq]; rfl
              | cons c6 r7 =>
                cases r7 with
                | nil =>
                  unfold rowMatVecBlock; dsimp only; rw [eval4Cols_eq]; rfl
                | cons c7 r8 =>
                  unfold rowMatVecBlock
                  dsimp only
                  rw [eval8Cols_eq, hCont]
                  rfl

private theorem rowMatVec_eq_slow (rows : List (List Int)) (u : List Int) :
    rowMatVec rows u = rowMatVecSlow u rows := by
  unfold rowMatVec
  rw [forceShortVec_eq]
  exact rowMatVecBlock_eq u rows _ fun r8 =>
    rowMatVecBlock_eq u r8 _ fun r16 =>
    rowMatVecBlock_eq u r16 _ fun r24 =>
    rowMatVecBlock_eq u r24 _ fun r32 =>
    rowMatVecBlock_eq u r32 _ fun r40 =>
    rowMatVecBlock_eq u r40 _ fun r48 =>
    rowMatVecBlock_eq u r48 _ fun r56 =>
    rowMatVecBlock_eq u r56 _ fun r64 =>
      rowMatVecTail4_eq u r64

private theorem listSubScaled_nil_col (acc : List Int) (c : Int) :
    listSubScaled acc [] c = acc := by
  cases acc <;> rfl

private theorem listSubScaled_cons_any (a : Int) (acc' col : List Int) (c : Int) :
    listSubScaled (a :: acc') col c =
      (a - c * headInt col) :: listSubScaled acc' (tailInt col) c := by
  cases col with
  | nil =>
    change a :: acc' = (a - c * 0) :: listSubScaled acc' [] c
    rw [listSubScaled_nil_col]
    have h0 : a - c * 0 = a := by omega
    rw [h0]
  | cons q col' =>
    rfl

private theorem subColsScaled_nil_acc (cols : List (List Int)) (u : List Int) :
    subColsScaled cols u [] = [] := by
  induction cols generalizing u with
  | nil => rfl
  | cons col cols' ih =>
    cases u with
    | nil => rfl
    | cons c u' =>
      unfold subColsScaled listSubScaled
      exact ih u'

private theorem subColsScaled_cons_acc (cols : List (List Int)) (u : List Int)
    (a : Int) (acc' : List Int) :
    subColsScaled cols u (a :: acc') =
      (a - colsDotHead cols u) :: subColsScaled (colsTail cols) u acc' := by
  induction cols generalizing u a acc' with
  | nil =>
    unfold subColsScaled colsDotHead colsTail
    have h0 : a - 0 = a := by omega
    rw [h0]
  | cons col cols' ih =>
    cases u with
    | nil =>
      unfold subColsScaled colsDotHead colsTail
      dsimp only
      have h0 : a - 0 = a := by omega
      rw [h0]
    | cons c u' =>
      unfold subColsScaled colsDotHead colsTail
      dsimp only
      rw [listSubScaled_cons_any, ih u' (a - c * headInt col) (listSubScaled acc' (tailInt col) c)]
      have hHead : a - c * headInt col - colsDotHead cols' u' =
          a - (c * headInt col + colsDotHead cols' u') := by omega
      rw [hHead]

private theorem nullSlowGen_eq (s2 : Int) (z : List Int)
    (cols : List (List Int)) (u : List Int) (acc : Int) :
    nullSlowGen s2 z cols u acc =
      acc + listDotSlow (subColsScaled cols u (listScale s2 z))
              (subColsScaled cols u (listScale s2 z)) 0 := by
  induction z generalizing cols acc with
  | nil =>
    unfold nullSlowGen listScale
    rw [subColsScaled_nil_acc]
    unfold listDotSlow
    omega
  | cons zv zn ih =>
    unfold nullSlowGen listScale
    dsimp only
    change nullSlowGen s2 zn (colsTail cols) u (acc + (s2 * zv - colsDotHead cols u) * (s2 * zv - colsDotHead cols u)) =
      acc + listDotSlow (subColsScaled cols u ((s2 * zv) :: listScale s2 zn))
              (subColsScaled cols u ((s2 * zv) :: listScale s2 zn)) 0
    rw [subColsScaled_cons_acc, ih (colsTail cols)]
    let r := s2 * zv - colsDotHead cols u
    let rest := subColsScaled (colsTail cols) u (listScale s2 zn)
    change (acc + r * r) + listDotSlow rest rest 0 =
      acc + listDotSlow rest rest (0 + r * r)
    rw [listDotSlow_add rest rest (0 + r * r)]
    omega

private theorem nullSlowGen_eq_zero (s : Int) (z : List Int)
    (cols : List (List Int)) (u : List Int) :
    nullSlowGen (Int.mul s s) z cols u 0 = fastNullResidualSqSlow s cols u z := by
  rw [nullSlowGen_eq, Int.zero_add]
  unfold fastNullResidualSqSlow listNormSq
  rw [listDot_eq_slow]

private theorem withForcedList_eq {α : Type} (xs : List Int) (k : List Int → α) :
    withForcedList xs k = k xs := by
  cases xs <;> rfl

private theorem cdhStep1_eq (f : List (List Int) → List Int → Int)
    (hf : ∀ cs us, f cs us = colsDotHead cs us)
    (cols : List (List Int)) (u : List Int) :
    cdhStep1 f cols u = colsDotHead cols u := by
  cases cols with
  | nil => rfl
  | cons col cols' =>
    cases u with
    | nil => rfl
    | cons c u' =>
      unfold cdhStep1 colsDotHead
      dsimp only
      rw [hf cols' u']
      rfl

private theorem cdh4_eq (f : List (List Int) → List Int → Int)
    (hf : ∀ cs us, f cs us = colsDotHead cs us) :
    ∀ cs us, cdh4 f cs us = colsDotHead cs us :=
  cdhStep1_eq _ (cdhStep1_eq _ (cdhStep1_eq _ (cdhStep1_eq f hf)))

private theorem cdh16_eq (f : List (List Int) → List Int → Int)
    (hf : ∀ cs us, f cs us = colsDotHead cs us) :
    ∀ cs us, cdh16 f cs us = colsDotHead cs us :=
  cdh4_eq _ (cdh4_eq _ (cdh4_eq _ (cdh4_eq f hf)))

private theorem colsDotHeadFast_eq (cols : List (List Int)) (u : List Int) :
    colsDotHeadFast cols u = colsDotHead cols u :=
  cdh16_eq _ (cdh16_eq _ (cdh16_eq _ (cdh16_eq colsDotHead (fun _ _ => rfl)))) cols u

private theorem scsSlow_eq {α : Type} (cols : List (List Int)) (k : List (List Int) → α) :
    scsSlow cols k = k cols := by
  induction cols generalizing k with
  | nil => rfl
  | cons col cols' ih =>
    unfold scsSlow
    cases col with
    | nil => exact ih (fun rest => k ([] :: rest))
    | cons h t => exact ih (fun rest => k ((h :: t) :: rest))

private theorem scsStep1_eq {α : Type}
    (f : List (List Int) → (List (List Int) → α) → α)
    (hf : ∀ cs (k : List (List Int) → α), f cs k = k cs)
    (cols : List (List Int)) (k : List (List Int) → α) :
    scsStep1 f cols k = k cols := by
  cases cols with
  | nil => rfl
  | cons col cols' =>
    unfold scsStep1
    cases col with
    | nil => exact hf cols' (fun rest => k ([] :: rest))
    | cons h t => exact hf cols' (fun rest => k ((h :: t) :: rest))

private theorem scs4_eq {α : Type}
    (f : List (List Int) → (List (List Int) → α) → α)
    (hf : ∀ cs (k : List (List Int) → α), f cs k = k cs) :
    ∀ cs (k : List (List Int) → α), scs4 f cs k = k cs :=
  scsStep1_eq _ (scsStep1_eq _ (scsStep1_eq _ (scsStep1_eq f hf)))

private theorem scs16_eq {α : Type}
    (f : List (List Int) → (List (List Int) → α) → α)
    (hf : ∀ cs (k : List (List Int) → α), f cs k = k cs) :
    ∀ cs (k : List (List Int) → α), scs16 f cs k = k cs :=
  scs4_eq _ (scs4_eq _ (scs4_eq _ (scs4_eq f hf)))

private theorem withStrictColsSpine_eq {α : Type} (cols : List (List Int))
    (k : List (List Int) → α) :
    withStrictColsSpine cols k = k cols :=
  scs16_eq _ (scs16_eq _ (scs16_eq _ (scs16_eq scsSlow scsSlow_eq))) cols k

private theorem ctsSlow_eq {α : Type} (cols : List (List Int)) (k : List (List Int) → α) :
    ctsSlow cols k = k (colsTail cols) := by
  induction cols generalizing k with
  | nil => rfl
  | cons col cols' ih =>
    unfold ctsSlow colsTail
    dsimp only
    cases tailInt col with
    | nil => exact ih (fun rest => k ([] :: rest))
    | cons h t => exact ih (fun rest => k ((h :: t) :: rest))

private theorem ctsStep1_eq {α : Type}
    (f : List (List Int) → (List (List Int) → α) → α)
    (hf : ∀ cs (k : List (List Int) → α), f cs k = k (colsTail cs))
    (cols : List (List Int)) (k : List (List Int) → α) :
    ctsStep1 f cols k = k (colsTail cols) := by
  cases cols with
  | nil => rfl
  | cons col cols' =>
    unfold ctsStep1 colsTail
    dsimp only
    cases tailInt col with
    | nil => exact hf cols' (fun rest => k ([] :: rest))
    | cons h t => exact hf cols' (fun rest => k ((h :: t) :: rest))

private theorem cts4_eq {α : Type}
    (f : List (List Int) → (List (List Int) → α) → α)
    (hf : ∀ cs (k : List (List Int) → α), f cs k = k (colsTail cs)) :
    ∀ cs (k : List (List Int) → α), cts4 f cs k = k (colsTail cs) :=
  ctsStep1_eq _ (ctsStep1_eq _ (ctsStep1_eq _ (ctsStep1_eq f hf)))

private theorem cts16_eq {α : Type}
    (f : List (List Int) → (List (List Int) → α) → α)
    (hf : ∀ cs (k : List (List Int) → α), f cs k = k (colsTail cs)) :
    ∀ cs (k : List (List Int) → α), cts16 f cs k = k (colsTail cs) :=
  cts4_eq _ (cts4_eq _ (cts4_eq _ (cts4_eq f hf)))

private theorem colsTailStrict_eq {α : Type} (cols : List (List Int))
    (k : List (List Int) → α) :
    colsTailStrict cols k = k (colsTail cols) :=
  cts16_eq _ (cts16_eq _ (cts16_eq _ (cts16_eq ctsSlow ctsSlow_eq))) cols k

private def nGenEval (s2 : Int) (u : List Int) (st : NGenState) : Int :=
  NGenState.casesOn st fun z cols acc => nullSlowGen s2 z cols u acc

private theorem mkStrictNGen_eval (s2 : Int) (u : List Int)
    (z : List Int) (cols : List (List Int)) (v : Int) :
    nGenEval s2 u (mkStrictNGen z cols v) = nGenEval s2 u (NGenState.mk z cols v) := by
  unfold mkStrictNGen
  rw [strictInt_eq]

private theorem nGenStep1Raw_eval (s2 : Int) (u : List Int)
    (z : List Int) (cols : List (List Int)) (acc : Int)
    (k : List Int → List (List Int) → Int → NGenState)
    (hk : ∀ z' cols' acc',
      nGenEval s2 u (k z' cols' acc') = nGenEval s2 u (NGenState.mk z' cols' acc')) :
    nGenEval s2 u (nGenStep1Raw s2 u z cols acc k) = nGenEval s2 u (NGenState.mk z cols acc) := by
  cases z with
  | nil =>
    unfold nGenStep1Raw
    dsimp only
    exact mkStrictNGen_eval s2 u [] cols acc
  | cons zv zn =>
    unfold nGenStep1Raw
    dsimp only
    rw [colsDotHeadFast_eq, strictInt_eq, strictInt_eq, colsTailStrict_eq, hk]
    rfl

private theorem nGenStep1_eval (s2 : Int) (u : List Int) (st : NGenState) :
    nGenEval s2 u (nGenStep1 s2 u st) = nGenEval s2 u st := by
  cases st with
  | mk z cols acc =>
    exact nGenStep1Raw_eval s2 u z cols acc mkStrictNGen (mkStrictNGen_eval s2 u)

private theorem chainNGen_eval (s2 : Int) (u : List Int) (f g : NGenState → NGenState)
    (hf : ∀ s, nGenEval s2 u (f s) = nGenEval s2 u s)
    (hg : ∀ s, nGenEval s2 u (g s) = nGenEval s2 u s)
    (st : NGenState) : nGenEval s2 u (chainNGen f g st) = nGenEval s2 u st := by
  cases st with
  | mk z cols acc =>
    cases z with
    | nil => rfl
    | cons zv zn =>
      unfold chainNGen
      dsimp only
      have hf1 := hf (NGenState.mk (zv :: zn) cols acc)
      cases hfm : f (NGenState.mk (zv :: zn) cols acc) with
      | mk zm colsm accm =>
        rw [hfm] at hf1
        dsimp only [nGenEval] at hf1 ⊢
        cases zm with
        | nil => exact hf1
        | cons zv2 zmn =>
          dsimp only
          exact Eq.trans (hg (NGenState.mk (zv2 :: zmn) colsm accm)) hf1

private theorem nGenFast_eq_slow (s : Int) (cols : List (List Int)) (u2 z2 : List Int) :
    nGenFast (Int.mul s s) cols u2 z2 = fastNullResidualSqSlow s cols u2 z2 := by
  unfold nGenFast
  rw [withForcedList_eq, withStrictColsSpine_eq]
  let s2 := Int.mul s s
  have h1 := nGenStep1_eval s2 u2
  have h2 := chainNGen_eval s2 u2 (nGenStep1 s2 u2) (nGenStep1 s2 u2) h1 h1
  have h4 := chainNGen_eval s2 u2 (nGenRun2 s2 u2) (nGenRun2 s2 u2) h2 h2
  have h8 := chainNGen_eval s2 u2 (nGenRun4 s2 u2) (nGenRun4 s2 u2) h4 h4
  have h16 := chainNGen_eval s2 u2 (nGenRun8 s2 u2) (nGenRun8 s2 u2) h8 h8
  have h32 := chainNGen_eval s2 u2 (nGenRun16 s2 u2) (nGenRun16 s2 u2) h16 h16
  have h64 := chainNGen_eval s2 u2 (nGenRun32 s2 u2) (nGenRun32 s2 u2) h32 h32
  have h128 := chainNGen_eval s2 u2 (nGenRun64 s2 u2) (nGenRun64 s2 u2) h64 h64
  have h256 := chainNGen_eval s2 u2 (nGenRun128 s2 u2) (nGenRun128 s2 u2) h128 h128
  have h512 := chainNGen_eval s2 u2 (nGenRun256 s2 u2) (nGenRun256 s2 u2) h256 h256
  have h1024 := chainNGen_eval s2 u2 (nGenRun512 s2 u2) (nGenRun512 s2 u2) h512 h512
  have h2048 := chainNGen_eval s2 u2 (nGenRun1024 s2 u2) (nGenRun1024 s2 u2) h1024 h1024
  have h4096 := chainNGen_eval s2 u2 (nGenRun2048 s2 u2) (nGenRun2048 s2 u2) h2048 h2048
  have h8192 := chainNGen_eval s2 u2 (nGenRun4096 s2 u2) (nGenRun4096 s2 u2) h4096 h4096
  have h16384 := chainNGen_eval s2 u2 (nGenRun8192 s2 u2) (nGenRun8192 s2 u2) h8192 h8192
  have hRun :
      nGenEval s2 u2 (nGenRun16384 s2 u2 (NGenState.mk z2 cols 0)) =
        nGenEval s2 u2 (NGenState.mk z2 cols 0) :=
    h16384 (NGenState.mk z2 cols 0)
  cases hr : nGenRun16384 s2 u2 (NGenState.mk z2 cols 0) with
  | mk zRem colsRem acc =>
    rw [hr] at hRun
    dsimp only [nGenEval] at hRun ⊢
    rw [hRun, nullSlowGen_eq_zero]

private def n8Eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : N8State) : Int :=
  N8State.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    n8SlowTail s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc

private theorem mkStrictN8_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (v : Int) :
    n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (mkStrictN8 z c0 c1 c2 c3 c4 c5 c6 c7 v) =
      n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (N8State.mk z c0 c1 c2 c3 c4 c5 c6 c7 v) := by
  unfold mkStrictN8
  rw [strictInt_eq]

private theorem n8Step1Raw_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → N8State)
    (hk : ∀ z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ acc_,
      n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (k z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ acc_) =
        n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (N8State.mk z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ acc_)) :
    n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (n8Step1Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc k) =
      n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (N8State.mk z c0 c1 c2 c3 c4 c5 c6 c7 acc) := by
  cases z with
  | nil =>
    unfold n8Step1Raw
    dsimp only
    exact mkStrictN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 [] c0 c1 c2 c3 c4 c5 c6 c7 acc
  | cons zv zn =>
    cases c0 with
    | nil =>
      unfold n8Step1Raw
      dsimp only
      exact mkStrictN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (zv :: zn) [] c1 c2 c3 c4 c5 c6 c7 acc
    | cons q0 c0n =>
      cases c1 with
      | nil =>
        unfold n8Step1Raw
        dsimp only
        exact mkStrictN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (zv :: zn) (q0 :: c0n) [] c2 c3 c4 c5 c6 c7 acc
      | cons q1 c1n =>
        cases c2 with
        | nil =>
          unfold n8Step1Raw
          dsimp only
          exact mkStrictN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (zv :: zn) (q0 :: c0n) (q1 :: c1n) [] c3 c4 c5 c6 c7 acc
        | cons q2 c2n =>
          cases c3 with
          | nil =>
            unfold n8Step1Raw
            dsimp only
            exact mkStrictN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) [] c4 c5 c6 c7 acc
          | cons q3 c3n =>
            cases c4 with
            | nil =>
              unfold n8Step1Raw
              dsimp only
              exact mkStrictN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) [] c5 c6 c7 acc
            | cons q4 c4n =>
              cases c5 with
              | nil =>
                unfold n8Step1Raw
                dsimp only
                exact mkStrictN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) [] c6 c7 acc
              | cons q5 c5n =>
                cases c6 with
                | nil =>
                  unfold n8Step1Raw
                  dsimp only
                  exact mkStrictN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) [] c7 acc
                | cons q6 c6n =>
                  cases c7 with
                  | nil =>
                    unfold n8Step1Raw
                    dsimp only
                    exact mkStrictN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) [] acc
                  | cons q7 c7n =>
                    unfold n8Step1Raw
                    dsimp only
                    rw [hk]
                    rfl

private theorem n8Step2Raw_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → N8State)
    (hk : ∀ z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ acc_,
      n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (k z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ acc_) =
        n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (N8State.mk z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ acc_)) :
    n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (n8Step2Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc k) =
      n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (N8State.mk z c0 c1 c2 c3 c4 c5 c6 c7 acc) :=
  n8Step1Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc _ fun z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ acc_ =>
    n8Step1Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ acc_ k hk

private theorem n8Step4Raw_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → N8State)
    (hk : ∀ z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ acc_,
      n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (k z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ acc_) =
        n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (N8State.mk z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ acc_)) :
    n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (n8Step4Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc k) =
      n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (N8State.mk z c0 c1 c2 c3 c4 c5 c6 c7 acc) :=
  n8Step2Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc _ fun z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ acc_ =>
    n8Step2Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ acc_ k hk

private theorem n8Step8Raw_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → N8State)
    (hk : ∀ z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ acc_,
      n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (k z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ acc_) =
        n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (N8State.mk z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ acc_)) :
    n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (n8Step8Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc k) =
      n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (N8State.mk z c0 c1 c2 c3 c4 c5 c6 c7 acc) :=
  n8Step4Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc _ fun z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ acc_ =>
    n8Step4Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ acc_ k hk

private theorem n8Step16_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (st : N8State) :
    n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (n8Step16 s2 u0 u1 u2 u3 u4 u5 u6 u7 st) = n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 st := by
  cases st with
  | mk z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    exact n8Step8Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc _ fun z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ acc_ =>
      n8Step8Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ acc_ mkStrictN8 (mkStrictN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7)

private theorem chainN8_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (f g : N8State → N8State)
    (hf : ∀ s, n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (f s) = n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 s)
    (hg : ∀ s, n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (g s) = n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 s)
    (st : N8State) : n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (chainN8 f g st) = n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 st := by
  cases st with
  | mk z c0 c1 c2 c3 c4 c5 c6 c7 acc =>
    cases z with
    | nil => rfl
    | cons zv zn =>
      unfold chainN8
      dsimp only
      have hf1 := hf (N8State.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 acc)
      cases hfm : f (N8State.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 acc) with
      | mk zm d0 d1 d2 d3 d4 d5 d6 d7 accMid =>
        rw [hfm] at hf1
        dsimp only at hf1 ⊢
        cases zm with
        | nil => exact hf1
        | cons zv2 zmn =>
          dsimp only
          cases d0 with
          | nil => exact hf1
          | cons q0 d0n =>
            dsimp only
            exact Eq.trans (hg (N8State.mk (zv2 :: zmn) (q0 :: d0n) d1 d2 d3 d4 d5 d6 d7 accMid)) hf1

private theorem n8Acc_eq (acc s2 zv u0 u1 u2 u3 u4 u5 u6 u7 q0 q1 q2 q3 q4 q5 q6 q7 : Int) :
    Int.add acc (Int.mul (Int.sub (Int.mul s2 zv) (Int.add (Int.add (Int.add (Int.mul u0 q0) (Int.mul u1 q1)) (Int.add (Int.mul u2 q2) (Int.mul u3 q3))) (Int.add (Int.add (Int.mul u4 q4) (Int.mul u5 q5)) (Int.add (Int.mul u6 q6) (Int.mul u7 q7))))) (Int.sub (Int.mul s2 zv) (Int.add (Int.add (Int.add (Int.mul u0 q0) (Int.mul u1 q1)) (Int.add (Int.mul u2 q2) (Int.mul u3 q3))) (Int.add (Int.add (Int.mul u4 q4) (Int.mul u5 q5)) (Int.add (Int.mul u6 q6) (Int.mul u7 q7)))))) =
      acc + (s2 * zv - (u0 * q0 + (u1 * q1 + (u2 * q2 + (u3 * q3 + (u4 * q4 + (u5 * q5 + (u6 * q6 + (u7 * q7 + 0))))))))) * (s2 * zv - (u0 * q0 + (u1 * q1 + (u2 * q2 + (u3 * q3 + (u4 * q4 + (u5 * q5 + (u6 * q6 + (u7 * q7 + 0))))))))) := by
  have hR : Int.sub (Int.mul s2 zv) (Int.add (Int.add (Int.add (Int.mul u0 q0) (Int.mul u1 q1)) (Int.add (Int.mul u2 q2) (Int.mul u3 q3))) (Int.add (Int.add (Int.mul u4 q4) (Int.mul u5 q5)) (Int.add (Int.mul u6 q6) (Int.mul u7 q7)))) =
      s2 * zv - (u0 * q0 + (u1 * q1 + (u2 * q2 + (u3 * q3 + (u4 * q4 + (u5 * q5 + (u6 * q6 + (u7 * q7 + 0)))))))) := by
    simp only [show ∀ a b : Int, Int.mul a b = a * b from fun _ _ => rfl,
               show ∀ a b : Int, Int.add a b = a + b from fun _ _ => rfl,
               show ∀ a b : Int, Int.sub a b = a - b from fun _ _ => rfl]
    omega
  change acc + (Int.sub (Int.mul s2 zv) (Int.add (Int.add (Int.add (Int.mul u0 q0) (Int.mul u1 q1)) (Int.add (Int.mul u2 q2) (Int.mul u3 q3))) (Int.add (Int.add (Int.mul u4 q4) (Int.mul u5 q5)) (Int.add (Int.mul u6 q6) (Int.mul u7 q7))))) * (Int.sub (Int.mul s2 zv) (Int.add (Int.add (Int.add (Int.mul u0 q0) (Int.mul u1 q1)) (Int.add (Int.mul u2 q2) (Int.mul u3 q3))) (Int.add (Int.add (Int.mul u4 q4) (Int.mul u5 q5)) (Int.add (Int.mul u6 q6) (Int.mul u7 q7))))) = _
  rw [hR]

private theorem n8SlowTail_eq_gen (s2 u0 u1 u2 u3 u4 u5 u6 u7 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 : List Int) (acc : Int) :
    n8SlowTail s2 u0 u1 u2 u3 u4 u5 u6 u7 z c0 c1 c2 c3 c4 c5 c6 c7 acc =
      nullSlowGen s2 z [c0, c1, c2, c3, c4, c5, c6, c7] [u0, u1, u2, u3, u4, u5, u6, u7] acc := by
  induction z generalizing c0 c1 c2 c3 c4 c5 c6 c7 acc with
  | nil => rfl
  | cons zv zn ih =>
    unfold n8SlowTail nullSlowGen
    dsimp only [colsDotHead, colsTail]
    rw [n8Acc_eq]
    exact ih (tailInt c0) (tailInt c1) (tailInt c2) (tailInt c3) (tailInt c4) (tailInt c5) (tailInt c6) (tailInt c7) _

private theorem n8Fast_eq_slow (s : Int) (u0 u1 u2 u3 u4 u5 u6 u7 : Int) (z2 c0 c1 c2 c3 c4 c5 c6 c7 : List Int) :
    N8State.casesOn (n8Run16384 (Int.mul s s) u0 u1 u2 u3 u4 u5 u6 u7 (N8State.mk z2 c0 c1 c2 c3 c4 c5 c6 c7 0))
      (fun zRem d0 d1 d2 d3 d4 d5 d6 d7 acc => n8SlowTail (Int.mul s s) u0 u1 u2 u3 u4 u5 u6 u7 zRem d0 d1 d2 d3 d4 d5 d6 d7 acc) =
      fastNullResidualSqSlow s [c0, c1, c2, c3, c4, c5, c6, c7] [u0, u1, u2, u3, u4, u5, u6, u7] z2 := by
  let s2 := Int.mul s s
  have h16 := n8Step16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7
  have h32 := chainN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (n8Step16 s2 u0 u1 u2 u3 u4 u5 u6 u7) (n8Step16 s2 u0 u1 u2 u3 u4 u5 u6 u7) h16 h16
  have h64 := chainN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (n8Run32 s2 u0 u1 u2 u3 u4 u5 u6 u7) (n8Run32 s2 u0 u1 u2 u3 u4 u5 u6 u7) h32 h32
  have h128 := chainN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (n8Run64 s2 u0 u1 u2 u3 u4 u5 u6 u7) (n8Run64 s2 u0 u1 u2 u3 u4 u5 u6 u7) h64 h64
  have h256 := chainN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (n8Run128 s2 u0 u1 u2 u3 u4 u5 u6 u7) (n8Run128 s2 u0 u1 u2 u3 u4 u5 u6 u7) h128 h128
  have h512 := chainN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (n8Run256 s2 u0 u1 u2 u3 u4 u5 u6 u7) (n8Run256 s2 u0 u1 u2 u3 u4 u5 u6 u7) h256 h256
  have h1024 := chainN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (n8Run512 s2 u0 u1 u2 u3 u4 u5 u6 u7) (n8Run512 s2 u0 u1 u2 u3 u4 u5 u6 u7) h512 h512
  have h2048 := chainN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (n8Run1024 s2 u0 u1 u2 u3 u4 u5 u6 u7) (n8Run1024 s2 u0 u1 u2 u3 u4 u5 u6 u7) h1024 h1024
  have h4096 := chainN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (n8Run2048 s2 u0 u1 u2 u3 u4 u5 u6 u7) (n8Run2048 s2 u0 u1 u2 u3 u4 u5 u6 u7) h2048 h2048
  have h8192 := chainN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (n8Run4096 s2 u0 u1 u2 u3 u4 u5 u6 u7) (n8Run4096 s2 u0 u1 u2 u3 u4 u5 u6 u7) h4096 h4096
  have h16384 := chainN8_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (n8Run8192 s2 u0 u1 u2 u3 u4 u5 u6 u7) (n8Run8192 s2 u0 u1 u2 u3 u4 u5 u6 u7) h8192 h8192
  have hRun : n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (n8Run16384 s2 u0 u1 u2 u3 u4 u5 u6 u7 (N8State.mk z2 c0 c1 c2 c3 c4 c5 c6 c7 0)) =
      n8Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 (N8State.mk z2 c0 c1 c2 c3 c4 c5 c6 c7 0) := h16384 (N8State.mk z2 c0 c1 c2 c3 c4 c5 c6 c7 0)
  cases hr : n8Run16384 s2 u0 u1 u2 u3 u4 u5 u6 u7 (N8State.mk z2 c0 c1 c2 c3 c4 c5 c6 c7 0) with
  | mk zRem d0 d1 d2 d3 d4 d5 d6 d7 acc =>
    change n8SlowTail s2 u0 u1 u2 u3 u4 u5 u6 u7 zRem d0 d1 d2 d3 d4 d5 d6 d7 acc = _
    rw [hr] at hRun
    dsimp only [n8Eval] at hRun
    rw [hRun, n8SlowTail_eq_gen, nullSlowGen_eq_zero]

private def n12Eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 : Int) (st : N12State) : Int :=
  N12State.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc =>
    n12SlowTail s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc

private theorem mkStrictN12_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 : List Int) (v : Int) :
    n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (mkStrictN12 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 v) =
      n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (N12State.mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 v) := by
  unfold mkStrictN12
  rw [strictInt_eq]

private theorem n12Step1Raw_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → N12State)
    (hk : ∀ z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ acc_,
      n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (k z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ acc_) =
        n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (N12State.mk z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ acc_)) :
    n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (n12Step1Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc k) =
      n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (N12State.mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc) := by
  cases z with
  | nil =>
    unfold n12Step1Raw
    dsimp only
    exact mkStrictN12_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 [] c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc
  | cons zv zn =>
    cases c0 with
    | nil =>
      unfold n12Step1Raw
      dsimp only
      exact mkStrictN12_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (zv :: zn) [] c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc
    | cons q0 c0n =>
      cases c1 with
      | nil =>
        unfold n12Step1Raw
        dsimp only
        exact mkStrictN12_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (zv :: zn) (q0 :: c0n) [] c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc
      | cons q1 c1n =>
        cases c2 with
        | nil =>
          unfold n12Step1Raw
          dsimp only
          exact mkStrictN12_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (zv :: zn) (q0 :: c0n) (q1 :: c1n) [] c3 c4 c5 c6 c7 c8 c9 c10 c11 acc
        | cons q2 c2n =>
          cases c3 with
          | nil =>
            unfold n12Step1Raw
            dsimp only
            exact mkStrictN12_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) [] c4 c5 c6 c7 c8 c9 c10 c11 acc
          | cons q3 c3n =>
            cases c4 with
            | nil =>
              unfold n12Step1Raw
              dsimp only
              exact mkStrictN12_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) [] c5 c6 c7 c8 c9 c10 c11 acc
            | cons q4 c4n =>
              cases c5 with
              | nil =>
                unfold n12Step1Raw
                dsimp only
                exact mkStrictN12_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) [] c6 c7 c8 c9 c10 c11 acc
              | cons q5 c5n =>
                cases c6 with
                | nil =>
                  unfold n12Step1Raw
                  dsimp only
                  exact mkStrictN12_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) [] c7 c8 c9 c10 c11 acc
                | cons q6 c6n =>
                  cases c7 with
                  | nil =>
                    unfold n12Step1Raw
                    dsimp only
                    exact mkStrictN12_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) [] c8 c9 c10 c11 acc
                  | cons q7 c7n =>
                    cases c8 with
                    | nil =>
                      unfold n12Step1Raw
                      dsimp only
                      exact mkStrictN12_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) [] c9 c10 c11 acc
                    | cons q8 c8n =>
                      cases c9 with
                      | nil =>
                        unfold n12Step1Raw
                        dsimp only
                        exact mkStrictN12_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) [] c10 c11 acc
                      | cons q9 c9n =>
                        cases c10 with
                        | nil =>
                          unfold n12Step1Raw
                          dsimp only
                          exact mkStrictN12_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) [] c11 acc
                        | cons q10 c10n =>
                          cases c11 with
                          | nil =>
                            unfold n12Step1Raw
                            dsimp only
                            exact mkStrictN12_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) (q10 :: c10n) [] acc
                          | cons q11 c11n =>
                            unfold n12Step1Raw
                            dsimp only
                            rw [hk]
                            rfl

private theorem n12Step2Raw_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → N12State)
    (hk : ∀ z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ acc_,
      n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (k z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ acc_) =
        n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (N12State.mk z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ acc_)) :
    n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (n12Step2Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc k) =
      n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (N12State.mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc) :=
  n12Step1Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc _ fun z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ acc_ =>
    n12Step1Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ acc_ k hk

private theorem n12Step4Raw_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → N12State)
    (hk : ∀ z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ acc_,
      n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (k z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ acc_) =
        n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (N12State.mk z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ acc_)) :
    n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (n12Step4Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc k) =
      n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (N12State.mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc) :=
  n12Step2Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc _ fun z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ acc_ =>
    n12Step2Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ acc_ k hk

private theorem n12Step8Raw_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → N12State)
    (hk : ∀ z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ acc_,
      n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (k z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ acc_) =
        n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (N12State.mk z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ acc_)) :
    n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (n12Step8Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc k) =
      n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (N12State.mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc) :=
  n12Step4Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc _ fun z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ acc_ =>
    n12Step4Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ acc_ k hk

private theorem n12Step16_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 : Int) (st : N12State) :
    n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (n12Step16 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 st) = n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 st := by
  cases st with
  | mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc =>
    exact n12Step8Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc _ fun z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ acc_ =>
      n12Step8Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ acc_ mkStrictN12 (mkStrictN12_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11)

private theorem chainN12_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 : Int) (f g : N12State → N12State)
    (hf : ∀ s, n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (f s) = n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 s)
    (hg : ∀ s, n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (g s) = n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 s)
    (st : N12State) : n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (chainN12 f g st) = n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 st := by
  cases st with
  | mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc =>
    cases z with
    | nil => rfl
    | cons zv zn =>
      unfold chainN12
      dsimp only
      have hf1 := hf (N12State.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc)
      cases hfm : f (N12State.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc) with
      | mk zm d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 accMid =>
        rw [hfm] at hf1
        dsimp only at hf1 ⊢
        cases zm with
        | nil => exact hf1
        | cons zv2 zmn =>
          dsimp only
          cases d0 with
          | nil => exact hf1
          | cons q0 d0n =>
            dsimp only
            exact Eq.trans (hg (N12State.mk (zv2 :: zmn) (q0 :: d0n) d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 accMid)) hf1

private theorem n12Acc_eq (acc s2 zv u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 q0 q1 q2 q3 q4 q5 q6 q7 q8 q9 q10 q11 : Int) :
    Int.add acc (Int.mul (Int.sub (Int.mul s2 zv) (Int.add (Int.add (Int.add (Int.add (Int.mul u0 q0) (Int.mul u1 q1)) (Int.add (Int.mul u2 q2) (Int.mul u3 q3))) (Int.add (Int.add (Int.mul u4 q4) (Int.mul u5 q5)) (Int.add (Int.mul u6 q6) (Int.mul u7 q7)))) (Int.add (Int.add (Int.mul u8 q8) (Int.mul u9 q9)) (Int.add (Int.mul u10 q10) (Int.mul u11 q11))))) (Int.sub (Int.mul s2 zv) (Int.add (Int.add (Int.add (Int.add (Int.mul u0 q0) (Int.mul u1 q1)) (Int.add (Int.mul u2 q2) (Int.mul u3 q3))) (Int.add (Int.add (Int.mul u4 q4) (Int.mul u5 q5)) (Int.add (Int.mul u6 q6) (Int.mul u7 q7)))) (Int.add (Int.add (Int.mul u8 q8) (Int.mul u9 q9)) (Int.add (Int.mul u10 q10) (Int.mul u11 q11)))))) =
      acc + (s2 * zv - (u0 * q0 + (u1 * q1 + (u2 * q2 + (u3 * q3 + (u4 * q4 + (u5 * q5 + (u6 * q6 + (u7 * q7 + (u8 * q8 + (u9 * q9 + (u10 * q10 + (u11 * q11 + 0))))))))))))) * (s2 * zv - (u0 * q0 + (u1 * q1 + (u2 * q2 + (u3 * q3 + (u4 * q4 + (u5 * q5 + (u6 * q6 + (u7 * q7 + (u8 * q8 + (u9 * q9 + (u10 * q10 + (u11 * q11 + 0))))))))))))) := by
  have hR : Int.sub (Int.mul s2 zv) (Int.add (Int.add (Int.add (Int.add (Int.mul u0 q0) (Int.mul u1 q1)) (Int.add (Int.mul u2 q2) (Int.mul u3 q3))) (Int.add (Int.add (Int.mul u4 q4) (Int.mul u5 q5)) (Int.add (Int.mul u6 q6) (Int.mul u7 q7)))) (Int.add (Int.add (Int.mul u8 q8) (Int.mul u9 q9)) (Int.add (Int.mul u10 q10) (Int.mul u11 q11)))) =
      s2 * zv - (u0 * q0 + (u1 * q1 + (u2 * q2 + (u3 * q3 + (u4 * q4 + (u5 * q5 + (u6 * q6 + (u7 * q7 + (u8 * q8 + (u9 * q9 + (u10 * q10 + (u11 * q11 + 0)))))))))))) := by
    simp only [show ∀ a b : Int, Int.mul a b = a * b from fun _ _ => rfl,
               show ∀ a b : Int, Int.add a b = a + b from fun _ _ => rfl,
               show ∀ a b : Int, Int.sub a b = a - b from fun _ _ => rfl]
    omega
  change acc + (Int.sub (Int.mul s2 zv) (Int.add (Int.add (Int.add (Int.add (Int.mul u0 q0) (Int.mul u1 q1)) (Int.add (Int.mul u2 q2) (Int.mul u3 q3))) (Int.add (Int.add (Int.mul u4 q4) (Int.mul u5 q5)) (Int.add (Int.mul u6 q6) (Int.mul u7 q7)))) (Int.add (Int.add (Int.mul u8 q8) (Int.mul u9 q9)) (Int.add (Int.mul u10 q10) (Int.mul u11 q11))))) * (Int.sub (Int.mul s2 zv) (Int.add (Int.add (Int.add (Int.add (Int.mul u0 q0) (Int.mul u1 q1)) (Int.add (Int.mul u2 q2) (Int.mul u3 q3))) (Int.add (Int.add (Int.mul u4 q4) (Int.mul u5 q5)) (Int.add (Int.mul u6 q6) (Int.mul u7 q7)))) (Int.add (Int.add (Int.mul u8 q8) (Int.mul u9 q9)) (Int.add (Int.mul u10 q10) (Int.mul u11 q11))))) = _
  rw [hR]

private theorem n12SlowTail_eq_gen (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 : List Int) (acc : Int) :
    n12SlowTail s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc =
      nullSlowGen s2 z [c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11] [u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, u10, u11] acc := by
  induction z generalizing c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 acc with
  | nil => rfl
  | cons zv zn ih =>
    unfold n12SlowTail nullSlowGen
    dsimp only [colsDotHead, colsTail]
    rw [n12Acc_eq]
    exact ih (tailInt c0) (tailInt c1) (tailInt c2) (tailInt c3) (tailInt c4) (tailInt c5) (tailInt c6) (tailInt c7) (tailInt c8) (tailInt c9) (tailInt c10) (tailInt c11) _

private theorem n12Fast_eq_slow (s : Int) (u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 : Int) (z2 c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 : List Int) :
    N12State.casesOn (n12Run16384 (Int.mul s s) u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (N12State.mk z2 c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 0))
      (fun zRem d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 acc => n12SlowTail (Int.mul s s) u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 zRem d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 acc) =
      fastNullResidualSqSlow s [c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11] [u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, u10, u11] z2 := by
  let s2 := Int.mul s s
  have h16 := n12Step16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11
  have h32 := chainN12_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (n12Step16 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) (n12Step16 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) h16 h16
  have h64 := chainN12_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (n12Run32 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) (n12Run32 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) h32 h32
  have h128 := chainN12_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (n12Run64 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) (n12Run64 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) h64 h64
  have h256 := chainN12_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (n12Run128 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) (n12Run128 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) h128 h128
  have h512 := chainN12_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (n12Run256 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) (n12Run256 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) h256 h256
  have h1024 := chainN12_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (n12Run512 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) (n12Run512 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) h512 h512
  have h2048 := chainN12_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (n12Run1024 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) (n12Run1024 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) h1024 h1024
  have h4096 := chainN12_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (n12Run2048 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) (n12Run2048 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) h2048 h2048
  have h8192 := chainN12_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (n12Run4096 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) (n12Run4096 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) h4096 h4096
  have h16384 := chainN12_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (n12Run8192 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) (n12Run8192 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11) h8192 h8192
  have hRun : n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (n12Run16384 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (N12State.mk z2 c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 0)) =
      n12Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (N12State.mk z2 c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 0) := h16384 (N12State.mk z2 c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 0)
  cases hr : n12Run16384 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 (N12State.mk z2 c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 0) with
  | mk zRem d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 acc =>
    change n12SlowTail s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 zRem d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 acc = _
    rw [hr] at hRun
    dsimp only [n12Eval] at hRun
    rw [hRun, n12SlowTail_eq_gen, nullSlowGen_eq_zero]

private def n16Eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 : Int) (st : N16State) : Int :=
  N16State.casesOn st fun z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc =>
    n16SlowTail s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc

private theorem mkStrictN16_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 : List Int) (v : Int) :
    n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (mkStrictN16 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 v) =
      n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (N16State.mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 v) := by
  unfold mkStrictN16
  rw [strictInt_eq]

private theorem n16Step1Raw_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → N16State)
    (hk : ∀ z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ acc_,
      n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (k z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ acc_) =
        n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (N16State.mk z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ acc_)) :
    n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (n16Step1Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc k) =
      n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (N16State.mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc) := by
  cases z with
  | nil =>
    unfold n16Step1Raw
    dsimp only
    exact mkStrictN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 [] c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc
  | cons zv zn =>
    cases c0 with
    | nil =>
      unfold n16Step1Raw
      dsimp only
      exact mkStrictN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (zv :: zn) [] c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc
    | cons q0 c0n =>
      cases c1 with
      | nil =>
        unfold n16Step1Raw
        dsimp only
        exact mkStrictN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (zv :: zn) (q0 :: c0n) [] c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc
      | cons q1 c1n =>
        cases c2 with
        | nil =>
          unfold n16Step1Raw
          dsimp only
          exact mkStrictN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (zv :: zn) (q0 :: c0n) (q1 :: c1n) [] c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc
        | cons q2 c2n =>
          cases c3 with
          | nil =>
            unfold n16Step1Raw
            dsimp only
            exact mkStrictN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) [] c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc
          | cons q3 c3n =>
            cases c4 with
            | nil =>
              unfold n16Step1Raw
              dsimp only
              exact mkStrictN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) [] c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc
            | cons q4 c4n =>
              cases c5 with
              | nil =>
                unfold n16Step1Raw
                dsimp only
                exact mkStrictN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) [] c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc
              | cons q5 c5n =>
                cases c6 with
                | nil =>
                  unfold n16Step1Raw
                  dsimp only
                  exact mkStrictN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) [] c7 c8 c9 c10 c11 c12 c13 c14 c15 acc
                | cons q6 c6n =>
                  cases c7 with
                  | nil =>
                    unfold n16Step1Raw
                    dsimp only
                    exact mkStrictN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) [] c8 c9 c10 c11 c12 c13 c14 c15 acc
                  | cons q7 c7n =>
                    cases c8 with
                    | nil =>
                      unfold n16Step1Raw
                      dsimp only
                      exact mkStrictN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) [] c9 c10 c11 c12 c13 c14 c15 acc
                    | cons q8 c8n =>
                      cases c9 with
                      | nil =>
                        unfold n16Step1Raw
                        dsimp only
                        exact mkStrictN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) [] c10 c11 c12 c13 c14 c15 acc
                      | cons q9 c9n =>
                        cases c10 with
                        | nil =>
                          unfold n16Step1Raw
                          dsimp only
                          exact mkStrictN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) [] c11 c12 c13 c14 c15 acc
                        | cons q10 c10n =>
                          cases c11 with
                          | nil =>
                            unfold n16Step1Raw
                            dsimp only
                            exact mkStrictN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) (q10 :: c10n) [] c12 c13 c14 c15 acc
                          | cons q11 c11n =>
                            cases c12 with
                            | nil =>
                              unfold n16Step1Raw
                              dsimp only
                              exact mkStrictN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) (q10 :: c10n) (q11 :: c11n) [] c13 c14 c15 acc
                            | cons q12 c12n =>
                              cases c13 with
                              | nil =>
                                unfold n16Step1Raw
                                dsimp only
                                exact mkStrictN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) (q10 :: c10n) (q11 :: c11n) (q12 :: c12n) [] c14 c15 acc
                              | cons q13 c13n =>
                                cases c14 with
                                | nil =>
                                  unfold n16Step1Raw
                                  dsimp only
                                  exact mkStrictN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) (q10 :: c10n) (q11 :: c11n) (q12 :: c12n) (q13 :: c13n) [] c15 acc
                                | cons q14 c14n =>
                                  cases c15 with
                                  | nil =>
                                    unfold n16Step1Raw
                                    dsimp only
                                    exact mkStrictN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (zv :: zn) (q0 :: c0n) (q1 :: c1n) (q2 :: c2n) (q3 :: c3n) (q4 :: c4n) (q5 :: c5n) (q6 :: c6n) (q7 :: c7n) (q8 :: c8n) (q9 :: c9n) (q10 :: c10n) (q11 :: c11n) (q12 :: c12n) (q13 :: c13n) (q14 :: c14n) [] acc
                                  | cons q15 c15n =>
                                    unfold n16Step1Raw
                                    dsimp only
                                    rw [hk]
                                    rfl

private theorem n16Step2Raw_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → N16State)
    (hk : ∀ z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ acc_,
      n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (k z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ acc_) =
        n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (N16State.mk z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ acc_)) :
    n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (n16Step2Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc k) =
      n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (N16State.mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc) :=
  n16Step1Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc _ fun z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ acc_ =>
    n16Step1Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ acc_ k hk

private theorem n16Step4Raw_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → N16State)
    (hk : ∀ z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ acc_,
      n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (k z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ acc_) =
        n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (N16State.mk z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ acc_)) :
    n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (n16Step4Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc k) =
      n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (N16State.mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc) :=
  n16Step2Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc _ fun z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ acc_ =>
    n16Step2Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ acc_ k hk

private theorem n16Step8Raw_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 : List Int) (acc : Int)
    (k : List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → List Int → Int → N16State)
    (hk : ∀ z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ acc_,
      n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (k z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ acc_) =
        n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (N16State.mk z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ acc_)) :
    n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (n16Step8Raw s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc k) =
      n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (N16State.mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc) :=
  n16Step4Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc _ fun z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ acc_ =>
    n16Step4Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ acc_ k hk

private theorem n16Step16_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 : Int) (st : N16State) :
    n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (n16Step16 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 st) = n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 st := by
  cases st with
  | mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc =>
    exact n16Step8Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc _ fun z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ acc_ =>
      n16Step8Raw_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 z' c0_ c1_ c2_ c3_ c4_ c5_ c6_ c7_ c8_ c9_ c10_ c11_ c12_ c13_ c14_ c15_ acc_ mkStrictN16 (mkStrictN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15)

private theorem chainN16_eval (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 : Int) (f g : N16State → N16State)
    (hf : ∀ s, n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (f s) = n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 s)
    (hg : ∀ s, n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (g s) = n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 s)
    (st : N16State) : n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (chainN16 f g st) = n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 st := by
  cases st with
  | mk z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc =>
    cases z with
    | nil => rfl
    | cons zv zn =>
      unfold chainN16
      dsimp only
      have hf1 := hf (N16State.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc)
      cases hfm : f (N16State.mk (zv :: zn) c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc) with
      | mk zm d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 d12 d13 d14 d15 accMid =>
        rw [hfm] at hf1
        dsimp only at hf1 ⊢
        cases zm with
        | nil => exact hf1
        | cons zv2 zmn =>
          dsimp only
          cases d0 with
          | nil => exact hf1
          | cons q0 d0n =>
            dsimp only
            exact Eq.trans (hg (N16State.mk (zv2 :: zmn) (q0 :: d0n) d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 d12 d13 d14 d15 accMid)) hf1

private theorem n16Acc_eq (acc s2 zv u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 q0 q1 q2 q3 q4 q5 q6 q7 q8 q9 q10 q11 q12 q13 q14 q15 : Int) :
    Int.add acc (Int.mul (Int.sub (Int.mul s2 zv) (Int.add (Int.add (Int.add (Int.add (Int.mul u0 q0) (Int.mul u1 q1)) (Int.add (Int.mul u2 q2) (Int.mul u3 q3))) (Int.add (Int.add (Int.mul u4 q4) (Int.mul u5 q5)) (Int.add (Int.mul u6 q6) (Int.mul u7 q7)))) (Int.add (Int.add (Int.add (Int.mul u8 q8) (Int.mul u9 q9)) (Int.add (Int.mul u10 q10) (Int.mul u11 q11))) (Int.add (Int.add (Int.mul u12 q12) (Int.mul u13 q13)) (Int.add (Int.mul u14 q14) (Int.mul u15 q15)))))) (Int.sub (Int.mul s2 zv) (Int.add (Int.add (Int.add (Int.add (Int.mul u0 q0) (Int.mul u1 q1)) (Int.add (Int.mul u2 q2) (Int.mul u3 q3))) (Int.add (Int.add (Int.mul u4 q4) (Int.mul u5 q5)) (Int.add (Int.mul u6 q6) (Int.mul u7 q7)))) (Int.add (Int.add (Int.add (Int.mul u8 q8) (Int.mul u9 q9)) (Int.add (Int.mul u10 q10) (Int.mul u11 q11))) (Int.add (Int.add (Int.mul u12 q12) (Int.mul u13 q13)) (Int.add (Int.mul u14 q14) (Int.mul u15 q15))))))) =
      acc + (s2 * zv - (u0 * q0 + (u1 * q1 + (u2 * q2 + (u3 * q3 + (u4 * q4 + (u5 * q5 + (u6 * q6 + (u7 * q7 + (u8 * q8 + (u9 * q9 + (u10 * q10 + (u11 * q11 + (u12 * q12 + (u13 * q13 + (u14 * q14 + (u15 * q15 + 0))))))))))))))))) * (s2 * zv - (u0 * q0 + (u1 * q1 + (u2 * q2 + (u3 * q3 + (u4 * q4 + (u5 * q5 + (u6 * q6 + (u7 * q7 + (u8 * q8 + (u9 * q9 + (u10 * q10 + (u11 * q11 + (u12 * q12 + (u13 * q13 + (u14 * q14 + (u15 * q15 + 0))))))))))))))))) := by
  have hR : Int.sub (Int.mul s2 zv) (Int.add (Int.add (Int.add (Int.add (Int.mul u0 q0) (Int.mul u1 q1)) (Int.add (Int.mul u2 q2) (Int.mul u3 q3))) (Int.add (Int.add (Int.mul u4 q4) (Int.mul u5 q5)) (Int.add (Int.mul u6 q6) (Int.mul u7 q7)))) (Int.add (Int.add (Int.add (Int.mul u8 q8) (Int.mul u9 q9)) (Int.add (Int.mul u10 q10) (Int.mul u11 q11))) (Int.add (Int.add (Int.mul u12 q12) (Int.mul u13 q13)) (Int.add (Int.mul u14 q14) (Int.mul u15 q15))))) =
      s2 * zv - (u0 * q0 + (u1 * q1 + (u2 * q2 + (u3 * q3 + (u4 * q4 + (u5 * q5 + (u6 * q6 + (u7 * q7 + (u8 * q8 + (u9 * q9 + (u10 * q10 + (u11 * q11 + (u12 * q12 + (u13 * q13 + (u14 * q14 + (u15 * q15 + 0)))))))))))))))) := by
    simp only [show ∀ a b : Int, Int.mul a b = a * b from fun _ _ => rfl,
               show ∀ a b : Int, Int.add a b = a + b from fun _ _ => rfl,
               show ∀ a b : Int, Int.sub a b = a - b from fun _ _ => rfl]
    omega
  change acc + (Int.sub (Int.mul s2 zv) (Int.add (Int.add (Int.add (Int.add (Int.mul u0 q0) (Int.mul u1 q1)) (Int.add (Int.mul u2 q2) (Int.mul u3 q3))) (Int.add (Int.add (Int.mul u4 q4) (Int.mul u5 q5)) (Int.add (Int.mul u6 q6) (Int.mul u7 q7)))) (Int.add (Int.add (Int.add (Int.mul u8 q8) (Int.mul u9 q9)) (Int.add (Int.mul u10 q10) (Int.mul u11 q11))) (Int.add (Int.add (Int.mul u12 q12) (Int.mul u13 q13)) (Int.add (Int.mul u14 q14) (Int.mul u15 q15)))))) * (Int.sub (Int.mul s2 zv) (Int.add (Int.add (Int.add (Int.add (Int.mul u0 q0) (Int.mul u1 q1)) (Int.add (Int.mul u2 q2) (Int.mul u3 q3))) (Int.add (Int.add (Int.mul u4 q4) (Int.mul u5 q5)) (Int.add (Int.mul u6 q6) (Int.mul u7 q7)))) (Int.add (Int.add (Int.add (Int.mul u8 q8) (Int.mul u9 q9)) (Int.add (Int.mul u10 q10) (Int.mul u11 q11))) (Int.add (Int.add (Int.mul u12 q12) (Int.mul u13 q13)) (Int.add (Int.mul u14 q14) (Int.mul u15 q15)))))) = _
  rw [hR]

private theorem n16SlowTail_eq_gen (s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 : Int) (z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 : List Int) (acc : Int) :
    n16SlowTail s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 z c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc =
      nullSlowGen s2 z [c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15] [u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, u10, u11, u12, u13, u14, u15] acc := by
  induction z generalizing c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 acc with
  | nil => rfl
  | cons zv zn ih =>
    unfold n16SlowTail nullSlowGen
    dsimp only [colsDotHead, colsTail]
    rw [n16Acc_eq]
    exact ih (tailInt c0) (tailInt c1) (tailInt c2) (tailInt c3) (tailInt c4) (tailInt c5) (tailInt c6) (tailInt c7) (tailInt c8) (tailInt c9) (tailInt c10) (tailInt c11) (tailInt c12) (tailInt c13) (tailInt c14) (tailInt c15) _

private theorem n16Fast_eq_slow (s : Int) (u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 : Int) (z2 c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 : List Int) :
    N16State.casesOn (n16Run16384 (Int.mul s s) u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (N16State.mk z2 c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 0))
      (fun zRem d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 d12 d13 d14 d15 acc => n16SlowTail (Int.mul s s) u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 zRem d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 d12 d13 d14 d15 acc) =
      fastNullResidualSqSlow s [c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15] [u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, u10, u11, u12, u13, u14, u15] z2 := by
  let s2 := Int.mul s s
  have h16 := n16Step16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15
  have h32 := chainN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (n16Step16 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) (n16Step16 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) h16 h16
  have h64 := chainN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (n16Run32 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) (n16Run32 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) h32 h32
  have h128 := chainN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (n16Run64 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) (n16Run64 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) h64 h64
  have h256 := chainN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (n16Run128 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) (n16Run128 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) h128 h128
  have h512 := chainN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (n16Run256 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) (n16Run256 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) h256 h256
  have h1024 := chainN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (n16Run512 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) (n16Run512 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) h512 h512
  have h2048 := chainN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (n16Run1024 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) (n16Run1024 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) h1024 h1024
  have h4096 := chainN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (n16Run2048 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) (n16Run2048 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) h2048 h2048
  have h8192 := chainN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (n16Run4096 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) (n16Run4096 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) h4096 h4096
  have h16384 := chainN16_eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (n16Run8192 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) (n16Run8192 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15) h8192 h8192
  have hRun : n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (n16Run16384 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (N16State.mk z2 c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 0)) =
      n16Eval s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (N16State.mk z2 c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 0) := h16384 (N16State.mk z2 c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 0)
  cases hr : n16Run16384 s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 (N16State.mk z2 c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 0) with
  | mk zRem d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 d12 d13 d14 d15 acc =>
    change n16SlowTail s2 u0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 zRem d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 d12 d13 d14 d15 acc = _
    rw [hr] at hRun
    dsimp only [n16Eval] at hRun
    rw [hRun, n16SlowTail_eq_gen, nullSlowGen_eq_zero]


private theorem fastNullResidualSq_eq_slow_val (s : Int) (qCols : List (List Int)) (z2 : List Int) :
    fastNullResidualSq s qCols z2 =
      fastNullResidualSqSlow s qCols (colMatTransposeVec qCols z2) z2 := by
  unfold fastNullResidualSq
  dsimp only
  rw [strictInt_eq]
  generalize colMatTransposeVec qCols z2 = u2
  cases qCols with | nil => exact nGenFast_eq_slow s _ u2 z2 | cons c0 r1 =>
  cases r1 with | nil => exact nGenFast_eq_slow s _ u2 z2 | cons c1 r2 =>
  cases r2 with | nil => exact nGenFast_eq_slow s _ u2 z2 | cons c2 r3 =>
  cases r3 with | nil => exact nGenFast_eq_slow s _ u2 z2 | cons c3 r4 =>
  cases r4 with | nil => exact nGenFast_eq_slow s _ u2 z2 | cons c4 r5 =>
  cases r5 with | nil => exact nGenFast_eq_slow s _ u2 z2 | cons c5 r6 =>
  cases r6 with | nil => exact nGenFast_eq_slow s _ u2 z2 | cons c6 r7 =>
  cases r7 with | nil => exact nGenFast_eq_slow s _ u2 z2 | cons c7 r8 =>
  cases r8 with
  | nil =>
    dsimp only
    cases u2 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u0 w1 =>
    cases w1 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u1 w2 =>
    cases w2 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u2_ w3 =>
    cases w3 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u3 w4 =>
    cases w4 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u4 w5 =>
    cases w5 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u5 w6 =>
    cases w6 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u6 w7 =>
    cases w7 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u7 w8 =>
    cases w8 with
    | nil => exact n8Fast_eq_slow s u0 u1 u2_ u3 u4 u5 u6 u7 z2 c0 c1 c2 c3 c4 c5 c6 c7
    | cons _ _ => exact nGenFast_eq_slow s _ _ z2
  | cons c8 r9 =>
    cases r9 with | nil => exact nGenFast_eq_slow s _ u2 z2 | cons c9 r10 =>
    cases r10 with | nil => exact nGenFast_eq_slow s _ u2 z2 | cons c10 r11 =>
    cases r11 with | nil => exact nGenFast_eq_slow s _ u2 z2 | cons c11 r12 =>
    cases r12 with
    | nil =>
      dsimp only
      cases u2 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u0 w1 =>
      cases w1 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u1 w2 =>
      cases w2 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u2_ w3 =>
      cases w3 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u3 w4 =>
      cases w4 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u4 w5 =>
      cases w5 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u5 w6 =>
      cases w6 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u6 w7 =>
      cases w7 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u7 w8 =>
      cases w8 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u8 w9 =>
      cases w9 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u9 w10 =>
      cases w10 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u10 w11 =>
      cases w11 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u11 w12 =>
      cases w12 with
      | nil => exact n12Fast_eq_slow s u0 u1 u2_ u3 u4 u5 u6 u7 u8 u9 u10 u11 z2 c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11
      | cons _ _ => exact nGenFast_eq_slow s _ _ z2
    | cons c12 r13 =>
      cases r13 with | nil => exact nGenFast_eq_slow s _ u2 z2 | cons c13 r14 =>
      cases r14 with | nil => exact nGenFast_eq_slow s _ u2 z2 | cons c14 r15 =>
      cases r15 with | nil => exact nGenFast_eq_slow s _ u2 z2 | cons c15 r16 =>
      cases r16 with
      | nil =>
        dsimp only
        cases u2 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u0 w1 =>
        cases w1 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u1 w2 =>
        cases w2 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u2_ w3 =>
        cases w3 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u3 w4 =>
        cases w4 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u4 w5 =>
        cases w5 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u5 w6 =>
        cases w6 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u6 w7 =>
        cases w7 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u7 w8 =>
        cases w8 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u8 w9 =>
        cases w9 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u9 w10 =>
        cases w10 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u10 w11 =>
        cases w11 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u11 w12 =>
        cases w12 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u12 w13 =>
        cases w13 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u13 w14 =>
        cases w14 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u14 w15 =>
        cases w15 with | nil => exact nGenFast_eq_slow s _ _ z2 | cons u15 w16 =>
        cases w16 with
        | nil => exact n16Fast_eq_slow s u0 u1 u2_ u3 u4 u5 u6 u7 u8 u9 u10 u11 u12 u13 u14 u15 z2 c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15
        | cons _ _ => exact nGenFast_eq_slow s _ _ z2
      | cons _ _ => exact nGenFast_eq_slow s _ _ z2

/-! ## Canonical `FastEval` <-> `Vec` / `Mat` Reflection & Soundness Theorems -/

/-- Transpose duality between `matOfCols` and `matOfRows`. -/
theorem transpose_matOfCols (d k : Nat) (cols : List (List Int)) :
    transpose (matOfCols d k cols) = matOfRows k d cols :=
  rfl

/-- Transpose duality between `matOfRows` and `matOfCols`. -/
theorem transpose_matOfRows (r k : Nat) (rows : List (List Int)) :
    transpose (matOfRows r k rows) = matOfCols k r rows :=
  rfl

/-- **Headline (`listDot_eq_dot`):**
    Bounded-depth `listDot xs ys` coincides identically with canonical `dot (vecOfList d xs) (vecOfList d ys)`
    whenever `xs.length = d` and `ys.length = d`. -/
theorem listDot_eq_dot {d : Nat} (xs ys : List Int)
    (hxs : xs.length = d) (hys : ys.length = d) :
    listDot xs ys = dot (vecOfList d xs) (vecOfList d ys) := by
  rw [listDot_eq_slow]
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
        have hxs' : xs'.length = n := Nat.succ.inj hxs
        have hys' : ys'.length = n := Nat.succ.inj hys
        change listDotSlow xs' ys' (0 + x * y) = x * y + dot (vecOfList n xs') (vecOfList n ys')
        rw [listDotSlow_add, Int.zero_add, ih xs' ys' hxs' hys']

/-- Reflection of `listNormSq` onto canonical `normSq`. -/
theorem listNormSq_eq_normSq {d : Nat} (xs : List Int) (hxs : xs.length = d) :
    listNormSq xs = normSq (vecOfList d xs) :=
  listDot_eq_dot xs xs hxs hxs

/-- Reflection of `listL1Norm` onto canonical `l1Norm`. -/
theorem listL1Norm_eq_l1Norm {d : Nat} (xs : List Int) (hxs : xs.length = d) :
    listL1Norm xs = l1Norm (vecOfList d xs) := by
  unfold Platonic.l1Norm Platonic.Bisimulation.l1Norm
  induction d generalizing xs with
  | zero =>
    cases xs with
    | nil => rfl
    | cons _ _ => nomatch hxs
  | succ n ih =>
    cases xs with
    | nil => nomatch hxs
    | cons x xs' =>
      unfold listL1Norm
      change intAbs x + listL1Norm xs' = intAbs x + finSum n fun i => intAbs (vecOfList n xs' i)
      rw [ih xs' (Nat.succ.inj hxs)]

/-- Length preservation for `listSub`. -/
theorem listSub_length {d : Nat} (xs ys : List Int)
    (hxs : xs.length = d) (hys : ys.length = d) :
    (listSub xs ys).length = d := by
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
        unfold listSub
        exact congrArg Nat.succ (ih xs' ys' (Nat.succ.inj hxs) (Nat.succ.inj hys))

/-- Reflection of `listSub` onto canonical `vecSub`. -/
theorem listSub_eq_vecSub {d : Nat} (xs ys : List Int)
    (hxs : xs.length = d) (hys : ys.length = d) :
    vecOfList d (listSub xs ys) = vecSub (vecOfList d xs) (vecOfList d ys) := by
  induction d generalizing xs ys with
  | zero =>
    funext i
    exact absurd i.isLt (Nat.not_lt_zero i.val)
  | succ n ih =>
    cases xs with
    | nil => nomatch hxs
    | cons x xs' =>
      cases ys with
      | nil => nomatch hys
      | cons y ys' =>
        funext ⟨idx, isLt⟩
        cases idx with
        | zero => rfl
        | succ j =>
          exact congrFun
            (ih xs' ys' (Nat.succ.inj hxs) (Nat.succ.inj hys))
            ⟨j, Nat.lt_of_succ_lt_succ isLt⟩

/-- Length preservation for `listScale`. -/
theorem listScale_length (c : Int) (xs : List Int) :
    (listScale c xs).length = xs.length := by
  induction xs with
  | nil => rfl
  | cons _ xs' ih =>
    unfold listScale
    exact congrArg Nat.succ ih

/-- Reflection of `listScale` onto canonical `vecScale`. -/
theorem listScale_eq_vecScale {d : Nat} (c : Int) (xs : List Int) (hxs : xs.length = d) :
    vecOfList d (listScale c xs) = vecScale c (vecOfList d xs) := by
  induction d generalizing xs with
  | zero =>
    funext i
    exact absurd i.isLt (Nat.not_lt_zero i.val)
  | succ n ih =>
    cases xs with
    | nil => nomatch hxs
    | cons x xs' =>
      funext ⟨idx, isLt⟩
      cases idx with
      | zero => rfl
      | succ j =>
        exact congrFun (ih xs' (Nat.succ.inj hxs)) ⟨j, Nat.lt_of_succ_lt_succ isLt⟩

/-- Length preservation for `listQuantize`. -/
theorem listQuantize_length (q : Int) (xs : List Int) :
    (listQuantize q xs).length = xs.length := by
  induction xs with
  | nil => rfl
  | cons _ xs' ih =>
    unfold listQuantize
    exact congrArg Nat.succ ih

/-- Reflection of `listQuantize` onto canonical `quantizeVec`. -/
theorem listQuantize_eq_quantizeVec {k : Nat} (q : Int) (xs : List Int) (hxs : xs.length = k) :
    vecOfList k (listQuantize q xs) = quantizeVec q (vecOfList k xs) := by
  induction k generalizing xs with
  | zero =>
    funext i
    exact absurd i.isLt (Nat.not_lt_zero i.val)
  | succ n ih =>
    cases xs with
    | nil => nomatch hxs
    | cons x xs' =>
      funext ⟨idx, isLt⟩
      cases idx with
      | zero => rfl
      | succ j =>
        exact congrFun (ih xs' (Nat.succ.inj hxs)) ⟨j, Nat.lt_of_succ_lt_succ isLt⟩

private theorem rowMatVecSlow_length (u : List Int) (rows : List (List Int)) :
    (rowMatVecSlow u rows).length = rows.length := by
  induction rows with
  | nil => rfl
  | cons _ rows' ih =>
    unfold rowMatVecSlow
    exact congrArg Nat.succ ih

/-- Length preservation for `rowMatVec`. -/
theorem rowMatVec_length (rows : List (List Int)) (u : List Int) :
    (rowMatVec rows u).length = rows.length := by
  rw [rowMatVec_eq_slow]
  exact rowMatVecSlow_length u rows

/-- Length preservation for `colMatTransposeVec`. -/
theorem colMatTransposeVec_length (cols : List (List Int)) (z : List Int) :
    (colMatTransposeVec cols z).length = cols.length :=
  rowMatVec_length cols z

private theorem rowMatVecSlow_eq_matVec {r k : Nat} (rows : List (List Int)) (u : List Int)
    (hRows : rows.length = r)
    (hCols : ∀ row ∈ rows, row.length = k)
    (hu : u.length = k) :
    vecOfList r (rowMatVecSlow u rows) = matVec (matOfRows r k rows) (vecOfList k u) := by
  induction r generalizing rows with
  | zero =>
    funext i
    exact absurd i.isLt (Nat.not_lt_zero i.val)
  | succ n ih =>
    cases rows with
    | nil => nomatch hRows
    | cons row rows' =>
      funext ⟨idx, isLt⟩
      cases idx with
      | zero =>
        change listDot row u = dot (vecOfList k row) (vecOfList k u)
        exact listDot_eq_dot row u (hCols row (List.Mem.head rows')) hu
      | succ j =>
        exact congrFun
          (ih rows' (Nat.succ.inj hRows) (fun c hc => hCols c (List.Mem.tail row hc)))
          ⟨j, Nat.lt_of_succ_lt_succ isLt⟩

/-- Reflection of `rowMatVec` onto canonical `matVec (matOfRows r k rows)`. -/
theorem rowMatVec_eq_matVec {r k : Nat} (rows : List (List Int)) (u : List Int)
    (hRows : rows.length = r)
    (hCols : ∀ row ∈ rows, row.length = k)
    (hu : u.length = k) :
    vecOfList r (rowMatVec rows u) = matVec (matOfRows r k rows) (vecOfList k u) := by
  rw [rowMatVec_eq_slow]
  exact rowMatVecSlow_eq_matVec rows u hRows hCols hu

/-- Reflection of `colMatTransposeVec` onto canonical `matVec (transpose (matOfCols d k cols))`. -/
theorem colMatTransposeVec_eq_matVec_transpose {d k : Nat}
    (cols : List (List Int)) (z : List Int)
    (hColsLen : cols.length = k)
    (hColD : ∀ col ∈ cols, col.length = d)
    (hz : z.length = d) :
    vecOfList k (colMatTransposeVec cols z) =
      matVec (transpose (matOfCols d k cols)) (vecOfList d z) :=
  rowMatVec_eq_matVec cols z hColsLen hColD hz

private theorem listSubScaled_length {d : Nat} (acc col : List Int) (c : Int)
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

private theorem listSubScaled_eq {d : Nat} (acc col : List Int) (c : Int)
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

private theorem subColsScaled_length {d k : Nat} (cols : List (List Int)) (u acc : List Int)
    (hColsLen : cols.length = k)
    (hColD : ∀ col ∈ cols, col.length = d)
    (hu : u.length = k)
    (hAcc : acc.length = d) :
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
          listSubScaled_length acc col c hAcc hCol
        exact ih cols' u' (listSubScaled acc col c)
          (Nat.succ.inj hColsLen)
          (fun c' hc' => hColD c' (List.Mem.tail col hc'))
          (Nat.succ.inj hu)
          hNext

private theorem subColsScaled_eq {d k : Nat} (cols : List (List Int)) (u acc : List Int)
    (hColsLen : cols.length = k)
    (hColD : ∀ col ∈ cols, col.length = d)
    (hu : u.length = k)
    (hAcc : acc.length = d) :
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
          listSubScaled_length acc col c hAcc hCol
        rw [ih cols' u' (listSubScaled acc col c)
              (Nat.succ.inj hColsLen)
              (fun c' hc' => hColD c' (List.Mem.tail col hc'))
              (Nat.succ.inj hu)
              hNextLen]
        rw [listSubScaled_eq acc col c hAcc hCol]
        funext i
        change (listGetInt acc i.val - c * listGetInt col i.val) -
            (matVec (matOfCols d n cols') (vecOfList n u')) i =
          listGetInt acc i.val -
            (listGetInt col i.val * c + (matVec (matOfCols d n cols') (vecOfList n u')) i)
        rw [Int.mul_comm c (listGetInt col i.val)]
        omega

/-- Reflection of `fastAlignmentResidualSq` onto canonical `AlignmentResidualSq`. -/
theorem fastAlignmentResidualSq_eq {d1 d2 k : Nat}
    (pCols qCols : List (List Int)) (z1 z2 : List Int)
    (hpLen : pCols.length = k) (hpD1 : ∀ col ∈ pCols, col.length = d1)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hz1 : z1.length = d1) (hz2 : z2.length = d2) :
    fastAlignmentResidualSq pCols qCols z1 z2 =
      AlignmentResidualSq
        (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1) (vecOfList d2 z2) := by
  unfold fastAlignmentResidualSq Platonic.AlignmentResidualSq Platonic.StiefelCert.AlignmentResidualSq
  dsimp only
  rw [forceShortVec_eq]
  have hu1Len : (colMatTransposeVec pCols z1).length = k := by
    rw [colMatTransposeVec_length]
    exact hpLen
  have hu2Len : (colMatTransposeVec qCols z2).length = k := by
    rw [colMatTransposeVec_length]
    exact hqLen
  have hSubLen : (listSub (colMatTransposeVec pCols z1) (colMatTransposeVec qCols z2)).length = k :=
    listSub_length _ _ hu1Len hu2Len
  rw [listNormSq_eq_normSq _ hSubLen,
      listSub_eq_vecSub _ _ hu1Len hu2Len,
      colMatTransposeVec_eq_matVec_transpose pCols z1 hpLen hpD1 hz1,
      colMatTransposeVec_eq_matVec_transpose qCols z2 hqLen hqD2 hz2]

/-- Exact reflection of `fastAlignmentResidualSq` onto canonical `AlignmentResidualSq`. -/
theorem fastAlignmentResidualSq_eq_AlignmentResidualSq {d1 d2 k : Nat}
    (pCols qCols : List (List Int)) (z1 z2 : List Int)
    (hpLen : pCols.length = k) (hpD1 : ∀ col ∈ pCols, col.length = d1)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hz1 : z1.length = d1) (hz2 : z2.length = d2) :
    fastAlignmentResidualSq pCols qCols z1 z2 =
      AlignmentResidualSq
        (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1) (vecOfList d2 z2) :=
  fastAlignmentResidualSq_eq pCols qCols z1 z2 hpLen hpD1 hqLen hqD2 hz1 hz2

/-- Reflection of `fastWhitenedResidualSq` onto canonical `‖W (Pᵀ z₁ - Qᵀ z₂)‖₂²`. -/
theorem fastWhitenedResidualSq_eq {d1 d2 r k : Nat}
    (wRows pCols qCols : List (List Int)) (z1 z2 : List Int)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hpLen : pCols.length = k) (hpD1 : ∀ col ∈ pCols, col.length = d1)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hz1 : z1.length = d1) (hz2 : z2.length = d2) :
    fastWhitenedResidualSq wRows pCols qCols z1 z2 =
      normSq
        (matVec (matOfRows r k wRows)
          (vecSub
            (matVec (transpose (matOfCols d1 k pCols)) (vecOfList d1 z1))
            (matVec (transpose (matOfCols d2 k qCols)) (vecOfList d2 z2)))) := by
  unfold fastWhitenedResidualSq
  dsimp only
  rw [forceShortVec_eq]
  have hu1Len : (colMatTransposeVec pCols z1).length = k := by
    rw [colMatTransposeVec_length]
    exact hpLen
  have hu2Len : (colMatTransposeVec qCols z2).length = k := by
    rw [colMatTransposeVec_length]
    exact hqLen
  have hDeltaLen :
      (listSub (colMatTransposeVec pCols z1) (colMatTransposeVec qCols z2)).length = k :=
    listSub_length _ _ hu1Len hu2Len
  have hWLen :
      (rowMatVec wRows
        (listSub (colMatTransposeVec pCols z1) (colMatTransposeVec qCols z2))).length = r := by
    rw [rowMatVec_length]
    exact hwLen
  rw [listNormSq_eq_normSq _ hWLen,
      rowMatVec_eq_matVec wRows _ hwLen hwK hDeltaLen,
      listSub_eq_vecSub _ _ hu1Len hu2Len,
      colMatTransposeVec_eq_matVec_transpose pCols z1 hpLen hpD1 hz1,
      colMatTransposeVec_eq_matVec_transpose qCols z2 hqLen hqD2 hz2]

/-- Exact reflection of `fastWhitenedResidualSq` onto canonical `WhitenedResidualSq`. -/
theorem fastWhitenedResidualSq_eq_WhitenedResidualSq {d1 d2 r k : Nat}
    (wRows pCols qCols : List (List Int)) (z1 z2 : List Int)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hpLen : pCols.length = k) (hpD1 : ∀ col ∈ pCols, col.length = d1)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hz1 : z1.length = d1) (hz2 : z2.length = d2) :
    fastWhitenedResidualSq wRows pCols qCols z1 z2 =
      WhitenedResidualSq
        (matOfRows r k wRows) (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1) (vecOfList d2 z2) :=
  fastWhitenedResidualSq_eq wRows pCols qCols z1 z2 hwLen hwK hpLen hpD1 hqLen hqD2 hz1 hz2

/-- Reflection of `fastNullResidualSq` onto canonical `NullResidualSq`. -/
theorem fastNullResidualSq_eq {d2 k : Nat}
    (s : Int) (qCols : List (List Int)) (z2 : List Int)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hz2 : z2.length = d2) :
    fastNullResidualSq s qCols z2 =
      NullResidualSq s (matOfCols d2 k qCols) (vecOfList d2 z2) := by
  rw [fastNullResidualSq_eq_slow_val]
  unfold fastNullResidualSqSlow
    Platonic.NullResidualSq Platonic.NullSpaceStego.NullResidualSq
    Platonic.NullSpaceStego.ResidualVec
  have hu2Len : (colMatTransposeVec qCols z2).length = k := by
    rw [colMatTransposeVec_length]
    exact hqLen
  have hBaseLen : (listScale (Int.mul s s) z2).length = d2 := by
    rw [listScale_length]
    exact hz2
  have hResLen :
      (subColsScaled qCols (colMatTransposeVec qCols z2) (listScale (Int.mul s s) z2)).length = d2 :=
    subColsScaled_length qCols _ _ hqLen hqD2 hu2Len hBaseLen
  rw [listNormSq_eq_normSq _ hResLen,
      subColsScaled_eq qCols _ _ hqLen hqD2 hu2Len hBaseLen,
      listScale_eq_vecScale (Int.mul s s) z2 hz2,
      colMatTransposeVec_eq_matVec_transpose qCols z2 hqLen hqD2 hz2]
  rfl

private theorem fastDualDecompResidual_length {r k : Nat}
    (s : Int) (wRows : List (List Int)) (h g : List Int)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hh : h.length = k) (hg : g.length = r) :
    (fastDualDecompResidual s wRows h g).length = k := by
  unfold fastDualDecompResidual
  rw [forceShortVec_eq]
  have hBase : (listScale s h).length = k := by
    rw [listScale_length]
    exact hh
  exact subColsScaled_length wRows g (listScale s h) hwLen hwK hg hBase

private theorem fastDualDecompResidual_eq {r k : Nat}
    (s : Int) (wRows : List (List Int)) (h g : List Int)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hh : h.length = k) (hg : g.length = r) :
    vecOfList k (fastDualDecompResidual s wRows h g) =
      vecSub (vecScale s (vecOfList k h))
        (matVec (transpose (matOfRows r k wRows)) (vecOfList r g)) := by
  unfold fastDualDecompResidual
  rw [forceShortVec_eq]
  have hBase : (listScale s h).length = k := by
    rw [listScale_length]
    exact hh
  rw [subColsScaled_eq wRows g (listScale s h) hwLen hwK hg hBase,
      listScale_eq_vecScale s h hh]
  rfl

/-- Equivalence between `listEqBool` and propositional equality on `List Int`. -/
theorem listEqBool_eq_true_iff (xs ys : List Int) :
    listEqBool xs ys = true ↔ xs = ys := by
  induction xs generalizing ys with
  | nil =>
    cases ys with
    | nil => exact ⟨fun _ => rfl, fun _ => rfl⟩
    | cons _ _ => exact ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  | cons x xs' ih =>
    cases ys with
    | nil => exact ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
    | cons y ys' =>
      simp only [listEqBool, Bool.and_eq_true, decide_eq_true_eq]
      refine ⟨?_, ?_⟩
      · intro h
        rcases h with ⟨hxy, htail⟩
        rw [hxy, (ih ys').mp htail]
      · intro h
        injection h with hxy htail
        exact ⟨hxy, (ih ys').mpr htail⟩

/-- Equivalence between `fastFirewallDecisionEqBool` and propositional equality. -/
theorem fastFirewallDecisionEqBool_eq_true_iff (d1 d2 : FastFirewallDecision) :
    fastFirewallDecisionEqBool d1 d2 = true ↔ d1 = d2 := by
  cases d1 <;> cases d2
  · simp only [fastFirewallDecisionEqBool]
    refine ⟨?_, ?_⟩
    · intro h
      exact congrArg FastFirewallDecision.PassQuantized ((listEqBool_eq_true_iff _ _).mp h)
    · intro h
      injection h with hc
      exact (listEqBool_eq_true_iff _ _).mpr hc
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun _ => rfl), (fun _ => rfl)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun h => by nomatch h), (fun h => by nomatch h)⟩
  · refine ⟨(fun _ => rfl), (fun _ => rfl)⟩

/-! ## Constructive Two-Term Algebra & Soundness Theorems -/

/-- Constructive square-root-free two-term bound: if `a² ≤ xSq`, `b² ≤ ySq`, and
    `fastTwoTermSqrtFreeCert xSq ySq mBound = true`, then `|a + b| ≤ mBound`. -/
theorem fastTwoTermSqrtFreeCert_sound {a b xSq ySq mBound : Int}
    (ha : a * a ≤ xSq)
    (hb : b * b ≤ ySq)
    (hCert : fastTwoTermSqrtFreeCert xSq ySq mBound = true) :
    a + b ≤ mBound ∧ -(a + b) ≤ mBound := by
  unfold fastTwoTermSqrtFreeCert at hCert
  have hdec := of_decide_eq_true hCert
  rcases hdec with ⟨hm, hx, hy, hSum, hProd⟩
  have hexp : (a + b) * (a + b) = a * a + b * b + 2 * (a * b) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm b a]
    omega
  have hSqBound : (a + b) * (a + b) ≤ mBound * mBound := by
    if hab : a * b ≤ 0 then
      rw [hexp]
      omega
    else
      have hD_nn : 0 ≤ mBound * mBound - xSq - ySq := by omega
      have ha_nn : 0 ≤ a * a := int_sq_nonneg a
      have hb_nn : 0 ≤ b * b := int_sq_nonneg b
      have h4a : 4 * (a * a) ≤ 4 * xSq := mul_le_mul_nonneg_left (by omega) ha
      have h4ab1 : (4 * (a * a)) * (b * b) ≤ (4 * xSq) * (b * b) :=
        mul_le_mul_nonneg_right hb_nn h4a
      have h4x_nn : 0 ≤ 4 * xSq := by omega
      have h4ab2 : (4 * xSq) * (b * b) ≤ (4 * xSq) * ySq :=
        mul_le_mul_nonneg_left h4x_nn hb
      have h2ab_sq : (2 * (a * b)) * (2 * (a * b)) = (4 * (a * a)) * (b * b) := by
        rw [Int.mul_assoc 2 (a * b) (2 * (a * b)),
            ← Int.mul_assoc (a * b) 2 (a * b),
            Int.mul_comm (a * b) 2,
            Int.mul_assoc 2 (a * b) (a * b),
            ← Int.mul_assoc 2 2 ((a * b) * (a * b)),
            show (2 : Int) * 2 = 4 from rfl,
            Int.mul_assoc a b (a * b),
            ← Int.mul_assoc b a b,
            Int.mul_comm b a,
            Int.mul_assoc a b b,
            ← Int.mul_assoc a a (b * b),
            ← Int.mul_assoc 4 (a * a) (b * b)]
      have h2ab_le_Dsq :
          (2 * (a * b)) * (2 * (a * b)) ≤
            (mBound * mBound - xSq - ySq) * (mBound * mBound - xSq - ySq) := by
        rw [h2ab_sq]
        exact Int.le_trans h4ab1 (Int.le_trans h4ab2 hProd)
      have h2ab_le_D : 2 * (a * b) ≤ mBound * mBound - xSq - ySq :=
        int_le_of_sq_le_sq hD_nn h2ab_le_Dsq
      rw [hexp]
      omega
  refine ⟨?_, ?_⟩
  · exact int_le_of_sq_le_sq hm hSqBound
  · have hNegSq : (-(a + b)) * (-(a + b)) ≤ mBound * mBound := by
      rw [Int.neg_mul_neg]
      exact hSqBound
    exact int_le_of_sq_le_sq hm hNegSq

/-- Reflection of `fastSinglePassHalfspaceCert` onto canonical `singlePassHalfspaceCert`. -/
theorem fastSinglePassHalfspaceCert_eq {d2 k : Nat}
    (qCols : List (List Int)) (h : List Int) (tau epsAlignSq : Int) (z2 : List Int)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hh : h.length = k) (hz2 : z2.length = d2) :
    fastSinglePassHalfspaceCert qCols h tau epsAlignSq z2 =
      singlePassHalfspaceCert
        (matOfCols d2 k qCols) (vecOfList k h) tau epsAlignSq (vecOfList d2 z2) := by
  unfold fastSinglePassHalfspaceCert singlePassHalfspaceCert
  dsimp only
  have hu2Len : (colMatTransposeVec qCols z2).length = k := by
    rw [colMatTransposeVec_length]
    exact hqLen
  rw [listDot_eq_dot h (colMatTransposeVec qCols z2) hh hu2Len,
      colMatTransposeVec_eq_matVec_transpose qCols z2 hqLen hqD2 hz2,
      listNormSq_eq_normSq h hh]

/-- **Headline (`fastSinglePassHalfspaceCert_sound`):**
    If `fastSinglePassHalfspaceCert qCols h tau epsAlignSq z2 = true` on `List Int` target data
    and canonical `AlignmentResidualSq` on `(pCols, qCols, z1, z2)` is at most `epsAlignSq`,
    then unobserved source representation `Pᵀ z₁` satisfies `tau ≤ ⟨h, Pᵀ z₁⟩`. -/
theorem fastSinglePassHalfspaceCert_sound {d1 d2 k : Nat}
    (pCols qCols : List (List Int)) (h : List Int)
    (tau epsAlignSq : Int) (z1 z2 : List Int)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hh : h.length = k) (hz2 : z2.length = d2)
    (hCert : fastSinglePassHalfspaceCert qCols h tau epsAlignSq z2 = true)
    (hAlign :
      AlignmentResidualSq
        (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1) (vecOfList d2 z2) ≤ epsAlignSq) :
    tau ≤ dot (vecOfList k h) (matVec (transpose (matOfCols d1 k pCols)) (vecOfList d1 z1)) := by
  rw [fastSinglePassHalfspaceCert_eq qCols h tau epsAlignSq z2 hqLen hqD2 hh hz2] at hCert
  exact single_pass_halfspace_transport
    (matOfCols d1 k pCols) (matOfCols d2 k qCols) (vecOfList k h)
    tau epsAlignSq (vecOfList d1 z1) (vecOfList d2 z2) hCert hAlign

/-- List-only corollary of `fastSinglePassHalfspaceCert_sound` consuming
    `fastAlignmentResidualSq pCols qCols z1 z2 ≤ epsAlignSq` as a hypothesis on lists. -/
theorem fastSinglePassHalfspaceCert_fast_sound {d1 d2 k : Nat}
    (pCols qCols : List (List Int)) (h : List Int)
    (tau epsAlignSq : Int) (z1 z2 : List Int)
    (hpLen : pCols.length = k) (hpD1 : ∀ col ∈ pCols, col.length = d1)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hh : h.length = k) (hz1 : z1.length = d1) (hz2 : z2.length = d2)
    (hCert : fastSinglePassHalfspaceCert qCols h tau epsAlignSq z2 = true)
    (hFastAlign : fastAlignmentResidualSq pCols qCols z1 z2 ≤ epsAlignSq) :
    tau ≤ dot (vecOfList k h) (matVec (transpose (matOfCols d1 k pCols)) (vecOfList d1 z1)) := by
  rw [fastAlignmentResidualSq_eq pCols qCols z1 z2 hpLen hpD1 hqLen hqD2 hz1 hz2] at hFastAlign
  exact fastSinglePassHalfspaceCert_sound
    pCols qCols h tau epsAlignSq z1 z2 hqLen hqD2 hh hz2 hCert hFastAlign

private theorem normSq_matVec_vecSub_comm {r k : Nat} (W : Mat r k) (u v : Vec k) :
    normSq (matVec W (vecSub v u)) = normSq (matVec W (vecSub u v)) := by
  have hSub : matVec W (vecSub v u) = vecSub (matVec W v) (matVec W u) :=
    matVec_sub W v u
  have hSub' : matVec W (vecSub u v) = vecSub (matVec W u) (matVec W v) :=
    matVec_sub W u v
  rw [hSub, hSub']
  exact Platonic.PolyhedralCert.normSq_vecSub_comm (matVec W v) (matVec W u)

/-- **Headline (`fastMahalanobisHalfspaceCert_sound`):**
    List form of `mahalanobis_halfspace_transport_sound`: for `s > 0` and lists of the stated
    lengths, if `fastMahalanobisHalfspaceCert qCols wRows h g s tau epsMahSq epsIsoSq z2 = true`
    (a check that reads `z2` only) and the whitened and isotropic pair residuals are at most
    `epsMahSq` and `epsIsoSq` (hypotheses about both `z1` and `z2`), then
    `tau ≤ ⟨h, Pᵀ z₁⟩`. -/
theorem fastMahalanobisHalfspaceCert_sound {d1 d2 r k : Nat}
    (pCols qCols wRows : List (List Int)) (h g : List Int)
    (s tau epsMahSq epsIsoSq : Int) (z1 z2 : List Int)
    (hs : 0 < s)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hh : h.length = k) (hg : g.length = r) (hz2 : z2.length = d2)
    (hCert : fastMahalanobisHalfspaceCert qCols wRows h g s tau epsMahSq epsIsoSq z2 = true)
    (hMah :
      normSq
        (matVec (matOfRows r k wRows)
          (vecSub
            (matVec (transpose (matOfCols d1 k pCols)) (vecOfList d1 z1))
            (matVec (transpose (matOfCols d2 k qCols)) (vecOfList d2 z2)))) ≤ epsMahSq)
    (hIso :
      AlignmentResidualSq
        (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1) (vecOfList d2 z2) ≤ epsIsoSq) :
    tau ≤ dot (vecOfList k h) (matVec (transpose (matOfCols d1 k pCols)) (vecOfList d1 z1)) := by
  unfold fastMahalanobisHalfspaceCert at hCert
  dsimp only at hCert
  rw [Bool.and_eq_true, decide_eq_true_eq] at hCert
  rcases hCert with ⟨_, hTwo⟩
  let P := matOfCols d1 k pCols
  let Q := matOfCols d2 k qCols
  let W := matOfRows r k wRows
  let vh := vecOfList k h
  let vg := vecOfList r g
  let vz1 := vecOfList d1 z1
  let vz2 := vecOfList d2 z2
  let u1 := matVec (transpose P) vz1
  let u2 := matVec (transpose Q) vz2
  let rH := vecSub (vecScale s vh) (matVec (transpose W) vg)
  let delta := vecSub u2 u1
  have hu2Len : (colMatTransposeVec qCols z2).length = k := by
    rw [colMatTransposeVec_length]
    exact hqLen
  have hm2Eq : listDot h (colMatTransposeVec qCols z2) - tau = dot vh u2 - tau := by
    rw [listDot_eq_dot h (colMatTransposeVec qCols z2) hh hu2Len,
        colMatTransposeVec_eq_matVec_transpose qCols z2 hqLen hqD2 hz2]
  have hrHLen : (fastDualDecompResidual s wRows h g).length = k :=
    fastDualDecompResidual_length s wRows h g hwLen hwK hh hg
  have hrHEq : listNormSq (fastDualDecompResidual s wRows h g) = normSq rH := by
    rw [listNormSq_eq_normSq _ hrHLen,
        fastDualDecompResidual_eq s wRows h g hwLen hwK hh hg]
  have hgNormEq : listNormSq g = normSq vg := listNormSq_eq_normSq g hg
  rw [hm2Eq, hrHEq, hgNormEq] at hTwo
  have hMahRev : normSq (matVec W delta) ≤ epsMahSq := by
    rw [normSq_matVec_vecSub_comm W u1 u2]
    exact hMah
  have hIsoRev : normSq delta ≤ epsIsoSq := by
    rw [Platonic.PolyhedralCert.normSq_vecSub_comm u2 u1]
    exact hIso
  have hCS1 :
      (dot vg (matVec W delta)) * (dot vg (matVec W delta)) ≤ normSq vg * epsMahSq :=
    Int.le_trans
      (cauchy_schwarz_int vg (matVec W delta))
      (mul_le_mul_nonneg_left (normSq_nonneg vg) hMahRev)
  have hCS2 : (dot rH delta) * (dot rH delta) ≤ normSq rH * epsIsoSq :=
    Int.le_trans
      (cauchy_schwarz_int rH delta)
      (mul_le_mul_nonneg_left (normSq_nonneg rH) hIsoRev)
  have hSumLe :
      dot vg (matVec W delta) + dot rH delta ≤ s * (dot vh u2 - tau) :=
    (fastTwoTermSqrtFreeCert_sound hCS1 hCS2 hTwo).1
  have hDecompVec : vecScale s vh = vecAdd (matVec (transpose W) vg) rH := by
    funext j
    show s * vh j = (matVec (transpose W) vg) j + (s * vh j - (matVec (transpose W) vg) j)
    omega
  have hDecompDot :
      s * (dot vh u2 - dot vh u1) = dot vg (matVec W delta) + dot rH delta := by
    rw [← dot_sub_right vh u2 u1, ← dot_scale_left s vh delta, hDecompVec,
        dot_add_left, dot_transpose_matVec (transpose W) vg delta]
    rfl
  rw [← hDecompDot] at hSumLe
  have hPosProd : 0 ≤ s * (dot vh u1 - tau) := by
    rw [Int.mul_sub, Int.mul_sub] at hSumLe
    rw [Int.mul_sub]
    omega
  have hMargin1 : 0 ≤ dot vh u1 - tau :=
    nonneg_of_pos_mul_nonneg hs hPosProd
  change 0 ≤ dot (vecOfList k h) (matVec (transpose (matOfCols d1 k pCols)) (vecOfList d1 z1)) - tau at hMargin1
  omega

/-- List-only corollary of `fastMahalanobisHalfspaceCert_sound` consuming
    `fastWhitenedResidualSq` and `fastAlignmentResidualSq` as hypotheses on lists. -/
theorem fastMahalanobisHalfspaceCert_fast_sound {d1 d2 r k : Nat}
    (pCols qCols wRows : List (List Int)) (h g : List Int)
    (s tau epsMahSq epsIsoSq : Int) (z1 z2 : List Int)
    (hs : 0 < s)
    (hpLen : pCols.length = k) (hpD1 : ∀ col ∈ pCols, col.length = d1)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hwLen : wRows.length = r) (hwK : ∀ row ∈ wRows, row.length = k)
    (hh : h.length = k) (hg : g.length = r)
    (hz1 : z1.length = d1) (hz2 : z2.length = d2)
    (hCert : fastMahalanobisHalfspaceCert qCols wRows h g s tau epsMahSq epsIsoSq z2 = true)
    (hFastMah : fastWhitenedResidualSq wRows pCols qCols z1 z2 ≤ epsMahSq)
    (hFastIso : fastAlignmentResidualSq pCols qCols z1 z2 ≤ epsIsoSq) :
    tau ≤ dot (vecOfList k h) (matVec (transpose (matOfCols d1 k pCols)) (vecOfList d1 z1)) := by
  rw [fastWhitenedResidualSq_eq wRows pCols qCols z1 z2
        hwLen hwK hpLen hpD1 hqLen hqD2 hz1 hz2] at hFastMah
  rw [fastAlignmentResidualSq_eq pCols qCols z1 z2
        hpLen hpD1 hqLen hqD2 hz1 hz2] at hFastIso
  exact fastMahalanobisHalfspaceCert_sound
    pCols qCols wRows h g s tau epsMahSq epsIsoSq z1 z2
    hs hqLen hqD2 hwLen hwK hh hg hz2 hCert hFastMah hFastIso

private theorem firewallDecisionOfFast_ite {k : Nat} (P : Prop) [Decidable P]
    (a b : FastFirewallDecision) :
    firewallDecisionOfFast k (if P then a else b) =
      if P then firewallDecisionOfFast k a else firewallDecisionOfFast k b := by
  split <;> rfl

/-- Exact decision reflection between `fastEvaluateFirewall` and canonical `evaluateFirewall`. -/
theorem fastEvaluateFirewall_eq {d2 k : Nat}
    (qCols : List (List Int)) (h : List Int)
    (s q tau epsAlignSq epsNullSq : Int) (z2 : List Int)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hh : h.length = k) (hz2 : z2.length = d2) :
    firewallDecisionOfFast k
      (fastEvaluateFirewall qCols h s q tau epsAlignSq epsNullSq z2) =
      evaluateFirewall
        (matOfCols d2 k qCols) (vecOfList k h)
        s q tau epsAlignSq epsNullSq (vecOfList d2 z2) := by
  unfold fastEvaluateFirewall Platonic.evaluateFirewall Platonic.QuantizedFirewall.evaluateFirewall
  dsimp only
  rw [fastNullResidualSq_eq s qCols z2 hqLen hqD2 hz2, firewallDecisionOfFast_ite]
  split
  · rfl
  · rw [forceShortVec_eq]
    have hu2Len : (colMatTransposeVec qCols z2).length = k := by
      rw [colMatTransposeVec_length]
      exact hqLen
    have hu2Eq :
        vecOfList k (colMatTransposeVec qCols z2) =
          QuantizedFirewall.projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2) :=
      colMatTransposeVec_eq_matVec_transpose qCols z2 hqLen hqD2 hz2
    have hCodeLen : (listQuantize q (colMatTransposeVec qCols z2)).length = k := by
      rw [listQuantize_length]
      exact hu2Len
    have hCodeEq :
        vecOfList k (listQuantize q (colMatTransposeVec qCols z2)) =
          QuantizedFirewall.quantizeVec q
            (QuantizedFirewall.projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2)) := by
      change vecOfList k (listQuantize q (colMatTransposeVec qCols z2)) =
        quantizeVec q (QuantizedFirewall.projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2))
      rw [listQuantize_eq_quantizeVec q _ hu2Len, hu2Eq]
    have hScaleLen :
        (listScale q (listQuantize q (colMatTransposeVec qCols z2))).length = k := by
      rw [listScale_length]
      exact hCodeLen
    have hDotEq :
        listDot h (listScale q (listQuantize q (colMatTransposeVec qCols z2))) =
          dot (vecOfList k h)
            (vecScale q
              (QuantizedFirewall.quantizeVec q
                (QuantizedFirewall.projectSubspace (matOfCols d2 k qCols) (vecOfList d2 z2)))) := by
      rw [listDot_eq_dot h _ hh hScaleLen,
          listScale_eq_vecScale q _ hCodeLen,
          hCodeEq]
    rw [hDotEq, listL1Norm_eq_l1Norm h hh, listNormSq_eq_normSq h hh, firewallDecisionOfFast_ite]
    split
    · unfold firewallDecisionOfFast
      exact congrArg FirewallDecision.PassQuantized hCodeEq
    · rfl

/-- **Headline (`fastEvaluateFirewall_sound`):**
    List form of `evaluateFirewall_sound`, for every `d1 d2 k` and lists of the stated lengths:
    if `fastEvaluateFirewall qCols h s q tau epsAlignSq epsNullSq z2 = PassQuantized code` (the
    procedure reads `z2` only) and the pair residual bound `AlignmentResidualSq ≤ epsAlignSq`
    holds (a hypothesis about both `z1` and `z2`), then `NullResidualSq s Q z₂ ≤ epsNullSq` and
    `tau ≤ ⟨h, Pᵀ z₁⟩`. -/
theorem fastEvaluateFirewall_sound {d1 d2 k : Nat}
    (pCols qCols : List (List Int)) (h : List Int)
    (s q tau epsAlignSq epsNullSq : Int)
    (z1 z2 code : List Int)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hh : h.length = k) (hz2 : z2.length = d2)
    (hEval :
      fastEvaluateFirewall qCols h s q tau epsAlignSq epsNullSq z2 =
        FastFirewallDecision.PassQuantized code)
    (hAlign :
      AlignmentResidualSq
        (matOfCols d1 k pCols) (matOfCols d2 k qCols)
        (vecOfList d1 z1) (vecOfList d2 z2) ≤ epsAlignSq) :
    NullResidualSq s (matOfCols d2 k qCols) (vecOfList d2 z2) ≤ epsNullSq ∧
      tau ≤ dot (vecOfList k h) (matVec (transpose (matOfCols d1 k pCols)) (vecOfList d1 z1)) := by
  have hCanon :
      evaluateFirewall
        (matOfCols d2 k qCols) (vecOfList k h)
        s q tau epsAlignSq epsNullSq (vecOfList d2 z2) =
        FirewallDecision.PassQuantized (vecOfList k code) := by
    rw [← fastEvaluateFirewall_eq qCols h s q tau epsAlignSq epsNullSq z2 hqLen hqD2 hh hz2,
        hEval]
    rfl
  exact evaluateFirewall_sound
    (matOfCols d1 k pCols) (matOfCols d2 k qCols) (vecOfList k h)
    s q tau epsAlignSq epsNullSq
    (vecOfList d1 z1) (vecOfList d2 z2) (vecOfList k code)
    hCanon hAlign

/-- List-only corollary of `fastEvaluateFirewall_sound` whose hypotheses are the boolean
    `fastFirewallDecisionEqBool` and a bound on `fastAlignmentResidualSq`, so that a closed
    instance can be checked by `decide`. -/
theorem fastEvaluateFirewall_fast_sound {d1 d2 k : Nat}
    (pCols qCols : List (List Int)) (h : List Int)
    (s q tau epsAlignSq epsNullSq : Int)
    (z1 z2 code : List Int)
    (hpLen : pCols.length = k) (hpD1 : ∀ col ∈ pCols, col.length = d1)
    (hqLen : qCols.length = k) (hqD2 : ∀ col ∈ qCols, col.length = d2)
    (hh : h.length = k) (hz1 : z1.length = d1) (hz2 : z2.length = d2)
    (hEvalBool :
      fastFirewallDecisionEqBool
        (fastEvaluateFirewall qCols h s q tau epsAlignSq epsNullSq z2)
        (FastFirewallDecision.PassQuantized code) = true)
    (hFastAlign : fastAlignmentResidualSq pCols qCols z1 z2 ≤ epsAlignSq) :
    NullResidualSq s (matOfCols d2 k qCols) (vecOfList d2 z2) ≤ epsNullSq ∧
      tau ≤ dot (vecOfList k h) (matVec (transpose (matOfCols d1 k pCols)) (vecOfList d1 z1)) := by
  have hEval := (fastFirewallDecisionEqBool_eq_true_iff _ _).mp hEvalBool
  rw [fastAlignmentResidualSq_eq pCols qCols z1 z2 hpLen hpD1 hqLen hqD2 hz1 hz2] at hFastAlign
  exact fastEvaluateFirewall_sound
    pCols qCols h s q tau epsAlignSq epsNullSq z1 z2 code
    hqLen hqD2 hh hz2 hEval hFastAlign

/-! ## Closed Zero-Axiom (`[]`) Reflection Example -/

def feWitnessPCols : List (List Int) :=
  [[1, 0, 0], [0, 1, 0]]

def feWitnessQCols : List (List Int) :=
  [[1, 0, 0, 0], [0, 1, 0, 0]]

def feWitnessWRows : List (List Int) :=
  [[10, 0], [0, 1]]

def feWitnessH : List Int := [1, 0]
def feWitnessG : List Int := [1, 0]
def feWitnessZ1 : List Int := [12, 0, 5]
def feWitnessZ2Clean : List Int := [13, 10, 1, -1]
def feWitnessZ2Abstain : List Int := [8, 10, 0, 0]
def feWitnessZ2Reject : List Int := [13, 10, 4, -4]

/-- Closed zero-axiom (`[]`) `decide` example: with residual `Δu = (-1, -10)` the isotropic
    `fastSinglePassHalfspaceCert` returns `false` and `fastMahalanobisHalfspaceCert` returns
    `true`, and three inputs produce the three `fastEvaluateFirewall` outcomes (`PassQuantized`,
    `AbstainMargin`, `RejectNullAnomaly`). -/
theorem fast_eval_reflection_witness :
    fastAlignmentResidualSq feWitnessPCols feWitnessQCols feWitnessZ1 feWitnessZ2Clean = 101 ∧
    fastWhitenedResidualSq feWitnessWRows feWitnessPCols feWitnessQCols feWitnessZ1 feWitnessZ2Clean = 200 ∧
    fastSinglePassHalfspaceCert feWitnessQCols feWitnessH 10 101 feWitnessZ2Clean = false ∧
    fastMahalanobisHalfspaceCert
      feWitnessQCols feWitnessWRows feWitnessH feWitnessG 10 10 200 101 feWitnessZ2Clean = true ∧
    fastFirewallDecisionEqBool
      (fastEvaluateFirewall feWitnessQCols feWitnessH 1 2 6 4 10 feWitnessZ2Clean)
      (FastFirewallDecision.PassQuantized [6, 5]) = true ∧
    fastFirewallDecisionEqBool
      (fastEvaluateFirewall feWitnessQCols feWitnessH 1 2 6 4 10 feWitnessZ2Abstain)
      FastFirewallDecision.AbstainMargin = true ∧
    fastFirewallDecisionEqBool
      (fastEvaluateFirewall feWitnessQCols feWitnessH 1 2 6 4 10 feWitnessZ2Reject)
      FastFirewallDecision.RejectNullAnomaly = true := by
  decide

end Platonic.FastEval

namespace Platonic
export Platonic.FastEval
  (listGetInt listGetRow vecOfList matOfRows matOfCols
   fastLen16384 fastLen16384_eq_length fastAllRowsLen16384 fastAllRowsLen16384_eq_true_iff
   listDot listNormSq listL1Norm listSub listScale
   colMatTransposeVec rowMatVec
   fastDualDecompResidual fastResidualVec
   fastAlignmentResidualSq fastAlignmentResidualSq_eq_AlignmentResidualSq
   fastWhitenedResidualSq fastWhitenedResidualSq_eq_WhitenedResidualSq
   fastNullResidualSq
   fastTwoTermSqrtFreeCert fastSinglePassHalfspaceCert fastMahalanobisHalfspaceCert
   listQuantize FastFirewallDecision listEqBool fastFirewallDecisionEqBool
   fastEvaluateFirewall firewallDecisionOfFast)
end Platonic
