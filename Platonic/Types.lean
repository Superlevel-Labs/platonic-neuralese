namespace Platonic
abbrev Vec (d : Nat) := Fin d → Int
abbrev Mat (m n : Nat) := Fin m → Fin n → Int

def zeroVec (d : Nat) : Vec d := fun _ => 0
def onesVec (d : Nat) : Vec d := fun _ => 1
def vecAdd {d : Nat} (u v : Vec d) : Vec d := fun i => u i + v i
def vecSub {d : Nat} (u v : Vec d) : Vec d := fun i => u i - v i
def vecScale {d : Nat} (c : Int) (u : Vec d) : Vec d := fun i => c * u i
def finSum : (d : Nat) → (Fin d → Int) → Int
  | 0, _ => 0
  | d + 1, f => f ⟨0, Nat.zero_lt_succ d⟩ + finSum d (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
def dot {d : Nat} (u v : Vec d) : Int := finSum d (fun i => u i * v i)
def normSq {d : Nat} (u : Vec d) : Int := dot u u
def transpose {m n : Nat} (A : Mat m n) : Mat n m := fun i j => A j i
def matVec {m n : Nat} (A : Mat m n) (x : Vec n) : Vec m := fun i => dot (A i) x
def matMul {m k n : Nat} (A : Mat m k) (B : Mat k n) : Mat m n :=
  fun i j => finSum k (fun r => A i r * B r j)
def matSub {m n : Nat} (A B : Mat m n) : Mat m n := fun i j => A i j - B i j
def matScale {m n : Nat} (c : Int) (A : Mat m n) : Mat m n := fun i j => c * A i j
def eye (d : Nat) : Mat d d := fun i j => if i.val == j.val then 1 else 0
end Platonic
