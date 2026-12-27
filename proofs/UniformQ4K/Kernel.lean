import UniformQ4K.Header

/-! For blocks the check accepts, taking the scale and the minimum once per 256 weights gives the value that Q4_K defines.
This is exact arithmetic, in any commutative ring: rounding is measured in `tests/kernel_test.mm`, not proved. -/

namespace UniformQ4K
open Lean.Grind

variable {R : Type} [CommRing R]
attribute [local instance] Semiring.natCast

/-- `f 0 + ... + f (n - 1)` -/
def sum (n : Nat) (f : Nat → R) : R :=
  match n with
  | 0 => 0
  | n + 1 => sum n f + f n

theorem sum_congr {n : Nat} {f g : Nat → R} (h : ∀ i, i < n → f i = g i) : sum n f = sum n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sum]; rw [ih fun i hi => h i (by omega), h n (by omega)]

theorem sum_linear (n : Nat) (a b : R) (f g : Nat → R) :
    sum n (fun i => a * f i - b * g i) = a * sum n f - b * sum n g := by
  induction n with
  | zero => simp only [sum]; grind
  | succ n ih => simp only [sum]; rw [ih]; grind

/-- A Q4_K block: its header, `d` and `dmin`, and the 4-bit code of element `i` of group `g`. `R` holds all numbers. -/
structure Block (R : Type) where
  header : Header
  d : R
  dmin : R
  code : Nat → Nat → R

/-- The value of a 6-bit code. -/
def val (b : BitVec 32) : R := Nat.cast b.toNat

def group (g : Nat) : Fin 8 := ⟨g % 8, Nat.mod_lt _ (by decide)⟩

/-- Weight `i` of group `g` as the format defines it: scale times code, minus minimum. -/
def Block.weight (b : Block R) (g i : Nat) : R :=
  b.d * val (b.header.scale (group g)) * b.code g i - b.dmin * val (b.header.low (group g))

/-- One block's part of a row times `x`, by definition. -/
def Block.exact (b : Block R) (x : Nat → Nat → R) : R :=
  sum 8 fun g => sum 32 fun i => b.weight g i * x g i

/-- The same part as the uniform kernel computes it: all products first, group 0's scale and minimum once. -/
def Block.uniform (b : Block R) (x : Nat → Nat → R) : R :=
  (b.d * val (b.header.scale 0)) * (sum 8 fun g => sum 32 fun i => b.code g i * x g i)
    - (b.dmin * val (b.header.low 0)) * (sum 8 fun g => sum 32 fun i => x g i)

theorem Block.uniform_eq_exact (b : Block R) (h : b.header.oneScale = true) (x : Nat → Nat → R) :
    b.uniform x = b.exact x := by
  have same := (oneScale_iff b.header).mp h
  unfold Block.uniform Block.exact
  rw [← sum_linear]
  apply sum_congr
  intro g _
  rw [← sum_linear]
  apply sum_congr
  intro i _
  unfold Block.weight
  rw [(same (group g)).1, (same (group g)).2]
  grind

theorem sum_scale (n : Nat) (a : R) (f : Nat → R) : sum n (fun i => a * f i) = a * sum n f := by
  induction n with
  | zero => simp only [sum]; grind
  | succ n ih => simp only [sum]; rw [ih]; grind

/-- What `half_q4k.metal` computes: the inputs times `shrink`, so that they fit a half, the products' sum times `grow`, and
the sum of the inputs as they were. -/
def Block.halves (b : Block R) (shrink grow : R) (x : Nat → Nat → R) : R :=
  (b.d * val (b.header.scale 0)) * ((sum 8 fun g => sum 32 fun i => b.code g i * (shrink * x g i)) * grow)
    - (b.dmin * val (b.header.low 0)) * (sum 8 fun g => sum 32 fun i => x g i)

theorem Block.halves_eq_uniform (b : Block R) (shrink grow : R) (h : shrink * grow = 1) (x : Nat → Nat → R) :
    b.halves shrink grow x = b.uniform x := by
  have inner : (sum 8 fun g => sum 32 fun i => b.code g i * (shrink * x g i)) =
      shrink * (sum 8 fun g => sum 32 fun i => b.code g i * x g i) := by
    rw [← sum_scale]
    apply sum_congr
    intro g _
    rw [← sum_scale]
    apply sum_congr
    intro i _
    grind
  unfold Block.halves Block.uniform
  rw [inner]
  grind

/-- The same for a whole row of the kernel with halves, each block with a factor of its own. -/
theorem halves_row_eq (n : Nat) (blocks : Nat → Block R) (shrink grow : Nat → R) (x : Nat → Nat → Nat → R)
    (h : ∀ k, k < n → (blocks k).header.oneScale = true) (f : ∀ k, k < n → shrink k * grow k = 1) :
    sum n (fun k => (blocks k).halves (shrink k) (grow k) (x k)) = sum n (fun k => (blocks k).exact (x k)) :=
  sum_congr fun k hk => by rw [(blocks k).halves_eq_uniform _ _ (f k hk), (blocks k).uniform_eq_exact (h k hk)]

/-- A whole row of `n` blocks: if the check accepts every block, the kernel's sum is the row's exact product. -/
theorem row_eq (n : Nat) (blocks : Nat → Block R) (x : Nat → Nat → Nat → R)
    (h : ∀ k, k < n → (blocks k).header.oneScale = true) :
    sum n (fun k => (blocks k).uniform (x k)) = sum n (fun k => (blocks k).exact (x k)) :=
  sum_congr fun k hk => (blocks k).uniform_eq_exact (h k hk) (x k)

end UniformQ4K
