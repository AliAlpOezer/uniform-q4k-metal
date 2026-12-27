import Std.Tactic.BVDecide

/-! The header check of `runtime/ops/UniformQ4K.hpp` accepts a Q4_K block exactly when its eight groups share one
scale code and one minimum code. -/

namespace UniformQ4K

/-- The three words of 6-bit codes in a Q4_K block, after `d` and `dmin`. -/
structure Header where
  scales : BitVec 32
  mins : BitVec 32
  upper : BitVec 32

/-- Scale code of group `g` in ggml's packing: groups 0 to 3 lie whole in the low six bits of a byte, groups 4 to 7 have
their two high bits above those and their four low bits in `upper`. -/
def Header.scale (h : Header) (g : Fin 8) : BitVec 32 :=
  if g.val < 4 then (h.scales >>> (8 * g.val)) &&& 63
  else ((h.scales >>> (8 * (g.val - 4) + 2)) &&& 48) ||| ((h.upper >>> (8 * (g.val - 4))) &&& 15)

/-- Minimum code of group `g`, packed alike, with its low bits in the upper half of each byte of `upper`. -/
def Header.low (h : Header) (g : Fin 8) : BitVec 32 :=
  if g.val < 4 then (h.mins >>> (8 * g.val)) &&& 63
  else ((h.mins >>> (8 * (g.val - 4) + 2)) &&& 48) ||| ((h.upper >>> (8 * (g.val - 4) + 4)) &&& 15)

/-- `oneScaleHeader` of the engine, word for word. -/
def Header.oneScale (h : Header) : Bool :=
  let s := h.scales &&& 63
  let m := h.mins &&& 63
  h.scales == (s ||| ((s >>> 4) <<< 6)) * 0x01010101#32 &&
  h.mins == (m ||| ((m >>> 4) <<< 6)) * 0x01010101#32 &&
  h.upper == ((s &&& 15) ||| ((m &&& 15) <<< 4)) * 0x01010101#32

theorem forall_groups {p : Fin 8 → Prop} :
    (∀ g, p g) ↔ p 0 ∧ p 1 ∧ p 2 ∧ p 3 ∧ p 4 ∧ p 5 ∧ p 6 ∧ p 7 := by
  constructor
  · intro h; exact ⟨h 0, h 1, h 2, h 3, h 4, h 5, h 6, h 7⟩
  · rintro ⟨h0, h1, h2, h3, h4, h5, h6, h7⟩ g
    match g with
    | 0 => exact h0 | 1 => exact h1 | 2 => exact h2 | 3 => exact h3
    | 4 => exact h4 | 5 => exact h5 | 6 => exact h6 | 7 => exact h7

theorem oneScale_iff (h : Header) :
    h.oneScale = true ↔ ∀ g, h.scale g = h.scale 0 ∧ h.low g = h.low 0 := by
  obtain ⟨s, m, u⟩ := h
  rw [forall_groups]
  simp [Header.oneScale, Header.scale, Header.low]
  bv_decide

end UniformQ4K
