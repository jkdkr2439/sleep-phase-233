import Std

/- Order of the four distinct rows: (-,-), (-,+), (+,-), (+,+)
   where the second sign is that of the increment. Duplicate in reverse
   increment order in each group. Every row then has both donor signs.
   Units: 1/m degrees. Longitudes are stored relative to +180 degrees. -/
namespace Family
def repr (m u : Int) : Int :=
  180*m + u - (if 0 ≤ u then 360*m else 0)

def original (a b c d : Int) := 2*(-a-b+c+d)
def donor (a b c d : Int) := a-b-c+d+b-a-d+c
def contrast (f : Int → Int → Int → Int → Int) (g : Int → Int) :=
  f (g (-11)) (g 1) (g (-5)) (g (-5))

theorem equalInputs :
    original (-8) (-2) (-2) (-8) = 0 ∧ original (-3) 3 (-3) 3 = 0 ∧
    (-8:Int)-3 = -11 ∧ (-2:Int)+3 = 1 ∧ (-2:Int)-3 = -5 ∧ (-8:Int)+3 = -5 := by decide

theorem matched (a b c d : Int) : donor a b c d = 0 := by unfold donor; omega

theorem levels (m : Int) (hm : 1 ≤ m) :
    0 < 180*m-11 ∧ 180*m+1 < 360*m ∧
    contrast original (fun u => 180*m + u) = 0 ∧
    original (repr m (-8)) (repr m (-2)) (repr m (-2)) (repr m (-8)) = 0 ∧
    contrast original (repr m) = 8*(90*m) ∧
    contrast donor (repr m) = 0 ∧ original 1 1 1 1 = 0 := by
  simp [contrast,original,donor,repr]
  <;> omega
#print axioms Family.levels
end Family
