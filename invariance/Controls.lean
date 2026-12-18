import Std

/- Finite algebraic control. Integers are degrees, exposure has mean 0 and sum of squares 8.
   Eight independent windows, one stratum, equal magnitudes. No human measurements. -/
namespace Control
def x : List Int := [-1,-1,1,1,-1,-1,1,1]
def change : List Int := [-3,3,-3,3,3,-3,3,-3]
def start := x.map (fun t => if t < 0 then (178:Int) else 172)
def wrap (a : Int) := (a + 180) % 360 - 180
def diff (f : Int → Int) := List.zipWith (fun a d => f (a+d) - f a) start change
def dot (a b : List Int) := (List.zipWith (· * ·) a b).sum
def swapped := x.drop 7 ++ x.take 7
def changes (g : Int) := ((x.zip change).filter (fun p => p.1 == g)).map Prod.snd

theorem control :
    x.sum = 0 ∧ dot x x = 8 ∧ swapped.sum = 0 ∧ dot swapped swapped = 8 ∧
    changes (-1) = changes 1 ∧ dot x change = 0 ∧
    dot x (diff wrap) = 8 * 90 ∧ dot swapped (diff wrap) = 0 ∧
    dot x (List.replicate 8 1) = 0 ∧
    (diff wrap).map wrap = change ∧ diff (fun a => a % 360) = change := by decide
#print axioms Control.control
end Control
