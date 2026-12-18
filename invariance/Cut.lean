import Std

/- Discrete analogue on an n-tick circle. Integer weights permit exact signs.
   Raw phases are in [0,n), and the representative at c lies in [c,c+n). -/
namespace Phase

def liftAt (n c x : Nat) : Int :=
  (x : Int) + if x < c then (n : Int) else 0

def acc (f : Nat → Int) : Nat → Int
  | 0 => 0
  | k+1 => acc f k + f k

theorem one (n k x : Nat) :
    acc (fun c => liftAt n c x) k =
      (k : Int) * x + (n : Int) * ((k - (x+1) : Nat) : Int) := by
  induction k with
  | zero => simp [acc]
  | succ k ih =>
    rw [acc, ih]
    by_cases h : x < k
    · have e : k+1-(x+1) = (k-(x+1))+1 := by omega
      simp only [e, liftAt, if_pos h, Int.natCast_add, Int.natCast_one]
      grind
    · have h1 : k+1-(x+1) = 0 := by omega
      have h2 : k-(x+1) = 0 := by omega
      simp [liftAt, h, h1, h2, Int.add_mul]

theorem full (n x : Nat) (h : x < n) :
    acc (fun c => liftAt n c x) n = (n : Int) * ((n : Int)-1) := by
  rw [one, ← Int.mul_add]
  congr 1
  omega

structure Reading (n : Nat) where
  tick : Fin n
  weight : Int

def num {n : Nat} (rs : List (Reading n)) (c : Nat) : Int :=
  (rs.map (fun r => r.weight * liftAt n c r.tick.val)).sum

theorem linear (f g : Nat → Int) (w : Int) (k : Nat) :
    acc (fun c => w * f c + g c) k = w * acc f k + acc g k := by
  induction k with
  | zero => simp [acc]
  | succ k ih => simp only [acc, ih]; grind

theorem allWeights {n : Nat} (rs : List (Reading n)) :
    acc (num rs) n = (rs.map Reading.weight).sum * ((n : Int) * ((n : Int)-1)) := by
  induction rs with
  | nil =>
    have empty (k : Nat) : acc (num ([] : List (Reading n))) k = 0 := by
      induction k with
      | zero => rfl
      | succ k ih => rw [acc, ih]; simp [num]
    rw [empty]; simp
  | cons r rs ih =>
    have e : num (r::rs) = fun c => r.weight * liftAt n c r.tick.val + num rs c := by
      funext c; simp [num]
    rw [e, linear (fun c => liftAt n c r.tick.val) (num rs), full n _ r.tick.isLt, ih]
    simp [Int.add_mul]

theorem centered {n : Nat} (rs : List (Reading n)) (h : (rs.map Reading.weight).sum = 0) :
    acc (num rs) n = 0 := by rw [allWeights,h];simp

theorem nonnegSum (f : Nat → Int) (n : Nat) (h : ∀ c < n, 0 ≤ f c) :
    0 ≤ acc f n ∧ (acc f n = 0 → ∀ c < n, f c = 0) := by
  induction n with
  | zero => simp [acc]
  | succ n ih =>
    obtain ⟨a,b⟩ := ih (fun c hc => h c (by omega))
    have hn := h n (by omega)
    rw [acc]
    refine ⟨by omega, ?_⟩
    intro eq c hc
    by_cases e : c = n
    · subst c; omega
    · exact b (by omega) c (by omega)

theorem bothSigns {n : Nat} (rs : List (Reading n))
    (h : (rs.map Reading.weight).sum = 0) (live : ∃ i < n, num rs i ≠ 0) :
    (∃ c < n, num rs c < 0) ∧ (∃ c < n, 0 < num rs c) := by
  obtain ⟨i,hi,ne⟩ := live
  have z := centered rs h
  constructor
  · apply Classical.byContradiction
    intro no
    have pos : ∀ c < n, 0 ≤ num rs c := fun c hc => Int.le_of_not_gt (fun u => no ⟨c,hc,u⟩)
    exact ne ((nonnegSum _ n pos).2 z i hi)
  · apply Classical.byContradiction
    intro no
    have neg : ∀ c < n, 0 ≤ -num rs c := by
      intro c hc
      have p : ¬0 < num rs c := fun u => no ⟨c,hc,u⟩
      omega
    have flip (k : Nat) : acc (fun c => -num rs c) k = -acc (num rs) k := by
      induction k with
      | zero => simp [acc]
      | succ k ih => rw [acc,ih,acc];omega
    have eq := (nonnegSum (fun c => -num rs c) n neg).2 (by rw [flip,z];simp) i hi
    exact ne (by omega)

#print axioms Phase.bothSigns
end Phase
