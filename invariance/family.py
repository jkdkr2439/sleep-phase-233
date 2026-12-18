"""Exact integer check of the strengthened LEVEL example. No scans involved."""
from measure import write,read,require
from fractions import Fraction
from collections import Counter
from itertools import permutations
def main():
    toy=read("engine.json")["control"]
    x=toy["x"]
    donor=[x[i] for i in toy["donor_index"]]
    d=toy["delta_deg"]
    b=[-8,-2,-2,-8,-2,-8,-8,-2]
    def num(a,y):return sum(u*v for u,v in zip(a,y))
    require(sum(x)==sum(donor)==0 and num(x,x)==num(donor,donor)==8,"center")
    for vector in [d,b]:
        require(sorted(v for u,v in zip(x,vector) if u==-1)==sorted(v for u,v in zip(x,vector) if u==1),"marginals")
    examples=[]
    for m in (1,10,1000,10**9,10**20):
        s=[180*m+u for u in b]
        t=[u+v for u,v in zip(s,d)]
        w=[(u+180*m)%(360*m)-180*m for u in t]
        require(num(x,s)==num(x,t)==num(x,d)==num(donor,w)==0 and num(x,w)==720*m,"level")
        examples.append(dict(ticks_per_degree=m,start=s,end=t,reported=w,
            true_slope_deg=0,linear_slope_deg=90,donor_slope_deg=0,
            max_change_deg=str(Fraction(3,m)),magnitude_slope=0))
    h=Counter()
    for p in permutations(range(8)):
        if all(i!=j for i,j in enumerate(p)):h[str(Fraction(num([x[i] for i in p],examples[0]["reported"]),8))]+=1
    write("family.json",dict(scope="Mathematical examples. Exact arithmetic, no hardware resolution claim.",
          x=x,donor=donor,delta_ticks=d,examples=examples,level_derangements_at_m1=dict(h)))
    print(sum(h.values()),h["0"],"exact zero swaps for LEVEL at m=1")
if __name__=="__main__":main()
