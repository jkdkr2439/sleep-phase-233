"""One correspondence, two directions. Descriptive only. Recompute all assignment rows from raw table."""
from judge5 import *
def run():
    q=read("verdict")["results"]
    orders=list(permutations(range(len(persons))))
    rows=[dict(order="".join(persons[j] for j in p)) for p in orders]
    summary={}
    for mode in MODES:
        forward=np.array(q["1to2_"+mode]["matrix"])
        reverse=np.array(q["2to1_"+mode]["matrix"])
        # p(target in session 2) = source in session 1. Reverse uses inverse.
        x=(forward+reverse.T)/2
        stats,scores=stats5(x,persons)
        for row,p,v in zip(rows,orders,scores):
            u=forward[np.arange(len(p)),p].mean()
            w=reverse[np.arange(len(p)),np.argsort(p)].mean()
            require(abs(v-(u+w)/2)<1e-12,"inverse permutation")
            row[mode]=v
        ix=int(np.argmax(scores[1:]))+1
        summary[mode]=dict(**stats,best_other=rows[ix]["order"],gap_to_best_other=float(scores[0]-scores[ix]))
    table("joint_assignments",rows)
    save("joint",dict(utc=time4(),code=sha4(__file__),results=summary))
if __name__=="__main__":run()
