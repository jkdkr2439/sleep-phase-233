"""Collapse to the earlier C57 frame. Same raw support, six old subjects, uniform estimator."""
import mom4 as q
import judge
def main():
    original=q.keys
    base=q.allmaps
    q.keys=[k+"0" for k in q.K]
    def refs(k):
        h,m,H=q.refdata(k)
        z=q.readref(k)['second']
        m &= q.nd.binary_erosion(abs(z)>.35*q.np.percentile(abs(z[q.Z]),95))
        return h,m,q.np.eye(4)
    bank={k:refs(k) for k in q.keys}
    actual={}
    def compare(name,row):
        k=row["run"][0]
        old=q.json.loads((q.Path("level3/evidence")/("shared_"+k+".json")).read_text())
        err=[]
        for j,src in enumerate(q.K):
            for level,key in [("level","0_uniform_"),("diff","0_uniform_diff_")]:
                s=judge.score(q.np.array(row['stats'][level])[:,j],"blocked")
                err.append(abs(s-old["scores"][key+src]["skill"]))
        actual[k]=dict(cells=old["n"],max_error=max(err),scores=len(err))
        q.require(row["usable_cells"]==old["n"] and max(err)<1e-6,"C57 audit")
    save=q.save4
    try:
        q.save4=compare
        for k in q.keys:q.work(k,bank)
    finally:
        q.save4=save;q.keys=original
    save('audit57',dict(utc=q.time4(),code=q.sha4(__file__),rows=actual))
if __name__=="__main__":main()
