"""Sensitivity to the number of unseen faces carrying return flux."""
from boundary6 import *
def returns(data,base,kind):
    stack={};loss=n=0.
    for j,item in enumerate(data):
        if item is None:continue
        p,q,X,f=item
        labels=2*(p>=base["cut_row"])+(q>=base["cut_col"]).astype(int)
        t=f-X@np.linalg.lstsq(X,f,rcond=None)[0]
        H=np.stack([labels==i for i in np.unique(labels)]).astype(float)
        H/=np.linalg.norm(H,axis=1)[:,None]
        # Unweighted plane coordinates. Minimize post-observation residual via normal constraints.
        c=np.linalg.lstsq(H@X,-H@t,rcond=1e-11)[0]
        loss+=float(np.linalg.norm(H@(t+X@c))**2)
        n+=float(t@t)
        for i in np.unique(labels):
            ix=labels==i
            stack.setdefault(int(i),[]).append((j,p[ix],q[ix],t[ix]))
    old_error=float(np.sqrt(loss/n))
    require(abs(old_error-base["seen_rel"])<1e-9,"independent C98")
    count=fail=0;err=cost=unseen=peak=extra=0.;small=np.inf
    for series in stack.values():
        row,col=[np.concatenate([s[j] for s in series]) for j in (1,2)]
        z=np.zeros((len(data),int(np.ptp(row))+1,int(np.ptp(col))+1))
        for j,p,q,v in series:
            h=z[j];used=np.zeros_like(h,bool)
            used[p-row.min(),q-col.min()]=True
            h[p-row.min(),q-col.min()]=v
            free=np.flatnonzero(~used);small=min(small,len(free))
            flux=v.sum()
            if not len(free) and abs(flux)>1e-10:fail+=1;continue
            if not len(free):continue
            if kind=="one":free=free[:1]
            h.flat[free]=-flux/len(free)
            count+=len(free)
            unseen+=float(np.sum(h[~used]**2))
            peak=max(peak,float(max(abs(v))))
            extra=max(extra,float(max(abs(h[~used]))))
            np.testing.assert_allclose(h[p-row.min(),q-col.min()],v,rtol=0,atol=0)
        if not fail:
            c,d,_=solve(z);err=max(err,d);cost+=c
    out=dict(person=base["person"],returns=kind,blocked=fail,min_spare=int(small),old_error=old_error)
    if not fail:out.update(free_used=count,unseen_norm_ratio=float(np.sqrt(unseen/n)),unseen_peak_ratio=extra/peak,
                           transverse_over_observed=float(np.sqrt(cost/n)),div_over_peak=err/peak)
    return out
def run():
    start=stamp();bank={k:m.refdata(k) for k in m.keys}
    rows=[]
    for old in read("boundary")["rows"]:
        if old["mode"]!="four":continue
        d=support(old["person"],bank)
        for k in ("one","all"):
            row=returns(d,old,k);rows.append(row);print(row)
    save("return",dict(start=start,end=stamp(),code=sha(__file__),base=sha(P/"boundary.json"),rows=rows))
    if all(not r["blocked"] for r in rows):table("return",rows)
if __name__=="__main__":run()
