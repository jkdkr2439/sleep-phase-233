"""Cross-tile transport of static maps. No dynamic target in displacement estimates."""
from boundary import *
from level3.predict import local
def controls():
    out={}
    for k in KEYS:
        ref,_,_=template(k)
        m=np.stack([row[0] for row in masks(ref[Z])])
        q=nd.binary_erosion(m)
        out[k]=(measured_grad(ref[Z])*q[...,None],q)
    return out
def test(k,grads,gains=False):
    start=now();ref,mag,aff=template(k)
    sel,_,_=g.design(ref[Z]);grad=np.stack(np.gradient(mag),axis=-1)[Z]
    dst=D/(k+"_front.npz")
    require(sha(dst)==read("front_"+k)["sha"],"cache")
    with np.load(dst) as z:idx=z["idx"];ph=z["phase"];bright=z["intensity"]
    with np.load(D/(k+"_struct.npz")) as z:f=z["f"]
    shape=phasegrad(f);own=measured_grad(ref[Z])
    adj=np.flatnonzero(np.diff(idx)==1)
    ledger={};pos=0;count=0;motion=[];qc={name:0 for name in grads}
    stats={}
    for j,(m,x,y,l,r) in enumerate(sel):
        w=l|r;stop=pos+w.sum()
        sl=ph[:,pos:stop].astype(float);inten=bright[:,pos:stop].astype(float)
        pos=stop
        if j in (0,len(sel)-1):continue
        full=np.zeros_like(m);full[m]=w
        inside=full&(nd.distance_transform_edt(m)>3)
        keep=inside[full];count+=int(keep.sum())
        q=np.linalg.qr(np.column_stack([np.ones(keep.sum()),x[w][keep],y[w][keep]]))[0]
        a=g.center(irreducible(np.sin(sl[:,keep]),q))
        ad=g.center(a[adj+1]-a[adj])
        xx,yy=np.where(full)
        tile=(xx//4+yy//4)%2
        G=grad[j,full]/mag[Z[j],full,None]
        frac=f[j,full]
        maps={name:v[0][j,inside] for name,v in grads.items()}
        for name in grads:qc[name]+=int(grads[name][1][j,inside].sum())
        maps.update(fluid=shape[j,inside],tissue=own[j,inside],uniform=own[j,inside],
                    plus=own[j,inside]+shape[j,inside],minus=own[j,inside]-shape[j,inside])
        pred={name:np.zeros_like(a) for name in maps}
        for side in [l[w],r[w]]:
            for t in [0,1]:
                src=side&(tile==t);dest=(side&(tile!=t))[keep]
                require(src.sum()>=10,"support")
                # local() fits m=-grad*displacement. Static phase moves by -displacement dot grad.
                wt=-local(inten[:,src],G[src],1-frac[src])[:,:3]
                flat=-local(inten[:,src],G[src],np.ones(src.sum()))[:,:3]
                motion.append(np.linalg.norm(wt,axis=1))
                for name,val in maps.items():
                    pred[name][:,dest]=(flat if name=="uniform" else wt)@val[dest].T
        pred["shift"]=np.roll(pred["tissue"],10,0)
        clean={}
        for name,p in pred.items():
            b=g.center(irreducible(p,q));bd=g.center(b[adj+1]-b[adj])
            if gains:clean[name]=b
            tab=ledger.setdefault(name,np.zeros((2,3)))
            for i,(yy,pp) in enumerate([(a,b),(ad,bd)]):
                tab[i]+=[np.sum(yy*yy),np.sum(pp*pp),np.sum(yy*pp)]
        if gains:
            for i,(tr,te) in enumerate(g.folds(idx)):
                for name in [*clean,"joint"]:
                    vars=[a,clean["tissue"],clean["fluid"]] if name=="joint" else [a,clean[name]]
                    h=len(vars)
                    tab=stats.setdefault(name,np.zeros((4,2,h,h)))
                    for row,part in enumerate((tr,te)):
                        z=np.stack([(p[part]-p[tr].mean(0)).ravel() for p in vars])
                        tab[i,row]+=z@z.T
    previous=read("boundary_"+k)
    require(count==previous["cells"] and abs(ledger["tissue"][0,0]-previous["scores"][k]["level"]["target_energy"])<1e-8,"target")
    rows={name:dict(level=summary(v[0]),diff=summary(v[1])) for name,v in ledger.items()}
    if gains:
        require(rows==read("advect_"+k)["scores"],"old run")
        scores={}
        for name,v in stats.items():
            estimates=[];sse=[];nonneg=[];den=[]
            for train,held in v:
                coeff=np.linalg.solve(train[1:,1:],train[1:,0])
                estimates.append(coeff.tolist())
                def err(b):
                    w=np.r_[1.,-b]
                    return float(w@held@w)
                den.append(float(held[0,0]));sse.append(err(coeff))
                if name!="joint":nonneg.append(err(np.maximum(0,coeff)))
            scores[name]=dict(skill=1-sum(sse)/sum(den),constrained=1-sum(nonneg)/sum(den) if nonneg else None,
                gains=estimates,loss=sse,baseline=den,by_fold=(1-np.array(sse)/den).tolist(),gram=v.tolist())
        save("gain_"+k,dict(start=start,end=now(),scores=scores,run=k,code=sha(Path(__file__))))
        print(k,[round(scores[t]["skill"],6) for t in ("tissue","uniform","fluid","shift","joint")],flush=True)
        return
    save("advect_"+k,dict(start=start,end=now(),run=k,scores=rows,cells=count,
       support={t:n/count for t,n in qc.items()},apparent_displacement_vox_p50_p95_max=np.percentile(motion,[50,95,100]).tolist(),
       code=sha(Path(__file__))))
    print(k,[[round(float(rows[n][p]["skill"])*100,4) for n in ["uniform","tissue","fluid","shift"]] for p in ["level","diff"]],flush=True)
if __name__=="__main__":
    grads=controls()
    gains="--gain" in sys.argv
    for k in [a for a in sys.argv[1:] if a!="--gain"] or KEYS:test(k,grads,gains)
