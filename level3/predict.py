"""Blocked empirical transfer. Distinct from physical replay."""
from fields import *
def ridge(x,tr,te):
    z=x-x[tr].mean(0)
    sig=x[tr].std(0)
    z/=np.where(sig>1e-10,sig,1.)
    return z[te]@np.linalg.solve(z[tr].T@z[tr]+np.eye(z.shape[1])*(.05*len(tr)),z[tr].T)
def local(m,grad,w):
    # Linearized fractional intensity change = -gradient of reference / reference dot displacement.
    # Weighted LS with an intercept. The displacement coefficients are in grid pitches.
    if w.sum()<1e-9:return np.zeros((len(m),4))
    h=np.column_stack([-grad,np.ones(len(w))])
    v=h.T*w
    return m@np.linalg.solve(v@h+np.diag([.001,.001,.001,1e-9])*w.sum(),v).T
def project(b,u):
    return b-(b@u)@u.T
def basis(z,u):
    v=project(z.T,u).T
    L,s,_=np.linalg.svd(v,full_matrices=False)
    return L[:,s>1e-9]
def trial(k):
    start=now()
    sel,mask,idx,o,e,phys,mo,*_=inputs(k)
    ref,mag,_=template(k)
    grad=np.stack(np.gradient(mag),axis=-1)[Z]
    dst=D/(k+"_front.npz")
    require(sha(dst)==read("front_"+k)["sha"],"binding")
    with np.load(dst) as z:
        require(np.array_equal(idx,z['idx']),"time")
        intensity=z['intensity'];phase=z['phase']
    ms={key:v for key,v,_ in maps(k,mask)}
    y=o['target']
    splits=list(g.folds(idx))
    pred={};fine={};pos=0;trace=[];baseline=np.zeros(4)
    for j,(maskj,u,v,left,right) in enumerate(sel):
        w=left|right;L=left[w];R=right[w]
        stop=pos+w.sum()
        m=intensity[:,pos:stop].astype(float)
        h=np.sin(phase[:,pos:stop].astype(float))
        pos=stop
        gradj=grad[j,maskj][w]/mag[Z[j],maskj][w,None]
        plane=np.linalg.qr(np.column_stack([np.ones(w.sum()),u[w],v[w]]))[0]
        h=project(h,plane)
        denom=[]
        for i,(tr,te) in enumerate(splits):
            loss=float(np.square(h[te]-h[tr].mean(0)).sum())
            baseline[i]+=loss;denom.append(loss)
        def loc(weights):
            return np.column_stack([local(m[:,z],gradj[z],weights[z]) for z in [L,R]])
        def fit(n,x):
            if n not in pred:pred[n]=np.full_like(y,np.nan)
            for tr,te in splits:
                pred[n][te,j]=y[tr,j].mean() if x is None else y[tr,j].mean()+ridge(x,tr,te)@(y[tr,j]-y[tr,j].mean())
        lp=loc(np.ones(len(L)))
        base=np.column_stack([mo[:,j],phys[:,j]])
        fit("mean",None);fit("combined",base);fit("motion",mo[:,j]);fit("peripheral",phys[:,j])
        fit("local",np.column_stack([base,lp]))
        for name,(F,A,B) in ms.items():
            f,a,b=[r[j,maskj][w] for r in (F,A,B)]
            tissue=loc(1-f)
            fluid=loc(f)[:,[3,7]]
            x=np.column_stack([base,tissue,fluid])
            fit(name,x)
            if name==k:
                fit("without_fluid",np.column_stack([base,tissue]))
                fit("without_local",np.column_stack([base,fluid]))
                fit("relative_only",np.column_stack([base,tissue,fluid-tissue[:,[3,7]]]))
            # Same spatial target across candidates. Predict projected component only,
            # all other modes receive training means. Total squared change follows by Pythagoras.
            candidates={"velocity":np.column_stack([(1-f)*a,f*b]),
                        "contrast":np.column_stack([f,f*(R.astype(float)-L.astype(float))])}
            for lab,z in candidates.items():
                q=basis(z,plane)
                coeff=h@q
                if lab not in fine:fine[lab]={}
                if name not in fine[lab]:fine[lab][name]=dict(delta=np.zeros(4),capacity=np.zeros(4),ranks=[])
                r=fine[lab][name]
                r["ranks"].append(q.shape[1])
                for i,(tr,te) in enumerate(splits):
                    t=coeff-coeff[tr].mean(0)
                    guess=ridge(x,tr,te)@t[tr]
                    change=float((t[te]**2).sum()-((t[te]-guess)**2).sum())
                    r["delta"][i]+=change
                    r["capacity"][i]+=float((t[te]**2).sum())
                    if j==0 and i==0:
                        rb=h[te]-h[tr].mean(0)
                        require(np.isclose((rb**2).sum()-((rb-guess@q.T)**2).sum(),change,atol=1e-8),"projected SSE")
        trace.append(dict(slice=int(Z[j]),count=int(w.sum()),baseline=denom))
    require(pos==intensity.shape[1],"last")
    def losses(p):
        require(np.isfinite(p).all(),"prediction")
        return np.array([np.square(y[te]-p[te]).sum() for tr,te in splits])
    denom=losses(pred["mean"])
    out={}
    for name,p in pred.items():
        a=losses(p)
        out[name]=dict(skill=float(1-a.sum()/denom.sum()),loss=a.tolist(),by_fold=(1-a/denom).tolist(),
            beta=g.beta(e,p),residual=g.beta(e,y-p))
    for lab,rows in fine.items():
        for name,r in rows.items():
            r.update(skill=float(r["delta"].sum()/baseline.sum()),max_share=float(r["capacity"].sum()/baseline.sum()),
                by_fold=(r["delta"]/baseline).tolist(),delta=r["delta"].tolist(),capacity=r["capacity"].tolist())
    cache=D/(k+"_blocked3.npz")
    np.savez(cache,**pred)
    save("fit_"+k,dict(run=k,start=start,end=now(),source=sha(dst),code=sha(Path(__file__)),cache=sha(cache),
        splits=[dict(first=int(idx[te[0]]),last=int(idx[te[-1]]),train=len(tr),test=len(te),
         min_gap=int(abs(idx[te,None]-idx[tr]).min())) for tr,te in splits],coarse=out,detail=fine,detail_baseline=baseline.tolist(),
        slices=trace,remaining=fit_eeg(k,idx,e,y-pred[k]),forecast=fit_eeg(k,idx,e,pred[k])))
    print(k,[round(out[t]['skill'],6) for t in ['motion','combined','local','without_fluid','without_local',k]],
        [round(r[k]['skill']*1e6,4) for r in fine.values()],flush=True)
if __name__=="__main__":
    for k in sys.argv[1:] or KEYS:trial(k)
