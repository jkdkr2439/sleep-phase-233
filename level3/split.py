"""Disjoint spatial sectors, reverse roles. Prespecified diagnostic in CONTROLS."""
from fields import *
from level3.predict import local,ridge
def calc(k):
    start=now()
    sel,mask,idx,o,e,phys,mo,*_=inputs(k)
    _,mag,_=template(k)
    grad=np.stack(np.gradient(mag),axis=-1)[Z]
    dest=D/(k+"_front.npz")
    require(sha(dest)==read("front_"+k)["sha"],"cache")
    with np.load(dest) as z:
        intensity=z['intensity'];phase=z['phase']
    fs={name:val[0] for name,val,_ in maps(k,mask) if name in KEYS}
    splits=list(g.folds(idx))
    losses={};pos=0;controls=[];min_n=10**9;gapcheck=0
    for j,(maskj,u,v,left,right) in enumerate(sel):
        w=left|right
        l=left[w];r=right[w]
        stop=pos+w.sum()
        m=intensity[:,pos:stop].astype(float)
        z=np.exp(1j*phase[:,pos:stop].astype(float));pos=stop
        gradj=grad[j,maskj][w]/mag[Z[j],maskj][w,None]
        y,x=np.where(maskj)
        # 4 x 4 voxel (10 mm) tiles in acquisition space
        which=((y[w]//4+x[w]//4)%2)
        for side in range(2):
            src=(which==side)
            min_n=min(min_n,int((src&l).sum()),int((src&r).sum()))
            require(min_n>=10,"support")
            target=pair(z,~src&l,~src&r)
            def loc(f):
                return np.column_stack([local(m[:,b],gradj[b],f[b]) for b in (src&l,src&r)])
            base=np.column_stack([mo[:,j],phys[:,j]])
            X=dict(mean=None,combined=base,local=np.column_stack([base,loc(np.ones(len(l)))]))
            for key,F in fs.items():
                f=F[j,maskj][w]
                tissue=loc(1-f)
                fluid=loc(f)[:,[3,7]]
                X[key]=np.column_stack([base,tissue,fluid])
                if key==k:
                    X["shift"]=np.column_stack([base,np.roll(np.column_stack([tissue,fluid]),10,axis=0)])
                    X["no_fluid"]=np.column_stack([base,tissue])
                    X["no_local"]=np.column_stack([base,fluid])
            for name,q in X.items():
                if name not in losses:losses[name]=np.zeros((2,4))
                for i,(tr,te) in enumerate(splits):
                    def pred(y):
                        b=y[tr].mean()
                        return b if q is None else b+ridge(q,tr,te)@(y[tr]-b)
                    p=pred(target)
                    if name==k:
                        altered=target.copy();altered[te]+=1000
                        gapcheck=max(gapcheck,float(np.max(abs(p-pred(altered)))))
                    losses[name][side,i]+=float(((target[te]-p)**2).sum())
    require(gapcheck==0,"held-target dependency")
    den=losses["mean"]
    out={name:dict(skill=float(1-a.sum()/den.sum()),side=(1-a.sum(1)/den.sum(1)).tolist(),
         by_fold=(1-a.sum(0)/den.sum(0)).tolist(),loss=a.tolist()) for name,a in losses.items()}
    save("split_"+k,dict(start=start,end=now(),run=k,scores=out,minimum_per_side=min_n,code=sha(Path(__file__)),
       prediction_delta_under_held_response_change=gapcheck))
    print(k,[round(out[t]["skill"],6) for t in ["combined","local","shift","no_fluid","no_local",k]],flush=True)
if __name__=="__main__":
    for k in sys.argv[1:] or KEYS:calc(k)
