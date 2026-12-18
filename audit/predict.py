"""Blocked within-acquisition prediction of changes. Explicit temporal gap, no RNG."""
from identity import *
from extract import Z
import numpy as np
def folds(indices):
    for ix in np.array_split(np.arange(len(indices)),4):
        train=np.flatnonzero((indices<indices[ix[0]]-10)|(indices>indices[ix[-1]]+10))
        require(len(train)>30 and np.min(abs(indices[train,None]-indices[ix]))>10,"bad split")
        yield train,ix
def delta(a,i):
    return a[i]-a[i-1]
def evaluate(terms,y,indices):
    # Stack independent fits over slices. Use fold training statistics only.
    n,s,_=y.shape
    a=np.concatenate(terms,axis=2)
    losses=[]
    null=[]
    for tr,te in folds(indices):
        z=(a-a[tr].mean(0))/a[tr].std(0)
        yy=(y-y[tr].mean(0))/y[tr].std(0)
        require(np.isfinite(z).all() and np.isfinite(yy).all(),"invalid scaling")
        pred=np.empty_like(yy[te])
        for j in range(s):
            w,_,rank,_=np.linalg.lstsq(z[tr,j],yy[tr,j],rcond=None)
            require(rank==z.shape[-1],"collinearity")
            pred[:,j]=z[te,j]@w
        losses.append(np.sum((yy[te]-pred)**2,axis=(0,1)))
        null.append(np.sum(yy[te]**2,axis=(0,1)))
    score=1-np.sum(losses,axis=0)/np.sum(null,axis=0)
    return dict(skill=score.tolist(),by_fold=(1-np.array(losses)/np.array(null)).tolist())
def compute(k):
    with np.load(DATA/f"{k}.npz") as file:d=dict(file)
    with np.load(DATA/f"{k}_sensors.npz") as file:u=dict(file)
    q=d["lab"]>0
    i=np.flatnonzero(q[1:]&q[:-1])+1
    y=delta(d["roi"][:,:,:3],i)
    xe=delta(u["eeg"],i)[:,:,None]
    xp,xr=[u[ch] for ch in ["PULSEOX","RESPBELLOWS"]]
    def phys(shift):
        return [delta(np.roll(v,shift//3,axis=0),i) for v in (xp,xr)]
    fit=lambda terms:evaluate(terms,y,i)
    x=phys(0)
    models=dict(eeg=fit([xe]),pulse=fit(x[:1]),bellows=fit(x[1:]),phys=fit(x),joint=fit(x+[xe]))
    for seconds in (-30,-15,15,30):models["shift_"+str(seconds)]=fit(phys(seconds))
    out=dict(adjacent_pairs=len(i),splits=[dict(train=len(t),test=len(v),first_test=int(i[v[0]]),last_test=int(i[v[-1]])) for t,v in folds(i)],
             order=["phase","plane_removed","magnitude"],models=models,
             adding_eeg=(np.array(models["joint"]["skill"])-models["phys"]["skill"]).tolist())
    print(k,len(i))
    for name,m in models.items():print(name,np.round(m["skill"],5))
    return out
if __name__=="__main__":
    save("predict.json",{k:compute(k) for k in RUN})
