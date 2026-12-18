"""C71 exploratory diagnostics. Rebuild the original native fit before attribution."""
from mom4 import *
import judge as judge
LAGS=(1,2,5,10,20,40)
WINDOWS=(10,20,40,80)
def chunks(idx,n):
    cuts=np.r_[0,1+np.flatnonzero(np.diff(idx)!=1),len(idx)]
    return np.concatenate([np.arange(a,b,n) for a,b in zip(cuts,cuts[1:])])
def triple(y,p):
    return np.array([np.sum(y*y),np.sum(p*p),np.sum(y*p)])
def centered(y,p):
    return triple(y-y.mean(0),p-p.mean(0))
def parts(y,p,s):
    n=np.diff(np.r_[s,len(y)])
    b=np.add.reduceat(y,s,axis=0)/n[:,None]
    c=np.add.reduceat(p,s,axis=0)/n[:,None]
    w=triple(y-np.repeat(b,n,axis=0),p-np.repeat(c,n,axis=0))
    f=np.sqrt(n[:,None])
    e=triple((b-y.mean(0))*f,(c-p.mean(0))*f)
    np.testing.assert_allclose(w+e,centered(y,p),rtol=1e-9,atol=1e-9)
    return w,e
def rawphase(k,b,m):
    if k[-1]=="0":
        with np.load(Path("data")/(k[0]+"_front.npz")) as z:
            return z["phase"].astype(float)+np.angle(b["ref"][Z][m].astype(complex)*b["second"][Z][m].conj())
    with np.load(D/(k+"_observations.npz")) as z:
        return z["phase"].astype(float)-np.angle(b["second"][Z][m].astype(complex))
def split(idx):
    test=np.arange(len(idx)//2,len(idx))
    train=np.flatnonzero(idx<idx[test[0]]-10)
    train=train[train>=10]
    require(len(train)>10 and idx[test[0]]-idx[train[-1]]>10,"gap")
    return train,test
def run(k,bank):
    b=readref(k)
    sel,m,idx,bright,y=observation(k,b)
    ph=rawphase(k,b,m)
    np.testing.assert_allclose(np.sin(ph),y,atol=1e-12)
    change=np.angle(b["second"][Z][m].astype(complex)*b["first"][Z][m].conj())
    grad=np.stack(np.gradient(b['mag']),axis=-1)[Z]
    loc=np.stack(np.where(m));loc[0]+=Z[0]
    maps,common,_=allmaps(k,bank,loc)
    donor=k[0]+str(1-int(k[-1]))
    tr,te=split(idx)
    pairs={t:np.flatnonzero(idx[t:]-idx[:-t]==t) for t in LAGS}
    starts={t:chunks(idx,t) for t in WINDOWS}
    counts={};vals={};pos=0;chron=np.zeros((2,2,3))
    def add(which,t,n,z):
        name=(which,t)
        counts[name]=n
        vals[name]=vals.get(name,np.zeros(3))+z
    for j,(mask,u,v,l,r) in enumerate(sel):
        w=l|r;sl=slice(pos,pos+w.sum());pos=sl.stop
        if j in (0,len(sel)-1):continue
        front=m[j];x1,x2=np.where(front)
        g=grad[j,front].astype(float)/b['mag'][Z[j],front,None]
        X,groups=local_design(bright[:,sl].astype(float),g,l[w],r[w],x1,x2)
        inner=nd.distance_transform_edt(mask)[front]>3
        coord=np.column_stack([np.ones(w.sum()),u[w],v[w]])
        for held,ix in enumerate((inner,inner&common[sl])):
            if ix.sum()<4 or np.linalg.matrix_rank(coord[ix])<3:continue
            q=np.linalg.qr(coord[ix])[0]
            anchor=(len(keys)+keys.index(donor)) if held else keys.index(k)
            W=spatial(maps[anchor,sl][ix][None],groups[ix],q)[0]
            p=X@W
            h=deplane(y[:,sl][:,ix],q)
            if held:
                for mode,shift in enumerate((0,10)):
                    for z,part in enumerate((tr,te)):
                        chron[mode,z]+=triple(h[part]-h[tr].mean(0),p[part-shift]-p[tr-shift].mean(0))
                continue
            a=ph[:,sl][:,ix]
            h1=deplane(np.sin(a+change[sl][ix]),q)
            for label,tgt in (("ref9",h),("ref1",h1)):
                add(label,0,len(idx),centered(tgt,p))
            for lag,i in pairs.items():
                if not len(i):continue
                dp=p[i+lag]-p[i];da=a[i+lag]-a[i]
                for label,z in (("delta_sin",h[i+lag]-h[i]),("delta_sin_ref1",h1[i+lag]-h1[i]),
                                ("sin_delta",deplane(np.sin(da),q)),
                                ("principal",deplane((da+np.pi)%(2*np.pi)-np.pi,q))):
                    add(label,lag,len(i),centered(z,dp))
            for size,s in starts.items():
                within,between=parts(h,p,s)
                add("within",size,len(s),within);add("between",size,len(s),between)
    old=np.array(judge.m(k)["source_fit"])
    np.testing.assert_allclose([vals["ref9",0],vals["delta_sin",1]],old,rtol=1e-9,atol=1e-9)
    rows=[dict(run=k,operator=t,span=s,count=counts[t,s],D=d,P=p,C=c,gain=c/p if p else None)
          for (t,s),(d,p,c) in vals.items()]
    a=judge.source_gain(donor,"level")
    out=dict(run=k,donor=donor,train=len(tr),test=len(te),last_train=int(idx[tr[-1]]),
             first_test=int(idx[te[0]]),source_gain=a)
    for label,(train,test) in zip(("early","shift"),chron):
        gain=train[2]/train[1]
        out[label+"_gain"]=gain
        out[label+"_score"]=judge.score(test[None],"source",gain)
        out[label+"_fixed"]=judge.score(test[None],"source",a)
    return rows,out,dict(moments=chron.tolist(),pairs={str(t):len(i) for t,i in pairs.items()},
                         training=idx[tr].tolist(),testing=idx[te].tolist())
if __name__=="__main__":
    start=time4();bank={k:refdata(k) for k in keys}
    allrows=[];hold=[];details={}
    for k in [s+i for i in "01" for s in K]:
        rows,o,details[k]=run(k,bank)
        allrows+=rows;hold.append(o)
        print(k,round(o['early_fixed'],4),round(o['early_score'],4),round(o['shift_score'],4),flush=True)
    judge.table("scale",allrows);judge.table("chronological",hold)
    save4("timescale",dict(start=start,end=time4(),code=sha4(__file__),scale=allrows,
          chronological=hold,details=details,order="aligned own donor, [current, 10 earlier eligible rows] x [train,test] x [D,P,C]"))
