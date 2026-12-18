"""Prefix only: never request a held-out complex frame during mechanism generation."""
from fetch8 import *
import gzip
sys.path.insert(0,str(Path.cwd()/"level7"))
import flow7 as flow
from flow7 import nd,SimpleNamespace,m
import register as reg
Z=extract.Z
VOL=50*72*96*8
def prior():
    b=json.loads(Path("level6/evidence/bridge.json").read_text())
    g=json.loads(Path("level4/evidence/direct.json").read_text())["gains"]
    require([v["person"] for v in b["run"]]==list("ABCDEF") and len(g)==12,"development")
    return float(np.median([abs(v["observed_data"]["observed"]["beta"]) for v in b["run"]])),float(np.mean([v[1] for v in g.values()]))
def reference(k):
    with gzip.open(dest(k,"prefix")) as h:
        n,aff=extract.header(h.read(352))
        raw=h.read(VOL*16)
    require(len(raw)==16*VOL,"prefix")
    a=np.frombuffer(raw,dtype="<c8").reshape(16,50,72,96)
    return n,aff,a.mean(0),abs(a).mean(0),a[:8].mean(0),hashlib.sha256(raw).hexdigest()
def geometry(ref):
    sel,_,_=m.prior.g.design(ref[Z])
    obs=np.zeros((24,72,96),bool);t=np.zeros_like(obs,float);Q=[]
    for j,(base,u,v,l,r) in enumerate(sel[1:-1]):
        w=l|r
        front=np.zeros_like(base);front[base]=w
        keep=nd.distance_transform_edt(base)[front]>3
        a=u[w][keep];b=v[w][keep]
        X=np.c_[np.ones(len(a)),a,b]
        if len(a)<4 or np.linalg.matrix_rank(X)<3:
            Q.append(np.empty((0,3)));continue
        obs[j,front]=keep
        q=np.linalg.qr(X)[0];Q.append(q)
        dz=(Z[1+j]-25)*.0024-.035
        z=-a/(a*a+(b-.075)**2+dz**2)**1.5
        t[j,obs[j]]=z-q@(z@q)
    require(obs.sum()>0,"empty support")
    t/=np.sqrt(np.mean(t[obs]**2))
    return sel,obs,t,Q
def anatomy(k,aff,mag,sel):
    fix=reg.fixed_image(mag,aff);imgs=[];stats={}
    for e in ("t1","t2"):
        src=reg.sitk.ReadImage(str(dest(k,e)),reg.sitk.sitkFloat32)
        require(src.GetDimension()==3,"anatomy dimensions")
        x,r=reg.reg(fix,src)
        imgs.append(x[Z].astype(float))
        stats[e]=dict(before=r["MI_before"],after=r["MI_after"],wrong=max(r["wrong_shift_MI"]),
           flag=bool(r["MI_after"]<max([r["MI_before"]]+r["wrong_shift_MI"]) or max(abs(np.array(r["parameters_rad_mm"][:3])))>.45))
    a,b=imgs;mask=np.stack([z[0] for z in sel])
    valid=mask&(a>0)&(b>0)
    inside=nd.distance_transform_edt(np.pad(mask,1))[1:-1,1:-1,1:-1]>=2
    def norm(x):
        return x/(nd.gaussian_filter(x*valid,(3,5,5))/np.maximum(nd.gaussian_filter(valid.astype(float),(3,5,5)),1e-5)+1e-6)
    score=norm(b)-norm(a)
    ok=valid&(a>.08*np.median(a[valid]))&(b>.08*np.median(b[valid]))
    lo,hi=np.percentile(score[ok&inside],[75,98])
    require(0<lo<hi,"structure")
    f=np.clip((score-lo)/(hi-lo),0,1)*ok*np.minimum(1,nd.distance_transform_edt(mask)/2)
    return f[1:-1],ok[1:-1],stats
def clock(k,row,n):
    nscore,idx=stage(k,row);p=np.flatnonzero(np.diff(idx)==1)
    require(len(p)==row["pairs"] and idx.min()>=16 and idx.max()<n,"score support")
    old=extract.D;extract.D=D
    try:x,r=extract.eeg(k,n)
    finally:extract.D=old
    z=Z[1:-1]
    tick=r[idx,None]+((z//2)+(z%2==0)*25)*15+9
    require(tick.min()>=125 and tick.max()+125<len(x),"lag clock")
    peak=max(abs(x[r[t]:r[t]+750]).max() for t in idx)
    times=np.stack([x[tick+i] for i in range(-125,126,25)])
    require(np.max(abs(times[5]))<=peak and peak>0,"peak")
    return nscore,idx,p,peak,times
def deplane(a,q):return a-(a@q)@q.T
def project(a,Q,obs):
    z=a.copy();i=0
    for q,mask in zip(Q,obs):
        sl=slice(i,i+int(mask.sum()));i=sl.stop
        if len(q):z[:,sl]=deplane(a[:,sl],q)
    require(i==a.shape[1],"ordering")
    return z
def allocate(d):
    total=0.;parts=[];receipt={}
    for key,cap in (("fluid",1.),("tissue",.3)):
        g=flow.net(d,key)
        q,p,nit=flow.maximize(g.B,g.cap,g.cost)
        v=flow.certify(g.B,g.cap,g.cost,q,p)
        receipt[key]=dict(nit=nit,cap=cap,edges=len(q),**v)
        z=np.zeros(d.f.size);z[g.ids]=q[:len(g.ids)]
        parts.append((g.f[d.obs],z.reshape(d.f.shape)[d.obs]*cap))
        total+=flow.C*cap*v["primal"]
    require(total>0,"zero capacity")
    return total,parts,receipt
def create(k,row):
    start=now()
    for e,h in read("prefix")["hashes"][k].items():require(h==sha4(dest(k,e)),"prefix binding")
    require(sha4(D/(row["t"]+".txt"))==row["stage"]["sha"],"scores")
    n,aff,ref,mag,first,raw=reference(k)
    ns,idx,p,peak,times=clock(k,row,n)
    sel,obs,t,Q=geometry(ref)
    f,v,stats=anatomy(k,aff,mag,sel)
    g2=(t*t).sum((1,2));cells=int(obs.sum())
    delta=times[:,p+1]-times[:,p];delta-=delta.mean(axis=1,keepdims=True)
    rms=float(np.sqrt((np.mean(delta[5]**2,0)*g2).sum()/cells));x=delta/rms;h=times[5]/peak
    coeff=t*np.mean(x[5]**2,0)[:,None,None]*(rms/peak)/cells
    _,a,b=np.where(obs);aa,bb=int(a.min()),int(b.min());cc,dd=int(a.max()+1),int(b.max()+1)
    crop=np.s_[:,aa:cc,bb:dd]
    d=SimpleNamespace(f=f[crop],obs=obs[crop],valid=v[crop],coeff=coeff[crop],cut=((cc-aa)//2,(dd-bb)//2))
    total,parts,receipt=allocate(d)
    amp,gain=prior();scale=min(1.,amp/total)
    jj=np.where(obs)[0]
    y=np.ones((len(idx),cells),complex)
    for w,z in parts:
        u=np.divide(z,w,out=np.zeros_like(w),where=w>0)
        y+=w*(np.exp(1j*flow.C*scale*h[:,jj]*u)-1)
    est=project(np.sin(np.angle(y[p+1]*y[p].conj())),Q,obs)
    basis=x[5][:,jj]*t[obs]
    plain=amp*basis
    np.testing.assert_allclose(np.mean(basis*basis),1.,atol=1e-10)
    require(np.isfinite(est).all() and np.mean(est*basis)>0,"mechanism")
    file=D/(k+"_strict.npz")
    require(not file.exists(),"preserve predictions")
    np.savez(file,idx=idx,p=p,x=x,est=est,plain=plain,obs=obs,t=t)
    return dict(person=k,start=start,end=now(),prefix_raw=raw,sha=sha4(file),frames=n,score_frames=ns,
         aligned=n==ns,eligible=len(idx),pairs=len(p),cells=cells,reg=stats,nominal=amp,capacity=total,
         scale=scale,expected=float(np.mean(est*basis)),max_clock=float(peak),rms=rms,receipt=receipt,
         fixed_gain=gain,complete=bool(n==ns))
def run():
    start=now();rows=[]
    for k,r in read("selection")["chosen"].items():
        rec=P/("forecast_"+k+".json")
        if rec.exists():
            a=read("forecast_"+k);require(a["sha"]==sha4(D/(k+"_strict.npz")),"forecast changed")
        else:
            print("reference",k,flush=True)
            a=create(k,r);save("forecast_"+k,a)
        rows.append(a);print(k,a["frames"],a["score_frames"],a["cells"],a["expected"],a["reg"],flush=True)
    save("forecasts",dict(start=start,end=now(),rows=rows,code=digest(__file__)))
if __name__=="__main__":run()
