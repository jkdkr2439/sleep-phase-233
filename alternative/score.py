from regions import *
import hashlib
from predict import folds
from scipy.signal import butter,sosfiltfilt
from sensors import read_bio,align,resample_poly,sample

def center(a):return a-a.mean(0)
def rms(a):return float(np.sqrt(np.mean(a*a)))
def corr(a,b):
    a=center(a);b=center(b)
    return float((a*b).mean()/(rms(a)*rms(b))) if rms(a)*rms(b)>0 else None
def beta(x,y):
    a=center(x)
    return float(np.mean(a*center(y))/rms(a))
def skills(y,p):
    a,b=center(y),center(p)
    return dict(skill=1-rms(a-b)**2/rms(a)**2,r=rms(a),predictor_rms=rms(b),
       correlation=corr(a,b),opposite_polarity_skill=1-rms(a+b)**2/rms(a)**2)
def sensors(k):
    with np.load(DATA/f"{k}.npz") as f:d=dict(f)
    sig=read_bio(k);a,b,clock=align(k,d,sig)
    t=d["r"][:,None]*4.+np.argsort(np.r_[1:50:2,0:50:2])[m.Z][None,:]*60.+36.
    with np.load(DATA/f"{k}_sensors.npz") as f:
        channels=[]
        for name,lo,hi in [("PULSEOX",.5,3.),("RESPBELLOWS",.05,.6)]:
            v=resample_poly(sig[name].astype(float),1,20)
            z=sosfiltfilt(butter(3,[lo,hi],fs=50,btype="bandpass",output="sos"),v)
            raw=np.stack([sample(u,(t-b)/a/20) for u in (z,np.gradient(z)*50)],axis=-1)
            require(np.max(abs(raw-f[name]))<1e-9,"sensor cache")
            channels.append(raw)
        e=f["eeg"]
    require(np.array_equal(d["motion"],np.loadtxt(DATA/f"{k}.1D")),"motion cache")
    mo=np.broadcast_to(d["motion"][:,None,:],(*t.shape,6))
    time=np.rint(t/4).astype(int)
    require(np.array_equal(d["x"][time],e),"EEG alignment")
    return d,e,np.concatenate(channels,2),mo,time,clock
def blocked(idx,X,Y,front):
    pred=np.empty_like(Y)
    out=[]
    for train,test in folds(idx):
        xt=X[train]
        std=xt.std(0)
        require(std.min()>0,"zero scale")
        z=(X-xt.mean(0))/std
        for j in range(X.shape[1]):
            coef,_,rank,_=np.linalg.lstsq(z[train,j],Y[train,j]-Y[train,j].mean(0),rcond=None)
            require(rank==X.shape[2],"rank")
            pred[test,j]=Y[train,j].mean(0)+z[test,j]@coef
        def sums(y,p):return [float(np.sum((y[test]-p[test])**2)),float(np.sum((y[test]-y[train].mean(0))**2))]
        out.append(dict(first=int(idx[test[0]]),last=int(idx[test[-1]]),train=len(train),test=len(test),
            posterior_x=sums(Y[:,:,0],pred[:,:,0]),posterior_y=sums(Y[:,:,1],pred[:,:,1]),
            transported=sums(front,np.sin(pred[:,:,0]*sep[0]+pred[:,:,1]*sep[1]))))
    def skill(key):
        a,b=np.array([x[key] for x in out]).sum(0)
        return float(1-a/b)
    return np.sin(pred[:,:,0]*sep[0]+pred[:,:,1]*sep[1]),dict(folds=out,**{k:skill(k) for k in ("posterior_x","posterior_y","transported")})
def analyze(k):
    global sep
    meta=load("regions_"+k)
    with np.load(paths(k)) as f:obs=dict(f)
    require(meta["cache"]=={key:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for key,v in obs.items()},"cache hash")
    idx=obs["keep"];n=len(idx)
    d,e,phys,mo,time,clock=sensors(k)
    require(np.array_equal(idx,np.flatnonzero(d["lab"])),"indices")
    time=time[idx];eeg=e[idx]
    L=np.arange(-500,501,100)
    require(time.min()>=125 and time.max()+125<len(d["x"]),"lag boundary")
    lagged=[d["x"][time+int(i)//4] for i in L]
    require(np.array_equal(eeg,lagged[5]),"lag")
    vh=(DATA/f"{k}.vhdr").read_text(encoding="utf8",errors="replace")
    import re
    ch=[int(re.search(r"(?m)^Ch(\d+)="+t+",",vh).group(1))-1 for t in ("F3","F4","Fz")]
    raw=np.memmap(DATA/f"{k}.dat",dtype="<f4",mode="r",shape=(65,len(d["x"])))[ch].astype(float)
    band=sosfiltfilt(butter(4,[.5,2],fs=250,btype="bandpass",output="sos"),raw,axis=1)
    require(np.max(abs(band.mean(0)-d["x"]))<1e-8,"frontal channels")
    lateral=(band[0]-band[1])[time]
    swap=m.read("swap_C_1.json" if k=="C" else f"swap_{k}.json")
    require(swap["volume_index"]==idx.tolist(),"donors")
    donors=[]
    for row in swap["rows"][1:]:
        p=np.array(row["donor_by_slice"])
        require(hashlib.sha256(p.astype("<i4").tobytes()).hexdigest()==row["donor_sha256"] and
            np.min(abs(p-idx[:,None]))>=4 and np.all(d["lab"][p]==d["lab"][idx,None]),"donor eligibility")
        donors.append(e[p,np.arange(e.shape[1])])
    y=obs["target"];r=obs["prediction"]
    sep=(obs["sep_x"],obs["sep_y"])
    Y=np.stack((obs["sx"],obs["sy"]),axis=2)
    responses=dict(front=y,back_projection=r,residual=y-r,brightness=obs["magnitude"])
    fits={}
    for label,X in [("pulse_breath",phys),("volume_motion",mo),("combined",np.concatenate([phys,mo],axis=2))]:
        pred,info=blocked(idx,X[idx],Y,y)
        responses[label]=pred;fits[label]=info
    def summary(a):
        b=beta(eeg,a)
        vals=[beta(t,a) for t in lagged]
        neg,pos=[np.where(fn(eeg,0),eeg,0.) for fn in (np.less,np.greater)]
        h=np.stack([center(neg),center(pos)],axis=-1)/rms(center(eeg))
        coeff=np.linalg.lstsq(h.reshape(-1,2),center(a).ravel(),rcond=None)[0]
        return dict(beta=b,r=corr(eeg,a),lagged=vals,abs_peak_ms=int(L[np.argmax(abs(np.array(vals)))]),
            donor_beta=[beta(q,a) for q in donors],half_neg_pos=coeff.tolist(),lateral_beta=beta(lateral,a))
    out={name:summary(a) for name,a in responses.items()}
    fit=skills(y,r)
    cuts=np.flatnonzero(np.diff(idx)==1)+1
    fit_change=skills(y[cuts]-y[cuts-1],r[cuts]-r[cuts-1])
    require(abs(out["front"]["beta"]-out["back_projection"]["beta"]-out["residual"]["beta"])<1e-12,"additivity")
    sensitivity={str(s):skills(y,np.roll(r,s,axis=0))["skill"] for s in [-10,-5,5,10]}
    rec=dict(run=k,samples=n,pairs=len(cuts),lags_ms=L.tolist(),clock=clock,
       units="beta per RMS of centered predictor, unit-phasor sine or relative brightness",
       signals=out,spatial=fit,adjacent_change=fit_change,shift_series_controls_in_eligible_rows=sensitivity,blocked=fits,
       strict_spatial_gate=bool(fit["skill"]>0 and abs(out["residual"]["beta"])<abs(out["front"]["beta"])),
       strict_combined_gate=bool(fits["combined"]["transported"]>0),
       ramp_rms_rad_m=[rms(center(obs[t])) for t in ("sx","sy")],eeg_rms_uV=rms(center(eeg)),
       source_svd=checksum(DATA/f"{k}.svd"),scorer_sha=checksum(Path(__file__)))
    save("score_"+k,rec)
    print(k,round(fit["skill"],4),[round(1000*out[t]["beta"],5) for t in ("front","back_projection","residual")],
        [round(v["transported"],4) for v in fits.values()],flush=True)
if __name__=="__main__":
    for k in sys.argv[1:] or "ABCDEF":analyze(k)
