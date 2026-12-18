"""Post-C38 checks. No individual anatomical or clinical inference."""
from pulse import *
import scipy
def exact():
    # Four disjoint four-second windows starting 12s apart, cardiac 1 Hz, respiration 0.25 Hz.
    ticks=np.arange(4)[:,None]*600+np.arange(200)[None,:]
    times=ticks/50
    v=AMP*np.array([1.25,1.25,.75,.75])[:,None]*np.cos(2*np.pi*times)
    raw=1e6*B*AREA*v
    y=-GAMMA*M1*.060*v
    rows=[]
    for kind,x in [("raw",raw),("clean",raw-raw.mean(0))]:
        def stat(sh):
            w=np.roll(x,sh,axis=0)
            dt=ticks-np.roll(ticks,sh,axis=0)
            require(not sh or (abs(dt).min()>=600 and np.all(dt%200==0)),"match")
            return beta(w.ravel(),y.ravel())
        vals=[stat(i) for i in range(4)]
        rows.append(dict(kind=kind,rms_uV=rms(x),beta_rad=vals,ratio=(np.array(vals)/vals[0]).tolist()))
    require(np.allclose(rows[1]["ratio"],[1,0,-1,0],atol=1e-12),"orthogonality")
    require(np.allclose(rows[0]["ratio"],[1,16/17,15/17,16/17],atol=1e-12),"raw")
    return dict(law="linearized, no temporal filtering, perfectly matched 4 s windows, 12 s spacing",
        relative_speed=[1.25,1.25,.75,.75],rows=rows)

def intercept(k):
    with np.load(paths(k)) as f:o=dict(f)
    require(load("regions_"+k)["cache"]=={key:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for key,v in o.items()},"cache")
    idx=o["keep"];y=o["target"]
    d,e,phys,mo,tm,clock=sensors(k)
    prior=load("score_"+k)
    Y=np.stack((o["sx"],o["sy"]),axis=2)
    rows={}
    for label,inp in [("pulse_breath",phys),("volume_motion",mo),("combined",np.concatenate([phys,mo],axis=2))]:
        X=inp[idx]
        base=np.empty_like(y);new=np.empty_like(y);old=np.empty_like(y)
        losses=[]
        for tr,te in folds(idx):
            z=(X-X[tr].mean(0))/X[tr].std(0)
            fit=np.empty_like(y)
            for j in range(X.shape[1]):
                coef,_,rank,_=np.linalg.lstsq(z[tr,j],center(Y[tr,j]),rcond=None)
                require(rank==X.shape[-1],"rank")
                p=Y[tr,j].mean(0)+z[:,j]@coef
                fit[:,j]=np.sin(p[:,0]*o["sep_x"][:,j]+p[:,1]*o["sep_y"][:,j])
            base[te]=y[tr].mean(0)
            old[te]=fit[te]
            new[te]=fit[te]+(y[tr]-fit[tr]).mean(0)
            losses.append([float(np.sum((y[te]-p[te])**2)) for p in (base,old,new)])
        den=np.sum((y-base)**2)
        def skill(p):return float(1-np.sum((y-p)**2)/den)
        require(abs(skill(old)-prior["blocked"][label]["transported"])<1e-10,"C34 mismatch")
        rows[label]=dict(fold_losses_mean_original_repaired=losses,original=skill(old),repaired=skill(new),
            residual_beta=beta(e[idx],y-new),predicted_beta=beta(e[idx],new))
    return rows
def bandwidth(k,phase_override=None):
    ref=load("pulse_"+k)
    with np.load(DATA/f"{k}.npz") as f:d=dict(f)
    idx=np.flatnonzero(d["lab"])
    with np.load(paths(k)) as f:y=f["target"]
    with np.load(DATA/f"{k}_sensors.npz") as f:e=f["eeg"][idx]
    phys=read_bio(k);a,b,_=align(k,d,phys)
    t=(d["r"][idx,None]*4.+np.argsort(np.r_[1:50:2,0:50:2])[m.Z][None,:]*60.+36.-b)/a/20
    lags=np.arange(-500,501,100)
    pts=t[None,:,:]+lags[:,None,None]/20
    fs=50
    slow=butter(4,[.5,2],fs=fs,btype="bandpass",output="sos")
    def filt(v):return sosfiltfilt(slow,v)
    feat=[];slowfeat=[]
    for name,lo,hi in [("PULSEOX",.5,3.),("RESPBELLOWS",.05,.6)]:
        w=sosfiltfilt(butter(3,[lo,hi],fs=fs,btype="bandpass",output="sos"),resample_poly(phys[name].astype(float),1,20))
        z=hilbert(w)
        # C38 fits normalized interpolated phasors. Filter their 50 Hz counterparts before resampling.
        v=sample(z.real,t)+1j*sample(z.imag,t)
        v/=abs(v);z/=abs(z)
        feat.extend([v.real,v.imag,(v*v).real,(v*v).imag])
        slowfeat.extend([sample(filt(q),pts) for q in (z.real,z.imag,(z*z).real,(z*z).imag)])
        if name=="PULSEOX":omega=np.gradient(w)*fs*ref["scale_rad_per_sensor_unit"]
    X=np.stack([np.ones_like(t)]+feat,2)
    Z=np.stack([np.zeros_like(pts)]+slowfeat,3)
    v=sample(omega,t)
    raw=1e6*B*AREA*v
    phase=-GAMMA*M1*.060*v
    require(abs(rms(phase)*1000-ref["phase_rms_mrad"])<1e-10,"driver")
    if phase_override is not None:phase=phase_override
    unadj=sample(filt(1e6*B*AREA*omega),pts)
    cross=np.empty_like(unadj)
    for tr,te in folds(idx):
        for j in range(len(m.Z)):
            coef,_,rank,_=np.linalg.lstsq(X[tr,j],raw[tr,j],rcond=None)
            require(rank==9,"harmonics")
            cross[:,te,j]=unadj[:,te,j]-Z[:,te,j]@coef
    donors=m.read("swap_C_1.json" if k=="C" else f"swap_{k}.json")["rows"][1:]
    def analyze(s):
        x=s[5]
        lag=np.array([beta(w,phase) for w in s])
        sw=[]
        for u in donors:
            ix=np.searchsorted(idx,u["donor_by_slice"])
            require(np.array_equal(idx[ix],u["donor_by_slice"]) and np.all(np.sort(ix,axis=0)==np.arange(len(idx))[:,None]),"permutation")
            sw.append(beta(x[ix,np.arange(len(m.Z))],phase))
        return dict(beta_rad=lag[5],peak_ms=int(lags[np.argmax(abs(lag))]),lag_beta=lag.tolist(),
            swap_rad=sw,swap_ratio=(np.array(sw)/lag[5]).tolist(),rms_uV=rms(center(x)),
            measured_eeg_r=corr(x,e),measured_phase_r=corr(x,y))
    return dict(lag_ms=lags.tolist(),raw=analyze(unadj),adjusted=analyze(cross))
def main():
    start=stamp()
    ex=exact()
    rows={}
    for k in "ABCDEF":
        a=intercept(k);c=bandwidth(k)
        rows[k]=dict(offset_only=a,slow=c)
        print(k,[round(v["repaired"],4) for v in a.values()],c["adjusted"]["peak_ms"],[round(t,4) for t in c["adjusted"]["swap_ratio"]],flush=True)
    save("robust",dict(start=start,end=stamp(),exact=ex,rows=rows,code=checksum(Path(__file__)),
        python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__))
if __name__=="__main__":main()
