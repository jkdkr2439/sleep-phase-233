"""Two independent acquisition summaries. Use volumes as units in temporal surrogates."""
from extract import Z,D,Path,require
import numpy as np
import json,sys
def eeg_at(d,order="code5",lag=0):
    seq={"code5":np.r_[1:50:2,0:50:2],"code3":np.r_[0:50:2,1:50:2],"ascending":np.arange(50)}[order]
    times=np.argsort(seq)[Z]*.06+.018+lag
    pos=d["r"][:,None]+np.rint(times*250).astype(int)[None,:]
    keep=d["lab"]>0
    require(pos[keep].min()>=0 and pos[keep].max()<len(d["x"]),"lag support")
    return d["x"][pos[keep]]
def standardize(a):
    sd=a.std(axis=0)
    require((sd>1e-12).all(),"zero variance")
    return (a-a.mean(axis=0))/sd
def runs(keep):
    ids=np.flatnonzero(keep)
    return np.split(np.arange(len(ids)),np.where(np.diff(ids)!=1)[0]+1)
def basis(d,keep,adjust):
    m=d["motion"]
    t=np.linspace(-1,1,len(keep))[:,None]
    cov=np.c_[np.ones_like(t),t,m,np.diff(m,axis=0,prepend=m[:1])] if adjust else np.ones_like(t)
    a=cov[keep]
    return np.linalg.svd(a,full_matrices=False)[0][:,:np.linalg.matrix_rank(a)]
def project(a,q):
    return a-q@(q.T@a)
def statistic(x,y,q,blocks,seed=233):
    u,v=standardize(project(x,q)),standardize(project(y,q))
    r=float(np.mean(u*v))
    rng=np.random.default_rng(seed)
    # Exact shifts for one segment, uniform random products otherwise. Same shift for all slices.
    exact=len(blocks)==1
    draws=len(u) if exact else 4999
    ref=np.zeros(draws)
    for ix in blocks:
        cross=np.fft.irfft((np.fft.rfft(u[ix],axis=0).conj()*np.fft.rfft(v[ix],axis=0)).sum(axis=1),n=len(ix))/u.size
        ref+=cross if exact else cross[rng.integers(len(ix),size=draws)]
    if exact: require(abs(ref[0]-r)<1e-10,"FFT shift sign")
    hits=int(sum(abs(ref)>=abs(r)-1e-12))
    return dict(r=r,shift_tail=(hits+(not exact))/(draws+(not exact)),abs_shift95=float(np.quantile(abs(ref),.95)),
                draws=draws,exact=exact)
def analyze(k):
    with np.load(D/f"{k}.npz") as f: d=dict(f)
    keep=d["lab"]>0
    blocks=runs(keep)
    x=eeg_at(d)
    y=d["roi"][keep]
    qs=[basis(d,keep,a) for a in (False,True)]
    out=dict(acquisition=k,n=int(keep.sum()),segment_lengths=list(map(len,blocks)),statistics={})
    for label,col,adjust in [("phase",0,0),("magnitude",2,0),("motion_removed",0,1),
                              ("plane_removed",1,0),("both_removed",1,1),("mag_both_removed",3,1)]:
        out["statistics"][label]=statistic(x,y[:,:,col],qs[adjust],blocks)
    out["timing"]={}
    for order in ("code5","code3","ascending"):
        for lag in ((-.5,-.25,-.1,0,.1,.25,.5) if order=="code5" else (0,)):
            other=eeg_at(d,order,lag)
            out["timing"][order+"_"+str(lag)]=[float(np.mean(standardize(project(other,qs[a]))*
                   standardize(project(y[:,:,a],qs[a])))) for a in (0,1)]
    # An injection checks the ability to recover a known perturbation on measured backgrounds.
    out["injected"]={}
    for alpha in (-.1,0.,.01,.03,.1):
        v=standardize(y[:,:,0])+alpha*standardize(x)
        out["injected"][str(alpha)]=statistic(x,v,qs[0],blocks)
    Path(f"results/pilot_{k}.json").write_text(json.dumps(out,indent=2)+"\n")
    print(k,out["n"],out["segment_lengths"])
    for key,s in out["statistics"].items(): print(key,round(s["r"],5),round(s["shift_tail"],4),round(s["abs_shift95"],5))
    print("injections",[(a,round(b["r"],4),round(b["shift_tail"],3)) for a,b in out["injected"].items()])
    return out
if __name__=="__main__":
    for k in sys.argv[1:] or ("A","B","C","D"): analyze(k)
