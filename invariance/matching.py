"""Exploratory EEG replacement on actual recordings. No RNG or upstream code."""
from measure import *
from sensors import read_bio,align,butter,sosfiltfilt,resample_poly,sample
from scipy.optimize import linear_sum_assignment
from scipy.signal import hilbert
from itertools import permutations
from collections import Counter

def census():
    ex=read("engine.json")["control"]
    x,y=np.array(ex["x"]),np.array(ex["linear_deg"])
    hist=Counter()
    for p in permutations(range(len(x))):
        if any(j==i for j,i in enumerate(p)):continue
        hist[float(x[list(p)]@y/8)]+=1
    write("census.json",dict(scope="artificial, same stratum, all derangements",n=sum(hist.values()),
               mean=sum(val*ct for val,ct in hist.items())/sum(hist.values()),degrees=dict(sorted(hist.items()))))
    print("toy",hist)
def phases(k):
    with np.load(DATA/f"{k}.npz") as f:d=dict(f)
    signals=read_bio(k)
    a,b,clock=align(k,d,signals)
    require(clock["late_max_ms"]<5,"sync")
    t=d["r"][:,None]*4.+np.argsort(np.r_[1:50:2,0:50:2])[Z][None,:]*60.+36.
    bands=[]
    with np.load(DATA/f"{k}_sensors.npz") as old:
        for channel,lo,hi in [("PULSEOX",.5,3.),("RESPBELLOWS",.05,.6)]:
            u=resample_poly(signals[channel].astype(float),1,20)
            w=sosfiltfilt(butter(3,[lo,hi],fs=50,btype="bandpass",output="sos"),u)
            z=hilbert(w)
            times=(t-b)/a/20
            series=sample(z.real,times)+1j*sample(z.imag,times)
            require(np.min(abs(series))>0 and np.max(abs(series.real-old[channel][:,:,0]))<1e-9,"sensor alignment")
            bands.append(series/abs(series))
        eeg0=old["eeg"]
    return d["lab"],eeg0,np.stack(bands,axis=2),clock

def swaps(lab,ph,nrep=5):
    keep=np.flatnonzero(lab)
    pick=np.tile(np.arange(len(lab))[None,:,None],(nrep,1,len(Z)))
    for s in range(len(Z)):
        for st in [2,3]:
            ii=np.flatnonzero(lab==st)
            z=ph[ii,s]
            cost=np.sum(abs(z[:,None]-z[None,:])**2,axis=2)
            cost[abs(ii[:,None]-ii[None,:])<4]=np.inf
            for j in range(nrep):
                try:a,b=linear_sum_assignment(cost)
                except ValueError:return dict(failed=True,slice_index=int(Z[s]),stage=5-st,n=len(ii),round=j+1)
                require(np.array_equal(np.sort(b),a) and np.min(abs(ii[a]-ii[b]))>=4,"assignment")
                pick[j,ii[a],s]=ii[b]
                cost[a,b]=np.inf
    return pick

def project(k,n,keep):
    with gzip.open(DATA/f"{k}.nii.gz") as f:
        require(header(f.read(352))[0]==n,"NIfTI")
        def fetch():return np.frombuffer(f.read(50*72*96*8),dtype="<c8").reshape(50,72,96)[Z]
        first=[fetch() for _ in range(16)]
        ref=np.mean(first,axis=0)
        ii,g,sl=roi(ref)
        anchor=ref.ravel()[ii].astype(complex)
        g2=np.bincount(sl,g*g)
        L=np.zeros((n,len(Z),4))
        R=np.zeros((n,len(Z),2))
        prev=None
        for i in range(n):
            frame=first[i] if i<16 else fetch()
            if i not in keep:continue
            v=frame.ravel()[ii].astype(complex)
            require(np.min(abs(v))>0,"undefined phase")
            angle=np.angle(v*anchor.conj())
            angle[angle==np.pi]=-np.pi
            def reduced(*args):return np.stack([np.bincount(sl,g*u) for u in args],axis=1)
            L[i]=reduced(angle,angle-T*(angle>=np.deg2rad(179.)),np.sin(angle),abs(v)/abs(anchor))
            if i-1 in keep:
                cross=v*prev.conj()
                R[i]=reduced(np.angle(cross),cross.imag/abs(cross))
            prev=v
        require(not f.read(1),"data")
    return L,R,g2

def fit(x,y,g2,scale=None):
    x=x-x.mean(0)
    if scale is None:scale=float(np.sqrt(np.mean(x*x)))
    x=x/scale
    norm=float(np.sum(x*x*g2))
    require(norm>0,"norm")
    beta=np.einsum("ij,ijl->l",x,y)/norm
    return beta.tolist(),scale,norm

def run(k,nrep=5):
    start=stamp()
    old=read("run_"+k+".json")
    require(fileset(k)==old["inputs"],"identity")
    n,ids,dx=design(k)
    lab,e,ph,clock=phases(k)
    pick=swaps(lab,ph,nrep)
    dest=f"swap_{k}.json" if nrep==5 else f"swap_{k}_{nrep}.json"
    out=dict(run=k,start=start,clock=clock,sensor_sha256=checksum(DATA/f"{k}.svd"),planned=nrep)
    if isinstance(pick,dict):
        out.update(pick,end=stamp())
        write(dest,out)
        print(k,pick,flush=True)
        return
    keep=np.flatnonzero(lab)
    L,R,g2=project(k,n,set(keep))
    Y=np.concatenate([(L[ids]-L[ids-1])[:,:,[0,1,3]],R[ids]],axis=2)
    out.update(failed=False,level_columns=["linear","minus_one","sine_level","brightness"],
       change_columns=["linear","minus_one","brightness","increment","sine_change"],rows=[],
       eligible=len(keep),pairs=len(ids),distances="absolute degrees median, p95, max per channel, seconds min median max")
    sx=sd=None
    for j in range(nrep+1):
        info={}
        if j==0:r=e
        else:
            p=pick[j-1]
            r=e[p,np.arange(len(Z))]
            diff=np.abs(np.angle(ph[keep]*ph[p[keep],np.arange(len(Z))].conj(),deg=True))
            info=dict(pulse=np.percentile(diff[:,:,0],[50,95,100]).tolist(),
                      breathing=np.percentile(diff[:,:,1],[50,95,100]).tolist(),
                      separation_s=np.percentile(abs(p[keep]-keep[:,None])*3,[0,50,100]).tolist(),
                      donor_sha256=hashlib.sha256(p[keep].astype("<i4").tobytes()).hexdigest(),
                      eeg_corr=float(np.corrcoef(e[keep].ravel(),r[keep].ravel())[0,1]),
                      donor_by_slice=p[keep].tolist())
        level,sx,nx=fit(r[keep],L[keep],g2,sx)
        change,sd,nd=fit(r[ids]-r[ids-1],Y,g2,sd)
        if j==0:
            targets=[old["angle_then_difference"]["principal"],old["angle_then_difference"]["grid"][-1],
                old["relative_brightness"],old["ratio_then_angle"]["principal"],old["sine"]]
            require(np.max(abs(np.array(change)-targets))<1e-11,"slope replay")
        out["rows"].append(dict(round=j,level=level,change=change,level_norm=nx,change_norm=nd,
            level_cut_delta=level[1]-level[0],change_cut_delta=change[1]-change[0],
            winding_delta=change[0]-change[3],**info))
    out.update(end=stamp(),level_scale=sx,change_scale=sd,volume_index=keep.tolist())
    write(dest,out)
    print(k,len(keep),[round(z["change_cut_delta"]*1000,5) for z in out["rows"]],flush=True)
if __name__=="__main__":
    census()
    for k in sys.argv[1:] or "CDEFAB":run(k)
