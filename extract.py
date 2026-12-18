"""Streaming NIfTI-1 complex64 and corrected BrainVision reader for the two frozen runs."""
import gzip,json,re,struct,sys
import numpy as np
from scipy.signal import butter,sosfiltfilt
from acquire import D,RUN,manifest,Path
Z=np.arange(12,38)
def require(ok,why):
    if not ok: raise ValueError(why)
def markers(k,n):
    lines=(D/f"{k}.vmrk").read_text(encoding="utf8",errors="replace").splitlines()
    triggers=np.array([int(l.split(",")[2])-1 for l in lines if l.startswith("Mk") and ",R128," in l])
    require(len(triggers) in (n,n+1,n+2) and np.all(np.diff(triggers)==750),"unexpected TR or trigger count")
    return triggers
def eeg(k,n):
    vh=(D/f"{k}.vhdr").read_text(encoding="utf8",errors="replace").split("[Coordinates]")[0]
    require(all(x in vh for x in ("NumberOfChannels=65","SamplingInterval=4000","DataOrientation=VECTORIZED","BinaryFormat=IEEE_FLOAT_32")),"EEG format")
    nt=int(re.search(r"DataPoints=(\d+)",vh)[1])
    channels=[int(re.search(r"(?m)^Ch(\d+)="+name+",",vh)[1])-1 for name in ["F3","F4","Fz"]]
    v=np.memmap(D/f"{k}.dat",mode="r",dtype="<f4",shape=(65,nt))[channels].astype(float)
    require((D/f"{k}.dat").stat().st_size==65*nt*4 and np.isfinite(v).all(),"EEG shape or missing")
    x=sosfiltfilt(butter(4,[.5,2],fs=250,btype="bandpass",output="sos"),v.mean(axis=0))
    r=markers(k,n)
    require(r[0]>=0 and r[n-1]+750<=nt,"EEG support")
    return x,r
def stages(k,n):
    table=np.loadtxt(D/(RUN[k][1]+".txt"),skiprows=1,usecols=(1,2,3))
    on=table[:,2]
    ix=np.flatnonzero(on>0)
    require(abs(on.sum()*10-n)<.05 and np.all(on[ix[0]+1:ix[-1]]==1),"score coverage")
    # Integrate fractions from first MR exposure, keep whole volumes inside fully scored epochs.
    end=30*np.cumsum(on)
    begin=end-30*on
    t=np.arange(n)*3
    lab=np.zeros(n,int)
    for a,b,(s,rem,f) in zip(begin,end,table):
        if rem==0 and f==1 and s in (2,3):
            lab[(t>=a-1e-6)&(t+3<=b+1e-6)]=int(5-s)
    # Keep boundary volumes spanning adjacent full N2/N3 epochs, label at midpoint.
    good=(on==1)&(table[:,1]==0)&np.isin(table[:,0],[2,3])
    for j in np.flatnonzero(good[:-1]&good[1:]):
        match=(t<end[j])&(t+3>end[j])
        lab[match]=np.where(t[match]+1.5<end[j],5-table[j,0],5-table[j+1,0])
    return lab
def header(h):
    unpack=lambda fmt,off:struct.unpack_from("<"+fmt,h,off)
    dims=unpack("8h",40)
    require(unpack("i",0)==(348,) and dims[:4]==(4,96,72,50) and unpack("hh",70)==(32,64) and h[344:347]==b"n+1","format")
    require(unpack("f",108)==(352.,) and unpack("f",112)[0] in (0.,1.) and unpack("f",116)==(0.,),"scaling")
    require(unpack("f",92)==(3.,) and h[122]==5 and h[123]==10,"TR or order")
    affine=np.array(unpack("12f",280)).reshape(3,4)
    require(unpack("h",254)[0]>0 and affine[0,1]<-2 and affine[1,0]<-2 and affine[2,2]>2,"orientation")
    return dims[4],affine
def masks(ref):
    # Native voxel grid. RAS +x points right, +y anterior. No anatomical registration.
    y,x=np.mgrid[:72,:96]
    peak=np.percentile(abs(ref),95)
    masks=[]
    for plane in ref:
        m=abs(plane)>.35*peak
        cy,cx=np.where(m)
        lr=(np.median(cy)-y[m])/36
        ap=(np.median(cx)-x[m])/48
        right=(lr>.08)&(ap>.12)
        left=(lr<-.08)&(ap>.12)
        require(min(right.sum(),left.sum())>=50,"insufficient anterior support")
        w=right/right.sum()-left/left.sum()
        X=np.c_[np.ones(len(lr)),lr,ap]
        # Residualize the per-slice phase plane before taking the same contrast.
        residual=w-X@np.linalg.lstsq(X,w,rcond=None)[0]
        masks.append((m,plane[m].conj(),np.array([w,residual]),[int(left.sum()),int(right.sum())]))
    return masks
def extract(k):
    require(manifest(k)==json.loads(Path(f"results/manifest_{k}.json").read_text()),"fingerprint")
    side=(D/f"{k}.json").read_text()
    for key,value in [("EchoTime",.036),("RepetitionTime",3),("MagneticFieldStrength",3)]:
        require(float(re.search('"'+key+r'":\s*([\d.]+)',side)[1])==value,key)
    with gzip.open(D/f"{k}.nii.gz") as f:
        h=f.read(352)
        n,aff=header(h)
        duration=struct.unpack_from("<f",h,132)[0]
        require(abs(duration-.060)<1e-8,"unexpected slice duration")
        motion=np.loadtxt(D/f"{k}.1D")
        require(motion.shape==(n,6) and np.isfinite(motion).all(),"motion count")
        x,r=eeg(k,n)
        lab=stages(k,n)
        def read():
            raw=f.read(96*72*50*8)
            v=np.frombuffer(raw,dtype="<c8").reshape(50,72,96)
            require(np.isfinite(v).all(),"MRI missing")
            return v[Z]
        first=[read() for _ in range(16)]
        ref=np.mean(first,axis=0)
        rois=masks(ref)
        out=np.empty((n,len(Z),5))
        for i in range(n):
            v=first[i] if i<len(first) else read()
            for j,(mask,conj,w,counts) in enumerate(rois):
                a=v[j][mask]
                phi=np.angle(a*conj)
                out[i,j,:2]=w@phi
                out[i,j,2:4]=w@(np.abs(a)/np.abs(conj)-1.)
                out[i,j,4]=np.mean(abs(phi)>2.8)
        require(not f.read(1),"extra payload")
    np.savez_compressed(D/f"{k}.npz",roi=out,x=x,r=r[:n],lab=lab,motion=motion)
    qc=dict(run=k,stamp=RUN[k][1],volumes=n,triggers=len(r),ignored_tail_triggers=len(r)-n,
            eeg_samples=len(x),TR_s=3,TE_s=.036,trigger_spacing_samples=750,affine=aff.tolist(),
            slices=Z.tolist(),min_voxels_each_side=min(min(o[3]) for o in rois),
            near_wrap_fraction=float(out[:,:,4].mean()),n2=int(sum(lab==2)),n3=int(sum(lab==3)),
            slice_timing="code 5 and assumed axis 3, check companion magnitude header before interpretation",
            slice_duration_s=duration,declared_slice_axis=(h[39]>>4)&3)
    Path(f"results/qc_{k}.json").write_text(json.dumps(qc,indent=2)+"\n")
    print(qc)
if __name__=="__main__":
    for k in sys.argv[1:] or RUN: extract(k)
