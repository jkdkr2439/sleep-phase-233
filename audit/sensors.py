"""Fixed-layout read of the four verified BioPac streams. No external reader executed."""
from identity import *
import numpy as np,struct,gzip
from scipy.signal import butter,resample_poly,sosfiltfilt
from extract import Z,markers,header
from pilot import eeg_at
def checked(name):
    path=DATA/name
    filename="held_identity.json" if name[0] in ("E","F") and name[1]=="." else "identity.json"
    entry=next(row for row in json.loads((OUT/filename).read_text())["entries"] if row["file"]==name)
    require(entry["full_match"] and checksum(path)==entry["remote_sha256"],"release mismatch "+name)
    return path
def read_bio(k):
    with checked(k+".svd").open("rb") as f:
        h=f.read(203)
        require(np.allclose(struct.unpack_from("<4f",h),[0.,1.,8.,11.4]),"not expected SVD")
        # head2 length includes its count field. Its last index is the second object.
        count,b1,b2=struct.unpack_from("<3q",h,32)
        base=32+8*count
        require(count==3 and struct.unpack_from("<q",h,base)[0]==8,"SVD versions")
        sizes=struct.unpack_from("<7I",h,108)
        names=[]
        start=136
        for size in sizes:
            names.append(h[start:start+size].decode("ascii"))
            start+=size
        require(start==203 and names[:5]==["MRTRIGGER","CRYOPUMP","PULSEOX","ANALOG","RESPBELLOWS"],"unknown BioPac channels")
        signals={}
        for ch in names:
            tag,dim,n=struct.unpack("<3q",f.read(24))
            require((tag,dim)==(4,1) and 0<n<3000000,"unexpected waveform layout")
            arr=np.fromfile(f,dtype="<f4",count=n)
            require(len(arr)==n and np.all(np.isfinite(arr)),"missing waveform")
            signals[ch]=arr
        require(f.tell()==base+b1 and len(set(map(len,signals.values())))==1,"BioPac size")
        meta=f.read(b2)
        require(b"SAMPLING_FREQUENCY_HZ" in meta and struct.unpack("<d",meta[-8:])[0]==1000 and not f.read(1),"sample rate mismatch")
    return signals
def align(k,d,s):
    n=len(d["r"])
    r=markers(k,n)
    require(np.array_equal(r[:n],d["r"]),"cache differs from markers")
    counts={}
    candidates=[]
    for name,x in s.items():
        rising=np.flatnonzero((x[:-1]<=2)&(x[1:]>2))+1
        counts[name]=len(rising)
        if len(rising)==len(r) and max(abs(np.diff(rising)-3000))<=2:
            candidates.append((name,rising))
    require(len(candidates)==1,"ambiguous trigger source")
    name,t=candidates[0]
    cut=int(.4*len(t))
    a,b=np.polyfit(t[:cut],4.*r[:cut],1)
    err=a*t[cut:]+b-r[cut:]*4.
    info=dict(trigger_counts=counts,used=name,eeg_count=len(r),fit_n=cut,test_n=len(err),
              scale=float(a),offset_ms=float(b),late_max_ms=float(np.max(abs(err))),
              late_median_ms=float(np.median(abs(err))),first_interval_ms=int(t[1]-t[0]),
              drift_from_3s_grid_ms=int(t[-1]-t[0]-3000*(len(t)-1)))
    return a,b,info
def paired(k):
    with gzip.open(DATA/f"{k}.nii.gz") as f,gzip.open(checked(k+".mag.gz")) as g:
        h=f.read(352)
        m=g.read(352)
    n,aff=header(h)
    out={}
    for key,t in [("complex",h),("magnitude",m)]:
        out[key]=dict(axis=(t[39]>>4)&3,order=t[122],duration_s=struct.unpack_from("<f",t,132)[0],
                      slice_start=struct.unpack_from("<h",t,74)[0],slice_end=struct.unpack_from("<h",t,120)[0],
                      repetition_s=struct.unpack_from("<f",t,92)[0])
        require(t[40:50]==h[40:50] and t[123]==10 and t[122]==5 and t[92:96]==h[92:96] and
                abs(out[key]["duration_s"]-.06)<1e-8 and out[key]["slice_start"]==0 and out[key]["slice_end"]==49,"paired timing")
    require(out["magnitude"]["axis"]==3 and h[280:328]==m[280:328] and struct.unpack_from("<h",m,254)[0]>0,"paired axes")
    out["same_sform"]=True
    out["volumes"]=n
    return out
def sample(x,ts):
    require(ts.min()>=0 and ts.max()<=len(x)-1,"extrapolation")
    return np.interp(ts,np.arange(len(x)),x)
def zscore(a):
    require(np.all(np.std(a,axis=0)>0),"constant channel")
    return (a-a.mean(axis=0))/a.std(axis=0)
def build(k,report_root=ROOT):
    with np.load(DATA/f"{k}.npz") as f:d=dict(f)
    s=read_bio(k)
    a,b,clock=align(k,d,s)
    meta=paired(k)
    require(clock["late_max_ms"]<5. and meta["volumes"]==len(d["r"]),"clock gate")
    keep=d["lab"]>0
    ranks=np.argsort(np.r_[1:50:2,0:50:2])[Z]
    tr=d["r"][:,None]*4.
    start=tr+ranks[None,:]*60.
    t=start+36.
    interp=lambda offsets:sample(d["x"],offsets*.25)
    eeg=interp(t)
    vol=interp(np.broadcast_to(tr+36.,t.shape))
    from_0_to_te=np.mean([interp(start+dt) for dt in np.arange(0,36,2)+1],axis=0)
    variants={"C9_rounded":eeg_at(d),"midpoint":interp(start+18.)[keep],"echo":eeg[keep],
              "echo_interval_mean":from_0_to_te[keep],"volume_only":vol[keep]}
    table={}
    for label,v in variants.items():
        table[label]=dict(phase_r=float(np.mean(zscore(v)*zscore(d["roi"][keep,:,0]))),
                          magnitude_r=float(np.mean(zscore(v)*zscore(d["roi"][keep,:,2]))),
                          corr_to_echo=float(np.mean(zscore(v)*zscore(eeg[keep]))),
                          opposite_sign=int((v*eeg[keep]<0).sum()),ties=int((v*eeg[keep]==0).sum()),samples=v.size)
    orig=json.loads((report_root/"results"/f"pilot_{k}.json").read_text())["statistics"]["phase"]["r"]
    require(abs(table["C9_rounded"]["phase_r"]-orig)<1e-12,"prior primary not reproduced")
    channels={}
    for name,lo,hi in [("PULSEOX",.5,3.),("RESPBELLOWS",.05,.6)]:
        down=resample_poly(s[name].astype(float),1,20)
        w=sosfiltfilt(butter(3,[lo,hi],fs=50,btype="bandpass",output="sos"),down)
        idx=(t-b)/a/20
        channels[name]=np.stack([sample(w,idx),sample(np.gradient(w)*50,idx)],axis=-1)
    np.savez(DATA/f"{k}_sensors.npz",eeg=eeg,**channels)
    return dict(clock=clock,headers=meta,variants=table)
if __name__=="__main__":
    out={}
    for k in RUN:
        out[k]=u=build(k)
        print(k,u["clock"],[(v,round(w["phase_r"],5),round(w["opposite_sign"]/w["samples"],3)) for v,w in u["variants"].items()])
    save("sensors.json",out)
