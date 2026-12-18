"""Post hoc phase wrapping diagnostics. Preserve original ROI and timing."""
from extract import *
from pilot import eeg_at,basis,runs,statistic
def diff_phase(k):
    with gzip.open(D/f"{k}.nii.gz") as f:
        n,_=header(f.read(352))
        def grab():
            return np.frombuffer(f.read(96*72*50*8),dtype="<c8").reshape(50,72,96)[Z]
        first=[grab() for _ in range(16)]
        rois=masks(np.mean(first,axis=0))
        prev=[None]*len(Z)
        out=np.zeros((n,len(Z),4))
        for i in range(n):
            v=first[i] if i<16 else grab()
            for j,(mask,conj,w,_) in enumerate(rois):
                a=v[j][mask]*conj
                unit=a/np.maximum(abs(a),1e-20)
                p=unit[w[0]>0].mean()
                m=unit[w[0]<0].mean()
                out[i,j,0]=np.angle(p*m.conjugate())
                out[i,j,1]=min(abs(p),abs(m))
                if i:
                    delta=np.angle(unit*prev[j].conj())
                    out[i,j,2:]=w@delta
                prev[j]=unit
        assert not f.read(1)
    np.save(D/f"{k}_circle.npy",out)
    return out
def summarize(k,calc=True):
    out=diff_phase(k) if calc else np.load(D/f"{k}_circle.npy")
    with np.load(D/f"{k}.npz") as f:d=dict(f)
    keep=d["lab"]>0
    q=basis(d,keep,False)
    x=eeg_at(d)
    blocks=runs(keep)
    def stat(z):return statistic(x,z[keep],q,blocks)
    info=dict(circular=stat(out[:,:,0]),unwrapped=stat(np.cumsum(out[:,:,2],axis=0)),
              min_resultant=float(out[keep,:,1].min()),
              near_wrap=float(d["roi"][keep,:,4].mean()))
    # Compare neighboring volumes only if both inside the same NREM stretch.
    ids=np.flatnonzero(keep)
    idx=np.flatnonzero(np.diff(ids)==1)+1
    inc=np.zeros_like(keep)
    inc[ids[idx]]=True
    dx=x[idx]-x[idx-1]
    for col,key in [(2,"increments"),(3,"plane_removed_increments")]:
        info[key]=statistic(dx,out[inc,:,col],basis(d,inc,False),runs(inc))
    print(k,{key:round(v["r"],5) if isinstance(v,dict) else round(v,5) for key,v in info.items()},flush=True)
    return info
if __name__=="__main__":
    result={}
    for k in "DABC":
        result[k]=summarize(k)
        Path("results/circular.tmp").write_text(json.dumps(result,indent=2)+"\n")
    Path("results/circular.tmp").replace("results/circular.json")
