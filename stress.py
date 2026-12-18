"""Post hoc controlled additive ramp in phase coordinates, conditional on observed masks.
Assumes local no wrapping. Each slice is normalized to one unit of right minus left contrast.
"""
import gzip,json
import numpy as np
from extract import D,header,masks,Z,Path
from pilot import standardize,eeg_at,basis,runs,statistic
def ramp(k):
    with gzip.open(D/f"{k}.nii.gz") as f:
        header(f.read(352))
        buf=f.read(16*50*72*96*8)
        ref=np.frombuffer(buf,dtype="<c8").reshape(16,50,72,96)[:,Z].mean(axis=0)
    out=[]
    for m,_,w,_ in masks(ref):
        coord=-np.where(m)[0].astype(float)*2.5 # mm, nominal left-right grid
        span=float(w[0]@coord)
        vec=(coord-coord.mean())/span
        out.append([span,*list(w@vec)])
    return np.array(out)
def test(k):
    with np.load(D/f"{k}.npz") as f: d=dict(f)
    keep=d["lab"]>0
    q=basis(d,keep,False)
    x=eeg_at(d)
    a=ramp(k)
    assert np.max(abs(a[:,1]-1))<1e-10 and np.max(abs(a[:,2]))<1e-10
    y=d["roi"][keep,:,:2]
    info=dict(max_residual_gain=float(max(abs(a[:,2]))),median_span_mm=float(np.median(a[:,0])),
        median_empirical_contrast_sd_mrad=float(1000*np.median(y[:,:,0].std(axis=0))),cases=[])
    for strength in (-1.,0.,.1,1.,5.):
        inject=standardize(x)*strength*.001
        raw=statistic(x,y[:,:,0]+inject*a[:,1],q,runs(keep))
        ctrl=statistic(x,y[:,:,1]+inject*a[:,2],q,runs(keep))
        info["cases"].append(dict(mrad_per_sd=strength,phase=raw,plane_removed=ctrl))
    print(k,round(info["median_empirical_contrast_sd_mrad"],2),[(i["mrad_per_sd"],round(i["phase"]["r"],4),round(i["plane_removed"]["r"],4)) for i in info["cases"]])
    return info
if __name__=="__main__":
    Path("results/ramp.json").write_text(json.dumps({k:test(k) for k in "ABCD"},indent=2)+"\n")
