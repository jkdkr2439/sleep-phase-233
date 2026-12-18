"""Exploratory follow-up only. Same operator as pilot with a circular outcome."""
from predict import *
from sensors import zscore,sample
from circular import diff_phase
def check(k):
    with np.load(DATA/f"{k}.npz") as f:d=dict(f)
    with np.load(DATA/f"{k}_sensors.npz") as f:u=dict(f)
    q=d["lab"]>0
    ix=np.flatnonzero(q[1:]&q[:-1])+1
    c=diff_phase(k) if k in "EF" else np.load(DATA/f"{k}_circle.npy")
    vol=sample(d["x"],np.broadcast_to(d["r"][:,None]+9.,u["eeg"].shape))
    circ=c[:,:,0]
    def r(a,b):return float(np.mean(zscore(a)*zscore(b)))
    xp,xr=[u[ch] for ch in ["PULSEOX","RESPBELLOWS"]]
    yy=np.stack([delta(circ,ix),c[ix,:,2],delta(d["roi"][:,:,0],ix)],axis=-1)
    # Second column is a different estimator: increment of each voxel before spatial averaging.
    scores={}
    for shift in (0,-30,-15,15,30):
        scores[shift]=evaluate([delta(np.roll(v,shift//3,axis=0),ix) for v in (xp,xr)],yy,ix)["skill"]
    return dict(near_wrap_NREM=float(d["roi"][q,:,4].mean()),min_resultant=float(c[q,:,1].min()),
                circular_echo=r(circ[q],u["eeg"][q]),circular_volume=r(circ[q],vol[q]),
                raw_delta_r=r(yy[:,:,2],delta(u["eeg"],ix)),circular_delta_r=r(yy[:,:,0],delta(u["eeg"],ix)),
                voxel_delta_r=r(yy[:,:,1],delta(u["eeg"],ix)),
                skill_labels=["circular_diff","voxel_phase_increment","original"],shift_skill=scores)
if __name__=="__main__":
    out={}
    for k in "ABCDEF":
        out[k]=s=check(k)
        print(k,[round(v,5) for v in list(s.values())[:7]],np.round(s["shift_skill"][0],4),flush=True)
    save("robust.json",out)
