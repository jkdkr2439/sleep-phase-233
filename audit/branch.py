"""Move only the coordinate cut in stored relative phase, without altering any observation."""
from sensors import *
from extract import masks
from predict import delta,evaluate
CUTS=np.arange(-180,180,45)
TAU=2*np.pi
def recode(phi,weight):
    # Every sample has just two possible representatives across these cuts.
    z=np.exp(1j*phi)
    zp=np.exp(1j*(phi+TAU))
    diff=float(np.max(np.abs(z-zp)))
    which=np.searchsorted(np.deg2rad(CUTS),phi,side="right")
    count=np.bincount(which,weights=weight,minlength=9).cumsum()[:8]
    signed=weight@phi+TAU*count
    return signed,diff
def audit(k):
    with np.load(DATA/f"{k}.npz") as f:d=dict(f)
    with np.load(DATA/f"{k}_sensors.npz") as f:u=dict(f)
    keep=d["lab"]>0
    ix=np.flatnonzero(keep[1:]&keep[:-1])+1
    volt=u["eeg"][keep]
    circ=np.load(DATA/f"{k}_circle.npy")[:,:,0]
    with gzip.open(DATA/f"{k}.nii.gz") as f:
        n,_=header(f.read(352))
        def frame():return np.frombuffer(f.read(50*72*96*8),"<c8").reshape(50,72,96)[Z]
        first=[frame() for _ in range(16)]
        rois=masks(np.mean(first,axis=0))
        out=np.zeros((n,len(Z),len(CUTS)))
        maxerr=0.
        check=0.
        for i in range(n):
            v=first[i] if i<16 else frame()
            if not keep[i]:continue
            for j,(mask,ref,w,_) in enumerate(rois):
                chosen=w[0]!=0
                phi=np.angle(v[j][mask][chosen]*ref[chosen]).astype(float)
                signed,err=recode(phi,w[0,chosen])
                out[i,j]=signed
                maxerr=max(err,maxerr)
                if j==0:
                    # Direct mean contrasts validate the cumulative-count implementation.
                    alt=phi[:,None]+TAU*(phi[:,None]<np.deg2rad(CUTS))
                    check=max(check,float(np.max(abs(signed-w[0,chosen]@alt))))
        require(not f.read(1),"payload")
    legacy_err=float(np.max(abs(out[keep,:,0]-d["roi"][keep,:,0])))
    require(maxerr<1e-12 and check<1e-10 and legacy_err<1e-10,"representation mismatch")
    terms=[delta(u[ch],ix) for ch in ("PULSEOX","RESPBELLOWS")]
    y=delta(out,ix)
    skill=evaluate(terms,y,ix)["skill"]
    r=np.mean(zscore(volt)[:,:,None]*zscore(out[keep]),axis=(0,1))
    info=dict(cut_deg=CUTS.tolist(),max_unit_complex_diff=maxerr,max_legacy_error=legacy_err,max_direct_check_error=check,
              arithmetic_phase_r=r.tolist(),arithmetic_prediction_skill=skill,
              circular_r=float(np.mean(zscore(volt)*zscore(circ[keep]))),
              circular_skill=evaluate(terms,delta(circ,ix)[:,:,None],ix)["skill"][0])
    print(k,np.round(skill,4),np.round(r,4),maxerr,legacy_err,flush=True)
    return info
if __name__=="__main__":
    for k in "EFD":save(f"branch_{k}.json",audit(k))
