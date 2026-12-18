"""Post hoc decomposition. Held-out predictions are not causal estimates."""
from predict import *
def diagnostic(k):
    with np.load(DATA/f"{k}.npz") as f:d=dict(f)
    with np.load(DATA/f"{k}_sensors.npz") as f:u=dict(f)
    keep=d["lab"]>0
    i=np.flatnonzero(keep[1:]&keep[:-1])+1
    eeg=delta(u["eeg"],i)
    y=delta(d["roi"][:,:,0],i)
    x=np.concatenate([delta(u[key],i) for key in ["PULSEOX","RESPBELLOWS"]],axis=2)
    pred=np.empty_like(y)
    base=np.empty_like(y)
    foldscale=np.empty_like(y)
    for tr,te in folds(i):
        for j in range(y.shape[1]):
            design=np.c_[np.ones(len(i)),x[:,j]]
            w=np.linalg.lstsq(design[tr],y[tr,j],rcond=None)[0]
            base[te,j]=y[tr,j].mean()
            foldscale[te,j]=y[tr,j].std()
            pred[te,j]=design[te]@w
    skill=1-np.sum(((y-pred)/foldscale)**2)/np.sum(((y-base)/foldscale)**2)
    ref=json.loads((OUT/("predict.json" if k in "ABCD" else f"held_prediction_{k}.json")).read_text())
    if k in "ABCD":ref=ref[k]
    require(abs(skill-ref["models"]["phys"]["skill"][0])<1e-10,"independent fit mismatch")
    zero=lambda a:(a-a.mean(0))/a.std(0)
    def part(v):
        return float(np.mean(zero(eeg)*(v-v.mean(0))/y.std(0)))
    obs=part(y)
    device=part(pred-base)
    other=part(y-(pred-base))
    require(abs(device+other-obs)<1e-12,"decomposition")
    return dict(phase_change_corr=obs,predicted_over_baseline_component=device,
                residual_component=other,recomputed_skill=float(skill))
if __name__=="__main__":
    res={k:diagnostic(k) for k in "ABCDEF"}
    save("diagnostic.json",res)
    print(res)
