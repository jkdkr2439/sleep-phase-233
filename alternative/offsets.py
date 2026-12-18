"""Secondary offset correction, preserving C34. No EEG used in prediction."""
from score import *
def recheck(k):
    meta=load("regions_"+k)
    with np.load(paths(k)) as f:o=dict(f)
    require(meta["cache"]=={key:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for key,v in o.items()},"cache")
    idx=o["keep"]
    d,e,phys,mo,time,clock=sensors(k)
    y=o["target"];r=o["prediction"]
    Y=np.stack((o["sx"],o["sy"]),axis=2)
    methods=dict(pulse=phys[idx],motion=mo[idx],combined=np.concatenate([phys,mo],axis=2)[idx])
    preds={t:np.zeros_like(y) for t in ["mean","spatial","gain"]+list(methods)}
    report=[]
    for tr,te in folds(idx):
        av=y[tr].mean(0)
        rv=r[tr].mean(0)
        gain=float(np.sum((r[tr]-rv)*(y[tr]-av))/np.sum((r[tr]-rv)**2))
        preds["mean"][te]=av
        preds["spatial"][te]=av+(r[te]-rv)
        preds["gain"][te]=av+gain*(r[te]-rv)
        for name,X in methods.items():
            z=(X-X[tr].mean(0))/X[tr].std(0)
            for j in range(X.shape[1]):
                coef,_,rank,_=np.linalg.lstsq(z[tr,j],center(Y[tr,j]),rcond=None)
                require(rank==X.shape[-1],"rank")
                p=z[te,j]@coef
                preds[name][te,j]=av[j]+p[:,0]*o["sep_x"][te,j]+p[:,1]*o["sep_y"][te,j]
        report.append(dict(start=int(idx[te[0]]),last=int(idx[te[-1]]),gain=gain,
            loss={name:float(np.sum((y[te]-p[te])**2)) for name,p in preds.items()}))
    den=float(np.sum((y-preds["mean"])**2))
    info={}
    for name,p in preds.items():
        info[name]=dict(skill=1-float(np.sum((y-p)**2))/den,
            predicted_beta=beta(e[idx],p),residual_beta=beta(e[idx],y-p))
    v=load("score_"+k)
    info["spatial"]["raw_ramp_skill"]=v["spatial"]["skill"]
    z=dict(metadata="trained intercept plus first-order prediction for sensors, full phasor for spatial",
      run=k,methods=info,folds=report,measured_beta=beta(e[idx],y),baseline_loss=den)
    save("offset_"+k,z)
    print(k,[round(a["skill"],4) for a in info.values()],flush=True)
if __name__=="__main__":
    for k in "ABCDEF":recheck(k)
