"""Timing test locked after A/B. Identical shifts across lags and slices."""
from pilot import *
def compare(x,y,blocks):
    # x already equals the contrast of standardized residuals.
    obs=float((x*y).mean())
    exact=len(blocks)==1
    draws=len(y) if exact else 9999
    rng=np.random.default_rng(233)
    ref=np.zeros(draws)
    for ix in blocks:
        rr=np.fft.irfft((np.fft.rfft(x[ix],axis=0).conj()*np.fft.rfft(y[ix],axis=0)).sum(axis=1),n=len(ix))/y.size
        ref+=rr if exact else rr[rng.integers(len(ix),size=draws)]
    if exact: require(abs(ref[0]-obs)<1e-10,"bad shifts")
    tail=(int(sum(ref>=obs-1e-12))+(not exact))/(draws+(not exact))
    return dict(delta=obs,upper_tail=tail,draws=draws,exact=exact,passes=bool(obs>0 and tail<.05))
def probe(k):
    with np.load(D/f"{k}.npz") as f: d=dict(f)
    keep=d["lab"]>0
    blocks=runs(keep)
    out={}
    for name,col,adjust in [("phase",0,False),("magnitude",2,False),("both_removed",1,True),("mag_both_removed",3,True)]:
        q=basis(d,keep,adjust)
        y=standardize(project(d["roi"][keep,:,col],q))
        def u(dt):
            return standardize(project(eeg_at(d,lag=dt),q))
        pos=(u(.1)+u(.25))/2
        neg=(u(-.1)+u(-.25))/2
        out[name]=dict(positive_minus_zero=compare(pos-u(0),y,blocks),
                       positive_minus_negative=compare(pos-neg,y,blocks))
    print(k,out["phase"]["positive_minus_zero"],"both",out["both_removed"]["positive_minus_zero"])
    return out
if __name__=="__main__":
    allruns={k:probe(k) for k in "ABCD"}
    passed=all(allruns[k]["phase"]["positive_minus_zero"]["passes"] for k in "CD")
    Path("results/transfer.json").write_text(json.dumps(dict(runs=allruns,criterion_met=passed),indent=2)+"\n")
