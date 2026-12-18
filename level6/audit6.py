"""Sensitivity of real timing results to unmatched EEG. Separate from primary bridge."""
from bridge6 import *
import bridge6 as b
def all_offsets(y,energy,g2,signals):
    x=center(signals[5])
    denom=np.sqrt(np.sum(x*x*g2)*len(x)*sum(g2))
    corr=np.fft.ifft((np.fft.fft(y,axis=0)*np.conj(np.fft.fft(x,axis=0))).sum(axis=1)).real/denom
    for j in [0,1,len(x)//2,len(x)-1]:
        np.testing.assert_allclose(corr[j],np.sum(np.roll(x,j,axis=0)*y)/denom,atol=1e-14)
    return corr
def summary(obs,res):
    n=np.abs(np.array(obs));r=np.abs(np.array(res))
    return dict(n=len(n),attenuated=int(sum(r<n)),fraction=float(np.mean(r<n)),
        abs_before=float(n.mean()),abs_after=float(r.mean()),ratio=float(r.mean()/n.mean()))
def run():
    start=stamp();archive=read("bridge");orig=b.summarize
    bank={k:m.refdata(k) for k in m.keys}
    summaries=[];entries={};records=[];loo=[]
    for j,k in enumerate(K):
        offsets=[]
        def capture(*params):
            if len(offsets)<4:offsets.append(all_offsets(*params))
            return orig(*params)
        b.summarize=capture
        try:new=b.work(k,bank)
        finally:b.summarize=orig
        obs,pred,res,mag=offsets
        np.testing.assert_allclose(obs,pred+res,atol=1e-13)
        for name,x in zip(("observed","transport","residual","magnitude"),offsets):
            np.testing.assert_allclose(x[0],archive["run"][j]["observed_data"][name]["beta"],atol=1e-13)
        oo=new["observed_data"]["observed"];rr=new["observed_data"]["residual"]
        per={"circular":(obs[1:],res[1:]),"matched":(obs[:1],res[:1]),
            "lag":(np.delete(oo["lagged"],5),np.delete(rr["lagged"],5)),
            "swapped":(oo["swapped"],rr["swapped"])}
        entries[k]={}
        for key,(x,y) in per.items():
            entries[k][key]=summary(x,y);summaries.append(dict(person=k,control=key,**entries[k][key]))
            records.extend(dict(person=k,control=key,order=i,before=a,after=c) for i,(a,c) in enumerate(zip(x,y)))
        rows=[r for r in archive["run"] if r["person"]!=k]
        loo.append(dict(removed=k,**{key:pooled(rows,"observed_data",key) for key in ("observed","transport","residual")}))
    stats={}
    for key in per:
        rows=[q for q in records if q['control']==key]
        avg={z:float(np.mean([entries[k][key][z] for k in K])) for z in ("abs_before","abs_after","fraction")}
        avg["ratio"]=avg["abs_after"]/avg["abs_before"]
        stats[key]=dict(equal_people=avg,pooled=summary([r["before"] for r in rows],[r["after"] for r in rows]))
    save("audit",dict(start=start,end=stamp(),code=sha(__file__),results=stats,people=entries,omit_one=loo))
    table("attenuation",summaries);table("offsets",records)
    print(stats)
if __name__=="__main__":run()
