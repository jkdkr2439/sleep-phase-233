"""Conditional reconstruction. Only magnitude can leave the post-reference reader."""
from predict8 import *

def gate():
    seal=read("sealed")
    require(seal["ledger"]==digest(P/"forecasts.json"),"first lock")
    require(all(digest(file)==val for file,val in seal["code"].items()),"code changed")
    for a in read("forecasts")["rows"]:
        require(a["sha"]==sha4(D/(a["person"]+"_strict.npz")),"strict predictions")
    return seal
def load_forecast(a):
    with np.load(D/(a["person"]+"_strict.npz"),allow_pickle=False) as data:return dict(data)
def confirm(a):
    k=a["person"];img=dest(k,"image")
    require(sha4(img)==read("full")["hashes"][k]["image"]==read("selection")["chosen"][k]["sources"]["image"]["sha"],"image changed")
    require(sha4(dest(k,"prefix"))==read("prefix")["hashes"][k]["prefix"],"prefix identity")
    return img
def amplitude(path,a,idx,full):
    # Discard phase immediately. No target-valued logs or saved raw images.
    with gzip.open(path) as stream:
        n,_=extract.header(stream.read(352))
        require(n==a["frames"] and idx.min()>=16,"target window")
        require(hashlib.sha256(stream.read(16*VOL)).hexdigest()==a["prefix_raw"],"reference")
        values=np.empty((len(idx),int(full.sum())),float);pointer=0
        for j in range(16,n):
            buf=stream.read(VOL);require(len(buf)==VOL,"truncated")
            if pointer<len(idx) and idx[pointer]==j:
                values[pointer]=np.abs(np.frombuffer(buf,dtype="<c8").reshape(50,72,96)[Z[1:-1]][full])
                pointer+=1
        require(not stream.read(1) and pointer==len(idx) and np.isfinite(values).all(),"length")
    return values
def derive(a):
    k=a["person"];path=confirm(a)
    d=load_forecast(a)
    _,_,ref,mag,first,_=reference(k)
    s,obs,t,Q=geometry(ref)
    np.testing.assert_array_equal(obs,d["obs"])
    np.testing.assert_allclose(t,d["t"],rtol=0,atol=1e-11)
    full=np.zeros_like(obs)
    for j,(base,u,v,l,r) in enumerate(s[1:-1]):full[j,base]=l|r
    mag0=mag[Z[1:-1]].astype(float)
    bright=amplitude(path,a,d["idx"],full)/mag0[full]-1.
    G=np.stack(np.gradient(mag),axis=-1)[Z[1:-1]]
    grad=m.measured_grad(first.astype(complex))[Z[1:-1]]
    pos=0;pred=[];neg=[];p=d["p"]
    for j,(base,u,v,l,r) in enumerate(s[1:-1]):
        front=full[j];w=l|r
        chunk=bright[:,pos:pos+w.sum()];pos+=w.sum()
        if not obs[j].any():continue
        g=G[j,front]/mag0[j,front,None]
        design,label=m.local_design(chunk,g,l[w],r[w],*np.where(front))
        valid=obs[j,front]
        step=design[p+1]-design[p]
        for destlist,field in [(pred,grad[j]),(neg,grad[j,::-1])]:
            W=m.spatial(field[obs[j]][None],label[valid],Q[j])[0]
            value=step@W
            direct=np.einsum("tvc,vc->tv",step.reshape(len(p),4,3)[:,label[valid]],field[obs[j]])
            np.testing.assert_allclose(value,deplane(direct,Q[j]),rtol=0,atol=1e-10)
            destlist.append(a["fixed_gain"]*value)
    require(pos==bright.shape[1],"front")
    out=D/(k+"_transport.npz")
    require(not out.exists(),"already present")
    np.savez(out,transport=np.column_stack(pred),mirror=np.column_stack(neg))
    return dict(person=k,sha=sha4(out),parent=a["sha"],samples=len(p)*int(obs.sum()))
def run():
    gate();start=now();rows=[]
    for a in read("forecasts")["rows"]:
        k=a["person"];name="transport_"+k
        if not (P/(name+".json")).exists():save(name,derive(a))
        rec=read(name)
        require(sha4(D/(k+"_transport.npz"))==rec["sha"] and rec["parent"]==a["sha"],"ledger")
        rows.append(rec);print("secondary frozen",k,flush=True)
    save("conditional",dict(start=start,end=now(),rows=rows,seal=digest(P/"sealed.json"),raw=digest(P/"full.json")))
if __name__=="__main__":run()
