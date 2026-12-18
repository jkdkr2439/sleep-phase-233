"""Audit C73 using stored phase samples before any reference adjustment."""
from mom4 import *
import judge as j
def residual(x,coord):
    return x-(coord@np.linalg.lstsq(coord,x.T,rcond=None)[0]).T
def direct(k,bank,frozen=None):
    ref=readref(k)
    sel,m,idx,bright,_=observation(k,ref)
    path=D/(k+"_observations.npz") if k[1]=="1" else Path("data")/(k[0]+"_front.npz")
    with np.load(path) as z:phase=z["phase"].astype(float)
    loc=np.stack(np.where(m));loc[0]+=Z[0]
    maps,common,_=allmaps(k,bank,loc)
    donors=[i+str(1-int(k[1])) for i in K] if frozen is not None else [k]
    grad=np.stack(np.gradient(ref['mag']),axis=-1)[Z]
    pos=0;rot=0.;sums=np.zeros((2,len(donors),3))
    for t,(mask,u,v,l,r) in enumerate(sel):
        w=l|r;sl=slice(pos,pos+w.sum());pos=sl.stop
        if t in (0,len(sel)-1):continue
        front=m[t]
        g=grad[t,front].astype(float)/ref['mag'][Z[t],front,None]
        X,groups=local_design(bright[:,sl].astype(float),g,l[w],r[w],*np.where(front))
        keep=nd.distance_transform_edt(mask)[front]>3
        if frozen is not None:keep &= common[sl]
        coord=np.column_stack([np.ones(w.sum()),u[w],v[w]])[keep]
        if len(coord)<4 or np.linalg.matrix_rank(coord)<3:continue
        hit=np.diff(idx)==1
        z=np.exp(1j*phase[:,sl][:,keep])
        y=(z[1:]*z[:-1].conj()).imag[hit]
        q=np.exp(1j*(phase[:,sl][:,keep]+np.pi/2))
        rot=max(rot,float(np.max(abs((q[1:]*q[:-1].conj()).imag[hit]-y))))
        y=residual(y,coord)
        dx=np.diff(X,axis=0)[hit].reshape(len(y),4,3)
        for i,src in enumerate(donors):
            slot=keys.index(src)+(len(keys) if frozen is not None else 0)
            v3=maps[slot,sl][keep]
            p=residual(np.einsum("tvc,vc->tv",dx[:,groups[keep]],v3),coord)
            for a,(obs,pred) in enumerate(((y-y.mean(0),p-p.mean(0)),(y,p))):
                last=(obs*pred).sum() if frozen is None else ((obs-frozen[src][a]*pred)**2).sum()
                sums[a,i]+=[(obs**2).sum(),(pred**2).sum(),last]
    require(rot<1e-12,"offset")
    return sums,rot
def run():
    start=time4();bank={k:refdata(k) for k in keys}
    old=read4("increments");gains={};errors={};native={};held={};summary={}
    for k in [i+s for i in K for s in "01"]:
        z,errors[k]=direct(k,bank)
        native[k]=z[:,0].tolist()
        gains[k]=(z[:,0,2]/z[:,0,1]).tolist()
        np.testing.assert_allclose(z[0,0],old['data'][k]['native'][1],rtol=1e-9)
        print("source",k,flush=True)
    for s in "01":
        scores=[]
        for i in K:
            k=i+s
            z,rot=direct(k,bank,gains)
            errors[k]=max(rot,errors[k])
            held[k]=z.tolist()
            scores.append(1-z[:,:,2]/z[:,:,0])
            print("test",k,flush=True)
        key=s+"from"+str(1-int(s))
        for label,M in zip(("centered","zero"),np.stack(scores,axis=1)):
            summary[key+"_"+label]=dict(matrix=M.tolist(),**j.summary(M))
            if label=="centered":
                np.testing.assert_allclose(M,old["results"][key+"_sin_delta_source"]["matrix"],atol=1e-10,rtol=0)
            r=summary[key+"_"+label]
            print(key,label,r['own'],r['wrong'],r['min_drop'],r['rank'])
    save4("direct",dict(start=start,end=time4(),code=sha4(__file__),errors=errors,gains=gains,native=native,held=held,
        results=summary,order="centered,zero. native DPC, held by donor DP(residual SSE)"))
if __name__=="__main__":run()
