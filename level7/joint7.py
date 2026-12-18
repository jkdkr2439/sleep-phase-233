"""LP for matching shape AND coefficient on native support, two separate networks."""
from flow7 import *
from scipy.sparse import block_diag,hstack,vstack,csr_matrix
from copy import copy
from dual7 import faster

def projection(d):
    rows=[]
    for item in d.slices:
        if item is not None:rows.append(np.linalg.qr(item[2])[0])
    return block_diag(rows,format="csr")

def observe(obs,n):
    ids=np.flatnonzero(obs)
    ix=np.full(obs.size,-1);ix[ids]=np.arange(len(ids))
    j=ix[n.ids];keep=np.flatnonzero(j>=0)
    return coo_matrix((np.ones(len(keep)),(j[keep],keep)),shape=(len(ids),len(n.cap))).tocsr()

def joint(d,scale):
    start=perf_counter()
    d=copy(d);d.f=d.f*scale
    nets=[net(d,k) for k in ("fluid","tissue")]
    limits=[1.,.3]
    cap=np.concatenate([n.cap*v for n,v in zip(nets,limits)])
    Q=projection(d);t=d.t[d.obs]
    H=hstack([observe(d.obs,n) for n in nets],format="csr")
    B=block_diag([n.B for n in nets],format="csr")
    # Bq=0 and Hq-Qb-alpha*t=0. All coefficients and alpha are free.
    A=vstack([hstack([B,csr_matrix((B.shape[0],Q.shape[1]+1))]),hstack([H,-Q,-t[:,None]])],format="csc")
    cost=np.zeros(A.shape[1]);cost[-1]=-1.
    res=faster(A,cap,cost)
    q=res.x[:len(cap)];alpha=float(res.x[-1])
    rc=cost-A.T@res.eqlin.marginals
    dual=float(cap@abs(rc[:len(cap)]))
    station=float(abs(rc[len(cap):]).max())
    seen=H@q;seen-=Q@(Q.T@seen)
    err=float(abs(seen-alpha*t).max())
    leak=float(abs(B@q).max());over=float(max(abs(q)-cap))
    require(max(station,err,leak,over,abs(alpha-dual))<1e-6,"joint primal/dual")
    needed=abs(d.beta)*d.peak/(C*d.rms)
    gain=np.sign(d.beta)*min(1.,needed/alpha) if alpha>1e-10 else 0.
    parts=[];i=0
    for n in nets:
        z=np.zeros(d.obs.size);z[n.ids]=q[i:i+len(n.ids)]
        i+=len(n.cap);parts.append((n.f,z.reshape(d.obs.shape),gain))
    result=score(d,parts)
    require(abs(result["linear"]-gain*alpha*C*d.rms/d.peak)<1e-10,"EEG check")
    return dict(person=d.k,scale=scale,needed=needed,maximum=alpha,dual=dual,station=station,
        residual=err,div=leak,overrun=max(0.,over),saturated=int(np.sum(d.f[d.obs]==1)),
        feasible=bool(needed<=alpha+1e-8),seconds=round(perf_counter()-start,3),**result)
def run():
    start=stamp();refs=bank();rows=[]
    for scale in [1.,.95]:
        for k in K:
            d=bind(k,refs)
            require(d.pin==read("shape")["inputs"][K.index(k)],"binding")
            a=joint(d,scale)
            print(k,scale,a["needed"],a["maximum"],a["feasible"],a["seconds"],flush=True)
            rows.append(a);table("dual_pattern",rows)
    save("pattern",dict(start=start,end=stamp(),code=digest(__file__),parent=digest(P/"flow.json"),rows=rows))
if __name__=="__main__":run()
