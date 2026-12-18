"""Sealed slabs with discrete continuity. No measured dynamic response used."""
from bridge6 import *
from scipy.fft import dctn,idctn
DX=.0025
DZ=.0024

def support(k,bank):
    key=k+"0"
    sel,_,_=m.prior.g.design(m.readref(key)["ref"][m.Z].astype(complex))
    mask=np.zeros((len(m.Z),72,96),bool)
    for j,(b,_,_,l,r) in enumerate(sel):mask[j][b]=l|r
    loc=np.stack(np.where(mask));loc[0]+=m.Z[0]
    _,common,_=m.allmaps(key,bank,loc)
    out=[];pos=0
    for j,(b,u,v,l,r) in enumerate(sel):
        w=l|r;sl=slice(pos,pos+w.sum());pos=sl.stop
        if j in (0,len(sel)-1):continue
        keep=(m.nd.distance_transform_edt(b)[mask[j]]>3)&common[sl]
        p,q=(a[keep] for a in np.where(mask[j]))
        a,c=u[w][keep],v[w][keep]
        X=np.column_stack((np.ones(len(p)),a,c))
        if len(p)<4 or np.linalg.matrix_rank(X)<3:out.append(None);continue
        dz=(m.Z[j]-25)*DZ-.035
        f=-a/(a*a+(c-.075)**2+dz**2)**1.5
        np.testing.assert_array_equal(a<0,l[w][keep])
        out.append((p,q,X,f))
    require(sum(len(r[0]) for r in out if r is not None)==m.read4("mom_"+key)["usable_cells"],"support")
    return out

def project(X,f,labels):
    Q=np.linalg.qr(X)[0]
    b=np.column_stack([labels==i for i in np.unique(labels)]).astype(float)
    W=b/np.sqrt(b.sum(0))
    t=f-Q@(Q.T@f)
    direct=t-W@(W.T@t)
    A=W.T@Q
    L,s,_=np.linalg.svd(A,full_matrices=True)
    rank=int((s>1e-11).sum())
    obstruction=W@L[:,rank:]
    missing=obstruction@(obstruction.T@t)
    best=t-missing
    adjustment=-Q@(np.linalg.pinv(A,rcond=1e-11)@(W.T@best))
    face=best+adjustment
    np.testing.assert_allclose(W.T@face,0.,atol=1e-9)
    seen=face-X@np.linalg.lstsq(X,face,rcond=None)[0]
    np.testing.assert_allclose(seen,best,atol=1e-9)
    require(abs(missing@direct)<1e-8*max(t@t,1.),"obstruction")
    return dict(raw=f-W@(W.T@f),target=t,direct=direct,face=face,adjustment=adjustment,
                missing=missing,seen=seen,rank=rank,groups=W.shape[1])

def solve(z):
    # Scaled outward divergence in each layer. First and last z faces are zero.
    a,b=z.shape[1:]
    rhs=-np.diff(np.pad(z,((1,1),(0,0),(0,0))),axis=0)*DX/DZ
    lam=sum(2-2*np.cos(np.pi*np.arange(n).reshape(shape)/n) for n,shape in [(a,(-1,1)),(b,(1,-1))])
    lam[0,0]=1.
    coef=dctn(rhs,axes=(1,2),norm="ortho")/lam
    coef[:,0,0]=0
    pot=idctn(coef,axes=(1,2),norm="ortho")
    x=-np.diff(pot,axis=1);y=-np.diff(pot,axis=2)
    div=np.diff(np.pad(x,((0,0),(1,1),(0,0))),axis=1)+np.diff(np.pad(y,((0,0),(0,0),(1,1))),axis=2)
    curl=np.diff(y,axis=1)-np.diff(x,axis=2)
    cost=float((x*x).sum()+(y*y).sum())
    np.testing.assert_allclose(cost,(pot*rhs).sum(),atol=1e-7,rtol=1e-9)
    require(np.max(abs(div-rhs))<1e-9*max(1.,np.max(abs(z))),"discrete continuity")
    return cost,float(np.max(abs(div-rhs))),float(np.max(abs(curl),initial=0.))

def process(data,mode):
    allp,allq=[np.concatenate([s[j] for s in data if s is not None]) for j in (0,1)]
    cut1=(min(allp)+max(allp)+1)//2
    cut2=(min(allq)+max(allq)+1)//2
    stack={};metrics=[];shapes=[]
    for j,item in enumerate(data):
        if item is None:continue
        p,q,X,f=item
        labels={"box":np.zeros_like(p),"sides":(X[:,1]<0).astype(int),
                "fixed":(p>=cut1).astype(int),"four":2*(p>=cut1)+(q>=cut2)}[mode]
        r=project(X,f,labels)
        for i in np.unique(labels):
            ix=labels==i
            stack.setdefault(int(i),[]).append((j,p[ix],q[ix],r["face"][ix]))
        t=r["target"]
        metrics.append([sum(a*a) for a in (f,r["raw"]-f,t,r["direct"]-t,r["adjustment"],r["missing"],
                                           r["seen"]-t,r["face"])])
        shapes.append((r["groups"],r["rank"]))
    raw,eraw,n,direct,adjust,missing,obs,face=np.sum(metrics,axis=0)
    costs=[];peak=0.
    for series in stack.values():
        row,col=[np.concatenate([s[j] for s in series]) for j in (1,2)]
        z=np.zeros((len(data),int(np.ptp(row))+1,int(np.ptp(col))+1))
        for j,p,q,v in series:z[j,p-row.min(),q-col.min()]=v
        costs.append(solve(z));peak=max(peak,float(np.max(abs(z))))
    cost,err,curl=zip(*costs)
    return dict(mode=mode,cells=len(allp),slices=len(shapes),cut_row=int(cut1),cut_col=int(cut2),
        obstructed_slices=sum(g>r for g,r in shapes),
        raw_rel=float(np.sqrt(eraw/raw)),target_rel=float(np.sqrt(direct/n)),
        lost_rel=float(np.sqrt(missing/n)),seen_rel=float(np.sqrt(obs/n)),
        adjustment_rel=float(np.sqrt(adjust/n)),transverse_over_axial=float(np.sqrt(sum(cost)/face)),
        div_over_peak=max(err)/peak,curl_over_peak=max(curl)/peak)

def run():
    start=stamp()
    bank={k:m.refdata(k) for k in m.keys}
    rows=[]
    for k in K:
        d=support(k,bank)
        for mode in ("box","sides","fixed","four"):
            row=dict(person=k,**process(d,mode));rows.append(row)
            print(k,mode,*[round(row[x],6) for x in ("raw_rel","target_rel","adjustment_rel","seen_rel","transverse_over_axial")])
    const=np.ones((1,4,4))
    try:solve(const)
    except (ValueError,AssertionError,RuntimeError):blocked=True
    else:blocked=False
    require(blocked,"constant z flux through sealed box")
    table("boundary",rows)
    save("boundary",dict(start=start,end=stamp(),code=sha(__file__),rows=rows,dx=DX,dz=DZ,constant_blocked=blocked,
        parent=sha("level4/evidence/direct.json"),scope="Point template on reference geometry only. Not an anatomy or human flow reconstruction."))
if __name__=="__main__":run()
