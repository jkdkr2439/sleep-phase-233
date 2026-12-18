"""Sufficient statistics of cross-tile transport, with no fitting on destination outcomes."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from align4 import *
from scipy.ndimage import map_coordinates
import fields as prior
from level3.predict import local
from boundary import measured_grad
from itertools import product
def refdata(k):
    b=readref(k)
    v=b['first'].astype(complex)
    m=abs(v)>.35*np.percentile(abs(v[Z]),95)
    return measured_grad(v),nd.binary_erosion(m),np.array(read4("align_"+k)["H"])
def observation(k,b):
    sel,_,_=prior.g.design(b['ref'][Z].astype(complex))
    mask=np.zeros_like(b['mag'][Z],bool)
    for i,(z,u,v,l,r) in enumerate(sel):mask[i][z]=l|r
    if k[1]=="0":
        src=Path('data')/(k[0]+'_front.npz')
        require(sha4(src)==json.loads(Path("level3/evidence/front_"+k[0]+".json").read_text())['sha'],"front")
        with np.load(src) as z:
            idx=z['idx'];inten=z['intensity'];ph=z['phase'].astype(float)
            ph+=np.angle(b["ref"][Z][mask].astype(complex)*b['second'][Z][mask].conj())
    else:
        src=D/(k+"_observations.npz")
        require(sha4(src)==read4("input_"+k)["obs_sha"],"dynamic")
        with np.load(src) as z:
            require(np.array_equal(z["mask"],mask),"recipient cells")
            idx=z['idx'];inten=z['mag']/b['mag'][Z][mask]-1
            ph=z['phase'].astype(float)-np.angle(b['second'][Z][mask].astype(complex))
    require(idx.min()>=16 and np.all(np.diff(idx)>0) and np.isfinite(inten).all() and np.isfinite(ph).all(),"samples")
    return sel,mask,idx,inten,np.sin(ph)
def allmaps(k,bank,loc):
    # Transform source grid gradient covectors with the chain rule (units rad per recipient pitch).
    outputs=[];included=[]
    for arm in ('raw','aligned'):
        for source in keys:
            grad,support,H=bank[source]
            A=H@np.linalg.inv(bank[k][2]) if arm=="aligned" and source!=k else np.eye(4)
            pts=A[:3,:3]@loc+A[:3,3,None]
            ok=map_coordinates(support.astype(float),pts,order=1)>1-1e-7
            field=np.column_stack([map_coordinates(g,pts,order=1) for g in grad.transpose(3,0,1,2)])@A[:3,:3]
            outputs.append(field);included.append(ok)
    valid=np.stack(included)
    return np.stack(outputs),valid.all(0),valid.sum(1).tolist()
def setup(idx):
    folds=list(prior.g.folds(idx))
    adj=np.flatnonzero(np.diff(idx)==1)
    def ft(tr):return np.flatnonzero(np.isin(adj,tr)&np.isin(adj+1,tr))
    pairs=[(ft(tr),ft(te)) for tr,te in folds]
    for tr,te in pairs:
        require(len(tr)>5 and len(te)>0 and np.min(abs(idx[adj[tr],None]-idx[adj[te]]))>10,"difference split")
    return adj,folds,pairs
def local_design(intensity,G,left,right,x,y):
    tile=(x//4+y//4)%2;d=[];label=np.full(len(left),-1)
    for side in (left,right):
        for t in (0,1):
            src=side&(tile==t);dest=side&(tile!=t)
            require(src.sum()>=10 and not np.any(src&dest),"disjointness")
            label[dest]=len(d)
            d.append(-local(intensity[:,src],G[src],np.ones(src.sum()))[:,:3])
    require(label.min()>=0,"missing sector")
    return np.column_stack(d),label
def deplane(a,q):return a-(a@q)@q.T
def spatial(gradient,label,q):
    n,c,_=gradient.shape
    R=np.zeros((n,12,c))
    for i in range(4):
        w=label==i
        R[:,i*3:(i+1)*3,w]=gradient[:,w,:].transpose(0,2,1)
    return deplane(R,q)
def stats(design,target,rows,part,gram,flattened):
    x=design[part]-design[rows].mean(0)
    y=target[part]-target[rows].mean(0)
    yy=np.sum(y*y)
    pp=gram@(x.T@x).ravel()
    xy=flattened@(x.T@y).ravel()
    return np.column_stack([np.full(len(pp),yy),pp,xy])
def work(k,bank):
    start=time4();b=readref(k)
    sel,m,idx,bright,y=observation(k,b)
    adj,folds,pairs=setup(idx)
    grad=np.stack(np.gradient(b['mag']),axis=-1)[Z]
    loc=np.stack(np.where(m));loc[0]+=Z[0]
    maps,common,support=allmaps(k,bank,loc)
    names=[t+"_"+s for t in ("raw","aligned") for s in keys]
    n=len(names);out={};pos=0;coverage=[];motion=[];err=0.
    # One scalar trained independently on a source's own eligible support.
    native=np.zeros((2,3))
    similarity=np.zeros((n,3))
    for j,(mask,u,v,l,r) in enumerate(sel):
        w=l|r;sl=slice(pos,pos+w.sum());pos=sl.stop
        if j==0 or j==len(sel)-1:continue
        left,right=l[w],r[w]
        front=m[j];x1,x2=np.where(front)
        g=grad[j,front].astype(float)/b['mag'][Z[j],front,None]
        X,groups=local_design(bright[:,sl].astype(float),g,left,right,x1,x2)
        motion.append(np.linalg.norm(X.reshape(-1,3),axis=1))
        inner=nd.distance_transform_edt(mask)[front]>3
        keep=inner&common[sl]
        coord=np.column_stack([np.ones(len(left)),u[w],v[w]])
        def plane(ix):
            a=coord[ix]
            if len(a)<4 or np.linalg.matrix_rank(a)<3:return None
            return np.linalg.qr(a)[0]
        q0=plane(inner)
        if q0 is not None:
            own=maps[names.index("raw_"+k),sl][inner]
            W=spatial(own[None],groups[inner],q0)[0]
            p=X@W
            h=deplane(y[:,sl][:,inner],q0)
            for t,(target,guess) in enumerate([(h,p),(h[adj+1]-h[adj],p[adj+1]-p[adj])]):
                a=target-target.mean(0);c=guess-guess.mean(0)
                native[t]+=[np.sum(a*a),np.sum(c*c),np.sum(a*c)]
        q=plane(keep)
        coverage.append([int(Z[j]),int(inner.sum()),int(keep.sum()),q is not None])
        if q is None:continue
        Y=deplane(y[:,sl][:,keep],q)
        V=maps[:,sl][:,keep]
        ref=V[keys.index(k)];similarity[:,0]+=np.sum(ref*ref)
        similarity[:,1]+=np.sum(V*V,axis=(1,2))
        similarity[:,2]+=np.sum(V*ref,axis=(1,2))
        W=spatial(V,groups[keep],q)
        gram=(W@W.transpose(0,2,1)).reshape(n,-1);flat=W.reshape(n,-1)
        for arm,d,t,split in [("level",X,Y,folds),("diff",X[adj+1]-X[adj],Y[adj+1]-Y[adj],pairs),("shift",np.roll(X,10,axis=0),Y,folds)]:
            full=np.arange(len(t))
            S=out.setdefault(arm,np.zeros((9,n,3)))
            a=stats(d,t,full,full,gram,flat)
            S[0]+=a
            for i,(tr,te) in enumerate(split):
                S[1+2*i]+=stats(d,t,tr,tr,gram,flat)
                S[2+2*i]+=stats(d,t,tr,te,gram,flat)
            if len(coverage)<=3 or j==13:
                # Compare compressed formula to brute force on a nontrivial alternative.
                testp=d@W[-1];testp-=testp.mean(0);testy=t-t.mean(0)
                check=np.array([np.sum(testy**2),np.sum(testp**2),np.sum(testp*testy)])
                err=max(err,float(np.max(abs(check-a[-1])/(1+abs(check)))))
    cells=sum(r[2] for r in coverage if r[-1])
    require(cells>0 and err<1e-8 and pos==y.shape[1],"moment check")
    for t in out.values():
        require(np.max(abs(t[:,:n//2][:,keys.index(k)]-t[:,n//2:][:,keys.index(k)]))<1e-8,"self transform")
    save4("mom_"+k,dict(run=k,start=start,end=time4(),code=sha4(__file__),names=names,idx=idx.tolist(),
        usable_cells=cells,coverage=coverage,source_cells=support,adjacent=len(adj),min_gap=[int(np.min(abs(idx[tr,None]-idx[te]))) for tr,te in folds],
        movement_p50_p95_max=np.percentile(motion,[50,95,100]).tolist(),brute_relative_error=err,source_fit=native.tolist(),
        cosine=(similarity[:,2]/np.sqrt(similarity[:,0]*similarity[:,1])).tolist(),
        column_order=["target_energy","predictor_energy","inner_product"],moment_order="entire, then 4 train/test pairs, training-centered",
        stats={a:v.tolist() for a,v in out.items()}))
    print(k,len(idx),cells,round(float(native[0,2]/native[0,1]),4),err,flush=True)
if __name__=="__main__":
    bank={k:refdata(k) for k in keys}
    for k in sys.argv[1:] or [i+s for s in "01" for i in K]:work(k,bank)
