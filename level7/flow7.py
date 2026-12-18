"""Capacitated closed-circulation bound for one C91 scalar. SI phase per mm/s."""
from bind7 import *
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from time import perf_counter
C=GAMMA*M1*1e-3
MODES=("fluid","common","no_return","no_lateral","binary","shift","tissue")
def net(d,mode):
    require(mode in MODES,"unknown network")
    f=d.f
    if mode=="tissue":f=d.valid.astype(float)-f
    if mode=="binary":f=(f>0).astype(float)
    if mode=="shift":f=shift(d.f0,1,1)[1:-1][d.z]*d.valid
    H=np.pad(f,((1,1),(0,0),(0,0)))
    occ=np.maximum(H[:-1],H[1:])
    nodes=np.arange(occ.size).reshape(occ.shape)
    zcap=f*d.obs if mode=="no_return" else f
    ids=np.flatnonzero(zcap)
    src=[nodes[:-1].ravel()[ids]];end=[nodes[1:].ravel()[ids]]
    caps=[zcap.ravel()[ids]]
    if mode!="no_lateral":
        for ax,cut in enumerate(d.cut,1):
            a=occ.swapaxes(0,ax);u=nodes.swapaxes(0,ax)
            cap=np.minimum(a[:-1],a[1:])*.96
            if mode!="common":cap[cut-1]=0
            ok=cap>0
            src.append(u[:-1][ok]);end.append(u[1:][ok]);caps.append(cap[ok])
    cap=np.concatenate(caps);cost=np.zeros_like(cap)
    cost[:len(ids)]=d.coeff.ravel()[ids]
    i=np.concatenate(src);j=np.concatenate(end);ix=np.arange(len(i))
    B=coo_matrix((np.r_[np.ones(len(i)),-np.ones(len(i))],(np.r_[i,j],np.r_[ix,ix])),shape=(occ.size,len(i))).tocsc()
    return SimpleNamespace(B=B,cap=cap,cost=cost,f=f,ids=ids,i=i,j=j)

def maximize(B,cap,cost):
    if not np.any(cost):
        return np.zeros_like(cap),np.zeros(B.shape[0]),0
    unit=np.max(abs(cost));c=cost/unit
    r=linprog(-c,A_eq=B,b_eq=np.zeros(B.shape[0]),bounds=np.column_stack([-cap,cap]),
        method="highs-ds",options=dict(dual_feasibility_tolerance=1e-9,primal_feasibility_tolerance=1e-9))
    require(r.success,r.message)
    return r.x,-r.eqlin.marginals*unit,r.nit

def certify(B,cap,cost,q,p):
    div=float(abs(B@q).max(initial=0));gapcap=float((abs(q)-cap).max(initial=0))
    lo=float(cost@q);hi=float(cap@abs(cost-B.T@p))
    require(div<2e-8 and gapcap<2e-8 and abs(hi-lo)<1e-10 and lo>=-1e-12,"primal/dual mismatch")
    return dict(primal=lo,dual=hi,divergence=div,overrun=gapcap,gap=hi-lo)
def score(d,parts):
    # Reconstruct a complex signal per observed location and time, before spatial processing.
    # Sum of static and moving weights equals one. Local orientation signs carried by the witness.
    beta=lin=err=0.;maxangle=0.
    for j,mask in enumerate(d.obs):
        if not mask.any():continue
        y=np.ones((len(d.h),int(mask.sum())),complex)
        v=np.zeros_like(y.real)
        for weight,axial,fac in parts:
            f=weight[j,mask];u=axial[j,mask]
            a=C*fac*d.h[:,j,None]*np.divide(u,f,out=np.zeros_like(u),where=f>0)
            maxangle=max(maxangle,float(np.max(abs(a))))
            y+=f*(np.exp(1j*a)-1);v+=f*a
        p=d.pair;t=d.t[j,mask]
        actual=np.sin(np.angle(y[p+1]*y[p].conj()))
        linear=v[p+1]-v[p]
        x=d.x[:,j]
        beta+=x@(actual@t);lin+=x@(linear@t)
        err=max(err,float(np.max(abs(actual-linear))))
    den=len(d.pair)*d.n
    return dict(linear=float(lin/den),mixed=float(beta/den),max_local_error=err,max_angle=maxangle)
def solve(d,mode):
    start=perf_counter()
    n=net(d,mode);q,p,nit=maximize(n.B,n.cap,n.cost)
    check=certify(n.B,n.cap,n.cost,q,p)
    z=np.zeros(d.f.size);z[n.ids]=q[:len(n.ids)];z=z.reshape(d.f.shape)
    perf=C*check["primal"];bound=C*check["dual"]
    need=abs(d.beta)/perf if perf>1e-14 else None
    report=dict(person=d.k,mode=mode,target=d.beta,unit_beta=perf,upper=bound,critical_mm_s=need,
        free_upper=C*float(abs(n.cost)@n.cap),edges=len(q),vertical=len(n.ids),iterations=nit,**check)
    limit=.3 if mode=="tissue" else 1.
    fac=np.sign(d.beta)*min(limit,need if need is not None else limit)
    part=(n.f,z,fac)
    direct=score(d,[part])
    require(abs(direct["linear"]-fac*perf)<1e-11,"regression")
    report.update(limit=limit,sign=int(np.sign(d.beta)),chosen_speed=abs(fac),fits=bool(abs(d.beta)<=bound*limit+1e-13),
          seconds=round(perf_counter()-start,4),**direct)
    return report,(n.f,z,limit)
def grid(rows):
    for r in rows:
        for v in ((.1,.3,1.) if r["mode"]=="tissue" else (.1,1.,3.)):
            for factor in (0,.1,1.,10.):
                lo=r["unit_beta"]*v*factor;hi=r["upper"]*v*factor
                yield dict(person=r["person"],mode=r["mode"],moment_ratio=factor,speed_mm_s=v,
                    max_linear=lo,upper=hi,target=abs(r["target"]),decision=(
                        "excluded" if hi<abs(r["target"])-1e-12 else "witness" if lo>=abs(r["target"]) else "borderline"))
def run():
    start=stamp();refs=bank();rows=[];both=[]
    for k in K:
        d=bind(k,refs)
        require(d.pin==read("shape")["inputs"][K.index(k)],"C104 binding")
        parts=[];total=0.
        for mode in MODES:
            r,p=solve(d,mode);rows.append(r)
            print(k,mode,r["critical_mm_s"],r["fits"],r["seconds"],flush=True)
            if mode in ("fluid","tissue"):
                parts.append(p);total+=r["unit_beta"]*p[2]
        fac=d.beta/total
        require(abs(fac)<=1 or abs(d.beta)>total,"sign")
        applied=float(np.clip(fac,-1,1))
        direct=score(d,[(f,z,applied*v) for f,z,v in parts])
        require(abs(direct["linear"]-total*applied)<1e-11,"combined")
        both.append(dict(person=k,target=d.beta,maximum=total,signed_fraction=fac,attained=bool(abs(fac)<=1),**direct))
        save("progress",dict(completed=k,start=start,utc=stamp(),rows=rows,both=both))
    table("flow",rows);table("sensitivity",list(grid(rows)));table("joint",both)
    save("flow",dict(start=start,end=stamp(),code=digest(__file__),binding=digest(P/"shape.json"),C=C,rows=rows,both=both))
if __name__=="__main__":run()
