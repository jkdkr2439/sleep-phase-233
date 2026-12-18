"""Static boundary model and no-free-parameter transport diagnostics."""
from fields import *
def phasegrad(f):
    # d arg(1-f + f exp(i delta)) / df
    den=1-2*f*(1-f)*(1-np.cos(.2))
    return np.stack(np.gradient(f),axis=-1)*np.sin(.2)/den[...,None]
def measured_grad(ref):
    r=ref/np.maximum(abs(ref),1e-16)
    return np.stack([.5*(np.angle(np.roll(r,-1,i)*r.conj())+
                       np.angle(r*np.roll(r,1,i).conj())) for i in range(3)],axis=-1)
def irreducible(x,q):
    return x-(x@q)@q.T
def summary(row):
    Y,P,T=row
    return dict(target_energy=Y,prediction_energy=P,cross=T,skill=(2*T-P)/Y,
        reverse=(-2*T-P)/Y,correlation=T/(Y*P)**.5 if P>0 else None,
        diagnostic_gain=T/P if P else None,diagnostic_max=T*T/(P*Y) if P else 0.)
def main(k):
    start=now()
    ref,mag,aff=template(k)
    sel,_,_=g.design(ref[Z]);mask=np.stack([v[0] for v in sel])
    src=D/(k+"_front.npz")
    require(sha(src)==read("front_"+k)["sha"],"hash")
    with np.load(src) as z:idx=z['idx'];phase=z['phase']
    mo=np.loadtxt(D/(k+".1D"))
    dis=mo[idx,3:]-mo[:16,3:].mean(0)
    ras=dis[:,[1,2,0]]*np.array([-1,-1,1])
    shift=np.linalg.solve(aff[:,:3],ras.T).T[:,::-1]
    adj=np.flatnonzero(np.diff(idx)==1)
    fractions={}
    for key in KEYS:
        with np.load(D/(key+"_struct.npz")) as h:fractions[key]=h["f"]
    fractions["mirror"]=fractions[k][:,::-1,:]
    grad={n:phasegrad(f) for n,f in fractions.items()}
    grad["template"]=measured_grad(ref[Z])
    ledger={name:np.zeros((2,3)) for name in grad}
    rows=[];pos=0;count=0;per=[];nflip=0;nsame=0;nanti=0
    for j,(m,x,y,l,r) in enumerate(sel):
        w=l|r
        sl=phase[:,pos:pos+w.sum()].astype(float);pos+=w.sum()
        if j==0 or j==len(sel)-1:continue
        full=np.zeros_like(m)
        full[m]=w
        center=full&(nd.distance_transform_edt(m)>3)
        keep=center[full];count+=int(keep.sum())
        mat=np.column_stack([np.ones(keep.sum()),x[w][keep],y[w][keep]])
        require(keep.sum()>3 and np.linalg.matrix_rank(mat)==3,"coverage")
        q=np.linalg.qr(mat)[0]
        a=g.center(irreducible(np.sin(sl[:,keep]),q))
        for key,h in grad.items():
            # Positive motion column means source sampled at positive displacement.
            p=g.center(irreducible(shift@h[j,center].T,q))
            for i,(yy,pp) in enumerate([(a,p),(g.center(a[adj+1]-a[adj]),g.center(p[adj+1]-p[adj]))]):
                ledger[key][i]+=[np.sum(yy*yy),np.sum(pp*pp),np.sum(yy*pp)]
        f=fractions[k][j];d=grad[k][j,:,:,1]
        z1,z2=np.where(center[2:-2]&center[:-4]&center[4:]&
           (f[2:-2]>f[:-4]+.2)&(f[2:-2]>f[4:]+.2)&(d[:-4]>0)&(d[4:]<0))
        p=np.zeros_like(m,dtype=int);p[center]=np.arange(keep.sum())
        lo=p[z1,z2];hi=p[z1+4,z2]
        b=g.center(shift[:,1])@a/np.sum(g.center(shift[:,1])**2)
        nflip+=int((b[lo]*b[hi]<0).sum())
        nsame+=int(((b[lo]>0)&(b[hi]<0)).sum())
        nanti+=int(((b[lo]<0)&(b[hi]>0)).sum())
        per.append(dict(slice=int(Z[j]),pairs=len(lo),opposed=int((b[lo]*b[hi]<0).sum())))
        if len(lo):rows.append(np.column_stack([b[lo],b[hi],d[z1,z2],d[z1+4,z2]]))
    walls=np.vstack(rows)
    metrics={key:dict(level=summary(v[0]),diff=summary(v[1])) for key,v in ledger.items()}
    out=dict(start=start,end=now(),run=k,cells=count,maximum_norm_vox=float(np.max(np.linalg.norm(shift,axis=1))),
        over_half_voxel=int((np.linalg.norm(shift,axis=1)>.5).sum()),frames=len(idx),
        pairs=len(walls),opposed=nflip,matched=nsame,opposite=nanti,
        mean_response_per_voxel_left_low_high_then_ideal=walls.mean(0).tolist(),slices=per,
        scores=metrics,code=sha(Path(__file__)))
    require(nsame+nanti==nflip,"sign split")
    save("boundary_"+k,out)
    print(k,count,len(walls),nflip,nsame,round(out["maximum_norm_vox"],4),
        [round(metrics[t][p]["skill"]*100,5) for t in [k,"template"] for p in ["level","diff"]],flush=True)
if __name__=="__main__":
    for k in sys.argv[1:] or KEYS:main(k)
