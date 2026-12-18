"""Store compressed front-only observations under ignored data. No dynamic selection."""
from register import *
sys.path.insert(0,str(Path.cwd()/"alternative"))
import geometry as g
def extract(k):
    start=now()
    path=D/(k+".nii.gz")
    meta=g.load("regions_"+k)
    require(sha(path)==meta["pins"][path.name],"complex")
    with np.load(g.paths(k)) as f:o=dict(f)
    require(meta["cache"]=={z:hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest() for z,x in o.items()},"cache")
    ref,mag,aff=template(k)
    sel,_,support=g.design(ref[Z])
    require(support==meta['support'],"support")
    m=np.zeros(ref[Z].shape,dtype=bool)
    for j,(mask,u,v,l,r) in enumerate(sel):m[j][mask]=l|r
    keep=o["keep"];a=ref[Z][m];h=mag[Z][m]
    require(keep.min()>=16 and np.min(abs(a))>0 and np.min(h)>0,"time or template")
    ph=np.empty((len(keep),len(a)),np.float32)
    intensity=np.empty_like(ph)
    with gzip.open(path) as f:
        n,_=header(f.read(352))
        l=0
        for i in range(n):
            b=f.read(50*72*96*8)
            if l>=len(keep) or i!=keep[l]:continue
            x=np.frombuffer(b,dtype="<c8").reshape(50,72,96)[Z][m].astype(complex)
            y=x*a.conj()
            ph[l]=np.angle(y)
            intensity[l]=abs(x)/h-1
            l+=1
        require(l==len(keep) and not f.read(1),"missing")
    error=0.;pos=0
    for mask,u,v,l,r in sel:
        w=l|r; z=np.exp(1j*ph[:,pos:pos+w.sum()].astype(float));pos+=w.sum()
        v=z[:,r[w]].mean(1)*z[:,l[w]].mean(1).conj()
        j=np.searchsorted(np.cumsum(m.sum((1,2))),pos)
        error=max(error,float(np.max(abs(v.imag/abs(v)-o['target'][:,j]))))
    require(error<1e-6 and np.isfinite(intensity).all(),"C43 observation mismatch")
    dst=D/(k+"_front.npz")
    np.savez(dst,phase=ph,intensity=intensity,idx=keep)
    save("front_"+k,dict(start=start,end=now(),frames=len(keep),cells=len(a),error=error,sha=sha(dst),
        source=meta["pins"][path.name],code=sha(Path(__file__))))
    print(k,len(keep),len(a),error,flush=True)
if __name__=="__main__":
    for k in sys.argv[1:] or "ABCDEF":extract(k)
