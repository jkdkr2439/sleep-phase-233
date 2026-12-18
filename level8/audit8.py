"""Independent post-reveal verifier. No parameter estimates, no changes to verdict."""
from score8 import *
import csv
from io import StringIO

def independent_y(a,d):
    path=confirm(a)
    keep=d["idx"]
    left=np.where(keep[1:]==keep[:-1]+1)[0]
    np.testing.assert_array_equal(left,d["p"])
    mask=d["obs"]
    arr=[]
    with gzip.open(path) as h:
        h.read(352)
        require(hashlib.sha256(h.read(VOL*16)).hexdigest()==a["prefix_raw"],"static")
        for frame in range(16,a["frames"]):
            part=h.read(VOL)
            if frame in keep:
                u=np.frombuffer(part,dtype="<c8").reshape(50,72,96)[Z[1:-1]]
                arr.append(np.angle(u[mask].astype(np.complex128)))
        require(not h.read(1) and len(arr)==len(keep),"coverage")
    raw=np.sin(np.diff(np.stack(arr),axis=0)[left])
    slices=np.nonzero(mask)[0]
    for j in np.unique(slices):
        basis=np.column_stack([np.ones(mask[j].sum()),*np.where(mask[j])])
        q=slices==j
        raw[:,q]-=(basis@np.linalg.lstsq(basis,raw[:,q].T,rcond=None)[0]).T
    return raw

def shifted(y,z):
    n=len(y)
    a=np.zeros(n//2+1,complex)
    for j in range(0,y.shape[1],512):
        f=lambda b:np.fft.rfft(b[:,j:j+512],axis=0)
        a+=(f(y)*f(z).conj()).sum(axis=1)
    c=np.fft.irfft(a,n=n)
    power=np.sum(z**2)
    energy=np.sum(y**2)
    for i in (0,1,10,n-1):
        np.testing.assert_allclose(c[i%n],(y*np.roll(z,i,axis=0)).sum(),atol=1e-11,rtol=1e-10)
    return (2*c-power)/energy

def inspect(a,v,writer):
    k=a["person"]
    d=load_forecast(a)
    y=independent_y(a,d)
    require(v["person"]==k and y.shape==(v["pairs"],v["cells"]),"dimensions")
    t=d["t"][d["obs"]];jj=np.where(d["obs"])[0]
    def lags(z):
        r=np.zeros(11)
        for j in np.unique(jj):
            cols=jj==j
            r+=d["x"][:,:,j]@(z[:,cols]@t[cols])
        return r/z.size
    obs=lags(y)
    np.testing.assert_allclose(obs,v["observed_lags"],rtol=0,atol=1e-13)
    p=d["est"]
    with np.load(D/(k+"_transport.npz")) as f:
        b=f["transport"];mirror=f["mirror"]
    candidates=dict(plain=d["plain"],local=np.load(D/(k+"_local.npy")),motion=p,transport=b,mirror=mirror,
       motion_reverse=-p,transport_reverse=-b,sum=b+p,motion_shift=np.roll(p,10,0),transport_shift=np.roll(b,10,0))
    require(set(candidates)==set(v["metrics"]),"coverage")
    ranks={};err=[];bl=[]
    sq=lambda x:float(x.ravel()@x.ravel())
    energy=sq(y)
    for name,z in candidates.items():
        m0=v["metrics"][name];pred=lags(z)
        bl.extend(abs(pred-m0["lags"]))
        cross=float(y.ravel()@z.ravel())
        value=(2*cross-sq(z))/energy
        np.testing.assert_allclose([energy,cross,sq(z),sq(y-z)],[m0[u] for u in ("energy","cross","power","sse")],rtol=1e-10,atol=1e-11)
        err.append(abs(value-m0["skill"]))
        if name in ("motion","local","plain","transport"):
            ss=shifted(y,z)
            require(abs(ss[0]-value)<EPS,"zero lag")
            if name in ("motion","transport"):
                require(abs(ss[10]-v["metrics"][name+"_shift"]["skill"])<EPS,"ten shift")
            for i,sc in enumerate(ss):writer.writerow([k,name,i,repr(float(sc))])
            ranks[name]=dict(n=len(ss),rank=1+int(sum(ss>ss[0]+EPS)),ties_including_self=int(sum(abs(ss-ss[0])<=EPS)))
    require(max(err)<EPS and max(bl)<1e-13,"agreement")
    return dict(person=k,ranks=ranks,max_skill_error=max(err),max_beta_error=float(max(bl)),observed_error=float(max(abs(obs-v["observed_lags"]))))
def run():
    start=now();tracked("verdict")
    forecasts=verify();v=read("verdict");s=StringIO();writer=csv.writer(s,lineterminator="\n")
    writer.writerow(["person","mode","roll_rows","skill"])
    rows=[inspect(a,r,writer) for a,r in zip(forecasts,v["rows"],strict=True)]
    out=P/"shifts.csv"
    with out.open("xb") as h:h.write(s.getvalue().encode())
    save("independent",dict(start=start,end=now(),code=digest(__file__),source=digest(P/"verdict.json"),shifts=digest(out),rows=rows))
    print(rows)
if __name__=="__main__":run()
