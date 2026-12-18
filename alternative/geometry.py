"""C42. Fixed nonlinear motion forward pass. Only the diagnostic gain uses target amplitudes."""
import itertools
from robust import *
from physics import W,SEP,GRAD
from scipy.interpolate import CubicSpline
def integrate(theta,t,n):
    x,w=np.polynomial.legendre.leggauss(n)
    tt=t[...,None]+x*W/2
    return -GAMMA*GRAD*W*((np.sin(theta(tt+SEP/2))-np.sin(theta(tt-SEP/2)))@(w/2))
def perfect():
    t=np.arange(200)[None,:]/50
    a=np.array([1.25,1.25,.75,.75])[:,None]*AMP
    ang=a*np.sin(2*np.pi*t)/(2*np.pi)
    x=B*AREA*np.cos(ang)*a*np.cos(2*np.pi*t)*1e6
    def theta(u):return a[:,:,None]*np.sin(2*np.pi*u)/(2*np.pi)
    s=integrate(theta,np.broadcast_to(t,x.shape),16)
    y=np.angle(np.exp(1j*.060*s))
    table=[]
    for order in itertools.permutations(range(4)):
        if any(i==j for i,j in enumerate(order)):continue
        def ratio(v):return beta(v[list(order)].ravel(),y.ravel())/beta(v.ravel(),y.ravel())
        table.append(dict(order=order,raw=ratio(x),corrected=ratio(x-x.mean(0))))
    # Four ways to map both high cycles to low and vice versa, one within-class swap.
    require(len(table)==9 and np.allclose(sorted(r["corrected"] for r in table),[-1]*4+[0]*4+[1],atol=1e-12),"enumeration")
    return table
def run(k):
    with np.load(paths(k)) as f:o=dict(f)
    idx=o["keep"]
    with np.load(DATA/f"{k}.npz") as f:d=dict(f)
    bio=read_bio(k);a,b,_=align(k,d,bio)
    t=(d["r"][idx,None]*4.+np.argsort(np.r_[1:50:2,0:50:2])[m.Z][None,:]*60.+36.-b)/a/1000
    w=sosfiltfilt(butter(3,[.5,3.],fs=50,btype="bandpass",output="sos"),resample_poly(bio["PULSEOX"].astype(float),1,20))
    scale=load("pulse_"+k)["scale_rad_per_sensor_unit"]
    angle=CubicSpline(np.arange(len(w))/50,w*scale,extrapolate=False)
    s=integrate(angle,t,16)
    err=float(np.max(abs(s-integrate(angle,t,8))))
    require(np.isfinite(s).all() and err<1e-5,"convergence")
    path=DATA/f"{k}.nii.gz"
    require(checksum(path)==load("regions_"+k)["pins"][path.name],"MRI identity")
    with gzip.open(path) as f:
        f.read(352)
        ref=np.mean(np.frombuffer(f.read(16*50*72*96*8),dtype="<c8").reshape(16,50,72,96)[:,m.Z].copy(),axis=0).astype(complex)
    masks,_,support=design(ref)
    require(support==load("regions_"+k)["support"],"geometry")
    y=o["target"];p=np.zeros_like(y)
    for j,(_,u,v,l,r) in enumerate(masks):
        require(np.max(abs(o["sep_x"][:,j]-u[r].mean()+u[l].mean()))<1e-12,"separation")
        def moment(mask):
            val,cnt=np.unique(u[mask],return_counts=True)
            return np.sum(np.exp(1j*s[:,j,None]*val)*cnt,axis=1)/cnt.sum()
        z=moment(r)*moment(l).conj()
        p[:,j]=z.imag/abs(z)
    gain=float(np.sum(center(y)*center(p))/np.sum(center(p)**2))
    upper=skills(y,p*gain)["skill"]
    score=skills(y,p)
    require(abs(upper-score["correlation"]**2)<1e-12,"gain identity")
    c=bandwidth(k,np.arcsin(p))
    require(np.max(abs(s))*np.max(o["sep_x"])<1,"phase support")
    print(k,round(score["skill"],6),round(gain,4),round(upper,6),c["adjusted"]["peak_ms"],
          [round(v,5) for v in c["adjusted"]["swap_ratio"]],flush=True)
    return dict(run=k,max_d_slope_rad_m=err,sine_score=score,optimistic_gain=gain,
         optimistic_skill=upper,slow=c,max_abs_angle_rad=float(np.max(abs(np.arcsin(p)))))
if __name__=="__main__":
    start=stamp()
    table=perfect()
    results={k:run(k) for k in "ABCDEF"}
    save("geometry",dict(start=start,end=stamp(),perfect=table,rows=results,
        code=checksum(Path(__file__)),bandwidth_code=checksum(ROOT/"alternative"/"robust.py")))
