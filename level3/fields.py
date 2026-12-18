"""Two independent conservative velocity modes. x increases to the left in the native row index."""
from prepare import *
from scipy.interpolate import CubicSpline
KEYS="ABCDEF"
def loops(f,central):
    # Equal directed volume flux along each oriented 4-edge cycle on a rectangular grid.
    z,y,x=np.indices(f.shape)
    w=f*np.exp(-((z-12.5)**2/150+(y-35.5)**2/370+(x-47.5)**2/550)) if central else f
    J=np.zeros((3,*w.shape))
    for axis in [1,2]:
        a=w.swapaxes(1,axis)
        q=np.minimum.reduce([a[:-1,:-1],a[1:,:-1],a[:-1,1:],a[1:,1:]])
        u=J[0].swapaxes(1,axis)
        v=J[axis].swapaxes(1,axis)
        u[:-1,:-1]+=q;u[:-1,1:]-=q
        v[1:,:-1]+=q;v[:-1,:-1]-=q
    div=np.zeros_like(w)
    for i,t in enumerate(J):
        require(not np.any(t.take(-1,axis=i)) and not np.any(t[(f==0)|(np.roll(f,-1,i)==0)]),"leak")
        div+=t-np.roll(t,1,axis=i)
    err=float(np.max(abs(div)))
    require(err<1e-12,"flux")
    unit=(J[0]+np.roll(J[0],1,axis=0))*.5
    vel=np.divide(unit,f,out=np.zeros_like(f),where=f>0)
    peak=float(np.max(abs(vel)))
    require(peak>0,"empty mode")
    vel/=peak
    return vel,dict(unscaled_divergence=err,scale=peak,net_vertical=float(np.max(abs((vel*f).sum((1,2))))),
             supported_vertical=int((vel!=0).sum()))
def maps(k,mask):
    res={}
    for key in KEYS:
        p=D/(key+"_struct.npz")
        require(sha(p)==read("reg_"+key)["cache"],"cache")
        with np.load(p) as z:f=z["f"]
        res[key]=f*mask
        if key==k:
            res["mirror"]=f[:,::-1,:]*mask
            res["inner"]=f*(np.stack([nd.distance_transform_edt(v)>3 for v in mask]))
    for key,f in res.items():
        t=mask.astype(float)-f
        a,h=loops(t,True);b,j=loops(f,False)
        yield key,(f,a,b),dict(tissue=h,fluid=j,fraction=float(f[mask].mean()))
def inputs(k):
    ref,mag,aff=template(k)
    sel,_,support=g.design(ref[Z])
    mask=np.stack([v[0] for v in sel])
    with np.load(g.paths(k)) as h:o=dict(h)
    idx=o["keep"]
    d,e,phys,mo,tm,clock=g.sensors(k)
    bio=g.read_bio(k);a,b,_=g.align(k,d,bio)
    t=(d["r"][idx,None]*4.+np.argsort(np.r_[1:50:2,0:50:2])[Z][None,:]*60.+36.-b)/a/1000
    w=g.sosfiltfilt(g.butter(3,[.5,3.],fs=50,btype="bandpass",output="sos"),g.resample_poly(bio["PULSEOX"].astype(float),1,20))
    angle=CubicSpline(np.arange(len(w))/50,w*g.load("pulse_"+k)["scale_rad_per_sensor_unit"],extrapolate=False)
    s=g.integrate(angle,t,16)
    def unit(x):return x/np.percentile(abs(x),99)
    p=unit(phys[idx,:,1]);q=unit(phys[idx,:,3])
    tissue=.0003*p
    fluid=.003*(.7*p+.3*q)
    return sel,mask,idx,o,e[idx],phys[idx],mo[idx],s,tissue,fluid
def fit_eeg(k,idx,e,y):
    with np.load(D/(k+"_sensors.npz")) as z:all_e=z["eeg"]
    sched=g.m.read("swap_C_1.json" if k=="C" else f"swap_{k}.json")
    bt=[g.beta(all_e[np.array(row["donor_by_slice"]),np.arange(len(Z))],y) for row in sched["rows"][1:]]
    with np.load(D/(k+".npz")) as z:x=z["x"];r=z["r"][idx]
    times=np.rint((r[:,None]*4.+np.argsort(np.r_[1:50:2,0:50:2])[Z][None,:]*60.+36.)/4).astype(int)
    require(np.array_equal(x[times],e),"time")
    lag=np.arange(-500,501,100)
    bs=[g.beta(x[times+i//4],y) for i in lag]
    return dict(beta=g.beta(e,y),donors=bt,lag=bs,peak_ms=int(lag[np.argmax(abs(np.array(bs)))]))
def mix(rigid,f,a,b,t,v,sign=1):
    h=g.GAMMA*g.M1
    pt=rigid+h*t[:,None]*a
    pf=rigid+h*v[:,None]*b
    return (1-f)*np.exp((1j*sign)*pt)+f*np.exp((1j*sign)*pf)
def pair(z,l,r):
    u=z/np.abs(z)
    c=u[:,r].mean(1)*u[:,l].mean(1).conj()
    return c.imag/abs(c)
def simulate(k):
    start=now()
    sel,mask,idx,o,e,phys,mo,s,t,v=inputs(k)
    y=o["target"]
    out={};diag={};allp={}
    for key,(F,A,B),qc in maps(k,mask):
        diag[key]=qc
        modes=[key]+(["no_flow","no_local","rigid"] if key==k else [])
        for mode in modes:
            p=np.empty_like(y);br=np.empty_like(y)
            drop=0.
            for j,(m,x,_,l,r) in enumerate(sel):
                u=l|r
                f,a,b=[d[j,m][u] for d in (F,A,B)]
                rigid=s[:,j,None]*x[u]
                if mode=="rigid":z=np.exp(1j*rigid)
                else:
                    # Removing relative flow means both compartments follow tissue.
                    ta=t[:,j] if mode!="no_local" else np.zeros_like(t[:,j])
                    z=mix(rigid,f,a,b,ta,v[:,j]) if mode!="no_flow" else mix(rigid,f,a,a,ta,ta)
                p[:,j]=pair(z,l[u],r[u])
                drop=max(drop,1-float(abs(z).min()))
                br[:,j]=abs(z[:,r[u]]).mean(1)-abs(z[:,l[u]]).mean(1)
            z=g.skills(y,p)
            z.update(brightness_drop=drop,brightness_score=g.skills(o["magnitude"],br)["skill"],
                eeg_beta=g.beta(e,p),remaining_beta=g.beta(e,y-p),mean_phase_energy=g.rms(p))
            out[mode]=z;allp[mode]=p
    require(abs(out["rigid"]["skill"]-g.load("geometry")["rows"][k]["sine_score"]["skill"])<1e-10,"rigid")
    rate=g.bandwidth(k,np.arcsin(allp[k]))
    path=D/(k+"_counter.npz")
    np.savez(path,**allp)
    save("forward_"+k,dict(start=start,end=now(),run=k,metrics=out,conservation=diag,
        speed_max_mm_s=[float(np.max(abs(i))*1000) for i in [t,v]],cache=sha(path),
        measured=fit_eeg(k,idx,e,y),remaining=fit_eeg(k,idx,e,y-allp[k]),simulated=rate,code=sha(Path(__file__))))
    print(k,[round(out[n]["skill"],8) for n in ["rigid","no_local","no_flow",k]],rate["adjusted"]["peak_ms"],flush=True)
if __name__=="__main__":
    for k in sys.argv[1:] or KEYS:simulate(k)
