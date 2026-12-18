"""C90. Real phase increments and separate, explicitly simulated EEG-clock stress test."""
from model6 import *
sys.path.insert(0,str(Path.cwd()/"level4"))
import mom4 as m
import extract
K="ABCDEF"
def center(x):return x-x.mean(0)
def load_eeg(k,idx):
    path=Path("data")
    swapfile=Path("invariance/evidence")/("swap_C_1.json" if k=="C" else "swap_"+k+".json")
    swaps=json.loads(swapfile.read_text())
    require(idx.tolist()==swaps["volume_index"],"swap schedule")
    pins=m.prior.g.m.read("run_"+k+".json")["inputs"]
    used={}
    for filename in [k+".dat",k+".vmrk",k+".vhdr",m.RUN[k][1]+".txt"]:
        used[filename]=sha(path/filename)
        require(used[filename]==pins[filename],"source changed")
    n=m.read4("input_"+k+"0")["frames"]
    x,r=extract.eeg(k,n)
    lab=extract.stages(k,n)
    np.testing.assert_array_equal(idx,np.flatnonzero(lab))
    clock=r[:n,None]+np.array([((z//2)+(25 if z%2==0 else 0))*15+9 for z in m.Z])
    require(clock[idx].min()>=125 and clock[idx].max()+125<len(x),"clock")
    with np.load(path/(k+"_sensors.npz")) as f:np.testing.assert_array_equal(x[clock],f["eeg"])
    times=np.stack([x[clock[idx]+int(l)//4] for l in LAGS])
    alt=[]
    for row in swaps["rows"][1:]:
        p=np.array(row["donor_by_slice"])
        require(hashlib.sha256(p.astype("<i4").tobytes()).hexdigest()==row["donor_sha256"] and
                np.min(abs(p-idx[:,None]))>=4 and np.all(lab[p]==lab[idx,None]),"swap")
        alt.append(x[clock[p,np.arange(len(m.Z))]])
    return times[:,:,1:-1],np.array(alt)[:,:,1:-1],dict(inputs=used,times=sha(swapfile),
       matching=[{s:q[s] for s in ("pulse","breathing","separation_s")} for q in swaps["rows"][1:]])
def synthetic(a,i):
    # Real driver, synthetic phase only. Compare a periodic ramp-free velocity law with the aligned template.
    field,velocity,u,v=geometry()
    weights=np.roll(WEIGHTS,i)[None,:,None]
    direction=unit((field[:,:,2]*calibration(i)[:,None]).ravel())
    raw=a.ravel()/np.max(abs(a));out=np.zeros_like(raw)
    for j in range(0,len(raw),512):
        amp=raw[j:j+512]
        angle=GAMMA*M1*VEL*amp[:,None,None]*velocity
        y=np.angle(1-weights+weights*np.exp(1j*angle))
        out[j:j+len(amp)]=y.reshape(len(amp),-1)@direction
    return out.reshape(a.shape)
def summarize(Y,energy,g2,signals):
    x=signals[5]
    rms=np.sqrt(np.sum(center(x)**2*g2)/(len(x)*sum(g2)))
    def beta(t):return float(np.sum(center(t)*Y)/(rms*len(x)*sum(g2)))
    slopes=[beta(t) for t in signals]
    h=np.stack([center(np.minimum(x,0)),center(np.maximum(x,0))],axis=2)/rms
    half=np.linalg.solve(np.einsum("tzi,tzj,z->ij",h,h,g2),np.einsum("tzi,tz->i",h,Y))
    rho=float(slopes[5]*np.sqrt(len(x)*sum(g2)/energy)) if energy else 0.
    return dict(beta=slopes[5],r=rho,lagged=slopes[:11],swapped=slopes[11:],halves=half.tolist(),
                peak=int(LAGS[np.argmax(np.abs(slopes[:11]))]),rms=float(rms))
def work(k,bank):
    start=stamp();key=k+"0";donor=k+"1"
    b=m.readref(key)
    sel,mask,idx,bright,_=m.observation(key,b)
    with np.load(Path("data")/(k+"_front.npz")) as z:phase=z["phase"].astype(float)
    times,alt,pins=load_eeg(k,idx)
    pair=np.flatnonzero(np.diff(idx)==1)
    signals=np.concatenate([times,alt],axis=0)
    diff=signals[:,pair+1]-signals[:,pair]
    ref=m.read4("direct")
    gain=ref["gains"][donor][1]
    loc=np.stack(np.where(mask));loc[0]+=m.Z[0]
    maps,common,_=m.allmaps(key,bank,loc)
    slot=len(m.keys)+m.keys.index(donor)
    grad=np.stack(np.gradient(b["mag"]),axis=-1)[m.Z]
    D=E=0.;cells=pos=0
    names=("observed","transport","residual","magnitude")
    Y={s:np.zeros_like(diff[0]) for s in names};energy=dict.fromkeys(names,0.)
    g2=np.zeros(len(m.Z)-2)
    for j,(support,u,v,l,r) in enumerate(sel):
        w=l|r;sl=slice(pos,pos+w.sum());pos=sl.stop
        if j in (0,len(sel)-1):continue
        front=mask[j]
        g=grad[j,front].astype(float)/b["mag"][m.Z[j],front,None]
        X,groups=m.local_design(bright[:,sl].astype(float),g,l[w],r[w],*np.where(front))
        keep=(m.nd.distance_transform_edt(support)[front]>3)&common[sl]
        coord=np.column_stack([np.ones(w.sum()),u[w],v[w]])[keep]
        if len(coord)<4 or np.linalg.matrix_rank(coord)<3:continue
        cells+=len(coord);q=np.linalg.qr(coord)[0]
        u0,v0=coord[:,1],coord[:,2]
        dz=(m.Z[j]-25)*.0024-.035
        field=m.deplane(-u0/(u0*u0+(v0-.075)**2+dz**2)**1.5,q)
        g2[j-1]=field@field
        W=m.spatial(maps[slot,sl][keep][None],groups[keep],q)[0]
        p=gain*((X[pair+1]-X[pair])@W)
        a=phase[:,sl][:,keep];mags=bright[:,sl][:,keep].astype(float)
        y=m.deplane(np.sin(a[pair+1]-a[pair]),q)
        mag=m.deplane(mags[pair+1]-mags[pair],q)
        D+=np.sum(y*y);E+=np.sum((y-p)**2)
        for tag,h in zip(names,[y,p,y-p,mag]):
            Y[tag][:,j-1]=h@field;energy[tag]+=float(np.sum(center(h)**2))
    expected=ref["results"]["0from1_zero"]["matrix"][K.index(k)][K.index(k)]
    score=float(1-E/D)
    require(abs(score-expected)<1e-10 and cells==m.read4("mom_"+key)["usable_cells"],"C74 check")
    norm=np.sqrt(g2.sum()/cells)
    obs={z:summarize(Y[z]/norm,energy[z],g2/norm**2,diff) for z in names}
    for path in ("lagged","swapped","halves"):
        np.testing.assert_allclose(np.array(obs["observed"][path]),np.array(obs["transport"][path])+obs["residual"][path],atol=1e-11)
    hybrid={}
    for name,driver in [("aligned",times[5]),("minus200",times[3]),("donor",alt[0])]:
        model=synthetic(driver,K.index(k))
        hybrid[name]=summarize(model,float(np.sum(center(model)**2)),np.ones(model.shape[1]),signals)
    return dict(person=k,start=start,end=stamp(),pins=pins,gain=gain,pairs=len(pair),cells=cells,c74_skill=score,
                c74_delta=score-expected,observed_data=obs,simulated_response=hybrid)
def pooled(rows,group,key):
    r=[v[group][key] for v in rows]
    lags=np.mean([v["lagged"] for v in r],axis=0)
    h=float(lags[5]);sw=float(np.mean([np.mean(abs(np.array(v["swapped"]))) for v in r]))
    return dict(beta=h,mean_r=float(np.mean([v["r"] for v in r])),lags=lags.tolist(),
        peak=int(LAGS[np.argmax(abs(lags))]),positive=sum(v["beta"]>0 for v in r),
        halves=np.mean([v["halves"] for v in r],axis=0).tolist(),
        abs_swap=sw,swap_ratio=sw/abs(h) if h else None,
        pass_timing=bool(h>0 and h>max(abs(np.delete(lags,5))) and sw<.15*h))
if __name__=="__main__":
    bank={k:m.refdata(k) for k in m.keys}
    rows=[]
    for k in K:
        r=work(k,bank);rows.append(r);print(k,r["c74_delta"],flush=True)
    pools={name:{key:pooled(rows,name,key) for key in rows[0][name]} for name in ("observed_data","simulated_response")}
    q=pools["observed_data"]
    atten=sum(abs(t["observed_data"]["residual"]["beta"])<abs(t["observed_data"]["observed"]["beta"]) for t in rows)
    passed=bool(atten>=5 and q["observed"]["pass_timing"] and q["transport"]["pass_timing"])
    save("bridge",dict(utc=stamp(),code=sha(__file__),run=rows,pooled=pools,attenuated=atten,passed=passed,
        nominal_lags_ms=LAGS.tolist(),note="Simulated response uses real EEG clock at levels. Observed data uses adjacent changes."))
    table("bridge",[dict(person=t["person"],component=key,beta=v["beta"],r=v["r"],peak=v["peak"],
        swapped_abs=float(np.mean(abs(np.array(v["swapped"])))),neg=v["halves"][0],pos=v["halves"][1])
        for t in rows for key,v in t["observed_data"].items()])
    print("attenuation",atten,"pass",passed)
    for name,a in pools.items():
        for key,b in a.items():print(name,key,b["beta"],b["mean_r"],b["peak"],b["swap_ratio"],b["positive"])
