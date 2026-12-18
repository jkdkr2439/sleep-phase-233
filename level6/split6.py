"""Velocity simulations driven by different sensors from the test regressor. No measured MRI response."""
from bridge6 import *
import re
from scipy.signal import butter,sosfiltfilt
from score import sensors
def drivers(k,idx):
    times,alt,pins=load_eeg(k,idx)
    d,e,phys,mo,time,clock=sensors(k)
    np.testing.assert_array_equal(times[5],e[idx,1:-1])
    names=["C3","C4","Cz"]
    h=Path("data",k+".vhdr").read_text(encoding="utf8",errors="replace")
    channels=[int(re.search(r"(?m)^Ch(\d+)="+s+",",h)[1])-1 for s in names]
    raw=np.memmap(Path("data",k+".dat"),dtype="<f4",mode="r",shape=(65,len(d["x"])))[channels]
    x=sosfiltfilt(butter(4,[.5,2],fs=250,btype="bandpass",output="sos"),raw.astype(float).mean(0))
    require(clock["late_max_ms"]<5,"sensor alignment")
    t=time[idx,1:-1]
    require(t.min()>25,"delay")
    return times,alt,dict(central=x[t],delayed=x[t-25],pulse=phys[idx,1:-1,0]),dict(channels=channels,clock=clock,**pins)
def evaluate(i,driver,times,alt):
    # Accumulate over snapshots in batches. Compare a signed spatial field × frontal predictor.
    f,vel,u,v=geometry()
    w=np.roll(WEIGHTS,i)
    z=(f*calibration(i)[:,None,None]).reshape(-1,3)
    g=unit(z[:,2])
    avg=np.mean([calibration(j) for j in range(8) if j!=i],axis=0)
    ref=unit((f[:,:,2]*avg[:,None]).ravel())
    signal=np.vstack([times.reshape(11,-1),alt.reshape(len(alt),-1)])
    signal-=signal.mean(1,keepdims=True)
    h=signal[5]
    a=driver.ravel().copy();a-=a.mean();a/=max(abs(a))
    q=np.zeros(len(a));D=np.zeros(2);S=np.zeros((2,len(g)));P=np.zeros_like(S)
    for j in range(0,len(a),256):
        b=slice(j,j+256)
        phi=GAMMA*M1*VEL*a[b,None,None]*vel[None]
        mixed=1-w[None,:,None]+w[None,:,None]*np.exp(1j*phi)
        for m0,y in enumerate((np.angle(mixed),abs(mixed)-1)):
            y=y.reshape(len(y),-1)
            D[m0]+=np.sum(y*y);S[m0]+=y.sum(0);P[m0]+=unit(h)[b]@y
            if m0==0:q[b]=y@g
    D-=np.sum(S*S,1)/len(q)
    require(min(D)>0,"degenerate response")
    slopes=signal@q/(h@h);beta=slopes[5]
    rho=[float(P[0]@unit(c)/np.sqrt(D[0])) for c in z.T]
    bright=float(P[1]@g/np.sqrt(D[1]))
    joint=np.linalg.lstsq(np.column_stack([g,ref]),P[0],rcond=None)[0]
    wall=P[0].reshape(8,-1)
    walls=[float(wall[:,u<0].mean()),float(wall[:,u>0].mean())]
    neg,pos=np.linalg.lstsq(np.column_stack([np.minimum(h,0),np.maximum(h,0),np.ones(len(h))]),q,rcond=None)[0][:2]
    ratios=slopes[11:]/beta
    checks=dict(positive=beta>1e-12,zero_peak=abs(beta)>max(abs(np.delete(slopes[:11],5)))+1e-10,
        brightness=abs(bright)<.1*abs(rho[2]),swap=abs(ratios.mean())<.15 and abs(ratios).mean()<.15,
        direction=rho[2]>5*max(abs(t) for t in rho[:2]),halves=min(neg,pos)>1e-12,
        map=joint[0]>joint[1]+1e-12,opposed=walls[0]<-1e-12 and walls[1]>1e-12)
    return dict(gates={k:bool(v) for k,v in checks.items()},passed=bool(all(checks.values())),
        driver_frontal=float(unit(a)@unit(h)),beta=beta,slopes=slopes[:11].tolist(),peak=int(LAGS[np.argmax(abs(slopes[:11]))]),
        swap_ratios=ratios.tolist(),max_ratio=float(max(abs(ratios))),mean_abs=float(abs(ratios).mean()),
        projection_xyz=rho,brightness=bright,map_joint=joint.tolist(),walls=walls,halves=[neg,pos])
def run():
    start=stamp();data={};pins={};rows=[]
    for k in K:
        idx=m.read4("mom_"+k+"0")["idx"]
        times,alt,drives,pins[k]=drivers(k,np.array(idx))
        data[k]={}
        for name,d in drives.items():
            r=evaluate(K.index(k),d,times,alt)
            data[k][name]=r
            rows.append(dict(person=k,drive=name,**r["gates"],passed=r["passed"],coupling=r["driver_frontal"],
                peak=r["peak"],mean_abs_ratio=r["mean_abs"],max_abs_ratio=r["max_ratio"],
                sensed=r["projection_xyz"][2],brightness_r=r["brightness"]))
            print(k,name,round(r["driver_frontal"],4),r["peak"],round(r["mean_abs"],3),[n for n,v in r["gates"].items() if not v],flush=True)
    angles={}
    for t in (0,5,10,15,20,30,45,60,90):
        q=simulate(tilt=float(np.deg2rad(t)))
        angles[str(t)]={j:q[j] for j in ("passed","gates","projection_xyz")}
    table("split",rows)
    save("split",dict(start=start,end=stamp(),code=sha(__file__),results=data,sources=pins,angles=angles,
        scope="Synthetic snapshots only. Channels recorded, velocity imposed. No human MRI outcomes."))
if __name__=="__main__":run()
