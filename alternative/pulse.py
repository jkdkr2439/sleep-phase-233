"""Stated mechanical surrogate, human pulse input. All paired EEG and MRI outputs here are simulated unless marked measured."""
from score import *
from physics import B,AREA,AMP,GAMMA,M1,PITCH
from scipy.signal import hilbert
def run(k):
    with np.load(paths(k)) as f:obs=dict(f)
    idx=obs["keep"]
    with np.load(DATA/f"{k}.npz") as f:d=dict(f)
    phys=read_bio(k)
    a,b,_=align(k,d,phys)
    t=(d["r"][idx,None]*4.+np.argsort(np.r_[1:50:2,0:50:2])[m.Z][None,:]*60.+36.-b)/a/20
    lags=np.arange(-500,501,100)
    pts=t[None,:,:]+lags[:,None,None]/20
    require(pts.min()>0 and pts.max()<len(phys["PULSEOX"])/20-2,"time support")
    with np.load(DATA/f"{k}_sensors.npz") as f:
        real=f["eeg"][idx]
        recorded=f["PULSEOX"][idx,:,1]
    features=[np.ones_like(pts)]
    for name,lo,hi in [("PULSEOX",.5,3.),("RESPBELLOWS",.05,.6)]:
        w=sosfiltfilt(butter(3,[lo,hi],fs=50,btype="bandpass",output="sos"),resample_poly(phys[name].astype(float),1,20))
        z=hilbert(w)
        v=sample(z.real,pts)+1j*sample(z.imag,pts)
        v/=abs(v)
        features.extend([v.real,v.imag,(v*v).real,(v*v).imag])
        if name=="PULSEOX":
            speed=sample(np.gradient(w)*50,pts)
            require(np.max(abs(speed[5]-recorded))<1e-8,"speed")
            scale=AMP/np.percentile(abs(speed[5]),99)
            angular_position=sample(w,t)*scale
            omega=speed*scale
    X=np.stack(features,3)
    raw=B*AREA*omega*1e6
    def subtract(train,test):
        out=np.empty_like(raw[:,test])
        for j in range(len(m.Z)):
            coef,_,rank,_=np.linalg.lstsq(X[5,train,j],raw[5,train,j],rcond=None)
            require(rank==9,"template rank")
            out[:,:,j]=raw[:,test,j]-X[:,test,j]@coef
        return out
    allidx=np.arange(len(idx))
    full=subtract(allidx,allidx)
    cross=np.zeros_like(raw)
    for tr,te in folds(idx):cross[:,te,:]=subtract(tr,te)
    w=omega[5]
    # Small-rotation approximation. Fixed separation of 60 mm.
    slope=-GAMMA*M1*w
    measured=obs["target"]
    phase=.060*slope
    bright=np.sinc(slope*PITCH/(2*np.pi))
    schedule=m.read("swap_C_1.json" if k=="C" else f"swap_{k}.json")
    donors=[]
    for u in schedule["rows"][1:]:
        p=np.array(u["donor_by_slice"])
        ii=np.searchsorted(idx,p)
        require(np.array_equal(idx[ii],p),"donor")
        donors.append(ii)
    def analyze(e):
        x=e[5]
        swap=[beta(x[ii,np.arange(len(m.Z))],phase) for ii in donors]
        lag=[beta(u,phase) for u in e]
        sh=beta(x,phase)
        H=np.stack([center(np.minimum(x,0.)),center(np.maximum(x,0.))],axis=2)
        hh=np.linalg.lstsq(H.reshape(-1,2),center(phase).ravel(),rcond=None)[0]
        return dict(rms_uV=rms(center(x)),phase_r=corr(x,phase),beta_rad=sh,swap_rad=swap,swap_ratio=[v/sh for v in swap],
          close_to_null=bool(abs(swap[0]/sh)<=.05),brightness_beta=beta(x,bright),half_neg_pos=hh.tolist(),
          lag_ms=lags.tolist(),lag_beta=lag,peak_ms=int(lags[np.argmax(abs(np.array(lag)))]),
          measured_eeg_r=corr(real,x),measured_phase_r=corr(measured,x))
    data=dict(run=k,model="D100, small angle, ideal loop. Pulse-derived hypothetical motion only.",
       position_peak_deg=float(np.rad2deg(abs(angular_position).max())),scale_rad_per_sensor_unit=float(scale),
       velocity_rms_deg_s=float(np.rad2deg(rms(w))),phase_rms_mrad=rms(phase)*1000,
       max_sine_linearization=float(np.max(abs(phase-np.sin(phase)))),max_brightness_change=float(np.max(1-bright)),
       phase_vs_observed_r=corr(phase,measured),phase_transport_into_observation=skills(measured,np.sin(phase)),
       raw=analyze(raw),adjusted=analyze(cross),in_sample=analyze(full),
       template_residual_identity=abs(float((center(full[5])*center(raw[5])).mean()-np.mean(center(full[5])**2))))
    require(data["template_residual_identity"]<1e-7,"projection")
    save("pulse_"+k,data)
    print(k,[round(data[t]["swap_ratio"][0],4) for t in ["raw","adjusted","in_sample"]],
      data["adjusted"]["peak_ms"],round(data["phase_vs_observed_r"],4),round(data["adjusted"]["measured_eeg_r"],4),flush=True)
if __name__=="__main__":
    for k in "ABCDEF":run(k)
