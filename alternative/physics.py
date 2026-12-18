"""Authored mechanical counterfactual. No calibration to Claude or to MRI outcomes."""
from regions import *
from worlds import (Scanner,BasePack,TransitionEngine,source_fingerprint,Law,ActionIntent,
                    choose_observation,disc,fingerprint)
B=3.0
GAMMA=2*np.pi*42.58e6
AMP=np.deg2rad(.5)
F=1.0
AREA=.008
W=.002
SEP=.008
GRAD=.010
M1=W*SEP*GRAD
PITCH=.0025
def forward(name):
    # A rigid loop initially normal to +x, rotation about +y, B along +z.
    # Echo label is time relative to the centre of the velocity encoding pair.
    t=np.arange(1000)/1000
    omega=AMP if name!="off" else 0.
    def theta(t):return omega*np.sin(2*np.pi*F*t)/(2*np.pi*F)
    vel=omega*np.cos(2*np.pi*F*t)
    emf=AREA*B*np.cos(theta(t))*vel
    reverse=-1. if name=="reverse" else 1.
    strength=0 if name=="balanced" else GRAD*reverse
    # Active yaw about y. Through-plane displacement at x is -x sin(theta).
    # Integrate the spatial phase coefficient, waveform -G then +G.
    def grad(n):
        u=W*((np.arange(n)+.5)/n-.5)
        tt=t[:,None]+u[None,:]+(.1 if name=="delay" else 0)
        return -GAMMA*strength*W*(np.sin(theta(tt+SEP/2))-np.sin(theta(tt-SEP/2))).mean(1)
    s=grad(64)
    avg=np.sinc(s*PITCH/(2*np.pi))
    z=avg*np.exp(1j*s*.03)
    c=np.angle(z*z) # symmetric pair at ±30 mm
    lag=np.arange(-500,501,100)
    cov=np.array([np.mean(np.roll(emf,-int(i))*c) for i in lag])
    # Use signed minimum at nominal polarity to avoid a sinusoid half-cycle alias.
    return dict(emf_peak_uV=float(np.max(abs(emf))*1e6),phase_at_t0_mrad=float(c[0]*1000),
        peak_abs_lr_mrad=float(np.max(abs(c))*1000),brightness_drop=float(1-avg.min()),
        max_quadrature_delta_rad_m=float(np.max(abs(s-grad(128)))),
        lag_ms=lag.tolist(),covariance_V_rad=cov.tolist(),strongest_negative_lag_ms=int(lag[cov.argmin()]) if np.any(cov) else None,
        linear_velocity_max_error_rad_m=float(np.max(abs(s+GAMMA*strength*SEP*W*vel))) if name!="delay" else None)
def spatial():
    # Free-space current-element field is a comparator only. No term enters the MRI generator.
    a=np.arange(-50,51,5)*.001
    R=np.stack(np.meshgrid(a,a,a,indexing="ij"),axis=-1).reshape(-1,3)
    R=R[np.linalg.norm(R,axis=1)<=.05000001]
    offset=R-[0,.075,.035]
    omega=[0.,1.,0.]
    phase=np.cross(omega,R)[:,2]
    H=np.column_stack([np.ones(len(R)),R])
    rem=phase-H@np.linalg.lstsq(H,phase,rcond=None)[0]
    out=[]
    for q in [[.5,1.,.5],[0.,1.,0.],[1.,0.,0.],[1.,1.,1.],[-.5,1.,-.5]]:
        field=np.cross(q,offset)/np.linalg.norm(offset,axis=1)[:,None]**3
        corrs=[]
        for u in field.T:
            corrs.append(float(np.corrcoef(phase,u)[0,1]) if np.std(u)>0 else None)
        out.append(dict(point_element=q,pearson_xyz=corrs))
    return dict(radius_m=.05,grid_points=len(R),spatial_residual_fraction=float(np.linalg.norm(rem)/np.linalg.norm(phase)),
        template_center_m=[0,.075,.035],projection=out)
def scale():
    out={}
    for k in "ABCDEF":
        a=load("score_"+k);sx,sy=a["ramp_rms_rad_m"]
        eeg=a["eeg_rms_uV"]*1e-6
        w=sx/(GAMMA*M1)
        out[k]=dict(x_slope_rms=sx,y_slope_rms=sy,implied_y_rate_rms_deg_s=float(np.rad2deg(w)),
            M1_x_required_at_reference_speed=sx/(GAMMA*AMP),
            M1_y_required_at_reference_speed=sy/(GAMMA*AMP),
            implied_emf_rms_uV=w*AREA*B*1e6,cleaned_eeg_rms_uV=eeg*1e6,
            scale_ratio_cleaned_over_emf=eeg/(w*AREA*B))
    return out
class Probe(Scanner):
    name="mechanical_phase"
    unknowns=("scanner gradient unknown","effective loop unknown","no biological validation")
    def __init__(self):
        BasePack.__init__(self,frame="counterfactual/3T")
        self.laws=(Law("rigid_loop","1","harmonic angular motion","induction and gradient integration",
             ("s","T","m","V","rad"),"idealized slice-normal moment"),)
    def evolve(self,d,intent,dt):
        key=intent.params["mode"]
        require(key in ("off","normal","reverse","balanced","delay"),"mode")
        d["data"]["obs"]=forward(key)
        d["data"]["mode"]=key
        return []
def main():
    host=TransitionEngine(Probe(),seed=233);start=host.state.hash
    seen={};receipts={}
    for name in ("normal","reverse","off","balanced","delay"):
        fork=host.fork_sandbox(max_steps=1)
        eng=fork.engine
        row=eng.dispatch(ActionIntent.make("alice","measure",dict(mode=name)))
        require(row["validation"]["accepted"],"dispatch")
        v=json.loads(json.dumps(dict(eng.observe("alice").readings),allow_nan=False))
        twin=TransitionEngine(Probe(),seed=233)
        twin._restore_row(row)
        require(twin.state.hash==eng.state.hash and v==json.loads(row["emitted_observation"]["readings_json"])==forward(name),"replay")
        seen[name]=v;receipts[name]=row
        fork.rollback();require(host.state.hash==start,"rollback")
    q=seen["normal"];p=q["phase_at_t0_mrad"]
    require(abs(p)>0 and abs(p+seen["reverse"]["phase_at_t0_mrad"])<1e-12,"sign")
    require(seen["balanced"]["peak_abs_lr_mrad"]==seen["off"]["emf_peak_uV"]==0,"null")
    require(q["max_quadrature_delta_rad_m"]<1e-7 and q["linear_velocity_max_error_rad_m"]<1e-3,"resolution")
    # Equalize the nominal slope explicitly to test identifiability, not to fit observations.
    h=[dict(id=k,predictions={"nominal":1.,"reverse":1.-2*f,"balanced":1.-f}) for k,f in
       (("moment_even",0.),("moment_odd",1.),("equal_mixture",.5))]
    opts=[dict(id=x,cost=1,resolution=.01) for x in ("nominal","reverse","balanced")]
    base=choose_observation(h,opts[:1],1)
    follow=choose_observation(h,opts,1)
    require(base["status"]=="UNKNOWN" and follow["choice"]["separated_pairs"]==3,"separation")
    save("branches",receipts)
    obj=dict(utc=stamp(),author_hash=fingerprint(__file__),pete=source_fingerprint(),lab=fingerprint(disc.__file__),
       params=dict(B_T=B,gamma_rad_s_T=GAMMA,frequency_Hz=F,omega_peak_deg_s=.5,loop_m2=AREA,
       gradient_T_m=GRAD,lobe_s=W,center_separation_s=SEP,moment_Ts2_m=M1,voxel_m=PITCH),
       observations=seen,replayed=len(receipts),parent=start,geometry=spatial(),scale=scale(),
       proposed=dict(hypotheses=h,available=base,added=follow))
    save("physics",obj)
    print(q,obj["geometry"],follow["choice"])
if __name__=="__main__":main()
