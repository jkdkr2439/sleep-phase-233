"""Counterfactual observation model. Pete handles interventions and replay.
The assistant supplies the observation equation, branch parameters and controls.
"""
import os,sys,hashlib,json
from pathlib import Path
import numpy as np
from scipy.signal import butter,sosfiltfilt
# Optional external research modules, configured by the caller.
for _name in ("DOMAIN_LAB", "PETE_SUBSTRATE"):
    if os.environ.get(_name):
        sys.path.insert(0, os.environ[_name])
from substrate.base import BasePack
from substrate.kernel import TransitionEngine,source_fingerprint
from substrate.schema import Law,ActionIntent,ObservationPacket,canonical
from core.discrimination import choose_observation,discriminate
import core.discrimination as disc
from pilot import standardize
R=Path("results")
TE=.036
GAMMA=2*np.pi*42.58e6 # rad/s/T, rounded proton value
UNIT=1e-4 # chosen rad per one standardized model unit (not measured)
CASES={"neural":(.67,0.,1.),"artifact":(0.,.67,1.),"mixed":(.30,.37,1.),
       "partial":(0.,.67,.6),"independent":(0.,.67,0.),"off":(0.,0.,0.)}
def wave(rng,n):
    return standardize(sosfiltfilt(butter(3,[.5,2],fs=10,btype="bandpass",output="sos"),rng.normal(size=n)))
def forward(case,seed,n=1600):
    # A single antisymmetric two-location projection. Common driver x is observed by EEG.
    a,b,rho=CASES[case]
    rng=np.random.default_rng(seed)
    x=wave(rng,n)
    h=rho*x+np.sqrt(1-rho**2)*wave(rng,n)
    swap=wave(rng,n)
    # Two signed voxel phases and independent magnitude fluctuations.
    # A nuisance offset mimics a smooth gradient across the same two points.
    field=(a*x+b*h)*UNIT/(GAMMA*TE)
    eta=rng.normal(size=(n,2))*UNIT*4
    mag=1+.01*rng.normal(size=(n,2))
    z=mag*np.exp(1j*(GAMMA*TE*field[:,None]*np.array([1,-1])+eta))
    measured=np.angle(z[:,0]*z[:,1].conj())/(2*UNIT)
    brightness=standardize(np.abs(z[:,0])-np.abs(z[:,1]))
    lags=np.arange(-5,6)
    slopes=np.array([np.mean(np.roll(x,j)*measured) for j in lags])
    s=dict(slope=float(slopes[5]),max_lag_samples=int(lags[np.argmax(abs(slopes))]),
           magnitude_r=float(np.mean(x*brightness)),swap_slope=float(np.mean(swap*measured)))
    return z,s
def looks_like(s):
    return bool(s["slope"]>.25 and s["max_lag_samples"]==0 and
                abs(s["magnitude_r"])<.1 and abs(s["swap_slope"])<.15)
class Scanner(BasePack):
    name="sleep233"
    actions=("measure",)
    unknowns=("toy spatial projection","no physiological calibration")
    def __init__(self):
        super().__init__(frame="simulated/scanner")
        self.laws=(Law("complex_projection","1","paired signed field and phase noise",
                       "unit complex exponential",("rad","T","s"),"synthetic windows only"),)
    def evolve(self,d,intent,dt):
        key=intent.params["case"]
        if key not in CASES: raise ValueError("case")
        z,obs=forward(key,d["seed"])
        d["data"]["obs"]=obs
        d["data"]["complex_hash"]=hashlib.sha256(z.tobytes()).hexdigest()
        d["data"]["branch"]=key
        return []
    def observe(self,state,body,sensor_request):
        s=state.copy_data()
        return ObservationPacket(body,"signal",s["revision"],s["revision"],s["clock"]["time"],
                  self.frame,canonical(s["data"].get("obs",{})),"uncalibrated","counterfactual")
def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def run(n=300):
    host=TransitionEngine(Scanner(),seed=233)
    genesis=host.state.hash
    receipt={}
    for key in CASES:
        fork=host.fork_sandbox(max_steps=1)
        eng=fork.engine
        row=eng.dispatch(ActionIntent.make("alice","measure",{"case":key}))
        assert row["validation"]["accepted"]
        obs=eng.observe("alice").readings
        twin=TransitionEngine(Scanner(),seed=233)
        twin._restore_row(row)
        assert twin.state.hash==eng.state.hash
        receipt[key]=row
        assert dict(obs)==json.loads(row["emitted_observation"]["readings_json"])==eng.state.copy_data()["data"]["obs"]
        fork.rollback()
        assert host.state.hash==genesis
    results={}
    for key in CASES:
        rows=[forward(key,5000+i)[1] for i in range(n)]
        results[key]=dict(mean_slope=float(np.mean([s["slope"] for s in rows])),
                         slope_quantiles=np.quantile([s["slope"] for s in rows],[.025,.975]).tolist(),
                         passes=sum(map(looks_like,rows)),trials=n,example=forward(key,233)[1])
    # Available and hypothetical sensors, with illustrative budgets and exact population predictions.
    hyp=[{"id":key,"predictions":dict(phase=a+b,magnitude=0.,swap=0.,artifact_channel=b)} for
         key,(a,b,rho) in CASES.items() if key in ("neural","artifact","mixed")]
    sensors=[dict(id=k,cost=1,resolution=.05) for k in hyp[0]["predictions"]]
    plan=choose_observation(hyp,sensors[:-1],1)
    ideal=choose_observation(hyp,sensors,1)
    contrast=discriminate(hyp,"phase",.67,.05)
    z1=forward("neural",233)[0]
    z2=forward("artifact",233)[0]
    diff=float(np.max(abs(z1-z2)))
    assert diff==0 and plan["status"]=="UNKNOWN" and ideal["choice"]["sensor"]=="artifact_channel"
    record=dict(max_complex_difference=diff,simulation=results,
        pete_hash=source_fingerprint(),adapter_hash=fingerprint(__file__),lab_hash=fingerprint(disc.__file__),
        seed_interval=[5000,5000+n-1],replayed=len(receipt),retained_parent=genesis,
        existing=plan,compatibility=contrast,with_hypothetical_monitor=ideal)
    (R/"counterexample.json").write_text(json.dumps(record,indent=2)+"\n")
    (R/"branch_receipts.json").write_text(json.dumps(receipt,indent=2)+"\n")
    for k,v in results.items():print(k,round(v["mean_slope"],4),v["passes"],"/",n)
    print("max paired difference",diff,"domain lab",plan["status"],ideal["choice"])
if __name__=="__main__": run()
