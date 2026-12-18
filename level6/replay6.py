"""Pete runs isolated simulations and re-aggregates earlier measured rows separately."""
from model6 import *
import worlds as w

def compute(mode):
    if mode in CASES:
        result=simulate(**CASES[mode])
        saved=read("model")["results"][mode]
        require(result["gates"]==saved["gates"],"simulation gate drift")
        for key in ("lags","swaps","projection_xyz","beta","brightness","walls","halves","map_joint"):
            np.testing.assert_allclose(result[key],saved[key],rtol=1e-10,atol=1e-12)
        return dict(kind="simulated",gates=result["gates"],beta=result["beta"],peak=result["peak"])
    require(mode in ("observed","transport","residual"),"unknown mode")
    data=read("bridge")
    series=[t["observed_data"][mode] for t in data["run"]]
    avg=np.stack([v["lagged"] for v in series]).sum(0)/len(series)
    sw=sum(sum(map(abs,v["swapped"]))/len(v["swapped"]) for v in series)/len(series)
    old=data["pooled"]["observed_data"][mode]
    np.testing.assert_allclose([*avg,sw],[*old["lags"],old["abs_swap"]],atol=1e-14,rtol=0)
    return dict(kind="derived_from_C91",beta=float(avg[5]),peak=int(LAGS[abs(avg).argmax()]),abs_swap=sw)

class Probe(w.Scanner):
    name="phase6"
    unknowns=("unknown first moment","imposed coupling","retrospective proxies")
    def __init__(self):
        w.BasePack.__init__(self,frame="conditional/phase6")
        self.laws=(w.Law("velocity_phase","1","fixed drive","first moment and complex mixing",
            ("rad","m","s","T"),"C89 simulation or C91 summary only"),)
    def evolve(self,d,intent,dt):
        key=intent.params["mode"]
        d["data"].update(mode=key,obs=compute(key))
        return []

def run():
    rows={}
    host=w.TransitionEngine(Probe(),seed=233)
    initial=host.state.hash
    for mode in (*CASES,"observed","transport","residual"):
        fork=host.fork_sandbox(max_steps=1)
        row=fork.engine.dispatch(w.ActionIntent.make("alice","measure",dict(mode=mode)))
        require(row["validation"]["accepted"],"dispatch")
        twin=w.TransitionEngine(Probe(),seed=233)
        twin._restore_row(row)
        require(twin.state.hash==fork.engine.state.hash,"restore")
        require(json.loads(row["emitted_observation"]["readings_json"])==compute(mode),"recompute")
        fork.rollback()
        require(host.state.hash==initial,"rollback")
        rows[mode]=row
    h=[dict(id=k,predictions=dict(nominal=1.,proportional=2.,reverse=1.-2*f,nulled=1.-f))
       for k,f in (("field",0.),("equal",.5),("motion",1.))]
    opts=[dict(id=s,cost=1,resolution=.01) for s in h[0]["predictions"]]
    probes={label:w.choose_observation(h,subset,1) for label,subset in
            [("proportional_only",opts[:2]),("reverse",opts[2:3]),("nulled",opts[3:]),("all",opts)]}
    require(probes["proportional_only"]["status"]=="UNKNOWN","no separation")
    for k in ("reverse","nulled"):
        require(probes[k]["choice"]["separated_pairs"]==3,"separation")
    save("replay",dict(utc=stamp(),code=sha(__file__),pete=w.source_fingerprint(),lab=w.fingerprint(w.disc.__file__),
         parent=initial,rows=rows,hypotheses=h,options=opts,probes=probes,
         inputs={k:sha(P/(k+".json")) for k in ("model","bridge")}))
    print(len(rows),"branches restored",probes["all"]["choice"])
if __name__=="__main__":run()
