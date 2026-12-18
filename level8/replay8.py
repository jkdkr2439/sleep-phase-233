"""Pete replay of measured sufficient statistics and ideal sensor comparison."""
from score8 import *
import worlds as w

def trial(k,mode):
    v=next(r for r in read("verdict")["rows"] if r["person"]==k)
    m0=v["metrics"]
    if mode=="off":return dict(person=k,mode=mode,skill=0.,residual=v["beta"])
    base=mode.removesuffix("_reverse")
    h=-1. if mode!=base else 1.
    a=m0[base]
    value=(2*h*a["cross"]-a["power"])/a["energy"]
    require(abs(value-m0[mode]["skill"])<EPS,"skill mismatch")
    return dict(person=k,mode=mode,skill=value,residual=v["beta"]-h*a["beta"])
class Probe(w.Scanner):
    name="phase8"
    unknowns=("assumed moment","shared acquisition","no independent velocity")
    def __init__(self):
        w.BasePack.__init__(self,frame="audit/phase8")
        self.laws=(w.Law("loss","1","sealed participants","stored quadratic moments",("ratio",),"fixed predictions"),)
    def evolve(self,state,intent,dt):
        k=intent.params["person"];mode=intent.params["mode"]
        state["data"].update(mode=mode,obs=trial(k,mode))
        return []
def run():
    tracked("verdict");start=now();cases={}
    for rec in read("verdict")["rows"]:
        k=rec["person"]
        host=w.TransitionEngine(Probe(),seed=233);initial=host.state.hash
        for mode in ["off",*rec["metrics"]]:
            fork=host.fork_sandbox(max_steps=1)
            row=fork.engine.dispatch(w.ActionIntent.make("alice","measure",dict(mode=mode,person=k)))
            require(row["validation"]["accepted"],"dispatch")
            twin=w.TransitionEngine(Probe(),seed=233);twin._restore_row(row)
            require(twin.state.hash==fork.engine.state.hash,"restore")
            packet=json.loads(row["emitted_observation"]["readings_json"])
            require(packet==trial(k,mode)==dict(fork.engine.observe("alice").readings),"observation")
            fork.rollback();require(host.state.hash==initial,"rollback")
            cases[k+"_"+mode]=row
    # Ideal pure mechanisms with perfectly selective instruments. No power assumptions.
    h=[dict(id=name,predictions=dict(single=1.,flip=sign,independent_field=f,independent_motion=m0))
       for name,sign,f,m0 in (("field",1.,1.,0.),("velocity_encoding",-1.,0.,1.),
                             ("displacement",1.,0.,1.),("shared_measurement",1.,0.,0.))]
    opts=[dict(id=k,cost=1,resolution=.1) for k in h[0]["predictions"]]
    tests={k["id"]:w.choose_observation(h,[k],1) for k in opts}
    require(tests["single"]["status"]=="UNKNOWN","one condition")
    save("replay",dict(start=start,end=now(),code=digest(__file__),pete=w.source_fingerprint(),lab=w.fingerprint(w.disc.__file__),
        cases=cases,hypotheses=h,options=opts,tests=tests,source=digest(P/"verdict.json")))
    print(len(cases),tests)
if __name__=="__main__":run()
