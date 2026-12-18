"""Recompute one synthetic intervention per Pete branch from measured clocks/geometry."""
from flow7 import *
import worlds as w

def evaluate(d,mode):
    rec=next(r for r in read("flow")["rows"] if r["person"]==d.k and r["mode"]==mode)
    n=net(d,mode);q,p,_=maximize(n.B,n.cap,n.cost)
    v=certify(n.B,n.cap,n.cost,q,p)
    bound=C*v["dual"]
    require(abs(bound-rec["upper"])<1e-11,"snapshot mismatch")
    return dict(id=d.k,mode=mode,edges=len(q),max_linear=bound,
             target=abs(d.beta),at_unit=bool(bound>=abs(d.beta)),limit=float(rec["limit"]))
class Probe(w.Scanner):
    name="phase7"
    unknowns=("proxy weight","unknown gradient","arbitrary temporal alignment")
    def __init__(self,d):
        self.d=d
        w.BasePack.__init__(self,frame="hypothetical/circulation")
        self.laws=(w.Law("flux","1","sealed faces","circulation optimization",("mm/s","rad"),"C105 linear"),)
    def evolve(self,state,intent,dt):
        mode=intent.params["mode"]
        state["data"].update(mode=mode,obs=evaluate(self.d,mode))
        return []
def run():
    start=stamp();refs=bank();rows={}
    for k in K:
        d=bind(k,refs);require(d.pin==read("shape")["inputs"][K.index(k)],"C104")
        host=w.TransitionEngine(Probe(d),seed=233);initial=host.state.hash
        for mode in ("fluid","no_return","no_lateral","binary"):
            fork=host.fork_sandbox(max_steps=1)
            row=fork.engine.dispatch(w.ActionIntent.make("alice","measure",dict(mode=mode)))
            require(row["validation"]["accepted"],"dispatch")
            twin=w.TransitionEngine(Probe(d),seed=233);twin._restore_row(row)
            require(twin.state.hash==fork.engine.state.hash,"restore")
            require(json.loads(row["emitted_observation"]["readings_json"])==dict(fork.engine.observe("alice").readings),"observation")
            fork.rollback();require(host.state.hash==initial,"rollback")
            rows[k+"_"+mode]=row
        print(k,len(rows),flush=True)
    h=[dict(id=name,predictions=dict(single=1.,flip=sign,fluid_reference=f,tissue_reference=t))
       for name,sign,f,t in (("field",1.,0.,0.),("fluid",-1.,1.,0.),("tissue",-1.,0.,1.))]
    opts=[dict(id=k,cost=1,resolution=.1) for k in h[0]["predictions"]]
    probes={k["id"]:w.choose_observation(h,[k],1) for k in opts}
    after=w.choose_observation(h[1:],opts,1)
    require(probes["single"]["status"]=="UNKNOWN" and probes["flip"]["choice"]["separated_pairs"]==2,"three classes")
    require(after["choice"]["sensor"] in ("fluid_reference","tissue_reference"),"independent sensing")
    save("replay",dict(start=start,end=stamp(),code=digest(__file__),pete=w.source_fingerprint(),lab=w.fingerprint(w.disc.__file__),
        cases=rows,hypotheses=h,options=opts,probes=probes,after_odd=after,source=digest(P/"flow.json")))
if __name__=="__main__":run()
