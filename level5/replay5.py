"""Pete interventions on measured sufficient statistics, with restoration checks."""
from judge5 import *
import replay4 as rt
def reconstruct(target,mode):
    src=str(3-int(target))
    op={"A":1,"centered":2}.get(mode,0)
    index={"raw":4,"shift":3}.get(mode,op)
    v=[]
    for i,x in enumerate(persons):
        point=read("mom_"+x+target)
        row=[]
        for j,y in enumerate(persons):
            d,p,c=point["held"][index][i if mode=="gain_swap" else j]
            _,e,b=read("mom_"+(x if mode=="map_swap" else y)+src)["native"][op]
            g=b/e
            if mode=="reverse":g=-g
            if mode=="fixed":g=development()
            if mode=="off":g=0
            row.append(1-(d-2*g*c+g*g*p)/d)
        v.append(row)
    v=np.array(v)
    if mode=="off":require((v==0).all(),"off")
    else:
        key=src+"to"+target+"_"+mode
        np.testing.assert_allclose(v,read("verdict")["results"][key]["matrix"],atol=1e-11,rtol=0)
    a,b,c=diag(v)
    return dict(diagonal=a.tolist(),other=b.tolist(),margin=float(c.mean()),digest=hashlib.sha256(v.tobytes()).hexdigest())
class Probe(rt.NightProbe):
    name="unseen_pair"
    unknowns=("same release","reused observed moments","no crossed hardware")
    def evolve(self,d,intent,dt):
        mode=intent.params["mode"]
        d["data"].update(mode=mode,obs=reconstruct(self.target,mode))
        return []
def run():
    rows={}
    for t in "12":
        host=rt.TransitionEngine(Probe(t),seed=233);initial=host.state.hash
        for mode in (*MODES[:-1],"off"):
            fork=host.fork_sandbox(max_steps=1)
            row=fork.engine.dispatch(rt.ActionIntent.make("alice","measure",dict(mode=mode)))
            require(row["validation"]["accepted"],"dispatch")
            twin=rt.TransitionEngine(Probe(t),seed=233);twin._restore_row(row)
            require(twin.state.hash==fork.engine.state.hash,"restore")
            require(json.loads(row["emitted_observation"]["readings_json"])==reconstruct(t,mode),"recompute")
            fork.rollback();require(host.state.hash==initial,"state")
            rows[t+"_"+mode]=row
    hypotheses=[dict(id=k,predictions=dict(same_release=1,crossed_hardware=a,phantom=b)) for k,a,b in [
        ("person_and_protocol",0,0),("portable_map",1,0),("reproducible_physical_proxy",1,1)]]
    options=[dict(id=k,cost=1,resolution=.1) for k in ("same_release","crossed_hardware","phantom")]
    next_probe=rt.choose_observation(hypotheses,options,1)
    save("replay",dict(utc=time4(),code=sha4(__file__),pete=rt.source_fingerprint(),lab=rt.fingerprint(rt.disc.__file__),
         rows=rows,hypotheses=hypotheses,options=options,conditional_probe_if_transfer=next_probe))
    print(len(rows),"restored",next_probe["choice"]["sensor"])
if __name__=="__main__":run()
