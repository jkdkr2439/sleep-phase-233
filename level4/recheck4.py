"""Dispatch and restore interventions using the observed increment moments."""
import replay4 as rt
import judge as j
import numpy as np
import json
def measured(target,mode):
    v=j.read4('increments');h=target+'from'+str(1-int(target))
    label='sin_delta';arm=mode
    if mode in v['operators']:label=mode;arm="source"
    t=v['operators'].index(label)
    rows=[]
    for k in j.K:
        r=v['data'][k+target];row=[]
        for i,src in enumerate(r['donors']):
            shape=j.K.index(k) if arm=="gain_only" else i
            coef=k+src[-1] if arm=="shape_only" else src
            D,P,C=r['held'][t][int(arm=="shift")][shape]
            _,e,b=v["data"][coef]["native"][t]
            g=b/e
            row.append(1-(D-2*g*C+g*g*P)/D)
        rows.append(row)
    key=h+"_"+label+"_"+arm
    np.testing.assert_allclose(rows,v['results'][key]['matrix'],atol=1e-12)
    return dict(key=key,skill=np.diag(rows).tolist(),margin=j.summary(np.array(rows))["margin"])
class PhaseProbe(rt.NightProbe):
    name="phase_increment"
    def evolve(self,d,intent,dt):
        mode=intent.params["mode"]
        d["data"]["obs"]=measured(self.target,mode)
        d["data"]["mode"]=mode
        return []
def main():
    rows={}
    for s in "01":
        host=rt.TransitionEngine(PhaseProbe(s),seed=233);initial=host.state.hash
        for mode in ("sin_delta","delta_sin","principal","chord","shape_only","gain_only","shift"):
            fork=host.fork_sandbox(max_steps=1)
            row=fork.engine.dispatch(rt.ActionIntent.make("alice","measure",dict(mode=mode)))
            j.require(row["validation"]["accepted"],"intervention")
            twin=rt.TransitionEngine(PhaseProbe(s),seed=233);twin._restore_row(row)
            j.require(twin.state.hash==fork.engine.state.hash,"restore")
            j.require(json.loads(row["emitted_observation"]["readings_json"])==measured(s,mode),"scores")
            fork.rollback();j.require(host.state.hash==initial,"state")
            rows[s+"_"+mode]=row
    j.save4("recheck",dict(utc=j.time4(),code=j.sha4(__file__),pete=rt.source_fingerprint(),rows=rows))
    print(len(rows),"replays")
if __name__=="__main__":main()
