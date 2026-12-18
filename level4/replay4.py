"""Replay interventions on measured cross-products, with independent score recomputation."""
from judge import *
sys.path.insert(0,str(Path.cwd()/"level3"))
from fields import *
from worlds import Scanner,BasePack,TransitionEngine,source_fingerprint,Law,ActionIntent,choose_observation,disc,fingerprint
# Avoid collisions between study constants and legacy modules.
import judge as j
from select4 import read4,save4,sha4,time4
def compute(target,mode):
    other="0" if target=="1" else "1"
    arm="diff" if mode=="changes" else "shift" if mode=="shift" else "level"
    frame="raw" if mode=="raw" else "aligned"
    vals=[]
    for person in j.K:
        point=j.m(person+target)
        row=[]
        for donor in j.K:
            key=frame+"_"+donor+other
            idx=point["names"].index(key)
            d,p,c=point["stats"][arm][0][idx]
            _,e,b=j.m(donor+other)["source_fit"][int(arm=="diff")]
            a=b/e
            if mode=="off":a=0.
            if mode=="positive":a=max(0,a)
            if mode=="reverse":a=-a
            row.append(1-(d-2*a*c+a*a*p)/d)
        vals.append(row)
    v=np.array(vals)
    gains={"reverse":"reverse","positive":"source_pos"}
    if mode=="off":require(np.all(v==0),"zero")
    else:
        key=f"{target}from{other}_{frame}_{arm}_{gains.get(mode,'source')}"
        require(np.max(abs(v-np.array(j.read4("matrices")["results"][key]["matrix"])))<1e-11,"grid")
    a,b,c=j.means(v)
    return dict(diagonal=a.tolist(),other=b.tolist(),margin=float(c.mean()),digest=hashlib.sha256(v.tobytes()).hexdigest())
class NightProbe(Scanner):
    name="run_transfer"
    unknowns=("no new acquisition","empirical summaries","uncontrolled scanner and anatomy")
    def __init__(self,target):
        BasePack.__init__(self,frame="conditional transfer/target "+target)
        self.target=target
        self.laws=(Law("sse","1","retained measured second moments","fixed gain, donor frame, time control",
                       ("normalized squared error",),"same participants"),)
    def evolve(self,d,intent,dt):
        key=intent.params["mode"]
        d["data"]["obs"]=compute(self.target,key)
        d["data"]["mode"]=key
        return []
def run():
    states={}
    for target in "10":
        host=TransitionEngine(NightProbe(target),seed=233)
        start=host.state.hash
        for mode in ["full","off","raw","shift","changes","positive","reverse"]:
            fork=host.fork_sandbox(max_steps=1);eng=fork.engine
            row=eng.dispatch(ActionIntent.make("alice","measure",dict(mode=mode)))
            require(row["validation"]["accepted"],"dispatch")
            twin=TransitionEngine(NightProbe(target),seed=233);twin._restore_row(row)
            require(twin.state.hash==eng.state.hash and compute(target,mode)==json.loads(row["emitted_observation"]["readings_json"]),"replay")
            fork.rollback();require(host.state.hash==start,"rollback")
            states[target+"_"+mode]=row
    # Ideal binary predictions of persistence under changed measurement conditions.
    hypoth=[dict(id=k,predictions=dict(same=1,night=a,site=b)) for k,a,b in
           [("run_only",0,0),("recurring_same_setup",1,0),("portable_person",1,1)]]
    opts=[dict(id=t,cost=1,resolution=.1) for t in ["same","night","site"]]
    already=choose_observation(hypoth,opts[:2],2)
    additional=choose_observation(hypoth[1:],opts,1)
    require(additional["choice"]["sensor"]=="site","unidentifiable setup")
    save4("replay",dict(utc=time4(),code=sha4(__file__),pete=source_fingerprint(),lab=fingerprint(disc.__file__),
         rows=states,assumed_binary_hypotheses=hypoth,prior_options=already,recurrence_pair=additional))
    print(len(states),"replays",additional["choice"]["sensor"])
if __name__=="__main__":run()
