"""Numerical controls under Pete. Replay a measured geometry slice plus analytic two-flank model."""
from fields import *
from worlds import Scanner,BasePack,TransitionEngine,source_fingerprint,Law,ActionIntent,choose_observation,disc,fingerprint
def flank(dx,delta):
    x=np.array([-1.,1.])
    def z(x):
        f=np.maximum(0,1-abs(x)/2)
        return 1-f+f*np.exp(1j*delta)
    return np.angle(z(x+dx)*z(x).conj())
def bind(k):
    sel,mask,idx,o,e,phys,mo,s,t,v=inputs(k)
    _,(F,A,B),_=next(a for a in maps(k,mask) if a[0]==k)
    j=14
    m,x,y,l,r=sel[j];w=l|r
    f,a,b=[p[j,m][w] for p in (F,A,B)]
    return (s[:,j,None]*x[w],f,a,b,t[:,j],v[:,j],l[w],r[w])
def emit(data,mode):
    rigid,f,a,b,t,v,L,R=data
    if mode=="off":rigid=rigid*0;t=t*0;v=v*0
    if mode=="no_local":t=t*0
    if mode=="no_flow":v=t;b=a
    sign={"reverse":-1,"balanced":0}.get(mode,1)
    z=mix(rigid,f,a,b,t,v,sign)
    p=pair(z,L,R)
    return dict(phase_sine_sha=hashlib.sha256(p.tobytes()).hexdigest(),rms=g.rms(p),
        max_brightness_loss=float(1-abs(z).min()),flank_rad=flank(0. if mode=="off" else .1,.2).tolist()),p
class Probe(Scanner):
    name="two_component"
    unknowns=("no measured flow","unknown moment","effective fractions")
    def __init__(self,data,k):
        BasePack.__init__(self,frame="anatomy/"+k)
        self.data=data
        self.laws=(Law("mixture","1","instantaneous velocity, fixed moment","phasor mixture and boundary shift",
            ("m","s","rad","T"),"illustrative counterfactual"),)
    def evolve(self,d,intent,dt):
        mode=intent.params["mode"]
        d["data"]["obs"]=emit(self.data,mode)[0]
        d["data"]["mode"]=mode
        return []
def main():
    rows={};start=now()
    for k in KEYS:
        data=bind(k);host=TransitionEngine(Probe(data,k),seed=233)
        state=host.state.hash;receipts={};signals={}
        with np.load(D/(k+"_counter.npz")) as h:known=dict(h)
        for mode in ["full","off","balanced","reverse","no_local","no_flow"]:
            fork=host.fork_sandbox(max_steps=1);eng=fork.engine
            row=eng.dispatch(ActionIntent.make("alice","measure",dict(mode=mode)))
            require(row["validation"]["accepted"],"dispatch")
            dup=TransitionEngine(Probe(data,k),seed=233);dup._restore_row(row)
            obs,p=emit(data,mode)
            require(dup.state.hash==eng.state.hash and obs==json.loads(row["emitted_observation"]["readings_json"]),"replay")
            if mode in ["full","no_local","no_flow"]:
                require(np.max(abs(p-known[k if mode=="full" else mode][:,14]))<1e-12,"empirical branch")
            fork.rollback();require(host.state.hash==state,"rollback")
            signals[mode]=p;receipts[mode]=row
        require(np.max(abs(signals["full"]+signals["reverse"]))<1e-12 and np.max(abs(signals["off"]))==0 and np.max(abs(signals["balanced"]))==0,"polarity")
        rows[k]=receipts
        print(k,len(receipts),"replayed",flush=True)
    scenarios=[dict(shift=dx,contrast=dd,phase=flank(dx,dd).tolist()) for dx in [-.1,0,.1] for dd in [-.2,0,.2]]
    hypotheses=[dict(id=lab,predictions=dict(nominal=1.,balanced=1-a,reverse=1-2*a))
         for lab,a in [("encoded",1.),("boundary",0.),("neural",0.),("mixture",.5)]]
    plans=[dict(id=s,cost=1,resolution=.01) for s in ["nominal","reverse","balanced"]]
    pick=choose_observation(hypotheses,plans,1)
    require(pick["choice"]["separated_pairs"]==5,"unresolved pair")
    save("replay",dict(start=start,end=now(),receipts=rows,analytic=scenarios,pete=source_fingerprint(),
         lab=fingerprint(disc.__file__),code=sha(Path(__file__)),interventions=hypotheses,decision=pick))
if __name__=="__main__":main()
