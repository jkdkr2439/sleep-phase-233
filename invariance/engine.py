"""C21. Pete forks on post-measurement summaries. Deterministic mathematical controls are separate."""
from measure import OUT2, read, write, require, checksum, np, json, stamp
from worlds import (Scanner,BasePack,Law,TransitionEngine,ActionIntent,choose_observation,
                    source_fingerprint,disc,fingerprint,discriminate)
from math import fsum

class Audit(Scanner):
    name="phase_audit"
    unknowns=("no calibrated source model","no upstream response code")
    def __init__(self):
        BasePack.__init__(self,frame="counterfactual/fixed-reconstruction")
        self.laws=(Law("angle_encoding","1","frozen adjacent differences","change only the coordinate cut",
                       ("rad","1"),"recorded D E F summaries, 0 or -1 degree"),)
    def evolve(self,d,intent,dt):
        k=intent.params['run']
        move=intent.params['offset']
        require(k in ('D','E','F') and move in (0,-1),"case")
        a,b=[f"{s}_{k}.json" for s in ("run","trace")]
        r,f=read(a),read(b)
        delta=fsum(row[3] for row in f["pair_log"]) if move else 0.
        slope=f["slopes"]["original"]+delta
        require(abs(slope-r['angle_then_difference']['grid'][move])<1e-12,"pair reduction")
        d["data"]["obs"]=dict(linear=slope,shift=delta,
            canonical=f["slopes"]["wrapped_subtraction" if move else "increment"],
            moved_increment_cut=r['ratio_then_angle']['grid'][move],
            sine=r["sine"],brightness=r["relative_brightness"])
        d["data"]["inputs"]={n:checksum(OUT2/n) for n in (a,b)}
        return []

def artificial():
    # Equal phase increments in the two exposure groups. Different static starting offsets.
    x=np.array([-1,-1,1,1,-1,-1,1,1])
    delta=np.array([-3,3,-3,3,3,-3,3,-3])
    start=np.where(x<0,178,172)
    donor=np.roll(np.arange(8),1)
    require(sorted(donor.tolist())==list(range(8)) and np.all(donor!=np.arange(8)),"swap")
    def slope(x,y):return float(x@y/(x@x))
    def wrap(z):return (z+180)%360-180
    require(sorted(delta[x<0])==sorted(delta[x>0]),"increments")
    y=wrap(start+delta)-wrap(start)
    observed=dict(integer_degrees=slope(x,y),true_increment=slope(x,delta),swapped=slope(x[donor],y),
        magnitude=slope(x,np.zeros(8)),rewrapped=slope(x,wrap(y)),
        alternate_cut=slope(x,(start+delta)%360-start%360))
    require(observed["integer_degrees"]==90 and all(v==0 for k,v in observed.items() if k!="integer_degrees"),"controls")
    return dict(scope="Designed algebraic windows, one matching stratum, unit magnitude. No human samples or physiology.",
        x=x.tolist(),delta_deg=delta.tolist(),start_deg=start.tolist(),linear_deg=y.tolist(),
        donor_index=donor.tolist(),slopes=observed)
def diagnostics():
    # Identical 1-degree motion in two locations, followed by an input relabeling.
    def probe(start):
        a,b=np.deg2rad([start,start+1.])
        y=b-a
        return [float(b-a),float(np.angle(np.exp(1j*y))),float(np.sin(y))]
    values={"interior":probe(0),"seam":probe(178.5)}
    # The second endpoint is encoded one turn lower. Canonicalize only in the last two paths.
    values["seam"][0]-=2*np.pi
    h=[dict(id=op,predictions={name:arr[i] for name,arr in values.items()})
            for i,op in enumerate(["unwrapped_by_neither_step","canonical_increment","sine"])]
    opts=[dict(id=k,cost=1,resolution=1e-9) for k in values]
    return dict(scope="Numerical signatures on artificial inputs only. No upstream output observed.",
        predictions=h,select=choose_observation(h,opts,1),no_access=choose_observation(h,[],1),
        self_check=[discriminate(h,"seam",v,1e-9) for v in values["seam"]])
def main():
    host=TransitionEngine(Audit(),seed=233)
    genesis=host.state.hash
    rows={}
    for k in 'DEF':
        for off in (0,-1):
            fork=host.fork_sandbox(max_steps=1)
            eng=fork.engine
            row=eng.dispatch(ActionIntent.make("alice","measure",dict(run=k,offset=off)))
            require(row["validation"]["accepted"],"rejected")
            twin=TransitionEngine(Audit(),seed=233)
            twin._restore_row(row)
            require(eng.state.hash==twin.state.hash and dict(eng.observe("alice").readings)==
                json.loads(row["emitted_observation"]["readings_json"])==eng.state.copy_data()["data"]["obs"],"replay")
            rows[k+str(off)]=row
            fork.rollback()
            require(host.state.hash==genesis,"rollback")
    write("forks.json",rows)
    report=dict(utc=stamp(),pete_hash=source_fingerprint(),adapter_hash=fingerprint(__file__),
        lab_hash=fingerprint(disc.__file__),genesis=genesis,forks=len(rows),restored=len(rows),
        scope="Aggregate branches only. RNG unused for observations. Controls separate from replay.",
        control=artificial(),diagnostic=diagnostics())
    write("engine.json",report)
    print(len(rows),report["control"]["slopes"],report["diagnostic"]["select"])
if __name__=="__main__":main()
