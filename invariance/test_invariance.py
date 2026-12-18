"""Read only. Run at project root with the local caches. Verify all donors and known identities."""
from measure import *
import math,csv,scipy,itertools,platform
def check():
    print("Python",platform.python_version(),"NumPy",np.__version__,"SciPy",scipy.__version__)
    src=read('source.json')
    require(len(src['attachments'])==6 and all(checksum(DATA/r['file'])==r['sha256'] for r in src['attachments']),"src")
    require(checksum(DATA/"anthropic233.json")==src["manifest_sha256"],"page")
    for n in range(1,6):
        for xs in itertools.product(range(n),repeat=3):
            for u,v in itertools.product(range(-2,3),repeat=2):
                w=[u,v,-u-v]
                b=[sum(t*(x+n*(x<c)) for x,t in zip(xs,w)) for c in range(n)]
                require(sum(b)==0 and (not any(b) or min(b)<0<max(b)),"finite")
                equal=all(sum(t for x,t in zip(xs,w) if x==q)==0 for q in set(xs))
                require(equal==(len(set(b))==1),"group criterion")
    print("Discrete n=1..5 all 3-point triples and weights u,v in [-2,2], centered. OK")
    engine=read("engine.json")
    require(engine["restored"]==len(read("forks.json"))==6 and engine["diagnostic"]["no_access"]["status"]=="UNKNOWN","forks")
    c=read("census.json")
    require(sum(c["degrees"].values())==c["n"]==14833 and abs(c["mean"]+90/7)<1e-11,"toy census")
    elements=pairs=frames=matched=0
    for k in "ABCDEF":
        r=read(f"run_{k}.json")
        require(r["elements"]==r["pairs"]*r["voxels"] and r["exact_pi_increment_and_frame"]==[0,0],"obs")
        pairs+=r["pairs"];elements+=r["elements"]
        for field in ["angle_then_difference","ratio_then_angle"]:
            b=np.array(r[field]['grid'])
            require(len(b)==360 and b.min()<0<b.max() and np.all(np.isfinite(b)),"grid")
            local=b[abs(DEG)>=165]
            require(bool(local.min()<0<local.max())==(field=="angle_then_difference" and k=="E"),"local")
        require(max(r[t] for t in ['sine_relabel_max_error','static_reference_max_error','canonical_difference_max_error'])<1e-12,"invariance")
        if k in "DEF":
            f=read(f"trace_{k}.json")
            require(sum(x[1] for x in f["pair_log"])==f["switched"] and
                    sum(x[2] for x in f["pair_log"])==r["boundary_crossings"],"count")
            require(abs(fsum0(f)-r["angle_then_difference"]["grid"][-1])<1e-12,"direct")
        s=read(f"swap_{k}.json")
        if s["failed"]:
            print(k,"planned match unavailable",s["round"])
            s=read(f"swap_{k}_1.json")
        require(not s["failed"] and len(s["rows"])==s["planned"]+1,"swap")
        ids=np.array(s["volume_index"])
        lab=np.load(DATA/f"{k}.npz")["lab"]
        require(np.array_equal(np.flatnonzero(lab),ids),"coverage")
        frames+=len(ids)
        past=[]
        for a in s['rows'][1:]:
            p=np.array(a["donor_by_slice"])
            require(hashlib.sha256(p.astype("<i4").tobytes()).hexdigest()==a["donor_sha256"],"donor hash")
            require(p.shape==(len(ids),26) and np.all(np.sort(p,axis=0)==ids[:,None]),"permutation")
            require(np.all(lab[p]==lab[ids,None]) and np.min(abs(p-ids[:,None]))>=4 and
                    all(np.all(p!=z) for z in past),"support")
            past.append(p)
            matched+=p.size
        print(k,"OK",r["elements"],"voxel pairs",len(past),"donor rounds")
    print("TOTAL",frames,"volumes",pairs,"adjacent pairs",elements,"voxel pairs",matched,"donor links")
    print("PASS engineering checks only")
def fsum0(f):return f["slopes"]["original"]+math.fsum(x[3] for x in f["pair_log"])
if __name__=="__main__":check()
