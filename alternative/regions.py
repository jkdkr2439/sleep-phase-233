"""Read every eligible phase volume once. Store only slice summaries in ignored cache."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"invariance"),str(ROOT),str(ROOT/"audit")]
import measure as m
import numpy as np, gzip
from identity import require,stamp,checksum,DATA
OUT=ROOT/"alternative"/"evidence"
OUT.mkdir(exist_ok=True)
def save(name,x):
    p=OUT/(name+".json")
    t=p.with_suffix(".tmp")
    t.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n",encoding="utf8")
    t.replace(p)
def load(name):return json.loads((OUT/(name+".json")).read_text(encoding="utf8"))
def paths(k):return DATA/(k+"_mechanical.npz")
def design(ref):
    masks=[];pairs=[];support=[]
    for j,(mask,_,w,_) in enumerate(m.masks(ref)):
        row,col=np.where(mask)
        u=(np.median(row)-row)*.0025
        v=(np.median(col)-col)*.0025
        post=(v<-.12*48*.0025)
        left=w[0]<0;right=w[0]>0
        require(not np.any(post&(left|right)),"regions overlap")
        def padded(a):
            z=np.zeros_like(mask,dtype=bool);z[mask]=a;return z
        P=padded(post)
        # First item of each pair is 20 mm farther right or anterior.
        both=[P[:-8,:]&P[8:,:],P[:,:-8]&P[:,8:]]
        require(min(x.sum() for x in both)>=8,"missing slope support")
        pairs.append(both)
        masks.append((mask,u,v,left,right))
        support.append([int(a.sum()) for a in (left,right,post,*both)])
    return masks,pairs,support
def fields(k):
    start=stamp()
    pins=m.fileset(k)
    require(pins==m.read(f"run_{k}.json")["inputs"],"source pin")
    n,ids,_=m.design(k)
    with np.load(DATA/f"{k}.npz") as f:
        lab=f["lab"];motion=f["motion"]
    require(np.allclose(motion,np.loadtxt(DATA/f"{k}.1D")),"motion")
    keep=np.flatnonzero(lab>0)
    idx={int(i):j for j,i in enumerate(keep)}
    names=["sx","sy","post_coherence_x","post_coherence_y","target","prediction","magnitude","sep_x","sep_y","front_coherence","front_angle","pred_angle"]
    vals=np.zeros((len(keep),len(m.Z),len(names)))
    with gzip.open(DATA/f"{k}.nii.gz") as f:
        require(m.header(f.read(352))[0]==n,"metadata")
        def grab():return np.frombuffer(f.read(50*72*96*8),dtype="<c8").reshape(50,72,96)[m.Z]
        first=[grab() for i in range(16)]
        ref=np.mean(first,axis=0).astype(complex)
        masks,pairs,support=design(ref)
        for i in range(n):
            z=first[i] if i<16 else grab()
            if i not in idx:continue
            for j,(mask,u,v,l,r) in enumerate(masks):
                source=z[j][mask].astype(complex)
                anchor=ref[j][mask]
                require(np.all(np.isfinite(source)) and np.min(abs(source))>0 and np.min(abs(anchor))>0,"undefined phase")
                rot=source*anchor.conj()
                unit=rot/abs(rot)
                p=np.zeros_like(mask,dtype=complex);p[mask]=unit
                a,b=pairs[j]
                x=(p[:-8,:][a]*p[8:,:][a].conj()).mean()
                y=(p[:,:-8][b]*p[:,8:][b].conj()).mean()
                sx,sy=np.angle(x)/.020,np.angle(y)/.020
                pred=np.exp(1j*(sx*u+sy*v))
                def contrast(t):return t[r].mean()*t[l].mean().conjugate()
                obs,model=contrast(unit),contrast(pred)
                require(min(abs(obs),abs(model),abs(x),abs(y))>0,"singular resultant")
                mag=abs(source)/abs(anchor)
                vals[idx[i],j]=[sx,sy,abs(x),abs(y),obs.imag/abs(obs),model.imag/abs(model),
                    mag[r].mean()-mag[l].mean(),u[r].mean()-u[l].mean(),v[r].mean()-v[l].mean(),
                    abs(obs),np.angle(obs),np.angle(model)]
        require(not f.read(1),"trailing")
    require(np.isfinite(vals).all(),"nonfinite")
    np.savez(paths(k),keep=keep,**dict(zip(names,vals.transpose(2,0,1))))
    report=dict(start=start,end=stamp(),run=k,pins=pins,analyzer=checksum(Path(__file__)),
         source_measure=checksum(ROOT/"invariance"/"measure.py"),samples=len(keep),slices=len(m.Z),
         support_columns=["left","right","posterior","pairs_x","pairs_y"],support=support,
         summary_columns=["min","p05","median","p95","max"],
         summary={key:np.percentile(v,[0,5,50,95,100]).tolist() for key,v in zip(names,vals.transpose(2,0,1))},
         cache={key:__import__("hashlib").sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for key,v in dict(np.load(paths(k))).items()})
    save("regions_"+k,report)
    print(k,report["samples"],np.min(support,axis=0),report["summary"]["sx"],flush=True)
if __name__=="__main__":
    for k in sys.argv[1:] or "ABCDEF":fields(k)
