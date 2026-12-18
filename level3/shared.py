"""C57 common support, independent references and velocity differences."""
from boundary import *
from level3.predict import local
import itertools
def references():
    refs={};supp=[]
    for k in KEYS:
        with gzip.open(D/(k+".nii.gz")) as f:
            f.read(352)
            a=np.frombuffer(f.read(16*50*72*96*8),dtype="<c8").reshape(16,50,72,96)[:,Z].copy()
        refs[k]=[]
        for part in (a[:8],a[8:]):
            ref=part.mean(0).astype(complex)
            mk=np.stack([m[0] for m in masks(ref)])
            supp.append(nd.binary_erosion(mk))
            refs[k].append((ref,measured_grad(ref)))
    return refs,np.logical_and.reduce(supp)
def collect(out,folds,key,p,y):
    # Training and held second moments after subtracting train means.
    tab=out.setdefault(key,np.zeros((4,2,3)))
    for i,(tr,te) in enumerate(folds):
        avgP=p[tr].mean(0);avgY=y[tr].mean(0)
        for j,ix in enumerate((tr,te)):
            x=p[ix]-avgP;t=y[ix]-avgY
            tab[i,j]+=[np.sum(t*t),np.sum(x*x),np.sum(t*x)]
def score(v):
    a=v[:,0,2]/v[:,0,1];D,E,C=v[:,1].T
    def delta(p):return float((2*p*C-p*p*E).sum()/D.sum())
    return dict(skill=delta(a),positive=delta(np.maximum(a,0)),gains=a.tolist(),moments=v.tolist())
def run(k,refs,support):
    start=now();ref,mag,aff=template(k)
    sel,_,_=g.design(ref[Z]);grad=np.stack(np.gradient(mag),axis=-1)[Z]
    dst=D/(k+"_front.npz")
    require(sha(dst)==read("front_"+k)["sha"],"front")
    with np.load(dst) as z:idx=z["idx"];ph=z["phase"];bright=z["intensity"]
    with np.load(D/(k+"_struct.npz")) as z:f=z["f"]
    trte=list(g.folds(idx))
    adj=np.flatnonzero(np.diff(idx)==1)
    pairs=[]
    for tr,te in trte:
        def valid(part):return np.flatnonzero(np.isin(adj,part)&np.isin(adj+1,part))
        pairs.append((valid(tr),valid(te)))
    out={};pos=0;cells=[]
    for j,(m,x,y,l,r) in enumerate(sel):
        w=l|r;stop=pos+w.sum()
        sl=ph[:,pos:stop].astype(float);inten=bright[:,pos:stop].astype(float);pos=stop
        if j in (0,len(sel)-1):continue
        full=np.zeros_like(m);full[m]=w
        inside=full&(nd.distance_transform_edt(m)>3)&support[j]
        keep=inside[full]
        mat=np.column_stack([np.ones(keep.sum()),x[w][keep],y[w][keep]])
        retained=bool(keep.sum()>3 and np.linalg.matrix_rank(mat)==3)
        cells.append([int(Z[j]),int(keep.sum()),retained])
        if not retained:continue
        q=np.linalg.qr(mat)[0]
        xx,yy=np.where(full);tile=(xx//4+yy//4)%2
        G=grad[j,full]/mag[Z[j],full,None];frac=f[j,full]
        blocks=[]
        for side in [l[w],r[w]]:
            for t in [0,1]:
                src=side&(tile==t);dest=(side&(tile!=t))[keep]
                require(src.sum()>=10,"support")
                wt=-local(inten[:,src],G[src],1-frac[src])[:,:3]
                flat=-local(inten[:,src],G[src],np.ones(src.sum()))[:,:3]
                blocks.append((dest,wt,flat))
        for n in [0,1]:
            origin=refs[k][1-n][0][j,inside]
            change=np.angle(ref[Z[j],inside]*origin.conj())
            target=irreducible(np.sin(sl[:,keep]+change),q)
            yd=target[adj+1]-target[adj]
            for key in KEYS:
                field=refs[key][n][1][j,inside]
                for lab in ["tissue","uniform"]:
                    p=np.zeros_like(target)
                    for dest,wt,flat in blocks:
                        p[:,dest]=(wt if lab=="tissue" else flat)@field[dest].T
                    p=irreducible(p,q)
                    collect(out,trte,f"{n}_{lab}_{key}",p,target)
                    collect(out,pairs,f"{n}_{lab}_diff_{key}",p[adj+1]-p[adj],yd)
                    if lab=="tissue":collect(out,trte,f"{n}_shift_{key}",np.roll(p,10,axis=0),target)
    result={name:score(t) for name,t in out.items()}
    save("shared_"+k,dict(start=start,end=now(),run=k,code=sha(Path(__file__)),cells=cells,
        n=sum(n for j,n,ok in cells if ok),adj_train_test=[[len(tr),len(te)] for tr,te in pairs],scores=result))
    print(k,sum(n for j,n,ok in cells if ok),[round(result["0_"+lab+"_"+k]["skill"]*100,4) for lab in ["tissue","uniform","shift","tissue_diff"]],flush=True)
def ranks(a):
    vals=np.array([sum(a[i,j] for i,j in enumerate(p))/len(a) for p in itertools.permutations(range(len(a)))])
    return dict(rank=int(1+(vals>vals[0]+1e-12).sum()),count=len(vals),actual=vals[0],others=float((a.sum()-np.trace(a))/(len(a)*(len(a)-1))),
        wins=int(np.sum(np.diag(a)==np.max(a,axis=1))),min_mean=vals.min(),max_mean=vals.max())
def assemble():
    out={};sub=[0,1,2,4,5]
    for n in ("0","1"):
        for arm in ("tissue","uniform","tissue_diff","uniform_diff","shift"):
            for sign in ("skill","positive"):
                a=np.array([[read("shared_"+k)["scores"][n+"_"+arm+"_"+d][sign] for d in KEYS] for k in KEYS])
                out[n+"_"+arm+"_"+sign]=dict(all=ranks(a),no_D=ranks(a[np.ix_(sub,sub)]),matrix=a.tolist())
    save("common",out)
if __name__=="__main__":
    refs,support=references()
    for k in sys.argv[1:] or KEYS:run(k,refs,support)
    assemble()
