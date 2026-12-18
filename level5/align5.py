"""Locked brightness-only geometry with the first holdout's session 2 as anchor."""
from select5 import *
import align4 as a
import mom4 as m
from scipy import ndimage as nd
selected=read("selection")["selected"]
persons="".join(sorted({k[0] for k in selected}))
runs=[i+t for t in "21" for i in persons]
anchor=runs[0]
def configure():
    require(set(selected)==set(runs) and len(persons)>=3,"paired coverage")
    a.keys=m.keys=runs
def bind(k):
    r=selected[k];meta=read("input_"+k)
    require(meta["run"]==k and meta["whole"] and meta["original"]==r["image"] and
      meta["sha256"]==r["image"]["sha"] and meta["bytes"]==r["image"]["size"],"MRI checksum")
    require(sha4(D/(r["t"]+".txt"))==r["stage"]["sha"],"stage hash")
    n,i=score(r)
    require(len(i)==r["eligible"]==meta["eligible"] and n==r["volumes"],"frame count")
    check_frames(k,n,i,meta)
    return i
def fit(k):
    start=time4()
    bind(k)
    f=a.readref(anchor);b=a.readref(k)
    fix=a.reg3.fixed_image(f["mag"],f["aff"])
    mov=a.reg3.fixed_image(b["mag"],b["aff"])
    if k==anchor:
        h=a.reg3.mi(f["mag"],f["mag"])
        qc=dict(MI_before=h,MI_after=h,parameters_rad_mm=[0.]*6,center_mm=[0.]*3,wrong_shift_MI=[0.]*6)
        fitted=b["mag"]
    else:fitted,qc=a.reg3.reg(fix,mov)
    H=np.linalg.inv(a.mat(b["aff"]))@a.transform(qc)@a.mat(f["aff"])
    pos=np.indices((50,72,96))[:,2:-2:4,2:-2:4,2:-2:4].reshape(3,-1)
    src=H[:3,:3]@pos+H[:3,3,None]
    use=np.all((src>=1)&(src<np.array([49,71,95])[:,None]),axis=0)
    err=float(np.max(abs(nd.map_coordinates(b["mag"],src[:,use],order=1)-fitted[tuple(pos[:,use])]))/np.max(b["mag"]))
    require(err<5e-5 and abs(np.linalg.det(H[:3,:3])-1)<1e-4,"geometry")
    flag=bool(qc['MI_after']+1e-6<max([qc['MI_before']]+qc['wrong_shift_MI']) or max(abs(np.array(qc["parameters_rad_mm"][:3])))>.45)
    save("align_"+k,dict(run=k,start=start,end=time4(),qc=qc,array_error=err,flag=flag,H=H.tolist(),
         anchor=anchor,source=read("input_"+k)["ref_sha"],code=sha4(__file__),registration=sha4(a.reg3.__file__)))
    print(k,"MI",qc["MI_before"],qc["MI_after"],"flag",flag,flush=True)
def overview():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(persons),6,figsize=(12,2*len(persons)))
    f=a.readref(anchor)["mag"]
    for i,s in enumerate(persons):
        for j,ses in enumerate("12"):
            k=s+ses;b=a.readref(k);H=np.array(read("align_"+k)["H"])
            v=nd.affine_transform(b["mag"],H,order=1)
            for l,z in enumerate([16,25,34]):
                ax=axes[i,3*j+l]
                ax.imshow(v[z].T,cmap="gray",vmin=0,vmax=np.percentile(v,99.5))
                ax.contour(nd.gaussian_filter(f[z].T,1.5),levels=[.4*np.percentile(f,95)],colors=["#efad45"],linewidths=.55)
                ax.set_xticks([]);ax.set_yticks([])
                if l==0:ax.set_ylabel(k)
    fig.tight_layout();fig.savefig(D/"overlay.png",dpi=90);plt.close(fig)
if __name__=="__main__":
    configure()
    for k in runs:
        if (P/("input_"+k+".json")).exists() and not (P/("align_"+k+".json")).exists():fit(k)
    if all((P/("align_"+k+".json")).exists() for k in runs):overview()
