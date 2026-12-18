"""Rigid multicontrast alignment in LPS mm, no fitted dynamic phase terms."""
from obtain import *
import sys,gzip
sys.path[:0]=[str(Path.cwd()),str(D/'itk')]
import SimpleITK as sitk
import numpy as np
from scipy import ndimage as nd
from extract import Z,header,masks,require
sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
def read(name):return json.loads((P/(name+".json")).read_text())
def template(k):
    p=D/(k+".nii.gz")
    with gzip.open(p) as f:
        n,aff=header(f.read(352))
        a=np.frombuffer(f.read(16*50*72*96*8),dtype="<c8").reshape(16,50,72,96)
    return a.mean(0).astype(complex),abs(a).mean(0),aff
def fixed_image(f,aff):
    im=sitk.GetImageFromArray(f.astype("float32"))
    mat=np.diag([-1,-1,1])@aff
    space=np.linalg.norm(mat[:,:3],axis=0)
    q=mat[:,:3]/space
    require(np.max(abs(q.T@q-np.eye(3)))<1e-4,"direction")
    im.SetOrigin(mat[:,3].tolist());im.SetSpacing(space.tolist());im.SetDirection(q.flatten().tolist())
    return im
def mi(a,b):
    h=np.histogram2d(a.ravel(),b.ravel(),bins=48)[0]
    h/=h.sum()
    m=h.sum(0)[None,:]*h.sum(1)[:,None]
    return float((h[h>0]*np.log(h[h>0]/m[h>0])).sum())
def reg(fix,moving):
    init=sitk.Euler3DTransform()
    init.SetCenter(fix.TransformContinuousIndexToPhysicalPoint([47.5,35.5,24.5]))
    reg=sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(40)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetMetricSamplingStrategy(reg.NONE)
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=1.4,minStep=.025,numberOfIterations=75,relaxationFactor=.65)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([3,2,1])
    reg.SetSmoothingSigmasPerLevel([2.,1.,0.])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(init,inPlace=True)
    def get(t):return sitk.GetArrayFromImage(sitk.Resample(moving,fix,t,sitk.sitkLinear,0.,sitk.sitkFloat32))
    a=sitk.GetArrayFromImage(fix)
    first=mi(a,get(init))
    reg.Execute(fix,moving)
    arr=get(init)
    mi0=mi(a,arr)
    par=list(init.GetParameters())
    return arr,dict(MI_before=first,MI_after=mi0,parameters_rad_mm=par,center_mm=list(init.GetCenter()),
      stop=reg.GetOptimizerStopConditionDescription(),wrong_shift_MI=[mi(a,np.roll(arr,j,axis=i)) for i in [0,1,2] for j in [-4,4]])
def make(k):
    start=now()
    ref,img,aff=template(k)
    fix=fixed_image(img,aff)
    maps=[];log={}
    for item in read("source_"+k)["files"]:
        path=D/item["name"]
        require(sha(path)==item["sha256"],"bound anatomy")
        src=sitk.ReadImage(str(path),sitk.sitkFloat32)
        require(src.GetDimension()==3,"not 3D")
        x,r=reg(fix,src)
        r["shape"]=src.GetSize();r["spacing"]=src.GetSpacing()
        r["flag"]=bool(r["MI_after"]<max([r["MI_before"]]+r["wrong_shift_MI"]) or
                       max(abs(np.array(r["parameters_rad_mm"][:3])))>.45)
        log[path.name]=r
        print(k,path.name,round(r["MI_before"],3),round(r["MI_after"],3),np.round(r["parameters_rad_mm"],3),r["flag"],flush=True)
        maps.append(x)
    mask=np.stack([row[0] for row in masks(ref[Z])])
    a,b=[v[Z].astype(float) for v in maps]
    # Bright T2, dark but nonzero T1, local normalization. Proxy for fluid-rich voxels only.
    valid=mask&(a>0)&(b>0)
    interior=nd.distance_transform_edt(np.pad(mask,1))[1:-1,1:-1,1:-1]>=2
    med=[np.median(v[valid]) for v in [a,b]]
    def norm(v):
        gf=lambda q:nd.gaussian_filter(q,(3,5,5))
        return v/(gf(v*valid)/np.maximum(gf(valid.astype(float)),1e-5)+1e-6)
    x,y=norm(a),norm(b)
    score=y-x
    quality=valid&(a>.08*med[0])&(b>.08*med[1])
    pool=quality&interior
    low,high=np.percentile(score[pool],[75,98])
    weight=np.clip((score-low)/(high-low),0,1)*quality
    # Smooth support boundary, suppress superficial and out-of-volume cells.
    weight*=np.minimum(1,nd.distance_transform_edt(mask)/2)
    require(0<low<high and np.isfinite(weight).all(),"map")
    dst=D/(k+"_struct.npz")
    np.savez(dst,t1=a,t2=b,f=weight,valid=quality)
    save("reg_"+k,dict(start=start,end=now(),source=read("source_"+k),align=log,
        orientation=aff.tolist(),percentile_limits=[low,high],fraction_valid=float(quality[mask].mean()),
        map_mean=float(weight[mask].mean()),cache=sha(dst),code=sha(Path(__file__)),simpleitk=sitk.Version_VersionString()))
def overview():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(6,5,figsize=(9,10))
    for i,k in enumerate("ABCDEF"):
        ref,mag,_=template(k)
        with np.load(D/(k+"_struct.npz")) as z:a,b,c=z['t1'],z['t2'],z['f']
        j=14
        for l,v in enumerate([mag[Z],a,b,c,mag[Z]]):
            ax=axes[i,l]
            ax.imshow(v[j].T,cmap="gray" if l!=3 else "viridis",vmin=0,vmax=np.percentile(v,99.8))
            if l==4:ax.contour(c[j].T,levels=[.55],colors=["orange"],linewidths=.5)
            ax.set_xticks([]);ax.set_yticks([])
            if not i:ax.set_title(["EPI","T1w","T2w","Proxy","Overlay"][l])
            if not l:ax.set_ylabel(k)
    plt.tight_layout();fig.savefig(D/"qc3.png",dpi=110)
if __name__=="__main__":
    for k in sys.argv[1:] or "ABCDEF":make(k)
    if all((D/(k+"_struct.npz")).exists() for k in "ABCDEF"):overview()
