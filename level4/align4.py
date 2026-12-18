"""Reference-only geometry. A0 fixed. Transform maps anchor array coordinates into each donor."""
from select4 import *
from extract import Z,header,masks
import gzip
sys.path.insert(0,str(Path.cwd()/"level3"))
import register as reg3
from scipy import ndimage as nd
import SimpleITK as sitk
keys=[k+s for s in "021" for k in K]
def origin(k):
    src=Path("data")/(k[0]+".nii.gz")
    require(sha4(src)==json.loads(Path("level3/evidence/front_"+k[0]+".json").read_text())["source"],"old image")
    with gzip.open(src) as f:
        n,aff=header(f.read(352))
        a=np.frombuffer(f.read(16*50*72*96*8),dtype='<c8').reshape(16,50,72,96)
    out=D/(k+"_ref.npz")
    np.savez(out,first=a[:8].mean(0),second=a[8:].mean(0),ref=a.mean(0),mag=abs(a).mean(0),aff=aff)
    save4("input_"+k,dict(run=k,ref_sha=sha4(out),utc=time4(),orientation=aff.tolist(),frames=n,code=sha4(__file__)))
def readref(k):
    p=D/(k+"_ref.npz")
    require(sha4(p)==read4("input_"+k)["ref_sha"],"reference")
    with np.load(p) as z:return dict(z)
def mat(aff):
    a=np.eye(4)
    a[:3]=np.diag([-1,-1,1])@aff[:,[2,1,0,3]]
    return a
def transform(q):
    t=sitk.Euler3DTransform()
    t.SetCenter(q["center_mm"]);t.SetParameters(q["parameters_rad_mm"])
    r=np.eye(4);r[:3,:3]=np.array(t.GetMatrix()).reshape(3,3)
    r[:3,3]=t.TransformPoint([0.]*3)
    return r
def register(k):
    start=time4();a=readref("A0");b=readref(k)
    fix=reg3.fixed_image(a["mag"],a["aff"])
    mov=reg3.fixed_image(b["mag"],b["aff"])
    if k=="A0":
        h=reg3.mi(a["mag"],a["mag"])
        qc=dict(MI_before=h,MI_after=h,parameters_rad_mm=[0.]*6,center_mm=[0.]*3,wrong_shift_MI=[0.]*6)
        fitted=b["mag"]
    else:fitted,qc=reg3.reg(fix,mov)
    H=np.linalg.inv(mat(b["aff"]))@transform(qc)@mat(a["aff"])
    # Independent array resampling check on the interior, ignoring ITK's half-voxel extrapolation.
    pos=np.indices((50,72,96))[:,2:-2:4,2:-2:4,2:-2:4].reshape(3,-1)
    src=H[:3,:3]@pos+H[:3,3,None]
    use=np.all((src>=1)&(src<np.array([49,71,95])[:,None]),axis=0)
    d=nd.map_coordinates(b["mag"],src[:,use],order=1)-fitted[tuple(pos[:,use])]
    err=float(np.max(abs(d))/np.max(b["mag"]))
    require(err<5e-5,"geometry mismatch")
    flag=bool(qc['MI_after']+1e-6<max([qc['MI_before']]+qc['wrong_shift_MI']) or max(abs(np.array(qc["parameters_rad_mm"][:3])))>.45)
    save4("align_"+k,dict(run=k,start=start,end=time4(),qc=qc,array_error=err,flag=flag,H=H.tolist(),
         source=read4("input_"+k)["ref_sha"],code=sha4(__file__),registration=sha4(reg3.__file__)))
    print(k,np.round([qc["MI_before"],qc["MI_after"],err],5),flag,flush=True)
def overview():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(6,3,figsize=(6,10))
    a=readref('A0')["mag"]
    for i,k in enumerate(K):
        for j,s in enumerate("021"):
            x=ax[i,j];v=readref(k+s)
            H=np.array(read4("align_"+k+s)["H"])
            w=nd.affine_transform(v["mag"],H,order=1)
            x.imshow(w[25].T,cmap='gray',vmin=0,vmax=np.percentile(w,99.6))
            x.contour(nd.gaussian_filter(a[25].T,1.5),levels=[.4*np.percentile(a,95)],colors=['#efad45'],linewidths=.5)
            x.set_xticks([]);x.set_yticks([])
            if i==0:x.set_title(["Old","Same night","Other night"][j])
            if j==0:x.set_ylabel(k)
    fig.tight_layout();fig.savefig(D/"alignment.png",dpi=95)
if __name__=='__main__':
    for k in sys.argv[1:] or keys:
        if k[1]=='0' and not (P/("input_"+k+".json")).exists():origin(k)
        if (P/("input_"+k+".json")).exists() and not (P/("align_"+k+".json")).exists():register(k)
    if all((P/("align_"+k+".json")).exists() for k in keys):overview()
