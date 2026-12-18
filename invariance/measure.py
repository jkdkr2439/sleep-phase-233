"""C19. No RNG. Stream fixed masks, recheck every acquisition, record sufficient statistics."""
from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"audit")]
from identity import *
import numpy as np,gzip
import extract
from extract import masks,header,stages,eeg,Z
from sensors import paired
OUT2=ROOT/"invariance"/"evidence"
OUT2.mkdir(exist_ok=True)
T=2*np.pi
DEG=np.arange(-180,180)
def write(name,v):
    p=OUT2/name
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(p)
def read(name):return json.loads((OUT2/name).read_text(encoding="utf8"))
def fileset(k):
    docs=json.loads((OUT/("identity.json" if k in "ABCD" else "held_identity.json")).read_text())
    RUN.update(json.loads((OUT/"new_selection.json").read_text())["selected"])
    pins={row["file"]:row for row in docs["entries"]}
    verified={}
    for name,_ in files(k):
        h=checksum(DATA/name)
        require(h==pins[name]["remote_sha256"] and pins[name]["full_match"],name)
        verified[name]=h
    return verified
def design(k):
    meta=paired(k)
    n=meta["volumes"]
    x,r=eeg(k,n)
    lab=stages(k,n)
    # 60 ms = 15 samples. Echo at 36 ms = 9 samples after nominal start.
    echo=x[r[:n,None]+np.array([((z//2)+(25 if z%2==0 else 0))*15+9 for z in Z])]
    with np.load(DATA/f"{k}_sensors.npz") as f:
        require(np.max(abs(f["eeg"]-echo))<1e-9,"echo cache mismatch")
    with np.load(DATA/f"{k}.npz") as f:
        require(np.array_equal(f['lab'],lab) and np.array_equal(f['x'],x),"pilot cache mismatch")
    ids=np.flatnonzero((lab[1:]>0)&(lab[:-1]>0))+1
    dx=echo[ids]-echo[ids-1]
    dx-=dx.mean(0)
    dx/=np.sqrt(np.mean(dx**2))
    return n,ids,dx
def roi(ref):
    ii=[]; g=[]; sl=[]
    for j,(mask,conj,w,_) in enumerate(masks(ref)):
        y,x=np.where(mask)
        use=w[0]!=0
        u=(np.median(y)-y[use])*2.5
        v=(np.median(x)-x[use])*2.5
        # Chosen smooth antisymmetric spatial loading, no EEG inverse model.
        field=u/(u*u+(v-36.)**2+((Z[j]-25)*2.4)**2+20.**2)**1.5
        ii.extend(j*72*96+np.flatnonzero(mask)[use])
        sl.extend([j]*len(u));g.extend(field)
    g=np.array(g)
    return np.array(ii),g/np.sqrt(np.mean(g*g)),np.array(sl)
def add(hist,phi,q):
    # Input in [-pi,pi), lifted to [c,c+2pi) by adding a turn below c.
    idx=np.floor((phi+np.pi)*(360/T)).astype(np.int32)
    idx=np.clip(idx,0,359)
    hist+=np.bincount(idx,weights=q,minlength=360)
    return float(np.sum(q*phi))
def stats(hist,base,den):
    values=(base+T*np.r_[0.,hist.cumsum()[:-1]])/den
    local=values[np.abs(DEG)>=165]
    return dict(principal=float(values[0]),zero_start=float(values[180]),
        min=float(values.min()),max=float(values.max()),negative_cuts=int((values<0).sum()),
        grid_mean=float(values.mean()),range_near_pi=[float(local.min()),float(local.max())],
        grid=values.tolist())
def scan(k):
    begin=stamp()
    pins=fileset(k)
    n,ids,dx=design(k)
    steps={int(i):j for j,i in enumerate(ids)}
    used=set(ids)|set(ids-1)
    hist=np.zeros((2,360))
    base=np.zeros(2)
    sine=mag=den=valid_count=0
    best_err=static_err=canonical_err=0.
    edge=[0,0]
    counts=np.zeros(2,dtype=np.int64)
    with gzip.open(DATA/f"{k}.nii.gz") as f:
        nn,_=header(f.read(352))
        require(n==nn,"volume count")
        def grab():return np.frombuffer(f.read(50*72*96*8),dtype="<c8").reshape(50,72,96)[Z]
        first=[grab() for _ in range(16)]
        ref=np.mean(first,axis=0)
        ii,g,sl=roi(ref)
        anchor=ref.ravel()[ii].astype(complex)
        require(np.min(abs(anchor))>0,"reference zero")
        prev=None
        rot=np.exp(1j*(np.arange(len(ii))%17)*T/17)
        for i in range(n):
            a=first[i] if i<16 else grab()
            if i not in used:continue
            z=a.ravel()[ii].astype(complex)
            require(np.isfinite(z).all() and np.min(abs(z))>0,"undefined phase")
            p=np.angle(z*anchor.conj())
            p[p==np.pi]=-np.pi
            if i in steps:
                require(prev is not None and prev[0]==i-1,"nonadjacent")
                _,old,h=prev
                q=g*dx[steps[i],sl]
                den+=float(np.sum(q*q))
                base[0]+=add(hist[0],p,q)+add(hist[0],h,-q)
                cross=z*old.conj()
                d=np.angle(cross);d[d==np.pi]=-np.pi
                base[1]+=add(hist[1],d,q)
                sine+=np.sum(q*cross.imag/np.abs(cross))
                mag+=np.sum(q*((np.abs(z)-np.abs(old))/np.abs(anchor)))
                counts+=np.array([np.count_nonzero(abs(p-h)>np.pi),np.count_nonzero(abs(d)>np.deg2rad(165))])
                edge[0]+=int(np.count_nonzero(abs(d)==np.pi))
                edge[1]+=int(np.count_nonzero(abs(p)==np.pi))
                valid_count+=len(q)
                # Re-encode every phase below 0 by a turn. Separate changes to instrument reference.
                e=np.sin((p+T*(p<0))-(h+T*(h<0)))
                best_err=max(best_err,float(np.max(abs(e-cross.imag/np.abs(cross)))))
                alt=(z*rot)*(old*rot).conj()
                static_err=max(static_err,float(np.max(abs(alt/abs(alt)-cross/abs(cross)))))
                canonical_err=max(canonical_err,float(np.max(abs(np.angle(np.exp(1j*(p-h))-0j)-d))))
            prev=i,z,p
        require(not f.read(1),"extra image data")
    require(den>0 and valid_count==len(ids)*len(g),"design norm")
    require(abs(hist[1].sum())/den<1e-11 and abs(hist[0].sum())/den<1e-11,"centering")
    require(best_err<1e-11 and static_err<1e-11,"invariance failure")
    a,b=[stats(hist[j],base[j],den) for j in range(2)]
    result=dict(run=k,start_utc=begin,end_utc=stamp(),subjects=1,inputs=pins,pairs=len(ids),voxels=len(ii),
        elements=valid_count,design_norm2=den,angle_then_difference=a,ratio_then_angle=b,
        sine=float(sine/den),relative_brightness=float(mag/den),
        boundary_crossings=int(counts[0]),increments_near_pi=int(counts[1]),exact_pi_increment_and_frame=edge,
        sine_relabel_max_error=best_err,static_reference_max_error=static_err,
        canonical_difference_max_error=canonical_err,centered_weight_residual=(hist.sum(1)/den).tolist())
    write(f"run_{k}.json",result)
    print(k,valid_count,"first",a["principal"],a["zero_start"],a["range_near_pi"],"increment",b["principal"],b["zero_start"],b["range_near_pi"],"sin",result["sine"],"cross",counts.tolist(),flush=True)
    return result
if __name__=="__main__":
    for k in sys.argv[1:] or "ABCDEF":scan(k)
