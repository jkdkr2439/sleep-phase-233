"""Independent re-read for D, E and F. Direct formulas, no cut histogram.
Only aggregate counts and contributions leave the scanner frame."""
from measure import *
def trace(k):
    require(fileset(k)==read("run_"+k+".json")["inputs"],"input identity")
    n,ids,dx=design(k)
    steps={int(i):j for j,i in enumerate(ids)}
    seen=set(ids)|set(ids-1)
    den=0.
    cut=np.deg2rad(179.)
    # principal branch expressed as [-180,180); -1 deg moves it to [-181,179).
    names=["original","minus_one","increment","wrapped_subtraction","unit_sine","fixed_rotation_sine",
           "first_frame_reference","last_of_16_reference","brightness"]
    per=np.zeros((len(ids),len(names)))
    cts=np.zeros((len(ids),4),dtype=np.int64)
    with gzip.open(DATA/f"{k}.nii.gz") as f:
        require(header(f.read(352))[0]==n,"run size")
        def grab():return np.frombuffer(f.read(50*72*96*8),dtype="<c8").reshape(50,72,96)[Z]
        first=[grab() for _ in range(16)]
        ref=np.mean(first,axis=0)
        ii,g,sl=roi(ref)
        anchor=ref.ravel()[ii].astype(complex)
        at=[first[i].ravel()[ii].astype(complex) for i in (0,15)]
        require(all((abs(v)>0).all() for v in at),"zero reference")
        rotation=np.exp(1j*np.arange(len(ii))*.017)
        prev=None
        for i in range(n):
            raw=first[i] if i<16 else grab()
            if i not in seen:continue
            v=raw.ravel()[ii].astype(complex)
            if i in steps:
                j=steps[i]
                old=prev
                q=dx[j,sl]*g
                den+=np.sum(q*q)
                phi=np.angle(v/anchor)
                phi0=np.angle(old/anchor)
                a=phi-phi0
                b=np.where(phi>=cut,phi-T,phi)-np.where(phi0>=cut,phi0-T,phi0)
                ratio=v/old
                d=np.angle(ratio)
                lifted=(phi+T*(phi<0))-(phi0+T*(phi0<0))
                wrapped=np.arctan2(np.sin(lifted),np.cos(lifted))
                sine=ratio.imag/abs(ratio)
                altered=(v*rotation)/(old*rotation)
                change=((phi0>=cut).astype(int)-(phi>=cut).astype(int))
                winding=np.rint((a-d)/T).astype(int)
                require(np.max(abs(b-a-T*change))<1e-11 and np.max(abs(a-d-T*winding))<1e-11,"turn identity")
                cts[j]=[(change!=0).sum(),(winding!=0).sum(),(change>0).sum(),(winding>0).sum()]
                stream=[a,b,d,wrapped,sine,altered.imag/abs(altered),
                        *[np.angle(v/t)-np.angle(old/t) for t in at],(abs(v)-abs(old))/abs(anchor)]
                per[j]=[np.sum(q*u) for u in stream]
            prev=v
        require(not f.read(1),"trailing data")
    old=read("run_"+k+".json")
    vals=dict(zip(names,(per.sum(0)/den).tolist()))
    targets=[old["angle_then_difference"]["principal"],old["angle_then_difference"]["grid"][-1],
        old["ratio_then_angle"]["principal"],old["ratio_then_angle"]["principal"],old["sine"],old["sine"]]
    residual=float(np.max(abs(np.array(list(vals.values())[:6])-targets)))
    require(residual<1e-10 and cts[:,1].sum()==old["boundary_crossings"],"independent formula disagreement")
    diffs=(per[:,1]-per[:,0])/den
    out=dict(run=k,slopes=vals,denominator=den,paired_voxel_observations=old["elements"],
             switched=int(cts[:,0].sum()),switched_up=int(cts[:,2].sum()),
             affected_pairs=int(np.count_nonzero(cts[:,0])),adjacent_pairs=len(ids),
             principal_full_turns=int(cts[:,1].sum()),full_turns_up=int(cts[:,3].sum()),
             slope_contribution_1deg=float(diffs.sum()),slope_contribution_wrap=vals["original"]-vals["increment"],
             max_discrepancy=residual,
             pair_log_columns=["second_volume","count_switched","count_full_turns","delta_beta_1deg"],
             pair_log=[[int(i),int(c[0]),int(c[1]),float(diff)] for i,c,diff in zip(ids,cts,diffs)])
    write("trace_"+k+".json",out)
    print(k,out["switched"],out["affected_pairs"],residual,vals,flush=True)
if __name__=="__main__":
    for k in "EDF":trace(k)
