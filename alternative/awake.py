"""One previously unanalysed native-grid acquisition. No EEG and no anatomical fold model."""
from regions import *
import csv,io,struct
from fetch import blob
N=875
shape=(48,72,72)
cut=N//2
def frames(file,phase):
    with gzip.open(DATA/file) as f:
        h=f.read(352)
        require(struct.unpack_from("<8h",h,40)[:5]==(4,72,72,48,N),"shape")
        require(struct.unpack_from("<hh",h,70)==(512,16) and h[344:347]==b"n+1","format")
        require(struct.unpack_from("<fff",h,108)==((352.,2.,-4096.) if phase else (352.,1.,0.)),"scaling")
        yield np.asarray(struct.unpack_from("<12f",h,280)).reshape(3,4)
        for i in range(N):
            a=np.frombuffer(f.read(int(np.prod(shape))*2),dtype="<u2").reshape(shape)
            if phase:require(a.max()<=4095,"outside code range")
            yield a
        require(not f.read(1),"trailing")
def weights(times,onsets,subset,window):
    # Equal weight per available voxel/time observation within a slice/window.
    a=onsets[subset]
    def counts(low,high):
        return np.sum((times[:,:,None]-a>=low)&(times[:,:,None]-a<high),axis=-1)
    train=times[:,0]<cut*.7
    def norm(w):
        den=w.sum(0)
        require(den.min()>0,"empty window")
        return w/den
    b=counts(-.9,-.1)
    post=counts(*window)
    tr=norm(post*train[:,None])-norm(b*train[:,None])
    te=norm(post*(~train[:,None]))-norm(b*(~train[:,None]))
    return tr,te
def main():
    meta=load("awake_sources")
    for row in meta["objects"]:require(checksum(DATA/row["file"])==row["sha256"],"changed file")
    info=[json.loads(blob(f"_echo-{i}_part-phase_bold.json")) for i in [1,2,3]]
    tr=.7
    s=np.array(info[0]["SliceTiming"])
    echo=np.array([a["EchoTime"] for a in info])
    require(all(np.array_equal(s,a["SliceTiming"]) and a["RepetitionTime"]==tr and a["Units"]=="rad" for a in info),"timing")
    ev=list(csv.DictReader(io.StringIO(blob("_events.tsv").decode()),delimiter="\t"))
    onsets=np.array([float(a["onset"]) for a in ev])
    frequent=np.array([a["trial_type"]=="frequent" and a["stimulus"]=="O" for a in ev])
    # Guard against training/test windows sharing an event.
    valid=(abs(onsets-cut*tr)>6)&(onsets>=1)&(onsets+5<N*tr)
    t=np.arange(N)[:,None]*tr+s[None,:]
    groups={"all":valid,"O":valid&frequent}
    windows={"early":(.1,.4),"wide":(.1,.9),"late":(3,5)}
    def coeff(time):
        return {(g,lab):weights(time,onsets,mask,window) for g,mask in groups.items() for lab,window in windows.items()}
    common=coeff(t+echo[1])
    train=common["all","late"][0]
    mag=frames("VOB_1_mag.nii.gz",False)
    aff=next(mag)
    require(aff[0,0]<0 and aff[1,1]>0,"orientation")
    ref=np.zeros(shape);diff=np.zeros(shape)
    late=np.zeros(shape)
    for i,a in enumerate(mag):
        if i<cut:ref+=a/cut
        diff+=a*train[i,:,None,None]
        late+=a*common["all","late"][1][i,:,None,None]
    # Inner foreground on posterior side of the native image. Paired columns at ±2 pitches.
    mask=ref>.35*np.percentile(ref,95)
    core=mask&np.roll(mask,2,axis=2)&np.roll(mask,-2,axis=2)
    core[:,:,:2]=False;core[:,:,-2:]=False
    rng=np.indices(shape)
    post=core&(rng[1]<30)&(rng[0]>=10)&(rng[0]<38)
    effect=diff/np.maximum(ref,1)
    roi=post&(effect>=np.percentile(effect[post],90))&(effect>0)
    rest=core&(rng[1]>=38)
    use=np.flatnonzero((roi.sum((1,2))>=12)&(rest.sum((1,2))>=40))
    require(len(use)>=4,"coverage")
    def make(a):
        sel=np.where(a&np.isin(rng[0],use))
        Z,Y,X=sel
        return (Z,Y,X-2),(Z,Y,X+2),Z
    a,b,u=make(roi);c,d,v=make(rest)
    def pooled(z,g):
        return (np.bincount(g,weights=z.real,minlength=48)+1j*np.bincount(g,weights=z.imag,minlength=48))[use]/np.bincount(g,minlength=48)[use]
    outputs=[];saved=[];unit_tests=[]
    for j,te in enumerate(echo):
        src=frames(f"VOB_{j+1}_phase.nii.gz",True)
        require(np.allclose(next(src),aff),"mismatched geometry")
        ra=rb=0
        zlist=[];scale=[]
        for i,vol in enumerate(src):
            def pair(ix,iy):
                return (vol[ix].astype(int)-vol[iy].astype(int))*2
            U,V=pair(a,b),pair(c,d)
            A=np.exp(1j*U*(np.pi/4096))
            B=np.exp(1j*V*(np.pi/4096))
            if i<cut:
                ra=ra+A;rb=rb+B
                if i<16:scale.append([abs(np.mean(A)),abs(np.mean(np.exp(1j*U)))])
                continue
            if i==cut:
                require(np.min(abs(ra))>0 and np.min(abs(rb))>0,"zero template")
                ra=ra/abs(ra);rb=rb/abs(rb)
            L=pooled(A*ra.conj(),u);G=pooled(B*rb.conj(),v)
            require(min(abs(L).min(),abs(G).min())>0,"zero")
            L=L/abs(L);G=G/abs(G)
            zlist.append(np.stack([L.imag,G.imag,(L*G.conj()).imag],axis=0))
        phase=np.array(zlist)
        def calc(times):
            return {g+"_"+lab:(np.einsum("ts,tks->ks",h[1][cut:,use],phase).mean(1)*1000).tolist()
                     for (g,lab),h in times.items()}
        outputs.append(dict(TE=float(te),common_mid_echo=calc(common),actual_echo=calc(coeff(t+te)),
            onset_only=calc(coeff(t)),phase_rms=np.sqrt((phase**2).mean((0,2))).tolist()))
        saved.append(phase)
        unit_tests.append(np.mean(scale,0).tolist())
    # Compare prediction of echo 3 from echo 1 under two fixed laws. Measurement noise is present on both sides.
    hold=np.stack(saved)
    hold-=hold.mean(1,keepdims=True)
    def predict(p):
        return (1-((hold[2]-p)**2).sum((0,2))/(hold[2]**2).sum((0,2))).tolist()
    cells=roi&np.isin(rng[0],use)
    report=dict(utc=stamp(),tag=meta["tag"],train_volumes=cut,held_volumes=N-cut,
        n_events={k:[int(np.sum(v&(onsets<cut*tr))),int(np.sum(v&(onsets>=cut*tr)))] for k,v in groups.items()},
        mask_count=len(u),reference_count=len(v),slices=use.tolist(),coherence_columns=["scaled_pi_over_4096","literal_header_rad"],
        first16_spatial_coherence=unit_tests,phase_order=["posterior","anterior","relative"],scale="1000 times sine contrast vs pre, not calibrated upstream units",
        magnitude_train_late_pct=float(effect[cells].mean()*100),magnitude_test_late_pct=float((late[cells]/ref[cells]).mean()*100),
        outcomes=outputs,skill_vs_temporal_mean=dict(equal_echo=predict(hold[0]),te_ratio=predict(hold[0]*echo[2]/echo[0])),
        scope="One individual. Spatial comparisons along native column direction, no surfaces, no motion correction. Overlapping event windows, no causal interpretation.",
        code=checksum(Path(__file__)))
    save("awake",report)
    print(report["n_events"],len(u),report["magnitude_train_late_pct"],report["magnitude_test_late_pct"],unit_tests,report["skill_vs_temporal_mean"])
    for r in outputs:print(r["TE"],r["common_mid_echo"]["O_early"],r["actual_echo"]["O_early"])
if __name__=="__main__":main()
