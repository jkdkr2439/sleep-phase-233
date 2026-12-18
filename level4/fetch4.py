"""Acquire pinned public S3 objects in temporary storage, retain only local analysis summaries."""
from select4 import *
import gzip,tempfile,os,time
from extract import Z,header,masks
BS=16*1024**2
VOL=50*72*96*8
def summarize(f,k,eligible,complete):
    with gzip.GzipFile(fileobj=f,mode="rb") as h:
        n,aff=header(h.read(352))
        def frame():return np.frombuffer(h.read(VOL),dtype='<c8').reshape(50,72,96)
        a=np.stack([frame() for i in range(16)])
        ref=a.mean(0)
        m=np.stack([x[0] for x in masks(ref[Z])])
        saved=D/(k+"_ref.npz")
        np.savez(saved,first=a[:8].mean(0),second=a[8:].mean(0),ref=ref,mag=abs(a).mean(0),aff=aff)
        report=dict(aff=aff.tolist(),ref_sha=sha4(saved),frames=n,mask_cells=int(m.sum()))
        if complete:
            front=np.zeros_like(m)
            for j,(mask,_,w,_) in enumerate(masks(ref[Z])):front[j][mask]=w[0]!=0
            ph=np.empty((len(eligible),int(front.sum())),np.float32);mag=np.empty_like(ph)
            selected=set(eligible);q=0
            for i in range(16,n):
                y=frame()
                if i not in selected:continue
                x=y[Z][front]
                ph[q]=np.angle(x);mag[q]=abs(x)
                q+=1
            require(q==len(eligible) and not h.read(1) and np.isfinite(ph).all() and mag.min()>0,'stream or mask')
            dst=D/(k+"_observations.npz")
            np.savez(dst,phase=ph,mag=mag,idx=eligible,mask=front)
            report.update(obs_sha=sha4(dst),cells=len(ph[0]),eligible=q)
        return report
def get(k):
    row=read4("selection")["selected"][k];item=row["image"];t0=time.time()
    start=time4();total=item["size"]
    require(item==info(item['path']) and item['path'].startswith('sub-'+RUN[k[0]][0]+'/ses-'+k[1]+'/func-complex/'),"pinned URI")
    n,idx=scoring(k[0],row['t'])
    require(n==row['volumes'] and len(idx)==row['eligible'],"stage identity")
    if (P/("input_"+k+".json")).exists():
        meta=read4('input_'+k)
        require(sha4(D/(k+"_ref.npz"))==meta['ref_sha'] and (k[1]=="2" or sha4(D/(k+"_observations.npz"))==meta["obs_sha"]),"old cache")
        return
    whole=k[1]=="1"
    need=total if whole else 3*BS
    def part(a):
        end=min(need,a+BS)-1
        meta=f"bytes {a}-{end}/{total}"
        with tempfile.TemporaryFile() as x:
            res=subprocess.run(["curl.exe","--fail","-sSL","--max-time","180","--retry","3",
                "--range",f"{a}-{end}","--max-filesize",str(end-a+1),"-D","-", "-o","-",URL+item["path"]],stdout=x,check=True)
            x.seek(0)
            while True:
                head=[]
                while True:
                    line=x.readline(4096)
                    require(line and len(line)<4096,"range header")
                    if not line.strip():break
                    head.append(line.decode("latin1").strip())
                if ' 206 ' in head[0]:break
                require(' 200 ' in head[0] or ' 30' in head[0],"HTTP status "+head[0])
            require(('content-range: '+meta).lower() in [t.lower() for t in head],"range mismatch")
            b=x.read()
            require(len(b)==end-a+1,"bytes")
            return a,b
    # TemporaryFile is solely the analysis process's spool. Never overwrite an existing raw object.
    with tempfile.TemporaryFile() as tmp:
        with cf.ThreadPoolExecutor(8) as pool:
            starts=iter(range(0,need,BS))
            work={pool.submit(part,a) for a in [next(starts,None) for _ in range(8)] if a is not None}
            count=0
            while work:
                done,work=cf.wait(work,return_when=cf.FIRST_COMPLETED)
                for job in done:
                    a,b=job.result();tmp.seek(a);tmp.write(b);count+=len(b)
                    if count%(16*BS)==0 or count==need:print(k,count,need,round(time.time()-t0,1),flush=True)
                    a=next(starts,None)
                    if a is not None:work.add(pool.submit(part,a))
        tmp.seek(0);digest=hashlib.file_digest(tmp,"sha256").hexdigest()
        require(not whole or digest==item["sha"],"full checksum")
        tmp.seek(0)
        report=summarize(tmp,k,idx,whole)
        require(report["frames"]==n,"frame count")
    save4("input_"+k,dict(**report,run=k,start=start,end=time4(),bytes=need,sha256=digest,whole=whole,
        original=item,code=sha4(__file__)))
    print(k,"complete",round(time.time()-t0,1),flush=True)
if __name__=="__main__":
    for k in sys.argv[1:] or [i+s for s in "21" for i in K]:get(k)
