"""Full, verified public MRI only. Reuse the C62 extraction."""
from select5 import *
import fetch4 as old
from fetch4 import BS,time,tempfile
def get(k):
    row=read("selection")["selected"][k]
    item=row["image"];t0=time.time()
    start=time4();total=item["size"]
    require(item==info(item['path']) and item['path'].startswith('sub-'+row['sub']+'/ses-'+k[1]+'/func-complex/'),"pinned URI")
    require(sha4(D/(row['t']+".txt"))==row["stage"]["sha"],"bound scoring")
    n,idx=score(row)
    require(n==row['volumes'] and len(idx)==row['eligible'],"stage identity")
    if (P/("input_"+k+".json")).exists():
        meta=read('input_'+k)
        require(meta["sha256"]==item["sha"] and sha4(D/(k+"_ref.npz"))==meta['ref_sha'] and sha4(D/(k+"_observations.npz"))==meta["obs_sha"],"old cache")
        return
    whole=True
    need=total
    def part(a):
        end=min(need,a+BS)-1
        meta=f"bytes {a}-{end}/{total}"
        with tempfile.TemporaryFile() as x:
            res=subprocess.run(["curl.exe","--fail","-sSL","--connect-timeout","12","--max-time","180","--retry","3",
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
        report=old.summarize(tmp,k,idx,whole)
        check_frames(k,n,idx,report)
    save("input_"+k,dict(**report,run=k,start=start,end=time4(),bytes=need,sha256=digest,whole=whole,
        extractor=sha4(old.__file__),original=item,code=sha4(__file__)))
    print(k,"complete",round(time.time()-t0,1),flush=True)
if __name__=="__main__":
    for k in sys.argv[1:] or read("selection")["selected"]:
        get(k)
