"""Download allowlisted public objects to the user's designated Desktop cache only."""
import os,sys,json,hashlib,datetime,subprocess,re,time,shutil,concurrent.futures as cf
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="1"
sys.path.insert(0,str(Path.cwd()/"level4"))
import select4 as s
from select4 import np,require,git,info,URL,TAG,sha4,extract
D=Path(os.environ["USERPROFILE"])/"Desktop"/"Sleep233-Level8"
P=Path("level8/evidence")
IDS=dict(M="00002",N="00040",O="00067",P="00086")
BS=8*1024**2
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(name,v):
    p=P/(name+".json")
    b=(json.dumps(v,indent=2,allow_nan=False)+"\n").encode()
    if p.exists():require(p.read_bytes()==b,"sealed "+name)
    else:
        with p.open("xb") as out:out.write(b)
def read(name):return json.loads((P/(name+".json")).read_text())
def digest(f):return hashlib.sha256(Path(f).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def download(item,dst,prefix=False):
    require(dst.parent==D and dst.resolve().parent==D.resolve() and not dst.is_symlink(),"destination")
    key=item["path"];size=item["size"]
    require(re.fullmatch(r"[A-Za-z0-9_./-]+",key) and ".." not in key and any("sub-"+v+"/" in key for v in IDS.values()),"source")
    count=min(size,48*1024**2) if prefix else size
    if not dst.exists():
        require(shutil.disk_usage(D).free>count+3*1024**3,"free space")
        tmp=D/(dst.name+".partial")
        require(not tmp.is_symlink(),"temp")
        def get(start):
            end=min(start+BS,count)-1
            cmd=["curl.exe","--proto","=https","-fsS","--connect-timeout","12","--max-time","130","--retry","3","--max-filesize",str(end-start+1)]
            if count>BS or prefix:cmd+=["--range",f"{start}-{end}"]
            raw=subprocess.check_output(cmd+["-D","-",URL+key])
            body=raw[-(end-start+1):];headers=raw[:len(raw)-len(body)].lower()
            require(headers.endswith(b"\r\n\r\n") and b" 200 " in headers or
                    headers.endswith(b"\r\n\r\n") and b" 206 " in headers,"size")
            if count>BS or prefix:require(f"content-range: bytes {start}-{end}/{size}".encode() in headers,"range")
            return body
        start=tmp.stat().st_size if tmp.exists() else 0
        require(start==count or (start<count and start%BS==0),"partial")
        with tmp.open("ab") as f,cf.ThreadPoolExecutor(10) as pool:
            from collections import deque
            work=iter(range(start,count,BS))
            pending=deque()
            for i in range(12):
                a=next(work,None)
                if a is not None:pending.append(pool.submit(get,a))
            while pending:
                f.write(pending.popleft().result())
                a=next(work,None)
                if a is not None:pending.append(pool.submit(get,a))
                if f.tell()%(16*BS)==0 or f.tell()==count:print(dst.name,f.tell(),count,flush=True)
        require(tmp.stat().st_size==count and (prefix or sha4(tmp)==item["sha"]),"checksum "+dst.name)
        tmp.rename(dst)
    h=sha4(dst);require(dst.stat().st_size==count and (prefix or h==item["sha"]),"cache "+dst.name)
    return h
def stage(k,row):
    s.RUN[k]=(row["sub"],row["t"],0);s.D=D
    return s.scoring(k,row["t"])
def screen():
    start=now()
    prev=json.loads(Path("level5/evidence/selection.json").read_text())
    used=set(prev["old"])|{v["sub"] for v in prev["selected"].values()}
    files=set(git("ls-tree","-r","--name-only",TAG).decode().splitlines())
    subjects={p[4:9] for p in files if p.startswith("sub-")}
    require(git("rev-parse","2.0.3").decode().strip()==TAG and subjects-used==set(IDS.values()),"inventory")
    rows=[];chosen={}
    for k,sub in IDS.items():
        for p in sorted(files):
            if not (p.startswith("derivatives/sleep_scoring_mr/sub-"+sub+"/") and "_task-sleep_acq-" in p and p.endswith(".txt")):continue
            root="/".join(p.split("/")[2:4])+"/";stem=p.split("/")[-1][:-4]
            eeg="derivatives/eeg_gac_cbc/"+root+stem+"_eeg."
            image=root+"func-complex/"+stem+"_bold.nii.gz"
            paths={"image":image,"stage":p,**{e:eeg+e for e in ("dat","vhdr","vmrk")}}
            t=p.split("acq-")[1][:-4]
            ses=int(root.split("ses-")[1][0])
            r=dict(k=k,sub=sub,t=t,ses=ses);rows.append(r)
            if not all(a in files for a in paths.values()):
                r["missing"]=[e for e,a in paths.items() if a not in files];continue
            for j in sorted(range(3),key=lambda x:(abs(x-ses),x)):
                prefix=f"sub-{sub}/ses-{j}/anat/sub-{sub}_ses-{j}_acq-"
                b=prefix+"t2_T2w.nii.gz"
                a=next((prefix+u+"_T1w.nii.gz" for u in ("mprage","t13dsag","t1ax") if prefix+u+"_T1w.nii.gz" in files),None)
                if a and b in files:
                    paths.update(t1=a,t2=b);break
            if "t1" not in paths:r["missing"]=["anatomy"];continue
            r["stage"]=info(p);r["size"]=info(image)["size"];r["paths"]=paths
    def get(r):
        if "paths" in r:download(r["stage"],D/(r["t"]+".txt"))
    with cf.ThreadPoolExecutor(5) as pool:list(pool.map(get,rows))
    for r in rows:
        if "paths" not in r:continue
        try:n,idx=stage(r["k"],r)
        except (ValueError,IndexError) as e:r["exclusion"]=type(e).__name__;continue
        r.update(volumes=n,eligible=len(idx),pairs=int(sum(np.diff(idx)==1)))
    for k in IDS:
        pool=[r for r in rows if r["k"]==k and r.get("pairs",0)>0]
        if pool:
            a=min(pool,key=lambda r:(max(0,120-r["eligible"]),r["size"],r["t"]))
            chosen[k]={**a,"sources":{e:info(v) for e,v in a["paths"].items()}}
        print(k,[(r.get("eligible"),r.get("pairs")) for r in rows if r["k"]==k],chosen.get(k,{}).get("size"),flush=True)
    save("selection",dict(start=start,end=now(),used=sorted(used),tag=TAG,rows=rows,chosen=chosen))
def dest(k,e):return D/(k+{"t1":"_T1w.nii.gz","t2":"_T2w.nii.gz","image":".nii.gz","prefix":".prefix"}.get(e,"."+e))
def fetch(mode):
    start=now();receipts={}
    if mode=="full":
        lock=read("sealed")
        require(digest(P/"forecasts.json")==lock["ledger"] and all(digest(k)==v for k,v in lock["code"].items()),"seal")
    for k,r in read("selection")["chosen"].items():
        receipts[k]={}
        for e in (("image",) if mode=="full" else ("t1","t2","vhdr","vmrk","dat","prefix")):
            item=r["sources"]["image" if e=="prefix" else e]
            require(info(item["path"])==item,"trust pin")
            print(mode,k,e,item["size"],flush=True)
            receipts[k][e]=download(item,dest(k,e),e=="prefix")
        if mode=="full":
            with dest(k,"image").open("rb") as f:require(f.read(48*1024**2)==dest(k,"prefix").read_bytes(),"prefix differs")
    save(mode,dict(start=start,end=now(),hashes=receipts))
if __name__=="__main__":
    D.mkdir(exist_ok=True);P.mkdir(exist_ok=True)
    require(D.resolve()==D.absolute(),"unexpected redirect")
    cmd=sys.argv[1];require(cmd in ("screen","prefix","full"),"stage")
    if cmd=="screen":screen()
    else:fetch(cmd)
