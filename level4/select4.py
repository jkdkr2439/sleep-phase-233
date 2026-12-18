"""No intensity or phase used to pick acquisitions. Run at study root."""
import hashlib,datetime,re,sys,json,subprocess,concurrent.futures as cf
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from acquire import RUN,URL
import extract
from extract import require
RUN.update(json.loads(Path("audit/evidence/new_selection.json").read_text())["selected"])
K='ABCDEF'
TAG="d2514e77f6aec06b912ec366536d9bc08a62dc92"
P=Path('level4/evidence');D=Path('data/night')
for folder in [P,D]:folder.mkdir(exist_ok=True,parents=True)
def time4():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha4(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def save4(key,obj):
    path=P/(key+".json")
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(path)
def read4(key):return json.loads((P/(key+".json")).read_text())
def git(*a):return subprocess.check_output(['git','-C','data/source-metadata',*a])
def info(path):
    b=git('show',TAG+":"+path)
    m=re.search(rb"SHA256E-s(\d+)--([a-f0-9]{64})",b)
    if m:return dict(path=path,size=int(m[1]),sha=m[2].decode())
    return dict(path=path,size=len(b),sha=hashlib.sha256(b).hexdigest())
def scoring(k,t):
    table=np.loadtxt(D/(t+".txt"),skiprows=1,usecols=(1,2,3))
    n=round(table[:,2].sum()*10)
    # Use the C43 classifier on this recording without changing any historical inputs.
    old=extract.D
    extract.D=D
    try:
        RUN["night"+k]=(RUN[k][0],t,0)
        labels=extract.stages("night"+k,n)
    finally:extract.D=old
    return n,np.flatnonzero((labels>0)&(np.arange(n)>=16))
def inventory():
    require(git("rev-parse","2.0.3").decode().strip()==TAG,"tag")
    paths=set(git("ls-tree","-r","--name-only",TAG).decode().splitlines())
    rows=[]
    for k in K:
        sub,stamp,_=RUN[k]
        for ses in [1,2]:
            prefix=f'sub-{sub}/ses-{ses}/'
            for p in sorted(paths):
                if not (p.startswith('derivatives/sleep_scoring_mr/'+prefix) and '_task-sleep_acq-' in p and p.endswith(".txt")):continue
                t=p.split('acq-')[1][:-4]
                if t==stamp:continue
                base=prefix+'func-complex/'+p.split('/')[-1][:-4]+'_bold'
                if base+'.nii.gz' not in paths:continue
                rows.append(dict(k=k,ses=ses,t=t,original=stamp,stage=info(p),image=info(base+'.nii.gz')))
    def fetch(row):
        t=row["t"];stage=row["stage"];p=D/(t+".txt")
        try:
            if not p.exists():
                old=Path("data")/p.name
                if old.exists() and sha4(old)==stage["sha"]:p.write_bytes(old.read_bytes())
                else:
                    raw=subprocess.check_output(["curl.exe","-fsSL","--max-time","40","--retry","1",URL+stage["path"]])
                    require(hashlib.sha256(raw).hexdigest()==stage["sha"],"source hash")
                    p.write_bytes(raw)
            require(sha4(p)==stage["sha"],"cache")
        except Exception as e:row["fetch_error"]=type(e).__name__
    with cf.ThreadPoolExecutor(6) as pool:list(pool.map(fetch,rows))
    require(not any('fetch_error' in r for r in rows),"unavailable scores")
    for row in rows:
        try:
            n,idx=scoring(row["k"],row["t"])
            row.update(volumes=n,eligible=len(idx))
        except Exception as e:row.update(rejected=str(e),eligible=-1)
    sel={}
    def date(t):return datetime.datetime.strptime(t,'%Y%m%dT%H%M')
    for k in K:
        for ses in [1,2]:
            candidates=[row for row in rows if row['k']==k and row["ses"]==ses and row["eligible"]>0]
            if not candidates:print("NO ELIGIBLE",k,ses);continue
            def key(row):
                n=row["eligible"];size=row["image"]["size"];t=row['t']
                if ses==1:return (0 if n>=120 else 120-n,size,t)
                if n>=60:return (0,abs((date(t)-date(row["original"])).total_seconds()),t)
                return (60-n,size,t)
            r=min(candidates,key=key)
            sel[k+str(ses)]=r
            print(k,ses,r["t"],r["volumes"],r["eligible"],r["image"]["size"],flush=True)
    save4("selection",dict(utc=time4(),tag=TAG,code=sha4(__file__),candidates=rows,selected=sel))
if __name__=='__main__':inventory()
