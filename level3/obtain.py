"""Public structural files from the same people, pinned release. Run at repository root."""
import hashlib,subprocess,json,re,datetime
from pathlib import Path
D=Path("data")
P=Path("level3/evidence")
P.mkdir(exist_ok=True)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,"sha256").hexdigest()
def save(key,row):
    f=P/(key+".json")
    t=f.with_suffix(".tmp")
    t.write_text(json.dumps(row,indent=2,allow_nan=False)+"\n",encoding="utf8")
    t.replace(f)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def get(k):
    from acquire import RUN,URL
    RUN.update(json.loads(Path("audit/evidence/new_selection.json").read_text())["selected"])
    tag="d2514e77f6aec06b912ec366536d9bc08a62dc92"
    sub="sub-"+RUN[k][0];ses="ses-1" if k=="D" else "ses-2"
    for mode in ("mprage_T1w","t2_T2w"):
        path=f"{sub}/{ses}/anat/{sub}_{ses}_acq-{mode}.nii.gz"
        blob=subprocess.check_output(["git","-C",str(D/"source-metadata"),"show",tag+":"+path])
        size,h=re.search(rb"SHA256E-s(\d+)--([a-f0-9]{64})",blob).groups()
        size=int(size);h=h.decode()
        dst=D/f"{k}_{mode[-3:]}.nii.gz"
        if not dst.exists():
            tmp=dst.with_suffix(".part")
            subprocess.run(["curl.exe","-fsSL","--max-time","100","--retry","2","-o",str(tmp),URL+path],check=True)
            if tmp.stat().st_size!=size or sha(tmp)!=h:raise ValueError(path)
            tmp.replace(dst)
        if dst.stat().st_size!=size or sha(dst)!=h:raise ValueError(path)
        print(k,mode,size,flush=True)
        yield dict(tag=tag,url=URL+path,size=size,sha256=h,name=dst.name)
if __name__=="__main__":
    import sys
    sys.path.insert(0,str(Path.cwd()))
    for k in "ABCDEF":save("source_"+k,dict(files=list(get(k)),utc=now()))
