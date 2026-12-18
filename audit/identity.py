"""Link OpenNeuro S3 bytes to the independently fetched Git tag. Run from project root."""
import re,hashlib,json,subprocess,sys,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from acquire import files,RUN
DATA=ROOT/"data"
OUT=ROOT/"audit"/"evidence"
OUT.mkdir(exist_ok=True)
TAG="d2514e77f6aec06b912ec366536d9bc08a62dc92"
ORIGIN="https://github.com/OpenNeuroDatasets/ds005127.git"
def git(*args):
    return subprocess.check_output(["git","-C",str(DATA/"source-metadata"),*args])
def checksum(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def require(test,msg):
    if not test:raise ValueError(msg)
def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(name,value):
    path=OUT/name
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(path)
def aux(k):
    sub,t,_=RUN[k]
    stem=f"sub-{sub}/ses-2/sub-{sub}_ses-2_task-sleep_acq-{t}"
    return stem.replace("/ses-2/","/ses-2/biopac/")+".svd",stem.replace("/ses-2/","/ses-2/func/")+"_bold.nii.gz"
def compare(name,key,kind,pin=None):
    p=DATA/name
    h=checksum(p)
    n=p.stat().st_size
    blob=git("show",TAG+":"+key)
    match=re.search(rb"SHA256E-s(\d+)--([a-f0-9]{64})",blob)
    if match:
        size=int(match[1])
        digest=match[2].decode()
        src="annex_sha256"
    else:
        size=len(blob)
        digest=hashlib.sha256(blob).hexdigest()
        src="git_blob_bytes"
    ok=(h==digest and n==size)
    if pin is not None:ok=ok and pin["sha256"]==h and pin["bytes"]==n and pin["source"].endswith("/"+key)
    if kind=="header_prefix":
        ok=None
    return dict(file=name,group=kind,source_path=key,method=src,remote_bytes=size,remote_sha256=digest,local_bytes=n,local_sha256=h,full_match=ok)
def main():
    require(git("rev-parse","HEAD").decode().strip()==TAG and git("remote","get-url","origin").decode().strip()==ORIGIN,"metadata origin")
    rows=[]
    for k in RUN:
        old=json.loads((ROOT/"results"/f"manifest_{k}.json").read_text())
        for (name,key),pin in zip(files(k),old,strict=True):
            require(pin["file"]==name,"order")
            rows.append(compare(name,key,"pilot",pin))
        bio,mag=aux(k)
        rows.extend([compare(k+".svd",bio,"biopac"),compare(k+".mag.gz",mag,"magnitude")])
    for name,key in [("FAQ","FAQ"),("meta.json","dataset_description.json"),("svd_format.txt","code/python/jadz_io/read_data.py")]:
        rows.append(compare(name,key,"documentation"))
    save("identity.json",dict(checked_utc=stamp(),origin=ORIGIN,tag="2.0.3",git_commit=TAG,entries=rows))
    for t in ("pilot","biopac","documentation","magnitude"):
        w=[r for r in rows if r["group"]==t]
        print(t,len(w),sum(r["local_bytes"] for r in w),sum(r["full_match"] is True for r in w),[r["file"] for r in w if r["full_match"] is False],flush=True)
    require(not any(r["full_match"] is False for r in rows),"release mismatch")
if __name__=="__main__":main()
