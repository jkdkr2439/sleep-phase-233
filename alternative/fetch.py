"""Retrieve only public VOB task objects linked by the pinned release."""
from pathlib import Path
import subprocess,re,hashlib,json,datetime
DATA=Path("data")
tag="1362946bb5b692bccb38e203c52f11fa375bb881"
stem="sub-001/ses-1/func/sub-001_ses-1_task-VOB_acq-ME"
def blob(name):
    return subprocess.check_output(["git","-C",str(DATA/"awake-metadata"),"show",tag+":"+stem+name])
def fetch():
    rows=[]
    for i,part in [(1,"phase"),(2,"phase"),(3,"phase"),(1,"mag")]:
        suffix=f"_echo-{i}_part-{part}_bold"
        path=DATA/f"VOB_{i}_{part}.nii.gz"
        size,sha=re.search(rb"SHA256E-s(\d+)--([a-f0-9]{64})",blob(suffix+".nii.gz")).groups()
        sha=sha.decode()
        url="https://s3.amazonaws.com/openneuro.org/ds008792/"+stem+suffix+".nii.gz"
        if not path.exists():
            tmp=path.with_suffix(".partial")
            subprocess.run(["curl.exe","-fLsS","--max-time","360","--retry","2","-o",str(tmp),url],check=True)
            if tmp.stat().st_size!=int(size) or hashlib.file_digest(tmp.open("rb"),"sha256").hexdigest()!=sha:raise ValueError("object does not match")
            tmp.replace(path)
        with path.open("rb") as f:
            if path.stat().st_size!=int(size) or hashlib.file_digest(f,"sha256").hexdigest()!=sha:raise ValueError("identity")
        rows.append(dict(url=url,bytes=int(size),sha256=sha,file=path.name,meta_sha=hashlib.sha256(blob(suffix+".json")).hexdigest()))
        print(path.name,int(size),"verified",flush=True)
    Path("alternative/evidence/awake_sources.json").write_text(json.dumps(dict(tag=tag,objects=rows,
        events_sha=hashlib.sha256(blob("_events.tsv")).hexdigest(),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),indent=2)+"\n")
if __name__=="__main__":fetch()
