"""Public OpenNeuro objects only. No clinical interpretation, upload or external service."""
from pathlib import Path
import hashlib,json,subprocess,sys
D=Path("data")
RUN={"A":("00003","20160713T2255",1166724292),"B":("00006","20160901T2310",1083385628),
     "C":("00014","20170119T0025",1318966403),"D":("00029","20160518T2336",1139481913)}
URL="https://s3.amazonaws.com/openneuro.org/ds005127/"
def files(k):
    sub,stamp,size=RUN[k]
    stem=f"sub-{sub}/ses-2/sub-{sub}_ses-2_task-sleep_acq-{stamp}"
    for ext in ("dat","vhdr","vmrk"):
        yield k+"."+ext,"derivatives/eeg_gac_cbc/"+stem+"_eeg."+ext
    yield k+".1D","derivatives/afni_proc_motionpars/"+stem+".1D"
    yield stamp+".txt","derivatives/sleep_scoring_mr/"+stem+".txt"
    for ext in ("json","nii.gz"):
        yield k+"."+ext,stem.replace("/ses-2/","/ses-2/func-complex/")+"_bold."+ext
def manifest(k):
    out=[]
    for name,key in files(k):
        p=D/name
        if name.endswith(".gz") and p.stat().st_size!=RUN[k][2]:
            raise ValueError("Incomplete or changed MRI object")
        with p.open("rb") as f:
            out.append(dict(file=name,source=URL+key,bytes=p.stat().st_size,
                            sha256=hashlib.file_digest(f,"sha256").hexdigest()))
    return out
if __name__=="__main__":
    D.mkdir(exist_ok=True)
    for k in sys.argv[1:] or RUN:
        for name,key in files(k):
            p=D/name
            if not p.exists():
                tmp=p.with_suffix(p.suffix+".part")
                subprocess.run(["curl","-fSs","--retry","3","-C","-","-o",str(tmp),URL+key],check=True)
                tmp.replace(p)
        obs=manifest(k)
        path=Path("results")/f"manifest_{k}.json"
        if path.exists() and obs!=json.loads(path.read_text()):
            raise ValueError("Object differs from local fingerprint")
        path.write_text(json.dumps(obs,indent=2)+"\n")
        print(k,sum(o["bytes"] for o in obs),"bytes fingerprinted")
