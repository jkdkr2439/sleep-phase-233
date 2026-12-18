"""Bind each held-out participant to two scans using scoring files only."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/"level4"))
import select4 as s
from select4 import np,subprocess,hashlib,json,cf,git,info,URL,TAG,time4,sha4,require,RUN
P=Path("level5/evidence");D=Path("data/holdout")
P.mkdir(exist_ok=True,parents=True);D.mkdir(exist_ok=True,parents=True)
s.P=P;s.D=D
save=s.save4;read=s.read4
def check_frames(k,n,idx,meta):
    if n==meta["frames"]:return
    q=next(r for r in read("timing")["rows"] if r["run"]==k)
    require(k=="L2" and n==q["score"]==1143 and q["header"]==meta["frames"]==q["triggers"]==q["motion_len"]==1144
            and q["spacings"]==[750] and idx[-1]==1139 and len(idx)==702,"C82 frame exception")
    for key in ["motion","markers"]:
        require(sha4(D/(k+"_"+key+".txt"))==q[key]["sha"],"timing input")
    require(meta["obs_sha"]=="dc607840952f25a807929f9e33be26b2214c9a1bc345b268b95dd4d4d9131fad" and
            meta["ref_sha"]=="a48d8a77ef2a00011a70cd92da393cef7bc17dae706a1b3436ec716cead0d8ba","L2 derived data changed")
def score(row):
    RUN[row["code"]]=(row["sub"],row["t"],0)
    return s.scoring(row["code"],row["t"])
def stage(r):
    key=r["stage"];p=D/(r["t"]+".txt")
    if p.exists():data=p.read_bytes()
    else:
        old=Path("data")/p.name
        data=old.read_bytes() if old.exists() and sha4(old)==key["sha"] else subprocess.check_output(
          ["curl.exe","-fsSL","--max-time","45","--retry","2",URL+key["path"]])
    require(hashlib.sha256(data).hexdigest()==key["sha"],"score hash")
    if not p.exists():p.write_bytes(data)
def inventory():
    require(git("rev-parse","2.0.3").decode().strip()==TAG,"release")
    old=sorted(RUN[k][0] for k in s.K)
    paths=set(git("ls-tree","-r","--name-only",TAG).decode().splitlines())
    subjects=sorted({p[4:9] for p in paths if p.startswith("sub-")})
    rows=[];excluded={};i=0
    for sub in subjects:
        if sub in old:excluded[sub]="development";continue
        files=[]
        for ses in "12":
            prefix=f"sub-{sub}/ses-{ses}/"
            for p in sorted(paths):
                if not (p.startswith("derivatives/sleep_scoring_mr/"+prefix) and "_task-sleep_acq-" in p and p.endswith(".txt")):continue
                img=prefix+"func-complex/"+p.split("/")[-1][:-4]+"_bold.nii.gz"
                if img in paths:files.append((ses,p,img))
        if len(set(z[0] for z in files))<2:excluded[sub]="unpaired";continue
        code=chr(71+i);i+=1
        for ses,p,img in files:
            rows.append(dict(sub=sub,code=code,ses=ses,t=p.split("acq-")[1][:-4],stage=info(p),image=info(img)))
    require(len({r["t"] for r in rows})==len(rows),"unique filenames")
    print(len(rows),"sources",excluded,flush=True)
    with cf.ThreadPoolExecutor(6) as ex:list(ex.map(stage,rows))
    for r in rows:
        try:n,idx=score(r)
        except (ValueError,IndexError) as e:r["rejected"]=str(e);continue
        r.update(volumes=n,eligible=len(idx),adjacent=int(sum(np.diff(idx)==1)))
    chosen={}
    for sub in sorted({r["sub"] for r in rows}):
        both={}
        for ses in "12":
            pool=[r for r in rows if r["sub"]==sub and r["ses"]==ses and r.get("adjacent",0)>0]
            if not pool:break
            r=min(pool,key=lambda x:(max(0,120-x["eligible"]),x["image"]["size"],x["t"]))
            both[r["code"]+ses]=r
        if len(both)==2:chosen.update(both)
        else:excluded[sub]="no eligible pair"
    for k,r in chosen.items():print(k,r["sub"],r["eligible"],r["image"]["size"])
    print("bytes",sum(r["image"]["size"] for r in chosen.values()))
    save("selection",dict(utc=time4(),code=sha4(__file__),release=TAG,subjects=subjects,old=old,
         excluded=excluded,candidates=rows,selected=chosen))
if __name__=="__main__":inventory()
