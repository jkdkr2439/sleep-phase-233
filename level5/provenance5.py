"""Bind input, software versions, and source snapshots to the holdout record."""
from align5 import *
import scipy,matplotlib,platform
def gitread(*args):
    return subprocess.check_output(["git",*args])
def main():
    old="d8d5c8c"
    revisions=["20b0939","283ded7","8228222","502e880","bd721b9","683c200","61c9c28","8d17420"]
    times={c:gitread("show","-s","--format=%cI",c).decode().strip() for c in revisions}
    filemap={}
    for f in [*Path("level5").glob("*.py"),*Path("level4").glob("*.py"),Path("level3/register.py"),
              Path("level3/predict.py"),Path("level3/boundary.py"),Path("extract.py")]:
        filemap[f.as_posix()]=hashlib.sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    newids=sorted({r["sub"] for r in selected.values()})
    paths=gitread("log","--oneline","-G","sub-("+"|".join(newids)+")/",old,"--","*.json","*.py","*.md","*.csv")
    require(not paths,"review old exposure")
    rows=[]
    for k in runs:
        r=read("input_"+k);q=read("align_"+k)
        require(r["start"]>read("selection")["utc"],"previous access")
        bind(k)
        rows.append(dict(run=k,bytes=r["bytes"],sha=r["sha256"],start=r["start"],end=r["end"],
                         header=r["frames"],score=selected[k]["volumes"],n=r["eligible"],
                         adjacent=selected[k]["adjacent"],qc=q["flag"],registration_start=q["start"]))
    save("provenance",dict(utc=time4(),old_revision=old,holdout_subjects=newids,prior_path_hits=paths.decode(),
         query="git log -G sub-(holdout IDs)/ on pre-C76 tracked JSON, Python, Markdown, CSV history only",
         git_times=times,code_hashes_normalized_lf=filemap,rows=rows,bytes=sum(r["bytes"] for r in rows),
         software=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
            matplotlib=matplotlib.__version__,SimpleITK=a.sitk.Version_VersionString())))
    print(read("provenance")["software"],sum(r["bytes"] for r in rows))
if __name__=="__main__":main()
