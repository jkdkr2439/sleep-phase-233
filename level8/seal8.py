"""Lock the candidate forecasts, experimental code and dependent historical readers."""
from fetch8 import *
def seal():
    paths=["level8/"+k for k in ["LOCK.md","SECONDARY.md","LOCAL.md","seal8.py","fetch8.py","predict8.py","transport8.py","score8.py","local8.py"]]
    paths+=["extract.py","acquire.py","level3/register.py","level3/fields.py","level3/predict.py","level3/boundary.py",
        "level4/mom4.py","level4/select4.py","level4/evidence/direct.json","alternative/regions.py",
        "level6/evidence/bridge.json","level6/model6.py","level6/bridge6.py","level7/flow7.py","level7/bind7.py"]
    paths+=["level8/evidence/"+v+".json" for v in ("selection","forecasts","prefix","local")]
    code={p:digest(p) for p in paths}
    for p,h in code.items():
        raw=subprocess.check_output(["git","show","HEAD:"+p])
        require(hashlib.sha256(raw.replace(b"\r\n",b"\n")).hexdigest()==h,"checkpoint "+p)
    a=read("forecasts")["rows"];b=read("local")["rows"]
    require(list(read("selection")["chosen"])==[r["person"] for r in a]==[r["person"] for r in b],"IDs")
    for u,v in zip(a,b):
        k=u["person"]
        require(not dest(k,"image").exists() and not (D/(k+".nii.gz.partial")).exists(),"already fetched")
        require(sha4(D/(k+"_strict.npz"))==u["sha"] and sha4(D/(k+"_local.npy"))==v["sha"],"contents")
    save("sealed",dict(utc=now(),prior=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
          code=code,ledger=digest(P/"forecasts.json"),all_targets_absent=True))
if __name__=="__main__":seal()
