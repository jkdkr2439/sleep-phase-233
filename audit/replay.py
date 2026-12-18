"""Execute checked C9 code on source files in an empty scratch directory.
No input arrays from the first run are fed into the new computations."""
from identity import *
import numpy as np,shutil,platform,scipy,tempfile
def repo(*args):
    return subprocess.check_output(["git","-C",str(ROOT),*args]).decode().strip()
def main():
    spec=json.loads((OUT/"identity.json").read_text())
    pins=[r for r in spec["entries"] if r["group"]=="pilot"]
    require(len(pins)==28 and all(r["full_match"] for r in pins),"source verification")
    record=dict(start_utc=stamp(),python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__,
                baseline=repo("rev-parse","aba5d24"),scripts={},steps=[],same_results={},same_arrays={})
    with tempfile.TemporaryDirectory(dir=DATA) as temp:
        work=Path(temp)
        for folder in ("data","results"):(work/folder).mkdir()
        # Separate copies, so the replay can never write through to a pilot input.
        for p in pins:shutil.copyfile(DATA/p["file"],work/"data"/p["file"])
        for k in RUN:
            dest=work/"results"/f"manifest_{k}.json"
            dest.write_bytes((ROOT/"results"/dest.name).read_bytes())
        scripts=["acquire.py","extract.py","pilot.py","transfer.py","stress.py","circular.py","worlds.py"]
        for script in scripts:
            obj=repo("rev-parse","aba5d24:"+script)
            if script in {"extract.py","worlds.py"}:
                # Replay the actual C9 code before later QC wording and import path changes.
                frozen=subprocess.check_output(["git","-C",str(ROOT),"show","aba5d24:extract.py"])
                (work/script).write_bytes(frozen)
            else:
                require(obj==repo("hash-object",script),"changed script "+script)
                shutil.copyfile(ROOT/script,work/script)
            record["scripts"][script]=obj
        for script in scripts[1:]:
            # extract.py hashes every one of the 28 inputs against the baseline manifests.
            step={"script":script,"start_utc":stamp()}
            p=subprocess.run([sys.executable,"-B",str(work/script)],cwd=work,capture_output=True,text=True)
            step.update(end_utc=stamp(),exit_code=p.returncode,stdout=p.stdout.splitlines(),stderr=p.stderr.splitlines())
            record["steps"].append(step)
            (DATA/"replay_progress.json").write_text(json.dumps(record,indent=2))
            print(script,p.returncode,flush=True)
            require(p.returncode==0,p.stderr)
        for path in sorted((work/"results").glob("*.json")):
            if path.name.startswith("manifest_"):continue
            a=json.loads(path.read_text())
            b=json.loads((ROOT/"results"/path.name).read_text())
            if path.name=="branch_receipts.json":
                for obj in (a,b):
                    for row in obj.values():
                        for key in ["wall_time","receipt_hash"]:
                            row.pop(key)
                record["receipt_fields_compared"]=sorted(a["neural"])
            record["same_results"][path.name]=a==b
        for k in RUN:
            with np.load(work/"data"/(k+".npz")) as a,np.load(DATA/(k+".npz")) as b:
                record["same_arrays"][k]={name:bool(np.array_equal(a[name],b[name])) for name in a.files}
            record["same_arrays"][k]["circle"]=bool(np.array_equal(np.load(work/"data"/(k+"_circle.npy")),np.load(DATA/(k+"_circle.npy"))))
    record["end_utc"]=stamp()
    record["all_equal"]=all(record["same_results"].values()) and all(all(v.values()) for v in record["same_arrays"].values())
    save("replay.json",record)
    print(record["same_results"],record["all_equal"])
    require(record["all_equal"],"some outputs differ, see evidence")
if __name__=="__main__":main()
