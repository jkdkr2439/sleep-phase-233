"""Execute C13 in a separate results directory. No selection based on outcomes."""
from identity import *
import os
import acquire,extract,pilot,predict,sensors
WORK=ROOT/"audit"/"held"
def prepare():
    chosen=json.loads((OUT/"new_selection.json").read_text())["selected"]
    rows=[]
    for k,info in chosen.items():
        RUN[k]=tuple(info)
        bio,mag=aux(k)
        for name,key in list(files(k))+[(k+".svd",bio),(k+".mag.gz",mag)]:
            rows.append(compare(name,key,"held_"+k))
    save("held_identity.json",dict(checked_utc=stamp(),git_commit=TAG,entries=rows))
    require(len(rows)==18 and all(r["full_match"] for r in rows),"missing or changed input")
    return chosen
def decide(u,m):
    a=u["variants"]
    e1=a["volume_only"]["phase_r"]*a["echo"]["phase_r"]<0
    base=m["models"]["phys"]["skill"][0]
    wrong=max(v["skill"][0] for name,v in m["models"].items() if name.startswith("shift_"))
    return dict(E1=e1,E2=base>max(0,wrong),echo_r=a["echo"]["phase_r"],volume_r=a["volume_only"]["phase_r"],
             phase_skill=base,best_mistimed=wrong,EEG_added=m["adding_eeg"][0])
def main():
    chosen=prepare()
    (WORK/"results").mkdir(exist_ok=True,parents=True)
    os.chdir(WORK)
    acquire.D=extract.D=pilot.D=DATA
    result={}
    for k in chosen:
        print("BEGIN",k,stamp(),flush=True)
        path=WORK/"results"/f"manifest_{k}.json"
        path.write_text(json.dumps(acquire.manifest(k),indent=2)+"\n")
        extract.extract(k)
        # Do not reproduce the incorrect legacy text about duration in new QC files.
        qc=WORK/"results"/f"qc_{k}.json"
        attrs=json.loads(qc.read_text())
        attrs["slice_timing"]="order 5, matched magnitude header and complex timing checked separately in held sensors"
        qc.write_text(json.dumps(attrs,indent=2)+"\n")
        pilot.analyze(k)
        u=sensors.build(k,WORK)
        m=predict.compute(k)
        save(f"held_sensors_{k}.json",u)
        save(f"held_prediction_{k}.json",m)
        result[k]=decide(u,m)
        print(k,result[k],flush=True)
    save("held_decision.json",dict(locked_at="e34cae8",runs=result,
                 both_E1=all(r["E1"] for r in result.values()),both_E2=all(r["E2"] for r in result.values())))
if __name__=="__main__":main()
