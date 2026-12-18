"""Summaries from receipts only. Never hide nulls or rank against a selected control."""
import numpy as np, csv, itertools
from obtain import *
K="ABCDEF"
def get(name):return json.loads((P/(name+".json")).read_text())
def table(name,rows):
    with (P/(name+".csv")).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader();w.writerows(rows)
def maptest(a):
    observed=np.trace(a)/6
    vals=[sum(a[i,j] for i,j in enumerate(p))/6 for p in itertools.permutations(range(6))]
    return dict(values=a.tolist(),own_mean=observed,other_mean=(a.sum()-np.trace(a))/30,
        ranks=[int(1+sum(v>v[i])) for i,v in enumerate(a)],assignments=len(vals),
        strictly_higher=sum(int(v>observed+1e-12) for v in vals),min_mean=min(vals),max_mean=max(vals))
def build():
    rows=[];controls=[];pairs=[];mat={}
    for k in K:
        a=get("forward_"+k);p=a["metrics"];b=get("fit_"+k);c=b["coarse"]
        d=get("split_"+k)["scores"]
        h=get("boundary_"+k);v=get("gain_"+k)["scores"]
        ext=get("transfer3")["rows"][k]["scores"]
        for name,ms in dict(physical=p,empirical=c,disjoint=d,velocity=b["detail"]["velocity"],
               fraction=b["detail"]["contrast"],static={n:q["level"] for n,q in h["scores"].items()},reference=v).items():
            mat.setdefault(name,[]).append([ms[n]["skill"] for n in K])
        rigid=p["rigid"];s=p[k]
        def pieces(q):
            r=q["predictor_rms"]/q["r"]
            return [2*r*q["correlation"],-r*r]
        cov,energy=np.subtract(pieces(s),pieces(rigid))
        ratio=rigid["predictor_rms"]/rigid["r"]
        matched=2*ratio*(s["correlation"]-rigid["correlation"])
        controls.append(dict(run=k,versus_C42=s["skill"]-rigid["skill"],covariance_change=cov,energy_change=energy,
            advantage_equal_rms=matched,mirror=p["mirror"]["skill"],eroded=p["inner"]["skill"],measured_beta=a["measured"]["beta"],
            physical_residual=a["remaining"]["beta"],empirical_residual=b["remaining"]["beta"],physical_drop=s["brightness_drop"],
            first_swap=a["simulated"]["adjusted"]["swap_ratio"][0],simulated_peak=a["simulated"]["adjusted"]["peak_ms"],
            observed_peak=a["measured"]["peak_ms"],pairs=h["pairs"],opposed=h["opposed"],matching=h["matched"]))
        for j,x in enumerate(a["simulated"]["adjusted"]["swap_ratio"]):
            pairs.append(dict(run=k,schedule=j+1,ratio=x,hit=int(abs(x)<=.05),observed_swap_beta=a["measured"]["donors"][j]))
        rows.append(dict(run=k,rigid=rigid["skill"],no_flow=p["no_flow"]["skill"],no_tissue=p["no_local"]["skill"],physical=s["skill"],
            empirical=c[k]["skill"],no_fluid=c["without_fluid"]["skill"],no_local=c["without_local"]["skill"],local=c["local"]["skill"],
            baseline=c["combined"]["skill"],disjoint=d[k]["skill"],disjoint_shift=d["shift"]["skill"],disjoint_local=d["local"]["skill"],
            disjoint_no_fluid=d["no_fluid"]["skill"],other_people=ext["full"]["skill"],other_people_local=ext["local"]["skill"],
            velocity=b["detail"]["velocity"][k]["skill"],fraction=b["detail"]["contrast"][k]["skill"],
            uncalibrated=get("advect_"+k)["scores"]["tissue"]["level"]["skill"],gain=v["tissue"]["skill"],
            gain_positive=v["tissue"]["constrained"],gain_uniform=v["uniform"]["skill"],gain_shift=v["shift"]["skill"],
            gain_fluid=v["fluid"]["skill"],gain_both=v["joint"]["skill"]))
    ranks={name:maptest(np.array(m)) for name,m in mat.items()}
    save("assignments",ranks)
    table("results",rows);table("controls",controls);table("swaps",pairs)
    for key in list(rows[0])[1:]:print(key," ".join("%.4f"%(r[key]*100) for r in rows))
    for name,d in ranks.items():print(name,d["ranks"],d["strictly_higher"])
    return rows,ranks
if __name__=="__main__":build()
