"""Gate defined in C76. Rows are targets, columns are other-session donors."""
from moments5 import *
from itertools import permutations
EPS=1e-12
MODES=("B","map_swap","gain_swap","shift","reverse","raw","A","centered","fixed","gradient")
def development():
    a=json.loads(Path("level4/evidence/direct.json").read_text())
    return float(np.mean([z[1] for z in a["gains"].values()]))
def matrix(data,source,target,mode,persons=persons):
    d=[i+source for i in persons]
    r=[data[i+target] for i in persons]
    require(all(item["donors"]==d for item in r),"column order")
    if mode=="gradient":return np.array([x["cosine"] for x in r])
    t={"A":1,"centered":2,"shift":3,"raw":4}.get(mode,0)
    src=np.array([data[k]["native"][t if t<=2 else 0] for k in d])
    g=src[:,2]/src[:,1]
    M=np.array([z["held"][t] for z in r])
    if mode=="map_swap":g=g[:,None]
    if mode=="gain_swap":
        i=np.arange(len(g));M=M[i,i][:,None,:]
    if mode=="fixed":g=development()
    if mode=="reverse":g=-g
    v=skill(M,g)
    require(np.isfinite(v).all() and v.shape==(len(persons),)*2 and np.max(v)<=1+EPS,"skill")
    return v
def diag(M):
    own=np.diag(M)
    wrong=(M.sum(1)-own)/(len(M)-1)
    return own,wrong,own-wrong
def stats5(M,who):
    n=len(who);own,wrong,delta=diag(M)
    perm=np.array(list(permutations(range(n))))
    vals=M[np.arange(n),perm].mean(1)
    other=M.copy();np.fill_diagonal(other,-np.inf)
    drop={}
    for j,name in enumerate(who):
        ix=np.arange(n)!=j
        drop[name]=float(diag(M[ix][:,ix])[2].mean())
    return dict(own=float(own.mean()),wrong=float(wrong.mean()),margin=float(delta.mean()),
        rank=1+int((vals>vals[0]+EPS).sum()),ties=int((np.abs(vals-vals[0])<=EPS).sum()),
        min_drop=min(drop.values()),positive=int(sum(own>EPS)),above_other=int(sum(delta>EPS)),
        strict=int(sum(own>other.max(1)+EPS)),drop=drop,matrix=M.tolist()),vals
def gate5(r):
    a=r["B"];b=r["map_swap"]
    return dict(mean=a["own"]>EPS,paired=a["margin"]>EPS,map_advantage=b["margin"]>EPS,
        drop_both=a["min_drop"]>EPS,drop_map=b["min_drop"]>EPS,timing=a["own"]-r["shift"]["own"]>EPS)
def evaluate():
    records={k:read("mom_"+k) for k in runs}
    vals={};results={};rows=[];people=[];gates={}
    for src,dst in ("12","21"):
        direction=src+"to"+dst
        z={}
        for mode in MODES:
            name=direction+"_"+mode
            M=matrix(records,src,dst,mode)
            r,vals[name]=stats5(M,persons)
            results[name]=z[mode]=r
            rows.append(dict(key=name,**{k:v for k,v in r.items() if k not in ("matrix","drop")}))
            for i,person in enumerate(persons):
                a,b,c=diag(M)
                line=dict(key=name,person=person,own=a[i],wrong=b[i],margin=c[i],
                          rank=1+int(sum(M[i]>a[i]+EPS)),best=persons[int(M[i].argmax())],
                          ties=int(sum(abs(M[i]-M[i].max())<=EPS)),without_person=r["drop"][person])
                people.append(line)
        gates[direction]=gate5(z)
    table("scores",rows);table("participants",people)
    table("assignments",[dict(order="".join(p),**{k:v[i] for k,v in vals.items()})
                          for i,p in enumerate(permutations(persons))])
    table("runs",[dict(run=k,n=len(r["idx"]),pairs=r["pairs"],cells=r["cells"],
                       native_cells=sum(x[1] for x in r["coverage"]),gain=r["native"][0][2]/r["native"][0][1],
                       flagged=read("align_"+k)["flag"]) for k,r in records.items()])
    save("verdict",dict(utc=time4(),code=sha4(__file__),lock=sha4("level5/LOCK.md"),data={k:sha4(P/("mom_"+k+".json")) for k in runs},
        participants=persons,development_gain=development(),results=results,gate=gates,
        passed=all(all(g.values()) for g in gates.values())))
    print(gates)
if __name__=="__main__":evaluate()
