"""No donor selection. Every recipient × donor entry and all 720 assignments."""
from select4 import *
from itertools import permutations
import csv
from functools import lru_cache
@lru_cache(None)
def m(k):return read4("mom_"+k)
def source_gain(k,arm):
    d,p,c=m(k)["source_fit"][int(arm=="diff")]
    return c/p
def table(name,rows):
    with (P/(name+".csv")).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader();w.writerows(rows)
def score(S,mode,coeff=0.):
    if mode in ("blocked","blocked_pos"):
        tr=S[1::2];te=S[2::2]
        D,E,C=te.T;gain=tr[:,2]/tr[:,1]
        if mode=="blocked_pos":gain=np.maximum(0,gain)
    else:
        D,E,C=S[0]
        gain=max(coeff,0.) if mode=="source_pos" else coeff
    return float(np.sum(2*gain*C-gain*gain*E)/np.sum(D))
def grid(target,donor,frame,arm,mode):
    # donor 2 has static frames only. Only blocked or static measures can be computed.
    M=np.zeros((6,6))
    for i,k in enumerate(K):
        r=m(k+target)
        for j,d in enumerate(K):
            ix=r["names"].index(frame+"_"+d+donor)
            if mode=="static":
                M[i,j]=r['cosine'][ix]
                continue
            S=np.array(r['stats'][arm])[:,ix]
            coef=0.
            if not mode.startswith("blocked"):
                require(donor!=target and donor!="2","source independence")
                gains=[source_gain(b+donor,arm) for b in K]
                coef={"source":gains[j],"source_pos":gains[j],"common":float(np.mean(gains)),
                   "reverse":-gains[j],"fixed":1.,"gain_only":gains[j],"shape_only":gains[i]}[mode]
                if mode=="gain_only":S=np.array(r['stats'][arm])[:,r["names"].index(frame+"_"+k+donor)]
            M[i,j]=score(S,mode,coef)
    require(np.isfinite(M).all(),"valid score")
    return M
orders=np.array(list(permutations(range(6))))
def means(M):
    own=np.diag(M)
    wrong=(M.sum(1)-own)/(len(M)-1)
    return own,wrong,own-wrong
def summary(M):
    own,wrong,delta=means(M)
    vals=M[np.arange(6),orders].mean(1)
    rank=1+int(np.sum(vals>vals[0]+1e-12))
    influence={}
    for j,k in enumerate(K):
        r=np.arange(6)!=j
        influence[k]=float(means(M[r][:,r])[2].mean())
    return dict(own=float(own.mean()),wrong=float(wrong.mean()),margin=float(delta.mean()),
        positives=int((own>1e-12).sum()),better_than_wrong_mean=int((delta>1e-12).sum()),
        strict_wins=sum(int(own[j]>max(np.delete(M[j],j))+1e-12) for j in range(6)),
        rank=rank,ties=int(np.sum(np.abs(vals-vals[0])<=1e-12)),min_drop=min(influence.values()),
        without_A=influence["A"],without_D=influence["D"],drop=influence)
def main():
    records={};rows=[];details=[];allperm=[]
    for target in "01":
        for donor in "012":
            transfer=donor!=target and donor!="2"
            for frame in ("aligned","raw"):
                arms={"level":["blocked","blocked_pos","static"],"diff":["blocked","blocked_pos"],"shift":["blocked"]}
                if transfer:
                    for arm in arms:arms[arm]+= ["source","source_pos","common","fixed","reverse","gain_only","shape_only"]
                for arm,modes in arms.items():
                    for mode in modes:
                        M=grid(target,donor,frame,arm,mode);meta=summary(M)
                        key=f"{target}from{donor}_{frame}_{arm}_{mode}"
                        records[key]=dict(matrix=M.tolist(),**meta)
                        rows.append(dict(key=key,**{k:v for k,v in meta.items() if k!="drop"}))
                        if frame=="aligned" and mode in ["source","blocked","static"]:
                            a,b,c=means(M)
                            for j,k in enumerate(K):
                                details.append(dict(key=key,recipient=k,own=a[j],wrong=b[j],margin=c[j],
                                      rank=1+int(np.sum(M[j]>a[j]+1e-12))))
                            if arm=="level":
                                vals=M[np.arange(6),orders].mean(1)
                                allperm.append((key,vals))
    table('comparisons',rows);table('individual',details)
    table('permutations',[dict(assignment="".join(K[j] for j in p),**{key:v[i] for key,v in allperm}) for i,p in enumerate(orders)])
    gate={}
    for t,d in [("1","0"),("0","1")]:
        for arm,mode in [("level","source"),("level","source_pos"),("diff","source"),("diff","source_pos")]:
            key=t+"from"+d+"_aligned_"+arm+"_"+mode;r=records[key]
            gate[key]=dict(positive_mean=r["own"]>1e-12,advantage=r["margin"]>1e-12,stable=r["min_drop"]>1e-12)
    save4("matrices",dict(code=sha4(__file__),utc=time4(),gate=gate,passed=all(all(d.values()) for d in gate.values()),
         gains={k:source_gain(k,"level") for k in [i+s for s in "01" for i in K]},results=records))
    for r in rows:
        if "_aligned_" in r["key"] and (r["key"].endswith(("_source","_blocked","_static"))):
            print(r["key"],"%.3f %.3f %.3f"%(100*r["own"],100*r["wrong"],100*r["margin"]),r["rank"],r["ties"],r["strict_wins"])
if __name__=="__main__":main()
