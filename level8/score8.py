"""Reveal only after both prediction ledgers are committed. No fitting."""
from transport8 import *
EPS=1e-12
def tracked(name):
    f="level8/evidence/"+name+".json"
    b=subprocess.check_output(["git","show","HEAD:"+f])
    require(hashlib.sha256(b).hexdigest()==digest(f),"commit before reveal")
def verify():
    gate()
    for name in ("selection","prefix","forecasts","local","sealed","full","conditional"):tracked(name)
    a=read("conditional")
    require(a["seal"]==digest(P/"sealed.json") and a["raw"]==digest(P/"full.json"),"seal changed")
    rows=read("forecasts")["rows"]
    require([r["person"] for r in rows]==list(read("selection")["chosen"])==[r["person"] for r in a["rows"]],"all participants")
    for u,r,loc in zip(rows,a["rows"],read("local")["rows"],strict=True):
        require(loc["person"]==r["person"] and sha4(D/(r["person"]+"_local.npy"))==loc["sha"],"local prediction")
        require(r["parent"]==u["sha"] and sha4(D/(r["person"]+"_transport.npz"))==r["sha"],"secondary changed")
    return rows
def response(path,a,d):
    idx=d["idx"];p=d["p"];obs=d["obs"]
    np.testing.assert_array_equal(p,np.flatnonzero(np.diff(idx)==1))
    require(idx.min()>=16 and len(p)==a["pairs"],"non-overlap")
    raw=np.empty((len(idx),int(obs.sum())),complex);i=0
    with gzip.open(path) as stream:
        n,_=extract.header(stream.read(352))
        require(n==a["frames"] and hashlib.sha256(stream.read(16*VOL)).hexdigest()==a["prefix_raw"],"prefix")
        for j in range(16,n):
            buf=stream.read(VOL)
            if i<len(idx) and idx[i]==j:
                raw[i]=np.frombuffer(buf,dtype="<c8").reshape(50,72,96)[Z[1:-1]][obs];i+=1
        require(i==len(idx) and not stream.read(1) and np.isfinite(raw).all() and np.min(abs(raw))>0,"complex")
    raw/=abs(raw)
    y=(raw[p+1]*raw[p].conj()).imag
    np.testing.assert_allclose(y,np.sin(np.angle(raw[p+1])-np.angle(raw[p])),rtol=0,atol=1e-12)
    sel,check,t,Q=geometry(reference(a["person"])[2]);np.testing.assert_array_equal(obs,check)
    v=project(y,Q,obs)
    pos=0
    for mask in obs:
        pts=np.column_stack(np.where(mask))
        if not len(pts):continue
        X=np.c_[np.ones(len(pts)),pts];sl=slice(pos,pos+len(pts));pos=sl.stop
        direct=y[:,sl].T-X@np.linalg.lstsq(X,y[:,sl].T,rcond=None)[0]
        np.testing.assert_allclose(v[:,sl],direct.T,atol=1e-10,rtol=0)
    return v
def stats(y,guess):
    require(y.shape==guess.shape and np.isfinite(guess).all(),"prediction")
    yy=float(np.sum(y*y));gg=float(np.sum(guess*guess));yg=float(np.sum(y*guess))
    sse=float(np.sum((y-guess)**2))
    skill=1-sse/yy
    require(abs(skill-(2*yg-gg)/yy)<1e-11,"score")
    return dict(energy=yy,power=gg,cross=yg,sse=sse,skill=skill)
def evaluate(a):
    k=a["person"];d=load_forecast(a)
    with np.load(D/(k+"_transport.npz")) as tmp:v=tmp["transport"];mirror=tmp["mirror"]
    y=response(confirm(a),a,d)
    jj=np.where(d["obs"])[0];t=d["t"][d["obs"]]
    def beta(x):
        proj=np.add.reduceat((x*t)[:,np.argsort(jj,kind="stable")],np.r_[0,np.flatnonzero(np.diff(jj))+1],axis=1)
        return (np.einsum("tj,ltj->l",proj,d["x"][:,:,np.unique(jj)])/x.size).tolist()
    obs=beta(y)
    p=d["est"]
    branches={"motion":p,"local":np.load(D/(k+"_local.npy")),"plain":d["plain"],"motion_reverse":-p,"motion_shift":np.roll(p,10,axis=0),
        "transport":v,"mirror":mirror,"transport_reverse":-v,"transport_shift":np.roll(v,10,axis=0),"sum":p+v}
    metrics={}
    for name,z in branches.items():
        b=beta(z);pred=b[5]
        require(abs(pred-np.mean(z*d["x"][5][:,jj]*t))<1e-11,"projection")
        metrics[name]=dict(**stats(y,z),lags=b,beta=pred,squared=(pred-obs[5])**2,absolute=abs(pred-obs[5]))
    require(abs(a["expected"]-metrics["motion"]["beta"])<1e-11 and abs(a["nominal"]-metrics["plain"]["beta"])<1e-11,"frozen scalar")
    return dict(person=k,pairs=len(y),cells=len(t),beta=obs[5],observed_lags=obs,metrics=metrics,
         constant=(a["nominal"]-obs[5])**2,zero=obs[5]**2,aligned=a["aligned"],flags=[e for e,r in a["reg"].items() if r["flag"]])
def aggregate(rows):
    avg=lambda z:float(np.mean(z))
    def lag(x):
        a=np.mean(x,axis=0)
        return dict(values=a.tolist(),peak=int(np.arange(-500,501,100)[np.argmax(abs(a))]))
    scores={};n=len(rows)
    for mode in rows[0]["metrics"]:
        a=[r["metrics"][mode] for r in rows];v=np.array([z["skill"] for z in a])
        scores[mode]=dict(mean=float(v.mean()),positive=int(sum(v>EPS)),ties=int(sum(abs(v)<=EPS)),
          omit={r["person"]:float(np.delete(v,i).mean()) for i,r in enumerate(rows)} if n>1 else {},
          mse=avg([z["squared"] for z in a]),mae=avg([z["absolute"] for z in a]),
          signed=avg([z["beta"] for z in a]),lag=lag([z["lags"] for z in a]),
          residual=lag([np.subtract(r["observed_lags"],z["lags"]) for r,z in zip(rows,a)]))
    base=avg([r["zero"] for r in rows]);constant=avg([r["constant"] for r in rows])
    x=scores["motion"];v=scores["transport"]
    ok=bool(n>=3 and all(r["aligned"] for r in rows))
    def better(name,others):return all(scores[name]["mean"]>scores[j]["mean"]+EPS for j in others)
    g=dict(complete=ok,positive=x["mean"]>EPS,omit=bool(x["omit"]) and min(x["omit"].values())>EPS,
      reverse=better("motion",["motion_reverse"]),shift=better("motion",["motion_shift"]),
      plain=better("motion",["plain"]),beats_zero=x["mse"]<base,beats_constant=x["mse"]<constant)
    h=dict(complete=ok,positive=v["mean"]>EPS,all_positive=v["positive"]==n,
      reverse=better("transport",["transport_reverse"]),shift=better("transport",["transport_shift"]),mirror=better("transport",["mirror"]))
    return dict(n=n,observed=lag([r["observed_lags"] for r in rows]),zero=base,constant=constant,
         primary=g,primary_pass=all(g.values()),secondary=h,secondary_pass=all(h.values()),scores=scores)
def run():
    start=now();rows=verify()
    require(not (P/"verdict.json").exists(),"retain first reveal")
    data=[evaluate(r) for r in rows];group=aggregate(data)
    save("verdict",dict(start=start,end=now(),precommit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
       strict=digest(P/"sealed.json"),secondary=digest(P/"conditional.json"),rows=data,group=group))
    print(group["primary"],group["secondary"])
    for k,x in group["scores"].items():print(k,x["mean"],x["positive"],x["mse"])
if __name__=="__main__":run()
