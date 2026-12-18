"""Bind C59, C74 and C91 to the same native frames. No new image downloads."""
from pathlib import Path
import os,sys,re,hashlib,csv,json
os.environ["OPENBLAS_NUM_THREADS"]="1"
sys.path.insert(0,str(Path.cwd()/"level6"))
import boundary6 as old
from boundary6 import m,np,K,require,stamp,sha,load_eeg,center,GAMMA,M1
from scipy import ndimage as nd
from types import SimpleNamespace
P=Path("level7/evidence");P.mkdir(exist_ok=True,parents=True)
def read(k):return json.loads((P/(k+".json")).read_text(encoding="utf8"))
def save(k,d):
    f=P/(k+".json");t=f.with_suffix(".tmp")
    t.write_bytes((json.dumps(d,indent=2,allow_nan=False)+"\n").encode());t.replace(f)
def table(k,v):
    with (P/(k+".csv")).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,list(v[0]),lineterminator="\n");w.writeheader();w.writerows(v)
def digest(f):return hashlib.sha256(Path(f).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def bank():return {k:m.refdata(k) for k in m.keys}
def shift(f,i,j):
    g=np.roll(f,j,axis=i)
    g.swapaxes(i,0)[0 if j==1 else -1]=0
    return g
def bind(k,refs,full=False):
    prev=old.read("bridge")["run"][K.index(k)]
    b=next(y for y in old.read("boundary")["rows"] if y["person"]==k and y["mode"]=="four")
    r=Path("level3/evidence/reg_"+k+".json")
    meta=json.loads(r.read_text());src=Path("data",k+"_struct.npz")
    require(sha(src)==meta["cache"] and not any(y["flag"] for y in meta["align"].values()),"structure")
    for j in meta["source"]["files"]:require(sha(Path("data",j["name"]))==j["sha256"],"T1/T2")
    geo=m.read4("input_"+k+"0")
    np.testing.assert_allclose(meta["orientation"],geo["orientation"],atol=1e-7)
    mat=np.array(geo["orientation"])[:3,:3]
    np.testing.assert_allclose(np.linalg.norm(mat,axis=0),[2.5,2.5,2.4],atol=.001)
    side=Path("data",k+".json")
    te=float(re.search(r'"EchoTime":\s*([0-9.]+)',side.read_text())[1]);require(te==.036,"TE")
    with np.load(src) as a:f=a["f"];valid=a["valid"]
    require(f.shape==valid.shape==(26,72,96) and np.all((0<=f)&(f<=1)) and np.all(f[~valid]==0),"weights")
    slices=old.support(k,refs)
    t=np.zeros_like(f[1:-1]);obs=np.zeros_like(t,bool)
    for j,item in enumerate(slices):
        if item is None:continue
        p,q,X,y=item
        t[j,p,q]=y-X@np.linalg.lstsq(X,y,rcond=None)[0];obs[j,p,q]=True
    n=int(obs.sum());require(n==prev["cells"]==b["cells"],"C98 count")
    t/=np.sqrt(np.sum(t*t)/n)
    _,p,q=np.where(obs)
    a,c,d,e=int(p.min()),int(p.max()+1),int(q.min()),int(q.max()+1)
    require((a+c-1+1)//2==b["cut_row"] and (d+e)//2==b["cut_col"],"C98 cut")
    idx=np.array(m.read4("mom_"+k+"0")["idx"])
    times,alt,pins=load_eeg(k,idx)
    require(prev["pins"]["inputs"]==pins["inputs"],"EEG")
    eeg=times[5];peak=float(np.max(abs(eeg)));h=eeg/peak
    pair=np.flatnonzero(np.diff(idx)==1)
    diff=center(eeg[pair+1]-eeg[pair])
    rms=float(np.sqrt((np.sum(diff**2,0)*np.sum(t*t,(1,2))).sum()/(len(pair)*n)))
    measured=prev["observed_data"]["observed"]
    require(abs(rms-measured["rms"])<1e-10 and len(pair)==prev["pairs"],"C91 units")
    if full:
        new=old.work(k,refs)
        for comp in ("observed","transport","residual","magnitude"):
            for field in ("beta","lagged","swapped"):
                np.testing.assert_allclose(new["observed_data"][comp][field],prev["observed_data"][comp][field],atol=1e-12,rtol=0)
    x=diff/rms
    coeff=t*(x*x).mean(0)[:,None,None]*(rms/peak)/n
    np.testing.assert_allclose(np.sum(t*coeff),rms/peak,atol=1e-12)
    z=np.s_[:,a:c,d:e]
    pin=dict(person=k,struct=meta["cache"],registration=digest(r),ref=geo["ref_sha"],metadata=sha(side),te=te,
        grid=[24,c-a,e-d],cells=n,missing=int(np.sum(obs&~valid[1:-1])),pairs=len(pair),
        observed_beta=measured["beta"],rms=rms,peak=peak,axis_cos=float(mat[2,2]/np.linalg.norm(mat[:,2])),
        support_sha=hashlib.sha256(obs.tobytes()).hexdigest(),eeg=pins["inputs"])
    return SimpleNamespace(k=k,b=b,h=h,x=x,pair=pair,rms=rms,peak=peak,n=n,slices=slices,pin=pin,
         beta=measured["beta"],t=t[z],obs=obs[z],coeff=coeff[z],cut=(b["cut_row"]-a,b["cut_col"]-d),
         f=f[1:-1][z],valid=valid[1:-1][z],f0=f,v0=valid,z=z,t0=t)
def floor(data,s):
    active=0;loss=0.;kept=0.
    for j,item in enumerate(data.slices):
        if item is None:continue
        p,q,X,_=item
        t=data.t0[j,p,q];z=~s[j+1,p,q]
        active+=int(sum(~z));kept+=float(t[~z]@t[~z])
        v=t[z]-X[z]@np.linalg.lstsq(X[z],t[z],rcond=None)[0]
        loss+=float(v@v)
    return dict(active=active,fraction=active/data.n,energy_kept=kept/data.n,
        floor=float(np.sqrt(loss/data.n)),excluded=bool(loss/data.n>1e-16))
def compare(d):
    f=d.f0;v=d.v0
    masks={"strict":f>=.5,"positive":f>0,"valid":v,"all":np.ones_like(v),"none":np.zeros_like(v)}
    for i in (1,2):masks["dilate"+str(i)]=nd.binary_dilation(f>0,iterations=i,mask=v)
    for i in range(3):
        for j in (-1,1):masks[f"axis{i}_{j}"]=(shift(f,i,j)>0)&v
    return [dict(person=d.k,mode=k,**floor(d,s)) for k,s in masks.items()]
def run():
    start=stamp();refs=bank();rows=[];pins=[]
    for k in K:
        d=bind(k,refs,True)
        r=compare(d);rows.extend(r);pins.append(d.pin)
        print(k,d.pin["grid"],d.pin["missing"],[round(z["floor"],4) for z in r[:7]],flush=True)
    table("shape",rows)
    save("shape",dict(start=start,end=stamp(),code=digest(__file__),inputs=pins,rows=rows,
        upstream={k:digest(old.P/(k+".json")) for k in ("bridge","boundary","return","model")}))
if __name__=="__main__":run()
