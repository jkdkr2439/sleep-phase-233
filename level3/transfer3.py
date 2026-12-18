"""Leave one person out, raw units. Independent copies of local design for six people."""
from fields import *
from level3.predict import local
def make(k):
    sel,mask,idx,o,e,phys,mo,*_=inputs(k)
    _,mag,_=template(k)
    grad=np.stack(np.gradient(mag),axis=-1)[Z]
    dst=D/(k+"_front.npz")
    require(sha(dst)==read("front_"+k)["sha"],"front")
    with np.load(dst) as z:magdelta=z["intensity"]
    with np.load(D/(k+"_struct.npz")) as z:anatomy=z["f"]
    X=[];pos=0
    for j,(maskj,u,v,left,right) in enumerate(sel):
        w=left|right
        stop=pos+w.sum()
        m=magdelta[:,pos:stop].astype(float)
        pos=stop
        gradj=grad[j,maskj][w]/mag[Z[j],maskj][w,None]
        def features(f):
            return np.column_stack([local(m[:,z],gradj[z],f[z]) for z in (left[w],right[w])])
        f=anatomy[j,maskj][w]
        X.append(np.column_stack([mo[:,j],phys[:,j],features(np.ones(len(f))),features(1-f),features(f)[:,[3,7]]]))
    return g.center(np.stack(X,1)),o["target"],e
def main():
    start=now()
    data={k:make(k) for k in KEYS}
    cols=dict(motion=np.arange(6),combined=np.arange(10),local=np.arange(18),tissue=np.r_[0:10,18:26],full=np.r_[0:10,18:28])
    rows={}
    for k,(x,y,e) in data.items():
        train=[i for i in KEYS if i!=k]
        X=np.concatenate([data[i][0] for i in train])
        Y=np.concatenate([g.center(data[i][1]) for i in train])
        scale=X.std(0)
        XX=X/np.where(scale>1e-10,scale,1.)
        test=x/np.where(scale>1e-10,scale,1.)
        out={}
        for name,ind in cols.items():
            p=np.zeros_like(y)
            for j in range(x.shape[1]):
                a=XX[:,j][:,ind]
                beta=np.linalg.solve(a.T@a+.05*len(a)*np.eye(len(ind)),a.T@Y[:,j])
                p[:,j]=test[:,j][:,ind]@beta
            out[name]=dict(**g.skills(y,p),residual=g.beta(e,y-p))
        rows[k]=dict(train=train,n_train=len(Y),scores=out)
        print(k,[round(t["skill"],5) for t in out.values()],flush=True)
    save("transfer3",dict(start=start,end=now(),rows=rows,code=sha(Path(__file__))))
if __name__=="__main__":main()
