from fields import *
def analyze(k):
    sel,mask,idx,o,e,phys,mo,s,t,v=inputs(k)
    supported=(abs(t)<=.0003)&(abs(v)<=.003)
    _,(F,A,B),_=next(a for a in maps(k,mask) if a[0]==k)
    path=D/(k+"_counter.npz")
    r=read("forward_"+k)
    require(sha(path)==r['cache'],"cache")
    y=o["target"]
    with np.load(path) as z:p=z[k]
    loss=np.empty_like(y)
    for j,(m,x,u,l,b) in enumerate(sel):
        f,a,q=[h[j,m][l|b] for h in (F,A,B)]
        angle=g.GAMMA*g.M1*(t[:,j,None]*a-v[:,j,None]*q)
        loss[:,j]=1-np.sqrt(1-2*f*(1-f)*(1-np.cos(angle))).min(1)
    require(abs(loss.max()-r['metrics'][k]['brightness_drop'])<1e-12,"phasor identity")
    def centered(a):
        return np.where(supported,a-(a*supported).sum(0)/supported.sum(0),0.)
    x,b=centered(y),centered(p)
    return dict(retained=int(supported.sum()),total=int(y.size),skill=1-float(np.sum((x-b)**2)/np.sum(x**2)),
         full=r['metrics'][k]['skill'],brightness_max_full=float(loss.max()),brightness_max=float(loss[supported].max()))
if __name__=="__main__":
    a={k:analyze(k) for k in KEYS};save("tail",dict(rows=a,utc=now(),code=sha(Path(__file__))))
    for k,v in a.items():print(k,v)
