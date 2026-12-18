"""Bound sine-of-phase regression, then remove the imposed EEG-level waveform."""
from flow7 import *
from copy import copy

def temporal(d):
    g=np.zeros_like(d.h)
    g[d.pair]-=d.x;g[d.pair+1]+=d.x
    return g

def bound(d,f,cap):
    # phi(a)=arg(1-f+f exp(ia)). Rotate by -fa and cancel linear terms.
    a=C*cap
    require(0<=a<np.pi/4,"small-angle regime")
    m=f*a/np.cos(a/2)
    phase=f*(1-f)*(f*f+(1-f)**2)*a**3/(6*np.cos(a))
    adj=(2*m)**3/6
    T=abs(d.t)
    g=abs(temporal(d)).sum(0)
    x=abs(d.x).sum(0)
    def dot(z,r):return float(np.sum(T*z*r[:,None,None])/(d.n*len(d.x)))
    return dot(phase,g)+dot(adj,x),dot(f*a,g)

def free_drive(d):
    # Allowed to change the common drive at every distinct slice time, using future EEG too.
    h=copy(d);g=temporal(d);h.h=np.sign(g)
    h.coeff=d.t*abs(g).sum(0)[:,None,None]/(d.n*len(d.x))
    n=net(h,"fluid")
    q,p,it=maximize(n.B,n.cap,n.cost)
    check=certify(n.B,n.cap,n.cost,q,p)
    z=np.zeros(d.obs.size);z[n.ids]=q[:len(n.ids)]
    return h,z.reshape(d.obs.shape),check

def challenge(d):
    rows=[];h,z,check=free_drive(d)
    for mode,caps in [("fluid",[.1,.3,1.,3.]),("tissue",[.1,.3,1.])]:
        r=next(v for v in read("flow")["rows"] if v["person"]==d.k and v["mode"]==mode)
        f=d.f if mode=="fluid" else d.valid-d.f
        for v in caps:
            error,wide=bound(d,f,v)
            low=v*r["unit_beta"]-error;high=v*r["upper"]+error
            goal=abs(d.beta)
            def verdict(lo,hi):
                return "excluded" if goal>hi+1e-11 else "attainable" if goal<lo-1e-11 else "open"
            lo=-1;witness=None
            if mode=="fluid":
                witness=score(h,[(f,z,v)])
                require(abs(witness["linear"]-v*check["primal"]*C)<1e-11,"free signal")
                require(abs(witness["mixed"]-witness["linear"])<=error+1e-12,"nonlinear bound")
                lo=abs(witness["mixed"])
                require(lo<=wide+error+1e-11,"relaxation")
            rows.append(dict(person=d.k,mode=mode,cap=v,goal=goal,nonlinear_radius=error,
                fixed_lower=low,fixed_upper=high,fixed=verdict(low,high),arbitrary_lower=None if witness is None else lo,
                arbitrary_upper=wide+error,arbitrary=verdict(max(lo,low),wide+error)))
    return rows,check

def run():
    start=stamp();refs=bank();rows=[];certificate={}
    for k in K:
        d=bind(k,refs)
        require(d.pin==read("shape")["inputs"][K.index(k)],"binding")
        a,certificate[k]=challenge(d);rows+=a
        print(k,[(r["fixed"],r["arbitrary"]) for r in a],flush=True)
    table("envelope",rows)
    save("envelope",dict(start=start,end=stamp(),code=digest(__file__),parent=digest(P/"flow.json"),certificate=certificate,rows=rows))
if __name__=="__main__":run()
