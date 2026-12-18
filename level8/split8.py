"""Exploratory after C124. Exact decomposition using only sealed moments."""
from score8 import *
def components():
    v=read("verdict")
    rows=[]
    for r,a in zip(v["rows"],read("forecasts")["rows"],strict=True):
        m0=r["metrics"];p=m0["motion"];z=m0["transport"];s=m0["sum"]
        n=r["cells"]*r["pairs"];e=p["energy"];b=a["nominal"]
        require(abs(b-m0["plain"]["beta"])<1e-14,"constant")
        unit_power=e/n
        residual=r["beta"]-z["beta"]
        def gain(x,t):return (2*t*x-x*x)/unit_power
        extra=s["skill"]-z["skill"]
        # plain = b * normalized x times t, so the cross term is b times residual beta.
        g=gain(b,residual)
        inside=gain(p["beta"],residual)
        require(abs(gain(b,r["beta"])-m0["plain"]["skill"])<EPS,"basis")
        require(abs(s["beta"]-z["beta"]-p["beta"])<EPS,"sum")
        rows.append(dict(person=r["person"],beta=r["beta"],motion=p["beta"],transport=z["beta"],combined=s["beta"],
            residual=residual,left=r["beta"]-s["beta"],measured_axis_energy_share=r["beta"]**2/unit_power,
            extra=extra,parallel=inside,orthogonal=extra-inside,plain_extra=g,
            transport_plus_plain_skill=z["skill"]+g,transport_plus_plain_squared=(residual-b)**2,
            sum_squared=s["squared"],transport_squared=z["squared"],motion_squared=p["squared"]))
    avg={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!="person"}
    decomp={}
    for k in ("residual","left"):
        vals=np.array([r[k] for r in rows])
        decomp[k]=dict(squared_mean=float(vals.mean()**2),centered=float(vals.var()),mean_squared=float(np.mean(vals**2)))
    return dict(rows=rows,mean=avg,bias=decomp)
if __name__=="__main__":
    tracked("verdict")
    a=components()
    save("split",dict(utc=now(),source=digest(P/"verdict.json"),code=digest(__file__),exploratory=True,**a))
    print(a)
