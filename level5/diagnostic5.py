"""C86, post hoc. Describe exceptions using bounds on one-parameter recalibration.
Never imported by the frozen scoring code. Uses held-out answers for diagnosis only.
"""
from judge5 import *
def run():
    checks=read("verdict")["results"]
    rows=[];summary={}
    for source,target in ("12","21"):
        key=source+"to"+target
        a=np.diag(checks[key+"_B"]["matrix"])
        f=np.diag(checks[key+"_fixed"]["matrix"])
        for j,p in enumerate(persons):
            r=read("mom_"+p+target)
            native=read("mom_"+p+source)["native"][0]
            g=native[2]/native[1]
            d,e,c=np.array(r["held"][0]).T
            ceiling=c*c/(d*e)
            optimum=c/e
            loss=e[j]/d[j]*(g-optimum[j])**2
            require(abs(ceiling[j]-loss-a[j])<1e-10,"quadratic decomposition")
            rows.append(dict(direction=key,person=p,source_gain=g,own=a[j],fixed=f[j],change=f[j]-a[j],
                posthoc_optimal_gain=optimum[j],same_map_ceiling=ceiling[j],gain_loss=loss,
                most_favorable_donor_ceiling=ceiling.max(),donor=r["donors"][int(ceiling.argmax())]))
        summary[key]=dict(mean_change=float((f-a).mean()),without_L=float((f[:-1]-a[:-1]).mean()),
            contribution_L=float((f[-1]-a[-1])/len(f)),shares=float((f[-1]-a[-1])/(f-a).sum()))
    table("diagnostic",rows)
    save("diagnostic",dict(utc=time4(),code=sha4(__file__),locked_verdict=sha4(P/"verdict.json"),summary=summary,
        scope="uses target labels post hoc, only for single through-origin gain conditional on the fixed predictor, not a held-out score"))
if __name__=="__main__":run()
