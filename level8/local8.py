"""No template for constructing the local counterfactual velocity."""
from predict8 import *
def run():
    start=now();rows=[]
    for a in read("forecasts")["rows"]:
        k=a["person"];r=read("selection")["chosen"][k]
        n,aff,ref,mag,_,raw=reference(k)
        require(raw==a["prefix_raw"],"prefix changed")
        sel,obs,t,Q=geometry(ref)
        f,v,stats=anatomy(k,aff,mag,sel)
        ns,idx,p,peak,times=clock(k,r,n)
        with np.load(D/(k+"_strict.npz")) as d:
            np.testing.assert_array_equal(obs,d["obs"]);x=d["x"][5]
        y=np.ones((len(idx),int(obs.sum())),complex)
        jj=np.where(obs)[0];links=[]
        for w,central,cap in [(v-f,True,.3),(f,False,1.)]:
            speed,meta=m.prior.loops(w,central);links.append(meta)
            y+=w[obs]*(np.exp(1j*flow.C*cap*(times[5][:,jj]/peak)*speed[obs])-1)
        pred=project(np.sin(np.angle(y[p+1]*y[p].conj())),Q,obs)
        path=D/(k+"_local.npy")
        if path.exists():np.testing.assert_array_equal(pred,np.load(path))
        else:np.save(path,pred)
        expected=float(np.mean(pred*x[:,jj]*t[obs]))
        rows.append(dict(person=k,sha=sha4(path),expected=expected,loops=links,reg=stats))
        print(k,expected,flush=True)
    save("local",dict(start=start,end=now(),rows=rows,code=digest(__file__)))
if __name__=="__main__":run()
