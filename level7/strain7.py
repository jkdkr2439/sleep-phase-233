"""Necessary axial strain and continuous peak corrections, not measured tissue motion."""
from flow7 import *
import extract
def minimax(X,y):
    A=np.c_[np.vstack((X,-X)),-np.ones(2*len(y))]
    b=np.r_[y,-y]
    r=linprog([0.,0.,0.,1.],A_ub=A,b_ub=b,bounds=(None,None),method="highs")
    require(r.success,r.message)
    u,v=np.split(r.ineqlin.marginals,2)
    z=u-v
    residual=float(abs(y-X@r.x[:-1]).max())
    require(abs(z@X).max()<1e-7 and abs(z).sum()<1+1e-7 and abs(residual-z@y)<1e-7,"minimax dual")
    return residual,float(z@y)

def span(h,fs):
    # Trapezoids are exact at sample times for linear interpolation. Add zero crossings.
    a=h[:-1];b=h[1:]
    I=np.r_[0.,np.cumsum((a+b)/2)/fs]
    ok=a*b<0
    ext=I[:-1][ok]+a[ok]**2/(2*fs*(a[ok]-b[ok]))
    return float(np.ptp(np.r_[I,ext]))
def examine(d):
    i=m.read4("input_"+d.k+"0")["frames"]
    eeg,r=extract.eeg(d.k,i)
    idx=np.array(m.read4("mom_"+d.k+"0")["idx"])
    blocks=np.split(idx,np.flatnonzero(np.diff(idx)>1)+1)
    traces=[eeg[r[b[0]]:r[b[-1]]+750]/d.peak for b in blocks]
    require(all(len(h)==750*len(b) for b,h in zip(blocks,traces)),"volume duration")
    peak=float(max(abs(h).max() for h in traces))
    half=max(span(h,250) for h in traces)/2
    require(peak>=1. and half>0,"drive")
    pure=d.obs&(d.f==0)
    need=abs(d.beta)*d.peak/(C*d.rms)
    rows=[]
    for j,both in enumerate(pure[:-1]&pure[1:]):
        p,q=np.where(both)
        if not len(p):continue
        X=np.c_[np.ones(len(p)),p,q]
        diff=(d.t[j+1]-d.t[j])[both]
        loss,dual=minimax(X,diff)
        rows.append(dict(person=d.k,slot=j,cells=len(p),difference=loss,dual=dual))
    grad=need*max(y["difference"] for y in rows)/2.4
    rate=grad*peak
    lower=grad*half
    fluid=next(r["critical_mm_s"] for r in read("flow")["rows"] if r["person"]==d.k and r["mode"]=="fluid")
    return dict(person=d.k,blocks=len(blocks),samples=sum(len(h) for h in traces),peak_ratio=peak,
        half_span_s=half,pairs=sum(y["cells"] for y in rows),required_sampled=need,
        required_continuous=peak*need,fluid_only_continuous_scalar=peak*fluid,rate_lower_s=rate,
        strain_min_percent=100*lower),rows
def run():
    start=stamp();refs=bank();rows=[];details=[]
    for k in K:
        d=bind(k,refs)
        require(d.pin==read("shape")["inputs"][K.index(k)],"binding")
        y,z=examine(d);rows.append(y);details+=z
        print(y,flush=True)
    table("strain",rows);table("neighbors",details)
    save("strain",dict(start=start,end=stamp(),code=digest(__file__),parent=digest(P/"flow.json"),rows=rows,details=details))
if __name__=="__main__":run()
