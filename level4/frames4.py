"""Coordinate contrasts within person. Nominal header coordinates are not measured head position."""
from static4 import *
def coords(H,x):return H[:3,:3]@x+H[:3,3,None]
def pair(k,s,t,flip):
    r=readref(k+s);b=readref(k+t)
    h=np.array(read4("align_"+k+t)["H"])@np.linalg.inv(read4("align_"+k+s)["H"])
    a=mat(r["aff"]);c=mat(b["aff"])
    transforms=dict(array=np.eye(4),header=np.linalg.inv(c)@a,registered=h)
    x,y=("second","first") if flip else ("first","second")
    support,f=fields4(r,x);mask,g=fields4(b,y)
    center=np.r_[(np.array(mask.shape)-1)/2,1.]
    delta=float(np.linalg.norm((a-c)@center))
    support[:13]=False;support[37:]=False
    I=np.stack(np.where(support))
    ok=np.ones(I.shape[1],dtype=bool)
    for J in transforms.values():
        ok &= map_coordinates(mask.astype(float),coords(J,I),order=1)>1-1e-7
    I=I[:,ok]
    require(I.shape[1]>100,"pair overlap")
    records=[]
    for field,vol in f.items():
        row=dict(pair=s+t,person=k,halves="ba" if flip else "ab",field=field,
                 cells=I.shape[1],header_mm=delta)
        v=vol[tuple(I)]
        for name,J in transforms.items():
            p=coords(J,I)
            z=np.column_stack([map_coordinates(u,p,order=1) for u in g[field].transpose(3,0,1,2)])@J[:3,:3]
            row[name]=float(np.sum(v*z)/(np.linalg.norm(v)*np.linalg.norm(z)))
        records.append(row)
    return records
if __name__=="__main__":
    start=time4();rows=[]
    for s,t in ["01","21","02"]:
        for k in K:
            for flip in (False,True):rows+=pair(k,s,t,flip)
        for field in ("phase","smooth","detail","magnitude"):
            M=np.array([[r[u] for u in ("array","header","registered")] for r in rows if r["field"]==field and r["pair"]==s+t])
            print(s+t,field,M.mean(0),sum(M[:,2]>M[:,1]),flush=True)
    table("frames",rows)
    save4("frames",dict(start=start,end=time4(),code=sha4(__file__),rows=rows))
