"""Same static diagnostic as C67, new cohort only."""
from judge5 import *
from static4 import fields4
from mom4 import readref,Z,map_coordinates
keys=runs
def run():
    start=time4()
    anchor=readref(runs[0])
    m=np.zeros(anchor['mag'].shape,bool)
    m[13:37]=True
    coord=np.stack(np.where(m))
    valid=np.ones(coord.shape[1],bool)
    # Positions used by every scan and every reference half, in both frames.
    for k in keys:
        b=readref(k)
        H=np.array(read("align_"+k)["H"])
        for half in ("first","second"):
            a=abs(b[half].astype(complex))
            mask=nd.binary_erosion(a>.35*np.percentile(a[Z],95)).astype(float)
            for p in (coord,H[:3,:3]@coord+H[:3,3,None]):
                valid &= map_coordinates(mask,p,order=1)>1-1e-7
    coord=coord[:,valid]
    require(coord.shape[1]>1000,"insufficient common support")
    groups=[s+h for s in '21' for h in 'ab']
    samples={};matrices={};rows=[]
    for k in keys:
        ref=readref(k)
        H=np.array(read("align_"+k)["H"])
        for h,name in zip("ab",["first","second"]):
            mask,fields=fields4(ref,name)
            for frame,J in [('raw',np.eye(4)),('aligned',H)]:
                p=J[:3,:3]@coord+J[:3,3,None]
                for typ,vol in fields.items():
                    q=np.column_stack([map_coordinates(v,p,order=1) for v in vol.transpose(3,0,1,2)])@J[:3,:3]
                    samples.setdefault((frame,typ),{}).setdefault(k[1]+h,[]).append(q.ravel().astype('f4'))
    for (frame,typ),maps in samples.items():
        for residual in ("full","deviations"):
            bank={}
            for gr in groups:
                x=np.array(maps[gr],dtype=float)
                if residual=="deviations":x-=x.mean(0)
                bank[gr]=x/np.linalg.norm(x,axis=1,keepdims=True)
            for x,y in [('2a','2b'),('1a','1b'),('2a','1b'),('2b','1a')]:
                M=bank[x]@bank[y].T
                r,_=stats5(M,persons);key='_'.join([x+y,frame,typ,residual])
                matrices[key]=r
                rows.append(dict(key=key,**{k:v for k,v in r.items() if k not in ('drop','matrix')}))
    table("static",rows)
    save("static",dict(start=start,end=time4(),cells=coord.shape[1],results=matrices,code=sha4(__file__)))
    for row in rows:
        if row["key"].startswith(("2a1b",)) and row["key"].endswith("_full"):
            print(row["key"],round(row["own"],3),round(row["wrong"],3),row["rank"])
if __name__=="__main__":run()
