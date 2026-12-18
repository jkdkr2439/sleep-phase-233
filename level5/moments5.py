"""Held-out through-origin and centered moments. Historical run uses its own 18 references."""
from align5 import *
import scale4
import csv
def table(name,rows):
    with (P/(name+".csv")).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader();w.writerows(rows)
def moment(x,y,W):
    p=np.einsum("ij,kij->k",x.T@x,W@W.transpose(0,2,1))
    c=np.einsum("ij,kij->k",x.T@y,W)
    return np.column_stack([np.full(len(W),np.sum(y*y)),p,c])
def observe(k,bank,people,nights,trim_edges=False):
    start=time4()
    b=m.readref(k)
    sel,front,idx,bright,y=m.observation(k,b)
    if people==persons:np.testing.assert_array_equal(idx,bind(k))
    ph=scale4.rawphase(k,b,front)
    adj=np.flatnonzero(np.diff(idx)==1)
    if trim_edges:
        require(k=="L2","C82 scope")
        adj=adj[np.isin(idx[adj]-1,idx)&np.isin(idx[adj]+2,idx)]
    require(len(adj)>0 and idx.min()>=16,"temporal support")
    grad=np.stack(np.gradient(b['mag']),axis=-1)[m.Z]
    loc=np.stack(np.where(front));loc[0]+=m.Z[0]
    maps,common,support=m.allmaps(k,bank,loc)
    donors=[i+next(t for t in nights if t!=k[1]) for i in people]
    slots=[m.keys.index(src) for src in donors]
    held=np.zeros((5,len(people),3));native=np.zeros((3,3));sim=np.zeros((len(people),3))
    pos=0;coverage=[];err=0.;moves=[]
    for j,(mask,u,v,l,r) in enumerate(sel):
        w=l|r;sl=slice(pos,pos+w.sum());pos=sl.stop
        if j in (0,len(sel)-1):continue
        inside=front[j]
        g=grad[j,inside].astype(float)/b['mag'][m.Z[j],inside,None]
        X,label=m.local_design(bright[:,sl].astype(float),g,l[w],r[w],*np.where(inside))
        moves.append(np.linalg.norm(X.reshape(-1,3),axis=1))
        inner=nd.distance_transform_edt(mask)[inside]>3
        coord=np.column_stack([np.ones(w.sum()),u[w],v[w]])
        dx=X[adj+1]-X[adj]
        shift=np.roll(X,10,axis=0)
        delayed=shift[adj+1]-shift[adj]
        counts=[int(m.Z[j])]
        for target,ix in enumerate((inner,inner&common[sl])):
            if ix.sum()<4 or np.linalg.matrix_rank(coord[ix])<3:
                counts.append(0);continue
            counts.append(int(ix.sum()))
            q=np.linalg.qr(coord[ix])[0]
            i=([s+len(m.keys) for s in slots] if target else [m.keys.index(k)])
            V=maps[i,sl][:,ix]
            W=m.spatial(V,label[ix],q)
            angle=ph[:,sl][:,ix]
            B=m.deplane(np.sin(angle[adj+1]-angle[adj]),q)
            A=m.deplane(y[:,sl][:,ix][adj+1]-y[:,sl][:,ix][adj],q)
            rows=np.stack([moment(dx,B,W),moment(dx,A,W),moment(dx-dx.mean(0),B-B.mean(0),W)])
            if not target:
                native+=rows[:,0];continue
            held[:3]+=rows
            held[3]+=moment(delayed,B,W)
            held[4]+=moment(dx,B,m.spatial(maps[slots,sl][:,ix],label[ix],q))
            G=maps[m.keys.index(k),sl][ix]
            sim+=np.column_stack([np.full(len(people),np.sum(G*G)),(V*V).sum((1,2)),(V*G).sum((1,2))])
            test=dx@W[-1]
            z=np.array([(B*B).sum(),(test*test).sum(),(B*test).sum()])
            err=max(err,float(np.max(abs(z-rows[0,-1])/(1+abs(z)))))
        coverage.append(counts)
    cells=sum(i[-1] for i in coverage)
    require(cells>0 and pos==len(loc[0]) and err<1e-8 and np.isfinite(held).all() and
            (native[:,:2]>0).all() and (held[:,:,:2]>0).all(),"moments")
    return dict(run=k,donors=donors,code=sha4(__file__),start=start,end=time4(),idx=idx.tolist(),pairs=len(adj),
        pair_start=idx[adj].tolist(),
        source_support=support,coverage=coverage,cells=cells,brute_error=err,
        displacements_p50_p95_max=np.percentile(moves,[50,95,100]).tolist(),
        order="D target, P predictor, C product. native B/A/centered B. held B/A/centered B/shift B/raw B by donor",
        native=native.tolist(),held=held.tolist(),cosine=(sim[:,2]/np.sqrt(sim[:,0]*sim[:,1])).tolist())
def skill(S,gain):
    d,p,c=np.moveaxis(S,-1,0)
    return (2*gain*c-gain*gain*p)/d
def historical():
    # Fresh interpreter, restoring old context for this process only.
    start=time4()
    s.P=Path("level4/evidence")
    s.D=m.D=a.D=scale4.D=Path("data/night")
    before=read("direct")
    bank={k:m.refdata(k) for k in m.keys}
    records={};rebuild={}
    for t in "01":
        for k in s.K:
            row=observe(k+t,bank,s.K,"01")
            records[k+t]=row
            np.testing.assert_allclose(row["native"][0],before["native"][k+t][1],rtol=1e-9)
            print(k+t,row["cells"],flush=True)
    for t,d in ("01","10"):
        gain=[records[k+d]["native"][0][2]/records[k+d]["native"][0][1] for k in s.K]
        val=skill(np.array([records[k+t]["held"][0] for k in s.K]),np.array(gain))
        ref=np.array(before["results"][t+"from"+d+"_zero"]["matrix"])
        np.testing.assert_allclose(val,ref,atol=1e-10,rtol=0)
        rebuild[t+"from"+d]=dict(recomputed=val.tolist(),max_delta=float(abs(val-ref).max()))
    s.P=P
    save("historical",dict(code=sha4(__file__),start=start,end=time4(),comparisons=72,
        previous=sha4("level4/evidence/direct.json"),checks=rebuild))
if __name__=="__main__":
    if "--old" in sys.argv:historical()
    else:
        configure()
        bank={k:m.refdata(k) for k in runs}
        for k in runs:
            z=observe(k,bank,persons,"12")
            save("mom_"+k,z)
            print(k,z["pairs"],z["cells"],flush=True)
