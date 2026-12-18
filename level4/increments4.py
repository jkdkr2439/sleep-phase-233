"""Compare four observables on identical consecutive changes. C72 follow-up."""
from scale4 import *
OPS=("delta_sin","sin_delta","principal","chord")
def responses(a,i):
    d=(a[i+1]-a[i]+np.pi)%(2*np.pi)-np.pi
    chord=2*np.sin(d/2)
    z=np.sin(a[i+1])-np.sin(a[i])
    err=np.max(np.abs(chord*np.cos(a[i]+d/2)-z))
    require(err<1e-10,"half-angle")
    return (z,np.sin(d),d,chord),err
def measure(k,bank):
    b=readref(k)
    sel,m,idx,bright,y=observation(k,b)
    ph=rawphase(k,b,m)
    grad=np.stack(np.gradient(b['mag']),axis=-1)[Z]
    loc=np.stack(np.where(m));loc[0]+=Z[0]
    maps,common,_=allmaps(k,bank,loc)
    adj=np.flatnonzero(np.diff(idx)==1)
    donors=[s+str(1-int(k[-1])) for s in K]
    slots=[len(keys)+keys.index(src) for src in donors]
    pos=0;native=np.zeros((4,3));summary=np.zeros((4,2,6,3));error=0.
    for j,(mask,u,v,l,r) in enumerate(sel):
        w=l|r;sl=slice(pos,pos+w.sum());pos=sl.stop
        if j in (0,len(sel)-1):continue
        front=m[j];x1,x2=np.where(front)
        g=grad[j,front].astype(float)/b['mag'][Z[j],front,None]
        X,groups=local_design(bright[:,sl].astype(float),g,l[w],r[w],x1,x2)
        inner=nd.distance_transform_edt(mask)[front]>3
        coord=np.column_stack([np.ones(w.sum()),u[w],v[w]])
        z,err=responses(ph[:,sl],adj);error=max(error,err)
        for held,ix in enumerate((inner,inner&common[sl])):
            if ix.sum()<4 or np.linalg.matrix_rank(coord[ix])<3:continue
            q=np.linalg.qr(coord[ix])[0]
            W=spatial(maps[slots if held else [keys.index(k)],sl][:,ix],groups[ix],q)
            if not held:
                p=X@W[0];diff=p[adj+1]-p[adj]
                for t,h in enumerate(z):native[t]+=centered(deplane(h[:,ix],q),diff)
            else:
                gram=(W@W.transpose(0,2,1)).reshape(6,-1);flat=W.reshape(6,-1)
                rows=np.arange(len(adj))
                for t,h in enumerate(z):
                    target=deplane(h[:,ix],q)
                    for qx,x in enumerate((X,np.roll(X,10,axis=0))):
                        summary[t,qx]+=stats(x[adj+1]-x[adj],target,rows,rows,gram,flat)
    old=judge.m(k)
    np.testing.assert_allclose(native[0],old['source_fit'][1],rtol=1e-9,atol=1e-8)
    np.testing.assert_allclose(summary[0,0],np.array(old["stats"]["diff"])[0,slots],rtol=1e-9,atol=1e-8)
    return dict(native=native.tolist(),held=summary.tolist(),error=float(error),donors=donors,pairs=len(adj))
def generate(data):
    rows=[];report={};perms=[];individual=[]
    for s in "01":
        b=str(1-int(s));target=[i+s for i in K];source=[i+b for i in K]
        for t,op in enumerate(OPS):
            a=np.array([data[i]["native"][t][2]/data[i]["native"][t][1] for i in source])
            for mode in ("source","shape_only","gain_only","shift","positive"):
                v=np.array([data[i]["held"][t][int(mode=="shift")] for i in target])
                d,p,c=np.moveaxis(v,2,0)
                g=a[None,:]
                if mode=="shape_only":g=a[:,None]
                if mode=="gain_only":p,c=np.diag(p)[:,None],np.diag(c)[:,None]
                if mode=="positive":g=np.maximum(g,0.)
                M=(2*g*c-g*g*p)/d
                label=s+"from"+b+"_"+op+"_"+mode
                r=judge.summary(M)
                if op=="delta_sin" and mode=="source":
                    np.testing.assert_allclose(M,judge.grid(s,b,"aligned","diff","source"),atol=1e-9)
                report[label]=dict(**r,matrix=M.tolist(),source_gains=a.tolist())
                rows.append(dict(key=label,**{k:v for k,v in r.items() if k!="drop"}))
                own,wrong,margin=judge.means(M)
                for i,k in enumerate(K):
                    individual.append(dict(key=label,person=k,own=own[i],other=wrong[i],margin=margin[i],gain=a[i]))
                perms.append((label,M[np.arange(6),judge.orders].mean(1)))
                if mode in ("source","shift"):print(label,round(r["own"]*100,3),round(r["wrong"]*100,3),r["rank"],r["strict_wins"])
    judge.table("increments",rows);judge.table("increments_person",individual)
    judge.table("increments_assignments",[dict(order="".join(K[j] for j in order),**{k:v[i] for k,v in perms}) for i,order in enumerate(judge.orders)])
    return report
if __name__=="__main__":
    start=time4();bank={k:refdata(k) for k in keys}
    data={}
    for k in [s+i for i in "01" for s in K]:
        data[k]=measure(k,bank);print(k,flush=True)
    report=generate(data)
    save4("increments",dict(start=start,end=time4(),code=sha4(__file__),data=data,results=report,operators=OPS,
          order="native op x DPC, held op x (current,rolled 10) x donor x DPC"))
