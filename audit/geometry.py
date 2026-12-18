"""Spatial contrast and two reconstructions of the same run, no EEG timing choices."""
from sensors import *
from extract import masks
def geometry(k):
    meta=paired(k)
    n=meta["volumes"]
    with gzip.open(DATA/f"{k}.nii.gz") as cf,gzip.open(DATA/f"{k}.mag.gz") as mf:
        header(cf.read(352))
        h=mf.read(352)
        require(struct.unpack_from("<hh",h,70)==(4,16) and struct.unpack_from("<fff",h,108)==(352.,0.,0.),"magnitude encoding")
        def grab(f,typ):
            v=np.frombuffer(f.read(96*72*50*np.dtype(typ).itemsize),typ)
            return v.reshape(50,72,96)[Z]
        initial=[grab(cf,"<c8") for _ in range(16)]
        ref=np.mean(initial,axis=0)
        rois=masks(ref)
        rows=[]
        for sl,(mask,_,w,_) in zip(Z,rois):
            yy,xx=np.where(mask)
            plane=np.c_[np.ones(len(xx)),yy-yy.mean(),xx-xx.mean()]
            U=np.linalg.qr(plane)[0]
            shared=U@(U.T@w[0])
            frac=shared@shared/(w[0]@w[0])
            require(np.allclose(w[1],w[0]-shared,rtol=1e-9,atol=1e-12),"projection")
            rows.append(dict(slice=int(sl),squared_weight_fraction=float(frac),
                             remaining_norm_ratio=float(np.linalg.norm(w[1])/np.linalg.norm(w[0]))))
        # Fixed, regular spatial subsample at all times, using the C9 foreground and both anterior sides.
        ix=np.array([j*72*96+i for j,(mask,_,w,_) in enumerate(rois)
                     for i in np.flatnonzero(mask)[w[0]!=0][::24]])
        require(len(ix)>100,"insufficient coverage")
        mag1=np.empty((n,len(ix)))
        mag2=np.empty_like(mag1)
        for i in range(n):
            a=initial[i] if i<16 else grab(cf,"<c8")
            mag1[i]=np.abs(a.ravel()[ix])
            mag2[i]=grab(mf,"<i2").ravel()[ix]
        require(not cf.read(1) and not mf.read(1),"trailing bytes")
    def temporal(x,y):
        valid=(x.std(0)>0)&(y.std(0)>0)
        corr=(zscore(x[:,valid])*zscore(y[:,valid])).mean(0)
        return dict(valid=int(sum(valid)),r_q05_median_q95=np.quantile(corr,[.05,.5,.95]).tolist())
    result=dict(plane_error_check="independent QR agrees with least squares",
                median_overlap=float(np.median([q["squared_weight_fraction"] for q in rows])),
                slice_metrics=rows,spatial_subsample=len(ix),volumes=n,
                reconstruction=temporal(mag1,mag2),difference=temporal(np.diff(mag1,axis=0),np.diff(mag2,axis=0)),
                next_volume_control=temporal(mag1[:-1],mag2[1:]))
    print(k,result["median_overlap"],result["reconstruction"],result["difference"],result["next_volume_control"],flush=True)
    return result
if __name__=="__main__":
    for k in RUN:
        save("geometry_"+k+".json",geometry(k))
