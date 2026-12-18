"""Ideal linear single-compartment phase encoding. SI units. Separate finite-pulse stress."""
from model6 import *
MU0=4*np.pi*1e-7
def periodic(n=21):
    # Independent analytic velocity and current modes. No k=0 mode.
    L=.16
    x=np.stack(np.meshgrid(*([np.arange(n)*L/n]*3),indexing="ij"),axis=-1)
    v=np.zeros_like(x);j=np.zeros_like(x)
    for direction,pol,weight,offset in [((1,2,1),(0,1,-2),.31,.1),((2,-1,3),(1,2,0),.35,.45),((3,1,-1),(1,-2,1),.29,.9)]:
        k=2*np.pi*np.array(direction)/L;a=weight*VEL*unit(np.array(pol))
        require(abs(k@a)<1e-16,"incompressible")
        phi=(x@k+offset)[...,None]
        v+=a*np.cos(phi)
        j-=M1/(TE*MU0)*np.cross(k,a)*np.sin(phi)
    freq=2*np.pi*np.fft.fftfreq(n,d=L/n)
    grid=np.stack(np.meshgrid(freq,freq,freq,indexing="ij"),axis=-1)
    den=np.sum(grid*grid,axis=-1);den[0,0,0]=1.
    F=np.fft.fftn(j,axes=(0,1,2))
    bhat=1j*MU0*np.cross(grid,F)/den[...,None]
    B=np.fft.ifftn(bhat,axes=(0,1,2)).real
    d=TE*B-M1*v
    err=float(np.linalg.norm(d)/np.linalg.norm(M1*v))
    require(err<1e-12,"inverse curl")
    a=wave().ravel()[::127]
    phi=GAMMA*TE*B[...,2,None]*a
    flow=GAMMA*M1*v[...,2,None]*a
    zz=float(np.max(abs(np.exp(1j*phi)-np.exp(1j*flow))))
    require(zz<1e-12,"complex signal")
    return dict(n=n,L_m=L,rel_vector_error=err,frames=len(a),complex_error=zz,
        velocity_peak_m_s=float(np.max(np.linalg.norm(v,axis=-1))),field_peak_T=float(np.max(np.linalg.norm(B,axis=-1))),
        current_peak_A_m2=float(np.max(np.linalg.norm(j,axis=-1))),
        field_phase_peak_rad=float(np.max(abs(phi))),reverse_separation_rad=float(np.max(abs(phi+flow))))
def design():
    out={}
    for name,second in [("same",(1,1)),("both_doubled",(2,2)),("near",(1,1.01)),("moment_off",(1,0)),
                        ("reverse",(1,-1)),("double_TE",(2,1))]:
        a=np.array([[1.,1.],second])
        rank=int(np.linalg.matrix_rank(a))
        out[name]=dict(normalized=a.tolist(),rank=rank,condition=float(np.linalg.cond(a)) if rank==2 else None)
    return out
def finite(drive,steps=8,polarity=1.,strength=1.,advance=0.):
    # Exact particle rotation in each ideal section, with time-constant angular speed per encoding.
    # u = transverse horizontal, v = height. Signed displacement sampled about the lobe midpoint.
    field,vel,u,v=geometry()
    r2=u*u+v*v
    omega=VEL*strength/R*(-np.expm1(-r2)/r2)
    w=.002;sep=.008;g=.010
    time=w*((np.arange(steps)+.5)/steps-.5)
    rate=drive.ravel()[:,None]*omega
    def height(t):
        return R*(u*np.sin(rate*t)+v*np.cos(rate*t))
    phi=GAMMA*g*polarity*w*sum(height(t+sep/2+advance)-height(t-sep/2+advance) for t in time)/steps
    return phi
def finite_report(drive,layout=0,polarity=1.,strength=1.,advance=0.):
    phi=finite(drive,8,polarity,strength,advance)
    fine=finite(drive,16,polarity,strength,advance)
    f,vel,u,v=geometry()
    approx=GAMMA*M1*polarity*strength*VEL*drive.ravel()[:,None]*vel[0]
    w=np.roll(WEIGHTS,layout)[None,:,None]
    z=(1-w)+w*np.exp(1j*phi[:,None,:])
    ref=calibration(layout);avg=np.mean([calibration(i) for i in range(8) if i!=layout],axis=0)
    return dict(angle_peak_rad=float(abs(phi).max()),quad_error=float(abs(phi-fine).max()),
        rel_error=float(np.linalg.norm(phi-approx)/np.linalg.norm(approx)) if np.any(approx) else None,
        analysis=analyze(drive,np.angle(z),abs(z)-1,f,ref,avg,u))
if __name__=="__main__":
    start=stamp()
    cases={"base":{},"off":{"strength":0.},"balanced":{"polarity":0.},"reverse":{"polarity":-1.},
        "late":{"advance":.01},"fast":{"strength":10.}}
    rows={k:finite_report(wave(),**v) for k,v in cases.items()}
    ideal=[periodic(n) for n in (13,21,31)]
    save("identity",dict(start=start,end=stamp(),code=sha(__file__),mu0=MU0,ideal=ideal,design=design(),
        finite=rows,parameters=cases,field_equivalent_pT_per_um_s=M1/TE*1e6))
    for k,row in rows.items():print(k,row["analysis"]["passed"],row["rel_error"],row["quad_error"])
    print(ideal[1])
