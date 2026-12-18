"""Deterministic mechanism challenge. No human outcomes, parameter fitting or RNG here."""
from pathlib import Path
import sys,os,hashlib,json,datetime,csv
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from extract import require
P=Path("level6/evidence");P.mkdir(exist_ok=True,parents=True)
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def save(name,obj):
    f=P/(name+".json");p=f.with_suffix(".tmp")
    p.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8");p.replace(f)
def read(name):return json.loads((P/(name+".json")).read_text())
def table(name,rows):
    with (P/(name+".csv")).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
GAMMA=2*np.pi*42.58e6
TE=.036
M1=1.6e-7
VEL=.0005
R=.003
N=31;FS=20
LAGS=np.arange(-500,501,100)
WEIGHTS=np.array([.12,.47,.19,.28,.08,.36,.14,.22])
def unit(v):
    d=np.linalg.norm(v)
    return v/d if d>1e-15 else np.zeros_like(v)
def wave():
    # 31 four-second blocks. Equal ideal cardiac/respiratory phases, differing wave phase.
    t=np.arange(4*FS)[None,:]/FS
    j=np.arange(N)[:,None]
    a=sum(b*np.sin(2*np.pi*(t*f+c*j*j/N)) for b,f,c in [(1,.75,1),(.55,1.25,3),(.25,1.75,7)])
    return a/np.max(abs(a))
def calibration(i):
    # Independent synthetic localizer. Correlation loading and mobile fraction share a cause by construction.
    t=np.arange(128)*2*np.pi/128
    seed=np.cos(t)
    w=np.roll(WEIGHTS,i)
    private=np.cos(np.arange(2,10)[:,None]*t)
    movie=1+.005*(w[:,None]*seed+np.sqrt(1-w*w)[:,None]*private)
    measured=np.corrcoef(np.vstack((1+.005*seed,movie)))[0,1:]
    np.testing.assert_allclose(measured,w,atol=1e-12)
    return measured
def geometry(size=1.,offset=0.,tilt=0.,asym=0.,flat=False):
    # Sample cross-sections of separate straight tubes. h = horizontal, z = scanner axis.
    alpha=np.arange(8)*np.pi/8
    axis=np.column_stack([np.cos(alpha),np.sin(alpha),np.zeros(8)])
    h=np.column_stack([-np.sin(alpha),np.cos(alpha),np.zeros(8)])
    z=np.array([0.,0.,1.])
    u,v=np.meshgrid(np.arange(-4.5,5),np.arange(-4.5,5))
    u=u.ravel()*.5;v=v.ravel()*.5
    q=u[None,:,None]*h[:,None,:]+v[None,:,None]*z
    current=np.cross(axis[:,None,:],q)/np.maximum(1.,u*u+v*v)[None,:,None]
    # Velocity calculated directly from polar circulation, not from the current template.
    x=u-offset;y=v-asym
    r2=x*x+y*y
    omega=-np.expm1(-r2/(size*size))/r2
    if flat:omega=np.ones_like(omega)
    velocity=(x[None,:,None]*z-y[None,:,None]*h[:,None,:])*omega[None,:,None]
    m=np.array([np.sin(tilt),0.,np.cos(tilt)])
    return current,velocity@m,u,v
def analyze(x,y,mag,field,own,other,u):
    # x holds simulated EEG proxy by physiological block. Responses have shape time x patch x location.
    h=x.ravel()
    y=y.reshape(len(h),-1);mag=mag.reshape(len(h),-1)
    y-=y.mean(0);mag-=mag.mean(0)
    own3=(field*own[:,None,None]).reshape(-1,3)
    other_z=(field[:,:,2]*other[:,None]).ravel()
    z=own3[:,2];q=y@unit(z)
    lags=[float(unit(np.roll(h,int(l*FS/1000)))@unit(q)) for l in LAGS]
    zero=lags[5]
    p=unit(h)@y
    proj=[float(p@unit(c)) for c in own3.T]
    rho=[a/np.linalg.norm(y) if np.linalg.norm(y)>1e-15 else 0. for a in proj]
    bright=float(unit(h)@mag@unit(z)/np.linalg.norm(mag)) if np.linalg.norm(mag)>1e-15 else 0.
    beta=float(h@q/(h@h))
    swaps=[float(np.roll(x,j,axis=0).ravel()@q/(h@h)) for j in range(1,len(x))]
    ratios=[b/beta for b in swaps] if abs(beta)>1e-14 else []
    design=np.column_stack([np.minimum(h,0),np.maximum(h,0),np.ones(len(h))])
    half=np.linalg.lstsq(design,q,rcond=None)[0][:2]
    # Same temporal signal for each field map. Scale both maps to the same norm.
    G=np.column_stack([unit(z),unit(other_z)])
    joint=np.linalg.lstsq(G,p,rcond=None)[0]
    wall=p.reshape(len(own),-1)
    wall=np.array([wall[:,u<0].mean(),wall[:,u>0].mean()])
    gate=dict(positive=beta>1e-12,zero_peak=abs(zero)>max(abs(v) for i,v in enumerate(lags) if i!=5)+1e-10,
        brightness=abs(bright)<.1*abs(rho[2]),swap=bool(ratios) and abs(np.mean(ratios))<.15,
        direction=rho[2]>5*max(abs(t) for t in rho[:2]),halves=min(half)>1e-12,
        map=joint[0]>joint[1]+1e-12,opposed=wall[0]<-1e-12 and wall[1]>1e-12)
    gate={k:bool(v) for k,v in gate.items()}
    return dict(gates=gate,passed=all(gate.values()),beta=beta,projection_xyz=rho,brightness=bright,
        lag_ms=LAGS.tolist(),lags=lags,peak=int(LAGS[np.argmax(np.abs(lags))]) if beta else None,
        halves=half.tolist(),half_ratio=float(half[0]/half[1]) if abs(half[1])>1e-14 else None,
        map_joint=joint.tolist(),walls=wall.tolist(),swaps=swaps,swap_ratios=ratios,
        swap_mean=float(np.mean(ratios)) if ratios else None,
        swap_abs_mean=float(np.mean(abs(np.array(ratios)))) if ratios else None)
def simulate(i=0,size=1.,offset=0.,tilt=0.,asym=0.,flat=False,lag=0,gain=1.,map_shift=0,
             recurrent=0.,drive=None):
    field,velocity,u,v=geometry(size,offset,tilt,asym,flat)
    x=wave() if drive is None else drive
    stable=np.broadcast_to(np.sin(np.arange(4*FS)*2*np.pi/FS),x.shape)
    x=(1-recurrent)*x+recurrent*stable
    x=x-x.mean()
    # Imposed common timing, no neuronal field added. Small-motion, constant velocity during encoding.
    a=np.roll(x.ravel(),lag)
    phi=GAMMA*M1*gain*VEL*a[:,None,None]*velocity[None]
    w=np.roll(WEIGHTS,i)[None,:,None]
    mixed=(1-w)+w*np.exp(1j*phi)
    phase=np.angle(mixed);mag=abs(mixed)-1
    primary=calibration((i+map_shift)%8)
    avg=np.mean([calibration(k) for k in range(8) if k!=(i+map_shift)%8],axis=0)
    out=analyze(x,phase.copy(),mag.copy(),field,primary,avg,u)
    return dict(**out,abs_phase_max_rad=float(abs(phase).max()),abs_mag_max=float(abs(mag).max()),
       max_speed_m_s=float(np.max(abs(velocity))*VEL*abs(gain)*np.max(abs(a))))
CASES=dict(main={},off={"gain":0},reverse={"gain":-1},quarter_turn={"tilt":np.pi/2},
   delay={"lag":4},repeat={"recurrent":1},partial={"recurrent":.5},swap_map={"map_shift":1},
   wide={"size":2.},narrow={"size":.5},shifted={"offset":.5},asymmetric={"asym":.5},
   rigid={"flat":True},oblique={"tilt":np.pi/6},both={"tilt":np.pi/6,"offset":.5,"asym":.5})
if __name__=="__main__":
    start=stamp()
    out={k:simulate(**case) for k,case in CASES.items()}
    maps=[simulate(i) for i in range(8)]
    for k,q in out.items():print(k,q["passed"],[n for n,v in q["gates"].items() if not v],q["peak"],q["swap_mean"])
    table("challenges",[dict(mode=k,**v["gates"],conjunction=v["passed"],peak=v["peak"],swap_mean=v["swap_mean"],
        swap_abs_mean=v["swap_abs_mean"],rx=v["projection_xyz"][0],ry=v["projection_xyz"][1],rz=v["projection_xyz"][2],
        brightness_projection=v["brightness"]) for k,v in out.items()])
    save("model",dict(start=start,end=stamp(),code=sha(__file__),parameters=CASES,
        constants=dict(gamma=GAMMA,TE=TE,M1=M1,velocity=VEL,radius=R,fs=FS,blocks=N,loading=WEIGHTS.tolist()),
        results=out,layouts=maps))
