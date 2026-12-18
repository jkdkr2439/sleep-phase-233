"""Solve the same C106 objective through its dual. Recover primal fluxes from marginals."""
from flow7 import *
from scipy.sparse import hstack,vstack,csr_matrix
from scipy.sparse import eye
def faster(A,cap,cost):
    m=len(cap)
    T=A[:,:m].T
    F=A[:,m:].T
    I=eye(m)
    U=vstack([hstack([T,-I]),hstack([-T,-I])],format="csc")
    W=hstack([F,csr_matrix((F.shape[0],m))],format="csc")
    c=np.r_[np.zeros(A.shape[0]),cap]
    res=linprog(c,A_ub=U,b_ub=np.zeros(U.shape[0]),A_eq=W,b_eq=cost[m:],
        bounds=(None,None),method="highs-ds",options=dict(time_limit=75,
        primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
    require(res.success,res.message)
    a,b=np.split(res.ineqlin.marginals,2)
    x=np.r_[b-a,-res.eqlin.marginals]
    p=res.x[:A.shape[0]]
    require(abs(x[-1]-res.fun)<1e-7 and abs(A@x).max()<1e-7,"recover primal")
    return SimpleNamespace(x=x,eqlin=SimpleNamespace(marginals=p))
