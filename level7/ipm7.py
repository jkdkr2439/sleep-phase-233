"""Run a second solver on the same joint LP. Save rows as completed."""
import joint7 as j
from flow7 import *
def interior(A,cap,cost):
    lim=np.r_[cap,np.full(A.shape[1]-len(cap),np.inf)]
    r=linprog(cost,A_eq=A,b_eq=np.zeros(A.shape[0]),bounds=np.c_[-lim,lim],method="highs-ipm",
        options=dict(time_limit=80,primal_feasibility_tolerance=1e-8,dual_feasibility_tolerance=1e-8))
    require(r.success,r.message)
    return r
def run():
    start=stamp();refs=bank();rows=[];j.faster=interior
    for scale in (1.,.95):
        for k in K:
            d=bind(k,refs)
            require(d.pin==read("shape")["inputs"][K.index(k)],"binding")
            row=j.joint(d,scale);rows.append(row)
            print(k,scale,row["needed"],row["maximum"],row["feasible"],row["seconds"],flush=True)
            table("joint_shape",rows)
    save("joint_shape",dict(start=start,end=stamp(),code=digest(__file__),engine=digest(j.__file__),parent=digest(P/"flow.json"),rows=rows))
if __name__=="__main__":run()
