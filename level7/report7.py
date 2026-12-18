"""Bound sensitivity, summarize and render the conditional human-data results."""
from bind7 import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
def stress(row,moment=1.,eps=0.,tol=0.):
    # Convert a continuous peak speed tolerance to a sampled-pattern tolerance.
    error=eps*1.3/row["peak_ratio"]+tol*row["required_sampled"]/moment
    return max(0.,row["strain_min_percent"]/moment-100*2*error*row["half_span_s"]/2.4)
def results():
    rows=[]
    for r in read("strain")["rows"]:
        k=r["person"];a,b=[v for v in read("joint_shape")["rows"] if v["person"]==k]
        require(a["scale"]==1 and b["scale"]==.95,"joint order")
        rows.append(dict(person=k,continuous_ratio=r["peak_ratio"],m1_min_ratio=a["needed"]*r["peak_ratio"]/a["maximum"],
          m1_min_ratio_95=b["needed"]*r["peak_ratio"]/b["maximum"],fluid_only_mm_s=r["fluid_only_continuous_scalar"],
          axial_percent=stress(r),moment99=stress(r,.99),moment101=stress(r,1.01),tol01=stress(r,tol=.01),
          contamination001=stress(r,eps=.001),contamination01=stress(r,eps=.01),threshold_m1_ratio=stress(r)/.3))
    return rows
def draw(rows):
    dark="#172d40";gray="#455d70";teal="#00796b";red="#a34623"
    fig,axs=plt.subplots(1,3,figsize=(13,5.8),gridspec_kw={"width_ratios":[1.18,1,1.06]})
    fig.subplots_adjust(left=.051,right=.972,top=.685,bottom=.268,wspace=.29)
    fig.text(.034,.898,"Khớp một hệ số dễ hơn khớp cả bản đồ",size=21,weight="bold",color=dark)
    fig.text(.035,.824,"Sáu người đã khảo sát  /  Mẫu trường giả định  /  Cùng nhịp với EEG  /  Moment gradient giả định",size=12,color=gray)
    y=np.arange(6)
    for ax,title in zip(axs,["A   Sai số bản đồ tối thiểu","B   Vận tốc dịch cần thiết","C   Biến dạng dọc tối thiểu¹"]):
        ax.set_title(title,fontsize=12,color=dark,weight="bold",loc="left",pad=20)
        ax.set(yticks=y,yticklabels=list("ABCDEF"),ylim=(5.6,-.6))
        ax.grid(axis="x",color="#dbe3e6");ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6,labelcolor=gray)
    a,b,c=axs
    shape=read("shape")["rows"]
    for k,col,tag in [("positive",dark,"Vùng gốc"),("dilate2",teal,"Mở thêm 2 lớp")]:
        x=[100*r["floor"] for r in shape if r["mode"]==k]
        a.barh(y,x,height=.42,color=col,label=tag,zorder=2)
    a.set(xlim=(0,100),xticks=[0,25,50,75,100],xticklabels=["0","25","50","75","100%"])
    a.legend(loc="upper center",bbox_to_anchor=(.5,-.10),frameon=False,fontsize=9,ncol=2,columnspacing=1.1)
    for ax,key,lim,ticks,ref,unit in [(b,"fluid_only_mm_s",5.5,[0,1,2,3,4,5],1.,"mm/s"),(c,"axial_percent",.39,[0,.1,.2,.3],.3,"%")]:
        v=[row[key] for row in rows]
        ax.set(xlim=(0,lim),xticks=ticks,xticklabels=[str(t).replace(".",",") for t in ticks])
        ax.axvline(ref,color=red,ls="--",lw=1.1)
        ax.hlines(y,0,v,color=teal,linewidth=2)
        ax.scatter(v,y,c=teal,s=40,zorder=3)
        for j,x in enumerate(v):
            ax.annotate(format(x,".3f" if ax==c else ".2f").replace(".",","),(x,j),xytext=(7,0),textcoords="offset points",va="center",color=dark,size=10)
        ax.set_xlabel("Mốc thử "+format(ref,"g").replace(".",",")+" "+unit,fontsize=10,color=red,labelpad=6)
    fig.text(.035,.09,"A và B chỉ xét dịch. B dùng hệ số pha đo được và cận tuyến tính. C xét cả mô lẫn dịch khi ép khớp mẫu trường.",color=dark,size=10.5)
    fig.text(.035,.035,"¹ Cận dưới theo mô hình, chưa đo trên người. Đường đứt là kịch bản kiểm tra, chưa xác lập giới hạn sinh lý cá nhân.",color=gray,size=10)
    fig.savefig(P/"limits.png",dpi=130);plt.close(fig)
def seal():
    files=sorted(f for f in P.iterdir() if f.suffix in (".json",".png",".csv"))
    (P/"SHA256SUMS").write_bytes("".join((sha(f) if f.suffix==".png" else digest(f))+"  "+f.name+"\n" for f in files).encode())
if __name__=="__main__":
    rows=results();table("limits",rows);draw(rows);seal()
