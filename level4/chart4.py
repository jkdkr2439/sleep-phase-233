"""One figure, equal-person descriptive contrasts. No anatomical data in this export."""
from judge import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def draw():
    results=read4("matrices")["results"];static=read4("static")["results"]
    col=["#007871","#ab4929"]
    fig,(a,b)=plt.subplots(1,2,figsize=(12.7,6.15))
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":"#172e40"})
    fig.subplots_adjust(left=.165,right=.969,top=.70,bottom=.24,wspace=.62)
    fig.text(.042,.902,"Đổi đêm chụp, điều gì còn giữ được?",size=20,weight="bold",color="#152f49")
    fig.text(.042,.838,"Sáu người   /   Cùng một bộ dữ liệu MRI   /   Mỗi người có trọng số như nhau",size=11,color="#526b79")
    for ax,rows,labels,title,xlabel in [
        (a,[static[x+"_aligned_phase_full"] for x in ["0a0b","0a2b","0a1b","2a1b"]],
         ["Cùng lượt","Cùng đêm","Khác đêm","Khác đêm¹"],"1    Độ giống của bản đồ pha","Cosin giữa hai trường gradient"),
        (b,[results[x+"_aligned_level_"+z] for x,z in [("0from0","blocked"),("0from2","blocked"),("0from1","blocked"),("1from0","blocked"),("0from1","source"),("1from0","source")]],
         ["Cùng lượt²","Cùng đêm²","Đêm 1 → 2²","Đêm 2 → 1²","Đêm 1 → 2³","Đêm 2 → 1³"],"2    Dự báo biến thiên pha","Mức giảm sai số bình phương (%)")]:
        ax.set_title(title,loc="left",weight="bold",size=13,pad=37,color="#172e40")
        ax.text(0,1.065,"●  Đúng người",color=col[0],transform=ax.transAxes,fontsize=10)
        ax.text(.43,1.065,"○  Năm người khác",color=col[1],transform=ax.transAxes,fontsize=10)
        ax.set_yticks(range(len(labels)),labels);ax.set_ylim(len(rows)-.5,-.5)
        ax.tick_params(length=0,pad=8,labelcolor="#465867")
        ax.set_axisbelow(True);ax.grid(axis='x',color="#e1e7eb");ax.spines[:].set_visible(False)
        ax.axvline(0,color="#94a6b0",lw=1)
        for i,row in enumerate(rows):
            x,y=[row[t]*(100 if ax is b else 1) for t in ["own","wrong"]]
            ax.plot([x,y],[i,i],color="#9db3c2",lw=2,zorder=1)
            ax.scatter(y,i,facecolors="white",edgecolors=col[1],lw=1.8,s=86,zorder=2)
            ax.scatter(x,i,color=col[0],s=30,zorder=3)
        ax.margins(x=.12);ax.set_xlabel(xlabel,labelpad=9,color="#465867")
    b.axhline(3.5,color="#c6d2da",lw=1)
    fig.text(.042,.112,"¹ Dùng lượt đối chứng đêm 2.    ² Hiệu chỉnh trên các khối huấn luyện của lượt đích.    ³ Giữ nguyên hệ số học từ đêm nguồn.",fontsize=9.3,color="#475d6c")
    fig.text(.042,.060,"Điểm dự báo âm nghĩa là sai số cao hơn khi chỉ dùng mức trung bình. Độ giống của bản đồ không đo được nguồn sinh học.",fontsize=9.3,color="#475d6c")
    fig.savefig(P/"night.png",dpi=140);plt.close(fig)
def seal():
    def digest(f):
        b=f.read_bytes()
        return hashlib.sha256(b if f.suffix==".png" else b.replace(b"\r\n",b"\n")).hexdigest()
    files=sorted(f for f in P.iterdir() if f.suffix in (".json",".png",".csv"))
    (P/"SHA256SUMS").write_bytes("".join(digest(f)+"  "+f.name+"\n" for f in files).encode())
if __name__=="__main__":draw();seal()
