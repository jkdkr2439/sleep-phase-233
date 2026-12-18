"""Export aggregate and pseudonym-only figures, never MRI images."""
from judge5 import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
def draw():
    v=read("verdict")["results"]
    ink="#132d40";green="#006958";orange="#aa4929";gray="#4e6577"
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink,"font.size":10})
    fig,(a,b)=plt.subplots(1,2,figsize=(13,6.6),width_ratios=(1,1.12))
    fig.subplots_adjust(left=.07,right=.97,bottom=.237,top=.685,wspace=.65)
    fig.text(.045,.906,"Phép B có chuyển được sang người mới?",size=21,weight="bold")
    n=sum(read("mom_"+k)["pairs"] for k in runs)
    fig.text(.045,.842,f"{len(persons)} người mới   /   2 đêm   /   {n:,} cặp ảnh liên tiếp   /   Mỗi người có trọng số như nhau".replace(",","."),size=11,color=gray)
    for ax,title in [(a,"Hệ số riêng học ở đêm nguồn"),(b,"Trung bình nhóm và các đối chứng")]:
        ax.set_axisbelow(True);ax.grid(axis="x",color="#dce6ea",lw=.75)
        ax.spines[:].set_visible(False);ax.axvline(0,color="#95aab6",lw=1)
        ax.tick_params(length=0,pad=8,labelcolor=gray)
        ax.set_title(title,loc="left",pad=17,fontsize=12.5,weight="bold")
        ax.set_xlabel("Mức giảm sai số bình phương (%)",labelpad=10,color=gray)
        ax.xaxis.set_major_locator(MaxNLocator(6))
    a.set_yticks(range(len(persons)),list(persons));a.set_ylim(len(persons)-.5,-.5)
    conditions=[("B","own"),("fixed","own"),("gain_swap","wrong"),("map_swap","wrong"),("B","wrong"),("shift","own")]
    b.set_yticks(range(6),["Đúng người","Hệ số nhóm cũ¹","Đổi hệ số","Đổi bản đồ","Đổi cả hai","Lệch 10 dòng"])
    b.set_ylim(5.5,-.5);b.axhline(1.5,color="#b8c9d3",lw=.8)
    for i,(prefix,c,label) in enumerate([("1to2_",green,"Đêm 1 → 2"),("2to1_",orange,"Đêm 2 → 1")]):
        own=np.diag(v[prefix+"B"]["matrix"])*100
        vals=[v[prefix+name][key]*100 for name,key in conditions]
        for ax,X in [(a,own),(b,vals)]:
            Y=np.arange(len(X))+.125*(2*i-1)
            ax.hlines(Y,0,X,color=c,lw=1.8,alpha=.7)
            ax.scatter(X,Y,color=c,s=34,marker="o" if i==0 else "s",zorder=4)
            for x,y in zip(X,Y):
                ax.annotate(f"{x:.1f}".replace(".",","),(x,y),xytext=(6 if x>=0 else -6,0),textcoords="offset points",
                            ha="left" if x>=0 else "right",va="center",size=9,color=c)
            ax.margins(x=.16)
        fig.text(.046+i*.14,.779,("●   " if not i else "■   ")+label,color=c,size=10,weight="bold")
    fig.text(.044,.108,"¹ Một hệ số lấy từ sáu người cấp 4, vẫn dùng bản đồ đúng người. Mỗi lần đổi lấy trung bình năm người còn lại.",size=10,color=gray)
    fig.text(.044,.058,"Nền dự báo là không đổi pha. Có dùng độ sáng đồng thời. Các lượt chụp đều thuộc cùng một nghiên cứu.",size=10,color=gray)
    fig.savefig(P/"transfer.png",dpi=135);plt.close(fig)
def seal():
    def digest(f):
        b=f.read_bytes()
        return hashlib.sha256(b if f.suffix==".png" else b.replace(b"\r\n",b"\n")).hexdigest()
    files=sorted(f for f in P.iterdir() if f.suffix in (".json",".png",".csv"))
    (P/"SHA256SUMS").write_bytes("".join(digest(f)+"  "+f.name+"\n" for f in files).encode())
if __name__=="__main__":draw();seal()
