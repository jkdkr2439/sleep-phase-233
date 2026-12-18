"""Plot results only. Normalize text newlines for the portable evidence manifest."""
from model6 import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
def draw():
    b=read("boundary")["rows"];r=read("return")["rows"]
    dark="#162c3e";teal="#09716a";gold="#a24929";muted="#506476"
    fig,(left,right)=plt.subplots(1,2,figsize=(12,6),gridspec_kw=dict(width_ratios=[1.28,1]))
    fig.subplots_adjust(left=.074,right=.96,bottom=.26,top=.68,wspace=.23)
    fig.text(.045,.903,"Dòng hồi ngoài vùng quan sát có thể thay đổi kết luận",size=21,color=dark,weight="bold")
    fig.text(.046,.835,"Mẫu trường giả định trên sáu lưới thực  •  30.234 ô được giữ lại  •  A–F là sáu người đã dùng ở cấp 4",size=12,color=muted)
    for ax in (left,right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,labelcolor=muted,pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dde4e9",lw=.8)
    for ax,txt in [(left,"A    Sai số nhỏ nhất sau khi lọc"),(right,"B    Đỉnh vận tốc dọc ngoài vùng / trong vùng")]:
        ax.set_title(txt,fontsize=12,fontweight="bold",color=dark,pad=24,loc="left")
    def group(key,mode):
        return np.array([row[key] for row in b if row["mode"]==mode])
    x=np.arange(6)
    for vals,off,col,tag in [(group("target_rel","fixed")*100,-.19,teal,"Hai khoang, khớp trực tiếp"),
                              (group("seen_rel","four")*100,.19,gold,"Bốn khoang, sau lọc")]:
        left.bar(x+off,vals,.34,color=col,label=tag,zorder=3)
    left.scatter(x,group("seen_rel","fixed")*100,s=38,color=dark,label="Hai khoang, sau lọc",zorder=5)
    left.set(ylim=(-5,105),yticks=[0,25,50,75,100],yticklabels=["0%","25%","50%","75%","100%"])
    left.set_title("A    Sai số tương đối khi cấm dòng hồi",fontsize=12,fontweight="bold",color=dark,pad=24,loc="left")
    for key,c,label in [("one",gold,"Một ô hồi"),("all",teal,"Mọi ô trống")]:
        y=[v["unseen_peak_ratio"] for v in r if v["returns"]==key]
        right.scatter(x,y,color=c,s=48,label=label,zorder=4)
    right.set_yscale("log")
    right.set(xlim=(-.45,5.45),ylim=(.22,58),yticks=[.3,1,3,10,30],yticklabels=["0,3×","1×","3×","10×","30×"])
    for ax,cols in [(left,2),(right,2)]:
        ax.set_xticks(x,list("ABCDEF"))
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.12),ncol=cols,frameon=False,fontsize=9.5,columnspacing=1.2)
    fig.text(.046,.06,"Bốn khoang có dòng hồi đều khớp mẫu. Chỉ một ô mỗi miền và mỗi lát đòi hỏi vận tốc đỉnh lớn hơn nhiều.",color=dark,size=11)
    fig.text(.046,.017,"Đây là kiểm tra hình học của mô hình. Các khoang và vận tốc đều được dựng, chưa đo dòng chảy trong não.",color=muted,size=10)
    fig.savefig(P/"boundary.png",dpi=150);plt.close(fig)
def digest(f):
    raw=f.read_bytes()
    return hashlib.sha256(raw if f.suffix==".png" else raw.replace(b"\r\n",b"\n")).hexdigest()
def seal():
    files=sorted(f for f in P.iterdir() if f.suffix in (".json",".png",".csv"))
    (P/"SHA256SUMS").write_bytes("".join(digest(f)+"  "+f.name+"\n" for f in files).encode())
if __name__=="__main__":draw();seal()
