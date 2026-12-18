"""Chart from saved observations only. Fixed axes within each panel."""
from synthesis import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
def render():
    with (P/"results.csv").open() as f:r=list(csv.DictReader(f))
    data=get("common")
    navy="#183f61";gray="#516678";teal="#007b75";rust="#ae4629"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":"#172f42"})
    fig,(ax,b)=plt.subplots(1,2,figsize=(12,6))
    fig.subplots_adjust(left=.06,right=.965,bottom=.25,top=.68,wspace=.23)
    fig.text(.041,.9,"Dự báo được tín hiệu nào trên sáu lượt ngủ?",fontsize=20,weight="bold")
    fig.text(.041,.83,"#233    /    Cấp 3     •     Mức giảm sai số bình phương so với dự báo trung bình (%)",fontsize=12,color=gray)
    y=np.arange(6)
    for a,title in [(ax,"1    Chênh lệch pha vùng trước"),(b,"2    Chi tiết sau khi trừ mặt phẳng pha")]:
        a.set_title(title,loc="left",pad=35,weight="bold",fontsize=13)
        a.set_ylim(5.55,-.55);a.set_yticks(y,list(K))
        a.tick_params(length=0,pad=7,labelcolor=gray)
        a.grid(axis="x",color="#dde4e9",lw=.8);a.set_axisbelow(True);a.spines[:].set_visible(False)
        a.axvline(0,lw=1,color=gray)
    for i,(key,title,color) in enumerate([("physical","Vật lý",rust),("disjoint","Hiệu chỉnh từng người¹",navy),("other_people","Học từ 5 người",teal)]):
        ax.barh(y+(i-1)*.227,[float(q[key])*100 for q in r],height=.184,color=color)
        ax.text([.0,.203,.674][i],1.06,"■ "+title,color=color,transform=ax.transAxes,fontsize=9)
    ax.set_xlim(-51,101);ax.set_xticks([-50,-25,0,25,50,75,100])
    for i,(name,title,color) in enumerate([("0_tissue_skill","Đúng lượt",navy),("0_tissue_skill","Trung bình 5 lượt khác",rust),("0_uniform_skill","Bỏ T1/T2",teal)]):
        m=np.array(data[name]["matrix"])
        score=np.diag(m) if i!=1 else (m.sum(1)-np.diag(m))/5
        b.barh(y+(i-1)*.227,100*score,height=.184,color=color)
        b.text([.0,.25,.738][i],1.06,"■ "+title,color=color,transform=b.transAxes,fontsize=9)
    b.set_xlim(-12,36);b.set_xticks([-10,0,10,20,30])
    fig.text(.041,.124,"¹ Dùng độ sáng ở nhóm voxel khác để dự báo pha. Mỗi phép thử có mốc trung bình riêng. Giá trị âm là dự báo kém hơn mốc.",fontsize=9,color=gray)
    fig.text(.041,.071,"Hình 2 dùng 8 ảnh đầu để dự báo, 8 ảnh tiếp làm mốc đo và một hệ số học từ các khối thời gian huấn luyện.",fontsize=9,color=gray)
    fig.savefig(P/"overview.png",dpi=150);plt.close(fig)
def seal():
    files=sorted([f for f in P.iterdir() if f.suffix in (".json",".png",".csv")])
    def digest(f):
        d=f.read_bytes()
        return hashlib.sha256(d if f.suffix==".png" else d.replace(b"\r\n",b"\n")).hexdigest()
    (P/"SHA256SUMS").write_bytes("".join(f"{digest(f)}  {f.name}\n" for f in files).encode())
if __name__=="__main__":render();seal()
