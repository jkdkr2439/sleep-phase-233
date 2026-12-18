"""Readable outputs from sealed metrics. Separate axes for unmatched scales."""
from split8 import *
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def make():
    v=read("verdict")
    r=v["rows"];g=v["group"]
    q=read("independent")["rows"];split=read("split")
    with (P/"summary.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["person","pairs","cells","mode","observed_beta","estimated_beta","residual_beta","skill_fraction","rank_zero_roll","squared_beta_error","flags"])
        for a,u in zip(r,q):
            for name,b in a["metrics"].items():
                w.writerow([a["person"],a["pairs"],a["cells"],name,a["beta"],b["beta"],a["beta"]-b["beta"],b["skill"],
                    u["ranks"].get(name,{}).get("rank",""),b["squared"]," ".join(a["flags"])])
    ink="#162636";grey="#516477";blue="#2356aa";teal="#007568";warm="#ab4d2c";grid="#d9e0e7"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.left":False,
         "axes.spines.right":False,"axes.spines.bottom":False,"text.color":ink,"xtick.color":grey,"ytick.color":ink})
    fig=plt.figure(figsize=(13.6,8.5),facecolor="white")
    def title(x,y,s,n=13,c=ink,weight="bold"):
        fig.text(x,y,s,fontsize=n,color=c,weight=weight)
    title(.06,.94,"CẤP 8     /     EEG VÀ PHA MRI                                             03 NGƯỜI     ·     550 CẶP KHUNG     ·     N2 / N3",11,teal)
    title(.06,.87,"Đoán đúng dấu, chưa đoán được khác biệt giữa người",23)
    title(.06,.824,"Dự đoán đã khóa trước khi mở pha. Hai bài kiểm tra dùng lượng thông tin khác nhau.",13,grey,"normal")
    def bars(x,key,colour,scale,n):
        ax=fig.add_axes([x,.554,.354,.158]);ax.set_axisbelow(True)
        ax.set_xlim(0,scale);ax.set_ylim(-.55,2.55);ax.set_yticks([2,1,0],list("NOP"))
        ax.tick_params(length=0,pad=9);ax.set_xticks([]);ax.axvline(0,color=grid)
        for a,y in zip(r,[2,1,0]):
            z=a["metrics"][key]["skill"]*100
            ax.barh(y,z,height=.46,color=colour)
            ax.text(z+scale*.026,y,f"{z:.{n}f}%".replace(".",","),va="center",fontsize=11)
    title(.06,.759,"A    Dự đoán từ EEG và giải phẫu",14,blue)
    title(.537,.759,"B    Tái dựng từ độ sáng MRI đồng thời",14,teal)
    bars(.088,"motion",blue,.0115,5);bars(.565,"transport",teal,51,2)
    title(.06,.503,"Mức giảm sai số bình phương so với đoán 0. Hai biểu đồ dùng thang riêng. Mỗi người có trọng số bằng nhau.",11,grey,"normal")
    title(.06,.425,"C    Hệ số liên hệ với EEG  ·  β × 10⁶",14)
    for j,(l,c) in enumerate([("Đo được",ink),("Dự đoán A",blue),("Tái dựng B",teal),("Tổng A + B",warm)]):
        title(.506+j*.112,.426,l,11,c)
    ax=fig.add_axes([.088,.175,.844,.203]);ax.set_xlim(0,450);ax.set_ylim(-.55,2.55)
    ax.set_yticks([2,1,0],list("NOP"));ax.set_xticks(np.arange(0,451,50));ax.tick_params(length=0,pad=8)
    ax.grid(axis="x",color=grid,lw=.7)
    for a,y in zip(split["rows"],[2,1,0]):
        ax.axhline(y,color=grid,zorder=0,lw=.7)
        for key,c,mk in [("beta",ink,"o"),("motion",blue,"s"),("transport",teal,"^"),("combined",warm,"D")]:
            ax.scatter(a[key]*1e6,y,s=100,marker=mk,color=c,edgecolors="white",lw=1,zorder=4)
    title(.06,.074,"A cho β × 10⁶ ≈ 133,19 ở cả ba người. B dùng độ sáng đồng thời. Chưa xác định nguồn sinh lý.",11,grey,"normal")
    title(.06,.032,"OpenNeuro ds005127  ·  2.0.3     /     C120 & C123  →  C124     /     O có cảnh báo căn chỉnh ảnh T1.",10,grey,"normal")
    fig.savefig(P/"heldout.png",dpi=145);plt.close(fig)
    files=sorted(f for f in P.iterdir() if f.suffix in (".csv",".json",".png"))
    (P/"SHA256SUMS").write_bytes("".join((sha4(f) if f.suffix==".png" else digest(f))+"  "+f.name+"\n" for f in files).encode())
if __name__=="__main__":make()
