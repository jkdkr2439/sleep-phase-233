"""Generate a compact human-readable index without copying donor arrays."""
from measure import OUT2,read,np
import csv,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def build():
    with (OUT2/"comparison.csv").open("w",encoding="utf8",newline="") as f:
        out=csv.writer(f,lineterminator="\n")
        for k in "ABCDEF":
            s=read(f"swap_{k}.json")
            if s['failed']:s=read(f"swap_{k}_1.json")
            if k=="A":
                out.writerow(["run","round"]+["level_"+a for a in s["level_columns"]]+
                    ["change_"+a for a in s["change_columns"]]+["level_cut_delta","change_cut_delta","winding_delta"]+
                    [v+"_"+q for v in ("pulse","breathing") for q in ("median","p95","max")]+["eeg_corr"])
            for r in s['rows']:
                out.writerow([k,r["round"]]+r["level"]+r["change"]+
                    [r["level_cut_delta"],r["change_cut_delta"],r["winding_delta"]]+
                    r.get("pulse",[""]*3)+r.get("breathing",[""]*3)+[r.get("eeg_corr","")])
    e=read("run_E.json")
    d=read("swap_E.json")
    shifts=np.arange(-15,16)
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),gridspec_kw={'width_ratios':[1.3,1]})
    ink="#19324a"
    colors=["#bc482b","#006b70"]
    fig.subplots_adjust(left=.08,right=.97,wspace=.21,top=.71,bottom=.25)
    fig.text(.04,.91,"Cùng dữ liệu MRI, hai cách tính biến thiên pha",color=ink,weight="bold",size=18)
    fig.text(.04,.84,"Lượt E   /   326 cặp ảnh liên tiếp   /   Hệ số tính bằng mrad trên một đơn vị dự đoán quy ước",size=10,color=ink)
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,labelcolor=ink,pad=6)
        ax.grid(axis="y",color="#e2e8ec",lw=.8)
        ax.axhline(0,c=ink,lw=.8)
    for j,field in enumerate(["angle_then_difference","ratio_then_angle"]):
        y=np.array(e[field]["grid"])[shifts]*1000
        axes[0].plot(shifts,y,color=colors[j],lw=2)
        axes[0].scatter([-1,0],y[14:16],color=colors[j],s=32,zorder=4,edgecolor="white",lw=.7)
        axes[1].scatter(np.arange(6),[r["change"][j*3]*1000 for r in d['rows']],s=46,c=colors[j],zorder=3)
    axes[0].set_title("A    Dịch điểm cắt trên vòng tròn",loc="left",fontsize=11,color=ink,pad=13)
    axes[1].set_title("B    Giữ mốc chuẩn, đổi EEG",loc="left",fontsize=11,color=ink,pad=13)
    axes[0].set_xticks([-15,-10,-5,0,5,10,15],["−15°","−10°","−5°","0°","+5°","+10°","+15°"])
    axes[1].set_xticks(range(6),["Gốc","1","2","3","4","5"])
    axes[1].set_xlim(-.45,5.45)
    axes[1].set_ylim(-2.2,12.5)
    axes[0].set_ylim(-7.6,7.6)
    axes[1].axvline(.5,c="#a2acb5",ls=":",lw=1.1)
    fig.text(.04,.111,"●   Trừ hai góc đã ghi",color=colors[0],weight="bold")
    fig.text(.31,.111,"●   Lấy góc của tích phức với liên hợp ảnh trước",color=colors[1],weight="bold")
    fig.text(.04,.046,"Năm lần ghép theo nhịp mạch và hô hấp chỉ là kiểm tra độ nhạy trên cùng một người. Hai trục đứng khác thang.",color=ink,size=9)
    fig.savefig(OUT2/"E.png",dpi=155)
    plt.close(fig)
if __name__=="__main__":build()
