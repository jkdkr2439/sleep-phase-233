"""Build the tables and chart from saved receipts only."""
from pathlib import Path
import csv,json,hashlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
P=Path(__file__).resolve().parent/"evidence"
def read(key):return json.loads((P/f"{key}.json").read_text())
def table(name,rows):
    with (P/(name+".csv")).open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(rows)
def main():
    rows=[];sw=[]
    g=read("geometry")["rows"];u=read("robust")["rows"]
    for k in "ABCDEF":
        s=read("score_"+k);p=read("pulse_"+k);z=s["signals"];b=u[k]["offset_only"]
        c=g[k]["slow"]
        a=c["adjusted"];v=a["swap_ratio"]
        rows.append(dict(run=k,volumes=s["samples"],adjacent=s["pairs"],spatial_skill=s["spatial"]["skill"],
             delta_skill=s["adjacent_change"]["skill"],beta_observed=z["front"]["beta"],
             beta_forecast=z["back_projection"]["beta"],beta_residual=z["residual"]["beta"],
             abs_peak_measured_ms=z["front"]["abs_peak_ms"],spatial_gate=int(s["strict_spatial_gate"]),
             initial_combined=b["combined"]["original"],offset_combined=b["combined"]["repaired"],
             offset_motion=b["volume_motion"]["repaired"],offset_pulse_resp=b["pulse_breath"]["repaired"],
             mechanical_skill=g[k]["sine_score"]["skill"],optimistic_in_sample=g[k]["optimistic_skill"],
             r_eeg=a["measured_eeg_r"],r_phase=g[k]["sine_score"]["correlation"],
             synthetic_peak_ms=a["peak_ms"],first_ratio=v[0],hits=sum(abs(q)<=.05 for q in v),schedules=len(v)))
        for i,q in enumerate(v):
            sw.append(dict(run=k,schedule=i+1,C38_raw=p["raw"]["swap_ratio"][i],
              C38_clean=p["adjusted"]["swap_ratio"][i],C40_clean=u[k]["slow"]["adjusted"]["swap_ratio"][i],
              C42_raw=c["raw"]["swap_ratio"][i],C42_clean=q,hit=int(abs(q)<=.05)))
    table("runs",rows);table("swaps",sw)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":"#192b3a","axes.labelcolor":"#192b3a"})
    fig,(ax,ay)=plt.subplots(1,2,figsize=(12,5.65))
    fig.subplots_adjust(left=.06,right=.972,bottom=.24,top=.69,wspace=.23)
    fig.text(.04,.91,"Một dấu hiệu giống nhau, hai phép thử khác nhau",weight="bold",size=20)
    fig.text(.04,.847,"#233     /     Sáu lượt ngủ đã xem trước     /     Mô hình chuyển động, không có trường thần kinh trực tiếp",color="#586777",size=11)
    navy="#173f64";rust="#b54d27";teal="#08736e"
    for a,title in [(ax,"1    Đổi mẫu EEG mô phỏng"),(ay,"2    Dự đoán pha MRI đo được")]:
        a.set_title(title,loc="left",size=13,pad=29,weight="bold")
        a.set_yticks(range(6),list("ABCDEF"));a.set_ylim(5.55,-.55)
        a.grid(axis="y",color="#e5eaf0",lw=.8);a.set_axisbelow(True)
        a.tick_params(length=0,pad=8,labelcolor="#465767")
        a.spines[:].set_visible(False);a.axvline(0,color="#8997a1",lw=1)
    ax.axvspan(-.05,.05,color="#e0f1ec",zorder=-1)
    for i,r in enumerate(rows):
        v=[q["C42_clean"] for q in sw if q["run"]==r["run"]]
        ax.plot([min(v),max(v)],[i,i],color=teal,lw=1)
        ax.scatter(v[1:],[i]*(len(v)-1),facecolors="white",edgecolors=teal,s=44,zorder=3)
        ax.scatter(v[0],i,c=navy,s=40,zorder=4)
        ax.text(.43,i,str(r["hits"])+"/"+str(len(v)),va="center",ha="right",size=10)
        ay.barh(i-.13,r["spatial_skill"],height=.22,color=navy)
        ay.barh(i+.13,r["mechanical_skill"],height=.22,color=rust)
    ax.set_xlim(-.21,.45);ax.set_xticks([-.2,-.1,0,.1,.2,.3,.4])
    ax.set_xlabel("Hệ số sau đổi / trước đổi",labelpad=9)
    ay.set_xlim(-.175,.5);ay.set_xticks([-.1,0,.1,.2,.3,.4,.5])
    ay.set_xlabel("Mức giảm sai số bình phương so với trung bình",labelpad=9)
    ax.text(0,1.04,"Chấm đặc là lần đầu. Vùng xanh từ −5% đến +5%.",transform=ax.transAxes,fontsize=9)
    ay.text(0,1.04,"■   Từ pha vùng sau",color=navy,transform=ay.transAxes,fontsize=9)
    ay.text(.46,1.04,"■   Từ mạch ngoại vi",color=rust,transform=ay.transAxes,fontsize=9)
    fig.text(.04,.058,"C42    •    Cột âm cho biết sai số tăng. Các lần đổi dùng chung dữ liệu. Hệ số ở đây tính theo phép đo riêng của nhóm.",fontsize=9,color="#586777")
    fig.savefig(P/"comparison.png",dpi=160);plt.close(fig)
    files=sorted(list(P.glob("*.json"))+list(P.glob("*.csv"))+list(P.glob("*.png")))
    (P/"SHA256SUMS").write_text("".join(hashlib.sha256(f.read_bytes() if f.suffix==".png" else f.read_bytes().replace(b"\r\n",b"\n")).hexdigest()+"  "+f.name+"\n" for f in files),encoding="utf8")
    for ver in ("C38_clean","C40_clean","C42_clean"):
        print(ver,sum(abs(x[ver])<=.05 for x in sw),len(sw))
if __name__=="__main__":main()
