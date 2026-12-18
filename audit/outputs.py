"""Report directly from receipts. No random data or fitting."""
from identity import *
import csv,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
def read(s):return json.loads((OUT/(s+".json")).read_text())
def packets(k):
    if k in "ABCD":return read("sensors")[k],read("predict")[k]
    return read("held_sensors_"+k),read("held_prediction_"+k)
def emit():
    logs=[]
    first=[]
    for k in "ABCDEF":
        u,p=packets(k)
        v=u["variants"]
        clock=u["clock"]
        m=p["models"]
        c=read("robust")[k]
        with np.load(DATA/f"{k}.npz") as f:d=dict(f)
        with np.load(DATA/f"{k}_sensors.npz") as f:eeg=f["eeg"]
        i=int(np.flatnonzero(d["lab"]>0)[0])
        for j,z in enumerate(range(12,38)):
            rank=(z//2)+(25 if z%2==0 else 0)
            first.append(dict(run=k,volume_index=i,stage="N"+str(d["lab"][i]),slice_index=z,
                nominal_rank=rank,trigger_EEG_index=int(d["r"][i]),nominal_echo_ms=rank*60+36,
                filtered_frontal_volume_uV=d["x"][d["r"][i]+9],filtered_frontal_slice_uV=eeg[i,j],
                phase_contrast_rad=d["roi"][i,j,0]))
        logs.append(dict(run=k,part="initial" if k in "ABCD" else "held",volumes=len(d["lab"]),
            n2=int(sum(d["lab"]==2)),n3=int(sum(d["lab"]==3)),max_clock_residual_ms=clock["late_max_ms"],
            opposite_sign_samples=v["volume_only"]["opposite_sign"],total_samples=v["volume_only"]["samples"],
            original_r=v["C9_rounded"]["phase_r"],echo_r=v["echo"]["phase_r"],volume_r=v["volume_only"]["phase_r"],
            circular_echo_r=c["circular_echo"],circular_volume_r=c["circular_volume"],
            adjacent_pairs=p["adjacent_pairs"],phys_skill=m["phys"]["skill"][0],
            best_wrong_skill=max(o["skill"][0] for name,o in m.items() if name.startswith("shift_")),
            eeg_added=p["adding_eeg"][0],circular_skill=c["shift_skill"]["0"][0],
            voxel_increment_skill=c["shift_skill"]["0"][1],near_wrap_fraction=c["near_wrap_NREM"]))
    for name,rows in [("measurements",logs),("first_volume",first)]:
        with (OUT/(name+".csv")).open("w",newline="",encoding="utf8") as f:
            wr=csv.DictWriter(f,fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    return logs
def plot():
    plt.rcParams.update({"font.size":10.5,"axes.spines.top":False,"axes.spines.right":False,
      "text.color":"#152e41","axes.edgecolor":"#a0aab2","xtick.color":"#2c4354","ytick.color":"#2c4354"})
    fig,axs=plt.subplots(2,3,figsize=(12,6.7),sharex=True,sharey="row")
    fig.subplots_adjust(left=.089,right=.974,top=.745,bottom=.207,wspace=.16,hspace=.24)
    fig.text(.035,.913,"Cùng dữ liệu MRI, đổi cách ghi góc pha",size=21,weight="bold")
    fig.text(.035,.846,"Mỗi chấm dùng đúng các lần quét cũ. Chỉ vị trí bắt đầu của khoảng 360° thay đổi.",size=12)
    for j,k in enumerate("DEF"):
        u=read("branch_"+k)
        axs[0,j].set_title("Lượt "+k,weight="bold",pad=9)
        for row,(key,ref) in enumerate([("arithmetic_phase_r","circular_r"),("arithmetic_prediction_skill","circular_skill")]):
            ax=axs[row,j]
            ax.axhline(0,color="#a6aeb6",lw=1)
            ax.grid(axis="y",alpha=.18)
            ax.plot(u["cut_deg"],u[key],color="#135c86",lw=1.75,marker="o",ms=5,label="Trung bình cộng của góc")
            ax.axhline(u[ref],ls="--",color="#bc5525",lw=1.9,label="Trung bình trên đường tròn")
            ax.set_xticks([-180,-90,0,90,135],["−180°","−90°","0°","90°","135°"])
            ax.set_ylim(*((-.063,.046) if row==0 else (-.085,.335)))
    axs[0,0].set_ylabel("Tương quan EEG–pha")
    axs[1,0].set_ylabel("Điểm dự đoán từ\\nmạch và hô hấp")
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.066),ncol=2,frameon=False)
    fig.text(.035,.034,"OpenNeuro ds005127  •  Phân tích thăm dò sau kiểm tra. Điểm âm nghĩa là sai số cao hơn khi dùng trung bình tập huấn luyện.",fontsize=10)
    fig.savefig(OUT/"phase_coordinates.png",dpi=140)
if __name__=="__main__":
    emit()
    plot()
