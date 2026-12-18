"""Render the exploratory and transfer outcomes without significance decoration."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R=Path("results")
def read(s):return json.loads((R/(s+".json")).read_text())
ks="ABCD"
p=[read("pilot_"+k) for k in ks]
c=read("circular")
t=read("transfer")["runs"]
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,
    "text.color":"#1b2937","axes.labelcolor":"#263645","axes.edgecolor":"#96a3ad",
    "xtick.color":"#344554","ytick.color":"#344554"})
fig,axs=plt.subplots(1,2,figsize=(12.2,5.7))
fig.subplots_adjust(top=.71,bottom=.25,left=.085,right=.97,wspace=.28)
fig.text(.03,.91,"Sleep EEG and MRI phase",weight="bold",fontsize=21)
fig.text(.03,.838,"Four acquisitions from one scanner   /   A, B exploratory   •   C, D held out for the timing test",fontsize=12)
for ax in axs:
    ax.axhline(0,color="#adb5bd",lw=1)
    ax.grid(axis="y",alpha=.22)
ax=axs[0]
ax.set_title("01   Association at nominal timing",loc="left",weight="bold",pad=13)
ax.axvline(1.5,color="#adb5bd",ls=":",lw=1)
x=np.arange(4)
ax.set_xticks(x,[f"{k}\n{p[i]['n']} volumes" for i,k in enumerate(ks)],fontsize=9)
for j,(label,col,color) in enumerate([("Phase","phase","#175182"),("Magnitude","magnitude","#9f6430"),("Circular phase",None,"#12836b")]):
    vals=[u["statistics"][col]["r"] if col else c[k]["circular"]["r"] for k,u in zip(ks,p)]
    ax.scatter(x+(j-1)*.18,vals,s=59,label=label,c=color,marker=["o","s","D"][j],zorder=5)
ax.set_xlim(-.5,3.5)
ax.set_ylim(-.06,.03)
ax.set_ylabel("Mean within-slice correlation")
ax.legend(loc="upper center",bbox_to_anchor=(.5,-.24),ncol=3,fontsize=9,frameon=False)
ax=axs[1]
ax.set_title("02   Sensitivity to EEG timing",loc="left",weight="bold",pad=13)
ax.axvspan(100,250,color="#e4edf2")
ax.axvline(0,color="#adb5bd",ls=":",lw=1)
lags=[-.5,-.25,-.1,0,.1,.25,.5]
for k,u,clr in zip(ks,p,["#5498c4","#175182","#a76832","#912f41"]):
    vals=[u["timing"]["code5_"+str(lag)][0] for lag in lags]
    ax.plot(np.array(lags)*1000,vals,"o-" if k in "AB" else "s--",label=k,color=clr,ms=4)
ax.set_xlabel("EEG offset from estimated timing (ms)")
ax.set_ylabel("Phase correlation")
ax.set_xticks([-500,-250,0,100,250,500])
ax.legend(loc="upper center",bbox_to_anchor=(.5,-.24),ncol=4,frameon=False,fontsize=9)
fig.text(.03,.037,"OpenNeuro ds005127 v2.0.3   /   The shaded offsets define the transfer test. Neither held-out run met its threshold.",fontsize=10)
fig.savefig(R/"pilot.png",dpi=165)
