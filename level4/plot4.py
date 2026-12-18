"""Participant profiles and controls, in percent of each target's own baseline."""
from chart4 import *
def plot():
    data=read4('increments')['results']
    teal="#006960";red="#ab4729";ink="#142e42";gray="#516577"
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink,"font.size":10})
    fig,(a,b)=plt.subplots(1,2,figsize=(13,6.5),width_ratios=(1,1.1))
    fig.subplots_adjust(left=.075,right=.97,bottom=.245,top=.685,wspace=.63)
    fig.text(.045,.91,"Cùng hai ảnh, khác cách đo biến thiên pha",fontsize=21,weight="bold")
    fig.text(.045,.844,"6 người   /   2 đêm   /   3.766 cặp ảnh liên tiếp trong N2 và N3   /   Hệ số được giữ nguyên từ đêm nguồn",fontsize=11,color=gray)
    for ax,title in [(a,"Sin của chênh lệch góc, theo từng người"),(b,"Điểm trung bình của sáu người")]:
        ax.set_axisbelow(True);ax.grid(axis="x",color="#dde5eb",lw=.75)
        ax.spines[:].set_visible(False);ax.axvline(0,color="#a2b3c0")
        ax.tick_params(length=0,pad=8,labelcolor=gray)
        ax.set_title(title,loc="left",pad=16,fontsize=12.5,weight="bold")
        ax.set_xlabel("Mức giảm sai số bình phương (%)",labelpad=10,color=gray)
    a.set_yticks(range(6),list(K));a.set_ylim(5.5,-.5);a.set_xlim(-3,37)
    b.set_yticks(range(6),["Hiệu hai giá trị sin","Sin của hiệu góc","Góc chính","Đổi bản đồ¹","Đổi hệ số²","Lệch 10 dòng"])
    b.set_ylim(5.5,-.5);b.set_xlim(-21,19)
    b.axhline(2.5,color="#b8c9d3",lw=.8)
    for idx,(prefix,c,label) in enumerate([("0from1_",teal,"Đêm 1 → 2"),("1from0_",red,"Đêm 2 → 1")]):
        dy=.125*(2*idx-1)
        own=np.diag(data[prefix+"sin_delta_source"]["matrix"])*100
        vals=[data[prefix+n][measure]*100 for n,measure in [
            ("delta_sin_source","own"),("sin_delta_source","own"),("principal_source","own"),
            ("sin_delta_shape_only","wrong"),("sin_delta_gain_only","wrong"),("sin_delta_shift","own")]]
        for ax,X in [(a,own),(b,vals)]:
            Y=np.arange(len(X))+dy
            ax.hlines(Y,0,X,color=c,lw=2,alpha=.63)
            ax.scatter(X,Y,color=c,s=36,marker="o" if idx==0 else "s",zorder=4)
            for x,y in zip(X,Y):
                ax.text(x+(0.85 if x>=0 else -.85),y,f"{x:.1f}".replace(".",","),ha="left" if x>=0 else "right",va="center",size=8.8,color=c)
        fig.text(.046+idx*.14,.779,("●   " if not idx else "■   ")+label,color=c,size=10,weight="bold")
    fig.text(.044,.108,"¹ Giữ hệ số đúng người.    ² Giữ bản đồ đúng người.    Mỗi lần đổi lấy trung bình cả năm người còn lại.",size=10,color=gray)
    fig.text(.044,.056,"Thăm dò sau phân tích chính. Mỗi đại lượng có mức nền riêng. Chưa tách được nguồn sinh học khỏi điều kiện thu ảnh.",size=10,color=gray)
    fig.savefig(P/"increments.png",dpi=145);plt.close(fig)
if __name__=="__main__":plot();seal()
