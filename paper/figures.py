"""Create the nine English manuscript figures from the retained records."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
R=Path(__file__).resolve().parents[1]
OUT=R/'paper/figures'
OUT.mkdir(exist_ok=True)
def rows(f):
    with (R/f).open(encoding="utf8") as h:return list(csv.DictReader(h))
def data(f):return json.loads((R/f).read_text(encoding='utf8'))
ink='#101010';soft='#464646';teal='#535353';rust='#1a1a1a';line='#cccccc';pale='#ededed'
plt.rcParams.update({'pdf.fonttype':42,'mathtext.fontset':'stix'})
plt.rcParams.update({'font.size':13,'font.family':'STIXGeneral','axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.spines.bottom':False,'xtick.color':soft,'ytick.color':ink,'text.color':ink,'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True})
def canvas(h=2.7):
    fig=plt.figure(figsize=(8.6,h))
    ax=fig.add_axes([0,0,1,1]);ax.axis('off');ax.set(xlim=(0,860),ylim=(0,100*h))
    return ax
def txt(a,x,y,t,c=ink,s=11.6,b=False,align='center'):
    a.text(x,y,t,ha=align,va='center',color=c,size=s*1.15,weight='bold' if b else 'normal')
def arrow(a,x,y,X,Y,c=soft):
    a.annotate('',xy=(X,Y),xytext=(x,y),arrowprops={'arrowstyle':'-|>','lw':1.45,'color':c,'shrinkA':1,'shrinkB':1,'mutation_scale':13})
def rect(a,x,y,w,h,fc=pale,ec='none'):
    a.add_patch(Rectangle((x,y),w,h,facecolor=fc,edgecolor=ec,lw=1.1))
def save(name):
    (OUT/'vector').mkdir(exist_ok=True)
    plt.savefig(OUT/'vector'/(name+'.pdf'),metadata={'Author':'Kevin T.N','CreationDate':None,'ModDate':None})
    plt.savefig(OUT/(name+'.png'),dpi=280,facecolor='white',metadata={'Software':'Matplotlib'});plt.close()
def build():
    v=data('level8/evidence/verdict.json');r=v['rows'];g=v['group']
    fig=plt.figure(figsize=(8.6,2.38));ax=fig.add_axes([.055,.15,.93,.62])
    ax.set(xlim=(0,450),ylim=(-.45,2.45),yticks=[2,1,0],yticklabels=list('NOP'));ax.grid(axis='x',color=line)
    for i,(key,c,m,label) in enumerate([('observed',ink,'o','Observed'),('motion',rust,'s','EEG + anatomy'),('transport',teal,'^','Magnitude'),('sum','#939393','D','Sum')]):
        x=[1e6*(a['beta'] if i==0 else a['metrics'][key]['beta']) for a in r]
        ax.scatter(x,[2,1,0],s=95,marker=m,c=c,ec='white',label=label,zorder=3)
    ax.legend(ncol=4,frameon=False,loc='lower left',bbox_to_anchor=(-.045,1.03),handletextpad=.25,columnspacing=1.15)
    ax.text(.99,1.18,'$β × 10^6$',ha='right',transform=ax.transAxes,weight='bold')
    save('coefficients')
    a=canvas(2.65)
    for x,t in [(10,'PHYSIOLOGY'),(312,'MEASUREMENT PATH'),(645,'READOUT')]:
        txt(a,x,245,t,soft,10.2,True,'left')
    for y,t in [(182,'Electrical currents'),(60,'Fluid and tissue\nmovement')]:
        rect(a,10,y-31,222,62,'#f5f5f5');txt(a,121,y,t,ink,12,True)
    for y,t in [(194,'Scalp potentials'),(117,'Local magnetic field'),(40,'Velocity and displacement')]:
        rect(a,309,y-25,253,50,'white',line);txt(a,435,y,t)
    for y,t in [(194,'EEG voltage'),(77,'MRI magnitude\nand phase')]:
        rect(a,644,y-34,204,68,pale);txt(a,746,y,t,teal,12,True)
    for u in [(232,191,309,194),(232,171,309,117),(232,61,309,40),(232,81,309,107),(562,194,644,194),(562,117,644,95),(562,40,644,61)]:arrow(a,*u)
    save('routes')
    f=rows('audit/evidence/first_volume.csv');a=canvas(2.02)
    txt(a,6,180,'PARTICIPANT A     /     N2     /     VOLUME 37',soft,10.3,True,'left')
    a.plot([20,840],[59,59],color=soft,lw=1)
    for i in range(51):
        x=20+i*16.4;a.plot([x,x],[59,48 if i%10==0 else 53],color=soft,lw=.9)
        if i%10==0:txt(a,x,25,f'{.06*i:g} s',soft,10)
    for i,(ms,b,k,pos,ty) in enumerate([(36,f[0]['filtered_frontal_volume_uV'],'Volume',80,125),(396,f[1]['filtered_frontal_slice_uV'],'Slice 13',300,125),(1896,f[0]['filtered_frontal_slice_uV'],'Slice 12',594,125)]):
        col=rust if i==0 else teal;x=20+ms*820/3000
        a.plot([x,pos],[59,ty-28],color=col);a.scatter(x,59,s=55,color=col,zorder=4)
        txt(a,pos,ty+11,k+'  ·  '+str(ms)+' ms',ink,11,True);txt(a,pos,ty-12,f'{float(b):+.3f} µV',col)
    save('clock')
    a=canvas(2.47);theta=np.linspace(0,2*np.pi,361)
    a.plot(140+86*np.cos(theta),117+86*np.sin(theta),color=line,lw=2)
    a.plot([6,242],[117,117],color=soft,lw=.7,linestyle='--')
    for sign,c in [(1,teal),(-1,rust)]:
        a.scatter(54,117+sign*1.5,s=27,c=c,zorder=3)
        txt(a,43,117+43*sign,'+179°' if sign>0 else '−179°',c,11.5,True)
        a.plot([42,54],[117+sign*27,117+sign*1.5],color=c)
    txt(a,150,138,'Step  +2°',ink,11.3,True)
    txt(a,307,213,'RUN E     /     DIFFERENCE SLOPE  × 10³',soft,10.5,True,'left')
    for y,k,b,c in [(153,'Original cut',.511,teal),(85,'Cut −1°',-1.369,rust)]:
        txt(a,307,y,k,ink,11.5,False,'left');rect(a,min(670,670+112*b),y-12,112*abs(b),24,c)
        txt(a,670+112*b+(12 if b>0 else -12),y,f'{b:+.3f}',c,11.5,True,'left' if b>0 else 'right')
    a.plot([670,670],[48,183],lw=1,color=soft)
    txt(a,670,26,'0',soft,10)
    save('circle')
    a=canvas(2.37)
    for x,rev,label in [(8,0,'Magnitude samples'),(662,1,'Phase estimate')]:
        txt(a,x+91,213,label,ink,11.6,True)
        for i in range(6):
            for j in range(5):rect(a,x+i*30,40+j*30,28,28,teal if (i+j+rev)%2 else '#dddddd')
        txt(a,x+90,18,'Tile set 1' if rev==0 else 'Tile set 2',soft,10.5)
    arrow(a,199,115,272,115);arrow(a,587,115,650,115)
    rect(a,275,77,310,76,pale);txt(a,430,127,'Apparent displacement',teal,12.7,True);txt(a,430,100,'3 components + intercept',teal,11)
    txt(a,430,192,'Static phase gradient',ink,11.5,True)
    arrow(a,553,184,616,120)
    txt(a,430,34,'Then exchange the tile sets',soft,11)
    save('tiles')
    def grab(path):return {t['key']:100*float(t['own']) for t in rows('level4/evidence/'+path+'.csv')}
    a=canvas(2.68);val=grab('comparisons')|grab('increments')
    txt(a,9,242,'TARGET',soft,10.5,True,'left')
    for x,c,t in [(294,ink,'Night 1 to 2'),(510,teal,'Night 2 to 1')]:
        rect(a,x,235,22,12,c);txt(a,x+32,241,t,c,11,True,'left')
    for j,(lab,k) in enumerate([('Sine level','aligned_level_source'),('Difference of sines','delta_sin_source'),('Sine of difference','sin_delta_source')]):
        txt(a,9,188-j*67,lab,ink,11.4,False,'left')
        for i,(pref,c) in enumerate([('0from1_',ink),('1from0_',teal)]):
            y=201-j*67-25*i;b=val[pref+k];end=592+b*10.05;rect(a,min(592,end),y-8,abs(end-592),16,c)
            txt(a,end+(8 if b>0 else -8),y,f'{b:+.2f}%',c,11,True,'left' if b>0 else 'right')
    a.plot([592,592],[11,219],color=soft,lw=1)
    save('endpoints')
    a=canvas(2.19)
    for i,lab in enumerate(['One return face','Four return faces']):
        x=10+433*i;txt(a,x+191,195,lab,ink,12,True)
        for j in range(8):
            t=x+j*48;rect(a,t,83,46,35,teal if j<4 else '#dddddd')
            if j<4:arrow(a,t+23,120,t+23,156,teal)
            if j>=4 and (i or j==5):arrow(a,t+23,82,t+23,52 if i else 14,rust)
        txt(a,x+91,53,'Observed  +s',teal,11.7,True)
        txt(a,x+295,148,'Hidden',soft,11)
        txt(a,x+302 if not i else x+293,32,'−s' if not i else '4 × (−s / 4)',rust,12,True)
    save('return')
    a=canvas(2.12)
    for x,mode,scale,c,label in [(4,'motion',.009,rust,'A    EEG + anatomy'),(450,'transport',42,teal,'B    Concurrent magnitude')]:
        txt(a,x,186,label,c,12,True,'left')
        for j,z in enumerate(r):
            b=z['metrics'][mode]['skill']*100;w=b*269/scale;y=136-j*51
            txt(a,x+8,y,z['person'],ink,11,True)
            rect(a,x+33,y-11,w,22,c)
            txt(a,x+44+w,y,('%.*f%%'%(5 if mode=='motion' else 2,b)),c,11.2,True,'left')
    save('skill')
    fig=plt.figure(figsize=(8.6,2.82));ax=fig.add_axes([.108,.19,.855,.62])
    l=np.arange(-500,501,100)
    ax.axvline(0,color=line);ax.axhline(0,color=line)
    for vals,label,c,m in [(g['observed'],'Observed',ink,'o'),(g['scores']['transport']['lag'],'Magnitude',teal,'^'),(g['scores']['sum']['residual'],'Residual after sum',rust,'s')]:
        ax.plot(l,np.array(vals['values'])*1e6,marker=m,color=c,ls={'o':'-','^':'--','s':':'}[m],lw=1.9,ms=6,label=label)
    ax.legend(frameon=False,ncol=3,loc='lower center',bbox_to_anchor=(.5,.98),fontsize=12)
    ax.set(xticks=l,xlim=(-520,520),yticks=[-250,0,250],xlabel='EEG sampling offset (ms)',ylabel='$β × 10^6$')
    ax.tick_params(labelsize=11.8,pad=5)
    save('lags')
if __name__=='__main__':build()
