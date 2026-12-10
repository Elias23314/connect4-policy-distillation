import math, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
import os
HERE=os.path.dirname(os.path.abspath(__file__))
OUT=os.path.join(HERE,'figures')+os.sep
d=pd.read_csv(os.path.join(HERE,'..','distill','final_runs_summary.csv'))
BG='#ffffff'; TXT='#1f1f1f'; TXT2='#757575'; GRID='#ebebeb'; AX='#cfcfcf'; TEACH='#5c5c5c'
ORDER=['tiny','small','cnn','medium','large','same']
PAR={'tiny':407,'small':1079,'cnn':1935,'medium':2663,'large':7367,'same':22919}
# W&B default run palette
COL={'same':'#229487','large':'#E57439','medium':'#7D54B2','cnn':'#DA4C4C','small':'#E87B9F','tiny':'#5387DD'}
MK={a:('s' if a=='cnn' else 'o') for a in ORDER}
T_CS,T_TN=0.769,0.653
def wilson(p,n=1000,z=1.96):
    c=(p+z*z/(2*n))/(1+z*z/n); h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n); return c-h,c+h
plt.rcParams.update({'figure.facecolor':BG,'axes.facecolor':BG,'savefig.facecolor':BG,'text.color':TXT,
 'axes.labelcolor':TXT2,'xtick.color':TXT2,'ytick.color':TXT2,'axes.edgecolor':AX,'axes.axisbelow':True,'font.size':12,
 'axes.labelsize':12,'xtick.labelsize':11,'ytick.labelsize':11,'legend.frameon':False,
 'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':GRID,'grid.linewidth':0.8,
 'xtick.major.size':0,'axes.labelpad':6,'ytick.major.size':0,'font.family':'DejaVu Sans'})
pct=FuncFormatter(lambda v,_: f'{v*100:.0f}%')
def panel(fig,title,handles,ncol=None,note=None,ty=0.965,ly=0.925):
    fig.text(0.5,ty,title,ha='center',va='top',fontsize=15,weight='bold',color=TXT)
    if handles: fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(0.5,ly),ncol=ncol or len(handles),
        fontsize=11,handlelength=1.4,columnspacing=1.6,labelcolor=TXT2)
    if note: fig.text(0.5,0.02,note,ha='center',fontsize=10,color=TXT2)
def frame(fig):
    fig.patches.append(plt.Rectangle((0.004,0.004),0.992,0.992,transform=fig.transFigure,fill=False,ec='#e0e0e0',lw=1.2))
def save(fig,name): frame(fig); fig.savefig(OUT+name,dpi=150); plt.close(fig)
def lh(a,label=None,ls='-',marker=None): return Line2D([],[],color=COL[a],lw=2.5,ls=ls,marker=marker,ms=6,label=label or a)
archH=[lh(a) for a in ORDER]
teachH=Line2D([],[],color=TEACH,lw=1.5,ls='--',label='teacher')
g=d.groupby('arch').mean(numeric_only=True)

# 1
fig,axs=plt.subplots(1,2,figsize=(13.33,7.5)); fig.subplots_adjust(left=0.07,right=0.97,top=0.82,bottom=0.14,wspace=0.16)
for ax,(key,lo,hi,T,bot) in zip(axs,[('cs_w','cs_lo','cs_hi',T_CS,'childsmarter'),('tn_w','tn_lo','tn_hi',T_TN,'teenager')]):
    tl,th=wilson(T); ax.axhspan(tl,th,color=TEACH,alpha=0.07,lw=0); ax.axhline(T,color=TEACH,ls='--',lw=1.3)
    ax.text(5.45,th+0.003,f'teacher {T*100:.1f}%',color=TEACH,fontsize=10,ha='right')
    for a in ORDER:
        s=d[d.arch==a]; x=ORDER.index(a)+np.array([-0.15,0,0.15])
        ax.errorbar(x,s[key],yerr=[s[key]-s[lo],s[hi]-s[key]],fmt=MK[a],ms=6,color=COL[a],elinewidth=1.5,capsize=0)
        ax.plot([ORDER.index(a)-0.27,ORDER.index(a)+0.27],[s[key].mean()]*2,color=COL[a],lw=2.5)
    ax.set_xticks(range(6)); ax.set_xticklabels([f'{a}\n{PAR[a]:,}' for a in ORDER],fontsize=10.5)
    ax.grid(axis='x',visible=False); ax.yaxis.set_major_formatter(pct); ax.set_xlim(-0.5,5.5)
    ax.set_title(f'win rate vs {bot}',fontsize=12,color=TXT2,pad=8)
axs[0].set_ylim(0.58,0.82); axs[1].set_ylim(0.48,0.72)
panel(fig,'win rate vs student size',archH+[teachH],note='dot = one seed (1,000 games) · bar = 95% Wilson CI · line = 3-seed mean · source: final_runs_summary.csv')
save(fig,'01_size_vs_winrate_wandb.png')

# 2
fig,ax=plt.subplots(figsize=(13.33,7.5)); fig.subplots_adjust(left=0.08,right=0.97,top=0.84,bottom=0.12)
for a in ORDER:
    s=d[d.arch==a]; ax.scatter(s.top1,s.tn_w,s=60,marker=MK[a],color=COL[a],zorder=3)
    for _,r in s.iterrows():
        nm=f'{a}-s{int(r.seed)}'; off={'medium-s1':(-40,9),'medium-s0':(-12,-16),'cnn-s0':(6,-14),'small-s0':(6,6)}.get(nm,(6,3))
        ax.annotate(nm,(r.top1,r.tn_w),xytext=off,textcoords='offset points',fontsize=8.5,color=TXT2)
m=d[d.arch!='cnn']; b=np.polyfit(m.top1,m.tn_w,1); xs=np.linspace(0.65,0.79,10)
ax.plot(xs,np.polyval(b,xs),color=TXT2,ls=':',lw=1.3)
ax.axhline(T_TN,color=TEACH,ls='--',lw=1.3)
r_all=np.corrcoef(d.top1,d.tn_w)[0,1]; r_m=np.corrcoef(m.top1,m.tn_w)[0,1]
ax.text(0.652,0.64,f'mlp runs: r = {r_m:.2f}\nall 18 runs: r = {r_all:.2f}',color=TXT2,fontsize=11)
ax.xaxis.set_major_formatter(pct); ax.yaxis.set_major_formatter(pct); ax.set_ylim(0.53,0.70)
ax.set_xlabel('test top-1 agreement'); ax.set_ylabel('win rate vs teenager')
panel(fig,'agreement vs win rate',archH+[teachH,Line2D([],[],color=TXT2,ls=':',lw=1.3,label='mlp fit')],
 note='one point per seed · win-rate CI ≈ ±3 pts · source: final_runs_summary.csv')
save(fig,'02_agreement_vs_winrate_wandb.png')

# 3
ph=['p0','p8','p16','p24','p32']; N=[398,523,341,177,58]
lab=[f'{a} pieces\n(n={n})' for a,n in zip(['0–7','8–15','16–23','24–31','32–42'],N)]
fig,ax=plt.subplots(figsize=(13.33,7.5)); fig.subplots_adjust(left=0.08,right=0.97,top=0.84,bottom=0.15)
x=np.arange(5)
ax.axvspan(3.5,4.4,color='#f4f4f4',lw=0,zorder=0); ax.text(3.55,0.985,'n=58: ±12 pts noise',color=TXT2,fontsize=10,va='top')
for a in ORDER:
    s=d[d.arch==a][ph]
    ax.fill_between(x,s.min().values,s.max().values,color=COL[a],alpha=0.12,lw=0)
    ax.plot(x,s.mean().values,lw=2,color=COL[a],marker=MK[a],ms=5)
ax.set_xticks(x); ax.set_xticklabels(lab,fontsize=10); ax.set_xlim(-0.2,4.4); ax.set_ylim(0.43,1.0)
ax.yaxis.set_major_formatter(pct); ax.set_ylabel('test top-1 agreement')
panel(fig,'agreement by game phase',archH,note='line = 3-seed mean · band = seed range · n = test positions per phase · source: final_runs_summary.csv')
save(fig,'03_agreement_by_phase_wandb.png')

# 4 & 6 dumbbells
def dumb(fname,title,k1,k2,l1,l2,xlim,extra,note):
    fig,ax=plt.subplots(figsize=(13.33,7.5)); fig.subplots_adjust(left=0.14,right=0.97,top=0.84,bottom=0.13)
    for i,a in enumerate(ORDER):
        v1,v2=g.loc[a,k1],g.loc[a,k2]
        ax.plot([v1,v2],[i,i],color=COL[a],lw=2.5)
        ax.scatter([v1],[i],s=70,color=COL[a],marker=MK[a],zorder=3)
        ax.scatter([v2],[i],s=70,facecolor=BG,edgecolor=COL[a],lw=2,marker=MK[a],zorder=3)
        ax.text(v2+0.005,i,extra(a,v1,v2),va='center',color=TXT,fontsize=11)
    ax.set_yticks(range(6)); ax.set_yticklabels([f'{a}\n{PAR[a]:,} params' for a in ORDER],fontsize=10.5)
    ax.grid(axis='y',visible=False); ax.xaxis.set_major_formatter(pct); ax.set_xlim(*xlim); ax.set_xlabel('top-1 agreement' if 'train' in l2 else 'test agreement')
    H=[Line2D([],[],marker='o',color=TXT2,ls='',ms=7,label=l1),Line2D([],[],marker='o',mfc=BG,mec=TXT2,mew=2,ls='',ms=7,label=l2)]
    panel(fig,title,H,note=note); save(fig,fname)
dumb('04_train_vs_test_agreement_wandb.png','train vs test agreement','top1','train','test/top1','train/top1',(0.64,0.97),
 lambda a,v1,v2:f'+{(v2-v1)*100:.1f} pts','3-seed means · source: final_runs_summary.csv (train, top1)')
dumb('06_top1_vs_near_tie_wandb.png','top-1 vs near-tie agreement','top1','nt','test/top1','test/near_tie (≤0.02 Q)',(0.64,1.0),
 lambda a,v1,v2:f'+{(v2-v1)*100:.1f} pts  ·  regret {g.loc[a,"regret"]:.4f}','3-seed means · regret = teacher best Q − teacher Q of student move · source: final_runs_summary.csv')

# 5
rows=['mse (raw Q)','hard labels','kl τ=0.01','kl τ=0.02 (used)','kl τ=0.03','kl τ=0.05']
L=[0.705,0.744,0.746,0.763,0.765,0.758]; S=[0.560,0.703,0.708,0.720,0.721,0.702]
fig,axs=plt.subplots(1,2,figsize=(13.33,7.5),sharey=True); fig.subplots_adjust(left=0.13,right=0.97,top=0.84,bottom=0.12,wspace=0.08)
for ax,vals,nm,c in [(axs[0],L,'large (7,367 params)','#229487'),(axs[1],S,'small (1,079 params)','#87CEBF')]:
    y=np.arange(6); ax.barh(y,vals,height=0.6,color=c)
    for yy,v in zip(y,vals): ax.text(v+0.004,yy,f'{v*100:.1f}%',va='center',fontsize=10.5,color=TXT)
    ax.set_xlim(0.5,0.81); ax.xaxis.set_major_formatter(pct); ax.grid(axis='y',visible=False)
    ax.set_title(nm,fontsize=12,color=TXT2,pad=8); ax.set_xlabel('test top-1 agreement')
axs[0].set_yticks(range(6)); axs[0].set_yticklabels(rows); axs[0].invert_yaxis()
panel(fig,'loss & temperature sweep',None,note='mean of 2 seeds · axis starts at 50% · source: report_tables.docx (Distill_Students sweep)')
save(fig,'05_loss_temperature_sweep_wandb.png')
