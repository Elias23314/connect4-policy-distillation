import math, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import os
HERE=os.path.dirname(os.path.abspath(__file__))
OUT=os.path.join(HERE,'figures')+os.sep
d=pd.read_csv(os.path.join(HERE,'..','distill','final_runs_summary.csv'))
BG='#0f1b2d'; TXT='#eef2f7'; TXT2='#9fb0c6'; GRID='#24344d'; TEACH='#f5f5f5'
ORDER=['tiny','small','cnn','medium','large','same']
NAME={'tiny':'Tiny MLP','small':'Small MLP','cnn':'CNN','medium':'Medium MLP','large':'Large MLP','same':'Same-size MLP'}
PAR={'tiny':407,'small':1079,'cnn':1935,'medium':2663,'large':7367,'same':22919}
COL={'tiny':'#1b64be','small':'#338ced','medium':'#6aabf1','large':'#9dc8f7','same':'#cce3fd','cnn':'#e76624'}
MK={a:('s' if a=='cnn' else 'o') for a in ORDER}
T_CS,T_TN=0.769,0.653
def wilson(p,n=1000,z=1.96):
    c=(p+z*z/(2*n))/(1+z*z/n); h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n); return c-h,c+h
plt.rcParams.update({'figure.facecolor':BG,'axes.facecolor':BG,'savefig.facecolor':BG,'text.color':TXT,
 'axes.labelcolor':TXT2,'xtick.color':TXT2,'ytick.color':TXT2,'axes.edgecolor':GRID,'font.size':15,
 'axes.titlesize':17,'axes.labelsize':15,'legend.frameon':False,'axes.spines.top':False,'axes.spines.right':False,
 'axes.grid':True,'grid.color':GRID,'grid.linewidth':0.8})
pct=FuncFormatter(lambda v,_: f'{v*100:.0f}%')
def title(fig,t,sub,note=None):
    fig.text(0.04,0.95,t,fontsize=24,weight='bold',color=TXT,va='top')
    fig.text(0.04,0.885,sub,fontsize=15,color=TXT2,va='top')
    if note: fig.text(0.04,0.03,note,fontsize=12,color=TXT2)
def save(fig,name): fig.savefig(OUT+name,dpi=150); plt.close(fig)
g=d.groupby('arch').mean(numeric_only=True)

# 1. size vs win rate, CIs
fig,axs=plt.subplots(1,2,figsize=(13.33,7.5)); fig.subplots_adjust(left=0.07,right=0.97,top=0.78,bottom=0.17,wspace=0.18)
for ax,(key,lo,hi,T,bot) in zip(axs,[('cs_w','cs_lo','cs_hi',T_CS,'ChildSmarter (Elo ~1586)'),('tn_w','tn_lo','tn_hi',T_TN,'Teenager (Elo ~1657)')]):
    tl,th=wilson(T); ax.axhspan(tl,th,color=TEACH,alpha=0.07,lw=0); ax.axhline(T,color=TEACH,ls='--',lw=1.5)
    ax.text(5.45,th+0.004,f'Teacher {T*100:.1f}%',color=TEACH,fontsize=12,ha='right')
    for a in ORDER:
        s=d[d.arch==a]; off=np.array([0.93,1.0,1.07])
        x=ORDER.index(a)+(off-1)*2.2
        ax.errorbar(x,s[key],yerr=[s[key]-s[lo],s[hi]-s[key]],fmt=MK[a],ms=8,color=COL[a],ecolor=COL[a],elinewidth=2,capsize=0,mec=BG,mew=1.5)
        ax.plot([ORDER.index(a)-0.28,ORDER.index(a)+0.28],[s[key].mean()]*2,color=COL[a],lw=3)
    ax.set_xticks(range(6)); ax.set_xticklabels([f'{NAME[a].replace(" MLP","").replace("Same-size","Same")}\n{PAR[a]:,}' for a in ORDER],fontsize=12)
    ax.grid(axis='x',visible=False); ax.yaxis.set_major_formatter(pct); ax.set_title(f'vs {bot}',color=TXT,loc='left',pad=10)
    ax.set_xlim(-0.5,5.5)
axs[0].set_ylim(0.58,0.82); axs[1].set_ylim(0.48,0.72); axs[0].set_ylabel('Win rate'); fig.text(0.52,0.065,'Student (parameters), ordered by size',ha='center',color=TXT2)
title(fig,'Win rate vs. student size','Each dot = one seed (1,000 games), bar = 95% Wilson CI, line = mean of 3 seeds',
 'Source: final_runs_summary.csv. All runs share EVAL_SEED=1234; teacher band = its Wilson CI in the same evaluation.')
save(fig,'01_size_vs_winrate.png')

# 2. agreement vs win
fig,ax=plt.subplots(figsize=(13.33,7.5)); fig.subplots_adjust(left=0.08,right=0.78,top=0.8,bottom=0.16)
for a in ORDER:
    s=d[d.arch==a]; ax.scatter(s.top1,s.tn_w,s=110,marker=MK[a],color=COL[a],edgecolor=BG,lw=1.5,label=f'{NAME[a]} ({PAR[a]:,})',zorder=3)
m=d[d.arch!='cnn']; b=np.polyfit(m.top1,m.tn_w,1); xs=np.linspace(0.65,0.79,10)
ax.plot(xs,np.polyval(b,xs),color=TXT2,ls=':',lw=1.5)
ax.axhline(T_TN,color=TEACH,ls='--',lw=1.5); ax.text(0.651,T_TN+0.004,'Teacher 65.3%',color=TEACH,fontsize=12)
r_all=np.corrcoef(d.top1,d.tn_w)[0,1]; r_m=np.corrcoef(m.top1,m.tn_w)[0,1]
ax.text(0.655,0.625,f'MLPs only: r = {r_m:.2f}\nAll 18 runs: r = {r_all:.2f}',color=TXT2,fontsize=13)
ax.annotate('CNN: lowest-agreement tier,\nhighest win rate',xy=(0.7105,0.663),xytext=(0.668,0.69),color=TXT,fontsize=13,arrowprops=dict(arrowstyle='-',color=TXT2))
ax.xaxis.set_major_formatter(pct); ax.yaxis.set_major_formatter(pct); ax.set_xlabel('Test top-1 agreement with teacher (1,497 positions)'); ax.set_ylabel('Win rate vs Teenager')
ax.set_ylim(0.53,0.71); ax.legend(loc='center left',bbox_to_anchor=(1.01,0.5),fontsize=13,title='Student (params)',title_fontsize=13,labelcolor=TXT)
ax.get_legend().get_title().set_color(TXT2)
title(fig,'Agreement with the teacher vs. win rate','One point per seed (18 runs). Dotted line = linear fit over the 15 MLP runs.',
 'Source: final_runs_summary.csv. Win-rate CIs are about ±3 points, so differences under ~6 points between single runs are not reliable.')
save(fig,'02_agreement_vs_winrate.png')

# 3. phase
ph=['p0','p8','p16','p24','p32']; N=[398,523,341,177,58]
lab=[f'{a}\n(n={n})' for a,n in zip(['0–7','8–15','16–23','24–31','32–42'],N)]
fig,ax=plt.subplots(figsize=(13.33,7.5)); fig.subplots_adjust(left=0.08,right=0.76,top=0.8,bottom=0.18)
x=np.arange(5)
ax.axvspan(3.5,4.4,color=TXT2,alpha=0.07,lw=0); ax.text(3.55,0.985,'n=58: ±12 pts\nsampling noise',color=TXT2,fontsize=12,va='top')
ends=[]
for a in ORDER:
    s=d[d.arch==a][ph]; mu=s.mean().values
    ax.fill_between(x,s.min().values,s.max().values,color=COL[a],alpha=0.12,lw=0)
    ax.plot(x,mu,marker=MK[a],ms=8,lw=2,color=COL[a],mec=BG,mew=1.5,label=f'{NAME[a]} ({PAR[a]:,})')
ax.set_xticks(x); ax.set_xticklabels(lab,fontsize=13); ax.set_xlim(-0.2,4.4); ax.set_ylim(0.43,1.0)
ax.yaxis.set_major_formatter(pct); ax.set_xlabel('Pieces on the board (game phase)'); ax.legend(loc='center left',bbox_to_anchor=(1.01,0.5),fontsize=13,labelcolor=TXT); ax.set_ylabel('Top-1 agreement with teacher')
title(fig,'Agreement with the teacher by game phase','Line = mean of 3 seeds, band = seed range. Test set, 1,497 positions.',
 'Source: final_runs_summary.csv (p0…p32). n = test positions in each phase.')
save(fig,'03_agreement_by_phase.png')

# 4. memorization: train vs test
fig,ax=plt.subplots(figsize=(13.33,7.5)); fig.subplots_adjust(left=0.17,right=0.95,top=0.8,bottom=0.15)
for i,a in enumerate(ORDER):
    tr,te=g.loc[a,'train'],g.loc[a,'top1']
    ax.plot([te,tr],[i,i],color=COL[a],lw=3,solid_capstyle='round')
    ax.scatter([te],[i],s=130,color=COL[a],marker=MK[a],zorder=3,edgecolor=BG,lw=1.5)
    ax.scatter([tr],[i],s=130,facecolor=BG,edgecolor=COL[a],lw=2.5,marker=MK[a],zorder=3)
    ax.text(tr+0.006,i,f'+{(tr-te)*100:.1f} pts',va='center',color=TXT,fontsize=13)
ax.set_yticks(range(6)); ax.set_yticklabels([f'{NAME[a]}\n{PAR[a]:,} params' for a in ORDER],fontsize=13)
ax.xaxis.set_major_formatter(pct); ax.set_xlim(0.64,0.97); ax.set_xlabel('Top-1 agreement with teacher')
ax.scatter([],[],s=110,color=TXT2,label='Test (unseen positions)'); ax.scatter([],[],s=110,facecolor=BG,edgecolor=TXT2,lw=2.5,label='Training set')
ax.legend(loc='lower right',fontsize=13,labelcolor=TXT)
title(fig,'Training vs. test agreement by student size','Mean of 3 seeds. The gap is how much of the training agreement does not carry to new positions.',
 'Source: final_runs_summary.csv (train, top1).')
save(fig,'04_train_vs_test_agreement.png')

# 5. loss / temperature sweep (report_tables.docx)
rows=['Raw Q-values (MSE)','Hard labels','Soft, τ = 0.01','Soft, τ = 0.02 (used)','Soft, τ = 0.03','Soft, τ = 0.05']
L=[0.705,0.744,0.746,0.763,0.765,0.758]; S=[0.560,0.703,0.708,0.720,0.721,0.702]
fig,ax=plt.subplots(figsize=(13.33,7.5)); fig.subplots_adjust(left=0.2,right=0.95,top=0.8,bottom=0.15)
y=np.arange(6); h=0.36
for vals,off,a,nm in [(L,-h/2-0.02,'large','Large MLP (7,367)'),(S,h/2+0.02,'small','Small MLP (1,079)')]:
    ax.barh(y+off,vals,height=h,color=COL[a],label=nm)
    for yy,v in zip(y+off,vals): ax.text(v+0.004,yy,f'{v*100:.1f}%',va='center',fontsize=12,color=TXT)
ax.set_yticks(y); ax.set_yticklabels(rows,fontsize=14); ax.invert_yaxis(); ax.set_xlim(0.5,0.82); ax.xaxis.set_major_formatter(pct)
ax.grid(axis='y',visible=False); ax.set_xlabel('Test top-1 agreement (mean of 2 seeds)')
ax.legend(loc='upper right',fontsize=13,labelcolor=TXT)
title(fig,'Training target: loss and temperature sweep','Same mini-batch setup for every row; axis starts at 50%.',
 'Source: report_tables.docx (Distill_Students section 5 sweep). τ = softmax temperature on teacher Q-values.')
save(fig,'05_loss_temperature_sweep.png')

# 6. top1 vs near-tie
fig,ax=plt.subplots(figsize=(13.33,7.5)); fig.subplots_adjust(left=0.17,right=0.95,top=0.8,bottom=0.15)
for i,a in enumerate(ORDER):
    t,n,r=g.loc[a,'top1'],g.loc[a,'nt'],g.loc[a,'regret']
    ax.plot([t,n],[i,i],color=COL[a],lw=3)
    ax.scatter([t],[i],s=130,color=COL[a],marker=MK[a],zorder=3,edgecolor=BG,lw=1.5)
    ax.scatter([n],[i],s=130,facecolor=BG,edgecolor=COL[a],lw=2.5,marker=MK[a],zorder=3)
    ax.text(n+0.006,i,f'+{(n-t)*100:.1f} pts   ·   mean Q regret {r:.4f}',va='center',color=TXT,fontsize=13)
ax.set_yticks(range(6)); ax.set_yticklabels([f'{NAME[a]}\n{PAR[a]:,} params' for a in ORDER],fontsize=13)
ax.xaxis.set_major_formatter(pct); ax.set_xlim(0.64,1.0); ax.set_xlabel('Share of test positions')
ax.scatter([],[],s=110,color=TXT2,label='Exact teacher move (top-1)'); ax.scatter([],[],s=110,facecolor=BG,edgecolor=TXT2,lw=2.5,label='Within 0.02 Q of teacher best (near-tie)')
ax.legend(loc='lower right',fontsize=13,labelcolor=TXT)
title(fig,'Exact matches vs. near-tie matches','Mean of 3 seeds. Regret = teacher’s best Q minus teacher’s Q for the student’s move.',
 'Source: final_runs_summary.csv (top1, nt, regret). Near-tie threshold NEAR_TIE = 0.02 in Distill_Students.')
save(fig,'06_top1_vs_near_tie.png')
