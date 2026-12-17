import json,numpy as np,os
from sklearn.metrics import roc_auc_score
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
H=os.path.dirname(os.path.abspath(__file__)); R=H+'/../runs/'; F=H+'/../figures/'; A=['nodp','dp','cam']; L=['No DP','DP-FedAvg','Proposed']; S=['ptbxl','chapman','ningbo','georgia']; INK,MUT,GR='#191919','#666666','#e4e4e4'; COL=dict(zip(A,['#257de0','#f47230','#00b894'])); MK=dict(zip(A,['s','o','^']))
plt.rcParams.update({'font.family':'Arial','font.size':9,'axes.edgecolor':'#bbbbbb','axes.labelcolor':INK,'xtick.color':MUT,'ytick.color':INK,'axes.spines.top':False,'axes.spines.right':False,'axes.titlesize':9.5,'axes.titleweight':'bold','text.color':INK,'legend.frameon':False})
def done(f,n): f.savefig(F+n+'.png',dpi=300,facecolor='white'); f.savefig(F+n+'.pdf',facecolor='white'); plt.close(f)
T=json.load(open(R+'manuscript_tables.json'))
# heatmap, three-seed mean
M=np.array([[np.mean(T['seeds'][s]['stab'][a]) for a in A] for s in S]); fig,ax=plt.subplots(figsize=(4.4,2.7)); cm=matplotlib.colors.LinearSegmentedColormap.from_list('b',['#eaf2fc','#257de0','#0d3a70']); im=ax.imshow(M,cmap=cm,vmin=.45,vmax=.85,aspect='auto')
for i in range(4):
    for j in range(3): ax.text(j,i,'%.2f'%M[i,j],ha='center',va='center',color='white' if M[i,j]>.62 else INK,fontsize=10)
ax.set_xticks(range(3),L); ax.set_yticks(range(4),['PTB-XL','Chapman','Ningbo','Georgia (external)']); ax.tick_params(length=0); ax.set_xticks(np.arange(-.5,3),minor=True); ax.set_yticks(np.arange(-.5,4),minor=True); ax.grid(which='minor',color='white',lw=2); ax.tick_params(which='minor',length=0); [v.set_visible(False) for v in ax.spines.values()]
cb=fig.colorbar(im,ax=ax,shrink=.9); cb.outline.set_visible(False); cb.ax.tick_params(length=0); cb.set_label('Explanation stability'); fig.tight_layout(); done(fig,'fig6_site_heatmap')
# subgroups with bootstrap CI
Z={(a,s):dict(np.load(f'{R}extra/{a}_{s}.npz')) for a in A for s in S}; cat=lambda a,k:np.concatenate([Z[a,s][k] for s in S]); y=cat('dp','y'); dm=cat('dp','demo'); ix={s:np.searchsorted(Z['dp',s]['te'],Z['dp',s]['sub']) for s in S}; sd=np.concatenate([Z['dp',s]['demo'][ix[s]] for s in S])
pt=np.concatenate([np.char.add(s+'_',Z['dp',s]['pid']) for s in S]); ps=np.concatenate([np.char.add(s+'_',Z['dp',s]['pid'][ix[s]]) for s in S])
ag=lambda d:d[:,0]*20+60; G=[('Female',lambda d:(d[:,3]==0)&(d[:,1]>0)),('Male',lambda d:(d[:,3]==0)&(d[:,1]<0))]+[(n,lambda d,l=l,h=h:(d[:,2]==0)&(ag(d)>=l)&(ag(d)<h)) for n,l,h in (('Age under 40',0,39.5),('Age 40 to 59',39.5,59.5),('Age 60 to 79',59.5,79.5),('Age 80 and over',79.5,200))]
mauc=lambda Y,P,K:np.mean([roc_auc_score(Y[:,k],P[:,k]) for k in K if 0<Y[:,k].sum()<len(Y)])
def groups(p): u=np.unique(p,return_inverse=True)[1]; o=np.argsort(u,kind='stable'); return np.split(o,np.cumsum(np.bincount(u))[:-1])
rs=np.random.RandomState(0); O={}
for n,f in G:
    m=np.where(f(dm))[0]; g=groups(pt[m]); B=[m[np.concatenate([g[i] for i in rs.randint(0,len(g),len(g))])] for _ in range(200)]; q=np.where(f(sd))[0]; h=groups(ps[q]); C=[q[np.concatenate([h[i] for i in rs.randint(0,len(h),len(h))])] for _ in range(300)]; O[n]={}; K=[k for k in range(9) if y[m,k].sum()>=10]  # same class rule as Table of subgroups
    for a in A:
        P=cat(a,'p'); v=cat(a,'noise05'); O[n][a]=dict(auc=[mauc(y[m],P[m],K),*np.percentile([mauc(y[b],P[b],K) for b in B],[2.5,97.5])],stab=[v[q].mean(),*np.percentile([v[c].mean() for c in C],[2.5,97.5])])
json.dump(O,open(R+'subgroup_ci.json','w'),indent=1,default=float)
fig,ax=plt.subplots(1,2,figsize=(7,3.3),sharey=True)
for j,(k,t) in enumerate((('auc','AUROC'),('stab','Explanation stability'))):
    for i,(a,l) in enumerate(zip(A,L)):
        v=np.array([O[n][a][k] for n,_ in G]); yy=np.arange(6)+(i-1)*.23; ax[j].hlines(yy,v[:,1],v[:,2],color=COL[a],lw=1.8); ax[j].scatter(v[:,0],yy,s=34,color=COL[a],marker=MK[a],edgecolor='white',lw=.7,zorder=3,label=l)
    ax[j].set_xlabel(t); ax[j].set_axisbelow(True); ax[j].grid(axis='x',color=GR,lw=.7); ax[j].tick_params(length=0)
ax[0].set_yticks(range(6),[n for n,_ in G]); ax[0].invert_yaxis(); hh,ll=ax[0].get_legend_handles_labels(); fig.legend(hh,ll,loc='upper center',ncol=3); fig.tight_layout(rect=(0,0,1,.93)); done(fig,'fig7_subgroups')
# framework
fig,ax=plt.subplots(figsize=(7.2,3.7)); ax.set_xlim(0,100); ax.set_ylim(0,52); ax.axis('off')
def box(x,y,w,h,t,fc='#f4f6f9',ec='#9fb3cc',b=False,fs=8): ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1.2',fc=fc,ec=ec,lw=1)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,fontweight='bold' if b else 'normal',linespacing=1.35)
arr=lambda a,b,c='#555555',s='-|>':ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle=s,color=c,lw=1.2,shrinkA=0,shrinkB=0))
ax.text(8.5,50,'Clients',ha='center',fontweight='bold'); ax.text(44,50,'Training step at each client',ha='center',fontweight='bold'); ax.text(87.5,50,'Server and audit',ha='center',fontweight='bold')
for yy,n in ((37,'PTB-XL\n15,245 ECGs'),(23,'Chapman\n7,162 ECGs'),(9,'Ningbo\n24,531 ECGs')): box(0,yy,17,10,n); arr((17,yy+5),(21,yy+5) if yy==23 else (21,28+(yy-23)*.6))
ax.add_patch(FancyBboxPatch((21,6),46,41,boxstyle='round,pad=0,rounding_size=1.2',fc='white',ec='#9fb3cc',lw=1,ls='--'))
box(23,36,19,8,'12-lead ECG\nAge and sex'); box(46,36,19,8,'Modality dropout\n(leads, age and sex)',fc='#e0f6f1',ec='#00b894'); box(46,23,19,8,'ECG encoder +\ndemographics layer'); box(23,23,19,8,'Classification loss +\nCAM consistency loss',fc='#e0f6f1',ec='#00b894'); box(23,10,19,8,'Per-record clipping\n(norm 1)',fc='#fdeee5',ec='#f47230'); box(46,10,19,8,'Gaussian noise\n(epsilon 5 in total)',fc='#fdeee5',ec='#f47230')
arr((42,40),(46,40)); arr((55.5,36),(55.5,31)); arr((46,27),(42,27)); arr((32.5,23),(32.5,18)); arr((42,14),(46,14))
box(75,32,25,11,'Weighted averaging\n40 rounds',b=False); arr((67,37.5),(75,37.5),s='<|-|>'); arr((87.5,32),(87.5,25)); box(75,9,25,16,'Explanation audit\nstability, faithfulness,\nQRS focus\n4 test sites')
ax.text(44,2,'Green: added by the proposed method.  Orange: DP-SGD.',ha='center',fontsize=8,color=MUT); fig.tight_layout(pad=.3); done(fig,'fig8_framework'); print({n:{a:np.round(O[n][a]['auc'],3).tolist() for a in A} for n in O})
