import os; os.environ['EVDEV']='cpu'; os.environ['CUDA_VISIBLE_DEVICES']=''
import json,numpy as np,torch; torch.set_num_threads(6)
from sklearn.metrics import roc_auc_score,f1_score
from evaluate import *
R=H+'/../runs/'; F=H+'/../figures/'; S=['ptbxl','chapman','ningbo','georgia']; N=dict(zip(S,['PTB-XL','Chapman','Ningbo','Georgia (external)'])); A=['nodp','dp','cam']; L=['No DP','DP-FedAvg','Proposed']
CLS=['Sinus rhythm','AF / atrial flutter','First-degree AV block','LBBB','RBBB','Premature atrial beats','Premature ventricular beats','Sinus bradycardia','Sinus tachycardia']
Z={(a,s):dict(np.load(f'{R}extra/{a}_{s}.npz')) for a in A for s in S}; T={}
# thresholds: best F1 per class on the pooled validation sets of the three training sites
th={a:[max(np.linspace(.02,.9,45),key=lambda t:f1_score(np.concatenate([Z[a,s]['yv'][:,k] for s in S[:3]]),np.concatenate([Z[a,s]['pv'][:,k] for s in S[:3]])>t,zero_division=0)) for k in range(9)] for a in A}
def ops(y,p,t):
    o=[]
    for k in range(9):
        if y[:,k].sum()<10: continue
        q=p[:,k]>t[k]; P=y[:,k]>0; o.append((f1_score(P,q,zero_division=0),(q&P).sum()/P.sum(),(~q&~P).sum()/(~P).sum()))
    return np.mean(o,0)
T['perf']={s:{a:[auc(Z[a,s]['y'],Z[a,s]['p'])[0],*ops(Z[a,s]['y'],Z[a,s]['p'],th[a])] for a in A} for s in S}
cat=lambda a,k:np.concatenate([Z[a,s][k] for s in S]); y=cat('dp','y')
T['class']=[[CLS[k],int(y[:,k].sum()),*[float(roc_auc_score(y[:,k],cat(a,'p')[:,k])) for a in A]] for k in range(9)]
T['pert']={k:{a:float(cat(a,k).mean()) for a in A} for k in('noise02','noise05','noise10','wander','gain')}
pid=np.concatenate([np.char.add(s+'_',Z['dp',s]['pid'][np.searchsorted(Z['dp',s]['te'],Z['dp',s]['sub'])]) for s in S])
T['pert_ci']={k:dict(cam_dp=boot(cat('cam',k)-cat('dp',k),pid),dp_nodp=boot(cat('dp',k)-cat('nodp',k),pid)) for k in T['pert']}
dm=cat('dp','demo'); age=dm[:,0]*20+60; sd=np.concatenate([Z['dp',s]['demo'][np.searchsorted(Z['dp',s]['te'],Z['dp',s]['sub'])] for s in S]); sa=sd[:,0]*20+60
G=[('Female',lambda d,a:(d[:,3]==0)&(d[:,1]>0)),('Male',lambda d,a:(d[:,3]==0)&(d[:,1]<0))]+[(n,lambda d,a,l=l,h=h:(d[:,2]==0)&(a>=l)&(a<h)) for n,l,h in (('Age under 40',0,39.5),('Age 40 to 59',39.5,59.5),('Age 60 to 79',59.5,79.5),('Age 80 and over',79.5,200))]
T['sub']=[]
for n,f in G:
    m=f(dm,age); q=f(sd,sa); T['sub'].append([n,int(m.sum()),*[auc(y[m],cat(a,'p')[m])[0] for a in A],*[float(cat(a,'noise05')[q].mean()) for a in A],boot((cat('cam','noise05')-cat('dp','noise05'))[q],pid[q])])
E={'nodp':'nodp_s1','dp':'full_dpfedavg','cam':'full_cam'}; nets={}
for a in A: nets[a]=Net(); nets[a].load_state_dict(torch.load(f'{R}{E[a]}/ck.pt',weights_only=False,map_location='cpu')['net'])
ev={a:json.load(open(f'{R}{E[a]}/eval.json')) for a in A}; data={s:load(s) for s in S}
T['miss']={s:{k:[ev[a][s][f'auroc_{k}lead'] for a in A] for k in '6432'} for s in S}
for s in S: T['miss'][s]['12']=[T['perf'][s][a][0] for a in A]; T['miss'][s]['nodemo']=[auc(Z[a,s]['y'],predict(nets[a],data[s],Z[a,s]['te'],'cpu',nodemo=True))[0] for a in A]
T['expl']={s:{m:[ev[a][s][m] for a in A] for m in('stab_gxi','stab_cam','faith_gain','qrs_ratio')} for s in S}; T['ci']={s:json.load(open(R+'results.json'))[s+'/diff'] for s in S}
Q=json.load(open(R+'quick_check.json')); run={'nodp':lambda k:f'nodp_s{k}','dp':lambda k:'full_dpfedavg'+('' if k==1 else f'_s{k}'),'cam':lambda k:'full_cam'+('' if k==1 else f'_s{k}')}
T['seeds']={s:{m:{a:[Q[run[a](k)][s][m] for k in (1,2,3)] for a in A} for m in('auroc','stab')} for s in S}
json.dump(T,open(R+'manuscript_tables.json','w'),indent=1,default=float)
# ---- figures
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
INK,MUT,GR='#191919','#666666','#e4e4e4'; COL=dict(zip(A,['#257de0','#f47230','#00b894'])); MK=dict(zip(A,['s','o','^']))
plt.rcParams.update({'font.family':'Arial','font.size':9,'axes.edgecolor':'#bbbbbb','axes.labelcolor':INK,'xtick.color':MUT,'ytick.color':MUT,'axes.spines.top':False,'axes.spines.right':False,'axes.titlesize':9.5,'axes.titleweight':'bold','text.color':INK,'legend.frameon':False})
def done(fig,n): fig.savefig(F+n+'.png',dpi=300,facecolor='white'); fig.savefig(F+n+'.pdf',facecolor='white'); plt.close(fig)
def grid(ax,x=False): ax.set_axisbelow(True); ax.grid(axis='both' if x else 'y',color=GR,lw=.7); ax.tick_params(length=0)
def leg(fig,ax): h,l=ax.get_legend_handles_labels(); fig.legend(h,l,loc='upper center',ncol=3,bbox_to_anchor=(.5,1.0))
fig,ax=plt.subplots(1,4,figsize=(7.2,2.7),sharex=True,sharey=True)
for i,s in enumerate(S):
    for a,l in zip(A,L):
        v=T['seeds'][s]; ax[i].scatter(v['auroc'][a],v['stab'][a],s=42,c=COL[a],marker=MK[a],edgecolor='white',lw=.8,label=l,zorder=3)
    ax[i].set_title(N[s]); grid(ax[i],True); ax[i].set_xlabel('AUROC')
ax[0].set_ylabel('Explanation stability'); leg(fig,ax[0]); fig.tight_layout(rect=(0,0,1,.91)); done(fig,'fig1_tradeoff')
fig,ax=plt.subplots(figsize=(6.4,2.9)); K=['noise02','noise05','noise10','wander','gain']; xl=['Noise\n0.02 mV','Noise\n0.05 mV','Noise\n0.10 mV','Baseline wander\n0.1 mV','Lead gain\n±10%']
for i,(a,l) in enumerate(zip(A,L)):
    b=ax.bar(np.arange(5)+(i-1)*.27,[T['pert'][k][a] for k in K],.25,color=COL[a],label=l)
    for r in b: ax.text(r.get_x()+r.get_width()/2,r.get_height()+.012,'%.2f'%r.get_height(),ha='center',fontsize=7.5,color=INK)
ax.set_xticks(range(5),xl); ax.set_ylim(0,1.08); ax.set_ylabel('Explanation stability'); grid(ax); leg(fig,ax); fig.tight_layout(rect=(0,0,1,.92)); done(fig,'fig2_perturbations')
fig,ax=plt.subplots(1,4,figsize=(7.2,2.7),sharey=True)
for i,s in enumerate(S):
    for j,(a,l) in enumerate(zip(A,L)): ax[i].plot(range(5),[T['miss'][s][k][j] for k in ('12','6','4','3','2')],color=COL[a],marker=MK[a],ms=5.5,lw=1.8,mec='white',mew=.7,label=l)
    ax[i].set_xticks(range(5),['12','6','4','3','2']); ax[i].set_title(N[s]); ax[i].set_xlabel('Leads available'); grid(ax[i])
ax[0].set_ylabel('AUROC'); leg(fig,ax[0]); fig.tight_layout(rect=(0,0,1,.91)); done(fig,'fig3_leads')
fig,ax=plt.subplots(figsize=(5.2,2.9))
for a,l in zip(A,L): g=json.load(open(f'{R}{E[a]}/log.json')); ax.plot([r['round'] for r in g],[r['mean_val'] for r in g],color=COL[a],lw=1.8,label=l)
ax.set_xlabel('Federated round'); ax.set_ylabel('Mean validation AUROC'); grid(ax); leg(fig,ax); fig.tight_layout(rect=(0,0,1,.92)); done(fig,'fig5_convergence')
# saliency example: PTB-XL record whose stability gain is the median, so it is not hand-picked
s='ptbxl'; df=Z['cam',s]['noise05']-Z['dp',s]['noise05']; i=int(np.argsort(df)[len(df)//2]); rec=Z['dp',s]['sub'][i]; x,d,_=batch(data[s],np.array([rec]),'cpu'); g=torch.Generator().manual_seed(1); x2=x+.05*torch.randn(x.shape,generator=g); info={'index':int(rec),'ecg_id':str(np.load(f'{H}/../cache/ptbxl.npz')['ids'][rec])}
fig,ax=plt.subplots(3,2,figsize=(7.2,4.4),sharex=True,sharey=True); t=np.arange(1000)/100
for r,(a,l) in enumerate(zip(A,L)):
    with torch.no_grad(): p=nets[a](x,d); c=torch.nn.functional.one_hot(p.argmax(1),9).float()
    b=[binned(gxi(nets[a],v,d,c).sum(1))[0].numpy() for v in (x,x2)]; rho=float(spear(torch.tensor(b[0])[None],torch.tensor(b[1])[None])[0]); info[a]=dict(pred=CLS[int(p.argmax())],rho=rho)
    for q,(v,w) in enumerate(zip((x,x2),b)):
        m=np.clip(w,0,None); m=m/(m.max()+1e-9); ax[r,q].imshow(m[None],aspect='auto',extent=(0,10,-1.2,1.8),cmap=matplotlib.colors.LinearSegmentedColormap.from_list('s',['#ffffff',COL['nodp']]),vmin=0,vmax=1.3,zorder=0); ax[r,q].plot(t,v[0,1].numpy(),color=INK,lw=.7); ax[r,q].tick_params(length=0)
        ax[r,q].set_ylim(-1.2,1.8)
    ax[r,0].set_ylabel(f'{l}\nLead II (mV)'); ax[r,1].text(9.9,1.5,'rank correlation %.2f'%rho,ha='right',fontsize=8,bbox=dict(facecolor='white',edgecolor='none',pad=1.5,alpha=.9))
ax[0,0].set_title('Original ECG'); ax[0,1].set_title('Same ECG + 0.05 mV noise'); [k.set_xlabel('Time (s)') for k in ax[2]]; fig.tight_layout(); done(fig,'fig4_saliency'); T['example']=info
json.dump(T,open(R+'manuscript_tables.json','w'),indent=1,default=float)
for k in('perf','class','pert','pert_ci','sub','example'): print(k,json.dumps(T[k],default=lambda v:float(v))[:2600])
print('miss',{s:{k:np.round(v,3).tolist() for k,v in m.items()} for s,m in T['miss'].items()})
