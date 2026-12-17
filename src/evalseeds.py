"""Evaluate every finished run of the 3 arms x 5 seeds (one json per run, resumable), then paired statistics across seeds."""
import json,os,sys,numpy as np,torch
from scipy import stats
from sklearn.metrics import f1_score
import evaluate as E
from evaluate import H,dev,Net,load,predict,auc,mask,explain,LE
ARMS={'nodp':'nodp','dp':'full_dpfedavg','cam':'full_cam'}; SITES=('ptbxl','chapman','ningbo','georgia')
def run(a,s): return ARMS[a] if (a!='nodp' and s==1) else f'{ARMS[a]}_s{s}'
def one(r,data):
    out=f'{H}/../runs/{r}/eval.json'; ck=f'{H}/../runs/{r}/ck.pt'
    if os.path.exists(out): return json.load(open(out))
    if not os.path.exists(ck): return None
    c=torch.load(ck,weights_only=False,map_location='cpu')
    if c['r']<40: return None
    net=Net().to(dev); net.load_state_dict(c['net']); o={}
    for s,D in data.items():
        ext=s=='georgia'; te=np.arange(len(D['split'])) if ext else np.where(D['split']==2)[0]; y=D['y'][te].numpy(); p=predict(net,D,te,dev); q=dict(auroc=auc(y,p)[0])
        if not ext:
            va=np.where(D['split']==1)[0]; pv=predict(net,D,va,dev); yv=D['y'][va].numpy(); f=[]
            for k in range(9):
                if y[:,k].sum()>=10:
                    t=max(np.linspace(.02,.9,45),key=lambda t:f1_score(yv[:,k],pv[:,k]>t,zero_division=0)); f.append(f1_score(y[:,k],p[:,k]>t,zero_division=0))
            q['macro_f1']=float(np.mean(f))
        for k in ('6','4','3','2'): q[f'auroc_{k}lead']=auc(y,predict(net,D,te,dev,mask(k)))[0]
        sub=np.sort(np.random.RandomState(0).permutation(te)[:2000]); q.update({k:float(np.nanmean(v)) for k,v in explain(net,D,sub).items() if k in('stab_gxi','stab_cam','faith_gain','qrs_ratio')}); o[s]=q
    json.dump(o,open(out,'w'),indent=1); print('evaluated',r,flush=True); return o
def main():
    data={s:load(s) for s in SITES}; R={(a,s):one(run(a,s),data) for s in range(1,6) for a in ARMS}
    miss=[k for k,v in R.items() if v is None]; print('missing runs:',miss); out={}
    for site in SITES:
        for m in R[('dp',1)][site]:
            v={a:{s:R[a,s][site][m] for s in range(1,6) if R[a,s]} for a in ARMS}; row={a:[float(np.mean(list(x.values()))),float(np.std(list(x.values()),ddof=1)) if len(x)>1 else None] for a,x in v.items() if x}
            for n,(a,b) in {'cam-dp':('cam','dp'),'dp-nodp':('dp','nodp')}.items():
                d=np.array([v[a][s]-v[b][s] for s in v[a] if s in v[b]])
                if len(d)>1: h=stats.t.ppf(.975,len(d)-1)*d.std(ddof=1)/len(d)**.5; row[n]=dict(mean=float(d.mean()),ci=[float(d.mean()-h),float(d.mean()+h)],p=float(stats.ttest_1samp(d,0).pvalue),same_sign=int(max((d>0).sum(),(d<0).sum())),n=len(d))
            out[f'{site}/{m}']=row
            f=lambda a:'%.3f±%.3f'%(row[a][0],row[a][1] or 0) if a in row else '-'; g=lambda n:'%+.3f [%+.3f,%+.3f] p=%.4f %d/%d'%(row[n]['mean'],*row[n]['ci'],row[n]['p'],row[n]['same_sign'],row[n]['n']) if n in row else '-'
            print(f"{site:8s}{m:13s} nodp {f('nodp')} dp {f('dp')} cam {f('cam')} | cam-dp {g('cam-dp')} | dp-nodp {g('dp-nodp')}")
    json.dump(out,open(H+'/../runs/results_5seeds.json','w'),indent=1)
if __name__=='__main__': main()
