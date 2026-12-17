"""Test-set performance, explanation metrics and missing-input robustness for finished runs.
Stability is measured with grad x input, which is NOT the quantity the method regularises (CAM is reported separately)."""
import json,sys,os,numpy as np,torch
from scipy.signal import find_peaks,butter,sosfiltfilt
from sklearn.metrics import f1_score
from model import Net,cam
from fl import load,predict,auc,batch
H=os.path.dirname(os.path.abspath(__file__)); dev=os.environ.get('EVDEV','cuda')
LE={'12':range(12),'6':range(6),'4':[0,1,2,7],'3':[0,1,7],'2':[0,1]}
def mask(k): m=torch.zeros(12,device=dev); m[list(LE[k])]=1; return m
def gxi(net,x,d,c):
    x=x.clone().requires_grad_(True); g,=torch.autograd.grad((net(x,d)*c).sum(),x); return (g*x).detach()
def binned(a,b=50): return a.reshape(len(a),b,-1).sum(2)      # 50 bins of 200 ms
def spear(a,b):
    r=lambda v:v.argsort(1).argsort(1).float(); a,b=r(a),r(b); a=a-a.mean(1,True); b=b-b.mean(1,True); return ((a*b).sum(1)/(a.norm(dim=1)*b.norm(dim=1)+1e-9)).cpu().numpy()
SOS=butter(2,[5,20],'band',fs=100,output='sos')
def qrs(x):  # rough QRS mask from summed band-passed energy; +-60 ms round each peak
    M=np.zeros((len(x),1000),bool)
    for i,v in enumerate(x):
        e=(sosfiltfilt(SOS,v,axis=1)**2).sum(0); e=np.convolve(e,np.ones(9)/9,'same'); p,_=find_peaks(e,distance=30,height=.25*np.percentile(e,99))
        for q in p: M[i,max(0,q-6):q+7]=1
    return M
def explain(net,D,idx,seed=0):
    g=torch.Generator(device=dev).manual_seed(seed); R={k:[] for k in('stab_gxi','stab_cam','del','ins','rand_del','qrs_ratio')}; w=net.h.weight
    for j in range(0,len(idx),128):
        x,d,_=batch(D,idx[j:j+128],dev); n=len(x)
        with torch.no_grad(): z,f=net(x,d,maps=True)
        c=torch.nn.functional.one_hot(z.argmax(1),z.shape[1]).float(); a=gxi(net,x,d,c); s=binned(a.sum(1)); cm=cam(w,f,c).detach(); sg=[];sc=[]
        for _ in range(5):
            x2=x+.05*torch.randn(x.shape,device=dev,generator=g); sg.append(spear(s,binned(gxi(net,x2,d,c).sum(1))))
            with torch.no_grad(): sc.append(spear(cm,cam(w,net(x2,d,maps=True)[1],c)))
        R['stab_gxi'].append(np.mean(sg,0)); R['stab_cam'].append(np.mean(sc,0))
        def curve(order,ins):
            rk=order.argsort(1); o=[]
            with torch.no_grad():
                for k in range(0,51,5):
                    keep=(rk<k) if ins else (rk>=k); o.append((torch.sigmoid(net(x*keep.float().repeat_interleave(20,1)[:,None],d))*c).sum(1))
            return torch.stack(o).mean(0).cpu().numpy()
        o=s.argsort(1,descending=True); R['del'].append(curve(o,False)); R['ins'].append(curve(o,True)); R['rand_del'].append(curve(torch.rand(n,50,device=dev,generator=g).argsort(1),False))
        M=qrs(x.cpu().numpy()); e=a.abs().sum(1).cpu().numpy(); fr=M.mean(1); R['qrs_ratio'].append(np.where(fr>0,(e*M).sum(1)/(e.sum(1)+1e-9)/np.maximum(fr,1e-9),np.nan))
    R={k:np.concatenate(v) for k,v in R.items()}; R['faith_gain']=R['rand_del']-R['del']; return R
def boot(v,pid,B=1000,seed=0):  # patient-level bootstrap CI of a mean
    ok=np.isfinite(v); v=v[ok]; _,u=np.unique(pid[ok],return_inverse=True); s=np.bincount(u,v); n=np.bincount(u); r=np.random.RandomState(seed); b=[s[i].sum()/n[i].sum() for i in (r.randint(0,len(s),len(s)) for _ in range(B))]; return [float(v.mean()),*np.percentile(b,[2.5,97.5]).tolist()]
def main(runs,sites,nx=2000):
    out={}; nets={}
    for r in runs: nets[r]=Net().to(dev); nets[r].load_state_dict(torch.load(f'{H}/../runs/{r}/ck.pt',weights_only=False)['net']); nets[r].eval()
    for s in sites:
        D=load(s); ext=s=='georgia'; te=np.arange(len(D['split'])) if ext else np.where(D['split']==2)[0]; va=None if ext else np.where(D['split']==1)[0]; y=D['y'][te].numpy(); sub=np.sort(np.random.RandomState(0).permutation(te)[:nx]); E={}; P={}
        for r,net in nets.items():
            o={'n_test':len(te)}; p=P[r]=predict(net,D,te,dev); o['auroc'],o['auroc_per_class']=auc(y,p)
            if va is not None:
                pv=predict(net,D,va,dev); yv=D['y'][va].numpy(); th=np.array([max(np.linspace(.02,.9,45),key=lambda t:f1_score(yv[:,k],pv[:,k]>t,zero_division=0)) for k in range(9)]); ok=y.sum(0)>=10; o['macro_f1']=float(np.mean([f1_score(y[:,k],p[:,k]>th[k],zero_division=0) for k in range(9) if ok[k]]))
            o['missing']={f'{k}_leads':auc(y,predict(net,D,te,dev,mask(k)))[0] for k in LE}; o['missing']['no_demographics']=auc(y,predict(net,D,te,dev,nodemo=True))[0]
            E[r]=explain(net,D,sub); o['explain']={k:boot(v,D['pid'][sub]) for k,v in E[r].items()}; out[f'{s}/{r}']=o
            print(s,r,'AUROC %.4f'%o['auroc'],{k:round(v[0],3) for k,v in o['explain'].items()},{k:round(v,3) for k,v in o['missing'].items()},flush=True)
        if len(runs)==2:
            a,b=runs; rs=np.random.RandomState(0); _,u=np.unique(D['pid'][te],return_inverse=True); G=[np.where(u==i)[0] for i in range(u.max()+1)] if u.max()+1<len(u) else None; d=[]
            for _ in range(300):
                i=rs.randint(0,len(te),len(te)) if G is None else np.concatenate([G[k] for k in rs.randint(0,len(G),len(G))]); d.append(auc(y[i],P[b][i])[0]-auc(y[i],P[a][i])[0])
            out[f'{s}/diff']={'auroc':[out[f'{s}/{b}']['auroc']-out[f'{s}/{a}']['auroc'],*np.percentile(d,[2.5,97.5]).tolist()],**{k:boot(E[b][k]-E[a][k],D['pid'][sub]) for k in E[a]}}; print(s,'diff',json.dumps(out[f'{s}/diff']),flush=True)
    json.dump(out,open(f'{H}/../runs/results.json','w'),indent=1)
if __name__=='__main__': main(sys.argv[1].split(','),sys.argv[2].split(','))
