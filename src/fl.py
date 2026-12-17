"""Federated training with record-level DP-SGD at every client (Poisson sampling, per-client epsilon target).
method: dpfedavg | cam (CAM consistency + modality dropout)."""
import argparse,json,math,os,time,warnings,numpy as np,torch,torch.nn.functional as F
from math import lgamma,log,exp
from torch.func import functional_call,vmap,grad
from sklearn.metrics import roc_auc_score
from model import Net,cam
H=os.path.dirname(os.path.abspath(__file__)); DELTA=1e-5; ALPH=list(range(2,64))+[80,128,256,512]
def rdp(q,s,a):
    if q>=1: return a/(2*s*s)
    L=[lgamma(a+1)-lgamma(k+1)-lgamma(a-k+1)+k*log(q)+(a-k)*log(1-q)+(k*k-k)/(2*s*s) for k in range(a+1)]; m=max(L); return (m+log(sum(exp(v-m) for v in L)))/(a-1)
def eps_of(q,s,T): return min(T*rdp(q,s,a)+log((a-1)/a)-(log(DELTA)+log(a))/(a-1) for a in ALPH)
def sigma_for(e,q,T):
    lo,hi=.3,200
    for _ in range(40):
        m=(lo+hi)/2; lo,hi=(m,hi) if eps_of(q,m,T)>e else (lo,m)
    return hi
def load(n,dev='cuda'):
    z=np.load(f'{H}/../cache/{n}.npz'); m=f'{H}/../cache/{n}_X.npy'
    if not os.path.exists(m): np.save(m+'.tmp.npy',z['X']); os.replace(m+'.tmp.npy',m)
    with warnings.catch_warnings(): warnings.simplefilter('ignore'); X=torch.from_numpy(np.load(m,mmap_mode='r'))  # read-only, file-backed: no commit charge
    return dict(X=X,y=torch.from_numpy(z['y']).float(),d=torch.from_numpy(z['demo']),split=z['split'],pid=z['pid'])
def batch(D,i,dev): return (D['X'][i].to(dev,non_blocking=True).float()/1000).clamp(-5,5),D['d'][i].to(dev),D['y'][i].to(dev)
def predict(net,D,idx,dev,mask=None,nodemo=False):
    out=[]
    with torch.no_grad():
        for j in range(0,len(idx),512):
            x,d,_=batch(D,idx[j:j+512],dev)
            if mask is not None: x=x*mask[None,:,None]
            if nodemo: d=torch.tensor([0,0,1.,1.],device=dev).expand(len(d),4)
            out.append(torch.sigmoid(net(x,d)).cpu())
    return torch.cat(out).numpy()
def auc(y,p,minpos=10):
    a=[roc_auc_score(y[:,k],p[:,k]) if minpos<=y[:,k].sum()<=len(y)-minpos else np.nan for k in range(y.shape[1])]; return float(np.nanmean(a)),a
def main():
    A=argparse.ArgumentParser(); A.add_argument('--method',default='dpfedavg'); A.add_argument('--clients',default='ptbxl,chapman,ningbo,cpsc'); A.add_argument('--eps',type=float,default=5); A.add_argument('--rounds',type=int,default=40); A.add_argument('--plan_rounds',type=int,default=0)
    A.add_argument('--bs',type=int,default=512); A.add_argument('--lr',type=float,default=.5); A.add_argument('--clip',type=float,default=1.); A.add_argument('--lam',type=float,default=.5); A.add_argument('--seed',type=int,default=1); A.add_argument('--mb',type=int,default=64); A.add_argument('--tag',default=''); a=A.parse_args()
    dev='cuda'; torch.manual_seed(a.seed); np.random.seed(a.seed); run=f'{H}/../runs/{a.tag or a.method}'; os.makedirs(run,exist_ok=True)
    if os.path.exists(run+'/ck.pt') and torch.load(run+'/ck.pt',weights_only=False,map_location='cpu')['r']>=a.rounds: print(a.tag or a.method,'already trained'); return
    net=Net().to(dev); names=[n for n,_ in net.named_parameters()]; nodp=a.eps<=0; pr=a.plan_rounds or a.rounds
    C={}
    for n in a.clients.split(','):
        D=load(n); tr=np.where(D['split']==0)[0]; q=min(1,a.bs/len(tr)); st=max(1,round(len(tr)/a.bs)); s=0 if nodp else sigma_for(a.eps,q,st*pr); C[n]=dict(D=D,tr=tr,va=np.where(D['split']==1)[0],q=q,st=st,s=s); print(n,'train',len(tr),'q %.3f steps/round %d sigma %.3f'%(q,st,s),flush=True)
    json.dump(dict(vars(a),sigma={k:c['s'] for k,c in C.items()},n_train={k:len(c['tr']) for k,c in C.items()},params=sum(p.numel() for p in net.parameters())),open(run+'/config.json','w'),indent=1)
    def loss(p,x,d,y,g1,g2,u):
        if a.method=='dpfedavg': return F.binary_cross_entropy_with_logits(functional_call(net,p,(x[None],d[None])),y[None])
        # modality dropout: keep a random lead subset w.p. .3 (u[0]), hide demographics w.p. .3 (u[1])
        keep=(u[2:14]<.5).float(); keep=torch.where(keep.sum()<1,torch.ones_like(keep),keep); m=torch.where(u[0]<.3,keep,torch.ones_like(keep)); hid=torch.tensor([0.,0.,1.,1.],device=x.device); d=torch.where(u[1]<.3,hid,d)
        z,f=functional_call(net,p,((x*m[:,None])[None],d[None]),{'maps':True}); z2,f2=functional_call(net,p,((x*m[:,None]+.05*g1)[None],d[None]),{'maps':True})
        c=(y[None]+torch.sigmoid(z.detach())); w=p['h.weight']; A1,A2=cam(w,f,c)[0],cam(w,f2,c)[0]
        return F.binary_cross_entropy_with_logits(z,y[None])+a.lam*(1-F.cosine_similarity(A1-A1.mean(),A2-A2.mean(),0,1e-6))
    vg=vmap(grad(loss),in_dims=(None,0,0,0,0,None,0))
    ck=run+'/ck.pt'; r0=0; log_=[]; best=-1
    if os.path.exists(ck):
        s=torch.load(ck,weights_only=False); net.load_state_dict(s['net']); r0=s['r']; log_=s['log']; torch.set_rng_state(s['rng']); torch.cuda.set_rng_state(s['crng']); np.random.set_state(s['nrng']); print('resume round',r0)
    for r in range(r0,a.rounds):
        t0=time.time(); G={n:p.detach().clone() for n,p in net.named_parameters()}; acc={n:torch.zeros_like(p) for n,p in G.items()}; N=sum(len(c['tr']) for c in C.values()); lr=a.lr*(.5*(1+math.cos(math.pi*r/a.rounds))*.9+.1); cf=[]
        for n,c in C.items():
            P={k:v.clone() for k,v in G.items()}; mom={k:torch.zeros_like(v) for k,v in P.items()}
            for _ in range(c['st']):
                ix=c['tr'][np.random.rand(len(c['tr']))<c['q']]; S={k:torch.zeros_like(v) for k,v in P.items()}
                for j in range(0,len(ix),a.mb):
                    x,d,y=batch(c['D'],ix[j:j+a.mb],dev); g=vg(P,x,d,y,torch.randn_like(x),None,torch.rand(len(x),14,device=dev))
                    nr=torch.sqrt(sum(v.flatten(1).pow(2).sum(1) for v in g.values())); k_=(a.clip/(nr+1e-6)).clamp(max=1) if not nodp else torch.ones_like(nr); cf.append((nr>a.clip).float().mean().item())
                    for k in S: S[k]+=torch.einsum('b,b...->...',k_,g[k])
                for k in P:
                    if not nodp: S[k]+=c['s']*a.clip*torch.randn_like(S[k])
                    mom[k].mul_(.9).add_(S[k]/(c['q']*len(c['tr']))); P[k]-=lr*mom[k]
            for k in acc: acc[k]+=P[k]*len(c['tr'])/N
        with torch.no_grad():
            for n,p in net.named_parameters(): p.copy_(acc[n])
        v={n:auc(c['D']['y'][c['va']].numpy(),predict(net,c['D'],c['va'],dev))[0] for n,c in C.items()}; e={n:0 if nodp else eps_of(c['q'],c['s'],c['st']*(r+1)) for n,c in C.items()}
        row=dict(round=r+1,val=v,mean_val=float(np.mean(list(v.values()))),eps_spent=max(e.values()),clipped=float(np.mean(cf)),sec=time.time()-t0,lr=lr); log_.append(row); json.dump(log_,open(run+'/log.json','w'),indent=1)
        torch.save(dict(net=net.state_dict(),r=r+1,log=log_,rng=torch.get_rng_state(),crng=torch.cuda.get_rng_state(),nrng=np.random.get_state()),ck+'.tmp'); os.replace(ck+'.tmp',ck)
        print(f"r{r+1} val {row['mean_val']:.4f} "+' '.join(f'{k}={x:.3f}' for k,x in v.items())+f" eps {row['eps_spent']:.2f} clipped {row['clipped']:.2f} {row['sec']:.0f}s",flush=True)
if __name__=='__main__': main()
