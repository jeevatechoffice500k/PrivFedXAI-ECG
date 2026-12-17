"""Seed-1 predictions and per-record explanation values for all three arms (CPU). Saves raw values; tables are derived later."""
import os; os.environ['EVDEV']='cpu'; os.environ['CUDA_VISIBLE_DEVICES']=''
import torch; torch.set_num_threads(6)
from evaluate import *
W=H+'/../runs/extra'; os.makedirs(W,exist_ok=True); n_=lambda s:(lambda x,g:x+s*torch.randn(x.shape,generator=g))
PT={'noise05':n_(.05),'noise02':n_(.02),'noise10':n_(.10),'wander':lambda x,g:x+.1*torch.sin(2*np.pi*.3*torch.arange(1000)/100+6.283*torch.rand((len(x),12,1),generator=g)),'gain':lambda x,g:x*(1+.1*(2*torch.rand((len(x),12,1),generator=g)-1))}
for arm,r in (('nodp','nodp_s1'),('dp','full_dpfedavg'),('cam','full_cam')):
    net=Net(); net.load_state_dict(torch.load(f'{H}/../runs/{r}/ck.pt',weights_only=False,map_location='cpu')['net'])
    for s in ('ptbxl','chapman','ningbo','georgia'):
        f=f'{W}/{arm}_{s}.npz'
        if os.path.exists(f): continue
        D=load(s); sp=D['split']; te=np.arange(len(sp)) if s=='georgia' else np.where(sp==2)[0]; va=np.where(sp==1)[0]; sub=np.sort(np.random.RandomState(0).permutation(te)[:2000]); o={k:[] for k in PT}; g=torch.Generator().manual_seed(1)
        for j in range(0,len(sub),128):
            x,d,_=batch(D,sub[j:j+128],'cpu')
            with torch.no_grad(): c=torch.nn.functional.one_hot(net(x,d).argmax(1),9).float()
            a=binned(gxi(net,x,d,c).sum(1))
            for k,p in PT.items(): o[k].append(np.mean([spear(a,binned(gxi(net,p(x,g),d,c).sum(1))) for _ in range(2)],0))
        np.savez(f,p=predict(net,D,te,'cpu'),y=D['y'][te].numpy(),demo=D['d'][te].numpy(),pid=D['pid'][te],te=te,sub=sub,pv=predict(net,D,va,'cpu') if s!='georgia' else 0,yv=D['y'][va].numpy(),**{k:np.concatenate(v) for k,v in o.items()}); print(arm,s,flush=True)
print('DONE')
