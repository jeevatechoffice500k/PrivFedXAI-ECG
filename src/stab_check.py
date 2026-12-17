"""Stability of grad x input under perturbations, including kinds the method never trained on."""
import json,numpy as np,torch
from evaluate import *
P={'noise .05 (trained)':lambda x,g:x+.05*torch.randn(x.shape,device=dev,generator=g),'noise .02':lambda x,g:x+.02*torch.randn(x.shape,device=dev,generator=g),'noise .10':lambda x,g:x+.10*torch.randn(x.shape,device=dev,generator=g),
 'baseline wander .1mV .3Hz':lambda x,g:x+.1*torch.sin(2*np.pi*.3*torch.arange(1000,device=dev)/100+6.283*torch.rand((len(x),12,1),device=dev,generator=g)),
 'lead gain +-10%':lambda x,g:x*(1+.1*(2*torch.rand((len(x),12,1),device=dev,generator=g)-1))}
out={}
for s in ('ptbxl','chapman','ningbo','georgia'):
    D=load(s); te=np.arange(len(D['split'])) if s=='georgia' else np.where(D['split']==2)[0]; sub=np.sort(np.random.RandomState(0).permutation(te)[:2000]); R={}
    for r in ('full_dpfedavg','full_cam'):
        net=Net().to(dev); net.load_state_dict(torch.load(f'{H}/../runs/{r}/ck.pt',weights_only=False)['net'])
        for k,f in P.items():
            g=torch.Generator(device=dev).manual_seed(1); v=[]
            for j in range(0,len(sub),128):
                x,d,_=batch(D,sub[j:j+128],dev)
                with torch.no_grad(): c=torch.nn.functional.one_hot(net(x,d).argmax(1),9).float()
                a=binned(gxi(net,x,d,c).sum(1)); v.append(np.mean([spear(a,binned(gxi(net,f(x,g),d,c).sum(1))) for _ in range(3)],0))
            R[r,k]=np.concatenate(v)
    for k in P:
        df=boot(R['full_cam',k]-R['full_dpfedavg',k],D['pid'][sub]); out[f'{s}/{k}']=[float(R['full_dpfedavg',k].mean()),float(R['full_cam',k].mean()),*df]; print(s,k,np.round(out[f'{s}/{k}'],3),flush=True)
json.dump(out,open(H+'/../runs/stability_check.json','w'),indent=1)
