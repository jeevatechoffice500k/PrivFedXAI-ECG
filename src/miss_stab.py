"""Seed-1 stability (grad x input, 0.05 mV noise) when leads or demographics are missing at test time (CPU)."""
import os,json; os.environ['EVDEV']='cpu'; os.environ['CUDA_VISIBLE_DEVICES']=''
import torch; torch.set_num_threads(6)
from evaluate import *
out={}; nets={}
for a,r in (('nodp','nodp_s1'),('dp','full_dpfedavg'),('cam','full_cam')): nets[a]=Net(); nets[a].load_state_dict(torch.load(f'{H}/../runs/{r}/ck.pt',weights_only=False,map_location='cpu')['net'])
for s in ('ptbxl','chapman','ningbo','georgia'):
    D=load(s); te=np.arange(len(D['split'])) if s=='georgia' else np.where(D['split']==2)[0]; sub=np.sort(np.random.RandomState(0).permutation(te)[:2000]); out[s]={}
    for k in ('12','6','4','3','2','nodemo'):
        m=mask('12' if k=='nodemo' else k)[None,:,None]; out[s][k]=[]
        for a,net in nets.items():
            g=torch.Generator().manual_seed(1); v=[]
            for j in range(0,len(sub),128):
                x,d,_=batch(D,sub[j:j+128],'cpu'); d=torch.tensor([0,0,1.,1.]).expand(len(d),4) if k=='nodemo' else d
                with torch.no_grad(): c=torch.nn.functional.one_hot(net(x*m,d).argmax(1),9).float()
                b=binned(gxi(net,x*m,d,c).sum(1)); v.append(np.mean([spear(b,binned(gxi(net,(x+.05*torch.randn(x.shape,generator=g))*m,d,c).sum(1))) for _ in range(2)],0))
            out[s][k].append(float(np.concatenate(v).mean()))
        print(s,k,np.round(out[s][k],3),flush=True)
    json.dump(out,open(H+'/../runs/missing_stability.json','w'),indent=1)
print('DONE')
