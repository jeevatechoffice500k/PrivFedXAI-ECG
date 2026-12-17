"""AUROC and grad x input stability only, for the already trained extra seeds (CPU)."""
import os,json; os.environ['EVDEV']='cpu'; os.environ['CUDA_VISIBLE_DEVICES']=''
import torch; torch.set_num_threads(6)
from evaluate import *
import evalseeds as S
data={s:load(s) for s in S.SITES}; out={}
for sd in (1,2,3,4):
    for a in ('nodp','dp','cam'):
        r=S.run(a,sd); p=f'{H}/../runs/{r}/ck.pt'
        c=torch.load(p,weights_only=False,map_location='cpu') if os.path.exists(p) else None
        if c is None or c['r']<40: print(r,'not trained'); continue
        net=Net(); net.load_state_dict(c['net']); o={}
        for s,D in data.items():
            te=np.arange(len(D['split'])) if s=='georgia' else np.where(D['split']==2)[0]; sub=np.sort(np.random.RandomState(0).permutation(te)[:2000]); g=torch.Generator().manual_seed(0); v=[]
            for j in range(0,len(sub),128):
                x,d,_=batch(D,sub[j:j+128],'cpu')
                with torch.no_grad(): k=torch.nn.functional.one_hot(net(x,d).argmax(1),9).float()
                b=binned(gxi(net,x,d,k).sum(1)); v.append(np.mean([spear(b,binned(gxi(net,x+.05*torch.randn(x.shape,generator=g),d,k).sum(1))) for _ in range(2)],0))
            o[s]=dict(auroc=auc(D['y'][te].numpy(),predict(net,D,te,'cpu'))[0],stab=float(np.concatenate(v).mean()))
        out[r]=o; print(r,{s:(round(q['auroc'],3),round(q['stab'],3)) for s,q in o.items()},flush=True); json.dump(out,open(H+'/../runs/quick_check.json','w'),indent=1)
print('DONE')
