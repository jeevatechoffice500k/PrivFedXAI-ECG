import os; os.environ['EVDEV']='cpu'; os.environ['CUDA_VISIBLE_DEVICES']=''
import torch; torch.set_num_threads(6)
from evaluate import *
from evalseeds import run
from sklearn.metrics import roc_auc_score
S=('ptbxl','chapman','ningbo','georgia'); D={s:load(s) for s in S}; te={s:np.arange(len(D[s]['split'])) if s=='georgia' else np.where(D[s]['split']==2)[0] for s in S}; y=np.concatenate([D[s]['y'][te[s]].numpy() for s in S]); out={}
for k in (1,2,3):
    for a in ('nodp','dp','cam'):
        n=Net(); n.load_state_dict(torch.load(f'{H}/../runs/{run(a,k)}/ck.pt',weights_only=False,map_location='cpu')['net']); p=np.concatenate([predict(n,D[s],te[s],'cpu') for s in S]); out[f'{a}{k}']=[float(roc_auc_score(y[:,c],p[:,c])) for c in range(9)]; print(a,k,np.round(out[f'{a}{k}'],3),flush=True)
json.dump(out,open(H+'/../runs/class_seeds.json','w'))
