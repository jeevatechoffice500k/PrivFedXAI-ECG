import os,sys,json,time; os.environ['EVDEV']='cpu'; os.environ['CUDA_VISIBLE_DEVICES']=''
import torch; torch.set_num_threads(6); import psutil
import evalseeds as S
data={s:S.load(s) for s in S.SITES}; P=S.H+'/../runs/'
for r in sys.argv[1:]:
    t=time.time(); chk=r.startswith('check:'); r=r.split(':')[-1]; f=P+r+'/eval.json'
    if chk: old=json.load(open(f)); os.rename(f,f+'.gpu')
    o=S.one(r,data); print(r,round(time.time()-t),'s commit MB',psutil.Process().memory_info().vms//2**20,flush=True)
    if chk:
        print('max |cpu-gpu| over all metrics:',max((abs(o[s][m]-old[s][m]),s,m) for s in o for m in o[s]),flush=True); os.replace(f+'.gpu',f)
