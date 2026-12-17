"""Build per-client caches: X int16 (n,12,1000) uV @100 Hz, 0.5 Hz high-pass; y (n,9); demo (n,4); patient id; split."""
import io,os,re,sys,zipfile,ast,hashlib
import numpy as np,pandas as pd,scipy.io as sio
from scipy.signal import butter,sosfiltfilt,resample_poly
H=os.path.dirname(os.path.abspath(__file__)); D=H+'/../data'; C=H+'/../cache'
LEADS=['I','II','III','AVR','AVL','AVF','V1','V2','V3','V4','V5','V6']
CLS=['SR','AF_AFL','IAVB','LBBB','RBBB','PAC','PVC','SB','STach']
# NSR maps to PTB-XL "SR" (not NORM). AF and AFL are merged: Ningbo codes 0 AF / 7615 AFL.
SNO={426783006:0,164889003:1,164890007:1,270492004:2,164909002:3,733534002:3,59118001:4,713427006:4,284470004:5,63593006:5,427172004:6,17338001:6,426177001:7,427084000:8}
SCP={'SR':0,'AFIB':1,'AFLT':1,'1AVB':2,'CLBBB':3,'CRBBB':4,'PAC':5,'PVC':6,'SBRAD':7,'STACH':8}
SOS=butter(2,0.5,'high',fs=100,output='sos')
def finish(x):  # x mV (12,n)@100
    x=np.nan_to_num(x.astype(np.float64)); x=x[:,:1000]
    if x.shape[1]<200: return None
    x=sosfiltfilt(SOS,x,axis=1)
    if x.shape[1]<1000: x=np.pad(x,((0,0),(0,1000-x.shape[1])))
    if x.std()<1e-4: return None
    return np.clip(np.round(x*1000),-32000,32000).astype(np.int16)
def demo(age,sex):
    a=float(age) if age is not None and np.isfinite(age) and 0<age<=110 else None
    return [0 if a is None else (a-60)/20, 0 if sex is None else (1. if sex=='F' else -1.), a is None, sex is None]
def header(t):
    L=t.strip().splitlines(); h=L[0].split(); fs=float(h[2].split('/')[0]); leads=[];gain=[];base=[]
    for l in L[1:13]:
        p=l.split(); g=p[2].split('/')[0]; m=re.match(r'([\d.eE+-]+)(?:\((-?\d+)\))?',g)
        gain.append(float(m[1]) or 1000.); base.append(float(m[2] or 0)); leads.append(p[-1].upper())
    f={k.lower():v.strip() for k,v in re.findall(r'#\s*(\w+):\s*(.*)',t)}
    try: age=float(f.get('age','nan'))
    except ValueError: age=float('nan')
    s=f.get('sex','').lower(); sex={'m':'M','f':'F'}.get(s[:1])
    dx=[int(v) for v in re.findall(r'\d+',f.get('dx',''))]
    return fs,leads,np.array(gain),np.array(base),age,sex,dx
def wf(sig,h):
    fs,leads,g,b,*_=h; x=(sig.astype(np.float64)-b[:,None])/g[:,None]
    x=x[[leads.index(l) for l in LEADS]]
    if fs!=100: x=resample_poly(np.nan_to_num(x[:, :int(fs*10)]),100,int(fs),axis=1)
    return finish(x)
def lab(ix):
    y=np.zeros(9,np.uint8); y[list(set(ix))]=1; return y
def split(pid,seed=0):  # deterministic patient-level 70/10/20
    u=np.array([int(hashlib.md5(f'{seed}|{p}'.encode()).hexdigest()[:8],16)/2**32 for p in pid]); return np.where(u<.7,0,np.where(u<.8,1,2)).astype(np.uint8)
def save(name,X,Y,M,P,S=None,ids=None):
    P=np.array(P); S=split(P) if S is None else np.array(S,np.uint8)
    np.savez(f'{C}/{name}.npz',X=np.stack(X),y=np.stack(Y),demo=np.array(M,np.float32),pid=P,split=S,ids=np.array(ids))
    y=np.stack(Y); print(name,len(X),'split',np.bincount(S),'none-positive',int((y.sum(1)==0).sum()),dict(zip(CLS,y.sum(0).tolist())),flush=True)
def ptbxl():
    z=zipfile.ZipFile(D+'/ptbxl.zip'); nm={n.split('/',1)[1]:n for n in z.namelist() if '/' in n}
    df=pd.read_csv(io.BytesIO(z.read(nm['ptbxl_database.csv']))); X,Y,M,P,S,I=[],[],[],[],[],[]; bad=0
    for r in df.itertuples():
        h=header(z.read(nm[r.filename_lr+'.hea']).decode()); raw=np.frombuffer(z.read(nm[r.filename_lr+'.dat']),'<i2').reshape(-1,12).T
        x=wf(raw,h)
        if x is None: bad+=1; continue
        X.append(x); Y.append(lab([SCP[k] for k in ast.literal_eval(r.scp_codes) if k in SCP])); a=r.age
        M.append(demo(a if a<=110 else (90 if a==300 else None),'F' if r.sex==1 else 'M')); P.append(str(int(r.patient_id))); S.append(0 if r.strat_fold<=7 else 1 if r.strat_fold==8 else 2); I.append(str(r.ecg_id))
    print('ptbxl unreadable/flat',bad); save('ptbxl',X,Y,M,P,S,I)
def arr():
    z=zipfile.ZipFile(D+'/arr.zip'); out={'chapman':([],[],[],[],[]),'ningbo':([],[],[],[],[])}; bad=0
    for n in sorted(z.namelist()):
        if not n.endswith('.hea'): continue
        try:
            h=header(z.read(n).decode()); v=sio.loadmat(io.BytesIO(z.read(n[:-4]+'.mat')))['val']; x=wf(v,h)
        except Exception as e: bad+=1; print('bad',n,repr(e)[:80]); continue
        if x is None: bad+=1; continue
        i=os.path.basename(n)[:-4]; o=out['chapman' if int(i[2:])<=10646 else 'ningbo']
        o[0].append(x);o[1].append(lab([SNO[c] for c in h[6] if c in SNO]));o[2].append(demo(h[4],h[5]));o[3].append(i);o[4].append(i)
    print('arr bad',bad)
    for k,(X,Y,M,P,I) in out.items(): save(k,X,Y,M,P,None,I)
def loose(site,dirs):
    X,Y,M,P=[],[],[],[]; bad=0
    for d in dirs:
        if not os.path.isdir(f'{D}/{d}'): continue
        for f in sorted(os.listdir(f'{D}/{d}')):
            if not f.endswith('.hea'): continue
            p=f'{D}/{d}/{f[:-4]}'
            try: h=header(open(p+'.hea').read()); x=wf(sio.loadmat(p+'.mat')['val'],h)
            except Exception as e: bad+=1; continue
            if x is None: bad+=1; continue
            X.append(x);Y.append(lab([SNO[c] for c in h[6] if c in SNO]));M.append(demo(h[4],h[5]));P.append(f[:-4])
    print(site,'bad',bad)
    if X: save(site,X,Y,M,P,None,P)
if __name__=='__main__':
    for a in sys.argv[1:]: {'ptbxl':ptbxl,'arr':arr,'georgia':lambda:loose('georgia',['georgia']),'cpsc':lambda:loose('cpsc',['cpsc_2018','cpsc_2018_extra'])}[a]()
