"""Resumable ranged download of the two PhysioNet S3 zips. PTB-XL: only records100 + csv ranges
are fetched into a full-length file, so zipfile can open it normally."""
import json,os,queue,sys,threading,time,zipfile,io
import requests
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data'); CH=4*1024*1024
B='https://physionet-open.s3.amazonaws.com/'
JOBS=[('ptbxl.zip',B+'ptb-xl/ptb-xl-1.0.3.zip',lambda n:'records100' in n or n.endswith('.csv')),
      ('arr.zip',B+'ecg-arrhythmia/ecg-arrhythmia-1.0.0.zip',None)]
def rng(s,u,a,b):
    for k in range(200):
        try:
            r=s.get(u,headers={'Range':f'bytes={a}-{b-1}'},timeout=(15,40))
            if r.status_code==206 and len(r.content)==b-a: return r.content
        except requests.RequestException: pass
        time.sleep(min(30,1+k))
    raise RuntimeError('range failed')
def run(name,u,keep,W=24):
    s=requests.Session(); size=int(s.head(u,timeout=30).headers['Content-Length'])
    out=os.path.join(D,name); st=out+'.state'
    if not os.path.exists(out):
        with open(out,'wb') as f: f.truncate(size)
    done=set(json.load(open(st))) if os.path.exists(st) else set()
    n=(size+CH-1)//CH; lock=threading.Lock(); t0=time.time(); got=[0]
    def fetch(ids):
        q=queue.Queue(); [q.put(i) for i in ids if i not in done]; tot=q.qsize()
        def w():
            s=requests.Session()
            while True:
                try: i=q.get_nowait()
                except queue.Empty: return
                b=rng(s,u,i*CH,min(size,(i+1)*CH))
                with lock:
                    with open(out,'r+b') as f: f.seek(i*CH); f.write(b)
                    done.add(i); json.dump(sorted(done),open(st,'w')); got[0]+=len(b)
                    if len(done)%10==0: print(name,f'left {q.qsize()}/{tot} chunks, {got[0]/(time.time()-t0)/1e6:.2f} MB/s',flush=True)
        T=[threading.Thread(target=w) for _ in range(W)]; [t.start() for t in T]; [t.join() for t in T]
    if keep:
        fetch(range(max(0,n-6),n))   # central directory
        infos=sorted(zipfile.ZipFile(out).infolist(),key=lambda z:z.header_offset)
        ends=[z.header_offset for z in infos[1:]]+[size]; need=set()
        for z,e in zip(infos,ends):
            if keep(z.filename): need|=set(range(z.header_offset//CH,(e-1)//CH+1))
        print(name,'need',len(need)*CH/1e9,'GB of',size/1e9,flush=True); fetch(sorted(need))
    else: fetch(range(n))
    open(out+'.ok','w').write('ok'); print(name,'DONE',flush=True)
for j in JOBS:
    if not os.path.exists(os.path.join(D,j[0]+'.ok')): run(*j)
