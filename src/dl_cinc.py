"""Georgia then CPSC from physionet.org, file by file, in a fixed random order (so a partial
download is a random sample). Resumable."""
import os,random,sys,threading,time,queue,requests
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data'); B='https://physionet.org/files/challenge-2021/1.0.3/training/'
def get(s,u,n=8):
    for k in range(n):
        try:
            r=s.get(u,timeout=(20,60))
            if r.status_code==200: return r.content
            if r.status_code==404: return None
        except requests.RequestException: pass
        time.sleep(2+3*k)
    return None
def run(site,ng,W=4):
    s=requests.Session(); o=os.path.join(D,site); os.makedirs(o,exist_ok=True); L=os.path.join(o,'RECORDS.all')
    if not os.path.exists(L):
        recs=[]
        for g in range(1,ng+1):
            r=get(s,f'{B}{site}/g{g}/RECORDS')
            if r: recs+=[f'g{g}/{x}' for x in r.decode().split()]
            else: print('missing list',site,g,flush=True)
        open(L,'w').write('\n'.join(sorted(recs)))
    recs=open(L).read().split(); random.Random(1).shuffle(recs); print(site,len(recs),'records',flush=True)
    q=queue.Queue(); [q.put(r) for r in recs]; n=[0,0]; t0=time.time()
    def w():
        s=requests.Session()
        while True:
            try: r=q.get_nowait()
            except queue.Empty: return
            p=os.path.join(o,r.split('/')[1])
            if os.path.exists(p+'.hea') and os.path.exists(p+'.mat'): n[0]+=1; continue
            m=get(s,f'{B}{site}/{r}.mat'); h=m and get(s,f'{B}{site}/{r}.hea')
            if h:
                open(p+'.mat','wb').write(m); open(p+'.hea','wb').write(h); n[0]+=1
            else: n[1]+=1
            if (n[0]+n[1])%100==0: print(site,f'ok {n[0]} fail {n[1]} of {len(recs)} {n[0]/(time.time()-t0):.2f} rec/s',flush=True)
    T=[threading.Thread(target=w) for _ in range(W)]; [t.start() for t in T]; [t.join() for t in T]; print(site,'DONE',n,flush=True)
run('georgia',11); run('cpsc_2018',7); run('cpsc_2018_extra',4)
