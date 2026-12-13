"""Full-pipeline permutation null for Table 3 (retrained column) and Figure 3 (blue markers).

For each shuffle of which trial positions carry which shape (one shuffle shared by all participants),
the whole final system of stage 16 is rerun: hierarchical logistic regression with the nested choice of
feature set (main, THINGS, combined) made on training people only, every other training person left out.
Reads results/30_order_timing_controls/cache/refit_job.pkl written by controls.py.
Usage: python nested_null.py [n_shuffles]   (default 100)
"""
import numpy as np,pickle,json,os,sys,time,warnings;warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from joblib import Parallel,delayed
CL=['cone','cube','sphere','pyramid','cylinder'];CURVED={'sphere','cylinder','cone'};POINTED={'cone','pyramid'}
ATTR=np.array([[c in CURVED for c in CL],[c in POINTED for c in CL]],float)
FS=['main','THINGS','combined']
def hier_pred(Xtr,ytr,Xte):
    sc=StandardScaler().fit(Xtr);Xs=sc.transform(Xtr);Xt=sc.transform(Xte)
    c5=LogisticRegression(C=0.01,max_iter=2000).fit(Xs,ytr);L=np.log(c5.predict_proba(Xt)[:,[list(c5.classes_).index(q) for q in CL]]+1e-9)
    for k,S in enumerate([CURVED,POINTED]):
        cb=LogisticRegression(C=0.01,max_iter=2000,class_weight='balanced').fit(Xs,np.array([v in S for v in ytr]));pb=cb.predict_proba(Xt)[:,1]
        L+=np.log(np.where(ATTR[k][None]==1,pb[:,None],1-pb[:,None])+1e-9)
    return np.array(CL)[L.argmax(1)]
def seq_for(R):
    s={}
    for n in R:
        for p,y in zip(R[n]['pos'],R[n]['y']): s.setdefault(int(p),y)
    return s
def nested_acc(R,RT,perm,seq):
    """Full final pipeline (inner choice of feature set on training people only, every other training person left out) under a relabelling of trial positions shared by all people."""
    names=[n for n in R if n in RT];mp=dict(zip(sorted(seq),perm))
    lab={n:np.array([seq[mp[int(p)]] for p in R[n]['pos']]) for n in names}
    labt={n:np.array([seq[mp[int(p)]] for p in RT[n]['pos']]) for n in names}
    acc=[]
    for te in names:
        tr=[m for m in names if m!=te];sc={}
        for f in FS:
            sc[f]=np.mean([np.mean(hier_pred(np.vstack([R[m][f] for m in tr if m!=v]),np.concatenate([lab[m] for m in tr if m!=v]),RT[v][f])==labt[v]) for v in tr[::2]])
        best=max(sc,key=sc.get)
        acc.append(np.mean(hier_pred(np.vstack([R[m][best] for m in tr]),np.concatenate([lab[m] for m in tr]),RT[te][best])==labt[te]))
    return float(np.mean(acc))
if __name__=='__main__':
    BASE=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','results','30_order_timing_controls')
    JOB=pickle.load(open(os.path.join(BASE,'cache','refit_job.pkl'),'rb'))
    keys=[k for k in JOB if 'beep' not in k]
    NP=int(sys.argv[1]) if len(sys.argv)>1 else 100;out_f=os.path.join(BASE,'nested_null.json')
    OUT=json.load(open(out_f)) if os.path.exists(out_f) else {}
    rng=np.random.default_rng(2026)
    for k in keys:
        j=JOB[k];R=j['Rr'];RT=j['Rt'] or R;seq=seq_for(RT)
        if k not in OUT:
            t=time.time();OUT[k]=dict(obs=nested_acc(R,RT,np.array(sorted(seq)),seq),null=[]);print(k,'obs',round(OUT[k]['obs'],4),'sec',round(time.time()-t,1),flush=True)
            json.dump(OUT,open(out_f,'w'))
    while min(len(OUT[k]['null']) for k in keys)<NP:  # resumable: progress is saved after every 10 shuffles
        for k in keys:
            if len(OUT[k]['null'])>=NP: continue
            j=JOB[k];R=j['Rr'];RT=j['Rt'] or R;seq=seq_for(RT)
            r=np.random.default_rng(1000+len(OUT[k]['null'])+hash(k)%1000)
            perms=[r.permutation(sorted(seq)) for _ in range(10)]
            OUT[k]['null']+=Parallel(n_jobs=2)(delayed(nested_acc)(R,RT,p,seq) for p in perms)
            json.dump(OUT,open(out_f,'w'))
        print({k[:22]:len(OUT[k]['null']) for k in keys},time.strftime('%H:%M:%S'),flush=True)
    for k in keys:
        nl=np.array(OUT[k]['null']);print(k,'obs',round(OUT[k]['obs'],4),'p',round((1+np.sum(nl>=OUT[k]['obs']-1e-12))/(1+len(nl)),4),'n',len(nl))
