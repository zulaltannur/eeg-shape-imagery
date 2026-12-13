"""Order and timing controls, alpha controls, geometry controls and the Block 1 program check
(stage 30; revised manuscript: Methods "Controls for stimulus order and timing", Results A1-A4, B, C3, D1,
Table 3, Figures 3, 7 and 9, Supplementary Table S1).

This file is the analysis as it was run: interactive steps executed in order in one Python session.
Run it from this folder with the dataset unpacked at the repository root (data/, results/, participants/,
experiment/, figures/). Outputs go to results/30_order_timing_controls/ and intermediate files to its cache/.
The exploratory checks between the main steps are kept so that every reported number can be traced.
Figure styling uses the small local helpers in figure_helpers.py.
"""
import os, sys, pathlib
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.path.join(HERE, '..', '..'))
RES = os.path.join(R, 'results')
CACHE = os.path.join(RES, '30_order_timing_controls', 'cache')
os.makedirs(CACHE, exist_ok=True)
os.chdir(RES)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(R, 'src'))
import participant_order  # original participant order (see src/participant_order.py)

# %% ---- step 0 ----
import os,sys,pickle,numpy as np
print(os.getcwd(), os.path.exists(R))
for m in ['mne','sklearn','scipy','pandas','openpyxl','fooof','specparam']:
    try: __import__(m); print(m,'ok')
    except Exception as e: print(m,'MISSING')
F=pickle.load(open(f'{R}/data/derived/06_features/feats.pkl','rb'))
print(len(F), list(F)[:5]); n0=list(F)[0]; print({k:(v['X'].shape) for k,v in F[n0].items()})
print(F[n0]['B1_img']['pos'], F[n0]['B1_img']['y'])

# %% ---- step 1 ----
import mne,glob,pandas as pd,numpy as np;mne.set_log_level('ERROR')
D=R+'/data/clean_epochs'
for f in ['epo/P23_block1_sound_and_imagery-epo.fif','epo3/'+os.path.basename(glob.glob(D+'/epo3/P23*')[0]),'epo/P15_block2_touch-epo.fif','epo/P15_block2_imagery-epo.fif',os.path.basename(glob.glob(D+'/epo2/P15*touch*')[0]),'epo/P07_block3_visual_perception-epo.fif','epo/P07_block3_imagery-epo.fif']:
    p=f if f.startswith('epo') else 'epo2/'+f
    e=mne.read_epochs(f'{D}/{p}',preload=False)
    print(p, len(e), e.tmin, e.tmax, e.info['sfreq']); 
print(e.metadata.head(3).to_string())
print(sorted(os.listdir(D+'/epo3'))[:5], len(os.listdir(D+'/epo3')))
print(mne.read_epochs(glob.glob(D+'/epo3/P23*')[0],preload=False).metadata.head(3).to_string())

# %% ---- step 2 ----
import numpy as np,pickle,json,warnings,pandas as pd;warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
os.makedirs('30_order_timing_controls',exist_ok=True)
CL=['cone','cube','sphere','pyramid','cylinder'];CURVED={'sphere','cylinder','cone'};POINTED={'cone','pyramid'}
ATTR=np.array([[c in CURVED for c in CL],[c in POINTED for c in CL]],float)
def z(X):return (X-X.mean(0))/(X.std(0)+1e-9)
def hier_fit_pred(Xtr,ytr,Xte,classes=CL):
    sc=StandardScaler().fit(Xtr);Xs=sc.transform(Xtr);Xt=sc.transform(Xte)
    c5=LogisticRegression(C=0.01,max_iter=2000).fit(Xs,ytr);L=np.log(c5.predict_proba(Xt)[:,[list(c5.classes_).index(q) for q in classes]]+1e-9)
    for k,S in enumerate([CURVED,POINTED]):
        cb=LogisticRegression(C=0.01,max_iter=2000,class_weight='balanced').fit(Xs,np.array([v in S for v in ytr]));pb=cb.predict_proba(Xt)[:,1]
        L+=np.log(np.where(ATTR[k][None]==1,pb[:,None],1-pb[:,None])+1e-9)
    return np.array(classes)[L.argmax(1)]
def flat_fit_pred(Xtr,ytr,Xte):
    sc=StandardScaler().fit(Xtr);c=LogisticRegression(C=0.01,max_iter=2000).fit(sc.transform(Xtr),ytr);return c.predict(sc.transform(Xte)),c
def loso(D,fp=hier_fit_pred,Dtest=None):
    Dt=Dtest or D;names=[n for n in D if n in Dt];pred={}
    for te in names:
        tr=[m for m in names if m!=te]
        pred[te]=fp(np.vstack([D[m]['X'] for m in tr]),np.concatenate([D[m]['y'] for m in tr]),Dt[te]['X'])
    return pred
def acc(pred,D):return float(np.mean([np.mean(pred[n]==D[n]['y']) for n in pred]))
# same-order permutation (as stage 16 sig.py): shuffle which position carries which label, shared across people
SEQ={}
def seq_for(D):
    s={}
    for n in D:
        for p,y in zip(D[n]['pos'],D[n]['y']): s.setdefault(int(p),y)
    return s
def perm_p(pred,D,nper=2000,seed=0):
    rng=np.random.default_rng(seed);s=seq_for(D);obs=acc(pred,D);null=np.empty(nper)
    P=sorted(s)
    for i in range(nper):
        pm=dict(zip(P,rng.permutation(P)))
        null[i]=np.mean([np.mean(pred[n]==np.array([s[pm[int(p)]] for p in D[n]['pos']])) for n in pred])
    return obs,float((1+np.sum(null>=obs))/(nper+1)),float(np.percentile(null,95))
F=pickle.load(open(f'{R}/data/derived/06_features/feats.pkl','rb'))
def get(cond,cols=None,n_ok=None):
    out={}
    for n,d in F.items():
        if cond in d and len(d[cond]['y'])>=5:
            X=d[cond]['X'];X=X if cols is None else X[:,cols]
            out[n]=dict(X=z(X),y=np.array(d[cond]['y']),pos=np.array(d[cond]['pos']).astype(int))
    return out
COND=['B1_img','B2_touch','B2_img','B3_erp','B3_perc','B3_img']
base={}
for c in COND:
    D=get(c);pr=loso(D);base[c]=perm_p(pr,D,1000)+(len(D),);print(c,base[c])
# transfer touch->imagery
Dt=get('B2_touch');Di=get('B2_img');pr=loso(Dt,Dtest=Di);base['B2_touch2img']=perm_p(pr,Di,1000)+(len(pr),);print('B2_touch2img',base['B2_touch2img'])
# check sequences identical across participants
for c in ['B1_img','B2_img','B3_img']:
    D=get(c);s=seq_for(D);bad=[n for n in D if any(s[p]!=y for p,y in zip(D[n]['pos'],D[n]['y']))];print(c,'seq',[s[k] for k in sorted(s)],'mismatch',bad)

# %% ---- step 3 ----
import zipfile,pickle,collections,io
def load_pt(path):
    zf=zipfile.ZipFile(path);root=zf.namelist()[0].split('/')[0]
    DT={'FloatStorage':np.float32,'LongStorage':np.int64,'HalfStorage':np.float16,'DoubleStorage':np.float64}
    class U(pickle.Unpickler):
        def find_class(s,mod,name):
            if name=='_rebuild_tensor_v2':
                def rb(st,off,size,stride,*a):
                    arr,=[st];return np.lib.stride_tricks.as_strided(arr[off:],shape=size,strides=[x*arr.itemsize for x in stride]).copy() if len(size) else arr[off:off+1].reshape(())
                return rb
            if name=='OrderedDict':return collections.OrderedDict
            if mod.startswith('torch') and name.endswith('Storage'):return name
            return super().find_class(mod,name)
        def persistent_load(s,pid):
            typ,stype,key,loc,n=pid
            sname=stype if isinstance(stype,str) else stype
            return np.frombuffer(zf.read(f'{root}/data/{key}'),dtype=DT.get(sname,np.float32))
    return U(io.BytesIO(zf.read(f'{root}/data.pkl'))).load()
W=load_pt(f'{R}/data/derived/07_things/enc.pt');print({k:v.shape for k,v in W.items()})
from scipy.signal import correlate
from scipy.special import erf
def bn(x,p,ax=1):
    sh=[1]*x.ndim;sh[ax]=-1
    return (x-W[p+'.running_mean'].reshape(sh))/np.sqrt(W[p+'.running_var'].reshape(sh)+1e-5)*W[p+'.weight'].reshape(sh)+W[p+'.bias'].reshape(sh)
elu=lambda x:np.where(x>0,x,np.expm1(np.minimum(x,0)))
def enc_np(x):  # x (N,17,100)
    w=W['t.0.weight'][:,0,0,:];b=W['t.0.bias']          # (40,25)
    N=x.shape[0];T=100-25+1
    idx=np.arange(T)[:,None]+np.arange(25)[None]
    xu=x[:,:,idx]                                        # N,17,T,25
    h=np.einsum('nctk,ok->noct',xu,w)+b[None,:,None,None] # N,40,17,T
    # avgpool (1,8) stride (1,4)
    To=(T-8)//4+1;h=np.stack([h[...,4*i:4*i+8].mean(-1) for i in range(To)],-1)
    h=elu(bn(h,'t.2'))
    w2=W['t.4.weight'][:,:,:,0];h=np.einsum('nict,oic->not',h,w2)+W['t.4.bias'][None,:,None]  # N,40,To
    h=elu(bn(h,'t.5'))
    h=np.einsum('nit,oi->not',h,W['p.0.weight'][:,:,0,0])+W['p.0.bias'][None,:,None]
    h=h.reshape(N,-1)
    h=h@W['h.0.weight'].T+W['h.0.bias'];h=0.5*h*(1+erf(h/np.sqrt(2)))
    h=h@W['h.3.weight'].T+W['h.3.bias']
    m=h.mean(1,keepdims=True);v=h.var(1,keepdims=True);h=(h-m)/np.sqrt(v+1e-5)*W['h.4.weight']+W['h.4.bias']
    return h/np.linalg.norm(h,axis=1,keepdims=True)
OURS=pickle.load(open(f'{R}/data/derived/07_things/ours.pkl','rb'));EM=pickle.load(open(f'{R}/data/derived/07_things/ours_emb.pkl','rb'))
def embed(S):
    S=S.astype(np.float32);m=S.mean(axis=(0,1,3),keepdims=True);s=S.std(axis=(0,1,3),keepdims=True);S=(S-m)/(s+1e-6)
    z=enc_np(S.reshape(-1,17,100)).reshape(S.shape[0],S.shape[1],-1).mean(1);return z/np.linalg.norm(z,axis=1,keepdims=True)
zz=embed(OURS['P15']['B1_img']['S']);print('max abs diff vs saved',np.abs(zz-EM['P15']['B1_img']['Z']).max())

# %% ---- step 4 ----
import time
from joblib import Parallel,delayed
def build(main,emb):
    """main: {n:{X,y,pos}} ; emb:{n:{Z,y,pos}} -> aligned main/THINGS/combined"""
    Rr={}
    for n in main:
        if n not in emb: continue
        o=main[n];e=emb[n];cm=[p for p in o['pos'] if p in set(e['pos'])]
        io=[list(o['pos']).index(p) for p in cm];ie=[list(e['pos']).index(p) for p in cm]
        if len(cm)<5: continue
        Xo=z(o['X'][io]);Xe=z(e['Z'][ie]);Rr[n]=dict(main=Xo,THINGS=Xe,combined=np.hstack([Xo,Xe]),y=np.array(o['y'])[io],pos=np.array(cm).astype(int))
    return Rr
def _hier(Rtr,Rte,tr,te,f):
    return hier_fit_pred(np.vstack([Rtr[m][f] for m in tr]),np.concatenate([Rtr[m]['y'] for m in tr]),Rte[te][f])
def final_one(Rtr,Rte,names,te,feats=('main','THINGS','combined')):
    tr=[m for m in names if m!=te];sc={}
    if len(feats)>1:
        for f in feats:
            sc[f]=np.mean([np.mean(_hier(Rtr,Rte,[m for m in tr if m!=v],v,f)==Rte[v]['y']) for v in tr[::2]])
        best=max(sc,key=sc.get)
    else: best=feats[0]
    return te,_hier(Rtr,Rte,tr,te,best),best
def final_sys(Rtr,Rte=None,feats=('main','THINGS','combined'),nj=2):
    Rte=Rte or Rtr;names=[n for n in Rtr if n in Rte]
    out=Parallel(n_jobs=nj)(delayed(final_one)(Rtr,Rte,names,te,feats) for te in names)
    pred={te:p for te,p,_ in out};meth={te:b for te,_,b in out};return pred,meth
def asD(Rr,f='main'):return {n:dict(X=v[f],y=v['y'],pos=v['pos']) for n,v in Rr.items()}
def emb_of(cond):return {n:EM[n][cond] for n in EM if cond in EM[n]}
FR=json.load(open(f'{R}/results/16_accuracy_boosting/final_res.json'))
t0=time.time()
Rr=build(get('B1_img'),emb_of('B1_img'));pred,meth=final_sys(Rr)
from collections import Counter
print('B1 imagery reproduced:',round(acc(pred,asD(Rr)),3),'paper',round(np.mean([np.mean(np.array(CL)[np.array(v['P']).argmax(1)]==np.array(v['y'])) for v in FR['Block 1 · imagery'].values()]),3),Counter(meth.values()),round(time.time()-t0),'s')

# %% ---- step 5 ----
from scipy.io import wavfile
WORD={}
for s in CL:
    fs,x=wavfile.read(f'{R}/experiment/sounds/{s}.wav');x=x.astype(float);x=x if x.ndim==1 else x.mean(1)
    env=np.convolve(np.abs(x),np.ones(int(fs*0.02))/int(fs*0.02),'same');thr=0.05*env.max()
    on=env>thr;t=np.arange(len(x))/fs
    # segments of sound
    d=np.diff(on.astype(int));st=t[1:][d==1];en=t[1:][d==-1]
    segs=[(a,b) for a,b in zip(st,en) if b-a>0.03]
    # merge gaps <0.15s
    m=[list(segs[0])]
    for a,b in segs[1:]:
        if a-m[-1][1]<0.15: m[-1][1]=b
        else: m.append([a,b])
    WORD[s]=dict(segments=[(round(a,3),round(b,3)) for a,b in m],dur=round(len(x)/fs,3))
    print(s,WORD[s])
md=pd.concat([mne.read_epochs(f,preload=False).metadata for f in glob.glob(R+'/data/clean_epochs/epo3/*')])
print(md.groupby('shape').word_delay_s.describe()[['mean','std','min','max']])

# %% ---- step 6 ----
WORD={}
for s in CL:
    fs,x=wavfile.read(f'{R}/experiment/sounds/{s}.wav');x=x.astype(float);x=x if x.ndim==1 else x.mean(1)
    env=np.convolve(np.abs(x),np.ones(int(fs*0.02))/int(fs*0.02),'same');t=np.arange(len(x))/fs
    bg=np.median(env[t>t[-1]-0.1]) if True else 0
    thr=0.02*env.max()
    on=np.r_[False,env>thr,False];d=np.diff(on.astype(int));st=t[np.where(d==1)[0]];en=t[np.minimum(np.where(d==-1)[0],len(t)-1)]
    segs=[(a,b) for a,b in zip(st,en) if b-a>0.02]
    m=[list(segs[0])]
    for a,b in segs[1:]:
        if a-m[-1][1]<0.2: m[-1][1]=b
        else: m.append([a,b])
    w=[q for q in m if q[0]>1.15]
    WORD[s]=dict(word_on=round(w[0][0],3),word_off=round(w[-1][1],3),file_dur=round(t[-1],3))
    print(s,[(round(a,2),round(b,2)) for a,b in m],WORD[s])
md=pd.concat([mne.read_epochs(f,preload=False).metadata for f in glob.glob(R+'/data/clean_epochs/epo3/*')])
print(md.groupby('shape').word_delay_s.agg(['mean','std','min','max']))

# %% ---- step 7 ----
SF=256
from scipy.signal import butter,sosfiltfilt
def chunk_masks(segs, thr_ptp=150e-6):
    """1-s segments; segments with excessive amplitude (>150 µV in data filtered above 1 Hz) or muscle signal (25-40 Hz power above median+3·MAD in the person's distribution) are dropped (same rule as the data-quality stage)."""
    info = []
    hp = butter(4, 1.0, btype='highpass', fs=SF, output='sos')
    for s in segs:
        s = sosfiltfilt(hp, s, axis=1)
        nch = s.shape[1] // SF; rows = []
        for c in range(nch):
            x = s[:, c*SF:(c+1)*SF]
            p, fr = mne.time_frequency.psd_array_welch(x, SF, fmin=25, fmax=40, n_fft=SF, verbose=False)
            rows.append((np.ptp(x), np.log10(p.mean())))
        info.append(rows)
    hf = np.array([r[1] for rows in info for r in rows])
    if len(hf) == 0: return [np.zeros(0, bool) for _ in segs]
    med = np.median(hf); mad = np.median(np.abs(hf - med))*1.4826 + 1e-9
    return [np.array([(r[0] < thr_ptp) and (r[1] < med + 3*mad) for r in rows], bool) for rows in info]
FB={'theta':(4,7),'alpha':(8,13),'beta':(14,25),'gamma':(26,40)}
def power_feats(segs,bands=FB):
    m=chunk_masks(segs);Fo=[]
    for s,mm in zip(segs,m):
        idx=np.where(mm)[0]
        if len(idx)==0:Fo.append(None);continue
        ps=[]
        for c in idx:
            p,fr=mne.time_frequency.psd_array_welch(s[:,c*SF:(c+1)*SF],SF,fmin=2,fmax=40,n_fft=SF,verbose=False);ps.append(p)
        p=np.mean(ps,0);Fo.append(np.concatenate([np.log(p[:,(fr>=lo)&(fr<=hi)].mean(1)) for lo,hi in bands.values()]))
    return Fo
THCH=json.load(open(f'{R}/data/derived/07_things/meta.json'))['ch_names']
RAW={}
def raw_of(n,blk):
    k=(n,blk)
    if k not in RAW:
        f=f'{R}/data/clean_continuous/{n}_{blk}_clean_raw.fif'
        if not os.path.exists(f):
            g=[x for x in glob.glob(f'{R}/data/clean_continuous/{n}_{blk}*_clean_raw.fif') if 'nocube' not in x and 'third' not in x]
            if not g: return None
            f=g[0]
        r=mne.io.read_raw_fif(f,preload=True);r.set_eeg_reference('average')
        th=r.copy().filter(0.1,40).resample(100).pick(THCH)
        RAW[k]=(r.get_data(),r.info['sfreq'],th.get_data(),r.times[-1])
    return RAW[k]
def window_feats(n,blk,starts,length,ys,pos,things_step=0.5):
    """starts: window start (s, continuous time); returns main (64x4 log power) and THINGS embedding for each trial"""
    rr=raw_of(n,blk)
    if rr is None:return None
    X,sf,TH,Tend=rr;segs=[];keep=[];S=[]
    nseg=int(round((length-1.0)/things_step))+1
    for i,s0 in enumerate(starts):
        a=int(round(s0*sf));b=a+int(round(length*sf))
        if a<0 or b>X.shape[1]:continue
        segs.append(X[:,a:b]);keep.append(i)
        ss=[]
        for k in range(nseg):
            j=int(round((s0+k*things_step)*100));sg=TH[:,j:j+100];ss.append(sg-sg[:,:20].mean(-1,keepdims=True))
        S.append(np.stack(ss))
    Fm=power_feats(segs);ok=[j for j,f in enumerate(Fm) if f is not None]
    keep=[keep[j] for j in ok];Xm=np.array([Fm[j] for j in ok]);Z=embed(np.stack([S[j] for j in ok]))
    return dict(X=Xm,Z=Z,y=np.array(ys)[keep],pos=np.array(pos)[keep].astype(int))
# metadata for every participant/block (onsets in continuous time)
def meta(n,kind):
    pat={'b1':f'epo3/{n}_block1*-epo.fif','b2t':f'epo/{n}_block2_touch-epo.fif','b2i':f'epo/{n}_block2_imagery-epo.fif','b3p':f'epo/{n}_block3_visual_perception-epo.fif','b3i':f'epo/{n}_block3_imagery-epo.fif'}[kind]
    g=glob.glob(f'{R}/data/clean_epochs/{pat}')
    return mne.read_epochs(g[0],preload=False).metadata.reset_index(drop=True) if g else None
m=meta('P15','b1');print(m[['trial','shape','sound_onset_s','word_onset_s']].head(3))
# sanity: rebuild B1 imagery window exactly like the paper (0.5-4.5 s after word onset) for one person and compare with feats.pkl
fw=window_feats('P15','block1',m.word_onset_s+0.5,4.0,m['shape'],m.trial)
o=F['P15']['B1_img'];cm=[list(fw['pos']).index(p) for p in o['pos'] if p in fw['pos']];io=[i for i,p in enumerate(o['pos']) if p in fw['pos']]
print('main feature corr with saved:',np.corrcoef(fw['X'][cm].ravel(),o['X'][io].ravel())[0,1], len(cm),len(o['pos']))

# %% ---- step 8 ----
from scipy.signal import butter,sosfiltfilt
SF=256;FB={'theta':(4,7),'alpha':(8,13),'beta':(14,25),'gamma':(26,40)}
def chunk_masks(segs,thr_ptp=150e-6):  # same rule as the data-quality stage (1-s segments, 150 µV, muscle 25-40 Hz)
    info=[];hp=butter(4,1.0,btype='highpass',fs=SF,output='sos')
    for s in segs:
        s=sosfiltfilt(hp,s,axis=1);nch=s.shape[1]//SF;rows=[]
        for c in range(nch):
            x=s[:,c*SF:(c+1)*SF];p,fr=mne.time_frequency.psd_array_welch(x,SF,fmin=25,fmax=40,n_fft=SF,verbose=False);rows.append((np.ptp(x),np.log10(p.mean())))
        info.append(rows)
    hf=np.array([r[1] for rows in info for r in rows])
    if len(hf)==0:return [np.zeros(0,bool) for _ in segs]
    med=np.median(hf);mad=np.median(np.abs(hf-med))*1.4826+1e-9
    return [np.array([(r[0]<thr_ptp) and (r[1]<med+3*mad) for r in rows],bool) for rows in info]
def psd_trials(segs):
    m=chunk_masks(segs);out=[]
    for s,mm in zip(segs,m):
        idx=np.where(mm)[0]
        if len(idx)==0:out.append(None);continue
        ps=[mne.time_frequency.psd_array_welch(s[:,c*SF:(c+1)*SF],SF,fmin=2,fmax=40,n_fft=SF,verbose=False) for c in idx]
        out.append((np.mean([p for p,_ in ps],0),ps[0][1]))
    return out
def bandfeat(p,fr,bands=FB):return np.concatenate([np.log(p[:,(fr>=lo)&(fr<=hi)].mean(1)) for lo,hi in bands.values()])
THCH=json.load(open(f'{R}/data/derived/07_things/meta.json'))['ch_names']
RAW={}
def raw_of(n,blk):
    k=(n,blk)
    if k not in RAW:
        g=[x for x in glob.glob(f'{R}/data/clean_continuous/{n}_{blk}*_clean_raw.fif') if 'nocube' not in x and 'third' not in x]
        if not g:RAW[k]=None;return None
        r=mne.io.read_raw_fif(g[0],preload=True);r.set_eeg_reference('average')
        th=r.copy().filter(0.1,40).resample(100).pick(THCH)
        RAW[k]=(r.get_data(),r.info['sfreq'],th.get_data(),r.ch_names)
    return RAW[k]
def window_feats(n,blk,starts,length,ys,pos,ends=None,things=True):
    rr=raw_of(n,blk)
    if rr is None:return None
    X,sf,TH,_=rr;segs=[];keep=[];S=[]
    for i,s0 in enumerate(np.asarray(starts,float)):
        L=length if ends is None else min(length,float(ends[i])-s0)
        if L<1.0:continue
        a=int(round(s0*sf));b=a+int(round(L*sf))
        if a<0 or b>X.shape[1]:continue
        segs.append(X[:,a:b]);keep.append(i)
        if things:
            ss=[]
            for k in range(int((L-1.0)/0.5)+1):
                j=int(round((s0+k*0.5)*100));sg=TH[:,j:j+100];ss.append(sg-sg[:,:20].mean(-1,keepdims=True))
            S.append(np.stack(ss).mean(0,keepdims=True) if False else ss)
    P=psd_trials(segs);ok=[j for j,v in enumerate(P) if v is not None]
    out=dict(X=np.array([bandfeat(*P[j]) for j in ok]),PSD=np.array([P[j][0] for j in ok]),fr=P[ok[0]][1] if ok else None,
             y=np.array(ys)[[keep[j] for j in ok]],pos=np.array(pos)[[keep[j] for j in ok]].astype(int))
    if things:  # embed each trial's segments separately (lengths can differ), then mean
        Z=[]
        for j in ok:
            Sj=np.stack(S[j])[None];Z.append(Sj)
        # person-level channel normalisation as in apply.py: pool all segments of this person/condition
        allS=np.concatenate([s.reshape(-1,17,100) for s in Z]);mu=allS.mean(axis=(0,2),keepdims=True)[0];sd=allS.std(axis=(0,2),keepdims=True)[0]
        Zs=[]
        for s in Z:
            e=enc_np(((s[0]-mu)/(sd+1e-6)).astype(np.float32)).mean(0);Zs.append(e/np.linalg.norm(e))
        out['Z']=np.array(Zs)
    return out
def meta(n,kind):
    pat={'b1':f'epo3/{n}_block1*-epo.fif','b2t':f'epo/{n}_block2_touch-epo.fif','b2i':f'epo/{n}_block2_imagery-epo.fif','b3p':f'epo/{n}_block3_visual_perception-epo.fif','b3i':f'epo/{n}_block3_imagery-epo.fif'}[kind]
    g=glob.glob(f'{R}/data/clean_epochs/{pat}')
    return mne.read_epochs(g[0],preload=False).metadata.reset_index(drop=True) if g else None
m=meta('P15','b1')
fw=window_feats('P15','block1',m.word_onset_s+0.5,4.0,m['shape'],m.trial)
o=F['P15']['B1_img'];io=[i for i,p in enumerate(o['pos']) if p in fw['pos']];cm=[list(fw['pos']).index(o['pos'][i]) for i in io]
print('main feature r vs saved:',round(np.corrcoef(fw['X'][cm].ravel(),o['X'][io].ravel())[0,1],4),len(io),len(o['pos']))
fw2=window_feats('P15','block1',m.word_onset_s+0.3,3.5,m['shape'],m.trial)
e=EM['P15']['B1_img'];print('THINGS r vs saved:',round(np.corrcoef(fw2['Z'].ravel(),e['Z'][[list(e['pos']).index(p) for p in fw2['pos']]].ravel())[0,1],4))

# %% ---- step 9 ----
t0=time.time();WF={}
names=sorted(F)
WDUR={s:WORD[s]['word_off']-WORD[s]['word_on'] for s in CL}
for n in names:
    m=meta(n,'b1')
    if m is not None:
        m=m.sort_values('trial').reset_index(drop=True)
        nxt=np.r_[m.sound_onset_s.values[1:],m.sound_onset_s.values[-1]+7.0]-0.1
        woff=m.word_onset_s+m['shape'].map(WDUR)
        prev=np.r_[[None],m['shape'].values[:-1]]
        WF[(n,'B1_ref')]=window_feats(n,'block1',m.word_onset_s+0.3,4.2,m['shape'],m.trial)
        WF[(n,'B1_late')]=window_feats(n,'block1',woff+1.0,3.0,m['shape'],m.trial,ends=nxt)
        WF[(n,'B1_late_offset_aligned_early')]=window_feats(n,'block1',woff+0.2,2.0,m['shape'],m.trial,ends=nxt)
        WF[(n,'B1_pre')]=window_feats(n,'block1',m.sound_onset_s-2.0,2.0,m['shape'],m.trial)
        WF[(n,'B1_pre')]['prev']=np.array(prev)[WF[(n,'B1_pre')]['pos']-1] if WF[(n,'B1_pre')] else None
        WF[(n,'B1_beep_to_word')]=window_feats(n,'block1',m.sound_onset_s,1.5,m['shape'],m.trial)  # same duration for all shapes
    m=meta(n,'b2t')
    if m is not None and len(m)>=10:
        m=m.sort_values('trial').reset_index(drop=True)
        WF[(n,'B2_pre')]=window_feats(n,'block2',m.onset_s-2.0,2.0,m['shape'],m.trial)
    m=meta(n,'b3p')
    if m is not None:
        m=m.sort_values('trial').reset_index(drop=True)
        WF[(n,'B3_pre')]=window_feats(n,'block3',m.onset_s-1.0,1.0,m['shape'],m.trial)
    RAW.clear()
print(round(time.time()-t0),'s');print(Counter(k[1] for k,v in WF.items() if v is not None))
pickle.dump(WF,open(os.path.join(CACHE,'WF.pkl') if os.path.isdir(CACHE) else '/tmp/WF.pkl','wb'))

# %% ---- step 10 ----
def wf_cond(key,label='y'):
    out={}
    for (n,k),v in WF.items():
        if k==key and v is not None and len(v['y'])>=5:
            y=v[label]
            ok=np.array([q is not None for q in y])
            out[n]=dict(X=z(v['X'][ok]),Z=z(v['Z'][ok]),y=np.array(y)[ok],pos=v['pos'][ok])
    return {n:dict(main=d['X'],THINGS=d['Z'],combined=np.hstack([d['X'],d['Z']]),y=d['y'],pos=d['pos']) for n,d in out.items()}
RES={}
def run_cond(name,Rr,Rte=None,feats=('main','THINGS','combined'),perm_D=None,nper=2000):
    pred,meth=final_sys(Rr,Rte,feats=feats);D=asD(Rte or Rr)
    D={n:D[n] for n in pred};a,p,n95=perm_p(pred,perm_D or D,nper)
    RES[name]=dict(acc=a,p=p,null95=n95,n=len(pred),methods=dict(Counter(meth.values())),per_person={k:float(np.mean(pred[k]==D[k]['y'])) for k in pred})
    print(f"{name:40s} {a*100:5.1f}%  p={p:.3f}  chance95={n95*100:.1f}  n={len(pred)} {dict(Counter(meth.values()))}",flush=True)
    return pred
for k in ['B1_ref','B1_beep_to_word','B1_late_offset_aligned_early','B1_late','B1_pre','B2_pre','B3_pre']:
    run_cond(k,wf_cond(k))
# previous-shape labels in the pre-beep window (carry-over from the trial before)
Rp=wf_cond('B1_pre','prev');pred,_=final_sys(Rp);Dp=asD(Rp);print('B1_pre -> previous shape',round(acc(pred,Dp)*100,1),'% (no permutation; trial 1 dropped)')
RES['B1_pre_previous_shape_acc']=acc(pred,Dp)

# %% ---- step 11 ----
BEEP_OFF={s:WORD[s]['word_on']-0.02 for s in CL}  # beep onset -> word onset inside each file
print({s:round(v,3) for s,v in BEEP_OFF.items()})
for n in names:
    m=meta(n,'b1')
    if m is None:continue
    m=m.sort_values('trial').reset_index(drop=True)
    tb=m.word_onset_s-m['shape'].map(BEEP_OFF)
    WF[(n,'B1_beep_true')]=window_feats(n,'block1',tb,1.5,m['shape'],m.trial)
    WF[(n,'B1_beep_true_1s')]=window_feats(n,'block1',tb,1.0,m['shape'],m.trial)
    WF[(n,'B1_beep_shift_metadata_minus_true')]=None
    RAW.clear()
for k in ['B1_beep_to_word','B1_beep_true','B1_beep_true_1s']:
    for ft in [('main',),('THINGS',)]:
        run_cond(f'{k} [{ft[0]} only]',wf_cond(k),feats=ft,nper=1000)
run_cond('B1_beep_true [final]',wf_cond('B1_beep_true'),nper=2000)

# %% ---- step 12 ----
from sklearn.tree import DecisionTreeClassifier
SCHED={'B1':(np.array([0,12,23,33,43,50,64,71,80,90,100,112,123,135,143]),['cube','cylinder','pyramid','cone','sphere','cylinder','pyramid','cone','sphere','cube','sphere','cube','cone','pyramid','cylinder']),
       'B2':(np.array([0,29,57,84,112,139,166,195,222,251,279,306,335,363,391]),['pyramid','cone','sphere','cylinder','cube','cone','sphere','cylinder','pyramid','cube','sphere','pyramid','cylinder','cube','cone']),
       'B3':(np.array([0,16,33,51,67,85,102,119,135,153,169,187,203,221,238]),['sphere','pyramid','cylinder','cube','cone','pyramid','cone','sphere','cylinder','cube','cone','cube','cylinder','pyramid','sphere'])}
TIMING={}
for b,(on,lab) in SCHED.items():
    pos=np.arange(1,16);iti=np.r_[np.nan,np.diff(on)];iti[0]=np.nanmean(iti)
    feats={'trial position (linear)':pos[:,None],'trial position + squared':np.c_[pos,pos**2],'preceding interval':iti[:,None],'onset time + preceding interval':np.c_[on,iti]}
    y=np.array(lab);r={}
    for fn,X in feats.items():
        Xs=(X-X.mean(0))/X.std(0)
        # leave-one-subject-out is equivalent here: every participant has the same schedule, so train on 'others' = same table
        c=LogisticRegression(C=1e3,max_iter=5000).fit(Xs,y);r[fn+' / logistic']=float(np.mean(c.predict(Xs)==y))
    r['trial position / decision tree']=float(np.mean(DecisionTreeClassifier(random_state=0).fit(pos[:,None],y).predict(pos[:,None])==y))
    TIMING[b]=r
print(json.dumps(TIMING,indent=1))
# refit null: shuffle the position->label table (shared by all participants), retrain, test
def refit_null_one(Rr,f,perm,seq,Rte=None):
    Rte=Rte or Rr;names=[n for n in Rr if n in Rte];P=sorted(seq);mp=dict(zip(P,perm))
    lab={n:np.array([seq[mp[int(p)]] for p in Rr[n]['pos']]) for n in names};labt={n:np.array([seq[mp[int(p)]] for p in Rte[n]['pos']]) for n in names}
    a=[]
    for te in names:
        tr=[m for m in names if m!=te]
        pr=hier_fit_pred(np.vstack([Rr[m][f] for m in tr]),np.concatenate([lab[m] for m in tr]),Rte[te][f]);a.append(np.mean(pr==labt[te]))
    return float(np.mean(a))
Rb=wf_cond('B1_beep_true');seq=seq_for(asD(Rb));t0=time.time()
print('one refit LOSO (combined):',refit_null_one(Rb,'combined',np.arange(1,16),seq),round(time.time()-t0,1),'s')

# %% ---- step 13 ----
BLK={'Block 1 · imagery':('B1_img','B1_img'),'Block 2 · touch to imagery':('B2_touch','B2_touch','B2_img','B2_img'),'Block 3 · picture onset':('B3_erp','B3_picture'),'Block 3 · imagery':('B3_img','B3_img')}
for k in BLK: print(k,Counter(v['method'] for v in FR[k].values()))
JOB={}
for k,spec in BLK.items():
    Rr=build(get(spec[0]),emb_of(spec[1]));Rt=build(get(spec[2]),emb_of(spec[3])) if len(spec)>2 else None
    f=Counter(v['method'] for v in FR[k].values()).most_common(1)[0][0]
    JOB[k]=dict(Rr=Rr,Rt=Rt,f=f)
JOB['Block 1 · beep window (before the word)']=dict(Rr=wf_cond('B1_beep_true'),Rt=None,f='combined')
os.makedirs(CACHE,exist_ok=True)
pickle.dump(JOB,open(os.path.join(CACHE,'refit_job.pkl'),'wb'))
src_funcs='''
import numpy as np,pickle,json,os,sys,warnings;warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from joblib import Parallel,delayed
CL=['cone','cube','sphere','pyramid','cylinder'];CURVED={'sphere','cylinder','cone'};POINTED={'cone','pyramid'}
ATTR=np.array([[c in CURVED for c in CL],[c in POINTED for c in CL]],float)
'''
import inspect
code=src_funcs+inspect.getsource(hier_fit_pred)+inspect.getsource(seq_for)+inspect.getsource(refit_null_one)+'''
JOB=pickle.load(open('refit_job.pkl','rb'));NP=int(sys.argv[1]) if len(sys.argv)>1 else 100
out_f='refit_null.json';OUT=json.load(open(out_f)) if os.path.exists(out_f) else {}
for k,j in JOB.items():
    Rr,Rt,f=j['Rr'],j['Rt'],j['f'];Rte=Rt or Rr
    D={n:dict(y=v['y'],pos=v['pos']) for n,v in Rte.items()};seq=seq_for(D)
    if k not in OUT: OUT[k]=dict(f=f,obs=refit_null_one(Rr,f,np.arange(1,16),seq,Rt),null=[])
    rng=np.random.default_rng(11+len(OUT[k]['null']))
    while len(OUT[k]['null'])<NP:
        perms=[rng.permutation(np.arange(1,16)) for _ in range(10)]
        OUT[k]['null']+=Parallel(n_jobs=2)(delayed(refit_null_one)(Rr,f,p,seq,Rt) for p in perms)
        json.dump(OUT,open(out_f,'w'));print(k,len(OUT[k]['null']),flush=True)
    nl=np.array(OUT[k]['null']);print(k,'obs',round(OUT[k]['obs'],3),'null mean',round(nl.mean(),3),'p',round((1+np.sum(nl>=OUT[k]['obs']))/(1+len(nl)),3),flush=True)
'''
open(os.path.join(CACHE,'refit_null.py'),'w').write(code);print('ok')

# %% ---- step 13b ----
# The script written above was run from the cache folder (first with 100, then 500 shuffles):
import subprocess,sys
subprocess.run([sys.executable,'refit_null.py','500'],cwd=CACHE,check=True)


# %% ---- step 15 ----
def subset(Rr,keep):  # keep(pos)->bool
    out={}
    for n,v in Rr.items():
        k=np.array([keep(int(p)) for p in v['pos']])
        if k.sum()>=2: out[n]={kk:(vv[k] if isinstance(vv,np.ndarray) and len(vv)==len(k) else vv) for kk,vv in v.items()}
    return out
def round_out(Rr,Rt=None,nj=1):
    Rt=Rt or Rr;pred={};
    for r in range(3):
        tr=subset(Rr,lambda p:(p-1)//5!=r);te=subset(Rt,lambda p:(p-1)//5==r)
        pr,_=final_sys(tr,te,nj=nj)
        for n,v in pr.items():pred.setdefault(n,{})[r]=v
    D=asD(Rt);P={};DD={}
    for n,d in pred.items():
        order=[];vals=[]
        for r,v in d.items():
            idx=[i for i,p in enumerate(D[n]['pos']) if (p-1)//5==r];order+=idx;vals+=list(v)
        o=np.argsort(order);P[n]=np.array(vals)[o];DD[n]={k:D[n][k][sorted(order)] for k in ('y','pos')}
    return P,DD
def detrend(Rr):
    out={}
    for n,v in Rr.items():
        p=v['pos'].astype(float);A=np.c_[np.ones_like(p),(p-8)/7,((p-8)/7)**2]
        d=dict(v)
        for f in ('main','THINGS'):
            B=np.linalg.lstsq(A,v[f],rcond=None)[0];d[f]=z(v[f]-A@B)
        d['combined']=np.hstack([d['main'],d['THINGS']]);out[n]=d
    return out
CTRL={}
for k,j in JOB.items():
    Rr,Rt=j['Rr'],j['Rt']
    P,DD=round_out(Rr,Rt);a,p,_=perm_p(P,DD,2000);CTRL[(k,'leave-one-round-out')]=(a,p)
    Rd=detrend(Rr);Rtd=detrend(Rt) if Rt else None
    pr,_=final_sys(Rd,Rtd,nj=1);Dd=asD(Rtd or Rd);a2,p2,_=perm_p(pr,{n:Dd[n] for n in pr},2000);CTRL[(k,'trial-position trend removed')]=(a2,p2)
    # decode round (1-3) from EEG with a flat classifier, main+THINGS combined
    Dr={n:dict(X=v[j['f']],y=((v['pos']-1)//5).astype(str),pos=v['pos']) for n,v in Rr.items()}
    prr=loso(Dr,fp=lambda a,b,c:flat_fit_pred(a,b,c)[0]);CTRL[(k,'round decodable from EEG (chance 33%)')]=(acc(prr,Dr),None)
    for kk,vv in CTRL.items():
        if kk[0]==k: print(f'{k:42s} {kk[1]:40s} {vv[0]*100:5.1f}%  p={vv[1]}',flush=True)

# %% ---- step 16 ----
OUTD='30_order_timing_controls'
nl=json.load(open(os.path.join(CACHE,'refit_null.json')))
json.dump(dict(RES=RES,CTRL={f'{a} | {b}':v for (a,b),v in CTRL.items()},TIMING=TIMING,WORD=WORD,
               refit_null={k:dict(feature=v['f'],obs=v['obs'],null_mean=float(np.mean(v['null'])),null95=float(np.percentile(v['null'],95)),n=len(v['null']),p=float((1+np.sum(np.array(v['null'])>=v['obs']))/(1+len(v['null'])))) for k,v in nl.items()}),
          open(f'{OUTD}/part1_timing_controls.json','w'),indent=1,default=float)
# ERP to the beep, schedule-aligned (sound_onset_s), FCz/Cz/FC1/FC2/C1/C2, 1-20 Hz
ERP={s:[] for s in CL};ERPp={}
for n in names:
    m=meta(n,'b1')
    if m is None:continue
    g=[x for x in glob.glob(f'{R}/data/clean_continuous/{n}_block1*_clean_raw.fif')][0]
    r=mne.io.read_raw_fif(g,preload=True).set_eeg_reference('average').filter(1,20).pick(['FCz','Cz','FC1','FC2','C1','C2'])
    x=r.get_data().mean(0)*1e6;sf=r.info['sfreq'];tt=np.arange(-0.2,1.5,1/sf)
    per={s:[] for s in CL}
    for on,s in zip(m.sound_onset_s,m['shape']):
        a=int(round((on-0.2)*sf));seg=x[a:a+len(tt)]
        if len(seg)==len(tt) and np.ptp(seg)<150: seg=seg-seg[:int(0.2*sf)].mean();per[s].append(seg)
    for s in CL:
        if per[s]:ERP[s].append(np.mean(per[s],0))
    ERPp[n]=per
GA={s:np.mean(ERP[s],0) for s in CL}
w=(tt>0.05)&(tt<0.15);w2=(tt>0.12)&(tt<0.30)
for s in CL:
    print(s,'N1 latency',round(tt[w][GA[s][w].argmin()]*1000),'ms amp',round(GA[s][w].min(),2),' P2 latency',round(tt[w2][GA[s][w2].argmax()]*1000),'ms amp',round(GA[s][w2].max(),2),'n',len(ERP[s]))
# per-participant N1 latency by shape (from each person's shape average); test shape effect (Friedman)
from scipy.stats import friedmanchisquare
lat={s:[tt[w][e[w].argmin()] for e in ERP[s]] for s in CL};L=np.array([lat[s] for s in CL])
print('Friedman on per-person N1 latency across shapes:',friedmanchisquare(*L))
amp={s:[e[w2].max()-e[w].min() for e in ERP[s]] for s in CL};A=np.array([amp[s] for s in CL])
print('N1-P2 amplitude by shape:',{s:round(float(np.mean(amp[s])),2) for s in CL},friedmanchisquare(*A))
np.savez(os.path.join(CACHE,'beep_erp.npz'),tt=tt,**{s:np.array(ERP[s]) for s in CL})

# %% ---- step 18 ----
OUTD='30_order_timing_controls'
nl=json.load(open(os.path.join(CACHE,'refit_null.json')))
REFIT={k:dict(feature=v['f'],obs=v['obs'],null_mean=float(np.mean(v['null'])),null95=float(np.percentile(v['null'],95)),n=len(v['null']),p=float((1+np.sum(np.array(v['null'])>=v['obs']))/(1+len(v['null'])))) for k,v in nl.items()}
json.dump(dict(RES=RES,CTRL={f'{a} | {b}':v for (a,b),v in CTRL.items()},TIMING=TIMING,WORD=WORD,refit_null=REFIT),open(f'{OUTD}/part1_timing_controls.json','w'),indent=1,default=float)
ERP={s:[] for s in CL};SFE=None
for n in names:
    m=meta(n,'b1')
    if m is None:continue
    g=glob.glob(f'{R}/data/clean_continuous/{n}_block1*_clean_raw.fif')[0]
    r=mne.io.read_raw_fif(g,preload=True).set_eeg_reference('average').filter(1,20).pick(['FCz','Cz','FC1','FC2','C1','C2'])
    x=r.get_data().mean(0)*1e6;sf=r.info['sfreq'];tt=np.arange(-0.2,1.5,1/sf);per={s:[] for s in CL}
    for on,s in zip(m.sound_onset_s,m['shape']):
        a=int(round((on-0.2)*sf));seg=x[a:a+len(tt)]
        if len(seg)==len(tt) and np.ptp(seg)<150:per[s].append(seg-seg[:int(0.2*sf)].mean())
    for s in CL:
        if per[s]:ERP[s].append(np.mean(per[s],0))
GA={s:np.mean(ERP[s],0) for s in CL};w=(tt>0.05)&(tt<0.16);w2=(tt>0.14)&(tt<0.30)
for s in CL:print(s,'N1',round(tt[w][GA[s][w].argmin()]*1000),'ms',round(GA[s][w].min(),2),'uV | P2',round(tt[w2][GA[s][w2].argmax()]*1000),'ms',round(GA[s][w2].max(),2),'uV | n',len(ERP[s]))
from scipy.stats import friedmanchisquare
L=np.array([[tt[w][e[w].argmin()] for e in ERP[s]] for s in CL]);A=np.array([[e[w2].max()-e[w].min() for e in ERP[s]] for s in CL])
print('N1 latency by shape, Friedman:',friedmanchisquare(*L));print('N1-P2 amplitude by shape:',{s:round(float(a),2) for s,a in zip(CL,A.mean(1))},friedmanchisquare(*A))
# time course of shape information in the beep ERP: per 100 ms bin, between-shape variance of grand averages
for a0 in np.arange(-0.1,1.5,0.1):
    b=(tt>=a0)&(tt<a0+0.1);M=np.array([[e[b].mean() for e in ERP[s]] for s in CL])
    print(f'{a0:+.1f}s Friedman p={friedmanchisquare(*M).pvalue:.3f}',end=' | ')
np.savez(os.path.join(CACHE,'beep_erp.npz'),tt=tt,**{s:np.array(ERP[s]) for s in CL})

# %% ---- step 20 ----
PI=pd.read_excel(f'{R}/participants/participant_information.xlsx')
print(PI.columns.tolist())
CLV={'P01','P15','P02','P13','P17','P06','P03','P10','P23'}
EXP={n:('congenitally limited vision' if n in CLV else ('sighted' if g=='Sighted' else 'typical vision then lost')) for n,g in zip(PI.code,PI.analysis_group)}
print(Counter(EXP[n] for n in names))
e=mne.read_epochs(glob.glob(R+'/data/clean_epochs/epo2/P15_block2*_imagery_motionless-epo.fif')[0],preload=True)
d=e.get_data();print(e.tmin,e.tmax,d.shape,'zero frac',np.mean(d==0),'nan frac',np.mean(np.isnan(d)))
SPEC={}
def trial_psd_from_epochs(ep):
    X=ep.copy().set_eeg_reference('average').get_data() if not np.isnan(ep.get_data()).any() else ep.get_data()
    out=[]
    for x in X:
        ps=[]
        for c in range(x.shape[1]//SF):
            s=x[:,c*SF:(c+1)*SF]
            if np.isnan(s).any() or np.all(s==0) or np.ptp(s)>150e-6: continue
            p,fr=mne.time_frequency.psd_array_welch(s-s.mean(1,keepdims=True),SF,fmin=1,fmax=45,n_fft=SF,verbose=False);ps.append(p)
        out.append(np.mean(ps,0) if ps else None)
    return out,fr
for n in names:
    for cond,pat in [('B2_touch','touch'),('B2_img','imagery')]:
        g=[x for x in glob.glob(f'{R}/data/clean_epochs/epo2/{n}_block2*_{pat}_motionless-epo.fif') if 'nocube' not in x and 'third' not in x]
        if not g:continue
        ep=mne.read_epochs(g[0],preload=True);md=ep.metadata.reset_index(drop=True);P,fr=trial_psd_from_epochs(ep)
        k=[i for i,p in enumerate(P) if p is not None and not (n=='P23' and md.trial[i]==15)]
        SPEC[(n,cond)]=dict(P=np.array([P[i] for i in k]),y=md['shape'].values[k],pos=md.trial.values[k].astype(int),fr=fr)
    g=glob.glob(f'{R}/data/clean_epochs/epo3/{n}_*-epo.fif')
    if g:
        ep=mne.read_epochs(g[0],preload=True).crop(0.5,4.5);md=ep.metadata.reset_index(drop=True);P,fr=trial_psd_from_epochs(ep)
        k=[i for i,p in enumerate(P) if p is not None];SPEC[(n,'B1_img')]=dict(P=np.array([P[i] for i in k]),y=md['shape'].values[k],pos=md.trial.values[k].astype(int),fr=fr)
CH64=ep.ch_names;FR=fr
print(Counter(k[1] for k in SPEC),FR[:5],len(FR))
pickle.dump(dict(SPEC=SPEC,CH=CH64,FR=FR,EXP=EXP),open(os.path.join(CACHE,'spec.pkl'),'wb'))

# %% ---- step 21 ----
print(PI[['code','analysis_group','experience_group']].assign(mine=PI.code.map(EXP)).to_string())
print({k:len(v['P']) for k,v in SPEC.items() if k[1]=='B2_img'})

# %% ---- step 22 ----
import specparam;from specparam import SpectralModel
print(specparam.__version__)
OCC=['O1','Oz','O2','PO3','PO4','POz','PO7','PO8','Iz'];oi=[CH64.index(c) for c in OCC]
v=SPEC[('P07','B2_img')];ps=v['P'][:,oi].mean((0,1))
fm=SpectralModel(peak_width_limits=[1,8],max_n_peaks=6,min_peak_height=0.05,aperiodic_mode='fixed',verbose=False)
fm.fit(FR,ps,[2,40])
print([m for m in dir(fm) if not m.startswith('_')])
try:print(fm.get_params('aperiodic'),fm.get_params('peak'),fm.get_metrics('gof') if hasattr(fm,'get_metrics') else None)
except Exception as e:print('err',e)

# %% ---- step 23 ----
from scipy.stats import kruskal,spearmanr,mannwhitneyu
ORD={'congenitally limited vision':0,'typical vision then lost':1,'sighted':2}
def sp_fit(ps):
    fm=SpectralModel(peak_width_limits=[1,8],max_n_peaks=6,min_peak_height=0.05,aperiodic_mode='fixed',verbose=False);fm.fit(FR,ps,[2,40])
    ap=fm.get_params('aperiodic');pk=np.atleast_2d(fm.get_params('peak'));r2=fm.get_metrics('gof')
    al=[p for p in pk if len(p)==3 and not np.isnan(p[0]) and 7<=p[0]<=14]
    a=max(al,key=lambda p:p[1]) if al else [np.nan,0.0,np.nan]
    return dict(offset=ap[0],exponent=ap[1],alpha_cf=a[0],alpha_pw=a[1],alpha_present=bool(al and a[1]>=0.1),r2=float(r2))
rows=[]
for (n,cond),v in SPEC.items():
    ps=v['P'][:,oi].mean((0,1));q=sp_fit(ps)
    fb=(FR>=8)&(FR<=13);q.update(n=n,cond=cond,group=EXP[n],alpha_conv=float(np.log10(ps[fb].mean())),alpha_rel=float(ps[fb].sum()/ps[(FR>=2)&(FR<=40)].sum()))
    rows.append(q)
SP=pd.DataFrame(rows);SP.to_csv('30_order_timing_controls/alpha_spectral_parameters_per_person.csv',index=False)
print(SP.groupby(['cond','group'])[['alpha_present','alpha_cf','alpha_pw','alpha_conv','alpha_rel','exponent','offset','r2']].agg(['mean']).round(3).to_string())
print('fit r2 min',SP.r2.min().round(3))
ST=[]
for cond in ['B1_img','B2_touch','B2_img']:
    d=SP[SP.cond==cond]
    for m in ['alpha_cf','alpha_pw','alpha_conv','alpha_rel','exponent','offset']:
        dd=d.dropna(subset=[m]);gs=[dd[dd.group==g][m].values for g in ORD]
        kw=kruskal(*gs) if all(len(g)>1 for g in gs) else None
        rho,pt=spearmanr(dd.group.map(ORD),dd[m])
        mw=mannwhitneyu(gs[0],gs[2]) if len(gs[0])>1 and len(gs[2])>1 else None
        ST.append(dict(cond=cond,measure=m,n=[len(g) for g in gs],kruskal_p=None if kw is None else kw.pvalue,trend_rho=rho,trend_p=pt,clv_vs_sighted_p=None if mw is None else mw.pvalue,
                       means={g:float(np.mean(x)) for g,x in zip(ORD,gs)}))
ST=pd.DataFrame(ST);ST.to_csv('30_order_timing_controls/alpha_group_tests.csv',index=False)
print(ST.drop(columns='means').round(3).to_string())
print(SP.groupby(['cond','group']).alpha_present.agg(['sum','count']))

# %% ---- step 24 ----
IAF={}
for n in names:
    v=SP[(SP.n==n)&SP.cond.isin(['B1_img','B2_img','B2_touch'])].alpha_cf.dropna()
    IAF[n]=float(v.mean()) if len(v) else 10.0
def alpha_feats(cond,band='conv',remove_overall=False):
    Rr={}
    for n in names:
        if (n,cond) not in SPEC or EXP[n]=='typical vision then lost':continue
        v=SPEC[(n,cond)];lo,hi=(8,13) if band=='conv' else (IAF[n]-2,IAF[n]+2)
        X=np.log(v['P'][:,:,(FR>=lo)&(FR<=hi)].mean(2))
        if remove_overall:X=X-X.mean(1,keepdims=True)
        Rr[n]=dict(X=z(X),y=v['y'],pos=v['pos'])
    return Rr
def cross_run(Rr,Dn,Sn,rng,ns=6,cache=None):
    a1=[];a2=[];per={}
    for te in Dn:
        cd=[m for m in Dn if m!=te]
        def P(tr):
            key=(tuple(sorted(tr)),te)
            if cache is not None and key in cache:return cache[key]
            sc=StandardScaler().fit(np.vstack([Rr[m]['X'] for m in tr]));Xs=sc.transform(np.vstack([Rr[m]['X'] for m in tr]));y=np.concatenate([Rr[m]['y'] for m in tr]);Xt=sc.transform(Rr[te]['X'])
            c5=LogisticRegression(C=0.01,max_iter=2000).fit(Xs,y);L=np.log(c5.predict_proba(Xt)[:,[list(c5.classes_).index(q) for q in CL]]+1e-9)
            for k,S_ in enumerate([CURVED,POINTED]):
                cb=LogisticRegression(C=0.01,max_iter=2000,class_weight='balanced').fit(Xs,np.array([q in S_ for q in y]));pb=cb.predict_proba(Xt)[:,1]
                L+=np.log(np.where(ATTR[k][None]==1,pb[:,None],1-pb[:,None])+1e-9)
            Pr=np.exp(L-L.max(1,keepdims=True));Pr/=Pr.sum(1,keepdims=True)
            if cache is not None:cache[key]=Pr
            return Pr
        p1=np.mean([P(tuple(rng.choice(cd,4,replace=False))) for _ in range(ns)],0);p2=np.mean([P(tuple(rng.choice(Sn,4,replace=False))) for _ in range(ns)],0)
        yy=np.array([CL.index(q) for q in Rr[te]['y']]);x1=np.mean(p1.argmax(1)==yy);x2=np.mean(p2.argmax(1)==yy)
        a1.append(x1);a2.append(x2);per[te]=(x1,x2)
    return float(np.mean(a1)),float(np.mean(a2)),per
def cross_test(conds,band,remove,nperm=200,seed=7):
    """conds: list of conditions; returns observed per-condition results and joint group-label null (same shuffle for all conds)"""
    Rs={c:alpha_feats(c,band,remove) for c in conds}
    common=sorted(set.intersection(*[set(R_) for R_ in Rs.values()]))
    Dn=[n for n in common if EXP[n]=='congenitally limited vision'];Sn=[n for n in common if EXP[n]=='sighted']
    rng=np.random.default_rng(seed);caches={c:{} for c in conds}
    obs={c:cross_run(Rs[c],Dn,Sn,rng,ns=10,cache=caches[c]) for c in conds}
    null=[]
    for i in range(nperm):
        sh=list(rng.permutation(Dn+Sn));d,s=sh[:len(Dn)],sh[len(Dn):]
        null.append({c:(lambda r:r[0]-r[1])(cross_run(Rs[c],d,s,rng,ns=6,cache=caches[c])) for c in conds})
    return obs,null,Dn,Sn
AL={}
for band in ['conv','iaf']:
    for remove in [False,True]:
        obs,null,Dn,Sn=cross_test(['B1_img','B2_img'],band,remove,nperm=200)
        key=f"{'8-13 Hz' if band=='conv' else 'individual alpha (IAF±2 Hz)'}{' , overall alpha removed' if remove else ''}"
        r={}
        for c in ['B1_img','B2_img']:
            d=obs[c][0]-obs[c][1];nl=np.array([x[c] for x in null]);r[c]=dict(same=obs[c][0],sighted=obs[c][1],diff=d,p=float((1+np.sum(nl>=d))/(1+len(nl))) if c=='B2_img' else float((1+np.sum(nl<=d))/(1+len(nl))))
        inter=(obs['B2_img'][0]-obs['B2_img'][1])-(obs['B1_img'][0]-obs['B1_img'][1]);nl=np.array([x['B2_img']-x['B1_img'] for x in null])
        r['interaction']=dict(value=inter,p=float((1+np.sum(nl>=inter))/(1+len(nl))))
        ind={n:dict(B1=obs['B1_img'][2][n][0]-obs['B1_img'][2][n][1],B2=obs['B2_img'][2][n][0]-obs['B2_img'][2][n][1]) for n in Dn}
        r['individual']=ind;r['n_D']=len(Dn);r['n_S']=len(Sn);AL[key]=r
        print(key,'| B2 imagery same',round(r['B2_img']['same']*100,1),'sighted',round(r['B2_img']['sighted']*100,1),'p',round(r['B2_img']['p'],3),
              '| B1 imagery same',round(r['B1_img']['same']*100,1),'sighted',round(r['B1_img']['sighted']*100,1),'p',round(r['B1_img']['p'],3),'| interaction',round(inter*100,1),'p',round(r['interaction']['p'],3),flush=True)
json.dump(AL,open('30_order_timing_controls/alpha_crossing_and_interaction.json','w'),indent=1,default=float)

# %% ---- step 25 ----
def one_cfg(band,remove,nperm=100):
    obs,null,Dn,Sn=cross_test(['B1_img','B2_img'],band,remove,nperm=nperm)
    r={}
    for c in ['B1_img','B2_img']:
        d=obs[c][0]-obs[c][1];nl=np.array([x[c] for x in null])
        r[c]=dict(same=obs[c][0],sighted=obs[c][1],diff=d,p_one_sided=float((1+np.sum(nl>=d))/(1+len(nl))) if c=='B2_img' else float((1+np.sum(nl<=d))/(1+len(nl))))
    inter=(obs['B2_img'][0]-obs['B2_img'][1])-(obs['B1_img'][0]-obs['B1_img'][1]);nl=np.array([x['B2_img']-x['B1_img'] for x in null])
    r['interaction']=dict(value=inter,p=float((1+np.sum(nl>=inter))/(1+len(nl))),null_mean=float(nl.mean()))
    r['individual']={n:dict(B1=obs['B1_img'][2][n][0]-obs['B1_img'][2][n][1],B2=obs['B2_img'][2][n][0]-obs['B2_img'][2][n][1]) for n in Dn}
    r['n_D']=len(Dn);r['n_S']=len(Sn);return (band,remove),r
cfgs=[('conv',False),('conv',True),('iaf',False),('iaf',True)]
t0=time.time();outs=Parallel(n_jobs=2)(delayed(one_cfg)(b,rm) for b,rm in cfgs);print(round(time.time()-t0),'s')
AL={}
for (band,remove),r in outs:
    key=f"{'8-13 Hz' if band=='conv' else 'individual alpha (IAF +/- 2 Hz)'}{', overall alpha removed' if remove else ''}";AL[key]=r
    print(f"{key:50s} B2 img: same {r['B2_img']['same']*100:.1f} sighted {r['B2_img']['sighted']*100:.1f} p={r['B2_img']['p_one_sided']:.3f} | B1 img: same {r['B1_img']['same']*100:.1f} sighted {r['B1_img']['sighted']*100:.1f} p={r['B1_img']['p_one_sided']:.3f} | interaction {r['interaction']['value']*100:+.1f} p={r['interaction']['p']:.3f}")
json.dump(AL,open('30_order_timing_controls/alpha_crossing_and_interaction.json','w'),indent=1,default=float)

# %% ---- step 26 ----
def spectra_paper_rule(ep):
    X=ep.copy().set_eeg_reference('average').get_data();segs=list(X);m=chunk_masks(segs);out=[]
    for s,mm in zip(segs,m):
        ps=[mne.time_frequency.psd_array_welch(s[:,c*SF:(c+1)*SF],SF,fmin=1,fmax=45,n_fft=SF,verbose=False)[0] for c in range(len(mm)) if mm[c]]
        out.append(np.mean(ps,0) if ps else None)
    return out
SPEC={}
for n in names:
    g=[x for x in glob.glob(f'{R}/data/clean_epochs/epo2/{n}_block2*_touch_motionless-epo.fif') if 'nocube' not in x and 'third' not in x]
    for cond,ff in ([('B2_touch',g[0]),('B2_img',g[0].replace('touch','imagery'))] if g else []):
        ep=mne.read_epochs(ff,preload=True);md=ep.metadata.reset_index(drop=True);P=spectra_paper_rule(ep)
        k=[i for i,p in enumerate(P) if p is not None and not (n=='P23' and md.trial[i]==15)]
        SPEC[(n,cond)]=dict(P=np.array([P[i] for i in k]),y=md['shape'].values[k],pos=md.trial.values[k].astype(int))
    g=glob.glob(f'{R}/data/clean_epochs/epo3/{n}_*-epo.fif')
    if g:
        ep=mne.read_epochs(g[0],preload=True);ep=ep.crop(0.5,4.5-1/SF);md=ep.metadata.reset_index(drop=True);P=spectra_paper_rule(ep)
        k=[i for i,p in enumerate(P) if p is not None];SPEC[(n,'B1_img')]=dict(P=np.array([P[i] for i in k]),y=md['shape'].values[k],pos=md.trial.values[k].astype(int))
print({c:int(np.median([len(v['P']) for k,v in SPEC.items() if k[1]==c])) for c in ['B1_img','B2_touch','B2_img']},'min',min(len(v['P']) for v in SPEC.values()))
pickle.dump(dict(SPEC=SPEC,CH=CH64,FR=FR,EXP=EXP),open(os.path.join(CACHE,'spec_paperrule.pkl'),'wb'))
# redo specparam table with these spectra
rows=[]
for (n,cond),v in SPEC.items():
    ps=v['P'][:,oi].mean((0,1));q=sp_fit(ps);fb=(FR>=8)&(FR<=13)
    q.update(n=n,cond=cond,group=EXP[n],alpha_conv=float(np.log10(ps[fb].mean())),alpha_rel=float(ps[fb].sum()/ps[(FR>=2)&(FR<=40)].sum()));rows.append(q)
SP=pd.DataFrame(rows);SP.to_csv('30_order_timing_controls/alpha_spectral_parameters_per_person.csv',index=False)
ST=[]
for cond in ['B1_img','B2_touch','B2_img']:
    d=SP[SP.cond==cond]
    for m_ in ['alpha_cf','alpha_pw','alpha_conv','alpha_rel','exponent','offset']:
        dd=d.dropna(subset=[m_]);gs=[dd[dd.group==g][m_].values for g in ORD];kw=kruskal(*gs);rho,pt=spearmanr(dd.group.map(ORD),dd[m_]);mw=mannwhitneyu(gs[0],gs[2])
        ST.append(dict(cond=cond,measure=m_,n_clv_loss_sighted=str([len(g) for g in gs]),mean_clv=np.mean(gs[0]),mean_loss=np.mean(gs[1]),mean_sighted=np.mean(gs[2]),kruskal_p=kw.pvalue,trend_rho=rho,trend_p=pt,clv_vs_sighted_p=mw.pvalue))
ST=pd.DataFrame(ST);ST.to_csv('30_order_timing_controls/alpha_group_tests.csv',index=False)
print(ST.round(3).to_string());print(SP.groupby(['cond','group']).alpha_present.agg(['sum','count']).to_string());print('r2 range',SP.r2.min().round(2),SP.r2.median().round(2))
for n in names:IAF[n]=float(SP[SP.n==n].alpha_cf.dropna().mean()) if SP[SP.n==n].alpha_cf.notna().any() else 10.0
t0=time.time();outs=Parallel(n_jobs=2)(delayed(one_cfg)(b,rm) for b,rm in cfgs);print(round(time.time()-t0),'s')
AL={}
for (band,remove),r in outs:
    key=f"{'8-13 Hz' if band=='conv' else 'individual alpha (IAF +/- 2 Hz)'}{', overall alpha removed' if remove else ''}";AL[key]=r
    print(f"{key:55s} B2 img: same {r['B2_img']['same']*100:.1f} sighted {r['B2_img']['sighted']*100:.1f} p={r['B2_img']['p_one_sided']:.3f} | B1 img: same {r['B1_img']['same']*100:.1f} sighted {r['B1_img']['sighted']*100:.1f} p={r['B1_img']['p_one_sided']:.3f} | interaction {r['interaction']['value']*100:+.1f} p={r['interaction']['p']:.3f}")
json.dump(AL,open('30_order_timing_controls/alpha_crossing_and_interaction.json','w'),indent=1,default=float)

# %% ---- step 27 ----
from itertools import permutations,combinations
GE=np.load(f'{R}/results/08_coordinate_geometry/geom.npz',allow_pickle=True);assert list(GE['CL'])==CL
GEO={'chamfer':GE['chamfer'],'descriptor':GE['desc_dist']};iu=np.triu_indices(5,1)
def rsa(M,G):
    obs=spearmanr(M[iu],G[iu])[0];null=[]
    for p in permutations(range(5)):
        q=np.array(p);null.append(spearmanr(M[np.ix_(q,q)][iu],G[iu])[0])
    return float(obs),float(np.mean(np.array(null)>=obs-1e-12))
GEOM={}
for k,j in JOB.items():
    if 'beep' in k:continue
    Rr,Rt,f=j['Rr'],j['Rt'],j['f'];Rte=Rt or Rr;nm=[n for n in Rr if n in Rte]
    # (1) unconstrained 5-way classifier (no geometry in the model), LOSO
    C=np.zeros((5,5))
    for te in nm:
        tr=[m for m in nm if m!=te];pr,_=flat_fit_pred(np.vstack([Rr[m][f] for m in tr]),np.concatenate([Rr[m]['y'] for m in tr]),Rte[te][f])
        for a,b in zip(Rte[te]['y'],pr):C[CL.index(a),CL.index(b)]+=1
    acc_flat=np.trace(C)/C.sum();Cn=C/C.sum(1,keepdims=True);S=(Cn+Cn.T)/2;Dconf=1-S/np.max(S);np.fill_diagonal(Dconf,0)
    # (2) EEG feature space: distance between shape-mean patterns, averaged over people
    Df=np.zeros((5,5))
    for n in nm:
        Mn=np.array([Rte[n][f][Rte[n]['y']==s].mean(0) for s in CL]);Df+=np.linalg.norm(Mn[:,None]-Mn[None],axis=2)
    Df/=len(nm)
    r=dict(feature=f,flat_accuracy=float(acc_flat),confusion=C.tolist())
    for g,G in GEO.items():
        r[f'confusion_vs_{g}']=rsa(Dconf,G);r[f'eegspace_vs_{g}']=rsa(Df,G)
    # (3) leave-one-shape-out attribute generalisation (held-out person AND held-out shape); null = every other split of the 5 shapes with the same sizes
    for att,Sset in [('curved',CURVED),('pointed',POINTED)]:
        def loso_shape(split):
            hits=[]
            for te in nm:
                tr=[m for m in nm if m!=te]
                for s in CL:
                    Xtr=np.vstack([Rr[m][f][Rr[m]['y']!=s] for m in tr]);ytr=np.concatenate([Rr[m]['y'][Rr[m]['y']!=s] for m in tr])
                    if len(set(q in split for q in ytr))<2:continue
                    sc=StandardScaler().fit(Xtr);c=LogisticRegression(C=0.01,max_iter=2000,class_weight='balanced').fit(sc.transform(Xtr),np.array([q in split for q in ytr]))
                    Xt=Rte[te][f][Rte[te]['y']==s]
                    if len(Xt):hits+=list(c.predict(sc.transform(Xt))==(s in split))
            return float(np.mean(hits))
        obs=loso_shape(Sset);alts=[set(c) for c in combinations(CL,len(Sset)) if set(c)!=Sset]
        nul=[loso_shape(a) for a in alts]
        r[f'leave_shape_out_{att}']=dict(acc=obs,rank_p=float((1+np.sum(np.array(nul)>=obs))/(1+len(nul))),other_splits_mean=float(np.mean(nul)),other_splits=[sorted(a) for a in alts],other_acc=nul)
    GEOM[k]=r
    print(k,f,'flat acc',round(acc_flat*100,1),'| confusion~chamfer',np.round(r['confusion_vs_chamfer'],3),'descriptor',np.round(r['confusion_vs_descriptor'],3),
          '| EEG space~chamfer',np.round(r['eegspace_vs_chamfer'],3),'descriptor',np.round(r['eegspace_vs_descriptor'],3),
          '| LOSO-shape curved',round(r['leave_shape_out_curved']['acc']*100,1),'p',round(r['leave_shape_out_curved']['rank_p'],2),'pointed',round(r['leave_shape_out_pointed']['acc']*100,1),'p',round(r['leave_shape_out_pointed']['rank_p'],2),flush=True)
json.dump(GEOM,open('30_order_timing_controls/geometry_controls.json','w'),indent=1,default=float)

# %% ---- step 28 ----
from figure_helpers import apply_figure_style,set_frame,panel_letter,goodness_arrow,panel_crops,render_check
import matplotlib.pyplot as plt
apply_figure_style()
FS=json.load(open(f'{R}/results/16_accuracy_boosting/final_res_sig.json'))
nl=json.load(open(os.path.join(CACHE,'refit_null.json')))
def rp(k):v=nl[k];a=np.array(v['null']);return v['obs'],(1+np.sum(a>=v['obs']))/(1+len(a))
COND4=['Block 1 · imagery','Block 2 · touch to imagery','Block 3 · picture onset','Block 3 · imagery']
LAB4=['B1 imagery\n(after spoken word)','B2 touch → imagery','B3 picture onset','B3 imagery\n(after picture)']
TESTS=[('Paper (same-order\npermutation)',lambda k:(FS[k]['acc'],FS[k]['p'])),
       ('Classifier retrained\nper permutation',rp),
       ('Leave one round out',lambda k:CTRL[(k,'leave-one-round-out')]),
       ('Trial-order trend\nremoved',lambda k:CTRL[(k,'trial-position trend removed')])]
mk=['o','s','D','^'];col=['#222222','#1f6fb4','#d17a00','#6a3d9a']
rows=[]
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(7.2,3.4),gridspec_kw=dict(width_ratios=[1.35,1]))
for i,k in enumerate(COND4):
    for j,(tn,fn) in enumerate(TESTS):
        a,p=fn(k);y=i+(j-1.5)*0.18;rows.append(dict(condition=k,test=tn.replace('\n',' '),accuracy=a,p=p))
        ax1.plot(a*100,y,mk[j],ms=5.5,mfc=col[j] if p<0.05 else 'white',mec=col[j],mew=1.2,label=tn if i==0 else None)
ax1.axvline(20,color='#6B6B6B',lw=0.8,ls='--');ax1.set_yticks(range(4));ax1.set_yticklabels(LAB4);ax1.invert_yaxis()
ax1.set_xlabel('Accuracy, new participants (%)');ax1.set_xlim(14,36);ax1.set_title('Paper results under order controls')
ax1.legend(loc='lower right',fontsize=7,handletextpad=0.3,borderaxespad=0.2,labelspacing=0.5)
ax1.text(20.3,-0.55,'chance',color='#6B6B6B',fontsize=7)
W=[('Before beep\n(−2 to 0 s)','B1_pre'),('Beep, before word\n(0 to 1.5 s)','B1_beep_true [final]'),('Paper window\n(word +0.3 to +4.5 s)','B1_ref'),
   ('After word ends\n(+0.2 to +2.2 s)','B1_late_offset_aligned_early'),('After word ends\n(+1 to +4 s)','B1_late')]
for i,(lab,k) in enumerate(W):
    a,p=RES[k]['acc'],RES[k]['p'];rows.append(dict(condition='Block 1 window',test=lab.replace('\n',' '),accuracy=a,p=p))
    ax2.plot(a*100,i,'o',ms=6,mfc='#222222' if p<0.05 else 'white',mec='#222222',mew=1.2)
    ax2.text(a*100+0.8,i,f'p={p:.3f}' if p>=0.001 else 'p<0.001',va='center',fontsize=7)
ax2.axvline(20,color='#6B6B6B',lw=0.8,ls='--');ax2.set_yticks(range(len(W)));ax2.set_yticklabels([w[0] for w in W]);ax2.invert_yaxis()
ax2.set_xlim(14,46);ax2.set_xlabel('Accuracy, new participants (%)');ax2.set_title('Block 1: shape decoded before the word')
panel_letter(ax1,'a');panel_letter(ax2,'b',dx=-0.62)
fig.tight_layout(w_pad=1.0)
pd.DataFrame(rows).to_csv('30_order_timing_controls/fig1_timing_controls.csv',index=False)
# Methods:
# 1. The paper's final decoding system (hierarchical logistic regression, nested choice of band-power / THINGS-embedding / combined features) was rebuilt and reproduced the paper's accuracies; each point is mean accuracy over held-out participants (leave-one-participant-out), chance 20%.
# 2. (a) Black: the paper's values. Blue: same features, but the null distribution retrains the classifier for each of 500 shuffles of which trial positions carry which shape (same shuffle for everyone). Orange: train on two rounds and test on the third, with participants held out. Purple: linear and quadratic trends over trial position removed from each person's features first.
# 3. (b) Block 1 windows cut from the cleaned continuous recordings and decoded with the same system; windows after the word start at each word's own end, measured from the sound files, and stop 0.1 s before the next beep.
# 4. Filled markers: p < 0.05 (one-sided permutation test; same-order permutation in b and in the black, orange and purple points of a).
fig.savefig('30_order_timing_controls/fig1_timing_controls.png');
found=render_check(fig,final_width_in=7.2,min_pt=7);print({k:v for k,v in found.items() if v})
from PIL import Image
scratch=pathlib.Path(CACHE);im=Image.open('30_order_timing_controls/fig1_timing_controls.png');print(im.size)
im.resize((720,round(im.height*720/im.width))).save(scratch/'whole.png');plt.close(fig)

# %% ---- step 29 ----
apply_figure_style()
rows=[]
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(6.7,3.9),gridspec_kw=dict(width_ratios=[1.25,1]))
for i,k in enumerate(COND4):
    for j,(tn,fn) in enumerate(TESTS):
        a,p=fn(k);y=i+(j-1.5)*0.18;rows.append(dict(condition=k,test=tn.replace('\n',' '),accuracy=a,p=p))
        ax1.plot(a*100,y,mk[j],ms=5.5,mfc=col[j] if p<0.05 else 'white',mec=col[j],mew=1.2,label=tn.replace('\n',' ') if i==0 else None)
ax1.axvline(20,color='#6B6B6B',lw=0.8,ls='--');ax1.set_yticks(range(4));ax1.set_yticklabels(LAB4);ax1.set_ylim(3.6,-0.6)
ax1.set_xlabel('Accuracy, new participants (%)');ax1.set_xlim(14,36);ax1.set_xticks([15,20,25,30,35]);ax1.set_xticklabels(['15','20\nchance','25','30','35'])
ax1.set_title('Paper results under order controls',pad=46)
ax1.legend(loc='lower left',bbox_to_anchor=(-0.02,1.0),ncol=2,fontsize=8,handletextpad=0.3,columnspacing=0.8,borderaxespad=0.2)
for i,(lab,k) in enumerate(W):
    a,p=RES[k]['acc'],RES[k]['p'];rows.append(dict(condition='Block 1 window',test=lab.replace('\n',' '),accuracy=a,p=p))
    ax2.plot(a*100,i,'o',ms=6,mfc='#222222' if p<0.05 else 'white',mec='#222222',mew=1.2)
    ax2.text(a*100+1.0,i,f'p = {p:.3f}' if p>=0.001 else 'p < 0.001',va='center',fontsize=8)
ax2.axvline(20,color='#6B6B6B',lw=0.8,ls='--');ax2.set_yticks(range(len(W)));ax2.set_yticklabels([w[0] for w in W]);ax2.set_ylim(len(W)-0.5,-0.5)
ax2.set_xlim(14,48);ax2.set_xticks([20,30,40]);ax2.set_xticklabels(['20\nchance','30','40']);ax2.set_xlabel('Accuracy, new participants (%)');ax2.set_title('Block 1: shape is decoded before the word',pad=46)
panel_letter(ax1,'a',dy=1.25);panel_letter(ax2,'b',dx=-0.6,dy=1.25)
fig.tight_layout(w_pad=0.8)
pd.DataFrame(rows).to_csv('30_order_timing_controls/fig1_timing_controls.csv',index=False)
# Methods:
# 1. The paper's final decoding system (hierarchical logistic regression, nested choice of band-power / THINGS-embedding / combined features) was rebuilt and reproduced the paper's accuracies; each point is mean accuracy over held-out participants (leave-one-participant-out), chance 20%.
# 2. (a) Black: the paper's values. Blue: same features, but the null distribution retrains the classifier for each of 500 shuffles of which trial positions carry which shape (same shuffle for everyone). Orange: train on two rounds and test on the third, with participants held out. Purple: linear and quadratic trends over trial position removed from each person's features first.
# 3. (b) Block 1 windows cut from the cleaned continuous recordings and decoded with the same system; windows after the word start at each word's own end, measured from the sound files, and stop 0.1 s before the next beep.
# 4. Filled markers: p < 0.05 (one-sided permutation test; same-order permutation in b and in the black, orange and purple points of a).
fig.savefig('30_order_timing_controls/fig1_timing_controls.png')
found=render_check(fig,final_width_in=7.2,min_pt=7);print({k:v for k,v in found.items() if v})
im=Image.open('30_order_timing_controls/fig1_timing_controls.png');print(im.size,round(im.size[0]/400,2),'in')
plt.close(fig)

# %% ---- step 30 ----
apply_figure_style()
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(6.6,3.9),gridspec_kw=dict(width_ratios=[1.25,1]))
for i,k in enumerate(COND4):
    for j,(tn,fn) in enumerate(TESTS):
        a,p=fn(k);y=i+(j-1.5)*0.18
        ax1.plot(a*100,y,mk[j],ms=5.5,mfc=col[j] if p<0.05 else 'white',mec=col[j],mew=1.2,label=tn.replace('\n',' ') if i==0 else None)
ax1.axvline(20,color='#6B6B6B',lw=0.8,ls='--');ax1.set_yticks(range(4));ax1.set_yticklabels(LAB4);ax1.set_ylim(3.6,-0.6)
ax1.set_xlabel('Accuracy, new participants (%)');ax1.set_xlim(14,36);ax1.set_xticks([15,20,25,30,35]);ax1.set_xticklabels(['15','20\nchance','25','30','35'])
ax1.set_title('Paper results under order controls',pad=46)
ax1.legend(loc='lower left',bbox_to_anchor=(-0.02,1.0),ncol=2,fontsize=8,handletextpad=0.3,columnspacing=0.8,borderaxespad=0.2)
for i,(lab,k) in enumerate(W):
    a,p=RES[k]['acc'],RES[k]['p']
    ax2.plot(a*100,i,'o',ms=6,mfc='#222222' if p<0.05 else 'white',mec='#222222',mew=1.2)
    ax2.text(a*100+1.8,i,f'p = {p:.3f}' if p>=0.001 else 'p < 0.001',va='center',fontsize=8)
ax2.axvline(20,color='#6B6B6B',lw=0.8,ls='--');ax2.set_yticks(range(len(W)));ax2.set_yticklabels([w[0] for w in W]);ax2.set_ylim(len(W)-0.5,-0.5)
ax2.set_xlim(14,50);ax2.set_xticks([20,30,40]);ax2.set_xticklabels(['20\nchance','30','40']);ax2.set_xlabel('Accuracy, new participants (%)');ax2.set_title('Block 1: decoded before the word',pad=46)
panel_letter(ax1,'a',dy=1.25);panel_letter(ax2,'b',dx=-0.6,dy=1.25)
fig.tight_layout(w_pad=0.8)
# Methods:
# 1. The paper's final decoding system (hierarchical logistic regression, nested choice of band-power / THINGS-embedding / combined features) was rebuilt and reproduced the paper's accuracies; each point is mean accuracy over held-out participants (leave-one-participant-out), chance 20%.
# 2. (a) Black: the paper's values. Blue: same features, but the null distribution retrains the classifier for each of 500 shuffles of which trial positions carry which shape (same shuffle for everyone). Orange: train on two rounds and test on the third, with participants held out. Purple: linear and quadratic trends over trial position removed from each person's features first.
# 3. (b) Block 1 windows cut from the cleaned continuous recordings and decoded with the same system; windows after the word start at each word's own end, measured from the sound files, and stop 0.1 s before the next beep.
# 4. Filled markers: p < 0.05 (one-sided permutation test; same-order permutation in b and in the black, orange and purple points of a).
fig.savefig('30_order_timing_controls/fig1_timing_controls.png')
found=render_check(fig,final_width_in=7.2,min_pt=7);print({k:v for k,v in found.items() if v})
im=Image.open('30_order_timing_controls/fig1_timing_controls.png');print(im.size,round(im.size[0]/400,2),'in')
im.resize((720,round(im.height*720/im.width))).save(scratch/'whole.png')
plt.close(fig)

# %% ---- step 31 ----
apply_figure_style()
GCOL={'sighted':'#222222','typical vision then lost':'#d17a00','congenitally limited vision':'#1f6fb4'}
GLS={'sighted':'-','typical vision then lost':'--','congenitally limited vision':'-.'}
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(6.6,3.3),gridspec_kw=dict(width_ratios=[1,1.15]))
fm_=(FR>=2)&(FR<=40);ends=[]
for g in ['sighted','typical vision then lost','congenitally limited vision']:
    S_=np.array([np.log10(SPEC[(n,'B2_img')]['P'][:,oi].mean((0,1)))[fm_] for n in names if (n,'B2_img') in SPEC and EXP[n]==g])
    for s in S_:ax1.plot(FR[fm_],s+12,color=GCOL[g],lw=0.4,alpha=0.25)
    m=S_.mean(0)+12;ax1.plot(FR[fm_],m,color=GCOL[g],lw=1.8,ls=GLS[g]);ends.append((g,len(S_)))
ax1.axvspan(8,13,color='#DDDDDD',zorder=0,lw=0)
ax1.set_xlabel('Frequency (Hz)');ax1.set_ylabel('Occipital power, log$_{10}$ (V²/Hz) + 12');ax1.set_title('Touch imagery, blindfolded')
ax1.legend(handles=[plt.Line2D([],[],color=GCOL[g],ls=GLS[g],lw=1.8,label=f'{g} (n={k})') for g,k in ends],loc='upper right',fontsize=7.5,handlelength=2.2)
ax1.text(10.5,ax1.get_ylim()[0]+0.05,'8–13 Hz',ha='center',va='bottom',fontsize=7.5,color='#6B6B6B')
keys=list(AL);short=['8–13 Hz','8–13 Hz,\noverall alpha\nremoved','IAF ± 2 Hz','IAF ± 2 Hz,\noverall alpha\nremoved']
rng_=np.random.default_rng(1)
for i,k in enumerate(keys):
    v=AL[k];ind=np.array([d['B2']-d['B1'] for d in v['individual'].values()])*100
    ax2.scatter(i+rng_.uniform(-0.12,0.12,len(ind)),ind,s=14,color='#1f6fb4',alpha=0.55,lw=0)
    ax2.plot([i-0.25,i+0.25],[v['interaction']['value']*100]*2,color='#222222',lw=2)
    p=v['interaction']['p'];ax2.text(i,max(ind)+6,f'p = {p:.2f}',ha='center',fontsize=7.5)
ax2.axhline(0,color='#6B6B6B',lw=0.8,ls='--');ax2.set_xticks(range(4));ax2.set_xticklabels(short);ax2.set_xlim(-0.5,3.5)
ax2.set_ylabel('Own-group minus sighted training,\nB2 minus B1 (percentage points)');ax2.set_title('Table 6 interaction per person (n=8)')
ax2.set_ylim(-30,78)
panel_letter(ax1,'a');panel_letter(ax2,'b',dx=-0.3)
fig.tight_layout(w_pad=1.2)
# Methods: fig2_alpha.png
# 1. Spectra: Welch power (1-s windows) from the clean 1-s segments of each Block 2 imagery trial (paper's stage-20 rule: >150 µV after 1 Hz high-pass or muscle power above median+3·MAD dropped), averaged over trials and nine occipital channels (O1, Oz, O2, PO3, PO4, POz, PO7, PO8, Iz); thin lines are people, thick lines group means.
# 2. Panel b repeats the paper's group-crossing test for the congenitally limited vision group: a classifier trained on 4 others of the same group versus on 4 sighted people (10 random draws each), in Block 1 imagery and Block 2 imagery.
# 3. Each dot is one person's (own-group minus sighted) accuracy in Block 2 minus the same in Block 1; the bar is the group mean; p from 100 group-label shuffles applied to both blocks together.
# 4. Features: log alpha power per channel, either 8–13 Hz or each person's individual alpha frequency (IAF, the peak from spectral parameterisation) ± 2 Hz, optionally with the trial's mean alpha across channels subtracted.
fig.savefig('30_order_timing_controls/fig2_alpha.png')
found=render_check(fig,final_width_in=7.2,min_pt=7);print({k:v for k,v in found.items() if v})
im=Image.open('30_order_timing_controls/fig2_alpha.png');print(im.size,round(im.size[0]/400,2),'in')
plt.close(fig)
for k in keys:print(k,'per-person interaction > 0:',sum(d['B2']-d['B1']>0 for d in AL[k]['individual'].values()),'of',len(AL[k]['individual']))

# %% ---- step 32 ----
apply_figure_style()
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(6.6,3.3),gridspec_kw=dict(width_ratios=[1,1.15]))
for g in ['sighted','typical vision then lost','congenitally limited vision']:
    S_=np.array([np.log10(SPEC[(n,'B2_img')]['P'][:,oi].mean((0,1)))[fm_] for n in names if (n,'B2_img') in SPEC and EXP[n]==g])
    for s in S_:ax1.plot(FR[fm_],s+12,color=GCOL[g],lw=0.4,alpha=0.25)
    ax1.plot(FR[fm_],S_.mean(0)+12,color=GCOL[g],lw=1.8,ls=GLS[g])
ax1.axvspan(8,13,color='#DDDDDD',zorder=0,lw=0);ax1.set_ylim(-1.3,2.6)
ax1.set_xlabel('Frequency (Hz)');ax1.set_ylabel('Occipital power, log$_{10}$ (V²/Hz) + 12');ax1.set_title('Touch imagery, blindfolded')
ax1.legend(handles=[plt.Line2D([],[],color=GCOL[g],ls=GLS[g],lw=1.8,label=f'{g} (n={k})') for g,k in ends],loc='upper right',fontsize=7.5,handlelength=2.2)
ax1.text(10.5,-1.25,'8–13 Hz',ha='center',va='bottom',fontsize=7.5,color='#6B6B6B')
rng_=np.random.default_rng(1)
for i,k in enumerate(keys):
    v=AL[k];ind=np.array([d['B2']-d['B1'] for d in v['individual'].values()])*100
    ax2.scatter(i+rng_.uniform(-0.12,0.12,len(ind)),ind,s=14,color='#1f6fb4',alpha=0.55,lw=0)
    ax2.plot([i-0.25,i+0.25],[v['interaction']['value']*100]*2,color='#222222',lw=2)
    ax2.text(i,max(ind)+6,f"p = {v['interaction']['p']:.2f}",ha='center',fontsize=7.5)
ax2.axhline(0,color='#6B6B6B',lw=0.8,ls='--');ax2.set_xticks(range(4));ax2.set_xticklabels(short);ax2.set_xlim(-0.5,3.5)
ax2.set_ylabel('Own-group minus sighted training,\nB2 minus B1 (percentage points)');ax2.set_title('Table 6 interaction per person (n=8)');ax2.set_ylim(-30,78)
panel_letter(ax1,'a');panel_letter(ax2,'b',dx=-0.3)
fig.tight_layout(w_pad=1.2)
# Methods: fig2_alpha.png
# 1. Spectra: Welch power (1-s windows) from the clean 1-s segments of each Block 2 imagery trial (paper's stage-20 rule: >150 µV after 1 Hz high-pass or muscle power above median+3·MAD dropped), averaged over trials and nine occipital channels (O1, Oz, O2, PO3, PO4, POz, PO7, PO8, Iz); thin lines are people, thick lines group means.
# 2. Panel b repeats the paper's group-crossing test for the congenitally limited vision group: a classifier trained on 4 others of the same group versus on 4 sighted people (10 random draws each), in Block 1 imagery and Block 2 imagery.
# 3. Each dot is one person's (own-group minus sighted) accuracy in Block 2 minus the same in Block 1; the bar is the group mean; p from 100 group-label shuffles applied to both blocks together.
# 4. Features: log alpha power per channel, either 8–13 Hz or each person's individual alpha frequency (IAF, the peak from spectral parameterisation) ± 2 Hz, optionally with the trial's mean alpha across channels subtracted.
fig.savefig('30_order_timing_controls/fig2_alpha.png')
found=render_check(fig,final_width_in=7.2,min_pt=7);print({k:v for k,v in found.items() if v})
plt.close(fig)

# %% ---- step 33 ----
f1=pd.read_csv('30_order_timing_controls/fig1_timing_controls.csv')
def g(c,t):r=f1[(f1.condition==c)&(f1.test==t)].iloc[0];return f"{r.accuracy*100:.1f}% (p={r.p:.3f})"
T=[t.replace('\n',' ') for t,_ in TESTS]
tab1="| Finding | "+" | ".join(T)+" |\n|---|"+"---|"*4+"\n"+"\n".join(f"| {l.replace(chr(10),' ')} | "+" | ".join(g(k,t) for t in T)+" |" for k,l in zip(COND4,LAB4))
rb=REFIT_b=nl['Block 1 · beep window (before the word)'];rbn=np.array(rb['null'])
tab2="| Block 1 window | Accuracy | p |\n|---|---|---|\n"+"\n".join(f"| {lab.replace(chr(10),' ')} | {RES[k]['acc']*100:.1f}% | {RES[k]['p']:.3f} |" for lab,k in W)
G_=GEOM
tab3="| Condition | Unconstrained accuracy | Confusions vs CAD (Chamfer), rho, p | EEG space vs CAD (Chamfer), rho, p | Leave-shape-out curvature | Leave-shape-out pointedness |\n|---|---|---|---|---|---|\n"+"\n".join(
 f"| {k} | {v['flat_accuracy']*100:.1f}% | {v['confusion_vs_chamfer'][0]:.2f}, {v['confusion_vs_chamfer'][1]:.2f} | {v['eegspace_vs_chamfer'][0]:.2f}, {v['eegspace_vs_chamfer'][1]:.2f} | {v['leave_shape_out_curved']['acc']*100:.1f}% (rank p={v['leave_shape_out_curved']['rank_p']:.1f}) | {v['leave_shape_out_pointed']['acc']*100:.1f}% (rank p={v['leave_shape_out_pointed']['rank_p']:.1f}) |" for k,v in G_.items())
tab4="| Alpha definition | B2 imagery: own group / sighted (p) | B1 imagery: own group / sighted (p) | Interaction (p) | People with interaction > 0 |\n|---|---|---|---|---|\n"+"\n".join(
 f"| {k} | {v['B2_img']['same']*100:.1f}% / {v['B2_img']['sighted']*100:.1f}% ({v['B2_img']['p_one_sided']:.2f}) | {v['B1_img']['same']*100:.1f}% / {v['B1_img']['sighted']*100:.1f}% ({v['B1_img']['p_one_sided']:.2f}) | {v['interaction']['value']*100:+.1f} points ({v['interaction']['p']:.2f}) | {sum(d['B2']-d['B1']>0 for d in v['individual'].values())} of {v['n_D']} |" for k,v in AL.items())
STt=ST.copy();sel=STt[STt.measure.isin(['alpha_cf','alpha_pw','alpha_conv','exponent'])]
nm_={'alpha_cf':'Individual alpha frequency (Hz)','alpha_pw':'Alpha peak above aperiodic (log10)','alpha_conv':'8–13 Hz power (log10)','exponent':'Aperiodic exponent'}
tab5="| Condition | Measure | Limited vision from birth | Typical vision then lost | Sighted | Ordered trend p | Limited vs sighted p |\n|---|---|---|---|---|---|---|\n"+"\n".join(
 f"| {r.cond} | {nm_[r.measure]} | {r.mean_clv:.2f} | {r.mean_loss:.2f} | {r.mean_sighted:.2f} | {r.trend_p:.3f} | {r.clv_vs_sighted_p:.3f} |" for r in sel.itertuples())
pres=SP.groupby(['cond','group']).alpha_present.agg(['sum','count'])
md=f"""# Reviewer controls requested by Dr Maurer (8 Dec 2026)

All analyses use the data in the `EEG-Artificial-Vision` repository. The paper's final decoding system was rebuilt and reproduces the published accuracy exactly (Block 1 imagery 26.8%). Chance is 20% throughout; validation always holds out the test participant.

## 1. What is the classifier decoding?

![Decoding under order controls](fig1_timing_controls.png)

Figure 1. (a) The four published decoding results under three stricter tests. (b) Block 1, decoded in windows before, during and after the spoken word. Filled markers: p < 0.05.

**The design confound.** Stimulus order and timing were the same for every participant, so trial position fully determines the shape label: a decision tree on trial position alone classifies 100% of trials in every block. Interval-only and position-only linear models reach 20–53% (`part1_timing_controls.json`, key TIMING).

**The paper's permutation test does not protect against this.** It shuffles labels after training. If the EEG carries anything that changes with trial position (drift, habituation, timing), a classifier trained on the real labels learns the position→shape table, and the shuffled labels cannot. The stricter null retrains the classifier for each of 500 shuffles of the position→shape table, keeping the order shared across people. Its mean accuracy is above 20% in every condition, which confirms that trial position is learnable from these EEG features.

{tab1}

`fig1_timing_controls.csv`

**Block 1 decodes before the word is heard.** In the 1.5 s after the beep, which is identical for every shape and ends before any word begins, the shape is decoded at 37.7% (same-order permutation p < 0.001; retrained null p = {(1+np.sum(rbn>=rb['obs']))/(1+len(rbn)):.3f}, 500 shuffles). This survives leave-one-round-out (34.6%, p < 0.001) and trend removal (36.7%, p < 0.001). The 2 s before the beep is at chance (19.4%, p = 0.60), and so is decoding of the previous trial's shape from that window (15.9%).

{tab2}

The beep-to-word delay differs by shape (cone, cube, sphere about 1.5–1.6 s; pyramid 2.6 s; cylinder 2.8 s) and word length differs (0.21–0.59 s), measured from the sound files. The intervals between trials do not explain the beep-window effect: the true label order is no more predictable from the preceding interval than random orders are (B1 1-nearest-neighbour 7% versus 12%). The latency of the first negative wave of the beep response (N1) differs by shape (Friedman p = 0.017), while its size does not (p = 0.83). The most likely explanation is a timing artefact: Block 1 trial times come from the planned schedule, not from per-trial measured onsets, and sound playback may start with a file-dependent delay. This is an interpretation that needs checking against the PsychoPy logs or an audio channel.

**Late imagery in Block 1.** Restricted to windows after each word ends, decoding is weak: +0.2 to +2.2 s gives 24.2% (p = 0.032); +1 to +4 s gives 22.7% (p = 0.088).

**Summary of point 1.**
- Block 1 imagery does not survive these controls (leave-one-round-out 17.3%; retrained null p = 0.06; trend removed p = 0.11), and Block 1 carries shape information before the word.
- Block 3 picture onset and Block 3 imagery hold under two of the three controls each.
- Block 2 touch→imagery transfer holds under the retrained null (p = 0.006), is marginal across rounds (p = 0.059), and does not survive trend removal (p = 0.25).
- Upcoming shape cannot be decoded before trial onset in any block (Block 1 19.4%, Block 2 20.5%, Block 3 12.6%).
- The round (first, second, third pass through the five shapes) is decodable above 33% chance in Block 2 (40.2%), Block 3 picture onset (38.8%) and the Block 1 beep window (39.2%).

## 2. Alpha rhythm

Spectra were computed from clean 1-s segments with the paper's stage-20 rule. Each spectrum was averaged over nine occipital channels and parameterised with specparam 2.0.0rc7 (2–40 Hz, fixed aperiodic, peaks 1–8 Hz wide). Alpha counts as present when a peak at 7–14 Hz rises at least 0.1 log units above the aperiodic fit.

**Nearly everyone has an alpha peak.** In Block 1 imagery: limited vision from birth {pres.loc[('B1_img','congenitally limited vision'),'sum']}/{pres.loc[('B1_img','congenitally limited vision'),'count']}, sighted {pres.loc[('B1_img','sighted'),'sum']}/{pres.loc[('B1_img','sighted'),'count']}, typical vision then lost {pres.loc[('B1_img','typical vision then lost'),'sum']}/{pres.loc[('B1_img','typical vision then lost'),'count']}. Fit quality ranges from R² = {SP.r2.min():.2f} to {SP.r2.max():.2f} (median {SP.r2.median():.2f}).

{tab5}

`alpha_group_tests.csv`

- The individual alpha frequency does not differ between groups.
- The aperiodic exponent does not differ either, so the group difference is not a change in the aperiodic background.
- The ordered decrease (sighted > lost > limited from birth) appears in 8–13 Hz power (trend p = 0.02–0.03) and, more weakly, in the alpha peak above the aperiodic fit (trend p = 0.07–0.10).

![Occipital spectra and the Table 6 interaction](fig2_alpha.png)

Figure 2. (a) Occipital spectra during touch imagery (Block 2), per person and group mean. (b) The Table 6 interaction per person, under four definitions of the alpha feature.

## 3. Table 6 crossover, tested directly

For each of the 8 participants with limited vision from birth, the interaction is computed as (own-group training minus sighted training) in Block 2 imagery minus the same in Block 1 imagery. One group-label shuffle is applied to both blocks together (100 shuffles).

{tab4}

`alpha_crossing_and_interaction.json`

- With the paper's 8–13 Hz features the crossover is reproduced and the interaction is significant (+24.6 points, p = 0.01), positive in all 8 people.
- It weakens when each trial's overall alpha level is removed (p = 0.14).
- It does not survive individual alpha bands (p = 0.23 and 0.37).

So the crossover depends on overall alpha level and on the fixed band edges. This fits Drew's caution: it may reflect alpha amplitude or state differences rather than a different representational format.

## 4. Geometry

An unconstrained 5-way classifier was used, with no curvature or pointedness in the model. Its confusions and the EEG feature space were compared with CAD shape distances by Spearman correlation, using an exact test over all 120 relabelings. Generalisation to an unseen shape: curvature and pointedness classifiers were trained on 4 shapes and tested on the 5th, in a held-out person. They were compared with every other split of the five shapes of the same size.

{tab3}

`geometry_controls.json`

- No condition shows geometric structure that emerges without being built in.
- Attribute decoding does not generalise to an unseen shape (35.8–48.6%, chance 50%; never better than arbitrary splits).
- The published geometry results therefore depend on the geometry given to the hierarchical classifier.

## 5. What this means for the next study

The analyses support Drew's main recommendation. The next experiment should:

- randomise order and timing independently per participant;
- record actual sound and stimulus onsets per trial (photodiode or audio channel);
- make the beep-to-word interval the same for every shape;
- increase repetitions;
- pre-register the alpha interaction.

## Files and methods notes

- `part1_timing_controls.json`: all decoding controls.
- `fig1_timing_controls.csv`: the values in Figure 1.
- `alpha_spectral_parameters_per_person.csv`, `alpha_group_tests.csv`, `alpha_crossing_and_interaction.json`: spectral parameters, group tests and the crossing analyses.
- `geometry_controls.json`: the geometry controls.

Notes on the methods:

- The THINGS encoder was run in numpy from the saved weights; it reproduces the saved embeddings to 1e-7.
- New windows were cut from the cleaned continuous recordings. On the paper's own window they correlate r = 0.98 (band power) and r = 0.997 (embeddings) with the saved features.
- The retrained null and the round/trend controls use the feature set the final system chose most often for each condition.
- Permutation p values have a resolution of 1/(n+1).
"""
open('30_order_timing_controls/REPORT.md','w').write(md);print(len(md))

# %% ---- step 35 ----
import os,glob,json,numpy as np,pandas as pd,mne,warnings;warnings.filterwarnings('ignore');mne.set_log_level('ERROR')
os.chdir(RES)
import xml.etree.ElementTree as ET
t=ET.parse(f'{R}/experiment/sounds_exp2.psyexp').getroot()
PROG=[]
for comp in t.iter('SoundComponent'):
    p={x.get('name'):x.get('val') for x in comp.iter('Param')};PROG.append(dict(start=float(p['startVal']),stop=float(p['stopVal']),file=os.path.basename(p['sound']).replace('.wav','')))
PROG=pd.DataFrame(PROG);PROG['trial']=np.arange(1,16)
WORD={'cone':(1.615,1.942),'cube':(1.583,1.79),'sphere':(1.537,1.836),'pyramid':(2.599,3.092),'cylinder':(2.822,3.409)}  # measured from the sound files
PROG['word_on']=PROG.file.map(lambda s:WORD[s][0]);PROG['word_heard']=PROG.word_on<PROG.stop
print(PROG.to_string())
# EEG: fronto-central auditory channels, beep-locked (schedule), 1-20 Hz
CH=['FCz','Cz','FC1','FC2','C1','C2','Fz']
tt=None;ER=[]
for f in sorted(glob.glob(f'{R}/data/clean_epochs/epo3/*-epo.fif')):
    n=os.path.basename(f).split('_')[0];m=mne.read_epochs(f,preload=False).metadata.reset_index(drop=True)
    g=glob.glob(f'{R}/data/clean_continuous/{n}_block1*_clean_raw.fif')[0]
    r=mne.io.read_raw_fif(g,preload=True).set_eeg_reference('average').filter(1,20).pick(CH);x=r.get_data().mean(0)*1e6;sf=r.info['sfreq']
    tt=np.arange(-0.2,4.0,1/sf)
    for tr,on in zip(m.trial,m.sound_onset_s):
        a=int(round((on-0.2)*sf));seg=x[a:a+len(tt)]
        if len(seg)==len(tt) and np.ptp(seg)<120:ER.append(dict(n=n,trial=int(tr),erp=seg-seg[:int(0.2*sf)].mean()))
E=pd.DataFrame(ER).merge(PROG[['trial','stop','file','word_heard']],on='trial')
print('trials',len(E),'people',E.n.nunique())
def ga(mask):return np.mean(np.stack([np.mean(np.stack(d.erp.values),0) for _,d in E[mask].groupby('n')]),0)
def win(x,a,b):i=(tt>=a)&(tt<b);return x[i]
cut1=E.stop==1.0;cut25=E.stop==2.5
G1=ga(cut1);G25=ga(cut25)
# offset response: N1 ~ 0.1 s after sound stops (1.0 s stop vs natural beep end at 1.12 s)
for lab,G in [('stopped at 1.0 s',G1),('stopped at 2.5 s',G25)]:
    seg=win(G,1.0,1.4);ts=tt[(tt>=1.0)&(tt<1.4)];print(lab,'min in 1.0-1.4 s:',round(seg.min(),2),'uV at',round(ts[seg.argmin()],3),'s')
np.savez(os.path.join(CACHE,'b1_heard_erp.npz'),tt=tt,G1=G1,G25=G25)

# %% ---- step 36 ----
from scipy.stats import wilcoxon
sf=256;dt=1/sf
def amp(erp,t0):  # N1-P2 peak-to-peak locked to t0, baseline t0-0.1..t0
    i=lambda a,b:(tt>=t0+a)&(tt<t0+b);b=erp[i(-0.1,0)].mean()
    return (erp[i(0.15,0.28)].max()-b)-(erp[i(0.07,0.15)].min()-b)
rows=[]
for (n,tr),d in E.groupby(['n','trial']):
    e=d.erp.values[0];w=PROG.set_index('trial').loc[tr]
    rows.append(dict(n=n,trial=tr,file=w.file,stop=w.stop,word=amp(e,w.word_on),silent_ctrl=amp(e,w.word_on+0.8) if w.word_on+1.1<tt[-1] else np.nan,
                     beep=amp(e,0.0),end_at_1_0=amp(e,1.0),end_at_1_12=amp(e,1.12)))
A=pd.DataFrame(rows)
P=A[A.trial!=1].groupby('n')[['word','silent_ctrl','beep']].mean()
print('Word moment vs silent control (trials 2-15, per-person means):');print(P.mean().round(2).to_dict(),'Wilcoxon word>control p=',round(wilcoxon(P.word,P.silent_ctrl,alternative='greater').pvalue,3))
print('Beep onset response for reference: mean',round(P.beep.mean(),2),'uV; beep vs silent control p=',round(wilcoxon(P.beep,P.silent_ctrl,alternative='greater').pvalue,4))
T1=A[A.trial==1].set_index('n');print('Trial 1 (cube, word inside the 2.5 s window): word',round(T1.word.mean(),2),'vs silent control',round(T1.silent_ctrl.mean(),2),'p=',round(wilcoxon(T1.word,T1.silent_ctrl,alternative='greater').pvalue,3))
# sound end: stopped at 1.0 s vs played to the beep's natural end (1.12 s)
Q=A.groupby(['n','stop'])[['end_at_1_0','end_at_1_12']].mean().unstack()
d=(Q[('end_at_1_0',1.0)]-Q[('end_at_1_12',1.0)])-(Q[('end_at_1_0',2.5)]-Q[('end_at_1_12',2.5)])
print('End-of-sound response locked to 1.00 s minus locked to 1.12 s: stop=1.0 trials',round((Q[('end_at_1_0',1.0)]-Q[('end_at_1_12',1.0)]).mean(),2),'| stop=2.5 trials',round((Q[('end_at_1_0',2.5)]-Q[('end_at_1_12',2.5)]).mean(),2),'| difference p=',round(wilcoxon(d).pvalue,4),'n',len(d))
# where is the trough after the beep, per person, by programmed stop
lat=[]
for n,dd in E.groupby('n'):
    for s in (1.0,2.5):
        g=np.mean(np.stack(dd[dd.stop==s].erp.values),0);i=(tt>=1.0)&(tt<1.35);lat.append(dict(n=n,stop=s,lat=tt[i][g[i].argmin()]))
L=pd.DataFrame(lat).pivot(index='n',columns='stop',values='lat');print('Trough latency after 1.0 s (median):',L.median().round(3).to_dict(),'paired p=',round(wilcoxon(L[1.0],L[2.5]).pvalue,4))
A.to_csv('30_order_timing_controls/block1_what_was_heard_per_trial.csv',index=False)
PROG.to_csv('30_order_timing_controls/block1_program_schedule.csv',index=False)

# %% ---- step 37 ----
def locked(dd,offsets,a=-0.1,b=0.4):
    out=[]
    for e,o in zip(dd.erp.values,offsets):
        i0=int(round((o+0.2+a)*sf));L=int(round((b-a)*sf))
        if i0>=0 and i0+L<=len(e):s=e[i0:i0+L];out.append(s-s[:int(-a*sf)].mean())
    return np.mean(out,0) if out else None
tl=np.arange(-0.1,0.4,1/sf)[:int(round(0.5*sf))]
def n1p2(g):i=lambda a,b:(tl>=a)&(tl<b);return g[i(0.15,0.28)].max()-g[i(0.07,0.15)].min(),g[i(0.07,0.15)].min()
rows=[]
for n,dd in E.groupby('n'):
    d2=dd[dd.trial!=1];wo=d2.trial.map(PROG.set_index('trial').word_on).values
    gb=locked(d2,np.zeros(len(d2)));gw=locked(d2,wo);gc=locked(d2,wo+0.8)
    g1=dd[dd.trial==1];gw1=locked(g1,[1.583]) if len(g1) else None
    gs10=locked(dd[dd.stop==1.0],np.ones((dd.stop==1.0).sum())*1.0);gs25=locked(dd[dd.stop==2.5],np.ones((dd.stop==2.5).sum())*1.0)
    r=dict(n=n);r['beep_pp'],r['beep_n1']=n1p2(gb);r['word_pp'],r['word_n1']=n1p2(gw);r['ctrl_pp'],r['ctrl_n1']=n1p2(gc)
    if gw1 is not None:r['trial1_word_pp'],_=n1p2(gw1)
    r['end1.0_stop1'],r['end1.0_stop1_n1']=n1p2(gs10);r['end1.0_stop25'],r['end1.0_stop25_n1']=n1p2(gs25);rows.append(r)
B=pd.DataFrame(rows).set_index('n')
print(B.mean().round(2).to_string())
for a,b in [('beep_pp','ctrl_pp'),('word_pp','ctrl_pp'),('beep_pp','word_pp'),('end1.0_stop1','end1.0_stop25')]:
    print(f'{a} vs {b}: p=',round(wilcoxon(B[a],B[b]).pvalue,4))
print('beep N1 vs ctrl N1 p=',round(wilcoxon(B.beep_n1,B.ctrl_n1).pvalue,4),'| word N1 vs ctrl N1 p=',round(wilcoxon(B.word_n1,B.ctrl_n1).pvalue,4))
# grand averages for a picture later
GW=np.mean([locked(dd[dd.trial!=1],dd[dd.trial!=1].trial.map(PROG.set_index('trial').word_on).values) for _,dd in E.groupby('n')],0)
GB=np.mean([locked(dd[dd.trial!=1],np.zeros((dd.trial!=1).sum())) for _,dd in E.groupby('n')],0)
GC=np.mean([locked(dd[dd.trial!=1],dd[dd.trial!=1].trial.map(PROG.set_index('trial').word_on).values+0.8) for _,dd in E.groupby('n')],0)
i=(tl>=0.07)&(tl<0.15);print('grand-average N1: beep',round(GB[i].min(),2),'word',round(GW[i].min(),2),'silent control',round(GC[i].min(),2),'uV')
B.to_csv('30_order_timing_controls/block1_what_was_heard_per_person.csv')

# %% ---- step 38 ----
import pathlib
from figure_helpers import apply_figure_style,set_frame,panel_letter,goodness_arrow,panel_crops,render_check
import matplotlib.pyplot as plt
apply_figure_style()
# long epochs from -2 to +8 s around scheduled onsets
LONG={};tl2=np.arange(-2,8,1/sf)
for f in sorted(glob.glob(f'{R}/data/clean_epochs/epo3/*-epo.fif')):
    n=os.path.basename(f).split('_')[0];m=mne.read_epochs(f,preload=False).metadata.reset_index(drop=True)
    g=glob.glob(f'{R}/data/clean_continuous/{n}_block1*_clean_raw.fif')[0]
    r=mne.io.read_raw_fif(g,preload=True).set_eeg_reference('average').filter(1,20).pick(['FCz','Cz','FC1','FC2','C1','C2','Fz']);x=r.get_data().mean(0)*1e6
    segs=[]
    for tr,on in zip(m.trial,m.sound_onset_s):
        a=int(round((on-2)*sf));s=x[a:a+len(tl2)]
        if len(s)==len(tl2) and np.ptp(s)<150:segs.append((int(tr),s-s[(tl2>=-0.2)&(tl2<0)].mean()))
    LONG[n]=segs
def gavg(sel):
    return np.mean([np.mean([s for tr,s in v if sel(tr)],0) for v in LONG.values() if any(sel(tr) for tr,_ in v)],0)
stop=PROG.set_index('trial').stop.to_dict()
G_all=gavg(lambda t:t!=1);G_10=gavg(lambda t:stop[t]==1.0);G_25=gavg(lambda t:stop[t]==2.5 and t!=1)
# strongest deflections
for lab,G in [('all trials 2-15',G_all),('programmed stop 1.0 s',G_10),('programmed stop 2.5 s',G_25)]:
    i=(tl2>-1.5)&(tl2<7.5);o=np.argsort(G[i]);print(lab,'most negative at',np.round(tl2[i][o[:3]],2),'uV',np.round(G[i][o[:3]],2),'| most positive at',np.round(tl2[i][o[-3:]],2),'uV',np.round(G[i][o[-3:]],2))
fig,ax=plt.subplots(figsize=(7.2,2.8))
ax.plot(tl2,G_10,color='#1f6fb4',lw=1.2,label='program stops the sound at 1.0 s (10 trials)')
ax.plot(tl2,G_25,color='#d17a00',lw=1.2,ls='--',label='program stops the sound at 2.5 s (4 trials)')
for xv in (0,1.0,1.12,2.5):ax.axvline(xv,color='#BBBBBB',lw=0.7,zorder=0)
ax.set_xlim(-1,6);ax.set_xlabel('Time from the scheduled sound onset (s)');ax.set_ylabel('Fronto-central EEG (µV)')
ax.set_title('Block 1 auditory responses, grand average over 22 people')
ax.legend(loc='upper right',fontsize=8)
# Methods: b1_whole_trial_erp.png
# 1. Cleaned continuous Block 1 recordings, average reference, 1–20 Hz, mean of FCz, Cz, FC1, FC2, C1, C2 and Fz.
# 2. Cut from 2 s before to 8 s after each trial's scheduled sound onset (the time the paper uses), baseline 0.2 s before onset; trials above 150 µV range dropped; trial 1 left out.
# 3. Trials split by the duration after which the PsychoPy program (sounds_exp2.psyexp) stops the sound; averaged within each person, then across people.
# 4. Grey lines: scheduled onset (0), programmed stop (1.0 s), natural end of the beep in the file (1.12 s), programmed stop (2.5 s).
fig.savefig('30_order_timing_controls/b1_whole_trial_erp.png')
print({k:v for k,v in render_check(fig,final_width_in=7.2,min_pt=7).items() if v});plt.close(fig)

# %% ---- step 39 ----
from scipy.signal import butter,sosfiltfilt
FC=['Fz','FCz','Cz','FC1','FC2','C1','C2'];INF=['P9','P10','TP7','TP8','PO7','PO8']
X1={}
for f in sorted(glob.glob(f'{R}/data/clean_epochs/epo3/*-epo.fif')):
    n=os.path.basename(f).split('_')[0];m=mne.read_epochs(f,preload=False).metadata.reset_index(drop=True)
    g=glob.glob(f'{R}/data/clean_continuous/{n}_block1*_clean_raw.fif')[0]
    r=mne.io.read_raw_fif(g,preload=True).filter(1,15);x=(r.get_data(picks=FC).mean(0)-r.get_data(picks=INF).mean(0))*1e6
    X1[n]=(x,dict(zip(m.trial.astype(int),m.sound_onset_s)))
lags=np.arange(-1.0,5.0,0.02)
def scan(sel_trials):
    Tst=[];D=[]
    for lag in lags:
        d=[]
        for n,(x,on) in X1.items():
            eps=[]
            for tr,o in on.items():
                if tr not in sel_trials:continue
                i=int(round((o+lag)*sf));e=x[i-26:i+128]
                if len(e)==154:
                    e=e-e[:26].mean()
                    if np.ptp(e)<80:eps.append(e)
            if eps:
                E_=np.mean(eps,0);t_=np.arange(154)/sf-0.1;d.append(E_[(t_>=.16)&(t_<.28)].mean()-E_[(t_>=.08)&(t_<.15)].mean())
        d=np.array(d);D.append(d.mean());Tst.append(d.mean()/(d.std(ddof=1)/np.sqrt(len(d))))
    return np.array(D),np.array(Tst)
sets={'stop 1.0 s (pyramid, cone, sphere, cube 2-3)':[t for t in range(2,16) if stop[t]==1.0],'stop 2.5 s (cylinder)':[2,6,15]}
for s in CL:sets[f'shape {s}']=[t for t in range(2,16) if PROG.set_index('trial').file[t]==s]
SC={k:scan(v) for k,v in sets.items()}
for k,(D,Tt) in SC.items():
    o=np.argsort(-Tt)[:4];print(f'{k:45s} top t at lags',np.round(lags[o],2),'t',np.round(Tt[o],1),'| t at 0 s:',round(Tt[np.argmin(abs(lags))],1))
for s in CL:
    D,Tt=SC[f'shape {s}'];w=WORD[s][0];j=np.argmin(abs(lags-w));print(f'{s:8s} t at file word time {w:.2f}s: {Tt[j]:.1f} | t at 1.0 s: {Tt[np.argmin(abs(lags-1.0))]:.1f} | t at 1.12 s: {Tt[np.argmin(abs(lags-1.12))]:.1f}')
np.savez(os.path.join(CACHE,'b1_lagscan.npz'),lags=lags,**{k:v[1] for k,v in SC.items()})

# %% ---- step 40 ----
CL=['cone','cube','sphere','pyramid','cylinder']
for s in CL:sets[f'shape {s}']=[t for t in range(2,16) if PROG.set_index('trial').file[t]==s]
SC={k:scan(v) for k,v in sets.items()}
for k,(D,Tt) in SC.items():
    o=np.argsort(-Tt)[:4];print(f'{k:45s} top t at lags',np.round(lags[o],2),'t',np.round(Tt[o],1),'| t at 0 s:',round(Tt[np.argmin(abs(lags))],1))
for s in CL:
    D,Tt=SC[f'shape {s}'];w=WORD[s][0];j=np.argmin(abs(lags-w));print(f'{s:8s} t at file word time {w:.2f}s: {Tt[j]:.1f} | t at 1.0 s: {Tt[np.argmin(abs(lags-1.0))]:.1f} | t at 1.12 s: {Tt[np.argmin(abs(lags-1.12))]:.1f}')
np.savez(os.path.join(CACHE,'b1_lagscan.npz'),lags=lags,**{k:v[1] for k,v in SC.items()})

# %% ---- step 41 ----
X2={}
for n in X1:
    gt=glob.glob(f'{R}/data/clean_epochs/epo/{n}_block2_touch-epo.fif');gi=glob.glob(f'{R}/data/clean_epochs/epo/{n}_block2_imagery-epo.fif')
    g=[x for x in glob.glob(f'{R}/data/clean_continuous/{n}_block2*_clean_raw.fif') if 'nocube' not in x and 'third' not in x]
    if not (gt and g):continue
    on=list(mne.read_epochs(gt[0],preload=False).metadata.onset_s)+list(mne.read_epochs(gi[0],preload=False).metadata.onset_s)
    r=mne.io.read_raw_fif(g[0],preload=True).filter(1,15);x=(r.get_data(picks=FC).mean(0)-r.get_data(picks=INF).mean(0))*1e6
    X2[n]=(x,dict(enumerate(on)))
def scan2(X,lags_):
    T_=[]
    for lag in lags_:
        d=[]
        for n,(x,on) in X.items():
            eps=[]
            for o in on.values():
                i=int(round((o+lag)*sf));e=x[i-26:i+128]
                if len(e)==154:
                    e=e-e[:26].mean()
                    if np.ptp(e)<80:eps.append(e)
            if eps:E_=np.mean(eps,0);t_=np.arange(154)/sf-0.1;d.append(E_[(t_>=.16)&(t_<.28)].mean()-E_[(t_>=.08)&(t_<.15)].mean())
        d=np.array(d);T_.append(d.mean()/(d.std(ddof=1)/np.sqrt(len(d))))
    return np.array(T_)
lg2=np.arange(-1.0,3.0,0.02);T2=scan2(X2,lg2);o=np.argsort(-T2)[:5]
print('Block 2 (n=',len(X2),') top t at lags',np.round(lg2[o],2),np.round(T2[o],1),'| t at 0 s:',round(T2[np.argmin(abs(lg2))],1))
# Block 1, all trials 2-15 together
T1all=scan2({n:(x,{k:v for k,v in on.items() if k!=1}) for n,(x,on) in X1.items()},lg2);o=np.argsort(-T1all)[:5]
print('Block 1 all trials top t at lags',np.round(lg2[o],2),np.round(T1all[o],1),'| t at 0 s:',round(T1all[np.argmin(abs(lg2))],1))
np.savez(os.path.join(CACHE,'b1b2_scan.npz'),lg2=lg2,T2=T2,T1all=T1all)

# %% ---- step 42 ----
for fn in ['P23_block1','P15_block1','P15_block2']:
    raw=mne.io.read_raw_bdf(f'{R}/data/raw_bdf/{fn}.bdf',preload=False)
    print('=====',fn,'sfreq',raw.info['sfreq'],'n ch',len(raw.ch_names),'duration',round(raw.times[-1],1),'s')
    print('non-A/B channels:',[c for c in raw.ch_names if not (c[:1] in 'AB' and c[1:].isdigit())])
    st=raw.get_data(picks=['Status'])[0].astype(np.int64)&0xFFFF
    ch=np.nonzero(np.diff(st))[0]+1;vals=st[ch]
    print('trigger changes:',len(ch),'distinct values',sorted(set(vals.tolist()))[:20])
    print('first changes (time s, value):',[(round(c/raw.info['sfreq'],3),int(v)) for c,v in list(zip(ch,vals))[:30]])
    ex=[c for c in raw.ch_names if c.startswith('EXG') or c.startswith('Erg') or c.startswith('Ana') or c.startswith('GSR') or c.startswith('Resp') or c.startswith('Plet') or c.startswith('Temp')]
    if ex:
        d=raw.copy().pick(ex).load_data().get_data()
        print('aux channel std (uV):',{c:round(float(np.std(x))*1e6,1) for c,x in zip(ex,d)})

# %% ---- step 43 ----
S1=[0,12,23,33,43,50,64,71,80,90,100,112,123,135,143]
L1=['cube','cylinder','pyramid','cone','sphere','cylinder','pyramid','cone','sphere','cube','sphere','cube','cone','pyramid','cylinder']
Wm={'cone':1.56,'cube':1.56,'sphere':1.54,'pyramid':2.56,'cylinder':2.73}
XB={}
for g in sorted(glob.glob(f'{R}/data/clean_continuous/*_block1_clean_raw.fif')):
    n=os.path.basename(g).replace('_clean_raw.fif','')
    if 'P19' in n:continue
    t0=json.load(open(f'{R}/results/03_cleaning_epoching/{n}.json'))['used_onset_s']
    r=mne.io.read_raw_fif(g,preload=True).filter(1,15);XB[n]=(t0,(r.get_data(picks=FC).mean(0)-r.get_data(picks=INF).mean(0))*1e6)
def erp_test(evt_by_trial):
    d=[]
    for n,(t0,x) in XB.items():
        eps=[]
        for o in evt_by_trial:
            i=int(round((t0+o)*sf));e=x[i-26:i+128]
            if len(e)==154:
                e=e-e[:26].mean()
                if np.ptp(e)<80:eps.append(e)
        E_=np.mean(eps,0);t_=np.arange(154)/sf-0.1;d.append(E_[(t_>=.16)&(t_<.28)].mean()-E_[(t_>=.08)&(t_<.15)].mean())
    d=np.array(d);return round(d.mean(),2),round(d.mean()/(d.std(ddof=1)/np.sqrt(len(d))),2),len(d)
print('paper word onsets   :',erp_test([s+Wm[l] for s,l in zip(S1,L1)]))
print('file word onsets    :',erp_test([s+WORD[l][0] for s,l in zip(S1,L1)]))
print('word onsets, trials 2-15 only:',erp_test([s+Wm[l] for s,l in list(zip(S1,L1))[1:]]))
print('beep onset (0 s)    :',erp_test(S1))
# null: same test with each trial's time drawn at random inside its silent stretch (3.5 to 6.5 s after onset)
rng=np.random.default_rng(0);null=[erp_test(list(np.array(S1)+rng.uniform(3.5,6.5,15)))[1] for _ in range(200)]
null=np.array(null);print('t at random silent times: mean',round(null.mean(),2),'95th pct',round(np.percentile(null,95),2),'max',round(null.max(),2),'| share >= 3.5:',round(np.mean(null>=3.5),3))

# %% ---- step 44 ----
res=dict(program_file='experiment/sounds_exp2.psyexp',trigger_pattern_in_recording='"1" (49) at routine start, "0" (48) 1.0 s later, as the SerialOut component of sounds_exp2.psyexp',
 programmed_stop_s=PROG.set_index('trial').stop.to_dict(),word_inside_window_trials=[1],
 paper_word_test=dict(all_trials=erp_test([s+Wm[l] for s,l in zip(S1,L1)]),trials_2_15=erp_test([s+Wm[l] for s,l in list(zip(S1,L1))[1:]]),beep_onset=erp_test(S1)),
 null_random_silent_times=dict(mean=float(null.mean()),p95=float(np.percentile(null,95)),max=float(null.max())))
json.dump(res,open('30_order_timing_controls/block1_sound_check.json','w'),indent=1,default=str)
add="""

## 6. What did participants hear in Block 1? (added 12 Dec 2026)

- **Program file:** `experiment/sounds_exp2.psyexp` has the same 15-trial order and start times as the EEG schedule. It sends one trigger: "1" at the start and "0" 1.0 s later. The raw recordings show exactly this pattern (49, then 48 after 1.0 s), so this is the file that matches the sessions.
- **Programmed stops:** In this file each sound is stopped after a set duration: 2.5 s for trial 1 (cube) and the three cylinder trials, 1.0 s for the other ten trials. In the sound files the beep lasts 0–1.1 s and the word comes at 1.54–2.82 s. Under these settings, the word falls inside the playing time only in trial 1. In the other 14 trials, only the beep (shortened to 1.0 s in ten of them) would have been heard.
- **EEG check:** The paper's stage-02 test of an auditory response at the word onsets reproduces (t = 3.39, 21 people), but it comes from trial 1. With trial 1 removed, t = 1.48. The same test at random silent moments gives at most t = 2.49 (200 draws). Per shape, the response at the word time ranges from t = −1.5 to 1.4.
- **No response to the beep at the scheduled moments:** There is no auditory response to the beep at the scheduled onsets either (t = −0.51). The same is true for the beep in Block 2. So the scheduled times may not mark when the sounds actually played.
- **Conclusion:** The sound timing of Block 1 cannot be confirmed from the recordings. The settings of the program that matches the triggers would have removed the shape names from 14 of 15 trials. The EEG agrees with this, because a word response is found only in trial 1.
- **How to settle it:**
  - PsychoPy's own session files (the `.log` and `.csv` written in the `data` folder next to the experiment on the lab computer) record when each sound started and stopped.
  - Running `sounds_exp2.psyexp` once with headphones shows directly whether the words play.

`block1_sound_check.json`, `block1_program_schedule.csv`
"""
open('30_order_timing_controls/REPORT.md','a').write(add);print('ok')

# %% ---- step 46 ----
import os,json,numpy as np,pandas as pd,xml.etree.ElementTree as ET
from scipy.io import wavfile
os.chdir(RES)
t=ET.parse(f'{R}/experiment/sounds_exp2.psyexp').getroot();P=[]
for comp in t.iter('SoundComponent'):
    p={x.get('name'):x.get('val') for x in comp.iter('Param')};P.append(dict(name=p['name'],start=float(p['startVal']),stop_after=float(p['stopVal']),file=os.path.basename(p['sound'])))
P=pd.DataFrame(P);P.index=np.arange(1,16)
fs=48000;track=np.zeros(int(150*fs))
full=np.zeros(int(150*fs))
for i,r in P.iterrows():
    sr,x=wavfile.read(f'{R}/experiment/sounds/{r.file}');x=x.astype(float);x=x if x.ndim==1 else x.mean(1);assert sr==fs
    a=int(r.start*fs);n=min(len(x),int(r.stop_after*fs))   # stop rule: tStart + stopVal (or file end)
    track[a:a+n]+=x[:n];full[a:a+len(x)]+=x
def segments(sig):
    env=np.convolve(np.abs(sig),np.ones(960)/960,'same');on=env>0.02*np.abs(full).max()
    d=np.diff(np.r_[0,on.astype(int),0]);st=np.where(d==1)[0]/fs;en=np.where(d==-1)[0]/fs
    out=[];[out.append([s,e]) if not out or s-out[-1][1]>0.2 else out[-1].__setitem__(1,e) for s,e in zip(st,en)];return out
rows=[]
for i,r in P.iterrows():
    w0=r.start;seg_prog=[s for s in segments(track[int(w0*fs):int((w0+4)*fs)])];seg_file=[s for s in segments(full[int(w0*fs):int((w0+4)*fs)])]
    rows.append(dict(trial=i,shape=r.file.replace('.wav',''),start_s=r.start,stop_after_s=r.stop_after,
                     sounds_in_file=' + '.join(f'{a:.2f}–{b:.2f}s' for a,b in seg_file),sounds_played=' + '.join(f'{a:.2f}–{min(b,r.stop_after):.2f}s' for a,b in seg_prog),
                     word_played=len(seg_prog)>1))
T=pd.DataFrame(rows);print(T.to_string(index=False))
print('trials in which the shape name is played:',int(T.word_played.sum()),'of 15')
norm=0.9/np.abs(track).max()
wavfile.write('30_order_timing_controls/block1_as_programmed.wav',fs,(track*norm*32767).astype(np.int16))
T.to_csv('30_order_timing_controls/block1_as_programmed.csv',index=False)
# silence stats
on=np.convolve(np.abs(track),np.ones(960)/960,'same')>0.02*np.abs(full).max();print('share of the block with any sound: %.1f%%'%(100*on[:int(146*fs)].mean()))

# %% ---- step 47 ----
import os,json,glob,pickle,pathlib,numpy as np,pandas as pd
os.chdir(RES)
import glob as _glob
import pathlib
from figure_helpers import apply_figure_style,set_frame,panel_letter,goodness_arrow,panel_crops,render_check
import matplotlib.pyplot as plt
apply_figure_style()
f1=pd.read_csv('30_order_timing_controls/fig1_timing_controls.csv');P1=json.load(open('30_order_timing_controls/part1_timing_controls.json'))
COND4=['Block 3 · imagery','Block 3 · picture onset','Block 2 · touch to imagery','Block 1 · imagery']
LAB4=['B3 imagery\n(after picture)','B3 picture onset','B2 touch → imagery','B1 negative control\n(no shape named)']
TESTS=['Paper (same-order permutation)','Classifier retrained per permutation','Leave one round out','Trial-order trend removed']
TL=['Published test (labels shuffled after training)','Classifier retrained for every shuffle','Leave one run out','Trial-order trend removed']
mk=['o','s','D','^'];col=['#222222','#1f6fb4','#d17a00','#6a3d9a']
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(6.6,3.9),gridspec_kw=dict(width_ratios=[1.25,1]))
for i,k in enumerate(COND4):
    for j,t in enumerate(TESTS):
        r=f1[(f1.condition==k)&(f1.test==t)].iloc[0];y=i+(j-1.5)*0.18
        ax1.plot(r.accuracy*100,y,mk[j],ms=5.5,mfc=col[j] if r.p<0.05 else 'white',mec=col[j],mew=1.2,label=TL[j] if i==0 else None)
ax1.axhspan(2.55,3.45,color='#EEEEEE',zorder=0,lw=0)
ax1.axvline(20,color='#6B6B6B',lw=0.8,ls='--');ax1.set_yticks(range(4));ax1.set_yticklabels(LAB4);ax1.set_ylim(3.6,-0.6)
ax1.set_xlabel('Accuracy, new participants (%)');ax1.set_xlim(14,36);ax1.set_xticks([15,20,25,30,35]);ax1.set_xticklabels(['15','20\nchance','25','30','35'])
ax1.set_title('Decoding under order and timing controls',pad=46)
ax1.legend(loc='lower left',bbox_to_anchor=(-0.02,1.0),ncol=2,fontsize=7.5,handletextpad=0.3,columnspacing=0.8,borderaxespad=0.2)
R=P1['RES']
W=[('Before the beep\n(−2 to 0 s)','B1_pre'),('Beep\n(0 to 1.5 s)','B1_beep_true [final]'),('Published window\n(+0.3 to +4.5 s after\nexpected word)','B1_ref'),('Expected word end\n+0.2 to +2.2 s','B1_late_offset_aligned_early'),('Expected word end\n+1 to +4 s','B1_late')]
for i,(lab,k) in enumerate(W):
    a,p=R[k]['acc'],R[k]['p']
    ax2.plot(a*100,i,'o',ms=6,mfc='#222222' if p<0.05 else 'white',mec='#222222',mew=1.2)
    ax2.text(a*100+1.8,i,f'p = {p:.3f}' if p>=0.001 else 'p < 0.001',va='center',fontsize=8)
ax2.axvline(20,color='#6B6B6B',lw=0.8,ls='--');ax2.set_yticks(range(len(W)));ax2.set_yticklabels([w[0] for w in W]);ax2.set_ylim(len(W)-0.5,-0.5)
ax2.set_xlim(14,50);ax2.set_xticks([20,30,40]);ax2.set_xticklabels(['20\nchance','30','40']);ax2.set_xlabel('Accuracy, new participants (%)')
ax2.set_title('Block 1 negative control, by window',pad=46)
panel_letter(ax1,'A',dy=1.25,case='upper');panel_letter(ax2,'B',dx=-0.75,dy=1.25,case='upper')
fig.tight_layout(w_pad=0.6)
# Methods:
# 1. The published final decoding system (hierarchical logistic regression with nested choice of band-power, THINGS-embedding or combined features) was rebuilt and reproduced the published accuracies; each point is the mean accuracy over held-out participants (leave-one-participant-out), chance 20%.
# 2. (A) Black: published values and test. Blue: same features, null built by retraining the classifier for each of 500 shuffles of which trial positions carry which shape (one shuffle shared by all participants). Orange: trained on two runs and tested on the third, participants held out. Purple: linear and quadratic trends over trial position removed from each person's features.
# 3. Block 1 (grey band) is a negative control: the stimulus program stopped every sound before the shape name except in trial 1, so the EEG carries no information about the named shape.
# 4. (B) Block 1 windows cut from the cleaned continuous recordings and decoded with the same system, relative to the scheduled beep or to where the word would have been.
# 5. Filled markers: p < 0.05, one-sided permutation tests.
fig.savefig('30_order_timing_controls/fig3_v2_controls.png')
found=render_check(fig,final_width_in=7.2,min_pt=7);print({k:v for k,v in found.items() if v})
from PIL import Image;im=Image.open('30_order_timing_controls/fig3_v2_controls.png');print(im.size,round(im.size[0]/400,2))
plt.close(fig)

# %% ---- step 48 ----
apply_figure_style(sizes=(9,8.5,8))
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(5.5,3.9),gridspec_kw=dict(width_ratios=[1.15,1]))
for i,k in enumerate(COND4):
    for j,t in enumerate(TESTS):
        r=f1[(f1.condition==k)&(f1.test==t)].iloc[0];y=i+(j-1.5)*0.18
        ax1.plot(r.accuracy*100,y,mk[j],ms=5.5,mfc=col[j] if r.p<0.05 else 'white',mec=col[j],mew=1.2,label=TL[j] if i==0 else None)
ax1.axhspan(2.55,3.45,color='#EEEEEE',zorder=0,lw=0)
ax1.axvline(20,color='#6B6B6B',lw=0.8,ls='--');ax1.set_yticks(range(4));ax1.set_yticklabels(LAB4);ax1.set_ylim(3.6,-0.6)
ax1.set_xlabel('Accuracy (%)');ax1.set_xlim(14,36);ax1.set_xticks([15,20,25,30,35]);ax1.set_xticklabels(['15','20\nchance','25','30','35'])
ax1.set_title('Order and timing controls',pad=62)
ax1.legend(loc='lower left',bbox_to_anchor=(-0.9,1.0),ncol=1,fontsize=8,handletextpad=0.3,borderaxespad=0.2,labelspacing=0.3)
for i,(lab,k) in enumerate(W):
    a,p=R[k]['acc'],R[k]['p']
    ax2.plot(a*100,i,'o',ms=6,mfc='#222222' if p<0.05 else 'white',mec='#222222',mew=1.2)
    ax2.text(a*100+2.5,i,f'p = {p:.2f}' if p>=0.01 else ('p = 0.001' if p>=0.001 else 'p < 0.001'),va='center',fontsize=8)
ax2.axvline(20,color='#6B6B6B',lw=0.8,ls='--');ax2.set_yticks(range(len(W)));ax2.set_yticklabels([w[0] for w in W]);ax2.set_ylim(len(W)-0.5,-0.5)
ax2.set_xlim(14,56);ax2.set_xticks([20,30,40]);ax2.set_xticklabels(['20\nchance','30','40']);ax2.set_xlabel('Accuracy (%)')
ax2.set_title('Block 1 by window',pad=62)
panel_letter(ax1,'A',dx=-0.95,dy=1.37,case='upper');panel_letter(ax2,'B',dx=-0.95,dy=1.37,case='upper')
fig.tight_layout(w_pad=0.4)
# Methods:
# 1. The published final decoding system (hierarchical logistic regression with nested choice of band-power, THINGS-embedding or combined features) was rebuilt and reproduced the published accuracies; each point is the mean accuracy over held-out participants (leave-one-participant-out), chance 20%.
# 2. (A) Black: published values and test. Blue: same features, null built by retraining the classifier for each of 500 shuffles of which trial positions carry which shape (one shuffle shared by all participants). Orange: trained on two runs and tested on the third, participants held out. Purple: linear and quadratic trends over trial position removed from each person's features.
# 3. Block 1 (grey band) is a negative control: the stimulus program stopped every sound before the shape name except in trial 1, so the EEG carries no information about the named shape.
# 4. (B) Block 1 windows cut from the cleaned continuous recordings and decoded with the same system, relative to the scheduled beep or to where the word would have been.
# 5. Filled markers: p < 0.05, one-sided permutation tests.
fig.savefig('30_order_timing_controls/fig3_v2_controls.png')
found=render_check(fig,final_width_in=6.5,min_pt=7);print({k:v for k,v in found.items() if v})
im=Image.open('30_order_timing_controls/fig3_v2_controls.png');print(im.size,round(im.size[0]/400,2))
plt.close(fig)

# %% ---- step 49 ----
apply_figure_style(sizes=(9,8.5,8))
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(5.6,3.9),gridspec_kw=dict(width_ratios=[1.15,1]))
for i,k in enumerate(COND4):
    for j,t in enumerate(TESTS):
        r=f1[(f1.condition==k)&(f1.test==t)].iloc[0];y=i+(j-1.5)*0.18
        ax1.plot(r.accuracy*100,y,mk[j],ms=5.5,mfc=col[j] if r.p<0.05 else 'white',mec=col[j],mew=1.2,label=TL[j] if i==0 else None)
ax1.axhspan(2.55,3.45,color='#EEEEEE',zorder=0,lw=0)
for ax in (ax1,ax2):ax.axvline(20,color='#6B6B6B',lw=0.8,ls='--')
ax1.set_yticks(range(4));ax1.set_yticklabels(LAB4);ax1.set_ylim(3.6,-0.6)
ax1.set_xlabel('Accuracy (%; chance = 20)');ax1.set_xlim(14,36);ax1.set_xticks([15,20,25,30,35])
ax1.set_title('Order and timing controls',pad=62,loc='left')
ax1.legend(loc='lower left',bbox_to_anchor=(-0.9,1.0),ncol=1,fontsize=8,handletextpad=0.3,borderaxespad=0.2,labelspacing=0.3)
for i,(lab,k) in enumerate(W):
    a,p=R[k]['acc'],R[k]['p']
    ax2.plot(a*100,i,'o',ms=6,mfc='#222222' if p<0.05 else 'white',mec='#222222',mew=1.2)
    ax2.text(a*100+3.5,i,f'p = {p:.2f}' if p>=0.01 else ('p = 0.001' if p>=0.001 else 'p < 0.001'),va='center',fontsize=8)
ax2.set_yticks(range(len(W)));ax2.set_yticklabels([w[0] for w in W]);ax2.set_ylim(len(W)-0.5,-0.5)
ax2.set_xlim(14,58);ax2.set_xticks([20,30,40,50]);ax2.set_xlabel('Accuracy (%; chance = 20)')
ax2.set_title('Block 1 by window',pad=62,loc='left')
panel_letter(ax1,'A',dx=-0.95,dy=1.37,case='upper');panel_letter(ax2,'B',dx=-0.95,dy=1.37,case='upper')
fig.tight_layout(w_pad=0.4)
# Methods:
# 1. The published final decoding system (hierarchical logistic regression with nested choice of band-power, THINGS-embedding or combined features) was rebuilt and reproduced the published accuracies; each point is the mean accuracy over held-out participants (leave-one-participant-out), chance 20%.
# 2. (A) Black: published values and test. Blue: same features, null built by retraining the classifier for each of 500 shuffles of which trial positions carry which shape (one shuffle shared by all participants). Orange: trained on two runs and tested on the third, participants held out. Purple: linear and quadratic trends over trial position removed from each person's features.
# 3. Block 1 (grey band) is a negative control: the stimulus program stopped every sound before the shape name except in trial 1, so the EEG carries no information about the named shape.
# 4. (B) Block 1 windows cut from the cleaned continuous recordings and decoded with the same system, relative to the scheduled beep or to where the word would have been.
# 5. Filled markers: p < 0.05, one-sided permutation tests.
fig.savefig('30_order_timing_controls/fig3_v2_controls.png')
found=render_check(fig,final_width_in=6.5,min_pt=7);print({k:v for k,v in found.items() if v})
im=Image.open('30_order_timing_controls/fig3_v2_controls.png');print(im.size,round(im.size[0]/400,2))
plt.close(fig)

# %% ---- step 50 ----
S=pickle.load(open(os.path.join(CACHE,'spec_paperrule.pkl'),'rb'));SPEC,CH64,FR,EXP=S['SPEC'],S['CH'],S['FR'],S['EXP']
AL=json.load(open('30_order_timing_controls/alpha_crossing_and_interaction.json'))
OCC=['O1','Oz','O2','PO3','PO4','POz','PO7','PO8','Iz'];oi=[CH64.index(c) for c in OCC];fm_=(FR>=2)&(FR<=40)
GCOL={'sighted':'#222222','typical vision then lost':'#d17a00','congenitally limited vision':'#1f6fb4'};GLS={'sighted':'-','typical vision then lost':'--','congenitally limited vision':'-.'}
apply_figure_style(sizes=(9,8.5,8))
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(5.8,3.3),gridspec_kw=dict(width_ratios=[1,1.1]))
hs=[]
for g in ['sighted','typical vision then lost','congenitally limited vision']:
    A=np.array([np.log10(v['P'][:,oi].mean((0,1)))[fm_] for (n,c),v in SPEC.items() if c=='B2_img' and EXP[n]==g])
    for s in A:ax1.plot(FR[fm_],s+12,color=GCOL[g],lw=0.4,alpha=0.25)
    ax1.plot(FR[fm_],A.mean(0)+12,color=GCOL[g],lw=1.8,ls=GLS[g]);hs.append(plt.Line2D([],[],color=GCOL[g],ls=GLS[g],lw=1.8,label=f'{g} (n={len(A)})'))
ax1.axvspan(8,13,color='#DDDDDD',zorder=0,lw=0);ax1.set_ylim(-1.3,2.7)
ax1.set_xlabel('Frequency (Hz)');ax1.set_ylabel('Occipital power, log$_{10}$(V²/Hz) + 12');ax1.set_title('Touch imagery, blindfolded',loc='left')
ax1.legend(handles=hs,loc='upper right',fontsize=7.5,handlelength=2.2)
keys=['8-13 Hz','8-13 Hz, overall alpha removed','individual alpha (IAF +/- 2 Hz)','individual alpha (IAF +/- 2 Hz), overall alpha removed']
short=['8–13 Hz','8–13 Hz,\noverall\nremoved','IAF ± 2 Hz','IAF ± 2 Hz,\noverall\nremoved']
x=np.arange(4);w=0.36
own=[AL[k]['B2_img']['same']*100 for k in keys];sig=[AL[k]['B2_img']['sighted']*100 for k in keys];pp=[AL[k]['B2_img']['p_one_sided'] for k in keys]
ax2.bar(x-w/2,own,w,color='#1f6fb4',label='trained on same group');ax2.bar(x+w/2,sig,w,color='#BBBBBB',edgecolor='#555555',hatch='//',label='trained on sighted')
for i in range(4):ax2.text(x[i],max(own[i],sig[i])+1.2,f'p = {pp[i]:.2f}',ha='center',fontsize=8)
ax2.axhline(20,color='#6B6B6B',lw=0.8,ls='--');ax2.set_xticks(x);ax2.set_xticklabels(short);ax2.set_ylim(0,40)
ax2.set_ylabel('Accuracy in limited-vision group (%)');ax2.set_title('Block 2 imagery: own-group advantage',loc='left')
ax2.legend(loc='upper right',fontsize=7.5)
panel_letter(ax1,'A',case='upper',dx=-0.28);panel_letter(ax2,'B',case='upper',dx=-0.25)
fig.tight_layout(w_pad=0.8)
# Methods:
# 1. (A) Welch power from the clean 1-s segments of each Block 2 imagery trial (stage-20 rule: segments above 150 µV after a 1 Hz high-pass or with excess 25–40 Hz muscle power dropped), averaged over trials and nine occipital channels; thin lines are people, thick lines group means.
# 2. (B) Participants with congenitally limited vision were decoded by a classifier trained on 4 others from the same group or on 4 sighted people (random draws), using per-channel log alpha power only.
# 3. Alpha was defined either as 8–13 Hz or as each person's individual alpha frequency (IAF, the alpha peak from spectral parameterisation) ± 2 Hz, with or without subtracting each trial's mean alpha across channels.
# 4. p: one-sided test of the own-group advantage against 100 random relabellings of the two groups.
fig.savefig('30_order_timing_controls/fig7_v2_alpha.png')
found=render_check(fig,final_width_in=6.5,min_pt=7);print({k:v for k,v in found.items() if v})
im=Image.open('30_order_timing_controls/fig7_v2_alpha.png');print(im.size,round(im.size[0]/400,2));plt.close(fig)

# %% ---- step 51 ----
apply_figure_style(sizes=(9,8.5,8))
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(5.8,3.3),gridspec_kw=dict(width_ratios=[1,1.1]))
for g in ['sighted','typical vision then lost','congenitally limited vision']:
    A=np.array([np.log10(v['P'][:,oi].mean((0,1)))[fm_] for (n,c),v in SPEC.items() if c=='B2_img' and EXP[n]==g])
    for s in A:ax1.plot(FR[fm_],s+12,color=GCOL[g],lw=0.4,alpha=0.25)
    ax1.plot(FR[fm_],A.mean(0)+12,color=GCOL[g],lw=1.8,ls=GLS[g])
ax1.axvspan(8,13,color='#DDDDDD',zorder=0,lw=0);ax1.set_ylim(-1.3,2.7)
ax1.set_xlabel('Frequency (Hz)');ax1.set_ylabel('Occipital power, log$_{10}$(V²/Hz) + 12');ax1.set_title('Touch imagery, blindfolded',loc='left')
ax1.legend(handles=hs,loc='upper right',fontsize=7.5,handlelength=2.2)
short=['8–13 Hz','8–13 Hz\nminus\nmean','IAF\n±2 Hz','IAF ±2 Hz\nminus\nmean']
ax2.bar(x-w/2,own,w,color='#1f6fb4',label='trained on same group');ax2.bar(x+w/2,sig,w,color='#BBBBBB',edgecolor='#555555',hatch='//',label='trained on sighted')
for i in range(4):ax2.text(x[i],max(own[i],sig[i])+1.2,f'p = {pp[i]:.2f}',ha='center',fontsize=8)
ax2.axhline(20,color='#6B6B6B',lw=0.8,ls='--');ax2.set_xticks(x);ax2.set_xticklabels(short);ax2.set_ylim(0,40)
ax2.set_ylabel('Accuracy in limited-vision group (%)');ax2.set_title('Block 2 imagery: own-group advantage',loc='left')
ax2.legend(loc='upper right',fontsize=7.5)
panel_letter(ax1,'A',case='upper',dx=-0.28);panel_letter(ax2,'B',case='upper',dx=-0.25)
fig.tight_layout(w_pad=0.8)
# Methods:
# 1. (A) Welch power from the clean 1-s segments of each Block 2 imagery trial (stage-20 rule: segments above 150 µV after a 1 Hz high-pass or with excess 25–40 Hz muscle power dropped), averaged over trials and nine occipital channels; thin lines are people, thick lines group means.
# 2. (B) Participants with congenitally limited vision were decoded by a classifier trained on 4 others from the same group or on 4 sighted people (random draws), using per-channel log alpha power only.
# 3. Alpha was defined either as 8–13 Hz or as each person's individual alpha frequency (IAF, the alpha peak from spectral parameterisation) ± 2 Hz, with or without subtracting each trial's mean alpha across channels ("minus mean").
# 4. p: one-sided test of the own-group advantage against 100 random relabellings of the two groups.
fig.savefig('30_order_timing_controls/fig7_v2_alpha.png')
found=render_check(fig,final_width_in=6.5,min_pt=7);print({k:v for k,v in found.items() if v});plt.close(fig)
# crop old Figure 7 to panel B (occipital topography) for new Figure 8
im=Image.open(f'{R}/figures/Figure7_imagery_and_occipital_alpha.png');W_,H_=im.size;c=im.crop((int(W_*0.565),0,W_,H_));c.save('30_order_timing_controls/fig8_v2_topography.png');print(c.size)

# %% ---- final step: full-pipeline null and the published Figure 3 ----
# The retrained-null column of Table 3 and the blue markers of Figure 3 come from the full final pipeline,
# including the nested choice of feature set, refitted for each of 100 shuffles (nested_null.py).
import subprocess,sys
subprocess.run([sys.executable,os.path.join(HERE,'nested_null.py'),'100'],check=True)
NN=json.load(open('30_order_timing_controls/nested_null.json'))
for k,v in NN.items():
    nl=np.array(v['null'][:100]); p=(1+np.sum(nl>=v['obs']-1e-12))/(1+len(nl))
    m=(f1.condition==k)&(f1.test=='Classifier retrained per permutation')
    f1.loc[m,'accuracy']=v['obs']; f1.loc[m,'p']=p
TL[0]='Labels shuffled after training'
TL[1]='Full pipeline retrained for every shuffle'
W=[(a.replace('Published window','Planned window'),b) for a,b in W]
plt.close('all')
apply_figure_style(sizes=(9,8.5,8))
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(5.6,3.9),gridspec_kw=dict(width_ratios=[1.15,1]))
for i,k in enumerate(COND4):
    for j,t in enumerate(TESTS):
        r=f1[(f1.condition==k)&(f1.test==t)].iloc[0];y=i+(j-1.5)*0.18
        ax1.plot(r.accuracy*100,y,mk[j],ms=5.5,mfc=col[j] if r.p<0.05 else 'white',mec=col[j],mew=1.2,label=TL[j] if i==0 else None)
ax1.axhspan(2.55,3.45,color='#EEEEEE',zorder=0,lw=0)
for ax in (ax1,ax2):ax.axvline(20,color='#6B6B6B',lw=0.8,ls='--')
ax1.set_yticks(range(4));ax1.set_yticklabels(LAB4);ax1.set_ylim(3.6,-0.6)
ax1.set_xlabel('Accuracy (%; chance = 20)');ax1.set_xlim(14,36);ax1.set_xticks([15,20,25,30,35])
ax1.set_title('Order and timing controls',pad=62,loc='left')
ax1.legend(loc='lower left',bbox_to_anchor=(-0.9,1.0),ncol=1,fontsize=8,handletextpad=0.3,borderaxespad=0.2,labelspacing=0.3)
for i,(lab,k) in enumerate(W):
    a,p=R[k]['acc'],R[k]['p']
    ax2.plot(a*100,i,'o',ms=6,mfc='#222222' if p<0.05 else 'white',mec='#222222',mew=1.2)
    ax2.text(a*100+3.5,i,f'p = {p:.2f}' if p>=0.01 else ('p = 0.001' if p>=0.001 else 'p < 0.001'),va='center',fontsize=8)
ax2.set_yticks(range(len(W)));ax2.set_yticklabels([w[0] for w in W]);ax2.set_ylim(len(W)-0.5,-0.5)
ax2.set_xlim(14,58);ax2.set_xticks([20,30,40,50]);ax2.set_xlabel('Accuracy (%; chance = 20)')
ax2.set_title('Block 1 by window',pad=62,loc='left')
panel_letter(ax1,'A',dx=-0.95,dy=1.37,case='upper');panel_letter(ax2,'B',dx=-0.95,dy=1.37,case='upper')
fig.tight_layout(w_pad=0.4)

fig.savefig('30_order_timing_controls/fig3_v2_controls.png')
plt.close(fig)
