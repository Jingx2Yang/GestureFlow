"""Shared metrics for the final two-arm click comparison."""
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from gf_v2.core import load_video
from .features import FAMILY_MAP, FAMILY_NAMES, CLASSES, WINDOW, FPS, family_probs
from .engine import GestureEngine

def save(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.pt.tmp'); torch.save(obj,tmp); tmp.replace(path)


@torch.inference_mode()
def predict(net,bank,batch):
    net.eval(); return np.concatenate([net(x).float().softmax(-1).cpu().numpy() for x,_ in bank.batches(batch)])


def frame_scores(y,q):
    keep=y>=0; labels=FAMILY_MAP[y[keep]]; pred=family_probs(q)[keep].argmax(1)
    pr,re,f,s=precision_recall_fscore_support(labels,pred,labels=range(3),zero_division=0)
    return dict(accuracy=float((labels==pred).mean()),macro_f1=float(f.mean()),click_macro_f1=float(f[1:].mean()),
                per_class={k:dict(precision=float(pr[i]),recall=float(re[i]),f1=float(f[i]),support=int(s[i])) for i,k in enumerate(FAMILY_NAMES)},
                confusion=confusion_matrix(labels,pred,labels=range(3)).tolist())


def prf(tp,fp,fn):
    p=tp/max(1,tp+fp); r=tp/max(1,tp+fn)
    return dict(tp=int(tp),fp=int(fp),fn=int(fn),precision=float(p),recall=float(r),f1=float(2*p*r/max(1e-12,p+r)))


def event_scores(bank,p,q,a,inv,dc):
    """Historical offline integrated engine replay; no OS mouse calls.
    The released Windows app contains later additional anti-misfire guards."""
    q=family_probs(q); tp=np.zeros(3,int); fp=tp.copy(); fn=tp.copy(); denomin=np.zeros(14,int); hit_class=denomin.copy()
    ptr_tp=np.zeros(3,int); ptr_fp=ptr_tp.copy(); ptr_fn=ptr_tp.copy()
    labeled=0; delays=[]; ignored=0; off=0
    for ri,r in enumerate(bank.records):
        video=r['video']; x,m=load_video(a.data,video,inv['videos'][video]['frames'])
        n=r['count']; pp=p[off:off+n]; qq=q[off:off+n]; off+=n
        engine=GestureEngine(dc['base_config'],dc['config'],fist_hold=1.2,shot_window=3.)
        gt=[]
        for g in r['segments']:
            k=CLASSES.index(g['label']); family=int(FAMILY_MAP[k])
            if family: gt.append((family,g['start']-1,g['end']-1,k)); denomin[k]+=1
        matched=set(); cs=np.r_[0,m.astype(int).cumsum()]; labs=r['labels']; labeled+=int((labs>=0).sum())
        for j,t in enumerate(r['ticks']):
            t=int(t); coverage=(cs[t+1]-cs[max(0,t-WINDOW+1)])/WINDOW
            state,event,_,_,_=engine.step(pp[j],qq[j],t,bool(m[t]),coverage,x[t])
            y=int(labs[t])
            if y>=0:
                for k in (1,2):
                    ptr_tp[k]+=int(state==k and y==k); ptr_fp[k]+=int(state==k and y!=k); ptr_fn[k]+=int(state!=k and y==k)
            if event not in (3,4): continue
            fam=1 if event==3 else 2
            match=next((i for i,(k,b,e,cl) in enumerate(gt) if i not in matched and k==fam and b<=t<=e+6),None)
            if match is not None:
                matched.add(match); tp[fam]+=1; hit_class[gt[match][3]]+=1; delays.append((t-gt[match][1])/FPS)
            elif y<0: ignored+=1
            else: fp[fam]+=1
        for i,(k,b,e,cl) in enumerate(gt):
            if i not in matched: fn[k]+=1
    if off!=len(p): raise ValueError('Prediction length mismatch')
    by={FAMILY_NAMES[k]:prf(tp[k],fp[k],fn[k]) for k in (1,2)}
    ptr={CLASSES[k]:prf(ptr_tp[k],ptr_fp[k],ptr_fn[k]) for k in (1,2)}
    return dict(click_macro_f1=float(np.mean([x['f1'] for x in by.values()])),micro=prf(tp.sum(),fp.sum(),fn.sum()),
                per_class=by,raw_gesture_recall={CLASSES[k]:dict(matched=int(hit_class[k]),support=int(denomin[k]),recall=float(hit_class[k]/max(1,denomin[k]))) for k in (3,4,10,11)},
                pointer_macro_f1=float(np.mean([x['f1'] for x in ptr.values()])),false_per_min=float(fp.sum()/max(1e-9,labeled/FPS/60)),
                median_delay_sec=float(np.median(delays)) if delays else None,ignored_unlabeled_events=ignored,labeled_minutes=labeled/FPS/60)

