import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
from .core import CLASSES,NCLASS,FPS,EVAL_STRIDE

DEFAULT_DECODER={'threshold':.65,'stable':2,'release':2,'cooldown_frames':12,'min_coverage':.35}
class LegacyDecoder:
 def __init__(self,config=None): self.cfg=dict(DEFAULT_DECODER,**(config or {})); self.reset()
 def reset(self): self.candidate=0; self.count=0; self.latch=None; self.release_count=0; self.last_event=-100000; self.state=0
 def step(self,p,frame,observed,coverage):
  k=int(np.argmax(p)); confident=p[k]>=self.cfg['threshold'] and observed and coverage>=self.cfg['min_coverage']; k=k if confident else 0
  if k==self.candidate: self.count+=1
  else: self.candidate=k; self.count=1
  # Never move or scroll when current hand is absent/uncertain.
  self.state=k if k in (1,2) and self.count>=self.cfg['stable'] else 0
  if self.latch is not None:
   self.release_count=self.release_count+1 if k!=self.latch else 0
   if self.release_count>=self.cfg['release']: self.latch=None; self.release_count=0
  event=None
  if k>=3 and self.count>=self.cfg['stable'] and self.latch is None and frame-self.last_event>=self.cfg['cooldown_frames']:
   event=k; self.latch=k; self.last_event=frame
  return self.state,event

CLICK_PAIRS=((3,10),(4,11))
class AdaptiveDecoder:
 """Causal click-family evidence accumulation, separate continuous-state gate.
 This does not count true finger taps; it postpones the single/double decision
 until evidence has accumulated. A click family is latched across label flips.
 """
 def __init__(self,config): self.cfg=dict(DEFAULT_DECODER,pointer_threshold=.65,click_threshold=.55,click_wait=9,**{k:v for k,v in config.items() if k not in ('pointer_threshold','click_threshold','click_wait')}); self.cfg.update(config); self.reset()
 def reset(self):
  self.candidate=0; self.count=0; self.latch=None; self.release_count=0; self.last_event=-100000; self.state=0; self.pending=None
 def step(self,p,frame,observed,coverage):
  cfg=self.cfg; good=bool(observed and coverage>=cfg['min_coverage']); k=int(np.argmax(p)); key=0
  if good:
   if k in (1,2) and p[k]>=cfg['pointer_threshold']: key=k
   elif k>=3 and k not in (3,4,10,11) and p[k]>=cfg['threshold']: key=k
   if k in (3,4,10,11):
    for j,(a,b) in enumerate(CLICK_PAIRS):
     if k in (a,b) and p[a]+p[b]>=cfg['click_threshold']: key=14+j
  if key==self.candidate: self.count+=1
  else: self.candidate=key; self.count=1
  if self.latch is not None:
   self.release_count=self.release_count+1 if key!=self.latch else 0
   if self.release_count>=cfg['release']: self.latch=None; self.release_count=0
  self.state=key if key in (1,2) and self.count>=cfg['stable'] else 0
  event=None
  if not good: self.pending=None
  if self.pending is not None:
   family,start,evidence=self.pending
   a,b=CLICK_PAIRS[family-14]
   if key==family: evidence+=p[[a,b]]
   # Competing click families or a distinct confident dynamic gesture cancel.
   if key not in (0,1,2,family): self.pending=None
   elif frame-start>=cfg['click_wait']:
    if good and self.latch is None and frame-self.last_event>=cfg['cooldown_frames']:
     event=(a,b)[int(evidence.argmax())]; self.latch=family; self.last_event=frame; self.release_count=0
    self.pending=None
   self.state=0
  elif good and self.latch is None and frame-self.last_event>=cfg['cooldown_frames']:
   if key>=14:
    a,b=CLICK_PAIRS[key-14]; self.pending=(key,frame,p[[a,b]].astype(float).copy()); self.state=0
   elif key>=3 and self.count>=cfg['stable']:
    event=key; self.latch=key; self.last_event=frame; self.release_count=0
  return self.state,event

def Decoder(config=None):
 return AdaptiveDecoder(config) if config and config.get('adaptive') else LegacyDecoder(config)

def split_probs(records,probs):
 off=0
 for r in records:
  n=r['count']; yield r,probs[off:off+n]; off+=n
 assert off==len(probs)

def classification(y,p):
 y=np.asarray(y); p=np.asarray(p); keep=y>=0; y=y[keep]; p=p[keep]; labs=list(range(NCLASS))
 if len(y)==0: raise ValueError('No labeled evaluation frames')
 pr,re,f,s=precision_recall_fscore_support(y,p,labels=labs,zero_division=0)
 return {'accuracy':float(accuracy_score(y,p)),'macro_f1':float(f.mean()),'macro_f1_gestures':float(f[1:].mean()),'weighted_f1':float(f1_score(y,p,average='weighted',zero_division=0)),'per_class':{c:{'precision':float(pr[i]),'recall':float(re[i]),'f1':float(f[i]),'support':int(s[i])} for i,c in enumerate(CLASSES)},'confusion':confusion_matrix(y,p,labels=labs).tolist(),'samples':len(y)}

def frame_metrics(records,probs):
 y=[]; pred=[]; sy=[]; sp=[]
 for r,p in split_probs(records,probs):
  ticks=r['ticks']; y.extend(r['labels'][ticks]); pred.extend(p.argmax(1))
  for seg in r['segments']:
   inside=(ticks>=seg['start']-1)&(ticks<seg['end'])
   if inside.any(): sy.append(CLASSES.index(seg['label'])); sp.append(int(p[inside].mean(0).argmax()))
 fm=classification(y,pred); sm=classification(sy,sp); sm['note']='Oracle boundary pooling of causal predictions, not online event recognition'; return fm,sm

def event_metrics(records,probs,config=None,raw=False):
 tp=np.zeros(NCLASS,int); fp=tp.copy(); fn=tp.copy(); delays=[]; ignored=0; nframes=0; background=0; bg_false=0; true_all=[]; pred_all=[]; traces=[]
 for r,p in split_probs(records,probs):
  decoder=Decoder(config); ticks=r['ticks']; mask=r['mask']; labels=r['labels']; nframes+=int((labels>=0).sum()); gt=[(CLASSES.index(x['label']),x['start']-1,x['end']-1) for x in r['segments'] if CLASSES.index(x['label'])>=3]; matched=set(); events=[]; prev=0
  # Rolling observed coverage in the same fixed 96-frame context used by the model.
  csum=np.r_[0,mask.astype(int).cumsum()]
  for i,(t,pp) in enumerate(zip(ticks,p)):
   t=int(t); cov=(csum[t+1]-csum[max(0,t-95)])/96
   if raw:
    k=int(pp.argmax()); state=k if k in (1,2) and mask[t] else 0; event=k if k>=3 and k!=prev and mask[t] else None; prev=k
   else: state,event=decoder.step(pp,t,bool(mask[t]),cov)
   if labels[t]==0: background+=1; bg_false+=int(state!=0 or event is not None)
   if labels[t]>=0:
    true_all.append(int(labels[t]) if labels[t] in (1,2) else 0); pred_all.append(state)
   if event is not None:
    # One-to-one same-class trigger matching. Up to 6 frames late, no early credit.
    match=next((j for j,(k,a,b) in enumerate(gt) if j not in matched and k==event and a<=t<=b+6),None)
    if match is not None: matched.add(match); tp[event]+=1; delays.append((t-gt[match][1])/FPS); status='TP'
    elif labels[t]<0: ignored+=1; status='unlabeled_ignored'
    else: fp[event]+=1; status='FP'
    events.append(dict(frame=t+1,label=CLASSES[event],status=status))
  for j,(k,a,b) in enumerate(gt):
   if j not in matched: fn[k]+=1
  traces.append(dict(video=r['video'],events=events))
 def score(a,b,c):
  p=a/max(1,a+b); r=a/max(1,a+c); return dict(precision=float(p),recall=float(r),f1=float(2*p*r/max(1e-12,p+r)),tp=int(a),fp=int(b),fn=int(c))
 by={CLASSES[k]:score(tp[k],fp[k],fn[k]) for k in range(3,NCLASS)}; micro=score(tp.sum(),fp.sum(),fn.sum()); micro.update(macro_f1=float(np.mean([v['f1'] for v in by.values()])),false_triggers_per_labeled_min=float(fp.sum()/max(1e-9,nframes/FPS/60)),median_trigger_delay_sec=float(np.median(delays)) if delays else None,matched_events=len(delays),ignored_unlabeled_events=ignored,background_action_tick_rate=bg_false/max(1,background),per_class=by,matching='same class, one trigger per G01-G11 segment, [start,end+6 frames], unknown unmatched events ignored')
 pointer={}
 ya=np.asarray(true_all); pa=np.asarray(pred_all)
 for k in (1,2):
  pointer[CLASSES[k]]=score(np.sum((ya==k)&(pa==k)),np.sum((ya!=k)&(pa==k)),np.sum((ya==k)&(pa!=k)))
 micro['pointer_state']=pointer; micro['pointer_macro_f1']=float(np.mean([v['f1'] for v in pointer.values()]))
 return micro,traces
