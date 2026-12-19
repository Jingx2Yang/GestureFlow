import argparse,csv,itertools,time
from pathlib import Path
import numpy as np
import torch
from .core import *
from .metrics import *

def plot_results(out,results):
 import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
 names=list(results); x=np.arange(len(names)); fig,ax=plt.subplots(figsize=(10,5)); w=.25
 for j,(metric,label) in enumerate([('accuracy','Frame accuracy'),('macro_f1','Frame Macro-F1'),('macro_f1_gestures','Gesture Macro-F1')]): ax.bar(x+(j-1)*w,[results[n]['frame'][metric] for n in names],w,label=label)
 ax.set_xticks(x,names,rotation=15); ax.set_ylim(0,1.05); ax.legend(); ax.set_ylabel('Score'); fig.tight_layout(); fig.savefig(out/'model_comparison.png',dpi=180); plt.close(fig)
 for name,r in results.items():
  cm=np.array(r['frame']['confusion']); cm=cm/np.maximum(1,cm.sum(1,keepdims=True)); fig,ax=plt.subplots(figsize=(9,8)); im=ax.imshow(cm,vmin=0,vmax=1,cmap='Blues'); ax.set_xticks(range(NCLASS),CLASSES,rotation=45); ax.set_yticks(range(NCLASS),CLASSES); ax.set(xlabel='Predicted',ylabel='True',title=name+' normalized frame confusion'); fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(out/f'{name}_confusion.png',dpi=180); plt.close(fig)
  hist=read(out.parent/name/'history.json'); fig,ax=plt.subplots(figsize=(7,4)); ax.plot([i['epoch'] for i in hist],[i['val_macro_f1'] for i in hist],label='Validation Macro-F1'); ax.plot([i['epoch'] for i in hist],[i['val_accuracy'] for i in hist],label='Validation accuracy'); ax.set(xlabel='Epoch',ylim=(0,1.05)); ax.legend(); fig.tight_layout(); fig.savefig(out/f'{name}_learning.png',dpi=180); plt.close(fig)
  fig,ax=plt.subplots(figsize=(7,4)); ax.plot([i['epoch'] for i in hist],[i['loss'] for i in hist]); ax.set(xlabel='Epoch',ylabel='Training loss'); fig.tight_layout(); fig.savefig(out/f'{name}_loss.png',dpi=180); plt.close(fig)

def score(m):
 # Fixed before new experiments: balance overall dynamic recognition, pointer
 # states, and the required left-click event. No official test metrics used.
 return .4*m['f1']+.3*m['pointer_macro_f1']+.3*m['per_class']['G01']['f1']

def rank(z):
 m=z['metrics']; return (score(m),-m['false_triggers_per_labeled_min'],-(m['median_trigger_delay_sec'] or 0))

def configs():
 for th,rel in itertools.product([.5,.65,.8],[2,4]):
  yield dict(DEFAULT_DECODER,threshold=th,stable=1,release=rel,adaptive=False)
 for th,wait,rel in itertools.product([.50,.65],[6,12],[2,4]):
  yield dict(DEFAULT_DECODER,adaptive=True,threshold=.65,pointer_threshold=.65,click_threshold=th,click_wait=wait,stable=1,release=rel)

def main():
 p=argparse.ArgumentParser(); p.add_argument('--data',default='data'); p.add_argument('--split',default='runs/gf_next/split.json'); p.add_argument('--out',default='runs/gf_v2'); p.add_argument('--stage',choices=['calibrate','test'],required=True); p.add_argument('--batch',type=int,default=256); p.add_argument('--device',default='auto'); p.add_argument('--v1',default='runs/gf_next'); a=p.parse_args(); torch.set_num_threads(2)
 out=Path(a.out); sel=read(out/'selection.json'); sha=fingerprint(a.split)
 if sel['split_sha256']!=sha or {s['name'] for s in sel['scores']}!=set(EXPERIMENTS): raise ValueError('Complete all V2 experiments using the original split first')
 inv,rows,s=load_split(a.split,a.data); device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
 if a.stage=='calibrate':
  bank=Bank(a.data,inv,rows,s['val'],'geometry',device,EVAL_STRIDE); candidates={}
  for nm in EXPERIMENTS:
   path=out/nm/'best.pt'; net,c=model_from_ckpt(path,device)
   if c['split_sha256']!=sha: raise ValueError('Checkpoint split mismatch')
   probs=predict(net,bank,a.batch); trials=[]
   for i,cfg in enumerate(configs(),1):
    m,_=event_metrics(bank.records,probs,cfg); trials.append(dict(config=cfg,metrics=m)); print(f'Calibration {nm} trial {i}/14 | event={m["f1"]:.4f} G01={m["per_class"]["G01"]["f1"]:.4f} score={score(m):.4f}',flush=True)
   legacy=max((t for t in trials if not t['config']['adaptive']),key=rank); adaptive=max((t for t in trials if t['config']['adaptive']),key=rank); best=max(trials,key=rank)
   candidates[nm]=dict(checkpoint_sha256=fingerprint(path),best=best,legacy=legacy,adaptive=adaptive,trials=trials)
   write(out/'calibration_progress.json',dict(candidates=candidates,split_sha256=sha))
  name=max(candidates,key=lambda k:rank(candidates[k]['best'])); best=candidates[name]['best']; dec=dict(model=name,checkpoint_sha256=candidates[name]['checkpoint_sha256'],split_sha256=sha,config=best['config'],criterion='0.4 event micro F1 + 0.3 pointer macro F1 + 0.3 G01 event F1; tie break FP/min then delay',validation=best['metrics'],candidates=candidates)
  write(out/'decoder.json',dec); write(out/'deployment_selection.json',dict(best=name,split_sha256=sha,criterion=dec['criterion'],validation_score=score(best['metrics'])))
  print('Selected V2 model/decoder:',name,best['config'],'validation score',score(best['metrics']),flush=True); return
 dec=read(out/'decoder.json'); name=dec['model']
 if dec['split_sha256']!=sha: raise ValueError('Decoder split mismatch')
 for nm in EXPERIMENTS:
  if dec['candidates'][nm]['checkpoint_sha256']!=fingerprint(out/nm/'best.pt'): raise ValueError('Recalibrate after checkpoint change')
 bank=Bank(a.data,inv,rows,s['test'],'geometry',device,EVAL_STRIDE); results={}; testout=out/'test'; testout.mkdir(exist_ok=True)
 for nm in EXPERIMENTS:
  net,c=model_from_ckpt(out/nm/'best.pt',device); t=time.perf_counter(); probs=predict(net,bank,a.batch); seconds=time.perf_counter()-t
  fm,sm=frame_metrics(bank.records,probs); raw,_=event_metrics(bank.records,probs,raw=True); ca=dec['candidates'][nm]; legacy,_=event_metrics(bank.records,probs,ca['legacy']['config']); adaptive,_=event_metrics(bank.records,probs,ca['adaptive']['config']); ev,tr=event_metrics(bank.records,probs,ca['best']['config'])
  results[nm]=dict(frame=fm,segment=sm,parameters=c['parameters'],batched_windows_per_sec=len(probs)/seconds,raw_events=raw,legacy_events=legacy,adaptive_events=adaptive,decoded_events=ev,decoder=ca['best']['config'])
  if nm==name: write(testout/'event_traces.json',tr)
  print(nm,'frame F1',round(fm['macro_f1'],4),'event F1',round(ev['f1'],4),'G01',round(ev['per_class']['G01']['f1'],4),'false/min',round(ev['false_triggers_per_labeled_min'],3),flush=True)
 baseline=None; old=Path(a.v1)
 if (old/'test/metrics.json').is_file() and (old/'split.json').is_file() and fingerprint(old/'split.json')==sha: baseline=read(old/'test/metrics.json')
 note='Exploratory second round: V1 official test errors were inspected before proposing V2; V2 selection/calibration use validation only, but official test is not an untouched holdout. Single seed. No measured webcam accuracy.'
 write(testout/'metrics.json',dict(selected_model=name,results=results,v1_reference=baseline,decoder=dec['config'],note=note))
 with (testout/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.writer(f); w.writerow(['model','parameters','frame_accuracy','frame_macro_f1','oracle_segment_macro_f1','event_f1','G01_event_f1','G02_event_f1','G08_event_f1','G09_event_f1','pointer_macro_f1','false_per_min','median_delay_sec'])
  def row(n,r):
   e=r.get('decoded_events'); return [n,r['parameters'],r['frame']['accuracy'],r['frame']['macro_f1'],r['segment']['macro_f1']]+([e['f1']]+[e['per_class'][k]['f1'] for k in ('G01','G02','G08','G09')]+[e['pointer_macro_f1'],e['false_triggers_per_labeled_min'],e['median_trigger_delay_sec']] if e else ['']*8)
  if baseline:
   for nm,r in baseline['results'].items(): w.writerow(row('V1 '+nm,r))
  for nm,r in results.items(): w.writerow(row(nm,r))
 with (testout/'decoder_ablation.csv').open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.writer(f); w.writerow(['model','decoder','event_f1','G01','G02','G08','G09','pointer_f1','false_per_min','delay_sec'])
  for nm,r in results.items():
   for k in ('raw_events','legacy_events','adaptive_events','decoded_events'):
    e=r[k]; w.writerow([nm,k,e['f1']]+[e['per_class'][c]['f1'] for c in ('G01','G02','G08','G09')]+[e['pointer_macro_f1'],e['false_triggers_per_labeled_min'],e['median_trigger_delay_sec']])
 plot_results(testout,results)
 import matplotlib.pyplot as plt
 keys=['G01','G02','G08','G09']; names=list(results); series=[(nm,results[nm]['decoded_events']) for nm in names]
 if baseline:
  oldname=baseline['selected_model']; ref=baseline['results'][oldname].get('decoded_events')
  if ref: series.insert(0,('V1 '+oldname,ref))
 fig,ax=plt.subplots(figsize=(9,5)); x=np.arange(len(keys)); width=.8/len(series)
 for j,(nm,e) in enumerate(series): ax.bar(x+(j-(len(series)-1)/2)*width,[e['per_class'][k]['f1'] for k in keys],width,label=nm)
 ax.set_xticks(x,keys); ax.set_ylim(0,1.05); ax.set_ylabel('Event F1'); ax.legend(); fig.tight_layout(); fig.savefig(testout/'click_comparison.png',dpi=180); plt.close(fig)
 print('SAVED',testout,flush=True)
if __name__=='__main__': main()
