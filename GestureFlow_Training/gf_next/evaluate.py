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

def main():
 p=argparse.ArgumentParser(); p.add_argument('--data',default='data'); p.add_argument('--split',default='runs/gf_next/split.json'); p.add_argument('--out',default='runs/gf_next'); p.add_argument('--stage',choices=['calibrate','test'],required=True); p.add_argument('--batch',type=int,default=256); p.add_argument('--device',default='auto'); p.add_argument('--allow-incomplete',action='store_true',help='For smoke tests or explicitly documented partial comparisons'); a=p.parse_args(); torch.set_num_threads(2)
 out=Path(a.out); sel=read(out/'selection.json'); sha=fingerprint(a.split)
 if sel['split_sha256']!=sha: raise ValueError('Changed split')
 if len(sel['scores'])!=len(EXPERIMENTS) and not a.allow_incomplete: raise ValueError('Complete all five experiments before calibration/test, or explicitly use --allow-incomplete for a partial comparison')
 inv,rows,s=load_split(a.split,a.data); device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device); name=sel['best']
 if a.stage=='calibrate':
  net,c=model_from_ckpt(out/name/'best.pt',device); bank=Bank(a.data,inv,rows,s['val'],c['config']['feature'],device,EVAL_STRIDE); probs=predict(net,bank,a.batch)
  # Fixed small grid, choose event micro F1; tie break on fewer false triggers and latency.
  trials=[]
  for th,stable,release in itertools.product([.5,.65,.8],[1,2,3],[2,4]):
   cfg=dict(DEFAULT_DECODER,threshold=th,stable=stable,release=release); m,_=event_metrics(bank.records,probs,cfg)
   trials.append(dict(config=cfg,metrics=m))
  best=max(trials,key=lambda z:((z['metrics']['f1']+z['metrics']['pointer_macro_f1'])/2,-z['metrics']['false_triggers_per_labeled_min'],-(z['metrics']['median_trigger_delay_sec'] or 0)))
  raw,_=event_metrics(bank.records,probs,raw=True); write(out/'decoder.json',dict(model=name,checkpoint_sha256=fingerprint(out/name/'best.pt'),split_sha256=sha,config=best['config'],criterion='mean of dynamic event micro-F1 and pointer-state macro-F1 on validation',validation=best['metrics'],raw_validation=raw,trials=trials)); print('Selected validation decoder:',best['config'],'event F1',best['metrics']['f1']); return
 dec=read(out/'decoder.json')
 if dec['model']!=name or dec['checkpoint_sha256']!=fingerprint(out/name/'best.pt') or dec['split_sha256']!=sha: raise ValueError('Recalibrate decoder after model/split change')
 results={}; bank=None; mode=None; testout=out/'test'; testout.mkdir(exist_ok=True)
 for item in sel['scores']:
  nm=item['name']; net,c=model_from_ckpt(out/nm/'best.pt',device)
  if c['split_sha256']!=sha: raise ValueError('Checkpoint split mismatch')
  if mode!=c['config']['feature']:
   bank=None; mode=c['config']['feature']; bank=Bank(a.data,inv,rows,s['test'],mode,device,EVAL_STRIDE)
  if device.type=='cuda': torch.cuda.synchronize()
  t=time.perf_counter(); probs=predict(net,bank,a.batch)
  if device.type=='cuda': torch.cuda.synchronize()
  seconds=time.perf_counter()-t; fm,sm=frame_metrics(bank.records,probs); results[nm]=dict(frame=fm,segment=sm,parameters=c['parameters'],batched_windows_per_sec=len(probs)/seconds)
  if nm==name:
   raw,_=event_metrics(bank.records,probs,raw=True); ev,tr=event_metrics(bank.records,probs,dec['config']); results[nm].update(raw_events=raw,decoded_events=ev); write(testout/'event_traces.json',tr)
  print(nm,'frame accuracy',round(fm['accuracy'],4),'macro F1',round(fm['macro_f1'],4),'segment F1',round(sm['macro_f1'],4))
 write(testout/'metrics.json',dict(selected_model=name,results=results,decoder=dec['config'],note='Test is evaluation only; no selection from test metrics.'))
 with (testout/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.writer(f); w.writerow(['model','parameters','frame_accuracy','frame_macro_f1','gesture_macro_f1','oracle_segment_macro_f1','batched_windows_per_sec']);
  for nm,r in results.items(): w.writerow([nm,r['parameters'],r['frame']['accuracy'],r['frame']['macro_f1'],r['frame']['macro_f1_gestures'],r['segment']['macro_f1'],r['batched_windows_per_sec']])
 plot_results(testout,results)
 if 'decoded_events' in results[name]:
  r=results[name]; print('Selected online events: raw F1',r['raw_events']['f1'],'decoded F1',r['decoded_events']['f1'],'false/min',r['decoded_events']['false_triggers_per_labeled_min'])
 if 'decoded_events' in results[name]:
  import matplotlib.pyplot as plt
  r=results[name]; raw=r['raw_events']; decm=r['decoded_events']; x=np.arange(3); fig,ax=plt.subplots(figsize=(7,4)); ax.bar(x-.18,[raw[k] for k in ('precision','recall','f1')],.36,label='Raw transitions'); ax.bar(x+.18,[decm[k] for k in ('precision','recall','f1')],.36,label='Calibrated decoder'); ax.set_xticks(x,['Precision','Recall','F1']); ax.set_ylim(0,1.05); ax.legend(); fig.tight_layout(); fig.savefig(testout/'event_comparison.png',dpi=180); plt.close(fig)
  with (testout/'event_comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
   w=csv.writer(f); keys=['precision','recall','f1','macro_f1','pointer_macro_f1','false_triggers_per_labeled_min','median_trigger_delay_sec','background_action_tick_rate']; w.writerow(['decoder']+keys); w.writerow(['raw']+[raw[k] for k in keys]); w.writerow(['calibrated']+[decm[k] for k in keys])
 print('SAVED',testout)
if __name__=='__main__': main()
