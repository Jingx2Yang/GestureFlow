import argparse, time, csv
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .core import *
from .metrics import frame_metrics

def save_ckpt(path,obj):
 path=Path(path); tmp=path.with_suffix('.tmp'); torch.save(obj,tmp); tmp.replace(path)

def train_one(args,name,split,inv,rows,device,banks):
 cfg=EXPERIMENTS[name]; out=Path(args.out)/name; out.mkdir(parents=True,exist_ok=True)
 seed_all(args.seed)
 mode=cfg['feature']
 if mode not in banks:
  banks.clear(); banks[mode]=(Bank(args.data,inv,rows,split['train'],mode,device,TRAIN_STRIDE,True),Bank(args.data,inv,rows,split['val'],mode,device,EVAL_STRIDE))
 train,val=banks[mode]; net=Net(cfg['arch'],mode,args.hidden,cfg['aux']).to(device); opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.001)
 scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs,eta_min=args.lr*.1)
 counts=torch.bincount(train.y,minlength=NCLASS).float(); weight=(counts.sum()/counts.clamp_min(1)).sqrt(); weight=weight/weight.mean()
 criterion=nn.CrossEntropyLoss(weight=weight if cfg['weighted'] else None)
 use_amp=device.type=='cuda'; amp_dtype=torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float32; amp_enabled=use_amp and amp_dtype==torch.bfloat16 and cfg['arch'] in ('tcn','multi')
 params=sum(p.numel() for p in net.parameters()); signature={'version':VERSION,'classes':CLASSES,'window':WINDOW,'config':cfg,'hidden':args.hidden,'name':name,'split_sha256':fingerprint(args.split),'seed':args.seed,'epochs':args.epochs,'batch':args.batch,'lr':args.lr,'patience':args.patience,'aux_weight':.3}
 start=1; best=-1.; best_epoch=0; history=[]; stale=0
 last=out/'last.pt'
 if last.exists():
  if not args.resume: raise ValueError(f'{last} exists; use --resume or a different --out')
  ck=torch.load(last,map_location=device,weights_only=True)
  if any(ck.get(k)!=v for k,v in signature.items()): raise ValueError(f'Cannot resume incompatible settings: {name}')
  net.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); scheduler.load_state_dict(ck['scheduler']); start=ck['epoch']+1; best=ck['best']; best_epoch=ck['best_epoch']; stale=ck['stale']; history=ck['history']
  print('RESUME',name,'epoch',start,'best',best,flush=True)
  if ck.get('complete'): return
 print(f'{name}: parameters={params:,}, train windows={len(train.y)}, validation ticks={len(val.y)}, device={device}',flush=True)
 for epoch in range(start,args.epochs+1):
  seed_all(args.seed+epoch); net.train(); t=time.perf_counter(); total=0.; n=0
  num_batches=(len(train.y)+args.batch-1)//args.batch
  family=torch.tensor(FAMILIES,device=device)
  for bi,(x,y) in enumerate(train.batches(args.batch,True),1):
   if cfg['augment']: x=augment(x)
   opt.zero_grad(set_to_none=True)
   with torch.autocast(device_type=device.type,dtype=amp_dtype,enabled=amp_enabled):
    logits,aux=net.training_logits(x); loss=criterion(logits,y)
    if aux is not None: loss=loss+.3*nn.functional.cross_entropy(aux,family[y])
   loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),5.); opt.step(); total+=float(loss.detach())*len(y); n+=len(y)
   if bi==1 or bi%50==0 or bi==num_batches: print(f"  {name} epoch {epoch}/{args.epochs} batch {bi}/{num_batches} loss={total/n:.4f}",flush=True)
  print("  Validating...",flush=True)
  net.eval(); probs=predict(net,val,args.batch); fm,sm=frame_metrics(val.records,probs); score=fm['macro_f1']; lr=opt.param_groups[0]['lr']; scheduler.step()
  history.append(dict(epoch=epoch,loss=total/n,val_accuracy=fm['accuracy'],val_macro_f1=score,val_segment_macro_f1=sm['macro_f1'],lr=lr,seconds=time.perf_counter()-t))
  improved=score>best+1e-6
  if improved: best=score; best_epoch=epoch; stale=0
  else: stale+=1
  complete=epoch==args.epochs or stale>=args.patience
  base=dict(signature,model=net.state_dict(),epoch=epoch,best=best,best_epoch=best_epoch,parameters=params)
  if improved:
   save_ckpt(out/'best.pt',base); write(out/'val_metrics.json',dict(frame=fm,segment=sm,best_epoch=epoch,parameters=params))
  save_ckpt(last,dict(base,optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),history=history,stale=stale,complete=complete))
  write(out/'history.json',history)
  print(f'{name} epoch {epoch:02d}/{args.epochs} loss={total/n:.4f} val_acc={fm["accuracy"]:.4f} val_macro_f1={score:.4f} best={best:.4f} time={history[-1]["seconds"]:.1f}s',flush=True)
  if complete: break

def main():
 p=argparse.ArgumentParser(); p.add_argument('--data',default='data'); p.add_argument('--split',default='runs/gf_next/split.json'); p.add_argument('--out',default='runs/gf_v2'); p.add_argument('--experiments',nargs='+',choices=list(EXPERIMENTS),default=list(EXPERIMENTS)); p.add_argument('--epochs',type=int,default=15); p.add_argument('--batch',type=int,default=256); p.add_argument('--hidden',type=int,default=64); p.add_argument('--lr',type=float,default=.001); p.add_argument('--patience',type=int,default=5); p.add_argument('--seed',type=int,default=42); p.add_argument('--device',default='auto'); p.add_argument('--resume',action='store_true'); p.add_argument('--make-split',action='store_true'); p.add_argument('--synthetic',action='store_true',help='Only for tiny smoke test data'); a=p.parse_args()
 if a.make_split:
  if Path(a.split).exists(): raise ValueError('Split already exists; do not regenerate it during experiments')
  make_split(a.data,a.split,a.seed,a.synthetic); return
 if min(a.epochs,a.batch,a.hidden,a.patience)<=0: raise ValueError('Invalid hyperparameters')
 torch.set_num_threads(2); device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device); inv,rows,split=load_split(a.split,a.data); banks={}
 for i,name in enumerate(a.experiments,1):
  print(f"[Experiment {i}/{len(a.experiments)}] {name}",flush=True); train_one(a,name,split,inv,rows,device,banks)
 # Select only after requested experiments are complete; test never loaded here.
 scores=[]
 for name in EXPERIMENTS:
  v=Path(a.out)/name/'val_metrics.json'; last=Path(a.out)/name/'last.pt'
  if v.is_file() and last.is_file():
   c=torch.load(last,map_location='cpu',weights_only=True)
   if c.get('complete') and c['split_sha256']==fingerprint(a.split): scores.append({'name':name,'val_macro_f1':read(v)['frame']['macro_f1'],'best_epoch':read(v)['best_epoch']})
 if scores:
  best=max(scores,key=lambda x:x['val_macro_f1']); write(Path(a.out)/'selection.json',dict(best=best['name'],criterion='validation frame macro-F1',scores=scores,split_sha256=fingerprint(a.split)))
  print('Validation selection:',best,'| completed:',len(scores),'/',len(EXPERIMENTS))
if __name__=='__main__': main()
