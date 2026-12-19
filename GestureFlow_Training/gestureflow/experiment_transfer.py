"""Controlled three-class transfer from the trained V2 generalist.

Preserves old runs; all arms use the same causal features/split and eval policy.
Only train/validation influence selection; official test is exploratory, as it
has already been inspected during earlier project development.
"""
import argparse,csv,tarfile,time,hashlib
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
import torch
from torch import nn
from sklearn.metrics import precision_recall_fscore_support,confusion_matrix
from gf_v2.core import Bank,load_split,load_video,seed_all,write,read,fingerprint
from .features import FAMILY_MAP,FAMILY_NAMES,CLASSES,WINDOW,FPS,family_probs
from .models import ThreeClassNet,load_pipeline,load_click
from .engine import GestureEngine

ARMS=('transfer_three','scratch_three')
def save(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.pt.tmp'); torch.save(obj,tmp); tmp.replace(path)

def file_sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def backup_previous(a):
    """Snapshot previously saved metrics/checkpoints, sources and split, no raw video copy."""
    dst=Path(a.backup); dst.parent.mkdir(parents=True,exist_ok=True)
    receipt=dst.with_suffix(dst.suffix+'.sha256')
    if dst.exists():
        if receipt.exists():
            if receipt.read_text().strip()!=file_sha256(dst): raise ValueError('Backup checksum mismatch')
            print('Verified existing backup:',dst,flush=True); return
        raise ValueError('Backup already exists without checksum; choose a new --backup path')
    files=[Path(x) for x in ('runs/gf_next','runs/gf_v2',a.previous,'gf_v2','gf_v3','GestureFlow_V3_deploy.zip') if Path(x).exists()]
    if not Path(a.previous,'selection.json').is_file() or not Path(a.split).is_file(): raise ValueError('Previous V3 selection / split missing')
    split_path=Path(a.split)
    if not any(split_path==f or f in split_path.parents for f in files): files.append(split_path)
    tmp=dst.with_suffix(dst.suffix+'.tmp')
    def filt(info):
        return None if '__pycache__' in Path(info.name).parts or info.name.endswith(('.pyc','.tmp')) else info
    with tarfile.open(tmp,'w:gz') as t:
        for f in files:
            print('Backup:',f,flush=True); t.add(f,arcname=str(f),filter=filt)
    with tarfile.open(tmp,'r:gz') as t:
        if not t.getmembers(): raise ValueError('Empty backup')
    tmp.replace(dst); receipt.write_text(file_sha256(dst),encoding='utf-8')
    print('Saved verified backup:',dst,flush=True)

@torch.inference_mode()
def predict(net,bank,batch):
    net.eval(); return np.concatenate([net(x).float().softmax(-1).cpu().numpy() for x,_ in bank.batches(batch)])

def frame_scores(y,q):
    keep=y>=0; labels=FAMILY_MAP[y[keep]]; pred=family_probs(q)[keep].argmax(1)
    pr,re,f,s=precision_recall_fscore_support(labels,pred,labels=range(3),zero_division=0)
    return dict(accuracy=float((labels==pred).mean()),macro_f1=float(f.mean()),click_macro_f1=float(f[1:].mean()),
                per_class={k:dict(precision=float(pr[i]),recall=float(re[i]),f1=float(f[i]),support=int(s[i])) for i,k in enumerate(FAMILY_NAMES)},
                confusion=confusion_matrix(labels,pred,labels=range(3)).tolist())

def train(a,inv,rows,s,device,base,base_ck,base_path):
    out=Path(a.out); sha=fingerprint(a.split)
    tr=Bank(a.data,inv,rows,s['train'],'geometry',device,3,True)
    va=Bank(a.data,inv,rows,s['val'],'geometry',device,3)
    fam=torch.tensor(FAMILY_MAP,device=device)
    counts=torch.bincount(fam[tr.y],minlength=3).float()
    if (counts==0).any(): raise ValueError('Missing training family')
    weight=(counts[0]/counts).sqrt().clamp(1,4); weight[0]=1
    print('Training family counts:',counts.tolist(),'shared weights:',weight.tolist(),flush=True)
    for name in ARMS:
        d=out/name; d.mkdir(parents=True,exist_ok=True)
        arch=base_ck['config']['arch']; feature=base_ck['config']['feature']; hidden=base_ck['hidden']
        cfg=dict(version='gf_transfer_click_v1',name='v2_three',experiment=name,arch=arch,feature=feature,hidden=hidden,window=WINDOW,
                 classes=list(FAMILY_NAMES),split_sha256=sha,seed=a.seed,epochs=a.epochs,
                 patience=a.patience,batch=a.batch,lr=a.lr,encoder_lr=a.encoder_lr,stride=3,
                 source_checkpoint_sha256=fingerprint(base_path),initialization='pretrained' if name=='transfer_three' else 'random')
        seed_all(a.seed); net=ThreeClassNet(arch,feature,hidden).to(device)
        if name=='transfer_three': net.initialize_encoder(base)
        # Same optimizer, group learning rates, and random head initialization in both arms.
        encoder=[v for k,v in net.named_parameters() if not k.startswith('head.')]
        opt=torch.optim.AdamW([{'params':encoder,'lr':a.encoder_lr},{'params':net.head.parameters(),'lr':a.lr}],weight_decay=.001)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=min(a.lr,a.encoder_lr)*.1)
        start=1; best=-1.; stale=0; history=[]; best_epoch=0
        if (d/'last.pt').exists():
            ck=torch.load(d/'last.pt',map_location=device,weights_only=True)
            if any(ck.get(k)!=v for k,v in cfg.items()): raise ValueError(f'Resume configuration mismatch: {d}; use a new --out')
            if ck['complete']:
                if not (d/'best.pt').exists(): raise ValueError('Missing best checkpoint')
                write(d/'history.json',ck['history']); print('SKIP complete',name,flush=True); continue
            net.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); sched.load_state_dict(ck['scheduler'])
            start=ck['epoch']+1; best=ck['best']; stale=ck['stale']; history=ck['history']; best_epoch=ck['best_epoch']
        for ep in range(start,a.epochs+1):
            seed_all(a.seed+ep); net.train(); total=0.; size=0; clock=time.perf_counter()
            for bi,(x,orig) in enumerate(tr.batches(a.batch,True),1):
                family=fam[orig]; y=family
                w=weight[family]*torch.where((orig==1)|(orig==2)|(orig==12)|(orig==13),1.5,1.)
                opt.zero_grad(set_to_none=True)
                amp=device.type=='cuda' and torch.cuda.is_bf16_supported()
                with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=amp):
                    loss=(nn.functional.cross_entropy(net(x),y,reduction='none')*w).sum()/w.sum()
                loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),5.); opt.step()
                total+=float(loss.detach())*len(y); size+=len(y)
                if bi==1 or bi%100==0 or size==len(tr.y): print(f'{name} epoch {ep}/{a.epochs} batch {bi}/{(len(tr.y)+a.batch-1)//a.batch} loss {total/size:.4f}',flush=True)
            fm=frame_scores(va.y.cpu().numpy(),predict(net,va,a.batch)); metric=fm['click_macro_f1']; sched.step()
            history.append(dict(epoch=ep,train_loss=total/size,val_click_macro_f1=metric,val_macro_f1=fm['macro_f1'],seconds=time.perf_counter()-clock))
            improved=metric>best+1e-6
            if improved: best=metric; stale=0; best_epoch=ep
            else: stale+=1
            complete=ep==a.epochs or stale>=a.patience
            obj=dict(cfg,model=net.state_dict(),epoch=ep,best=best,best_epoch=best_epoch,parameters=sum(x.numel() for x in net.parameters()))
            if improved: save(d/'best.pt',obj); write(d/'val_frame_metrics.json',fm)
            save(d/'last.pt',dict(obj,optimizer=opt.state_dict(),scheduler=sched.state_dict(),history=history,stale=stale,complete=complete))
            write(d/'history.json',history)
            print(f'{name} epoch {ep}: val family click F1={metric:.4f}, best={best:.4f} ({best_epoch})',flush=True)
            if complete: break
    del tr,va
    if device.type=='cuda': torch.cuda.empty_cache()

def prf(tp,fp,fn):
    p=tp/max(1,tp+fp); r=tp/max(1,tp+fn)
    return dict(tp=int(tp),fp=int(fp),fn=int(fn),precision=float(p),recall=float(r),f1=float(2*p*r/max(1e-12,p+r)))

def event_scores(bank,p,q,a,inv,dc):
    """Replay the SAME integrated gesture engine used by Windows, no mouse calls."""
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

def objective(m):
    return .85*m['click_macro_f1']+.15*m['pointer_macro_f1']-.015*m['false_per_min']

def evaluate(a,inv,rows,s,device,base,baseline,dc):
    out=Path(a.out)
    nets={'v2_mapped':None,'previous_five':baseline}
    for n in ARMS:
        net,c=load_click(out/n/'best.pt',device)
        if c['split_sha256']!=fingerprint(a.split): raise ValueError('Split mismatch')
        nets[n]=net
    result={}
    for split in ('val','test'):
        print('Replay',split,flush=True)
        bank=Bank(a.data,inv,rows,s[split],'geometry',device,3); p=predict(base,bank,a.batch)
        result[split]={}
        for name,net in nets.items():
            q=(np.stack([p[:,[0,1,2,5,6,7,8,9,12,13]].sum(1),p[:,3]+p[:,10],p[:,4]+p[:,11]],axis=1)
               if net is None else predict(net,bank,a.batch))
            frame=frame_scores(bank.y.cpu().numpy(),q); event=event_scores(bank,p,q,a,inv,dc)
            result[split][name]=dict(frame=frame,event=event,objective=objective(event),parameters=sum(x.numel() for x in (base if net is None else net).parameters()))
            print(split,name,'event F1',round(event['click_macro_f1'],4),'FP/min',round(event['false_per_min'],3),flush=True)
        write(out/(split+'_metrics.json'),result[split])
        if split=='val':
            val=result['val']; prior=val['previous_five']
            allowed=[n for n in ('v2_mapped',*ARMS) if val[n]['objective']>prior['objective']+.005 and val[n]['event']['false_per_min']<=prior['event']['false_per_min']+.10]
            winner=max(allowed,key=lambda n:val[n]['objective']) if allowed else 'previous_five'
            write(out/'selection.json',dict(best=winner,rule='Validation only: objective=.85 click macro F1+.15 pointer macro F1-.015 false/min; require > baseline+.005 and FP/min <= baseline+.10',scores={n:x['objective'] for n,x in val.items()},split_sha256=fingerprint(a.split)))
            print('FROZEN VALIDATION SELECTION:',winner,flush=True)
        del bank,p
        if device.type=='cuda': torch.cuda.empty_cache()
    write(out/'metrics.json',dict(selected=winner,results=result,note='V2 mapped, randomly initialized three-class, pretrained-encoder three-class, and historical five-class deployment fallback evaluated with same 2-family action mapping; one same-class event per annotated G01/G02/G08/G09 segment, start..end+6 frames, unmatched events in unlabeled intervals ignored and counted. Previously inspected official test is exploratory; no repeated test tuning. No webcam accuracy claim.'))
    with (out/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f); w.writerow(['split','model','parameters','accuracy','frame_macro_f1','frame_click_f1','event_click_f1','left_event_f1','right_event_f1','G01_recall','G02_recall','pointer_f1','false_per_min','median_delay_sec','selected'])
        for sp,rs in result.items():
            for n,r in rs.items():
                fm,e=r['frame'],r['event']
                w.writerow([sp,n,r['parameters'],fm['accuracy'],fm['macro_f1'],fm['click_macro_f1'],e['click_macro_f1'],e['per_class']['LEFT_CLICK']['f1'],e['per_class']['RIGHT_CLICK']['f1'],e['raw_gesture_recall']['G01']['recall'],e['raw_gesture_recall']['G02']['recall'],e['pointer_macro_f1'],e['false_per_min'],e['median_delay_sec'],n==winner])
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['v2_mapped','previous_five','scratch_three','transfer_three']; x=np.arange(len(names)); fig,axs=plt.subplots(1,2,figsize=(11,4))
    for i,sp in enumerate(('val','test')):
        axs[0].bar(x+(i-.5)*.35,[result[sp][n]['event']['click_macro_f1'] for n in names],.35,label=sp)
        axs[1].bar(x+(i-.5)*.35,[result[sp][n]['event']['false_per_min'] for n in names],.35,label=sp)
    for ax,y in zip(axs,('Click event macro-F1','False clicks / labeled minute')):
        ax.set_xticks(x,['V2 mapped','Old 5-class','3-class scratch','3-class transfer'],rotation=15); ax.set_ylabel(y); ax.legend()
    axs[0].set_ylim(0,1); fig.tight_layout(); fig.savefig(out/'comparison.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for n in ARMS:
        h=read(out/n/'history.json'); ax.plot([i['epoch'] for i in h],[i['val_click_macro_f1'] for i in h],label=n,marker='o')
    ax.set(xlabel='Epoch',ylabel='Validation family frame macro-F1',ylim=(0,1)); ax.legend(); fig.tight_layout(); fig.savefig(out/'validation_curves.png',dpi=180); plt.close(fig)
    return winner

def export(a,winner,dc,base_path,old_path):
    out=Path(a.out)
    path=None if winner=='v2_mapped' else old_path if winner=='previous_five' else out/winner/'best.pt'
    specialist=None if path is None else 'click_base' if winner=='previous_five' else 'v2_three'
    new=dict(dc,best=winner,specialist=specialist,specialist_sha256=fingerprint(path) if path is not None else None)
    write(out/'deploy_decoder.json',new)
    zpath=Path(a.deploy); tmp=zpath.with_suffix('.zip.tmp')
    with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
        for p in sorted(Path(__file__).parent.glob('*.py')):
            if not p.name.startswith(('experiment','test_')): z.write(p,'gestureflow/'+p.name)
        z.write(base_path,'deploy/best.pt')
        if path is not None: z.write(path,'deploy/click.pt')
        z.write(out/'deploy_decoder.json','deploy/decoder.json')
        z.write(a.model,'assets/hand_landmarker.task')
        readme=Path(__file__).parent.parent/'README_GestureFlow.md'
        if readme.exists(): z.write(readme,'README_GestureFlow.md')
        z.writestr('requirements.txt','numpy\nmediapipe\nopencv-contrib-python\npyautogui\nPillow\ntorch\n')
    tmp.replace(zpath)
    archive=out/'experiment_results.tar.gz'; temp=archive.with_suffix('.tmp')
    with tarfile.open(temp,'w:gz') as t:
        for p in [out/'selection.json',out/'metrics.json',out/'comparison.csv',out/'comparison.png',out/'validation_curves.png',out/'val_metrics.json',out/'test_metrics.json',*[f for n in ARMS for f in (out/n/'history.json',out/n/'val_frame_metrics.json')]]:
            t.add(p,arcname=str(p.relative_to(out)))
        t.add(a.split,arcname='split.json')
    temp.replace(archive)
    print('Finished. Deployment:',zpath,'Results:',archive,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='data'); p.add_argument('--split',default='runs/gf_next/split.json')
    p.add_argument('--v2',default='runs/gf_v2'); p.add_argument('--previous',default='runs/gf_v3')
    p.add_argument('--out',default='runs/gf_transfer'); p.add_argument('--backup',default='backups/GestureFlow_before_final.tar.gz')
    p.add_argument('--deploy',default='GestureFlow_transfer_deploy.zip'); p.add_argument('--model',default='assets/hand_landmarker.task')
    p.add_argument('--epochs',type=int,default=50); p.add_argument('--patience',type=int,default=10)
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--lr',type=float,default=.001); p.add_argument('--encoder-lr',type=float,default=.0005); p.add_argument('--seed',type=int,default=42); p.add_argument('--device',default='auto')
    p.add_argument('--backup-only',action='store_true'); a=p.parse_args()
    if Path(a.out).resolve() in {Path(x).resolve() for x in ('runs/gf_next','runs/gf_final',a.v2,a.previous)}: raise ValueError('Final output must not overwrite previous experiments')
    backup_previous(a)
    if a.backup_only: return
    torch.set_num_threads(2); device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    dcpath=Path(a.previous)/'selection.json'; dc=read(dcpath)
    base_path=Path(a.v2)/dc['base_model']/'best.pt'
    old_path=Path(a.previous)/dc['specialist']/'best.pt'
    if dc['split_sha256']!=fingerprint(a.split) or not Path(a.model).exists(): raise ValueError('Split/asset mismatch')
    base,baseline,dc=load_pipeline(base_path,dcpath,old_path,device)
    if baseline is None or baseline.head.out_features!=5 or dc['specialist']!='click_base': raise ValueError('Expected previous five-class click_base specialist')
    if not (0<a.lr and 0<a.encoder_lr and min(a.epochs,a.patience,a.batch)>0): raise ValueError('Invalid training settings')
    inv,rows,s=load_split(a.split,a.data)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    print('Controlled experiment device:',device,flush=True)
    base_ck=torch.load(base_path,map_location='cpu',weights_only=True)
    train(a,inv,rows,s,device,base,base_ck,base_path)
    winner=evaluate(a,inv,rows,s,device,base,baseline,dc)
    export(a,winner,dc,base_path,old_path)
if __name__=='__main__': main()
