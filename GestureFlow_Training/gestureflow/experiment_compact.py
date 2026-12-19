"""One exploratory follow-up: original lightweight ClickNet with 3 outputs.

Requires existing gestureflow.experiment_transfer and completed gf_transfer runs.
No changes to old model, data split, decoder, or previous test results.
"""
import argparse,csv,tarfile,time
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
import torch
from torch import nn
from gf_v2.core import Bank,load_split,seed_all,write,read,fingerprint
from .features import FAMILY_MAP,FAMILY_NAMES,WINDOW
from .models import ClickNet,load_click,load_pipeline
from .experiment_transfer import (predict,frame_scores,event_scores,objective,save,file_sha256)

NAME='compact_three'
RUNTIME_FILES=('__init__.py','app.py','features.py','models.py','decoder.py','control.py','engine.py')

def archive_previous(a):
    src=Path(a.transfer)
    if not (src/'selection.json').is_file() or not (src/'test_metrics.json').is_file():
        raise ValueError('Complete transfer experiment before this follow-up')
    p=Path(a.backup); p.parent.mkdir(parents=True,exist_ok=True)
    receipt=p.with_suffix(p.suffix+'.sha256')
    if p.exists():
        if not receipt.is_file() or receipt.read_text().strip()!=file_sha256(p):
            raise ValueError('Transfer backup checksum missing or mismatched')
        print('Verified existing backup:',p,flush=True); return
    tmp=p.with_suffix(p.suffix+'.tmp')
    with tarfile.open(tmp,'w:gz') as t:
        t.add(src,arcname=str(src))
        deploy=Path('GestureFlow_transfer_deploy.zip')
        if deploy.exists(): t.add(deploy,arcname=deploy.name)
    with tarfile.open(tmp,'r:gz') as t:
        if not t.getmembers(): raise ValueError('Empty backup')
    tmp.replace(p); receipt.write_text(file_sha256(p),encoding='utf-8')
    print('Saved transfer backup:',p,flush=True)

def fit(a,inv,rows,split,device,hidden):
    out=Path(a.out); folder=out/NAME; folder.mkdir(parents=True,exist_ok=True)
    sig=dict(version='gf_final_click_v1',name='click_base',experiment=NAME,hidden=hidden,window=WINDOW,
             classes=list(FAMILY_NAMES),split_sha256=fingerprint(a.split),seed=a.seed,epochs=a.epochs,
             patience=a.patience,batch=a.batch,lr=a.lr,stride=3)
    prior=None
    if (folder/'last.pt').exists():
        prior=torch.load(folder/'last.pt',map_location='cpu',weights_only=True)
        if any(prior.get(k)!=v for k,v in sig.items()):
            raise ValueError('Incompatible resume configuration; use another --out')
        if prior['complete']:
            if not (folder/'best.pt').is_file(): raise ValueError('Best checkpoint missing')
            write(folder/'history.json',prior['history']); print('SKIP completed compact training',flush=True); return
    tr=Bank(a.data,inv,rows,split['train'],'geometry',device,3,True)
    va=Bank(a.data,inv,rows,split['val'],'geometry',device,3)
    lookup=torch.tensor(FAMILY_MAP,device=device); counts=torch.bincount(lookup[tr.y],minlength=3).float()
    if (counts==0).any(): raise ValueError('A family is absent from training split')
    weights=(counts[0]/counts).sqrt().clamp(1,4); weights[0]=1
    seed_all(a.seed); net=ClickNet('click_base',hidden,3).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=a.lr*.1)
    params=sum(x.numel() for x in net.parameters())
    print('Compact network parameters:',params,'Family counts:',counts.tolist(),'weights:',weights.tolist(),flush=True)
    history=[]; start=1; best=-1.; stale=0; best_epoch=0
    if prior is not None:
        net.load_state_dict(prior['model']); opt.load_state_dict(prior['optimizer']); sched.load_state_dict(prior['scheduler'])
        start=prior['epoch']+1; best=prior['best']; stale=prior['stale']; best_epoch=prior['best_epoch']; history=prior['history']
    for epoch in range(start,a.epochs+1):
        seed_all(a.seed+epoch); net.train(); total=0.; num=0; t0=time.perf_counter()
        for bi,(x,orig) in enumerate(tr.batches(a.batch,True),1):
            y=lookup[orig]; w=weights[y]*torch.where((orig==1)|(orig==2)|(orig==12)|(orig==13),1.5,1.)
            opt.zero_grad(set_to_none=True); amp=device.type=='cuda' and torch.cuda.is_bf16_supported()
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=amp):
                loss=(nn.functional.cross_entropy(net(x),y,reduction='none')*w).sum()/w.sum()
            loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),5.); opt.step()
            total+=float(loss.detach())*len(y); num+=len(y)
            if bi==1 or bi%100==0 or num==len(tr.y):
                print(f'{NAME} epoch {epoch}/{a.epochs} batch {bi}/{(len(tr.y)+a.batch-1)//a.batch} loss {total/num:.4f}',flush=True)
        fm=frame_scores(va.y.cpu().numpy(),predict(net,va,a.batch)); score=fm['click_macro_f1']; sched.step()
        history.append(dict(epoch=epoch,train_loss=total/num,val_click_macro_f1=score,val_macro_f1=fm['macro_f1'],seconds=time.perf_counter()-t0))
        improve=score>best+1e-6
        if improve: best=score; best_epoch=epoch; stale=0
        else: stale+=1
        done=epoch==a.epochs or stale>=a.patience
        obj=dict(sig,model=net.state_dict(),epoch=epoch,best=best,best_epoch=best_epoch,parameters=params)
        if improve: save(folder/'best.pt',obj); write(folder/'val_frame_metrics.json',fm)
        save(folder/'last.pt',dict(obj,optimizer=opt.state_dict(),scheduler=sched.state_dict(),history=history,stale=stale,complete=done))
        write(folder/'history.json',history)
        print(f'{NAME} epoch {epoch}: val family click F1={score:.4f} best={best:.4f} ({best_epoch}) stale={stale}',flush=True)
        if done: break

def evaluate(a,inv,rows,split,device,base,dc):
    out=Path(a.out); transfer=Path(a.transfer)
    prev_sel=read(transfer/'selection.json')
    if prev_sel['split_sha256']!=fingerprint(a.split): raise ValueError('Previous split mismatch')
    old=prev_sel['best']
    net,ck=load_click(out/NAME/'best.pt',device)
    if ck['split_sha256']!=prev_sel['split_sha256']: raise ValueError('Compact split mismatch')
    combined={}
    for sp in ('val','test'):
        previous=read(transfer/(sp+'_metrics.json'))
        if old not in previous or NAME in previous: raise ValueError('Previous metrics invalid')
        bank=Bank(a.data,inv,rows,split[sp],'geometry',device,3)
        pp=predict(base,bank,a.batch); qq=predict(net,bank,a.batch)
        frame=frame_scores(bank.y.cpu().numpy(),qq); event=event_scores(bank,pp,qq,a,inv,dc)
        row=dict(frame=frame,event=event,objective=objective(event),parameters=sum(x.numel() for x in net.parameters()))
        combined[sp]=dict(previous,**{NAME:row})
        print(sp,NAME,'event F1',round(event['click_macro_f1'],4),'FP/min',round(event['false_per_min'],3),flush=True)
        write(out/(sp+'_metrics.json'),combined[sp])
        if sp=='val':
            prior=previous[old]
            accept=row['objective']>prior['objective']+.005 and event['false_per_min']<=prior['event']['false_per_min']+.10
            winner=NAME if accept else old
            write(out/'selection.json',dict(best=winner,previous_frozen_winner=old,split_sha256=prev_sel['split_sha256'],
                 rule='Validation only; compact objective > previous frozen winner+.005 and FP/min <= previous winner+.10',
                 scores={n:r['objective'] for n,r in combined[sp].items()}))
            print('FROZEN VALIDATION SELECTION:',winner,flush=True)
        del bank,pp,qq
        if device.type=='cuda': torch.cuda.empty_cache()
    write(out/'metrics.json',dict(selected=winner,results=combined,note='One additional exploratory experiment after viewing previous official test; same split, engine and event metric, reuse already computed comparator metrics. Do not treat as blind test or claim test-independent discovery. No webcam accuracy claim.'))
    with (out/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f); w.writerow(['split','model','parameters','accuracy','frame_macro_f1','frame_click_f1','event_click_f1','left_event_f1','right_event_f1','G01_recall','G02_recall','pointer_f1','false_per_min','median_delay_sec','selected'])
        for sp,items in combined.items():
            for n,r in items.items():
                fm,e=r['frame'],r['event']
                w.writerow([sp,n,r['parameters'],fm['accuracy'],fm['macro_f1'],fm['click_macro_f1'],e['click_macro_f1'],e['per_class']['LEFT_CLICK']['f1'],e['per_class']['RIGHT_CLICK']['f1'],e['raw_gesture_recall']['G01']['recall'],e['raw_gesture_recall']['G02']['recall'],e['pointer_macro_f1'],e['false_per_min'],e['median_delay_sec'],n==winner])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=list(combined['val']); xx=np.arange(len(names)); fig,axs=plt.subplots(1,2,figsize=(12,4))
    for i,sp in enumerate(('val','test')):
        axs[0].bar(xx+(i-.5)*.34,[combined[sp][n]['event']['click_macro_f1'] for n in names],.34,label=sp)
        axs[1].bar(xx+(i-.5)*.34,[combined[sp][n]['event']['false_per_min'] for n in names],.34,label=sp)
    for ax,label in zip(axs,('Click event macro-F1','False clicks / labeled minute')):
        ax.set_xticks(xx,names,rotation=23); ax.legend(); ax.set_ylabel(label)
    axs[0].set_ylim(0,1); fig.tight_layout(); fig.savefig(out/'comparison.png',dpi=180); plt.close(fig)
    h=read(out/NAME/'history.json'); fig,ax=plt.subplots(figsize=(7,4))
    ax.plot([i['epoch'] for i in h],[i['val_click_macro_f1'] for i in h],marker='o'); ax.set(xlabel='Epoch',ylabel='Validation family click F1',ylim=(0,1))
    fig.tight_layout(); fig.savefig(out/'learning_curve.png',dpi=180); plt.close(fig)
    return winner

def export(a,winner,dc,base_path,old_path):
    out=Path(a.out); transfer=Path(a.transfer)
    if winner==NAME: ckpath=out/NAME/'best.pt'; specialist='click_base'
    elif winner=='previous_five': ckpath=old_path; specialist=dc['specialist']
    elif winner=='v2_mapped': ckpath=None; specialist=None
    elif winner in ('scratch_three','transfer_three'): ckpath=transfer/winner/'best.pt'; specialist='v2_three'
    else: raise ValueError(f'Unknown winner {winner}')
    new=dict(dc,best=winner,specialist=specialist,specialist_sha256=fingerprint(ckpath) if ckpath else None)
    write(out/'deploy_decoder.json',new)
    zpath=Path(a.deploy); tmp=zpath.with_suffix('.zip.tmp')
    with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
        for n in RUNTIME_FILES: z.write(Path(__file__).parent/n,'gestureflow/'+n)
        z.write(base_path,'deploy/best.pt'); z.write(out/'deploy_decoder.json','deploy/decoder.json')
        if ckpath: z.write(ckpath,'deploy/click.pt')
        z.write(a.model,'assets/hand_landmarker.task')
        z.writestr('README_GestureFlow.md','Run on Windows: python -m gestureflow.app --enable-actions\nE start/pause; D diagnostics; Q quit; 5/6/7 scroll.\nUses validation-frozen checkpoint. Fist 1.2s, screenshot window 3s.\n')
        z.writestr('requirements.txt','numpy\nmediapipe\nopencv-contrib-python\npyautogui\nPillow\ntorch\n')
    with ZipFile(tmp) as z:
        if z.testzip(): raise ValueError('Corrupt deployment archive')
    tmp.replace(zpath)
    archive=out/'experiment_results.tar.gz'; temp=archive.with_suffix('.tmp')
    with tarfile.open(temp,'w:gz') as t:
        for p in (out/'metrics.json',out/'selection.json',out/'comparison.csv',out/'comparison.png',out/'learning_curve.png',out/'val_metrics.json',out/'test_metrics.json',out/NAME/'history.json',out/NAME/'val_frame_metrics.json'):
            t.add(p,arcname=str(p.relative_to(out)))
        t.add(a.split,arcname='split.json')
    temp.replace(archive)
    print('Finished. Deployment:',zpath,'Results:',archive,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='data'); p.add_argument('--split',default='runs/gf_next/split.json')
    p.add_argument('--v2',default='runs/gf_v2'); p.add_argument('--previous',default='runs/gf_v3'); p.add_argument('--transfer',default='runs/gf_transfer')
    p.add_argument('--out',default='runs/gf_compact'); p.add_argument('--backup',default='backups/GestureFlow_transfer_before_compact.tar.gz')
    p.add_argument('--deploy',default='GestureFlow_compact_deploy.zip'); p.add_argument('--model',default='assets/hand_landmarker.task')
    p.add_argument('--epochs',type=int,default=50); p.add_argument('--patience',type=int,default=10); p.add_argument('--batch',type=int,default=256)
    p.add_argument('--lr',type=float,default=.001); p.add_argument('--seed',type=int,default=42); p.add_argument('--device',default='auto'); a=p.parse_args()
    if min(a.epochs,a.patience,a.batch)<=0 or a.lr<=0: p.error('Invalid settings')
    if Path(a.out).resolve() in {Path(x).resolve() for x in ('runs/gf_next','runs/gf_final',a.previous,a.transfer,a.v2)}: p.error('Use a new output directory')
    archive_previous(a)
    torch.set_num_threads(2); device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    dcpath=Path(a.previous)/'selection.json'; dc=read(dcpath)
    base_path=Path(a.v2)/dc['base_model']/'best.pt'; old_path=Path(a.previous)/dc['specialist']/'best.pt'
    if dc['split_sha256']!=fingerprint(a.split) or not Path(a.model).exists(): raise ValueError('Split or MediaPipe model mismatch')
    base,old,dc=load_pipeline(base_path,dcpath,old_path,device)
    if old is None or dc['specialist']!='click_base' or old.head.out_features!=5: raise ValueError('Expected previous click_base five-class checkpoint')
    old_ck=torch.load(old_path,map_location='cpu',weights_only=True); hidden=old_ck['hidden']
    del old
    inv,rows,split=load_split(a.split,a.data)
    print('Compact experiment:',device,'original specialist hidden:',hidden,flush=True)
    fit(a,inv,rows,split,device,hidden)
    if device.type=='cuda': torch.cuda.empty_cache()
    winner=evaluate(a,inv,rows,split,device,base,dc)
    export(a,winner,dc,base_path,old_path)
if __name__=='__main__': main()
