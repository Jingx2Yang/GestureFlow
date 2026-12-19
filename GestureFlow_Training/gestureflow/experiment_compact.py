import argparse
import csv
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from gf_v2.core import Bank, load_split, seed_all, write, read, fingerprint
from .features import FAMILY_MAP, FAMILY_NAMES, WINDOW
from .models import ClickNet, load_click, model_from_ckpt
from .click_metrics import predict, frame_scores, event_scores, save

NAME = 'compact_three'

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


def evaluate(a, inv, rows, split, device):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sha = fingerprint(a.split)
    dc = read(a.decoder)
    if dc['split_sha256'] != sha:
        raise ValueError('Frozen decoder configuration belongs to a different split')
    base_path = Path(a.base_checkpoint)
    click_path = Path(a.compact_checkpoint) if a.compact_checkpoint else out / NAME / 'best.pt'
    base, bc = model_from_ckpt(base_path, device)
    net, ck = load_click(click_path, device)
    if bc['name'] != 'v2_aux' or bc['config']['feature'] != 'geometry' or not bc['config'].get('aux'):
        raise ValueError('Expected a V2-Aux checkpoint')
    if (ck.get('experiment') != NAME or ck['name'] != 'click_base'
            or ck['classes'] != list(FAMILY_NAMES) or ck['hidden'] != 48):
        raise ValueError('Expected a Compact-3 checkpoint')
    if bc['split_sha256'] != sha or ck['split_sha256'] != sha:
        raise ValueError('Checkpoint data split mismatch')
    base_params = sum(x.numel() for x in base.parameters())
    compact_params = sum(x.numel() for x in net.parameters())
    results = {}
    for sp in ('val', 'test'):
        bank = Bank(a.data, inv, rows, split[sp], 'geometry', device, 3)
        p = predict(base, bank, a.batch)
        # Exact historical mapping used by the single-model comparator.
        mapped = np.stack([p[:, [0,1,2,5,6,7,8,9,12,13]].sum(1),
                           p[:,3]+p[:,10], p[:,4]+p[:,11]], axis=1)
        specialist = predict(net, bank, a.batch)
        y = bank.y.cpu().numpy()
        results[sp] = {}
        for name, q, total_params, click_params in (
            ('v2_mapped', mapped, base_params, 0),
            (NAME, specialist, base_params + compact_params, compact_params),
        ):
            frame = frame_scores(y, q)
            event = event_scores(bank, p, q, a, inv, dc)
            results[sp][name] = dict(frame=frame, event=event, parameters=total_params,
                                    specialist_parameters=click_params)
            print(sp, name, 'event F1', round(event['click_macro_f1'], 4),
                  'FP/min', round(event['false_per_min'], 3), flush=True)
        write(out / (sp + '_metrics.json'), results[sp])
        del bank, p, mapped, specialist, y
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    # The deployed architecture is predetermined. Do not select using test results.
    write(out / 'metrics.json', dict(results=results,
        note='Historical offline replay, same split, generalist and action policy. The official test had previously been inspected. Compact-3 was fixed for deployment; this comparison is not a fresh model selection or a webcam accuracy measurement. parameters counts all loaded recognition-model weights.'))
    with (out / 'comparison.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['split','model','total_parameters','specialist_parameters','accuracy',
            'frame_macro_f1','frame_click_f1','event_click_f1','event_micro_f1',
            'event_precision','event_recall','left_event_f1','right_event_f1',
            'pointer_f1','false_per_min','median_delay_sec','tp','fp','fn'])
        for sp, items in results.items():
            for name, r in items.items():
                fm, e = r['frame'], r['event']
                micro = e['micro']
                w.writerow([sp,name,r['parameters'],r['specialist_parameters'],fm['accuracy'],
                    fm['macro_f1'],fm['click_macro_f1'],e['click_macro_f1'],micro['f1'],
                    micro['precision'],micro['recall'],e['per_class']['LEFT_CLICK']['f1'],
                    e['per_class']['RIGHT_CLICK']['f1'],e['pointer_macro_f1'],
                    e['false_per_min'],e['median_delay_sec'],micro['tp'],micro['fp'],micro['fn']])
    # New manifest corresponds to these exact checkpoints. Never overwrite the released demo.
    write(out / 'deploy_decoder.json', dict(
        best=NAME, specialist='click_base', base_model='v2_aux',
        base_config=dc['base_config'], config=dc['config'],
        split_sha256=sha, base_sha256=fingerprint(base_path),
        specialist_sha256=fingerprint(click_path),
        selection_rule='validation_frame_click_f1'))
    plot(a, results)
    print('Saved matched comparison:', out, flush=True)


def plot(a, results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = Path(a.out)
    names = ['v2_mapped', NAME]
    labels = ['V2-Aux', 'V2-Aux + Compact-3']
    xx = np.arange(2)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for i, sp in enumerate(('val', 'test')):
        axs[0].bar(xx+(i-.5)*.34, [results[sp][n]['event']['click_macro_f1'] for n in names], .34, label=sp)
        axs[1].bar(xx+(i-.5)*.34, [results[sp][n]['event']['false_per_min'] for n in names], .34, label=sp)
    for ax, label in zip(axs, ('Click event macro-F1', 'False clicks / labeled minute')):
        ax.set_xticks(xx, labels, rotation=12)
        ax.legend()
        ax.set_ylabel(label)
    axs[0].set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out / 'comparison.png', dpi=180)
    plt.close(fig)
    history = out / NAME / 'history.json'
    if history.is_file() and not a.compact_checkpoint:
        h = read(history)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot([i['epoch'] for i in h], [i['val_click_macro_f1'] for i in h], marker='o')
        ax.set(xlabel='Epoch', ylabel='Validation family click F1', ylim=(0,1))
        fig.tight_layout()
        fig.savefig(out / 'learning_curve.png', dpi=180)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['train','evaluate','all'], default='all')
    p.add_argument('--data', default='data')
    p.add_argument('--split', default='data/split.json')
    p.add_argument('--base-checkpoint', default='runs/gf_v2/v2_aux/best.pt')
    p.add_argument('--compact-checkpoint', help='Use an existing Compact-3 checkpoint for evaluate only')
    p.add_argument('--decoder', default='configs/click_decoder.json')
    p.add_argument('--out', default='runs/gf_compact_repro')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='auto')
    a = p.parse_args()
    if min(a.epochs,a.patience,a.batch) <= 0 or a.lr <= 0:
        p.error('Invalid settings')
    if a.compact_checkpoint and a.stage != 'evaluate':
        p.error('--compact-checkpoint requires --stage evaluate')
    if Path(a.out).resolve() in {Path(x).resolve() for x in ('runs/gf_next', 'runs/gf_v2', 'runs/gf_compact')}:
        p.error('Use a separate output directory to preserve the original runs')
    if a.stage in ('all','evaluate') and not Path(a.base_checkpoint).is_file():
        p.error('V2-Aux checkpoint not found; train it first or supply --base-checkpoint')
    if a.stage == 'evaluate' and not Path(a.compact_checkpoint or Path(a.out)/NAME/'best.pt').is_file():
        p.error('Compact-3 checkpoint not found; train it first or supply --compact-checkpoint')
    torch.set_num_threads(2)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device)
    inv, rows, split = load_split(a.split, a.data)
    if a.stage in ('train','all'):
        # Historical Compact-3 has 48 hidden channels and three outputs.
        fit(a, inv, rows, split, device, hidden=48)
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    if a.stage in ('evaluate','all'):
        evaluate(a, inv, rows, split, device)


if __name__ == '__main__':
    main()
