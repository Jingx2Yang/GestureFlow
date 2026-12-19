import json, random, re, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CLASSES = ['D0X','B0A','B0B']+[f'G{i:02d}' for i in range(1,12)]
NCLASS=len(CLASSES)
SOURCE='original_ipn_hand_320x240_frames'
FPS=30
WINDOW=96
TRAIN_STRIDE=6
EVAL_STRIDE=3
HOLD=5
VERSION='gf_next_v1'
DIMS={'pose':65,'motion':132}
EXPERIMENTS={
 'gru_pose':dict(arch='gru',feature='pose',weighted=False,augment=False),
 'tcn_pose':dict(arch='tcn',feature='pose',weighted=False,augment=False),
 'tcn_motion':dict(arch='tcn',feature='motion',weighted=False,augment=False),
 'tcn_weighted':dict(arch='tcn',feature='motion',weighted=True,augment=False),
 'tcn_robust':dict(arch='tcn',feature='motion',weighted=True,augment=True),
}

def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x):
 p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8'); t.replace(p)
def seed_all(s):
 random.seed(s); np.random.seed(s); torch.manual_seed(s)
 if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
def fingerprint(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def group_id(vid):
 m=re.fullmatch(r'(.+)_[RL]_#\d+',vid,re.I)
 if not m: raise ValueError(f'Unrecognized original video ID {vid}; verify subject metadata before splitting')
 return m.group(1)

def metadata(root='data'):
 root=Path(root); man=root/'segments_aligned.json'; inv=read(root/'frame_inventory.json'); data=read(man)
 if not inv.get('verified') or inv['source']!=SOURCE: raise ValueError('Invalid frame inventory')
 rows=defaultdict(list); splits={}
 for r in data['segments']:
  v=r['video']; s=r['split']; n=inv['videos'][v]['frames']
  if s not in ('training','testing') or splits.setdefault(v,s)!=s or r['label'] not in CLASSES or not 1<=r['start']<=r['end']<=n: raise ValueError(r)
  rows[v].append(r)
 if set(rows)!=set(inv['videos']): raise ValueError('Manifest/inventory mismatch')
 for v,rr in rows.items():
  rr.sort(key=lambda r:r['start']); prev=0
  for r in rr:
   if r['start']<=prev: raise ValueError(f'Overlap {v}')
   prev=r['end']
 return inv,rows,splits,fingerprint(man)

def make_split(root='data',out='runs/gf_next/split.json',seed=42,partial=False):
 inv,rows,splits,sha=metadata(root); groups=defaultdict(list)
 for v in rows: groups[group_id(v)].append(v)
 for g,vs in groups.items():
  if len({splits[v] for v in vs})!=1: raise ValueError(f'Official split crosses filename group {g}; inspect metadata')
 train=sorted(g for g,vs in groups.items() if splits[vs[0]]=='training'); test=sorted(set(groups)-set(train))
 if not partial and (len(train),len(test),len(rows),sum(map(len,rows.values())))!=(37,13,200,5649): raise ValueError('Unexpected group/video/segment counts; inspect subject metadata')
 if not partial and any(len(vs)!=4 for vs in groups.values()): raise ValueError('Expected four videos per inferred subject group; inspect metadata')
 if len(train)<2 or not test: raise ValueError('Insufficient groups')
 rng=random.Random(seed); rng.shuffle(train); nv=max(1,round(len(train)*.2)); val=train[:nv]; tr=train[nv:]
 result={'version':VERSION,'manifest_sha256':sha,'seed':seed,'group_rule':'filename prefix before _R/_L_#; validated group counts, not independently verified metadata identity','train_groups':sorted(tr),'val_groups':sorted(val),'test_groups':test}
 for name,gs in [('train',tr),('val',val),('test',test)]:
  result[name]=sorted(v for g in gs for v in groups[g]); counts=np.bincount([CLASSES.index(r['label']) for v in result[name] for r in rows[v]],minlength=NCLASS)
  if not partial and min(counts)==0: raise ValueError(f'Missing class in {name}')
  print(name,len(gs),'groups',len(result[name]),'videos',int(counts.sum()),'segments',counts.tolist())
 write(out,result); return result

def load_split(p,root):
 inv,rows,official,sha=metadata(root); s=read(p)
 if s['version']!=VERSION or s['manifest_sha256']!=sha: raise ValueError('Split version/manifest changed')
 a,b,c=map(lambda k:set(s[k]),('train','val','test'))
 if a&b or a&c or b&c or a|b|c!=set(rows): raise ValueError('Invalid split partition')
 if {v for v in official if official[v]=='testing'}!=c: raise ValueError('Official test partition changed')
 if {group_id(v) for v in a}&{group_id(v) for v in b}: raise ValueError('Validation group overlap')
 return inv,rows,s

def load_video(root,vid,n):
 with np.load(Path(root)/'landmarks'/f'{vid}.npz',allow_pickle=False) as z:
  if str(z['source_timeline'].item())!=SOURCE or z['landmarks'].shape!=(n,21,3) or z['mask'].shape!=(n,) or abs(float(z['fps'])-FPS)>1e-3: raise ValueError(f'Invalid canonical cache {vid}')
  if not np.isin(z['mask'],[0,1]).all(): raise ValueError(f'Invalid mask {vid}')
  x=z['landmarks'].astype(np.float32); m=z['mask'].astype(bool)
  if not np.isfinite(x[m]).all(): raise ValueError(f'Nonfinite valid coordinates {vid}')
 return x,m

class Featurizer:
 """Same causal per-frame transform for offline and webcam. No future interpolation."""
 def __init__(self,mode): self.mode=mode; self.reset()
 def reset(self): self.last_pose=None; self.last_wrist=None; self.age=HOLD+1; self.prev_observed=False
 def step(self,points,observed):
  observed=bool(observed and np.isfinite(points).all()); delta=np.zeros(63,np.float32); global_delta=np.zeros(3,np.float32); motion_valid=0.
  if observed:
   # Normalized x/y use different image dimensions; convert y to x units.
   p=np.asarray(points,dtype=np.float32).copy(); p[:,1]*=.75; wrist=p[0].copy(); rel=p-wrist
   scale=max(float(np.mean(np.linalg.norm(rel[[5,9,13,17]],axis=1))),.025)
   pose=np.clip(rel/scale,-5,5).reshape(-1)
   if self.prev_observed:
    delta=np.clip(pose-self.last_pose,-3,3); global_delta=np.clip((wrist-self.last_wrist)*10,-3,3); motion_valid=1.
   self.last_pose=pose; self.last_wrist=wrist; self.age=0
  else: self.age+=1
  usable=self.last_pose is not None and self.age<=HOLD
  pose=self.last_pose if usable else np.zeros(63,np.float32)
  self.prev_observed=observed
  base=np.concatenate([pose,np.array([observed,usable],np.float32)])
  if self.mode=='pose': return base
  return np.concatenate([base,delta,global_delta,np.array([motion_valid],np.float32)])

def features(x,m,mode):
 # Vectorized equivalent to streaming transform. Missing frames never use future observations.
 n=len(m); p=np.zeros_like(x); p[m]=x[m]; p[:,:,1]*=.75; wrist=p[:,0].copy(); rel=p-wrist[:,None,:]
 scale=np.maximum(np.linalg.norm(rel[:,[5,9,13,17]],axis=2).mean(1),.025)
 pose=np.clip(rel/scale[:,None,None],-5,5).reshape(n,63)
 ids=np.arange(n); prev=np.maximum.accumulate(np.where(m,ids,-HOLD-1)); usable=(ids-prev<=HOLD)&(prev>=0)
 held=np.zeros_like(pose); held[usable]=pose[prev[usable]]
 base=np.column_stack([held,m,usable]).astype(np.float32)
 if mode=='pose': return base
 valid=np.r_[False,m[1:]&m[:-1]]; d=np.zeros_like(pose); g=np.zeros((n,3),np.float32)
 d[1:]=np.clip(pose[1:]-pose[:-1],-3,3); g[1:]=np.clip((wrist[1:]-wrist[:-1])*10,-3,3); d[~valid]=0; g[~valid]=0
 return np.column_stack([base,d,g,valid]).astype(np.float32)

class Bank:
 def __init__(self,root,inv,rows,vids,mode,device,stride,training=False):
  xs=[]; ends=[]; ys=[]; self.records=[]; offset=0; self.window=WINDOW
  for vid in vids:
   n=inv['videos'][vid]['frames']; x,m=load_video(root,vid,n); ft=features(x,m,mode); label=np.full(n,-1,np.int64)
   for r in rows[vid]: label[r['start']-1:r['end']]=CLASSES.index(r['label'])
   # identical regular grid for inference; optionally cover rare short training segments.
   ticks=np.arange(0,n,stride,dtype=np.int64)
   if training:
    extra=[(r['start']+r['end'])//2-1 for r in rows[vid] if not np.any((ticks>=r['start']-1)&(ticks<r['end']))]
    if extra: ticks=np.unique(np.r_[ticks,extra])
    ticks=ticks[label[ticks]>=0]
   xs.append(np.pad(ft,((WINDOW-1,0),(0,0)))); ends.append(ticks+offset+WINDOW-1); ys.append(label[ticks]);
   self.records.append(dict(video=vid,ticks=ticks,labels=label,mask=m,segments=rows[vid],count=len(ticks)))
   offset+=n+WINDOW-1
  self.x=torch.as_tensor(np.concatenate(xs),device=device); self.ends=torch.as_tensor(np.concatenate(ends),device=device); self.y=torch.as_tensor(np.concatenate(ys),device=device)
  self.device=device; self.relative=torch.arange(1-WINDOW,1,device=device)
 def batches(self,batch,shuffle=False):
  order=torch.randperm(len(self.y),device=self.device) if shuffle else torch.arange(len(self.y),device=self.device)
  for ix in order.split(batch): yield self.x[self.ends[ix,None]+self.relative[None,:]],self.y[ix]

class CausalBlock(nn.Module):
 def __init__(self,h,d):
  super().__init__(); self.d=d; self.conv1=nn.Conv1d(h,h,3,dilation=d); self.conv2=nn.Conv1d(h,h,3,dilation=d); self.norm1=nn.LayerNorm(h); self.norm2=nn.LayerNorm(h); self.drop=nn.Dropout(.15)
 def forward(self,x):
  z=self.conv1(F.pad(x,(2*self.d,0))); z=self.drop(F.gelu(self.norm1(z.transpose(1,2)))).transpose(1,2)
  z=self.conv2(F.pad(z,(2*self.d,0))); z=self.drop(self.norm2(z.transpose(1,2))).transpose(1,2); return F.gelu(x+z)
class Net(nn.Module):
 def __init__(self,arch,feature,hidden=64):
  super().__init__(); self.arch=arch; self.proj=nn.Linear(DIMS[feature],hidden)
  if arch=='gru': self.seq=nn.GRU(hidden,hidden,num_layers=2,batch_first=True,dropout=.15)
  elif arch=='tcn': self.seq=nn.Sequential(*[CausalBlock(hidden,d) for d in (1,2,4,8,16)])
  else: raise ValueError(arch)
  self.head=nn.Linear(hidden,NCLASS)
 def forward(self,x):
  z=self.proj(x)
  z=self.seq(z)[0][:,-1] if self.arch=='gru' else self.seq(z.transpose(1,2))[:,:,-1]
  return self.head(z)

def augment(x):
 # Simulate contiguous missing observations, in feature space. Preserve labels and never alter test inputs.
 b,t,d=x.shape; device=x.device; active=torch.rand(b,device=device)<.35; start=torch.randint(0,t,(b,),device=device); length=torch.randint(2,16,(b,),device=device); time=torch.arange(t,device=device)[None,:]
 drop=active[:,None]&(time>=start[:,None])&(time<start[:,None]+length[:,None]); x=x.masked_fill(drop[:,:,None],0)
 if d==DIMS['motion']:
  after=active[:,None]&(time==start[:,None]+length[:,None]); x[:,:,65:]=x[:,:,65:].masked_fill(after[:,:,None],0)
 return x

def model_from_ckpt(path,device):
 c=torch.load(path,map_location=device,weights_only=True)
 if c['version']!=VERSION or c['classes']!=CLASSES or c['window']!=WINDOW: raise ValueError('Incompatible checkpoint')
 net=Net(c['config']['arch'],c['config']['feature'],c['hidden']).to(device); net.load_state_dict(c['model']); net.eval(); return net,c

@torch.inference_mode()
def predict(net,bank,batch=256):
 p=[]
 for x,_ in bank.batches(batch): p.append(net(x).float().softmax(-1).cpu().numpy())
 return np.concatenate(p)
