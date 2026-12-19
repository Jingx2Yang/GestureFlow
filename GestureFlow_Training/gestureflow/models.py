"""Model definitions and verified checkpoint loading."""
import hashlib,json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from .features import CLASSES,NCLASS,WINDOW,DIMS,FAMILY_NAMES

def fingerprint(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
VERSION='gf_v2_v1'
class CausalBlock(nn.Module):
 def __init__(self,h,d):
  super().__init__(); self.d=d; self.conv1=nn.Conv1d(h,h,3,dilation=d); self.conv2=nn.Conv1d(h,h,3,dilation=d); self.norm1=nn.LayerNorm(h); self.norm2=nn.LayerNorm(h); self.drop=nn.Dropout(.15)
 def forward(self,x):
  z=self.conv1(F.pad(x,(2*self.d,0))); z=self.drop(F.gelu(self.norm1(z.transpose(1,2)))).transpose(1,2)
  z=self.conv2(F.pad(z,(2*self.d,0))); z=self.drop(self.norm2(z.transpose(1,2))).transpose(1,2); return F.gelu(x+z)
class Net(nn.Module):
 def __init__(self,arch,feature,hidden=64,aux=False):
  super().__init__(); self.arch=arch; self.proj=nn.Linear(DIMS[feature],hidden)
  if arch=='gru': self.seq=nn.GRU(hidden,hidden,num_layers=2,batch_first=True,dropout=.15)
  elif arch in ('tcn','multi'): self.seq=nn.Sequential(*[CausalBlock(hidden,d) for d in (1,2,4,8,16)])
  else: raise ValueError(arch)
  if arch=='multi': self.fuse=nn.Sequential(nn.Linear(3*hidden,hidden),nn.LayerNorm(hidden),nn.GELU(),nn.Dropout(.15))
  self.head=nn.Linear(hidden,NCLASS); self.aux_head=nn.Linear(hidden,7) if aux else None
 def encode(self,x):
  z=self.proj(x)
  if self.arch=='gru': return self.seq(z)[0][:,-1]
  z=z.transpose(1,2)
  if self.arch=='tcn': return self.seq(z)[:,:,-1]
  taps=[]
  for i,block in enumerate(self.seq):
   z=block(z)
   if i in (0,2,4): taps.append(z[:,:,-1])
  return self.fuse(torch.cat(taps,dim=1))
 def forward(self,x): return self.head(self.encode(x))
 def training_logits(self,x):
  z=self.encode(x); return self.head(z), self.aux_head(z) if self.aux_head is not None else None

def model_from_ckpt(path,device):
 c=torch.load(path,map_location=device,weights_only=True)
 if c['version']!=VERSION or c['classes']!=CLASSES or c['window']!=WINDOW: raise ValueError('Incompatible checkpoint')
 net=Net(c['config']['arch'],c['config']['feature'],c['hidden'],c['config'].get('aux',False)).to(device); net.load_state_dict(c['model']); net.eval(); return net,c

class ClickNet(nn.Module):
    def __init__(self,name="click_base",hidden=48,num_classes=5):
        super().__init__(); self.name=name
        if name not in ('click_base','click_local'): raise ValueError(name)
        self.proj=nn.Linear(DIMS['geometry'],hidden)
        self.seq=nn.Sequential(*[CausalBlock(hidden,d) for d in (1,2,4,8,16)])
        if name=='click_local':
            # Index/middle joint coordinates, flexion cosines and intertip distance,
            # plus validity. Additional lag changes
            # computed inside the causal window, same implementation for webcam.
            self.local_proj=nn.Linear(29*4+2,hidden)
            self.local_seq=nn.Sequential(*[CausalBlock(hidden,d) for d in (1,2,4)])
            self.fuse=nn.Sequential(nn.Linear(2*hidden,hidden),nn.LayerNorm(hidden),nn.GELU(),nn.Dropout(.15))
        self.head=nn.Linear(hidden,num_classes)
    def local(self,x):
        # 24 joint coordinates + 4 flexion cosines + index-middle tip distance
        # geometry indices: 132..141 flexion; 142..151 intertip distances.
        # index-middle is pair #4 (146), not thumb-index (#0).
        q=torch.cat([x[:,:,15:39],x[:,:,134:138],x[:,:,146:147]],-1)
        obs=x[:,:,63:64]; usable=x[:,:,64:65]
        ds=[]
        for lag in (1,3,9):
            z=F.pad(q[:,:-lag],(0,0,lag,0)); valid=obs*F.pad(obs[:,:-lag],(0,0,lag,0)); ds.append((q-z).clamp(-3,3)*valid)
        return torch.cat([q*usable,*ds,obs,usable],-1)
    def forward(self,x):
        z=self.seq(self.proj(x).transpose(1,2))[:,:,-1]
        if self.name=='click_local':
            l=self.local_seq(self.local_proj(self.local(x)).transpose(1,2))[:,:,-1]; z=self.fuse(torch.cat([z,l],-1))
        return self.head(z)


class ThreeClassNet(Net):
    """Same encoder as the original general model, three-way classification head."""
    def __init__(self,arch,feature,hidden):
        super().__init__(arch,feature,hidden,aux=False)
        self.head=nn.Linear(hidden,3)

    def initialize_encoder(self,base_model):
        # All encoder parameters must match; only old classifier / auxiliary head are excluded.
        state={k:v for k,v in base_model.state_dict().items()
               if not k.startswith(('head.','aux_head.'))}
        expected={k for k in self.state_dict() if not k.startswith('head.')}
        if set(state)!=expected:
            raise ValueError('Encoder keys do not match the pretrained backbone')
        missing,unexpected=self.load_state_dict(state,strict=False)
        if set(missing)!={'head.weight','head.bias'} or unexpected:
            raise ValueError('Unexpected transfer checkpoint mismatch')

OLD_NAMES=['NON_CLICK','G01','G02','G08','G09']
def load_click(path,device):
    c=torch.load(path,map_location=device,weights_only=True)
    if c['version']=='gf_transfer_click_v1':
        if c['window']!=WINDOW or c['classes']!=list(FAMILY_NAMES) or c['name']!='v2_three' or c['feature']!='geometry':
            raise ValueError('Incompatible transfer checkpoint')
        net=ThreeClassNet(c['arch'],c['feature'],c['hidden']).to(device)
        net.load_state_dict(c['model'])
        return net.eval(),c
    if c['version']=='gf_v3_click_v1' and c['classes']==OLD_NAMES:
        n=5
    elif c['version']=='gf_final_click_v1' and c['classes'] in (OLD_NAMES,list(FAMILY_NAMES)):
        n=len(c['classes'])
    else: raise ValueError('Incompatible click checkpoint')
    if c['window']!=WINDOW: raise ValueError('Incompatible window')
    net=ClickNet(c['name'],c['hidden'],n).to(device)
    net.load_state_dict(c['model'])
    return net.eval(),c

def load_pipeline(checkpoint,decoder,specialist,device):
    dc=read(decoder)
    if dc['base_sha256']!=fingerprint(checkpoint): raise ValueError('Base checkpoint hash mismatch')
    net,c=model_from_ckpt(checkpoint,device)
    if c['split_sha256']!=dc['split_sha256'] or c['config']['feature']!='geometry':
        raise ValueError('Base split/feature mismatch')
    click=None
    if dc['specialist'] is not None:
        if dc['specialist_sha256']!=fingerprint(specialist): raise ValueError('Click checkpoint hash mismatch')
        click,sc=load_click(specialist,device)
        if sc['name']!=dc['specialist'] or sc['split_sha256']!=dc['split_sha256']:
            raise ValueError('Click checkpoint metadata mismatch')
    return net,click,dc
