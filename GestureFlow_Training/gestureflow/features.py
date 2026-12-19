"""Canonical IPN Hand keypoint features, unchanged from V2."""
import numpy as np
CLASSES=['D0X','B0A','B0B']+[f'G{i:02d}' for i in range(1,12)]
NCLASS=len(CLASSES)
FPS=30
WINDOW=96
EVAL_STRIDE=3
HOLD=5
DIMS={'pose':65,'motion':132,'geometry':192}
CLICK_IDS=(3,4,10,11)
FAMILY_MAP=np.array([1 if i in (3,10) else 2 if i in (4,11) else 0 for i in range(NCLASS)])
FAMILY_NAMES=('NON_CLICK','LEFT_CLICK','RIGHT_CLICK')

def family_probs(q):
    q=np.asarray(q)
    if q.shape[-1]==3: return q
    if q.shape[-1]!=5: raise ValueError('Expected 3 or 5 click outputs')
    return np.stack([q[...,0],q[...,1]+q[...,3],q[...,2]+q[...,4]],axis=-1)

def geometry(pose):
 """30 dimensionless features from wrist-centred palm-normalized coordinates.
 10 flexion cosines, 10 inter-tip distances, 5 wrist-tip distances, 5 extension ratios.
 Input (...,63), output (...,30). No future frames.
 """
 p=np.asarray(pose,np.float32).reshape(-1,21,3); parts=[]
 for start in (1,5,9,13,17):
  for j in (start+1,start+2):
   a=p[:,j-1]-p[:,j]; b=p[:,j+1]-p[:,j]
   parts.append(np.clip(np.sum(a*b,axis=-1)/np.maximum(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1),1e-6),-1,1))
 tips=(4,8,12,16,20)
 for i in range(5):
  for j in range(i+1,5): parts.append(np.clip(np.linalg.norm(p[:,tips[i]]-p[:,tips[j]],axis=-1),0,8))
 for t in tips: parts.append(np.clip(np.linalg.norm(p[:,t],axis=-1),0,8))
 for start in (1,5,9,13,17):
  chain=p[:,start:start+4]; length=np.linalg.norm(np.diff(chain,axis=1),axis=-1).sum(1)
  parts.append(np.clip(np.linalg.norm(chain[:,-1]-chain[:,0],axis=-1)/np.maximum(length,1e-6),0,1))
 return np.stack(parts,axis=-1).astype(np.float32)

class Featurizer:
 """Same causal per-frame transform for offline and webcam. No future interpolation."""
 def __init__(self,mode): self.mode=mode; self.reset()
 def reset(self): self.last_pose=None; self.last_wrist=None; self.age=HOLD+1; self.prev_observed=False; self.prev_geometry=None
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
  motion=np.concatenate([base,delta,global_delta,np.array([motion_valid],np.float32)])
  if self.mode=='motion': return motion
  geo=geometry(pose)[0] if usable else np.zeros(30,np.float32)
  dg=np.clip(geo-self.prev_geometry,-3,3) if motion_valid and self.prev_geometry is not None else np.zeros(30,np.float32)
  self.prev_geometry=geo
  return np.concatenate([motion,geo,dg])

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
 motion=np.column_stack([base,d,g,valid]).astype(np.float32)
 if mode=='motion': return motion
 geo=geometry(held); geo[~usable]=0; dg=np.zeros_like(geo); dg[1:]=np.clip(geo[1:]-geo[:-1],-3,3); dg[~valid]=0
 return np.column_stack([motion,geo,dg]).astype(np.float32)

