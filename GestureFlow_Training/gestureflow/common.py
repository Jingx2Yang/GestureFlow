"""IPN Hand ORIGINAL dataset mapping. Never use HandS names in this repository."""
from pathlib import Path
import json, re
import numpy as np

CLASSES = ['D0X', 'B0A', 'B0B'] + [f'G{i:02d}' for i in range(1,12)]
CLASS_TO_ID = {name:i for i,name in enumerate(CLASSES)}
GESTURE_NAMES = {
    'D0X':'Non gesture', 'B0A':'One-finger pointer', 'B0B':'Two-finger pointer',
    'G01':'One-finger click', 'G02':'Two-finger click', 'G03':'Throw up',
    'G04':'Throw down', 'G05':'Throw left', 'G06':'Throw right',
    'G07':'Open twice', 'G08':'One-finger double-click',
    'G09':'Two-finger double-click','G10':'Zoom in','G11':'Zoom out'}

def video_key(name):
    """Filename-like id, removing suffix/extension; preserve # and hyphen."""
    name = str(name).replace('\\','/').split('/')[-1]
    return re.sub(r'\.(mp4|avi|mov|mkv|jpg|png|tgz|txt)$','',name, flags=re.I).strip()

def read_json(path):
    with open(path,'r',encoding='utf-8-sig') as f: return json.load(f)

def write_json(path, data):
    path = Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with open(path,'w',encoding='utf-8') as f: json.dump(data,f,ensure_ascii=False,indent=2)

def landmark_features(raw, mask, mode='relative_motion'):
    """Convert (T,21,3) to features; shared by offline train and online demo.

    Missing detections are zero-filled in normalized pose; mask channel signals missing.
    Avoid backward filling across separate clips, so no future information is leaked.
    """
    p=np.nan_to_num(np.asarray(raw,dtype=np.float32),nan=0.0,posinf=0.0,neginf=0.0)
    mask=np.asarray(mask,dtype=np.float32).reshape(-1)
    center=p[:,0:1,:2].copy()
    xy=p[:,:,:2]-center
    # palm width is an adaptive scale; keep image-space wrist trajectory separately
    scale=np.linalg.norm(p[:,5,:2]-p[:,17,:2],axis=1,keepdims=True)
    scale=np.maximum(scale,0.05).reshape(-1,1,1)
    local=np.clip(xy/scale,-5,5)
    local[mask<0.5]=0
    if mode=='raw':
        return np.concatenate([p[:,:,:2].reshape(len(p),42),mask[:,None]],axis=1).astype(np.float32)
    if mode=='relative':
        return np.concatenate([local.reshape(len(p),42),mask[:,None]],axis=1).astype(np.float32)
    # preserve global movement for throwing, zooming, two-finger scroll
    trajectory=np.zeros((len(p),2),dtype=np.float32)
    trajectory[1:]=center[1:,0,:]-center[:-1,0,:]
    trajectory[1:]*=(mask[1:]*mask[:-1])[:,None]
    # local frame-wise velocity for finger motion
    speed=np.zeros_like(local)
    speed[1:]=local[1:]-local[:-1]
    speed[1:]*=(mask[1:]*mask[:-1])[:,None,None]
    return np.concatenate([local.reshape(len(p),42),speed.reshape(len(p),42),
                           trajectory,mask[:,None]],axis=1).astype(np.float32)
