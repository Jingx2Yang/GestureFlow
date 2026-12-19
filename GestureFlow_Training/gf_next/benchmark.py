"""Single-window network latency; excludes hand detection and GUI."""
import argparse,time
from pathlib import Path
import numpy as np
import torch
from .core import *
def main():
 p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--device',default='cpu'); p.add_argument('--repeats',type=int,default=200); p.add_argument('--out',default='runs/gf_next/network_latency.json'); a=p.parse_args(); torch.set_num_threads(2); dev=torch.device(a.device); model,c=model_from_ckpt(a.checkpoint,dev); x=torch.zeros(1,WINDOW,DIMS[c['config']['feature']],device=dev)
 def sync():
  if dev.type=='cuda': torch.cuda.synchronize()
 with torch.inference_mode():
  for _ in range(30): model(x)
  sync(); times=[]
  for _ in range(a.repeats):
   sync(); t=time.perf_counter(); model(x); sync(); times.append((time.perf_counter()-t)*1000)
 result=dict(device=str(dev),device_name=torch.cuda.get_device_name(dev) if dev.type=='cuda' else 'CPU (2 PyTorch threads)',model=c['name'],parameters=c['parameters'],window=WINDOW,median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),mean_ms=float(np.mean(times)),repeats=a.repeats,note='Batch=1 network-only latency; excludes camera, MediaPipe, feature extraction and OS actions')
 write(a.out,result); print(result)
if __name__=='__main__':main()
