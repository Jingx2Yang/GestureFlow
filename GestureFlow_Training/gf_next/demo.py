"""Webcam demo, preview-only by default. Windows mouse actions require explicit arming."""
import argparse,time,collections,json,csv
from pathlib import Path
import numpy as np
import torch
from .core import *
from .metrics import Decoder

NAMES=['Background','Move pointer','Scroll','Left click','Right click','Page up','Page down','Previous','Next','Pause / resume','Double click','Screenshot','Zoom in','Zoom out']
EDGES=[(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(0,17),(17,18),(18,19),(19,20)]
class Mouse:
 def __init__(self,enable,screenshot):
  self.allowed=enable; self.armed=False; self.paused=False; self.last=None; self.scroll_y=None; self.residual=0.; self.screenshot=screenshot; self.pg=None
  if enable:
   import pyautogui as pg
   pg.FAILSAFE=True; pg.PAUSE=.005; self.pg=pg
 def reset_motion(self): self.last=None; self.scroll_y=None; self.residual=0.
 def toggle(self):
  if self.allowed: self.armed=not self.armed; self.paused=False; self.reset_motion()
 def act(self,state,event,points,observed):
  if event==9 and self.armed: self.paused=not self.paused; self.reset_motion(); return
  if not (self.armed and not self.paused and observed): self.reset_motion(); return
  pg=self.pg
  if event is not None:
   if event==3: pg.click()
   elif event==4: pg.click(button='right')
   elif event==5: pg.press('pageup')
   elif event==6: pg.press('pagedown')
   elif event==7: pg.press('left')
   elif event==8: pg.press('right')
   elif event==10: pg.doubleClick(interval=.1)
   elif event==11 and self.screenshot:
    p=Path('runs/screenshots'); p.mkdir(parents=True,exist_ok=True); pg.screenshot().save(p/f'{time.time_ns()}.png')
   elif event==12: pg.hotkey('ctrl','=')
   elif event==13: pg.hotkey('ctrl','-')
  if state==1:
   w,h=pg.size(); x,y=points[8,:2]; target=np.array([np.clip((1-x-.15)/.7,0,1)*(w-21)+10,np.clip((y-.15)/.7,0,1)*(h-21)+10]); self.last=target if self.last is None else .7*self.last+.3*target; pg.moveTo(*self.last); self.scroll_y=None; self.residual=0.
  elif state==2:
   y=float(points[[8,12],1].mean()); self.last=None
   if self.scroll_y is not None:
    self.residual+=np.clip((self.scroll_y-y)*70,-3,3); steps=int(self.residual); self.residual-=steps
    if steps: pg.scroll(steps)
   self.scroll_y=y
  else: self.reset_motion()

def main():
 p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--decoder',required=True); p.add_argument('--model',default='assets/hand_landmarker.task'); p.add_argument('--camera',type=int,default=0); p.add_argument('--enable-actions',action='store_true'); p.add_argument('--enable-screenshot',action='store_true'); p.add_argument('--log',default='runs/demo_events.csv'); a=p.parse_args()
 import cv2,mediapipe as mp
 from mediapipe.tasks import python as mp_python
 from mediapipe.tasks.python import vision
 torch.set_num_threads(2); device=torch.device('cpu'); net,ck=model_from_ckpt(a.checkpoint,device); dc=read(a.decoder)
 if dc['checkpoint_sha256']!=fingerprint(a.checkpoint): raise ValueError('Decoder belongs to a different checkpoint')
 decoder=Decoder(dc['config']); mode=ck['config']['feature']; feat=Featurizer(mode); ring=collections.deque([np.zeros(DIMS[mode],np.float32)]*WINDOW,maxlen=WINDOW); masks=collections.deque([False]*WINDOW,maxlen=WINDOW); mouse=Mouse(a.enable_actions,a.enable_screenshot)
 cap=cv2.VideoCapture(a.camera); cap.set(cv2.CAP_PROP_FPS,30); cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
 if not cap.isOpened(): raise RuntimeError('Cannot open webcam')
 opts=vision.HandLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=a.model),running_mode=vision.RunningMode.VIDEO,num_hands=1,min_hand_detection_confidence=.45,min_hand_presence_confidence=.45,min_tracking_confidence=.45)
 start=time.monotonic(); last_ts=-1; tick=-1; prev=np.full((21,3),np.nan,np.float32); prev_obs=False; last_prob=np.zeros(NCLASS); last_prob[0]=1; state=0; text_event='-'; latency=0.; capture_count=0; last_grid=-1; model_times=[]; pipeline_times=[]
 log=Path(a.log); log.parent.mkdir(parents=True,exist_ok=True)
 print('Preview mode. Press E to arm/disarm only with --enable-actions. ESC/Q exits. PyAutoGUI corner fail-safe enabled.')
 try:
  with vision.HandLandmarker.create_from_options(opts) as detector,log.open('w',newline='',encoding='utf-8-sig') as lf:
   writer=csv.writer(lf); writer.writerow(['elapsed_sec','event','armed','paused','confidence','inference_ms'])
   while True:
    ok,frame=cap.read()
    if not ok: break
    now=time.monotonic(); pipeline_start=time.perf_counter(); target=int((now-start)*FPS)
    if target<=tick: continue
    capture_count+=1; ts=max(last_ts+1,int((now-start)*1000)); last_ts=ts; im=cv2.resize(frame,(320,240)); rgb=np.ascontiguousarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)); res=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),ts)
    observed=bool(res.hand_landmarks); points=np.array([[p.x,p.y,p.z] for p in res.hand_landmarks[0]],np.float32) if observed else np.full((21,3),np.nan,np.float32)
    # Resample to nominal 30 Hz using only past observations. Gaps >2 ticks are missing.
    if target-tick>WINDOW:
     feat.reset(); decoder.reset(); ring=collections.deque([np.zeros(DIMS[mode],np.float32)]*WINDOW,maxlen=WINDOW); masks=collections.deque([False]*WINDOW,maxlen=WINDOW); tick=target-WINDOW; mouse.reset_motion()
    for j in range(tick+1,target):
     m=prev_obs and j-tick<=2; ring.append(feat.step(prev,m)); masks.append(m)
     # Do not synthesize an action at a skipped prediction tick.
     if j%EVAL_STRIDE==0 and j<target-target%EVAL_STRIDE: decoder.step(np.eye(NCLASS)[0],j,False,0.)
    ring.append(feat.step(points,observed)); masks.append(observed); tick=target; prev=points; prev_obs=observed
    # At most one real prediction/action per capture; run when crossing evaluation grid.
    if target-target%EVAL_STRIDE>last_grid:
     last_grid=target-target%EVAL_STRIDE; t=time.perf_counter()
     with torch.inference_mode(): last_prob=net(torch.from_numpy(np.stack(ring)[None])).softmax(-1)[0].numpy()
     latency=(time.perf_counter()-t)*1000; model_times.append(latency); state,event=decoder.step(last_prob,tick,observed,sum(masks)/WINDOW)
     if event is not None:
      text_event=CLASSES[event]+' '+NAMES[event]; writer.writerow([round(now-start,3),CLASSES[event],mouse.armed,mouse.paused,round(float(last_prob[event]),4),round(latency,2)]); lf.flush()
     mouse.act(state,event,points,observed)
    elif not observed: mouse.reset_motion()
    pipeline_times.append((time.perf_counter()-pipeline_start)*1000); show=cv2.flip(frame,1); h,w=show.shape[:2]
    if observed:
     coords=[(int((1-p[0])*w),int(p[1]*h)) for p in points]
     for i,j in EDGES: cv2.line(show,coords[i],coords[j],(0,220,0),2)
     for pt in coords: cv2.circle(show,pt,3,(0,180,255),-1)
    k=int(last_prob.argmax()); lines=[f'{CLASSES[k]} {NAMES[k]} {last_prob[k]:.2f}',f'State: {CLASSES[state]} | Last event: {text_event}',f'{"ARMED" if mouse.armed else "PREVIEW"} {"PAUSED" if mouse.paused else ""} | model {latency:.1f} ms | capture {capture_count/max(now-start,.01):.1f} FPS','E: arm/disarm   Q/ESC: quit']
    for i,line in enumerate(lines): cv2.putText(show,line,(10,25+i*24),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,255),2)
    cv2.imshow('GestureFlow',show); key=cv2.waitKey(1)&255
    if key in (27,ord('q')): break
    if key==ord('e'): mouse.toggle(); decoder.reset(); state=0
 finally:
  cap.release(); cv2.destroyAllWindows()
  def stat(v): return {'median_ms':float(np.median(v)),'p95_ms':float(np.percentile(v,95))} if v else None
  write(log.with_suffix('.summary.json'),{'processed_captures':capture_count,'elapsed_sec':time.monotonic()-start,'capture_processing_fps':capture_count/max(time.monotonic()-start,.001),'model_latency':stat(model_times),'post_capture_pipeline_latency':stat(pipeline_times),'note':'Pipeline excludes camera acquisition wait and drawing; no physical end-to-end latency claim.'})
if __name__=='__main__': main()
