"""Windows webcam frontend. Debugging stays in logs, not the default UI."""
import argparse,collections,csv,time
from pathlib import Path
import json
import numpy as np
from .features import CLASSES,FPS,WINDOW,EVAL_STRIDE,DIMS,Featurizer,family_probs
from .decoder import local_fingers
from .engine import GestureEngine
from .control import Mouse

NAMES={0:'Ready',1:'Move pointer',2:'Scroll',3:'Left click',4:'Right click',9:'Screenshot',12:'Zoom in',13:'Zoom out'}
EDGES=[(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(0,17),(17,18),(18,19),(19,20)]
STATUS={'MOVE':'Move pointer','SCROLL_UP':'Scroll up','SCROLL_DOWN':'Scroll down',
 'SCROLL_RETURN':'Return stroke','CLICK_HOLD':'Click stabilization','FIST_HOLD':'Hold fist to reverse',
 'FIST_LATCHED':'Release fist','DIRECTION_SWITCHED':'Direction reversed','FIST_RELEASE':'Release fist',
 'FIST_CANDIDATE_DEFER':'Gesture in progress','EXTRA_HOLD':'Gesture in progress',
 'SCREENSHOT_SAVED':'Screenshot saved','SCREENSHOT_ERROR':'Screenshot failed',
 'NO_HAND':'Show your hand','SCROLL_FINGERS_APART':'Keep two fingers together','IDLE':'Ready'}

def render(cv2,frame,points,observed,mouse,engine,state,last,fps,debug,p,q,coverage,latency):
    show=cv2.flip(frame,1); h,w=show.shape[:2]
    if w<640: show=cv2.resize(show,(640,int(h*640/w))); h,w=show.shape[:2]
    if observed:
        coords=[(int((1-x)*w),int(y*h)) for x,y,z in points]
        for i,j in EDGES: cv2.line(show,coords[i],coords[j],(80,210,180),2,cv2.LINE_AA)
        for pt in coords: cv2.circle(show,pt,3,(110,235,230),-1,cv2.LINE_AA)
    # Fixed information hierarchy: active state, action, direction, last execution, controls.
    header=np.full((58,w,3),(34,28,24),np.uint8)
    panel=np.full((198 if not debug else 312,w,3),(34,28,24),np.uint8)
    font=cv2.FONT_HERSHEY_SIMPLEX
    def txt(im,s,x,y,size=.58,color=(223,228,233),th=1):
        cv2.putText(im,str(s),(x,y),font,size,color,th,cv2.LINE_AA)
    green=(120,229,172); muted=(158,161,167); amber=(97,202,245)
    txt(header,'GestureFlow',16,36,.93,(245,246,248),2)
    tag='ACTIVE' if mouse.armed else 'PREVIEW'
    txt(header,tag,w-202,34,.65,green if mouse.armed else amber,2)
    txt(header,f'{fps:.0f} FPS',w-85,34,.48,muted)
    d=engine.direction
    active=('Scroll UP  /  Zoom IN' if d.direction==1 else 'Scroll DOWN  /  Zoom OUT')
    action=STATUS.get(mouse.status,NAMES.get(state,'Ready'))
    if not observed: action='Show your hand'
    elif d.status=='FIST_HOLD': action=f'Hold fist to reverse  {d.progress:.0%}'
    elif d.status=='FIST_LATCHED': action='Direction reversed - release fist'
    elif mouse.status in ('PREVIEW','SHOT_PREVIEW'): action=NAMES.get(state,'Ready')
    txt(panel,'CURRENT',16,23,.45,muted); txt(panel,action,16,50,.78,(245,246,248),2)
    txt(panel,'DIRECTION',16,79,.45,muted); txt(panel,active,16,103,.66,green)
    txt(panel,'LAST ACTION',16,130,.45,muted); txt(panel,last,16,154,.61,(235,237,240))
    cv2.line(panel,(16,166),(w-16,166),(63,60,57),1)
    txt(panel,'E Start/Pause    Q Quit    D Details    5/6/7 Scroll speed',16,187,.49,muted)
    if debug:
        txt(panel,f'V2 {CLASSES[int(p.argmax())]} {p.max():.2f} | Click L {q[1]:.2f} R {q[2]:.2f} | coverage {coverage:.2f}',16,215,.48,muted)
        txt(panel,f'{engine.click.reason} | {engine.arbiter.mode} | {engine.zoom.status}',16,239,.48,muted)
        txt(panel,f'G07 {p[9]:.2f} | {engine.shot.status} | speed {mouse.scroll_gain:g}',16,263,.48,muted)
        txt(panel,f'Inference {latency:.1f} ms | R Reset',16,287,.48,muted)
    return np.vstack([header,show,panel])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',default='deploy/best.pt'); p.add_argument('--decoder',default='deploy/decoder.json')
    p.add_argument('--specialist',default='deploy/click.pt'); p.add_argument('--model',default='assets/hand_landmarker.task')
    p.add_argument('--camera',type=int,default=0); p.add_argument('--enable-actions',action='store_true')
    p.add_argument('--scroll-gain',type=float,default=10000.); p.add_argument('--pointer-range',type=float,default=.50)
    p.add_argument('--pointer-alpha',type=float,default=.45); p.add_argument('--motion-threshold',type=float,default=.20)
    p.add_argument('--freeze-time',type=float,default=.25); p.add_argument('--scroll-gap',type=float,default=.65)
    p.add_argument('--scroll-deadzone',type=float,default=.0025); p.add_argument('--fist-hold',type=float,default=1.2)
    p.add_argument('--shot-window',type=float,default=3.); p.add_argument('--shot-confidence',type=float,default=.50)
    p.add_argument('--zoom-confidence',type=float,default=.50); p.add_argument('--screenshot-dir',default='screenshots')
    p.add_argument('--log',default=None); p.add_argument('--debug',action='store_true')
    args=p.parse_args()
    import torch,cv2,mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    from .models import load_pipeline
    torch.set_num_threads(2)
    net,click,dc=load_pipeline(args.checkpoint,args.decoder,args.specialist,torch.device('cpu'))
    engine=GestureEngine(dc['base_config'],dc['config'],args.fist_hold,args.shot_window,
                         zoom_confidence=args.zoom_confidence,shot_confidence=args.shot_confidence)
    mouse=Mouse(args.enable_actions,args.scroll_gain,pointer_range=args.pointer_range,pointer_alpha=args.pointer_alpha,
                motion_threshold=args.motion_threshold,freeze_time=args.freeze_time,scroll_gap=args.scroll_gap,
                scroll_deadzone=args.scroll_deadzone,screenshot_dir=args.screenshot_dir)
    feat=Featurizer('geometry'); ring=collections.deque([np.zeros(DIMS['geometry'],np.float32)]*WINDOW,maxlen=WINDOW)
    masks=collections.deque([False]*WINDOW,maxlen=WINDOW)
    cap=cv2.VideoCapture(args.camera); cap.set(cv2.CAP_PROP_FPS,30); cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    if not cap.isOpened(): raise RuntimeError('Cannot open camera')
    opts=vision.HandLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=args.model),running_mode=vision.RunningMode.VIDEO,num_hands=1,min_hand_detection_confidence=.45,min_hand_presence_confidence=.45,min_tracking_confidence=.45)
    log=Path(args.log or ('runs/gestureflow_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(time.time_ns()%1000000)+'.csv'))
    log.parent.mkdir(parents=True,exist_ok=True)
    start=time.monotonic(); last_ts=-1; tick=-1; last_grid=-1; prev=np.full((21,3),np.nan,np.float32); prev_obs=False
    probs=np.eye(14)[0]; q=np.eye(3)[0]; state=0; last='None'; latency=0.; count=0; debug=args.debug
    accepted=collections.Counter(); sent=collections.Counter(); model_times=[]; pipeline_times=[]; switches=0
    print('Selected:',dc['best'],'| E starts/pauses, D details, Q quits | Log:',log,flush=True)
    try:
        cv2.namedWindow('GestureFlow',cv2.WINDOW_NORMAL); cv2.resizeWindow('GestureFlow',660,760)
        with vision.HandLandmarker.create_from_options(opts) as detector,log.open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.writer(f)
            writer.writerow(['elapsed_sec','frame','prediction','confidence','p_nonclick','p_left','p_right','state','event','action_sent','armed','observed','coverage','inference_ms','click_reason','arbitration','direction','direction_status','zoom_status','shot_status','mouse_status','screenshot_file'])
            while True:
                ok,frame=cap.read()
                if not ok: break
                now=time.monotonic(); t0=time.perf_counter(); target=int((now-start)*FPS)
                if target<=tick: continue
                count+=1; ts=max(last_ts+1,int((now-start)*1000)); last_ts=ts
                rgb=np.ascontiguousarray(cv2.cvtColor(cv2.resize(frame,(320,240)),cv2.COLOR_BGR2RGB))
                res=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),ts)
                observed=bool(res.hand_landmarks)
                points=np.array([[lm.x,lm.y,lm.z] for lm in res.hand_landmarks[0]],np.float32) if observed else np.full((21,3),np.nan,np.float32)
                if target-tick>WINDOW:
                    feat.reset(); engine.reset(); mouse.reset_motion()
                    ring=collections.deque([np.zeros(DIMS['geometry'],np.float32)]*WINDOW,maxlen=WINDOW)
                    masks=collections.deque([False]*WINDOW,maxlen=WINDOW); tick=target-WINDOW
                for j in range(tick+1,target):
                    m=prev_obs and j-tick<=2; ring.append(feat.step(prev,m)); masks.append(m)
                    if j%EVAL_STRIDE==0 and j<target-target%EVAL_STRIDE: engine.skipped(j)
                ring.append(feat.step(points,observed)); masks.append(observed); tick=target; prev=points; prev_obs=observed
                coverage=sum(masks)/WINDOW
                if target-target%EVAL_STRIDE>last_grid:
                    last_grid=target-target%EVAL_STRIDE; t=time.perf_counter()
                    with torch.inference_mode():
                        x=torch.from_numpy(np.stack(ring)[None]); probs=net(x).softmax(-1)[0].numpy()
                        raw=click(x).softmax(-1)[0].numpy() if click is not None else np.array([probs[[0,1,2,5,6,7,8,9,12,13]].sum(),*probs[[3,4,10,11]]])
                    q=family_probs(raw); latency=(time.perf_counter()-t)*1000; model_times.append(latency)
                    state,event,g,block,changed=engine.step(probs,q,tick,observed,coverage,points,now)
                    if changed: switches+=1; last='Direction reversed'
                    if block: mouse.block(block); done=False
                    else: done=mouse.act(state,event,points,observed,q,engine.click.pending is not None,engine.click.reason,local_fingers(points),now,engine.direction.direction,g,engine.zoom.block_mouse)
                    if event is not None:
                        accepted[NAMES[event]]+=1
                        if done: sent[NAMES[event]]+=1
                        last=NAMES[event]+(' - done' if done else ' - preview' if not mouse.armed else ' - not sent')
                        if done and event==9: last='Screenshot saved'
                        f.flush()
                    writer.writerow([round(now-start,3),tick,CLASSES[int(probs.argmax())],round(float(probs.max()),4),*map(float,q),state,NAMES.get(event,''),done,mouse.armed,observed,coverage,round(latency,2),engine.click.reason,engine.arbiter.mode,engine.direction.direction,engine.direction.status,engine.zoom.status,engine.shot.status,mouse.status,mouse.last_screenshot if done and event==9 else ''])
                elif not observed: mouse.reset_motion()
                pipeline_times.append((time.perf_counter()-t0)*1000)
                image=render(cv2,frame,points,observed,mouse,engine,state,last,count/max(now-start,.01),debug,probs,q,coverage,latency)
                cv2.imshow('GestureFlow',image); key=cv2.waitKey(1)&255
                if key in (27,ord('q'),ord('Q')): break
                if key in (ord('e'),ord('E')):
                    mouse.toggle(); engine.reset(); last='Control enabled' if mouse.armed else 'Preview only'
                if key in (ord('d'),ord('D')): debug=not debug
                if key in (ord('r'),ord('R')): engine.reset(); mouse.reset_motion(); last='Reset'
                if key in (ord('5'),ord('6'),ord('7')):
                    mouse.set_scroll_gain({ord('5'):500.,ord('6'):1000.,ord('7'):2000.}[key]); last=f'Scroll speed: {mouse.scroll_gain:g}'
    finally:
        cap.release(); cv2.destroyAllWindows()
        def stat(xs): return dict(median_ms=float(np.median(xs)),p95_ms=float(np.percentile(xs,95))) if xs else None
        summary=dict(elapsed_sec=time.monotonic()-start,processed_captures=count,capture_processing_fps=count/max(time.monotonic()-start,.001),
                     model_latency=stat(model_times),post_capture_pipeline_latency=stat(pipeline_times),accepted_events=accepted,sent_events=sent,
                     direction_switches=switches,control_settings=vars(args),note='Counts are not accuracy. Latency excludes camera acquisition wait and drawing.')
        log.with_suffix('.summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
if __name__=='__main__': main()
