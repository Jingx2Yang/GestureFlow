"""Runtime recognition: pointer states and one-shot click events."""
import numpy as np
from .features import FPS
DEFAULT_DECODER={'threshold':.65,'stable':2,'release':2,'cooldown_frames':12,'min_coverage':.35}
class LegacyDecoder:
 def __init__(self,config=None): self.cfg=dict(DEFAULT_DECODER,**(config or {})); self.reset()
 def reset(self): self.candidate=0; self.count=0; self.latch=None; self.release_count=0; self.last_event=-100000; self.state=0
 def step(self,p,frame,observed,coverage):
  k=int(np.argmax(p)); confident=p[k]>=self.cfg['threshold'] and observed and coverage>=self.cfg['min_coverage']; k=k if confident else 0
  if k==self.candidate: self.count+=1
  else: self.candidate=k; self.count=1
  # Never move or scroll when current hand is absent/uncertain.
  self.state=k if k in (1,2) and self.count>=self.cfg['stable'] else 0
  if self.latch is not None:
   self.release_count=self.release_count+1 if k!=self.latch else 0
   if self.release_count>=self.cfg['release']: self.latch=None; self.release_count=0
  event=None
  if k>=3 and self.count>=self.cfg['stable'] and self.latch is None and frame-self.last_event>=self.cfg['cooldown_frames']:
   event=k; self.latch=k; self.last_event=frame
  return self.state,event

CLICK_PAIRS=((3,10),(4,11))
class AdaptiveDecoder:
 """Causal click-family evidence accumulation, separate continuous-state gate.
 This does not count true finger taps; it postpones the single/double decision
 until evidence has accumulated. A click family is latched across label flips.
 """
 def __init__(self,config): self.cfg=dict(DEFAULT_DECODER,pointer_threshold=.65,click_threshold=.55,click_wait=9,**{k:v for k,v in config.items() if k not in ('pointer_threshold','click_threshold','click_wait')}); self.cfg.update(config); self.reset()
 def reset(self):
  self.candidate=0; self.count=0; self.latch=None; self.release_count=0; self.last_event=-100000; self.state=0; self.pending=None
 def step(self,p,frame,observed,coverage):
  cfg=self.cfg; good=bool(observed and coverage>=cfg['min_coverage']); k=int(np.argmax(p)); key=0
  if good:
   if k in (1,2) and p[k]>=cfg['pointer_threshold']: key=k
   elif k>=3 and k not in (3,4,10,11) and p[k]>=cfg['threshold']: key=k
   if k in (3,4,10,11):
    for j,(a,b) in enumerate(CLICK_PAIRS):
     if k in (a,b) and p[a]+p[b]>=cfg['click_threshold']: key=14+j
  if key==self.candidate: self.count+=1
  else: self.candidate=key; self.count=1
  if self.latch is not None:
   self.release_count=self.release_count+1 if key!=self.latch else 0
   if self.release_count>=cfg['release']: self.latch=None; self.release_count=0
  self.state=key if key in (1,2) and self.count>=cfg['stable'] else 0
  event=None
  if not good: self.pending=None
  if self.pending is not None:
   family,start,evidence=self.pending
   a,b=CLICK_PAIRS[family-14]
   if key==family: evidence+=p[[a,b]]
   # Competing click families or a distinct confident dynamic gesture cancel.
   if key not in (0,1,2,family): self.pending=None
   elif frame-start>=cfg['click_wait']:
    if good and self.latch is None and frame-self.last_event>=cfg['cooldown_frames']:
     event=(a,b)[int(evidence.argmax())]; self.latch=family; self.last_event=frame; self.release_count=0
    self.pending=None
   self.state=0
  elif good and self.latch is None and frame-self.last_event>=cfg['cooldown_frames']:
   if key>=14:
    a,b=CLICK_PAIRS[key-14]; self.pending=(key,frame,p[[a,b]].astype(float).copy()); self.state=0
   elif key>=3 and self.count>=cfg['stable']:
    event=key; self.latch=key; self.last_event=frame; self.release_count=0
  return self.state,event

def Decoder(config=None):
 return AdaptiveDecoder(config) if config and config.get('adaptive') else LegacyDecoder(config)

def local_fingers(points):
    """Palm-relative finger vectors, invariant to translation and in-plane rotation."""
    if points is None: return None
    p = np.asarray(points, dtype=float).copy()
    if p.shape != (21,3) or not np.isfinite(p).all(): return None
    p[:,1] *= .75
    mcp = p[[5,9,13,17]]
    scale = np.linalg.norm(mcp-p[0],axis=1).mean()
    if scale < .025: return None
    x = p[5]-p[17]; xn = np.linalg.norm(x)
    if xn < .015: return None
    x /= xn
    y = mcp.mean(axis=0)-p[0]; y -= np.dot(y,x)*x
    yn=np.linalg.norm(y)
    if yn < .015: return None
    y /= yn
    z = np.cross(x,y)
    basis=np.column_stack([x,y,z])
    return np.stack([(p[6:9]-p[5])@basis/scale,
                     (p[10:13]-p[9])@basis/scale])

def distance(a,b,pose):
    # Single-finger clicks need index motion; two-finger motion uses either.
    return float(np.linalg.norm((a-b)[:pose],axis=-1).max())

class FreshMotion:
    """Observe a settled pointing pose, then require a new finger excursion."""
    def __init__(self,threshold=.18):
        self.threshold=threshold
        self.reset()
    def reset(self):
        self.anchor=None; self.anchor_pose=0; self.anchor_t=-10000
        self.prev=None; self.prev_pose=0; self.stable_count=0
        self.delta=0.; self.status='WAIT_POINTER'
    def step(self,p,t,points):
        f=local_fingers(points)
        if f is None:
            self.reset(); self.status='NO_GEOMETRY'; return 0
        pk=int(np.argmax(p))
        pose=pk if pk in (1,2) and p[pk]>=.60 else 0
        if self.anchor is not None:
            if (pose and pose!=self.anchor_pose) or t-self.anchor_t>int(1.2*FPS):
                self.reset()
            else:
                self.delta=distance(f,self.anchor,self.anchor_pose)
                if self.delta>=self.threshold:
                    expected=self.anchor_pose
                    delta=self.delta
                    self.reset(); self.delta=delta; self.status='FRESH_MOTION'
                    return expected
                if pose==self.anchor_pose and self.delta<.075:
                    self.anchor_t=t
                    self.anchor=.95*self.anchor+.05*f
                self.status='READY'
                return 0
        if not pose:
            self.prev=None; self.prev_pose=0; self.stable_count=0
            self.status='WAIT_POINTER'; return 0
        stable=(self.prev is not None and self.prev_pose==pose
                and distance(f,self.prev,pose)<.075)
        self.stable_count=self.stable_count+1 if stable else 1
        self.prev=f; self.prev_pose=pose
        self.status='SETTLING'
        if self.stable_count>=3:
            self.anchor=f.copy(); self.anchor_pose=pose; self.anchor_t=t
            self.status='READY'
        return 0

class ClickDecoder:
    """Three-command causal click decoder with pose guard and motion rearming."""
    def __init__(self,base_config,config,threshold=.60,stable=2):
        self.base=Decoder(base_config)
        self.original=dict(config)
        self.threshold=float(threshold); self.stable=int(stable); self.guard=True
        self.motion=FreshMotion(); self.reset()
    def reset(self):
        self.base.reset(); self.pending=None; self.candidate=0; self.count=0
        self.latched=True; self.neutral=0; self.last_event=-100000
        self.pose=0; self.pose_count=0; self.last_pose=0; self.last_pose_t=-100000
        self.reason='WAIT_NEUTRAL'; self.cancelled=0
        self.motion.reset(); self.assist_until=-10000; self.assist_pose=0; self.release_source='-'
    def _step(self,p,q,t,observed,coverage):
        state,_=self.base.step(p,t,observed,coverage)
        good=bool(observed and coverage>=self.original['min_coverage'])
        if not good:
            if self.pending is not None: self.cancelled+=1
            self.pending=None; self.candidate=0; self.count=0; self.neutral=0; self.latched=True
            self.pose=0; self.pose_count=0; self.last_pose=0; self.last_pose_t=-100000
            self.reason='NO_HAND_OR_COVERAGE'; return 0,None
        # Only confident V2 pointer evidence is used; no invented landmark thresholds.
        pk=int(np.argmax(p)); pose=pk if pk in (1,2) and p[pk]>=.60 else 0
        if pose==self.pose: self.pose_count+=1
        else: self.pose=pose; self.pose_count=1
        confirmed=pose if pose and self.pose_count>=2 else 0
        prior=self.last_pose if t-self.last_pose_t<=int(.8*FPS) else 0
        if confirmed: self.last_pose=confirmed; self.last_pose_t=t
        k=int(np.argmax(q)); key=k if k and q[k]>=self.threshold else 0
        if key==self.candidate: self.count+=1
        else: self.candidate=key; self.count=1
        # Re-arm only after convincing non-click predictions, never on G01/G08 flips.
        if self.latched and self.pending is None:
            self.neutral=self.neutral+1 if q[0]>=.65 else 0
            if self.neutral>=3 and t-self.last_event>=self.original['cooldown']:
                self.latched=False; self.neutral=0
            else:
                self.reason='WAIT_RELEASE'; return state,None
        if self.pending is not None:
            click,start,expected=self.pending
            # Opposite confirmed pointing pose means probable mode transition.
            if confirmed and confirmed!=expected:
                self.pending=None; self.latched=True; self.neutral=0; self.cancelled+=1
                self.reason='CANCEL_POSE_SWITCH'; return state,None
            # Soft guard: wait briefly for the original pointing pose to return;
            # at timeout allow the model's event if no contradiction was seen.
            age=t-start
            if (age>=int(.35*FPS) and confirmed==expected) or age>=int(.7*FPS):
                self.pending=None; self.latched=True; self.neutral=0; self.last_event=t
                self.reason='EVENT_POSE_RETURN' if confirmed==expected else 'EVENT_NO_CONTRADICTION'
                return 0,(0,3,4)[click]
            self.reason='PENDING_POSE_CHECK'; return 0,None
        if not key:
            self.reason='NON_CLICK' if k==0 else 'BELOW_THRESHOLD'; return state,None
        if self.count<self.stable:
            self.reason='WAIT_STABLE'; return state,None
        if t-self.last_event<self.original['cooldown']:
            self.reason='COOLDOWN'; return state,None
        event=(0,3,4)[key]
        expected=key
        if self.guard:
            if (prior and prior!=expected) or (confirmed and confirmed!=expected):
                self.latched=True; self.neutral=0; self.cancelled+=1
                self.reason='CANCEL_PRIOR_POSE'; return state,None
            self.pending=(key,t,expected); self.reason='PENDING_POSE_CHECK'; return 0,None
        self.latched=True; self.neutral=0; self.last_event=t; self.reason='EVENT_DIRECT'; return 0,event

    def step(self,p,q,t,observed,coverage,points=None):
        self.release_source='-'
        good=bool(observed and coverage>=self.original['min_coverage'])
        if not good:
            self.motion.reset(); self.assist_pose=0
            return self._step(p,q,t,observed,coverage)
        if self.assist_pose and t>self.assist_until and self.pending is None:
            self.assist_pose=0; self.latched=True; self.neutral=0
            self.candidate=0; self.count=0
        if self.latched and self.pending is None and t-self.last_event>=max(self.original['cooldown'],int(.60*FPS)):
            pose=self.motion.step(p,t,points)
            if pose:
                self.latched=False; self.neutral=0; self.candidate=0; self.count=0
                self.assist_pose=pose; self.assist_until=t+int(1.0*FPS)
                self.last_pose=pose; self.last_pose_t=t
                self.release_source='FRESH_MOTION'
        elif self.pending is not None or not self.latched:
            self.motion.reset()
        was_latched=self.latched
        state,event=self._step(p,q,t,observed,coverage)
        if was_latched and not self.latched and self.release_source=='-':
            self.release_source='NON_CLICK'
        if event is not None:
            self.motion.reset(); self.assist_pose=0
        elif self.pending is None and self.latched and self.assist_pose:
            self.assist_pose=0
        return state,event
