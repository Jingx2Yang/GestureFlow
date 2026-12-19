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

class ScrollRightGuard:
    """Suppress right-click candidates during whole-hand vertical scrolling.

    Compare palm translation to finger articulation in the palm-local basis.
    Only active after evidence of the two-finger pointer/scroll gesture.
    Hold the guard through the return stroke and stale right-click predictions.
    """
    WINDOW = 0.35
    CONTEXT = 0.65
    HOLD = 0.15
    STOP_WINDOW = 0.16
    PALM_STOP_THRESHOLD = 0.06
    FRESH_BOTH_TIP = 0.12
    FRESH_MAX_TIP = 0.20
    PALM_THRESHOLD = 0.12
    MIN_TRANSLATION = 0.007
    FINGER_THRESHOLD = 0.16
    MIN_VERTICAL_FRACTION = 0.65

    def __init__(self):
        self.reset()

    def reset(self):
        self.history = []
        self.last_two = -10000
        self.last_t = None
        self.one_count = 0
        self.until = -10000
        self.neutral = 0
        self.neutral_ready = False
        self.scroll_fingers = None
        self.blocked = False

    def step(self, p, q, t, points):
        fingers = local_fingers(points)
        if fingers is None:
            self.reset()
            return False
        if self.last_t is not None and t-self.last_t > int(.45*FPS):
            self.reset()
        self.last_t = t
        # A clear one-finger pose cannot be two-finger scrolling.
        self.one_count = self.one_count+1 if int(np.argmax(p)) == 1 and p[1] >= .65 else 0
        if self.one_count >= 2:
            self.reset()
            return False
        if p[2] >= .45:
            self.last_two = t
        xyz = np.asarray(points, dtype=float).copy()
        xyz[:, 1] *= .75
        palm = xyz[[0, 5, 9, 13, 17], :2].mean(axis=0)
        scale = float(np.linalg.norm(xyz[[5, 9, 13, 17]]-xyz[0], axis=1).mean())
        self.history.append((t, palm, fingers))
        self.history = [x for x in self.history if t-x[0] <= int(self.WINDOW*FPS)]
        translating = False
        if len(self.history) >= 2 and t-self.last_two <= int(self.CONTEXT*FPS):
            xy = np.stack([x[1] for x in self.history])
            span = np.ptp(xy, axis=0)
            # Translation is evaluated over the full short window, including
            # direction reversals. Finger movement must remain small.
            articulation = max(distance(fingers, x[2], 2) for x in self.history)
            translating = (span[1] >= max(self.MIN_TRANSLATION, self.PALM_THRESHOLD*scale)
                           and span[1] >= self.MIN_VERTICAL_FRACTION*span[0]
                           and articulation < self.FINGER_THRESHOLD)
        if translating:
            self.blocked = True
            self.until = t+int(self.HOLD*FPS)
            self.neutral = 0
            self.neutral_ready = False
            self.scroll_fingers = fingers.copy()
        elif self.blocked:
            # Count the neutral evidence immediately after translation,
            # rather than discarding it during the short hold.
            self.neutral = self.neutral+1 if q[2] < .35 else 0
            if self.neutral >= 2:
                self.neutral_ready = True

            # The neural classifier may keep reporting the previous click
            # family even after scrolling has stopped. Re-arm only on a
            # genuine fresh two-finger excursion, not on time alone.
            recent = [x for x in self.history if t-x[0] <= int(self.STOP_WINDOW*FPS)]
            still = False
            if len(recent) >= 2 and t-recent[0][0] >= int(.08*FPS):
                xy = np.stack([x[1] for x in recent])
                still = float(np.linalg.norm(np.ptp(xy, axis=0))) <= max(.004, self.PALM_STOP_THRESHOLD*scale)
            fresh_tap = False
            if still and self.scroll_fingers is not None:
                tip_delta = np.linalg.norm(fingers[:, -1]-self.scroll_fingers[:, -1], axis=1)
                fresh_tap = (q[2] >= .60
                             and tip_delta.min() >= self.FRESH_BOTH_TIP
                             and tip_delta.max() >= self.FRESH_MAX_TIP)
            if fresh_tap or (t >= self.until and self.neutral_ready):
                self.blocked = False
                self.neutral = 0
                self.neutral_ready = False
                self.scroll_fingers = None
        return self.blocked


class ClickDecoder:
    """Three-command causal click decoder with pose guard and motion rearming."""
    def __init__(self,base_config,config,threshold=.60,stable=2):
        self.base=Decoder(base_config)
        self.original=dict(config)
        self.threshold=float(threshold); self.stable=int(stable); self.guard=True
        self.motion=FreshMotion(); self.scroll_guard=ScrollRightGuard(); self.reset()
    def reset(self):
        self.base.reset(); self.pending=None; self.candidate=0; self.count=0
        self.latched=True; self.neutral=0; self.last_event=-100000
        self.pose=0; self.pose_count=0; self.last_pose=0; self.last_pose_t=-100000
        self.reason='WAIT_NEUTRAL'; self.cancelled=0
        self.motion.reset(); self.scroll_guard.reset(); self.assist_until=-10000; self.assist_pose=0; self.release_source='-'
    def _step(self,p,q,t,observed,coverage,block_right=False):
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
        if block_right and ((key==2 and self.pending is None) or (self.pending is not None and self.pending[0]==2)):
            if self.pending is not None and self.pending[0]==2:
                self.pending=None; self.cancelled+=1
            if self.candidate==2:
                self.candidate=0; self.count=0
            self.reason='SCROLL_RIGHT_GUARD'
            return state,None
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
            self.motion.reset(); self.scroll_guard.reset(); self.assist_pose=0
            return self._step(p,q,t,observed,coverage)
        block_right=self.scroll_guard.step(p,q,t,points)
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
        state,event=self._step(p,q,t,observed,coverage,block_right)
        if was_latched and not self.latched and self.release_source=='-':
            self.release_source='NON_CLICK'
        if event is not None:
            self.motion.reset(); self.assist_pose=0
        elif self.pending is None and self.latched and self.assist_pose:
            self.assist_pose=0
        return state,event
