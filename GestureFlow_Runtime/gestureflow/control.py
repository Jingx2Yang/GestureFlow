"""Geometry, direction arbitration and mouse / screenshot actions."""
import time
from collections import deque
from pathlib import Path
from datetime import datetime
from uuid import uuid4
import numpy as np
EXTRA_IDS=(12,13)
CLICK_IDS=SINGLE_ACTION_IDS=(3,4)
SCREENSHOT_ID=9

def geometry(points):
    p = np.asarray(points, dtype=float).copy()
    if p.shape != (21, 3) or not np.isfinite(p).all():
        return None
    # Camera input is 320x240; correct y relative to image width.
    p[:, 1] *= .75
    scale = float(np.linalg.norm(p[[5, 9, 13, 17]] - p[0], axis=1).mean())
    if scale < .02:
        return None
    palm = p[[0, 5, 9, 13, 17]].mean(axis=0)
    bends, extended = [], []
    for m, j, d, tip in ((5,6,7,8),(9,10,11,12),(13,14,15,16),(17,18,19,20)):
        a, b = p[m]-p[j], p[d]-p[j]
        norm = np.linalg.norm(a)*np.linalg.norm(b)
        if norm < 1e-10:
            return None
        angle = float(np.degrees(np.arccos(np.clip(np.dot(a,b)/norm,-1,1))))
        reach = float(np.linalg.norm(p[tip]-p[m])/scale)
        # Four curled digits, with compact tips; thumb is deliberately unrestricted.
        bends.append(angle < 145 and reach < .85)
        extended.append(angle > 150 and reach > .65)
    return {'palm':palm, 'scale':scale, 'fist':all(bends),
            'extended':tuple(extended),
            'index_middle':float(np.linalg.norm(p[8]-p[12])/scale),
            'thumb_index':float(np.linalg.norm(p[4]-p[8])/scale),
            'thumb_gap':float(np.linalg.norm(p[4]-(p[8]+p[12])*.5)/scale)}


class DirectionLock:
    def __init__(self, hold=.5, release=.22, direction=1):
        self.hold=float(hold); self.release=float(release); self.direction=direction
        self.reset_pose()

    def reset_pose(self):
        self.start=None; self.release_start=None; self.last=None
        self.latched=False; self.status='READY'; self.progress=0.
        self.anchor=None

    def step(self, g, now):
        """Return (block ordinary commands, direction changed). One change per fist."""
        gap=self.last is not None and now-self.last>.30
        self.last=now
        if gap:
            self.start=None; self.anchor=None; self.release_start=None
        if g is None:
            self.start=None; self.anchor=None; self.release_start=None
            self.progress=0.; self.status='NO_HAND'
            # Losing the hand never counts as release of a latched fist.
            return True,False
        if g['fist']:
            self.release_start=None
            if self.latched:
                self.status='FIST_LATCHED'; self.progress=1.; return True,False
            if self.start is None or np.linalg.norm(g['palm'][:2]-self.anchor)>.065:
                self.start=now; self.anchor=g['palm'][:2].copy()
            self.progress=min(1.,(now-self.start)/self.hold)
            if now-self.start>=self.hold:
                self.direction=-self.direction; self.latched=True
                self.status='DIRECTION_SWITCHED'; return True,True
            self.status='FIST_HOLD'; return True,False
        if self.latched or self.start is not None or self.release_start is not None:
            self.start=None; self.anchor=None
            if self.release_start is None: self.release_start=now
            if now-self.release_start<self.release:
                self.progress=0.; self.status='FIST_RELEASE'; return True,False
            self.latched=False; self.release_start=None
        self.status='READY'; self.progress=0.; return False,False


class FistClickArbiter:
    """Three states: READY, DEFER, HARD.

    A transient curled hand can be a downward clicking motion. In DEFER
    keep the click decoder running but freeze motion/zoom and delay a click
    until the fist candidate is rejected. Confirmed fist and loss of hand
    cancel all queued clicks. This protects deliberate direction switches.
    """
    def __init__(self,direction,timeout=1.0):
        self.direction=direction
        self.timeout=float(timeout)
        self.clear()

    def clear(self):
        self.mode='READY'; self.queued=None; self.queued_at=None
        self.source='-'; self.last=None

    def discard(self):
        self.queued=None; self.queued_at=None

    def step(self,g,observed,now):
        self.source='-'
        if self.last is not None and now-self.last>.45: self.discard()
        self.last=now
        blocked,changed=self.direction.step(g if observed else None,now)
        if not observed or self.direction.latched or changed:
            self.mode='HARD'; self.discard()
        elif g is None:
            # A valid observed hand with degenerate fist geometry must not
            # reset the neural click decoder, unless a confirmed fist is held.
            # During a tentative transition, wait for usable geometry.
            if self.mode!='DEFER': self.mode='READY'
        elif blocked:
            self.mode='DEFER'
        else:
            self.mode='READY'
        if self.queued_at is not None and now-self.queued_at>self.timeout:
            self.discard()
        return self.mode,changed

    def resolve(self,event,now):
        if event not in SINGLE_ACTION_IDS: event=None
        if self.mode=='HARD':
            self.discard(); self.source='FIST_CONFIRMED_OR_NO_HAND'
            return None
        if self.mode=='DEFER':
            if event is not None and self.queued is None:
                self.queued=event; self.queued_at=now
                self.source='CLICK_DEFERRED'
            else:
                self.source='FIST_UNCONFIRMED'
            return None
        if self.queued_at is not None and now-self.queued_at>self.timeout:
            self.discard()
        # Do not send a queued and a fresh click at the same tick.
        if event is not None:
            self.discard(); self.source='CLICK_DIRECT'
            return event
        if self.queued is not None:
            ev=self.queued; self.discard(); self.source='CLICK_AFTER_SHORT_FIST'
            return ev
        return None

class ModelZoom:
    """Model-driven G10/G11 with a direction lock and hysteretic re-arming.

    The thumb aperture is sampled for diagnostics only; it never authorizes
    or rejects a zoom. A sustained prediction may emit only one command.
    A confident reverse/neutral prediction releases that latch after cooldown.
    """
    def __init__(self,confidence=.50,stable=1,release_ticks=2,cooldown=.45):
        if not (0<confidence<=1 and stable>=1 and release_ticks>=1 and cooldown>=0):
            raise ValueError('Invalid zoom decoder configuration')
        self.confidence=float(confidence); self.stable=int(stable)
        self.release_ticks=int(release_ticks); self.cooldown=float(cooldown)
        self.release_threshold=max(0.,self.confidence-.15)
        self.reset()

    def reset(self):
        self.direction=None; self.last=None; self.candidate=None; self.count=0
        self.latched=False; self.last_event=-1000.; self.release=0
        self.status='ZOOM_IDLE'; self.source='-'; self.block_mouse=False
        self.history=deque(); self.zoom_motion=0.

    def step(self,p,g,direction,now,blocked=False,valid=True):
        if self.direction!=direction:
            self.reset(); self.direction=direction
        self.source='-'; self.block_mouse=False
        if self.last is not None and now-self.last>.45:
            self.candidate=None; self.count=0; self.release=0; self.history.clear()
        self.last=now
        if g is None or not valid or blocked:
            self.candidate=None; self.count=0; self.release=0
            self.history.clear(); self.zoom_motion=0.
            self.status='ZOOM_CLICK_PRIORITY' if blocked else 'ZOOM_NO_HAND_OR_COVERAGE'
            return None
        if 'thumb_gap' in g:
            self.history.append((now,float(g['thumb_gap'])))
            while self.history and now-self.history[0][0]>1.1: self.history.popleft()
            seq=list(self.history)
            self.zoom_motion=max(0.,max((direction*(b[1]-a[1]) for i,a in enumerate(seq)
                                         for b in seq[i+1:]),default=0.))
        expected=12 if direction==1 else 13
        k=int(np.argmax(p)); q=float(p[k])
        confident=k in EXTRA_IDS and q>=self.confidence
        self.block_mouse=confident
        if self.latched:
            # Opposite zoom is a return gesture, not another command. A
            # clear non-zoom prediction can also release the latch.
            returned=(k!=expected and float(p[expected])<=self.release_threshold
                      and q>=.40)
            self.release=self.release+1 if returned else 0
            if self.release>=self.release_ticks and now-self.last_event>=self.cooldown:
                self.latched=False; self.release=0; self.candidate=None; self.count=0
                self.status='ZOOM_REARMED'
            else:
                self.status='ZOOM_WAIT_RELEASE'
            return None
        if not confident:
            self.candidate=None; self.count=0
            self.status='ZOOM_LOW_CONF' if k in EXTRA_IDS else 'ZOOM_WAIT_MODEL'
            return None
        if k!=expected:
            self.candidate=None; self.count=0; self.status='RETURN_IGNORED'
            return None
        if self.candidate==k: self.count+=1
        else: self.candidate=k; self.count=1
        if self.count<self.stable:
            self.status='ZOOM_CONFIRM'; return None
        self.latched=True; self.release=0; self.last_event=now
        self.candidate=None; self.count=0
        self.status='ZOOM_ACCEPTED'; self.source='MODEL_G10_G11'
        return k

class OpenTwiceScreenshot:
    """Require learned G07 evidence AND two close/open transitions.
    An unconfirmed fist can contribute evidence; a confirmed long fist
    cancels the gesture. Clicks/zoom have priority over screenshots.
    """
    def __init__(self, confidence=.50, window=2.2, evidence_age=1., cooldown=1.5):
        if not (0<confidence<=1 and window>0 and evidence_age>0 and cooldown>=0):
            raise ValueError('invalid screenshot settings')
        self.confidence=confidence; self.window=window
        self.evidence_age=evidence_age; self.cooldown=cooldown
        self.reset()
    def reset(self):
        self.last_event=-1e9; self.last=None; self.clear()
    def clear(self):
        self.was_closed=False; self.opens=[]; self.model_at=-1e9
        self.status='SHOT_WAIT'; self.p_g07=0.
    def step(self,p,g,now,arbitration='READY',valid=True,blocked=False):
        if self.last is not None and now-self.last>.45:
            self.clear()
        self.last=now
        self.p_g07=float(p[SCREENSHOT_ID])
        if not valid or g is None or arbitration=='HARD' or blocked:
            self.clear(); self.p_g07=float(p[SCREENSHOT_ID])
            self.status='SHOT_BLOCKED'; return None
        if now-self.last_event<self.cooldown:
            self.clear(); self.p_g07=float(p[SCREENSHOT_ID])
            self.status='SHOT_COOLDOWN'; return None
        self.opens=[t for t in self.opens if now-t<=self.window]
        if int(np.argmax(p))==SCREENSHOT_ID and self.p_g07>=self.confidence:
            self.model_at=now
        n=sum(g['extended'])
        if n<=1:
            self.was_closed=True
        elif n>=3 and self.was_closed:
            self.opens.append(now); self.was_closed=False
        if len(self.opens)<2:
            self.status=f'SHOT_OPEN_{len(self.opens)}/2'; return None
        if now-self.opens[-1]>self.evidence_age:
            self.clear(); self.status='SHOT_EXPIRED'; return None
        if now-self.model_at>self.evidence_age:
            self.status='SHOT_WAIT_G07'; return None
        if arbitration!='READY' or n<3:
            self.status='SHOT_WAIT_RELEASE'; return None
        self.last_event=now; self.clear()
        self.p_g07=float(p[SCREENSHOT_ID]); self.status='SHOT_ACCEPTED'
        return SCREENSHOT_ID


class Mouse:
    """Convert decoded gestures to OS actions."""
    def __init__(self,enable,scroll_gain=1000.,pg=None,pointer_range=.5,
                 pointer_alpha=.45,motion_threshold=.20,freeze_time=.25,
                 scroll_cap=100,scroll_gap=.65,scroll_deadzone=.004,screenshot_dir="screenshots"):
        self.allowed=bool(enable); self.armed=False; self.paused=False; self.pg=pg
        self.scroll_gain=float(scroll_gain); self.pointer_range=float(pointer_range)
        self.pointer_alpha=float(pointer_alpha); self.motion_threshold=float(motion_threshold)
        self.freeze_time=float(freeze_time); self.scroll_cap=int(scroll_cap)
        self.scroll_gap=float(scroll_gap); self.scroll_deadzone=float(scroll_deadzone)
        if min(self.scroll_gain,self.pointer_range,self.motion_threshold,self.freeze_time,self.scroll_cap,self.scroll_gap,self.scroll_deadzone)<=0 or not 0<self.pointer_alpha<=1:
            raise ValueError('Invalid mouse sensitivity settings')
        if self.allowed and self.pg is None:
            import pyautogui as pg
            pg.FAILSAFE=True; pg.PAUSE=.005; self.pg=pg
        self.screenshot_dir=Path(screenshot_dir)
        self.last_screenshot=""; self.screenshot_error=""
        self.reset_motion()

    def reset_motion(self):
        self._reset_pointer(); self._reset_scroll(); self.prev_fingers=None
        self.freeze_until=-1.; self.click_high=False; self.status='IDLE'; self.last_state=0

    def toggle(self):
        if self.allowed:
            self.armed=not self.armed; self.paused=False; self.reset_motion()

    def set_scroll_gain(self,gain):
        if gain<=0: raise ValueError('scroll_gain must be positive')
        self.scroll_gain=float(gain); self._reset_scroll()

    def _reset_pointer(self):
        self.palm_origin=None; self.cursor_origin=None; self.last=None

    def _reset_scroll(self):
        self.scroll_y=None; self.residual=0.

    def block(self,reason):
        self.reset_motion(); self.status=reason

    def act(self,state,event,points,observed,click_prob=None,pending=False,reason='',
            fingers=None,now=None,direction=1,g=None,extra_block=False):
        now=time.monotonic() if now is None else now
        if not observed or not np.isfinite(points).all():
            self.reset_motion(); self.status='NO_HAND'; return False
        if not self.armed or self.paused:
            self.reset_motion(); self.status='PREVIEW'; return False
        if event==SCREENSHOT_ID:
            return self.save_screenshot()
        pg=self.pg
        pointer_context=(state==1 or self.last_state==1)
        self.last_state=state
        qmax=max(float(click_prob[i]) for i in (1,2)) if click_prob is not None else 0.
        if qmax<.25: self.click_high=False
        if qmax>=.35 and not self.click_high:
            self.click_high=True
            if pointer_context: self.freeze_until=max(self.freeze_until,now+self.freeze_time)
        if fingers is not None and self.prev_fingers is not None and pointer_context:
            motion=float(np.linalg.norm(fingers[0]-self.prev_fingers[0],axis=-1).max())
            if motion>=self.motion_threshold: self.freeze_until=max(self.freeze_until,now+self.freeze_time)
        self.prev_fingers=None if fingers is None else fingers.copy()
        if event in CLICK_IDS:
            if event==3: pg.click()
            else: pg.click(button='right')
            self.freeze_until=max(self.freeze_until,now+.35)
            self._reset_pointer(); self._reset_scroll(); self.status='CLICK_HOLD'; return True
        if event in EXTRA_IDS:
            if event not in ((12,) if direction==1 else (13,)):
                self._reset_pointer(); self._reset_scroll(); self.status='RETURN_IGNORED'; return False
            if event==12: pg.hotkey('ctrl','=')
            else: pg.hotkey('ctrl','-')
            self.freeze_until=max(self.freeze_until,now+.35)
            self._reset_pointer(); self._reset_scroll(); self.status='EXTRA_HOLD'; return True
        if pending or reason=='PENDING_POSE_CHECK' or now<self.freeze_until or extra_block:
            self._reset_pointer(); self._reset_scroll()
            self.status='EXTRA_HOLD' if extra_block else 'CLICK_HOLD'; return False
        if state==1:
            w,h=pg.size(); palm=np.asarray(points[[0,5,9,13,17],:2],float).mean(axis=0)
            if self.palm_origin is None:
                self.palm_origin=palm.copy(); self.cursor_origin=np.array(pg.position(),float)
                self.last=self.cursor_origin.copy()
            else:
                d=palm-self.palm_origin
                target=self.cursor_origin+np.array([-d[0]*(w-21)/self.pointer_range,d[1]*(h-21)/self.pointer_range])
                target=np.clip(target,[10,10],[max(10,w-11),max(10,h-11)])
                self.last=(1-self.pointer_alpha)*self.last+self.pointer_alpha*target
                pg.moveTo(int(round(self.last[0])),int(round(self.last[1])))
                for i in (0,1):
                    if target[i]<=10 or target[i]>=(w-11 if i==0 else h-11):
                        self.palm_origin[i]=palm[i]; self.cursor_origin[i]=target[i]
            self._reset_scroll(); self.status='MOVE'
        elif state==2:
            self._reset_pointer()
            if g is not None and g['index_middle']>self.scroll_gap:
                self._reset_scroll(); self.status='SCROLL_FINGERS_APART'; return False
            y=float(points[[8,12],1].mean())
            if self.scroll_y is None: self.scroll_y=y
            else:
                dy=self.scroll_y-y
                if abs(dy)>=self.scroll_deadzone:
                    self.scroll_y=y  # update anchor on both active and return strokes
                    if direction*dy>0:
                        self.residual+=float(np.clip(dy*self.scroll_gain,-self.scroll_cap,self.scroll_cap))
                        steps=int(self.residual); self.residual-=steps
                        if steps: pg.scroll(steps)
                    else:
                        self.residual=0.; self.status='SCROLL_RETURN'; return False
            self.status='SCROLL_UP' if direction==1 else 'SCROLL_DOWN'
        else:
            self._reset_pointer(); self._reset_scroll(); self.status='IDLE'
        return False

    def save_screenshot(self):
        try:
            self.screenshot_dir.mkdir(parents=True,exist_ok=True)
            path=self.screenshot_dir/('GestureFlow_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid4().hex[:6]+'.png')
            self.pg.screenshot().save(str(path))
            self.last_screenshot=str(path.resolve()); self.screenshot_error=''
            print('Screenshot saved:',self.last_screenshot,flush=True)
            self.block('SCREENSHOT_SAVED'); return True
        except Exception as exc:
            self.screenshot_error=str(exc); self.block('SCREENSHOT_ERROR')
            print('Screenshot failed:',exc,flush=True)
            return False
