"""Shared causal gesture policy, independent of webcam and OS actions."""
import numpy as np
from .features import FPS, family_probs
from .decoder import ClickDecoder
from .control import DirectionLock,FistClickArbiter,ModelZoom,OpenTwiceScreenshot,geometry

class GestureEngine:
    def __init__(self,base_config,config,fist_hold=1.2,shot_window=3.0,
                 click_threshold=.60,click_stable=2,zoom_confidence=.50,shot_confidence=.50):
        self.click=ClickDecoder(base_config,config,click_threshold,click_stable)
        self.direction=DirectionLock(fist_hold)
        self.arbiter=FistClickArbiter(self.direction)
        self.zoom=ModelZoom(zoom_confidence,1,2,.45)
        self.shot=OpenTwiceScreenshot(shot_confidence,shot_window)
        self.min_coverage=config['min_coverage']; self.hold_until=-1.
    def reset(self):
        self.click.reset(); self.arbiter.clear(); self.zoom.reset(); self.shot.clear()
        self.direction.reset_pose(); self.hold_until=-1.
    def skipped(self,t):
        self.click.step(np.eye(14)[0],np.eye(3)[0],t,False,0.)
    def step(self,p,q,t,observed,coverage,points,now=None):
        now=t/FPS if now is None else now
        q=family_probs(q)
        g=geometry(points) if observed else None
        mode,changed=self.arbiter.step(g,observed,now)
        valid=observed and coverage>=self.min_coverage
        if mode=='HARD':
            self.click.reset(); self.zoom.reset(); self.shot.clear(); self.hold_until=-1.
            return 0,None,g,self.direction.status,changed
        if now<self.hold_until:
            self.click.reset(); self.arbiter.discard(); self.shot.clear()
            return 0,None,g,'EXTRA_HOLD',changed
        state,raw=self.click.step(p,q,t,observed,coverage,points)
        if not valid:
            self.arbiter.discard(); raw=None
        if self.click.scroll_guard.blocked and self.arbiter.queued==4:
            self.arbiter.discard()
        event=self.arbiter.resolve(raw,now)
        if mode=='DEFER':
            self.zoom.step(p,g,self.direction.direction,now,blocked=True)
            self.shot.step(p,g,now,mode,valid,blocked=self.arbiter.queued is not None or self.click.pending is not None)
            return 0,None,g,'FIST_CANDIDATE_DEFER',changed
        has_click=event is not None or self.click.pending is not None
        zoom=self.zoom.step(p,g,self.direction.direction,now,blocked=has_click,valid=valid)
        if zoom is not None:
            state,event=0,zoom; self.hold_until=now+.35; self.click.reset(); self.arbiter.discard()
        shot=self.shot.step(p,g,now,mode,valid,blocked=has_click or zoom is not None or self.zoom.block_mouse)
        if shot is not None:
            state,event=0,shot; self.hold_until=now+.35; self.click.reset(); self.arbiter.discard()
        return state,event,g,None,changed
