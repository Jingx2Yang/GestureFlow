"""Synthetic tests: no webcam, desktop, or PyTorch needed."""
import unittest,tempfile
from pathlib import Path
import numpy as np
from .features import family_probs,Featurizer,features
from .decoder import ClickDecoder
from .control import DirectionLock,FistClickArbiter,OpenTwiceScreenshot,ModelZoom,Mouse
from .engine import GestureEngine
def p(k,n=14): return np.eye(n)[k]
def g(n=4,fist=False):
    return {'palm':np.array([.5,.4,0.]),'scale':.1,'fist':fist,'extended':tuple(i<n for i in range(4)),'index_middle':.3,'thumb_gap':.3}
def points():
    a=np.zeros((21,3)); a[0]=(.5,.72,0.); a[1:5]=[[.43,.66,0],[.40,.63,0],[.39,.59,0],[.38,.56,0]]
    for k,x in enumerate((.45,.49,.53,.57)):
        j=5+4*k; a[j:j+4]=[[x,.51,0],[x,.40,0],[x,.32,0],[x,.24,0]]
    return a
class FakeMouse:
    def __init__(self): self.xy=(500,400); self.events=[]
    def size(self): return 1000,800
    def position(self): return self.xy
    def moveTo(self,x,y): self.xy=(x,y)
    def click(self,button='left'): self.events.append(button)
    def scroll(self,n): self.events.append(n)
    def hotkey(self,*keys): self.events.append(keys)
    def screenshot(self): return self
    def save(self,path): Path(path).write_bytes(b'fake')
class RuntimeTest(unittest.TestCase):
    def test_merge(self):
        np.testing.assert_allclose(family_probs([.1,.3,.1,.3,.2]),[.1,.6,.3])
        np.testing.assert_allclose(family_probs([.1,.6,.3]),[.1,.6,.3])
    def test_feature_consistency(self):
        rng=np.random.default_rng(42); x=np.stack([points()+rng.normal(0,.001,(21,3)) for i in range(100)]).astype(np.float32)
        m=rng.random(100)>.2; f=Featurizer('geometry')
        np.testing.assert_allclose(np.stack([f.step(a,b) for a,b in zip(x,m)]),features(x,m,'geometry'),atol=2e-5)
    def test_direction_hold(self):
        d=DirectionLock(1.2)
        for i in range(12): self.assertFalse(d.step(g(0,True),i*.1)[1])
        self.assertTrue(d.step(g(0,True),1.3)[1]); self.assertEqual(d.direction,-1)
        self.assertFalse(d.step(g(0,True),1.4)[1])
    def test_short_fist_deferral(self):
        a=FistClickArbiter(DirectionLock(1.2))
        a.step(g(0,True),True,0); self.assertIsNone(a.resolve(3,0))
        a.step(g(),True,.1); self.assertIsNone(a.resolve(None,.1))
        a.step(g(),True,.2); a.step(g(),True,.4); self.assertEqual(a.resolve(None,.4),3)
    def test_g07(self):
        s=OpenTwiceScreenshot(window=3)
        for i,n in enumerate((0,4,0)): self.assertIsNone(s.step(p(9),g(n),i*.1))
        self.assertEqual(s.step(p(9),g(4),.3),9); self.assertIsNone(s.step(p(9),g(4),.4))
    def test_shot_no_model(self):
        s=OpenTwiceScreenshot()
        for i,n in enumerate((0,4,0,4)): self.assertIsNone(s.step(p(0),g(n),i*.1))
    def test_zoom_direction(self):
        z=ModelZoom()
        self.assertIsNone(z.step(p(13),g(),1,0)); self.assertEqual(z.step(p(12),g(),1,.1),12)
        self.assertIsNone(z.step(p(12),g(),1,.2))
    def test_mouse_preview_and_actual(self):
        with tempfile.TemporaryDirectory() as d:
            pg=FakeMouse(); m=Mouse(True,pg=pg,screenshot_dir=d)
            self.assertFalse(m.act(0,9,points(),True)); self.assertFalse(list(Path(d).glob('*.png')))
            m.toggle(); self.assertTrue(m.act(0,3,points(),True)); self.assertTrue(m.act(0,4,points(),True))
            self.assertTrue(m.act(0,9,points(),True)); self.assertEqual(pg.events,['left','right'])
            self.assertEqual(len(list(Path(d).glob('*.png'))),1)
            for ev in (5,6,10,11): self.assertFalse(m.act(0,ev,points(),True))
    def test_engine_no_hand(self):
        e=GestureEngine({},dict(min_coverage=.35,cooldown=12))
        state,event,*_=e.step(p(3),p(1,3),0,False,0,np.full((21,3),np.nan))
        self.assertEqual((state,event),(0,None))
    def test_left_event(self):
        e=ClickDecoder({},dict(min_coverage=.35,cooldown=12))
        events=[]
        for t in range(0,75,3):
            q=p(1,3) if 15<=t<30 else p(0,3)
            _,ev=e.step(p(1),q,t,True,1.,points())
            if ev: events.append(ev)
        self.assertEqual(events,[3])
    def test_right_event(self):
        e=ClickDecoder({},dict(min_coverage=.35,cooldown=12))
        events=[]
        for t in range(0,75,3):
            q=p(2,3) if 15<=t<30 else p(0,3)
            _,ev=e.step(p(2),q,t,True,1.,points())
            if ev: events.append(ev)
        self.assertEqual(events,[4])
if __name__=='__main__': unittest.main()
