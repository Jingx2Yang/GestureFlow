"""CPU-only synthetic integration test. Run python tests/smoke.py from patch root."""
import sys,tempfile,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gf_next.core import *
from gf_next.metrics import Decoder,event_metrics

def main():
 rng=np.random.default_rng(8); x=rng.random((120,21,3),dtype=np.float32); m=rng.random(120)>.2; x[~m]=np.nan
 for mode in DIMS:
  f=Featurizer(mode); actual=np.stack([f.step(a,b) for a,b in zip(x,m)]); expected=features(x,m,mode); np.testing.assert_allclose(actual,expected,atol=1e-6)
  x2=x.copy(); x2[60:]=0; np.testing.assert_allclose(features(x2,m,mode)[:60],expected[:60],atol=1e-6)
 d=Decoder({'stable':2}); p=np.eye(NCLASS)[3]; assert d.step(p,0,True,1.)[1] is None; assert d.step(p,3,True,1.)[1]==3; assert d.step(p,6,True,1.)[1] is None; assert d.step(p,9,False,1.)[1] is None
 with tempfile.TemporaryDirectory() as t:
  root=Path(t)/'data'; root.mkdir(); (root/'landmarks').mkdir(); rows=[]; videos={}
  for i in range(6):
   v=f'1CM1_{i}_R_#{i}'; n=NCLASS*12; pts=rng.random((n,21,3),dtype=np.float32); mask=np.ones(n,np.uint8); mask[10:14]=0; pts[mask==0]=np.nan
   np.savez_compressed(root/'landmarks'/f'{v}.npz',landmarks=pts,mask=mask,fps=np.float32(30),source_timeline=np.array(SOURCE)); videos[v]={'frames':n,'folder':v}
   for k,l in enumerate(CLASSES): rows.append(dict(video=v,label=l,start=k*12+1,end=(k+1)*12,split='training' if i<5 else 'testing'))
  write(root/'segments_aligned.json',{'segments':rows}); write(root/'frame_inventory.json',{'verified':True,'source':SOURCE,'videos':videos})
  out=Path(t)/'runs'; spl=out/'split.json'; base=['--data',str(root),'--out',str(out),'--split',str(spl)]
  def run(module,args): subprocess.run([sys.executable,'-m',module,*base,*args],check=True)
  run('gf_next.train',['--make-split','--synthetic']); run('gf_next.train',['--epochs','1','--hidden','8','--batch','64','--experiments','gru_pose','tcn_robust','--device','cpu']); run('gf_next.train',['--epochs','1','--hidden','8','--batch','64','--experiments','gru_pose','tcn_robust','--device','cpu','--resume']); run('gf_next.evaluate',['--stage','calibrate','--device','cpu','--allow-incomplete']); run('gf_next.evaluate',['--stage','test','--device','cpu','--allow-incomplete']); assert (out/'test/metrics.json').is_file(); best=read(out/'selection.json')['best']; subprocess.run([sys.executable,'-m','gf_next.benchmark','--checkpoint',str(out/best/'best.pt'),'--repeats','5','--out',str(out/'latency.json')],check=True)
 print('PASS: streaming/vector features, causality, event latch, split, GRU/TCN training, resume, calibration, test, plots')
if __name__=='__main__':main()
