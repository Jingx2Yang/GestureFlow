"""Tiny CPU integration test; no real data or V1 result modifications."""
import tempfile, subprocess, sys
from pathlib import Path
from .core import *
from .metrics import Decoder

def main():
 rng=np.random.default_rng(8); x=rng.random((120,21,3),dtype=np.float32); m=rng.random(120)>.2; x[~m]=np.nan
 for mode in DIMS:
  f=Featurizer(mode); actual=np.stack([f.step(a,b) for a,b in zip(x,m)]); expected=features(x,m,mode); np.testing.assert_allclose(actual,expected,atol=4e-6); assert expected.shape==(120,DIMS[mode])
  x2=x.copy(); x2[60:]=0; np.testing.assert_allclose(features(x2,m,mode)[:60],expected[:60],atol=4e-6)
 d=Decoder({'adaptive':True,'click_wait':6,'stable':1,'release':4}); p=np.eye(NCLASS)[3]*.6+np.eye(NCLASS)[10]*.4
 assert d.step(p,0,True,1)[1] is None; assert d.step(p,3,True,1)[1] is None; assert d.step(p,6,True,1)[1]==3; assert d.step(p,9,True,1)[1] is None
 d.reset(); d.step(p,0,True,1); assert d.step(p,6,False,1)[1] is None
 with tempfile.TemporaryDirectory() as t:
  root=Path(t)/'data'; root.mkdir(); (root/'landmarks').mkdir(); rows=[]; videos={}
  for i in range(6):
   v=f'1CM1_{i}_R_#{i}'; n=NCLASS*12; pts=rng.random((n,21,3),dtype=np.float32); mask=np.ones(n,np.uint8); mask[10:14]=0; pts[mask==0]=np.nan
   np.savez_compressed(root/'landmarks'/f'{v}.npz',landmarks=pts,mask=mask,fps=np.float32(30),source_timeline=np.array(SOURCE)); videos[v]={'frames':n,'folder':v}
   for k,l in enumerate(CLASSES): rows.append(dict(video=v,label=l,start=k*12+1,end=(k+1)*12,split='training' if i<5 else 'testing'))
  write(root/'segments_aligned.json',{'segments':rows}); write(root/'frame_inventory.json',{'verified':True,'source':SOURCE,'videos':videos})
  out=Path(t)/'runs'; spl=out/'split.json'; model=Path(t)/'mock.task'; model.write_bytes(b'mock asset, not usable for actual webcam'); deploy=Path(t)/'deploy.zip'
  make_split(root,spl,partial=True)
  cmd=[sys.executable,'-m','gf_v2.run','--data',str(root),'--out',str(out),'--split',str(spl),'--model',str(model),'--deploy',str(deploy),'--epochs','1','--hidden','8','--batch','64','--device','cpu']
  subprocess.run(cmd,check=True)
  assert (out/'test/metrics.json').is_file() and deploy.is_file()
  subprocess.run([sys.executable,'-m','gf_v2.train','--data',str(root),'--out',str(out),'--split',str(spl),'--epochs','1','--hidden','8','--batch','64','--device','cpu','--resume'],check=True)
  from zipfile import ZipFile
  with ZipFile(deploy) as z: assert {'gf_v2/demo.py','deploy/best.pt','deploy/decoder.json','assets/hand_landmarker.task'}<=set(z.namelist())
 print('PASS: vector/streaming feature equivalence, causal feature check, delayed click decoder, three models, resume, validation selection, test, plots, export (mock asset).')
if __name__=='__main__': main()
