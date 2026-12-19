"""Single-command sequential V2 training, validation calibration, test, export."""
import argparse, subprocess, sys, tarfile
from pathlib import Path

def main():
 p=argparse.ArgumentParser(); p.add_argument('--data',default='data'); p.add_argument('--split',default='runs/gf_next/split.json'); p.add_argument('--out',default='runs/gf_v2'); p.add_argument('--v1',default='runs/gf_next'); p.add_argument('--model',default='assets/hand_landmarker.task'); p.add_argument('--deploy',default='GestureFlow_V2_deploy.zip'); p.add_argument('--epochs',type=int,default=15); p.add_argument('--batch',type=int,default=256); p.add_argument('--hidden',type=int,default=64); p.add_argument('--patience',type=int,default=5); p.add_argument('--device',default='auto'); a=p.parse_args()
 if not Path(a.split).is_file(): p.error('Existing V1 split.json is required. Do not regenerate it.')
 if not Path(a.model).is_file(): p.error('Existing MediaPipe asset is required.')
 base=['--data',a.data,'--split',a.split,'--out',a.out,'--batch',str(a.batch),'--device',a.device]
 steps=[('1/4 Train all three V2 experiments','gf_v2.train',base+['--epochs',str(a.epochs),'--hidden',str(a.hidden),'--patience',str(a.patience),'--resume']),('2/4 Select model and calibrate on validation','gf_v2.evaluate',base+['--stage','calibrate','--v1',a.v1]),('3/4 Evaluate fixed models on official test','gf_v2.evaluate',base+['--stage','test','--v1',a.v1]),('4/4 Export Windows deployment','gf_v2.export',['--run',a.out,'--model',a.model,'--out',a.deploy])]
 for title,module,args in steps:
  print('\n=== '+title+' ===',flush=True); subprocess.run([sys.executable,'-u','-m',module,*args],check=True)
 out=Path(a.out); archive=out/'experiment_results.tar.gz'; temp=out/'experiment_results.tar.gz.tmp'
 with tarfile.open(temp,'w:gz') as tar:
  for f in [out/'test',out/'selection.json',out/'deployment_selection.json',out/'decoder.json',Path(a.split),*sorted(out.glob('*/history.json')),*sorted(out.glob('*/val_metrics.json'))]:
   tar.add(f,arcname='split.json' if f==Path(a.split) else str(f.relative_to(out)))
 temp.replace(archive)
 print('ALL V2 STAGES COMPLETE:',a.out,a.deploy,archive,flush=True)
if __name__=='__main__':main()
