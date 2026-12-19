"""Export the selected model and exactly its decoder, plus runnable webcam sources."""
import argparse
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from .core import read,fingerprint

def main():
 p=argparse.ArgumentParser(); p.add_argument('--run',default='runs/gf_v2'); p.add_argument('--model',default='assets/hand_landmarker.task'); p.add_argument('--out',default='GestureFlow_V2_deploy.zip'); a=p.parse_args(); run=Path(a.run); sel=read(run/'deployment_selection.json'); dec=read(run/'decoder.json'); ck=run/sel['best']/'best.pt'; model=Path(a.model)
 if not model.is_file() or dec['model']!=sel['best'] or dec['checkpoint_sha256']!=fingerprint(ck): raise ValueError('Missing asset or incompatible calibration')
 with ZipFile(a.out,'w',ZIP_DEFLATED) as z:
  for f in Path(__file__).parent.glob('*.py'): z.write(f,'gf_v2/'+f.name)
  z.write(ck,'deploy/best.pt'); z.write(run/'decoder.json','deploy/decoder.json'); z.write(model,'assets/hand_landmarker.task'); z.writestr('README_demo.txt','Preview: python -m gf_v2.demo --checkpoint deploy/best.pt --decoder deploy/decoder.json\nEnable mouse: append --enable-actions and press E. Q/ESC exits. Screenshot disabled unless explicitly enabled.\n')
 print('SAVED',a.out)
if __name__=='__main__':main()
