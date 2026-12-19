"""Download Google's official MediaPipe Hand Landmarker task bundle."""
from pathlib import Path
from urllib.request import urlretrieve
URL='https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
p=Path('assets/hand_landmarker.task'); p.parent.mkdir(parents=True,exist_ok=True)
if p.exists() and p.stat().st_size>1_000_000: print('Existing:',p, p.stat().st_size,'bytes')
else:
    print('Downloading:',URL)
    try: urlretrieve(URL,str(p))
    except Exception as e:
        p.unlink(missing_ok=True)
        raise SystemExit(f'Download failed: {e}\nDownload in browser and save to assets/hand_landmarker.task')
    print('Saved:',p,p.stat().st_size,'bytes')
