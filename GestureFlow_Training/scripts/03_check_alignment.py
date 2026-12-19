"""Strict original IPN Hand canonical-JPG/landmark/annotation checks."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gestureflow.common import read_json

SOURCE = 'original_ipn_hand_320x240_frames'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default='data/segments.json')
    ap.add_argument('--inventory', default='data/frame_inventory.json')
    ap.add_argument('--landmarks', default='data/landmarks')
    ap.add_argument('--allow-partial', action='store_true')
    ap.add_argument('--frame-base', type=int, choices=[1], default=1)
    a = ap.parse_args()
    manifest = read_json(a.manifest)
    inventory = read_json(a.inventory)
    if not inventory.get('verified') or inventory.get('source') != SOURCE:
        raise SystemExit('Missing verified original JPG frame inventory')
    annotated = {}
    for r in manifest['segments']:
        annotated.setdefault(r['video'], []).append(r)
    issues, missing, rates = [], [], []
    for vid, info in sorted(inventory['videos'].items()):
        cache = Path(a.landmarks) / f'{vid}.npz'
        if not cache.exists():
            missing.append(vid)
            continue
        with np.load(cache, allow_pickle=False) as z:
            n = int(len(z['mask']))
            src = str(z['source_timeline'].item()) if 'source_timeline' in z.files else ''
            shape = tuple(z['landmarks'].shape)
            rates.append(float(np.mean(z['mask'])))
        if n != info['frames'] or shape != (n, 21, 3) or src != SOURCE:
            issues.append((vid, 'incorrect timeline/array shape', n, shape, src))
        for row in annotated.get(vid, []):
            if not (1 <= row['start'] <= row['end'] <= n):
                issues.append((vid, 'out-of-range segment', row))
    print('Verified canonical landmark videos:', len(rates),
          '| missing:', len(missing),
          '| mean hand detection:', round(float(np.mean(rates)), 3) if rates else '-')
    if missing:
        print('Missing examples:', missing[:8])
    if issues:
        print('Issues:', *issues[:8], sep='\n  ')
    if issues or (missing and not a.allow_partial):
        raise SystemExit('FAILED: do not start training')
    print('PASS: checked landmark lengths, canonical source markers, and 1-based annotations')
    if missing:
        print('NOTE: partial extraction; full training still requires all videos')


if __name__ == '__main__':
    main()
