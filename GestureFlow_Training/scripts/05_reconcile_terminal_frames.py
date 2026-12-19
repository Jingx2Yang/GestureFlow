"""IPN Hand original: audit missing terminal JPGs, without changing source files.
Run from the GestureFlow project root. Use --apply to write derived metadata.
Only an absent FINAL frame per video is accepted; no interior gaps, duplicates,
or extra frames are accepted. Existing official labels are never rewritten.
"""
import argparse
import collections
import json
import os
from pathlib import Path
import re
import sys

SOURCE = 'original_ipn_hand_320x240_frames'
PATTERN = re.compile(r'^(.+)_(\d{6})\.jpg$', re.I)


def read_split(path):
    out = {}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        vid, n = line.split()
        if vid in out or int(n) < 1:
            raise ValueError(f'Invalid split entry: {line}')
        out[vid] = int(n)
    return out


def reconcile(root, annotations, manifest, *, full=True):
    import cv2
    train = read_split(annotations / 'Video_TrainList.txt')
    test = read_split(annotations / 'Video_TestList.txt')
    if train.keys() & test.keys():
        raise ValueError('Train/test overlap')
    if full and (len(train), len(test), len(manifest['segments'])) != (148, 52, 5649):
        raise ValueError('Unexpected official video/segment counts')
    expected = {**train, **test}
    ids = collections.defaultdict(set)
    folders = {}
    for folder, _, filenames in os.walk(root):
        for name in filenames:
            if not name.lower().endswith(('.jpg', '.jpeg')):
                continue
            match = PATTERN.fullmatch(name)
            if not match or match[1] not in expected:
                raise ValueError(f'Unexpected JPEG: {Path(folder) / name}')
            vid, i = match[1], int(match[2])
            rel = str(Path(folder).resolve().relative_to(root))
            if i in ids[vid] or (vid in folders and folders[vid] != rel):
                raise ValueError(f'Duplicate frame or multiple folders: {vid} {i}')
            folders[vid] = rel
            ids[vid].add(i)
    inventory = {}
    diffs = {}
    for vid, n in sorted(expected.items()):
        frames = ids[vid]
        actual = len(frames)
        if actual not in (n, n-1) or not frames or min(frames) != 1 or max(frames) != actual:
            raise ValueError(f'Not a simple missing final frame: {vid}, expected={n}, actual={actual}, min={min(frames,default=None)}, max={max(frames,default=None)}')
        for i in sorted({1, (actual+1)//2, actual}):
            file = root / folders[vid] / f'{vid}_{i:06d}.jpg'
            img = cv2.imread(str(file))
            if img is None or img.shape[:2] != (240, 320):
                raise ValueError(f'Bad sampled JPEG: {file}')
        inventory[vid] = {'folder': folders[vid], 'frames': actual}
        if actual != n:
            diffs[vid] = {'video': vid, 'official_frames': n, 'available_frames': actual,
                          'missing_index': n, 'affected_segments': []}
    rows = []
    used = set()
    for original in manifest['segments']:
        r = dict(original)
        vid = r['video']
        if vid not in expected or r['split'] != ('training' if vid in train else 'testing'):
            raise ValueError(f'Bad manifest split/video: {r}')
        used.add(vid)
        lo, hi = r['start'], r['end']
        if not (1 <= lo <= hi <= expected[vid]):
            raise ValueError(f'Bad original interval: {r}')
        actual = inventory[vid]['frames']
        if hi > actual:
            if vid not in diffs or hi != actual+1 or lo > actual:
                raise ValueError(f'Cannot safely trim interval without deleting it: {r}')
            r['end'] = actual
            if 'frames' in r:
                r['frames'] = actual-lo+1
            diffs[vid]['affected_segments'].append({'label': r['label'], 'split': r['split'],
                'start': lo, 'original_end': hi, 'new_end': actual})
        rows.append(r)
    if used != set(expected):
        raise ValueError('Manifest does not cover all official videos')
    report = {'source': SOURCE, 'official_frames': sum(expected.values()),
              'available_frames': sum(v['frames'] for v in inventory.values()),
              'videos': len(inventory), 'segments': len(rows),
              'missing_terminal_frames': list(diffs.values()),
              'trimmed_segments': sum(len(v['affected_segments']) for v in diffs.values()),
              'policy': 'Keep all existing 1-based frame IDs. Trim only unavailable final frame of a labeled interval, if needed; never drop a segment or fabricate a frame.'}
    aligned = dict(manifest, segments=rows, alignment_policy=report['policy'])
    inv = {'verified': True, 'source': SOURCE, 'frames_root': str(root),
           'train_videos': len(train), 'test_videos': len(test), 'videos': inventory,
           'terminal_frame_reconciliation': True}
    return inv, aligned, report


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--apply', action='store_true', help='Write derived inventory and aligned manifest after all checks pass')
    args = p.parse_args()
    root = Path('data/raw/frames').resolve()
    manifest = json.loads(Path('data/segments.json').read_text(encoding='utf-8-sig'))
    inv, aligned, report = reconcile(root, Path('data/raw/annotations'), manifest)
    print(f"PASS: {report['videos']} videos, {report['available_frames']}/{report['official_frames']} JPGs; all existing frame indices contiguous.")
    for item in report['missing_terminal_frames']:
        print(f"  {item['video']}: missing last frame {item['missing_index']}; affected segments: {item['affected_segments']}")
    print(f"Segments retained: {report['segments']}; end indices trimmed: {report['trimmed_segments']}")
    if args.apply:
        for path, obj in [('data/frame_inventory.json', inv), ('data/segments_aligned.json', aligned), ('data/terminal_frame_report.json', report)]:
            write_json(Path(path), obj)
            print('SAVED:', path)
        print('Original annotations and data/segments.json unchanged.')
    else:
        print('Audit only: no files written. Use --apply to create the derived files.')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as e:
        sys.exit(f'RECONCILIATION FAILED: {e}')
