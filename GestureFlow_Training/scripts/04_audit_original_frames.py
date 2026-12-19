"""Check official *original* IPN Hand JPG frames against original video split lists.

DO NOT use raw decoded AVI frame indices with original Annot_List.txt: the
original 320x240 RGB frame release is on a distinct timeline (see authors'
README_HandS.md). JPG names: VIDEO_ID_000001.jpg, ... (1-based).

Run from the GestureFlow project root:
    python scripts/07_audit_original_frames.py
"""
import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gestureflow.common import video_key

PATTERN = re.compile(r'^(?P<video>.+)_(?P<num>\d{6})\.(?:jpg|jpeg)$', re.I)


def split_table(path):
    table = {}
    for no, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(f'{path}:{no}: expected VIDEO_ID FRAME_COUNT: {line!r}')
        key = video_key(parts[0])
        if key in table:
            raise ValueError(f'{path}:{no}: duplicate ID {key}')
        table[key] = int(parts[1])
        if table[key] < 1:
            raise ValueError(f'{path}:{no}: invalid frame count')
    return table


def audit(frames_dir, annotations, out, allow_partial=False):
    import cv2
    frames_dir = Path(frames_dir).resolve()
    annotations = Path(annotations)
    train = split_table(annotations / 'Video_TrainList.txt')
    test = split_table(annotations / 'Video_TestList.txt')
    if set(train) & set(test):
        raise ValueError('Training/testing split overlap')
    expected = dict(train)
    expected.update(test)
    if not allow_partial and (len(train), len(test)) != (148, 52):
        raise ValueError(f'Expected 148 train / 52 test videos; got {len(train)} / {len(test)}')
    if not frames_dir.is_dir():
        raise ValueError(f'Original RGB frames directory not found: {frames_dir}')

    # Only store integer indices per video; never materialize all 800k JPG paths.
    indices = defaultdict(set)
    paths = defaultdict(set)
    unmatched = []
    nfiles = 0
    for folder, _, filenames in os.walk(frames_dir):
        for filename in filenames:
            if not filename.lower().endswith(('.jpg', '.jpeg')):
                continue
            m = PATTERN.fullmatch(filename)
            if not m:
                if len(unmatched) < 6:
                    unmatched.append(str(Path(folder) / filename))
                continue
            vid = m.group('video')
            if vid not in expected:
                if len(unmatched) < 6:
                    unmatched.append(str(Path(folder) / filename))
                continue
            number = int(m.group('num'))
            if number in indices[vid]:
                raise ValueError(f'Duplicate frame {vid} index {number:06d}')
            indices[vid].add(number)
            paths[vid].add(str(Path(folder).resolve().relative_to(frames_dir)))
            nfiles += 1
    failures = []
    inventory = {}
    for vid, count in sorted(expected.items()):
        found = indices.get(vid, set())
        folders = paths.get(vid, set())
        if len(folders) != 1 or len(found) != count or not found or min(found) != 1 or max(found) != count:
            failures.append((vid, count, len(found), list(folders)[:2],
                             min(found) if found else None, max(found) if found else None))
            continue
        folder = frames_dir / next(iter(folders))
        for i in (1, (count + 1) // 2, count):
            p = folder / f'{vid}_{i:06d}.jpg'
            if not p.is_file():
                # Support .jpeg as a rare fallback, still fail if neither exists.
                p = p.with_suffix('.jpeg')
            frame = cv2.imread(str(p))
            if frame is None:
                failures.append((vid, 'unreadable JPEG', str(p)))
                break
            if frame.shape[:2] != (240, 320):
                failures.append((vid, 'not original 320x240 frame', frame.shape, str(p)))
                break
        else:
            inventory[vid] = {'folder': next(iter(folders)), 'frames': count}

    print(f'Found {len(indices)}/{len(expected)} video frame folders; {nfiles} JPG files (expected {sum(expected.values())})')
    print('Train/testing videos:', len(train), '/', len(test))
    if unmatched:
        print('Unexpected JPEG names (examples):', unmatched)
    if failures:
        print('FAILURES (up to 12):', *failures[:12], sep='\n  ')
        raise ValueError(f'Canonical frame audit failed for {len(failures)} video(s). Do not start training.')
    if unmatched:
        raise ValueError('Unexpected JPEG files. Inspect manually before running full extraction.')
    output = {'verified': True, 'source': 'original_ipn_hand_320x240_frames',
              'frames_root': str(frames_dir), 'train_videos': len(train),
              'test_videos': len(test), 'videos': inventory}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding='utf-8')
    print('PASS: exact frame counts, contiguous 1-based IDs and sampled JPEG dimensions/readability')
    print('SAVED:', out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--frames', default='data/raw/frames', help='Directory holding official extracted framesXX.tgz contents')
    p.add_argument('--annotations', default='data/raw/annotations')
    p.add_argument('--out', default='data/frame_inventory.json')
    p.add_argument('--allow-partial', action='store_true', help='Only for synthetic tests')
    a = p.parse_args()
    try:
        audit(a.frames, a.annotations, a.out, a.allow_partial)
    except (OSError, ValueError) as ex:
        raise SystemExit(f'FRAME AUDIT FAILED: {ex}')


if __name__ == '__main__':
    main()
