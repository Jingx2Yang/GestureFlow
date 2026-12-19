"""GestureFlow: parallel driver for the existing canonical JPG extractor.
Run from the project root. Does not change the extractor or the model settings.
"""
import argparse
import importlib.util
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

SOURCE = 'original_ipn_hand_320x240_frames'


def check_cache(path, n):
    import numpy as np
    with np.load(path, allow_pickle=False) as z:
        if str(z['source_timeline'].item()) != SOURCE or z['landmarks'].shape != (n, 21, 3) or z['mask'].shape != (n,):
            raise ValueError(f'Incompatible cache: {path}. Move it aside; do not mix AVI/JPG caches.')
        mask = z['mask']
        if not np.isin(mask, [0, 1]).all() or not np.isfinite(z['landmarks'][mask == 1]).all():
            raise ValueError(f'Invalid mask/landmarks: {path}')
        return int(mask.sum())


def worker(job):
    import cv2
    cv2.setNumThreads(1)
    script, folder, vid, n, model, dest = job
    spec = importlib.util.spec_from_file_location('gf_canonical_extract', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if getattr(module, 'SOURCE', None) != SOURCE or not hasattr(module, 'extract_one'):
        raise RuntimeError('Expected canonical JPG version of scripts/02_extract_landmarks.py. Install the frame alignment patch first.')
    print(f'START {vid}: {n} frames (pid={os.getpid()})', flush=True)
    start = time.monotonic()
    module.extract_one(Path(folder), vid, n, Path(model), Path(dest))
    valid = check_cache(Path(dest), n)
    return vid, n, valid, time.monotonic() - start


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0, help='Maximum new videos; 0 = all remaining')
    ap.add_argument('--split', choices=['train','test','all'], default='all')
    ap.add_argument('--inventory', default='data/frame_inventory.json')
    ap.add_argument('--manifest', default='data/segments_aligned.json')
    ap.add_argument('--model', default='assets/hand_landmarker.task')
    ap.add_argument('--out', default='data/landmarks')
    ap.add_argument('--frames', default='data/raw/frames')
    args = ap.parse_args()
    if args.workers < 1 or args.limit < 0:
        ap.error('workers >= 1 and limit >= 0 required')
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    if args.workers > cpus:
        ap.error(f'Requested {args.workers} workers but only {cpus} CPUs are visible')
    # Apply before workers import OpenCV / NumPy. MediaPipe can still have its own threads.
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        os.environ[key] = '1'
    import numpy as np
    inv = json.loads(Path(args.inventory).read_text(encoding='utf-8-sig'))
    manifest = json.loads(Path(args.manifest).read_text(encoding='utf-8-sig'))
    if not inv.get('verified') or inv.get('source') != SOURCE:
        raise SystemExit('Expected verified canonical JPG inventory')
    splits = {}
    for r in manifest['segments']:
        v, s = r['video'], r['split']
        if s not in ('training','testing') or (v in splits and splits[v] != s):
            raise ValueError(f'Inconsistent split: {r}')
        splits[v] = s
        if v not in inv['videos'] or not 1 <= r['start'] <= r['end'] <= inv['videos'][v]['frames']:
            raise ValueError(f'Invalid aligned interval: {r}')
    if set(splits) != set(inv['videos']):
        raise ValueError('Manifest/inventory video IDs differ')
    # root = Path(inv['frames_root']).resolve()
    root = Path(args.frames).resolve()
    model = Path(args.model).resolve()
    script = Path(__file__).resolve().parent / '02_extract_landmarks.py'
    out = Path(args.out).resolve()
    if not model.is_file() or not script.is_file() or not root.is_dir():
        raise SystemExit('Missing model, canonical extractor, or frame root; check project paths.')
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    skipped = 0
    for vid, row in sorted(inv['videos'].items(), key=lambda pair: (splits[pair[0]] != 'training', pair[0])):
        if args.split != 'all' and splits[vid] != {'train':'training','test':'testing'}[args.split]:
            continue
        n = int(row['frames'])
        dest = out / (vid + '.npz')
        if dest.exists():
            check_cache(dest, n)
            skipped += 1
            continue
        folder = root / row['folder']
        if not folder.is_dir():
            raise ValueError(f'Missing canonical frames: {folder}')
        jobs.append((str(script), str(folder), vid, n, str(model), str(dest)))
    remaining = len(jobs)
    remaining_frames = sum(j[3] for j in jobs)
    if args.limit:
        jobs = jobs[:args.limit]
    print(f'Visible CPUs: {cpus} | workers: {args.workers} | split: {args.split} | verified existing: {skipped} | new this run: {len(jobs)} / {remaining}', flush=True)
    if not jobs:
        print('Nothing to extract.'); return
    start = time.monotonic()
    done = frames = valid = 0
    # Spawn independent MediaPipe instances; do not fork an initialized EGL runtime.
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
        # Keep only workers jobs in flight so a failure does not queue the whole dataset.
        iterator = iter(jobs)
        futures = {pool.submit(worker, j) for j in [next(iterator, None) for _ in range(args.workers)] if j is not None}
        while futures:
            future = next(as_completed(futures))
            futures.remove(future)
            vid, n, good, seconds = future.result()
            done += 1; frames += n; valid += good
            elapsed = time.monotonic() - start
            print(f'[{done}/{len(jobs)}] DONE {vid} | {n} frames | detection={good/n:.2%} | video={seconds:.1f}s | aggregate={frames/elapsed:.2f} FPS', flush=True)
            job = next(iterator, None)
            if job is not None:
                futures.add(pool.submit(worker, job))
    elapsed = time.monotonic() - start
    print(f'PASS: new videos={done}, frames={frames}, wall={elapsed:.2f}s, aggregate FPS={frames/elapsed:.2f}, detection={valid/frames:.2%}', flush=True)
    if remaining > done:
        print(f'Remaining in selected split: {remaining-done} videos, {remaining_frames-frames} frames. Rerun to resume.', flush=True)

if __name__ == '__main__':
    main()
