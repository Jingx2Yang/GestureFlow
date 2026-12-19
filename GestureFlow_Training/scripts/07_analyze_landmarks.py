"""GestureFlow training-set diagnostics. No test-set landmarks are loaded.
Run from the project root: python scripts/10_analyze_landmarks.py
All segment indices are 1-based inclusive. No data are modified.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SOURCE = 'original_ipn_hand_320x240_frames'
CLASSES = ['D0X', 'B0A', 'B0B'] + [f'G{i:02d}' for i in range(1, 12)]

def max_missing_run(mask):
    m = np.r_[False, ~mask, False].astype(np.int8)
    starts = np.flatnonzero(np.diff(m) == 1)
    ends = np.flatnonzero(np.diff(m) == -1)
    return int(np.max(ends-starts)) if len(starts) else 0

def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def write_csv(path, rows):
    if not rows:
        raise ValueError(f'No records for {path}')
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', default='data/segments_aligned.json')
    p.add_argument('--inventory', default='data/frame_inventory.json')
    p.add_argument('--landmarks', default='data/landmarks')
    p.add_argument('--out', default='runs/data_quality')
    p.add_argument('--allow-partial', action='store_true', help='Synthetic tests only')
    a = p.parse_args()
    manifest, inv = read_json(a.manifest), read_json(a.inventory)
    if not inv.get('verified') or inv.get('source') != SOURCE:
        raise ValueError('Invalid inventory source')
    grouped, splits = defaultdict(list), {}
    for row in manifest['segments']:
        vid, split = row['video'], row['split']
        if split not in ('training', 'testing') or (vid in splits and splits[vid] != split):
            raise ValueError(f'Invalid video split: {row}')
        splits[vid] = split
        if row['label'] not in CLASSES or not 1 <= row['start'] <= row['end'] <= inv['videos'][vid]['frames']:
            raise ValueError(f'Invalid segment: {row}')
        if split == 'training':
            grouped[vid].append(row)
    if set(splits) != set(inv['videos']):
        raise ValueError('Manifest/inventory mismatch')
    if not a.allow_partial and (len(grouped) != 148 or len(splits) != 200):
        raise ValueError('Expected full official train/test video lists')
    segments, videos = [], []
    for vid, rows in sorted(grouped.items()):
        n = int(inv['videos'][vid]['frames'])
        with np.load(Path(a.landmarks) / f'{vid}.npz', allow_pickle=False) as z:
            if str(z['source_timeline'].item()) != SOURCE or z['mask'].shape != (n,) or z['landmarks'].shape != (n, 21, 3):
                raise ValueError(f'Invalid landmark shape/timeline: {vid}')
            if not np.isin(z['mask'], [0, 1]).all():
                raise ValueError(f'Invalid mask: {vid}')
            mask = z['mask'].astype(bool)
            if not np.isfinite(z['landmarks'][mask]).all():
                raise ValueError(f'Nonfinite detected landmarks: {vid}')
            fps = float(z['fps'].item())
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError(f'Invalid FPS: {vid}')
        videos.append(dict(video=vid, frames=n, detected_frames=int(mask.sum()), detection_rate=float(mask.mean()), max_missing_frames=max_missing_run(mask)))
        previous = 0
        for r in sorted(rows, key=lambda x: x['start']):
            lo, hi = r['start'], r['end']
            if lo <= previous:
                raise ValueError(f'Overlapping segments: {vid}')
            previous = hi
            m = mask[lo-1:hi]
            segments.append(dict(video=vid, label=r['label'], start=lo, end=hi, frames=len(m), duration_sec=len(m)/fps, detected_frames=int(m.sum()), detection_rate=float(m.mean()), max_missing_frames=max_missing_run(m)))
    classes = []
    for label in CLASSES:
        rr = [r for r in segments if r['label'] == label]
        if not rr:
            if a.allow_partial: continue
            raise ValueError(f'No training segments: {label}')
        lengths = np.array([r['frames'] for r in rr])
        duration = np.array([r['duration_sec'] for r in rr])
        rates = np.array([r['detection_rate'] for r in rr])
        gaps = np.array([r['max_missing_frames'] for r in rr])
        nf = int(lengths.sum()); nd = sum(r['detected_frames'] for r in rr)
        classes.append(dict(label=label, segments=len(rr), frames=nf, detected_frames=nd, frame_detection_rate=nd/nf, mean_segment_detection_rate=float(rates.mean()), all_missing_segments=int((rates==0).sum()), segments_below_50pct=int((rates<.5).sum()), duration_p10_sec=float(np.percentile(duration,10)), duration_median_sec=float(np.median(duration)), duration_p90_sec=float(np.percentile(duration,90)), length_p10_frames=float(np.percentile(lengths,10)), length_median_frames=float(np.median(lengths)), length_p90_frames=float(np.percentile(lengths,90)), missing_run_p90_frames=float(np.percentile(gaps,90)), missing_run_max_frames=int(gaps.max())))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for name, rows in [('class_stats', classes), ('segment_stats', segments), ('video_stats', videos)]:
        write_csv(out/f'{name}.csv', rows)
    count = sum(r['frames'] for r in videos)
    detected = sum(r['detected_frames'] for r in videos)
    summary = dict(split='training', videos=len(videos), segments=len(segments), video_frames=count, frame_detection_rate=detected/count, mean_video_detection_rate=float(np.mean([r['detection_rate'] for r in videos])), classes=classes)
    (out/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'TRAIN ONLY | videos={len(videos)} | segments={len(segments)} | frames={count} | detection={detected/count:.2%}')
    print(f'{"class":<6}{"samples":>8}{"detected":>11}{"<50%":>8}{"zero":>7}{"p10/med/p90 frames":>25}{"gap p90":>10}')
    for r in classes:
        lens = '/'.join(f'{r[k]:.0f}' for k in ['length_p10_frames','length_median_frames','length_p90_frames'])
        print(f"{r['label']:<6}{r['segments']:>8}{r['frame_detection_rate']:>10.1%}{r['segments_below_50pct']:>8}{r['all_missing_segments']:>7}{lens:>25}{r['missing_run_p90_frames']:>10.1f}")
    labels = [r['label'] for r in classes]
    x = np.arange(len(labels))
    def bar(values, ylabel, title, filename, ymax=None):
        fig, ax = plt.subplots(figsize=(10, 4.7))
        ax.bar(x, values); ax.set_xticks(x, labels); ax.set_ylabel(ylabel); ax.set_title(title)
        if ymax: ax.set_ylim(0,ymax)
        ax.grid(axis='y', alpha=.2); fig.tight_layout(); fig.savefig(out/filename, dpi=180); plt.close(fig)
    bar([r['segments'] for r in classes], 'Segments', 'Training set: class distribution', 'class_distribution.png')
    bar([100*r['frame_detection_rate'] for r in classes], 'Detected frames (%)', 'Training set: hand landmark coverage by class', 'detection_by_class.png', 105)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot([[r['frames'] for r in segments if r['label']==label] for label in labels], showfliers=False)
    ax.set_xticks(np.arange(1,len(labels)+1), labels); ax.set_yscale('log'); ax.set_ylabel('Segment length (frames, log scale)'); ax.set_title('Training set: gesture duration'); ax.grid(axis='y', alpha=.2)
    fig.tight_layout(); fig.savefig(out/'duration_by_class.png', dpi=180); plt.close(fig)
    bar([r['missing_run_p90_frames'] for r in classes], 'Frames', 'Training set: 90th percentile of longest missing run per segment', 'missing_run_by_class.png')
    print('SAVED:', out, '| 3 CSVs, summary.json, 4 PNGs')

if __name__ == '__main__':
    main()
