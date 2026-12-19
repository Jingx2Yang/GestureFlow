"""MediaPipe keypoint extraction for ORIGINAL IPN Hand's canonical 320x240 JPG frames.

IMPORTANT: This is not the raw AVI timeline. Run 07_audit_original_frames.py
first; a verified data/frame_inventory.json is mandatory.

Each video is saved atomically into data/landmarks/VIDEO_ID.npz. Rerunning skips
completed and verified videos, so platform time limits do not waste prior work.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gestureflow.common import read_json

SOURCE = 'original_ipn_hand_320x240_frames'


def extract_one(folder, video_id, num_frames, model_path, dest):
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.45,
        min_hand_presence_confidence=0.45,
        min_tracking_confidence=0.45)

    landmarks = np.empty((num_frames, 21, 3), dtype=np.float32)
    landmarks.fill(np.nan)
    mask = np.zeros(num_frames, dtype=np.uint8)
    last_ts = -1
    with vision.HandLandmarker.create_from_options(options) as detector:
        for i in range(1, num_frames + 1):
            file = folder / f'{video_id}_{i:06d}.jpg'
            if not file.is_file():
                file = file.with_suffix('.jpeg')
            frame = cv2.imread(str(file))
            if frame is None:
                raise RuntimeError(f'Missing/corrupt official frame: {file}')
            if frame.shape[:2] != (240, 320):
                raise RuntimeError(f'Unexpected frame resolution for {file}: {frame.shape}')
            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp = max(last_ts + 1, int(round((i - 1) * 1000 / 30)))
            result = detector.detect_for_video(image, timestamp)
            last_ts = timestamp
            if result.hand_landmarks:
                landmarks[i - 1] = np.asarray(
                    [[p.x, p.y, p.z] for p in result.hand_landmarks[0]], dtype=np.float32)
                mask[i - 1] = 1
            if i % 1000 == 0:
                print(f'    {video_id}: {i}/{num_frames} frames', flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix('.partial.npz')
    np.savez_compressed(temporary, landmarks=landmarks, mask=mask,
                        fps=np.float32(30.0), source_timeline=np.array(SOURCE))
    temporary.replace(dest)
    print(f'    SAVED {dest}, frames={num_frames}, hand detection={float(mask.mean()):.1%}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--frames', default='data/raw/frames')
    parser.add_argument('--inventory', default='data/frame_inventory.json')
    parser.add_argument('--model', default='assets/hand_landmarker.task')
    parser.add_argument('--out', default='data/landmarks')
    parser.add_argument('--limit', type=int, default=0, help='Max number of newly processed videos; 0 means all')
    a = parser.parse_args()
    inventory = read_json(a.inventory)
    if not inventory.get('verified') or inventory.get('source') != SOURCE:
        raise SystemExit('Unverified/mismatched frame inventory. Run scripts/07_audit_original_frames.py first.')
    model = Path(a.model).resolve()
    if not model.is_file():
        raise SystemExit('Hand Landmarker model missing. Run: python scripts/00_get_model.py')
    root = Path(a.frames).resolve()
    if not root.is_dir():
        raise SystemExit(f'Frame root not found: {root}')
    records = inventory['videos']
    out = Path(a.out)
    new, skipped = 0, 0
    for position, vid in enumerate(sorted(records), 1):
        entry = records[vid]
        count = int(entry['frames'])
        folder = root / entry['folder']
        if not folder.is_dir():
            raise SystemExit(f'Frame directory missing: {folder}')
        dest = out / f'{vid}.npz'
        if dest.exists():
            with np.load(dest, allow_pickle=False) as z:
                source = str(z['source_timeline'].item()) if 'source_timeline' in z.files else ''
                existing_count = len(z['mask'])
                landmarks_ok = tuple(z['landmarks'].shape) == (count, 21, 3)
            if source != SOURCE or existing_count != count or not landmarks_ok:
                raise SystemExit(f'Existing keypoints incompatible with canonical frames: {dest}\n'
                                 'Move old AVI-based keypoints aside before extracting. Never silently reuse them.')
            skipped += 1
            continue
        print(f'[{position}/{len(records)}] {vid}, {count} canonical JPG frames', flush=True)
        extract_one(folder, vid, count, model, dest)
        new += 1
        if a.limit and new >= a.limit:
            break
    print(f'Done. New={new}, skipped={skipped}, available={len(records)}')


if __name__ == '__main__':
    main()
