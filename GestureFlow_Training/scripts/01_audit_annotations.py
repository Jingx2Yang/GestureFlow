"""Strict adapter for the *original* IPN Hand annotation release.

Official files (as observed in the user's dataset):
  Annot_List.txt: video,label,id,t_start,t_end,frames (header + CSV rows)
  Video_TrainList.txt / Video_TestList.txt: VIDEO_ID FRAME_COUNT (whitespace)
  classIdx.txt: id,label (header + CSV rows)

Output: data/segments.json for the pre-existing GestureFlow training pipeline.
"""
import argparse
import collections
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gestureflow.common import CLASSES, CLASS_TO_ID, video_key, write_json


def read_split_list(path):
    if not path.is_file():
        raise ValueError(f"Required official split list not found: {path}")
    result = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(f"{path.name}:{line_no}: expected VIDEO_ID FRAME_COUNT, got {line!r}")
        vid = video_key(parts[0])
        try:
            frames = int(parts[1])
        except ValueError as exc:
            raise ValueError(f"{path.name}:{line_no}: invalid frame count: {parts[1]}") from exc
        if frames <= 0 or vid in result:
            raise ValueError(f"{path.name}:{line_no}: invalid or duplicate video entry: {line!r}")
        result[vid] = frames
    if not result:
        raise ValueError(f"Empty video split list: {path}")
    return result


def parse_classes(path):
    if not path.is_file():
        raise ValueError(f"Missing original classIdx.txt: {path}")
    found = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or set(reader.fieldnames) != {"id", "label"}:
            raise ValueError(f"classIdx.txt columns incorrect: {reader.fieldnames}")
        for row in reader:
            code = row["label"].strip().upper()
            number = int(row["id"])
            if code in found:
                raise ValueError(f"Duplicate class: {code}")
            found[code] = number
    expected = {name: idx + 1 for idx, name in enumerate(CLASSES)}
    if found != expected:
        raise ValueError(f"Class file differs from original 14 classes: {found}")
    return found


def parse_segments(path, video_split, video_frames, class_ids):
    if not path.is_file():
        raise ValueError(f"Missing Annot_List.txt: {path}")
    expected_columns = ["video", "label", "id", "t_start", "t_end", "frames"]
    result = []
    duplicates = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != expected_columns:
            raise ValueError(
                f"Annot_List.txt format mismatch: {reader.fieldnames!r}; "
                f"expected {expected_columns!r}. Please inspect original files."
            )
        for line_no, item in enumerate(reader, 2):
            try:
                vid = video_key(item["video"].strip())
                label = item["label"].strip().upper()
                number = int(item["id"])
                start = int(item["t_start"])
                end = int(item["t_end"])
                length = int(item["frames"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Bad annotation row {line_no}: {item}") from exc
            if label not in CLASS_TO_ID or number != class_ids[label]:
                raise ValueError(f"Row {line_no}: incorrect (label,id) pair {label},{number}")
            if vid not in video_split:
                raise ValueError(f"Row {line_no}: video {vid} not in official train/test lists")
            if not (1 <= start <= end and end - start + 1 == length):
                raise ValueError(f"Row {line_no}: invalid 1-based inclusive interval: {item}")
            if end > video_frames[vid]:
                raise ValueError(
                    f"Row {line_no}: annotation end {end} exceeds official list "
                    f"frame count {video_frames[vid]} for {vid}; do not silently clip"
                )
            k = (vid, start, end, label)
            if k in duplicates:
                raise ValueError(f"Row {line_no}: duplicated annotation: {k}")
            duplicates.add(k)
            result.append({"video": vid, "label": label, "start": start,
                           "end": end, "split": video_split[vid]})
    return result


def inspect_video_headers(videos_root, official_frames, *, enabled=True):
    all_paths = [p for p in videos_root.rglob("*") if p.is_file()
                 and p.suffix.lower() in (".avi", ".mp4", ".mov", ".mkv")]
    found = {}
    for p in all_paths:
        vid = video_key(p.stem)
        if vid in found:
            raise ValueError(f"Duplicate decoded video ID: {vid}: {found[vid]} and {p}")
        found[vid] = p
    missing = sorted(set(official_frames) - set(found))
    extra = sorted(set(found) - set(official_frames))
    print(f"Decoded video files: {len(found)} | missing expected: {len(missing)} | extras: {len(extra)}")
    if missing:
        print("Missing examples:", missing[:8])
        raise ValueError("Some officially listed videos are not present")
    if extra:
        print("Extra examples:", extra[:8])
        raise ValueError("Found extra video files that are not in official split lists")
    if not enabled:
        print("OpenCV video header inspection skipped as requested.")
        return []
    import cv2
    mismatches = []
    failures = []
    for vid, p in sorted(found.items()):
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            failures.append(vid)
        else:
            decoded = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            reported = official_frames[vid]
            if decoded != reported:
                mismatches.append({"video": vid, "split_file_frames": reported,
                                   "opencv_header_frames": decoded,
                                   "delta": decoded - reported})
        cap.release()
    if failures:
        raise ValueError(f"Failed to open AVI files: {failures[:12]}")
    print(f"OpenCV vs official split-list frame counts: "
          f"{len(mismatches)} / {len(found)} discrepancies")
    for item in sorted(mismatches, key=lambda x: abs(x["delta"]), reverse=True)[:10]:
        print("  FRAME COUNT DIFF:", item)
    if mismatches:
        print("WARNING: Differences may reflect source/decoder frame indexing. "
              "DO NOT assume the annotation time axis matches raw AVI frames; "
              "manually inspect multiple labeled clips before extracting the full dataset.")
    return mismatches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", default="data/raw/annotations")
    parser.add_argument("--videos", default="data/raw/videos")
    parser.add_argument("--out", default="data/segments.json")
    parser.add_argument("--report", default="data/annotation_audit.json")
    parser.add_argument("--allow-partial", action="store_true", help="Synthetic test data only; never for official training")
    parser.add_argument("--skip-video-probe", action="store_true", help="Skip OpenCV video header count comparison")
    a = parser.parse_args()
    try:
        annotation_dir = Path(a.annotations)
        train = read_split_list(annotation_dir / "Video_TrainList.txt")
        test = read_split_list(annotation_dir / "Video_TestList.txt")
        both = sorted(set(train) & set(test))
        if both:
            raise ValueError(f"Train/test video overlap: {both[:10]}")
        split = {v: "training" for v in train}
        split.update({v: "testing" for v in test})
        official_frames = {**train, **test}
        class_ids = parse_classes(annotation_dir / "classIdx.txt")
        rows = parse_segments(annotation_dir / "Annot_List.txt", split, official_frames, class_ids)
        used = {r["video"] for r in rows}
        unannotated = sorted(set(split) - used)
        if unannotated:
            raise ValueError(f"Split-listed video(s) with zero annotated segments: {unannotated[:10]}")
        if not a.allow_partial and (len(train) != 148 or len(test) != 52 or len(rows) != 5649):
            raise ValueError(
                f"Full original IPN Hand expected 148 train / 52 test videos and 5649 segments; "
                f"found {len(train)} / {len(test)} / {len(rows)}. Please inspect source data."
            )
        # Flag overlapping segment windows. Touching inclusive intervals are OK only at end+1.
        overlapping = []
        grouped = collections.defaultdict(list)
        for r in rows:
            grouped[r["video"]].append(r)
        for vid, segments in grouped.items():
            segments.sort(key=lambda r: r["start"])
            for x, y in zip(segments, segments[1:]):
                if x["end"] >= y["start"]:
                    overlapping.append((vid, x, y))
        if overlapping:
            raise ValueError(f"Overlapping official segments (first): {overlapping[:2]}")
        mismatch = inspect_video_headers(Path(a.videos), official_frames, enabled=not a.skip_video_probe)
        rows.sort(key=lambda r: (r["video"], r["start"]))
        labels = dict(sorted(collections.Counter(r["label"] for r in rows).items()))
        summary = {"source": "Original IPN Hand (not HandS)", "video_count": len(split),
                   "train_videos": len(train), "test_videos": len(test),
                   "segments": len(rows), "classes": labels,
                   "frame_count_mismatches": mismatch,
                   "frame_alignment_verified": False}
        print("Annotated segments:", len(rows), "labels:", labels)
        print("Train/test videos:", len(train), len(test))
        write_json(a.out, {"source": "IPN Hand original", "classes": CLASSES, "segments": rows})
        write_json(a.report, summary)
        print("SAVED:", a.out, "and", a.report)
        print("IMPORTANT: numeric validation does NOT prove annotation-to-AVI frame alignment.")
    except (OSError, ValueError) as exc:
        print("ANNOTATION AUDIT FAILED:", exc, file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
