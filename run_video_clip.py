#!/usr/bin/env python3
"""
Process videos in videos/ for a time window (default 5:40–6:10):
  1. Optional motion filter (off with --no-motion)
  2. Run SCRFD-500M every Nth frame (--stride 1 = every frame)
  3. Save annotated video + detection CSV + face crop JPEGs under outputs/

Setup:
  pip install -r requirements.txt
  python download_models.py
  python run_video_clip.py
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from motion_filter import MotionFilter, MotionFilterConfig

ROOT = Path(__file__).resolve().parent
VIDEOS_DIR = ROOT / "videos"
OUTPUTS_DIR = ROOT / "outputs"
ANNOTATED_DIR = OUTPUTS_DIR / "annotated_clips"
CROPS_DIR = OUTPUTS_DIR / "face_crops"
FACE_CROP_PADDING = 0.15
DETECTOR_ONNX = ROOT / "models" / "buffalo_sc" / "det_500m.onnx"
DET_SIZE = 640
DET_THRESH = 0.5

ort.set_default_logger_severity(3)


def parse_time(text: str) -> float:
    text = text.strip()
    if ":" in text:
        parts = text.split(":")
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        h, m, s = parts
        return int(h) * 3600 + int(m) * 60 + float(s)
    return float(text)


def get_detector() -> "SCRFD":
    from insightface.model_zoo.scrfd import SCRFD

    if not DETECTOR_ONNX.exists():
        raise FileNotFoundError(
            f"Missing {DETECTOR_ONNX}. Run: python download_models.py"
        )
    det = SCRFD(model_file=str(DETECTOR_ONNX))
    det.prepare(ctx_id=-1, input_size=(DET_SIZE, DET_SIZE), det_thresh=DET_THRESH)
    return det


def annotate(frame: np.ndarray, bboxes, kpss) -> np.ndarray:
    out = frame.copy()
    if bboxes is None:
        return out
    for i, bb in enumerate(bboxes):
        x1, y1, x2, y2 = bb[:4].astype(int)
        score = float(bb[4]) if len(bb) > 4 else 0.0
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            out, f"{score:.2f}", (x1, max(y1 - 8, 14)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
        )
        if kpss is not None and i < len(kpss):
            for kx, ky in kpss[i].astype(int):
                cv2.circle(out, (kx, ky), 2, (0, 0, 255), -1)
    return out


def crop_face(frame: np.ndarray, bbox: np.ndarray, padding: float = FACE_CROP_PADDING) -> np.ndarray:
    """Crop face region with optional padding, clamped to image bounds."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox[:4].astype(float)
    bw, bh = x2 - x1, y2 - y1
    x1 -= bw * padding
    y1 -= bh * padding
    x2 += bw * padding
    y2 += bh * padding
    ix1 = max(0, int(round(x1)))
    iy1 = max(0, int(round(y1)))
    ix2 = min(w, int(round(x2)))
    iy2 = min(h, int(round(y2)))
    if ix2 <= ix1 or iy2 <= iy1:
        return np.empty((0, 0, 3), dtype=frame.dtype)
    return frame[iy1:iy2, ix1:ix2].copy()


def crop_filename(time_s: float, frame_idx: int, face_idx: int, score: float) -> str:
    return f"t{time_s:.2f}_f{frame_idx}_face{face_idx:02d}_score{score:.2f}.jpg"


def video_duration_s(cap: cv2.VideoCapture) -> float:
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return n / fps if fps > 0 else 0.0


def process_video(
    video_path: Path,
    detector,
    start_s: float,
    end_s: float,
    frame_stride: int,
    motion_cfg: MotionFilterConfig,
    full_timeline: bool = False,
    use_motion: bool = True,
    entire_file: bool = False,
) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_s = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / src_fps if src_fps > 0 else 0.0

    if duration_s > 0 and start_s >= duration_s:
        cap.release()
        raise ValueError(
            f"start {start_s}s is past end ({duration_s:.1f}s) for {video_path.name}"
        )

    if entire_file:
        stem = f"{video_path.stem}_full"
    else:
        stem = f"{video_path.stem}_clip_{int(start_s)}_{int(end_s)}"
    crops_dir = CROPS_DIR / stem
    crops_dir.mkdir(parents=True, exist_ok=True)
    ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
    out_video = ANNOTATED_DIR / f"{stem}_annotated.mp4"
    clip_duration_s = end_s - start_s

    rows: list[dict] = []
    written_frames: list[np.ndarray] = []
    t0 = time.time()
    frames_in_clip = 0
    moving_count = 0
    model_frames = 0
    frame_counter = 0

    cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)
    motion = MotionFilter(motion_cfg) if use_motion else None

    while cap.get(cv2.CAP_PROP_POS_MSEC) < end_s * 1000.0:
        ok, frame = cap.read()
        if not ok:
            break
        frames_in_clip += 1
        t_s = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

        run_detect = False
        if use_motion:
            if motion.is_moving(frame):
                if moving_count % frame_stride == 0:
                    run_detect = True
                moving_count += 1
        elif frame_counter % frame_stride == 0:
            run_detect = True
        frame_counter += 1

        if run_detect:
            model_frames += 1
            bboxes, kpss = detector.detect(frame)
            n_faces = 0 if bboxes is None else len(bboxes)
            for j in range(n_faces):
                bb = bboxes[j]
                score = round(float(bb[4]), 4)
                fname = crop_filename(t_s, frame_idx, j, score)
                crop_path = crops_dir / fname
                rel_crop = crop_path.relative_to(OUTPUTS_DIR)
                face_img = crop_face(frame, bb)
                if face_img.size > 0:
                    cv2.imwrite(str(crop_path), face_img)
                rows.append({
                    "video": video_path.name,
                    "time_s": round(t_s, 3),
                    "frame_idx": frame_idx,
                    "face_idx": j,
                    "score": score,
                    "x1": round(float(bb[0]), 1),
                    "y1": round(float(bb[1]), 1),
                    "x2": round(float(bb[2]), 1),
                    "y2": round(float(bb[3]), 1),
                    "crop_path": str(rel_crop),
                })
            out_frame = annotate(frame, bboxes, kpss)
        else:
            out_frame = frame

        if full_timeline or run_detect:
            written_frames.append(out_frame)

    cap.release()

    if entire_file:
        out_fps = src_fps
    elif full_timeline and clip_duration_s > 0 and written_frames:
        # NVR clips are sparse: stretch playback to wall-clock length (e.g. 30s for 5:40–6:10)
        out_fps = len(written_frames) / clip_duration_s
    else:
        out_fps = max(src_fps / max(frame_stride, 1), 2.0)

    writer = cv2.VideoWriter(
        str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h)
    )
    for out_frame in written_frames:
        writer.write(out_frame)
    writer.release()
    moving_frames = moving_count
    to_run_len = model_frames

    csv_path = OUTPUTS_DIR / f"{stem}_detections.csv"
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        if rows:
            w_csv = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w_csv.writeheader()
            w_csv.writerows(rows)
        else:
            f.write("video,time_s,frame_idx,face_idx,score,x1,y1,x2,y2,crop_path\n")

    n_crops = len(list(crops_dir.glob("*.jpg"))) if crops_dir.exists() else 0

    return {
        "video": video_path.name,
        "frames_in_clip": frames_in_clip,
        "moving_frames": moving_frames,
        "model_frames": to_run_len,
        "full_timeline": full_timeline,
        "detections": len(rows),
        "face_crops": n_crops,
        "annotated": out_video,
        "csv": csv_path,
        "crops_dir": crops_dir,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--full", action="store_true",
                        help="Process entire video; output full-length annotated MP4 at source fps")
    parser.add_argument("--start", default="5:40")
    parser.add_argument("--end", default="6:10")
    parser.add_argument("--stride", type=int, default=3,
                        help="Run detector every Nth frame (1 = no skipping)")
    parser.add_argument("--no-motion", action="store_true",
                        help="Disable motion filter; use --stride 1 for every frame in the clip")
    parser.add_argument("--min-motion-ratio", type=float, default=0.0015)
    parser.add_argument("--min-contour-area", type=float, default=400.0)
    args = parser.parse_args()

    motion_cfg = MotionFilterConfig(
        min_motion_ratio=args.min_motion_ratio,
        min_contour_area=args.min_contour_area,
    )

    if args.video:
        videos = [args.video.resolve()]
    else:
        videos = sorted(VIDEOS_DIR.glob("*.mp4"))

    if not videos:
        print(f"No videos in {VIDEOS_DIR}")
        sys.exit(1)

    detector = get_detector()
    print(f"Model: {DETECTOR_ONNX}")

    for vp in videos:
        cap_probe = cv2.VideoCapture(str(vp))
        use_motion = not args.no_motion
        if args.full:
            start_s = 0.0
            end_s = video_duration_s(cap_probe)
            full_timeline = True
            mode = f"full video (~{end_s:.0f}s)"
        else:
            start_s = parse_time(args.start)
            end_s = parse_time(args.end)
            # Clip with no motion + stride 1 → full annotated video for that window
            full_timeline = args.no_motion or args.stride == 1
            mode = f"clip {args.start} – {args.end}"
        cap_probe.release()

        motion_desc = "motion filter ON" if use_motion else "no motion filter"
        stride_desc = "every frame" if args.stride == 1 else f"every {args.stride} frames"
        video_desc = "full timeline MP4" if full_timeline else "detection frames only MP4"
        print(f"\n{mode} | {motion_desc} | {stride_desc} | {video_desc}")

        print("=" * 60)
        print(vp.name)
        try:
            stats = process_video(
                vp, detector, start_s, end_s, args.stride, motion_cfg,
                full_timeline=full_timeline, use_motion=use_motion,
                entire_file=args.full,
            )
        except ValueError as e:
            print(f"  SKIP: {e}")
            continue
        print(f"  clip frames:    {stats['frames_in_clip']}")
        print(f"  moving frames:  {stats['moving_frames']}")
        print(f"  model frames:   {stats['model_frames']}")
        print(f"  face boxes:     {stats['detections']}")
        print(f"  face crops:     {stats['face_crops']} -> {stats['crops_dir']}")
        print(f"  elapsed:        {stats['elapsed_s']}s")
        print(f"  video out:      {stats['annotated']}")
        print(f"  csv out:        {stats['csv']}")


if __name__ == "__main__":
    main()
