# Face Attendance Part 2

SCRFD-500M face detection on CCTV clips: motion filter (optional), annotated video, face crops, CSV.

Standalone project — not tied to `attendance_system/`.

## GitHub

**Not uploaded:** `venv/`, `models/`, `videos/*.mp4`, `outputs/` (see `.gitignore`).

After clone:

```bash
git clone <your-repo-url>
cd face_attendance_part2
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python download_models.py
# add videos to videos/ then run pipeline
```

**Push to a new repo:**

```bash
git init   # already done if you used our setup
git add .
git commit -m "Initial commit: SCRFD clip pipeline"
git branch -M main
git remote add origin https://github.com/<user>/<repo>.git
git push -u origin main
```

**InsightFace models:** `buffalo_sc` is for non-commercial research only ([InsightFace license](https://github.com/deepinsight/insightface)).

## Setup

```bash
cd face_attendance_part2
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python download_models.py
```

Models are stored locally at `models/buffalo_sc/det_500m.onnx` (not in `~/.insightface`).

## Run on videos

Put `.mp4` files in `videos/`, then:

```bash
python run_video_clip.py
```

Default: **5:40 → 6:10**, motion filter, SCRFD on every **3rd** moving frame.

```bash
# 5:40–6:10, every frame, no motion filter (full clip video with boxes on each frame)
python run_video_clip.py --video videos/NVR_ch9_main_20260515151020_20260515153559.mp4 \
  --start 5:40 --end 6:10 --no-motion --stride 1

# 5:40–6:10 with motion filter + every 3rd moving frame (faster, fewer frames)
python run_video_clip.py --video videos/NVR_ch9_main_20260515151020_20260515153559.mp4

# Entire video — full-length annotated MP4
python run_video_clip.py --full --video videos/NVR_ch9_main_20260515151020_20260515153559.mp4
```

Outputs:
- `outputs/annotated_clips/*_annotated.mp4` — video with boxes drawn (clip mode stretches playback to match wall-clock length, e.g. 30s for 5:40–6:10)
- `outputs/*_detections.csv` — one row per face (includes `crop_path`)
- `outputs/face_crops/<clip_name>/` — **JPEG face crop per detection** for visual review

Example crop filename: `t358.39_f1759_face00_score0.85.jpg` (time, frame, face index, score).

## Layout

```
face_attendance_part2/
├── download_models.py    # download SCRFD into models/
├── motion_filter.py      # OpenCV motion gate
├── run_video_clip.py     # main pipeline
├── models/buffalo_sc/    # after download_models.py
├── videos/               # input CCTV clips
└── outputs/
    ├── annotated_clips/
    ├── face_crops/       # one JPG per detected face
    └── *_detections.csv
```
