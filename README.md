# Add-on demo scripts for MMPose

This README documents **four optional Python scripts** in this folder that extend a standard [OpenMMLab MMPose](https://github.com/open-mmlab/mmpose) checkout. They are **not** part of the upstream repository; you copy them into your clone after installation. All inference still uses the **same official configs, checkpoints, and APIs** as the rest of MMPose.

---

## Table of contents

1. [Step-by-step setup](#step-by-step-setup)
2. [What each file does](#what-each-file-does)
3. [Default models](#default-models)
4. [How the pieces fit together](#how-the-pieces-fit-together)
5. [Running the scripts](#running-the-scripts)
6. [Prerequisites](#prerequisites)

---

## Step-by-step setup

1. **Clone the official repository** (use the branch or tag that matches your environment; `main` is typical):

   ```bash
   git clone https://github.com/open-mmlab/mmpose.git
   cd mmpose
   ```

2. **Create a Python environment** and install MMPose and its dependencies following the [official installation guide](https://mmpose.readthedocs.io/en/latest/installation.html) (MMEngine, MMCV, MMDet as required by your configs).

3. **Copy the four add-on files** into the `demo/` directory of your clone, replacing any older copies if you refresh them:

   - `demo/skeleton_only_demo.py`
   - `demo/batch_skeleton_only.py`
   - `demo/batch_video_pose.py`
   - `demo/convert_videos_to_h264.py`

4. **Optional — local FFmpeg** (only for `convert_videos_to_h264.py`): if you place static `ffmpeg` and `ffprobe` binaries under `<repo_root>/bin/`, the converter will use them; otherwise it falls back to `ffmpeg` / `ffprobe` on your `PATH`.

5. **Run from the repository root** (`mmpose/`), where both `demo/` and `configs/` are visible, unless a command explicitly says otherwise.

---

## What each file does

| File | Role | Why it is useful |
|------|------|------------------|
| **`skeleton_only_demo.py`** | Core **single-video** (or webcam) demo: person detection → **NMS-filtered bboxes** (same logic as `topdown_demo_with_mmdet.py`) → top-down whole-body pose → render keypoints and limbs on a **chosen canvas** (solid black, solid white, or full frame). Optional JSON export per run. | Stock demos often overlay on the raw frame only. This script supports **skeleton-only exports** (no person texture) for privacy or cleaner sign-language / motion clips, plus **white canvas** and **near-white color remapping** so palette entries designed for black backgrounds stay visible. Detection behaviour matches the official top-down demo by default (**`det_cat_id` + `bbox_thr` + NMS**). |
| **`batch_skeleton_only.py`** | **Batch** wrapper: scans a folder for videos (default `*.mp4`) and invokes `skeleton_only_demo.py` for each file with shared model paths and visualization options. | Automates the skeleton pipeline for datasets without writing shell loops. |
| **`batch_video_pose.py`** | **Batch** wrapper around the upstream script **`demo/topdown_demo_with_mmdet.py`**: runs whole-body pose, saves **per-video JSON** predictions, and by default **deletes** the rendered MP4 to save disk space unless you opt in to keep it. | Efficient when you need **structured predictions** (e.g. training features, evaluation) rather than skeleton-only aesthetics. |
| **`convert_videos_to_h264.py`** | Standalone **batch transcoding** to H.264 (AAC audio) via FFmpeg, with optional codec checks and naming suffixes. | Some codecs break OpenCV `VideoCapture` or players; normalizing to H.264 avoids decode issues **before** running pose demos. |

**Independence:** `convert_videos_to_h264.py` does **not** call the other three. `batch_video_pose.py` depends only on **upstream** `topdown_demo_with_mmdet.py`. `batch_skeleton_only.py` depends on **`skeleton_only_demo.py`** (both are add-ons).

---

## Default models

All three inference-related scripts default to the same **two-stage** setup (paths relative to repo root):

| Stage | Component | Config (default) | Checkpoint (default) |
|-------|-----------|------------------|----------------------|
| **Person detector** | RTMDet-M (COCO + Objects365 person) | `demo/mmdetection_cfg/rtmdet_m_640-8xb32_coco-person.py` | `https://download.openmmlab.com/mmpose/v1/projects/rtmpose/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth` |
| **2D whole-body pose** | RTMPose-M (SimCC, COCO-WholeBody, 256×192) | `configs/wholebody_2d_keypoint/rtmpose/coco-wholebody/rtmpose-m_8xb64-270e_coco-wholebody-256x192.py` | `https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-coco-wholebody_pt-aic-coco_270e-256x192-cd5e845c_20230123.pth` |

Override with `--detector-config`, `--detector-checkpoint`, `--pose-config`, and `--pose-checkpoint` where supported.

---

## How the pieces fit together

```mermaid
flowchart TB
  subgraph addon [Add-on scripts]
    SK[skeleton_only_demo.py]
    BS[batch_skeleton_only.py]
    BV[batch_video_pose.py]
    CV[convert_videos_to_h264.py]
  end
  subgraph upstream [Upstream MMPose]
    TD[topdown_demo_with_mmdet.py]
    APIs[MMPose / MMDet APIs]
  end
  CV -.->|optional preprocess| VIDS[Videos on disk]
  VIDS --> BS
  BS -->|subprocess per video| SK
  SK --> APIs
  VIDS --> BV
  BV -->|subprocess per video| TD
  TD --> APIs
```

- **Upstream** provides models, configs, `topdown_demo_with_mmdet.py`, and libraries. The add-ons are thin **workflow layers** (batching, subprocess calls, canvas choice, transcoding).
- **`skeleton_only_demo.py`** uses the same detector and pose model initialization as other demos, and the **same bbox post-processing as `topdown_demo_with_mmdet.py`** (score filter, **`--det-cat-id`**, **`--nms-thr`**) before `inference_topdown`. On top of that it customizes **what image is drawn on** (black / white / original frame) and optional **palette adjustment** on white canvas.

---

## Running the scripts

Unless noted, run commands from the **MMPose repository root**.

### 1. `skeleton_only_demo.py` (single video or webcam)

**Positional arguments:** `det_config` `det_checkpoint` `pose_config` `pose_checkpoint`

**Background modes** (mutually exclusive):

- `--black-background` — skeleton only on **black** canvas (default if none specified).
- `--white-background` — skeleton only on **white** canvas (no person pixels). Near-white keypoint/link colors from the dataset palette are **automatically remapped** to black (BGR `0,0,0`) so limbs remain visible.
- `--original-background` — skeleton **overlaid on the full video** (person remains visible).

**White-canvas palette tuning:**

- `--near-white-bgr-threshold T` — if all BGR channels are ≥ `T` (default `250`), replace that color (default black).
- `--near-white-replacement-bgr B G R` — custom BGR replacement triple.
- `--keep-near-white-colors` — disable remapping (restore stock palette on white).

**Detection → pose (aligned with `topdown_demo_with_mmdet.py`):**

After `inference_detector`, boxes are built as `[x1, y1, x2, y2, score]`, filtered by class and score, then **non-maximum suppression** is applied before pose. Defaults match the upstream demo.

- `--bbox-thr` — minimum detection score (default `0.3`).
- `--det-cat-id` — detector class id to keep (default `0`, person for typical COCO-style person detectors).
- `--nms-thr` — IoU threshold for bbox NMS (default `0.3`). Lower = more aggressive suppression of overlapping boxes.

**Other useful flags:**

- `--input` — video path or `webcam`
- `--output-root` — directory for output; the video file name is **`{basename(input)}`** (e.g. `clip.mp4` → `output_root/clip.mp4`)
- `--save-predictions` — write `results_{stem}.json` under `--output-root`
- `--device` — e.g. `cuda:0` or `cpu`
- `--radius`, `--thickness`, `--kpt-thr`, `--draw-bbox`, `--draw-heatmap`, `--skeleton-style` (`mmpose` | `openpose`)

**Example (white canvas, GPU):**

```bash
python demo/skeleton_only_demo.py \
  demo/mmdetection_cfg/rtmdet_m_640-8xb32_coco-person.py \
  https://download.openmmlab.com/mmpose/v1/projects/rtmpose/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth \
  configs/wholebody_2d_keypoint/rtmpose/coco-wholebody/rtmpose-m_8xb64-270e_coco-wholebody-256x192.py \
  https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-coco-wholebody_pt-aic-coco_270e-256x192-cd5e845c_20230123.pth \
  --input /path/to/video.mp4 \
  --output-root vis_results/out \
  --white-background \
  --device cuda:0
```

To get a **custom output filename**, rename the file after the run or symlink/copy the input to the desired basename first—the script does not accept a separate output filename.

---

### 2. `batch_skeleton_only.py` (folder of videos)

```text
python demo/batch_skeleton_only.py <input_dir> [options]
```

**Notable options:**

- `--output-dir` (default `vis_results/batch_skeleton`)
- `--pattern` (default `*.mp4`)
- `--skeleton-bg` — `black` | `white` | `original` (passed through to `skeleton_only_demo.py`)
- `--det-cat-id` (default `0`), `--nms-thr` (default `0.3`) — forwarded to `skeleton_only_demo.py` (same meaning as top-down demo)
- `--save-predictions`, `--draw-bbox`, `--device`, `--radius`, `--thickness`, `--kpt-thr`
- Same detector/pose `--*-config` / `--*-checkpoint` overrides as in the single-file script

**Example:**

```bash
python demo/batch_skeleton_only.py /path/to/videos \
  --output-dir vis_results/batch_run \
  --skeleton-bg white \
  --save-predictions \
  --device cuda:0
```

---

### 3. `batch_video_pose.py` (folder → JSON, optional MP4)

Wraps **`demo/topdown_demo_with_mmdet.py`**. By default it **keeps** the JSON and **removes** the rendered MP4 unless you pass `--save-video`.

```bash
python demo/batch_video_pose.py /path/to/videos \
  --output-dir vis_results/batch_wholebody \
  --device cuda:0
```

- `--save-video` — keep `{stem}.mp4` in the output directory.
- `--draw-heatmap` — forwarded to the top-down demo.

Each successful run produces `{stem}.json` (renamed from `results_{stem}.json`).

---

### 4. `convert_videos_to_h264.py` (folder transcoding)

```bash
python demo/convert_videos_to_h264.py /path/to/videos \
  --output-dir /path/to/output \
  --suffix _h264 \
  --crf 23 \
  --preset medium
```

Useful flags:

- `--check-codec` — skip files that are already H.264/AVC
- `--overwrite` — overwrite existing outputs
- `--replace` — **destructive**: replace originals after conversion (use with care)

---

## Prerequisites

- **MMPose** environment with **MMDet** available for the RTMDet config used above.
- **GPU** recommended for real-time or long batches (`--device cuda:0`).
- **FFmpeg** on `PATH`, or binaries under `<repo_root>/bin/ffmpeg` and `bin/ffprobe`, for `convert_videos_to_h264.py`.

---

## Summary

These four files are **drop-in additions** to a normal MMPose clone. They do not fork the framework: they orchestrate **official models and demos** for batch video workflows, skeleton-only rendering with flexible backgrounds, and optional transcoding. **`skeleton_only_demo.py` uses the same bbox filtering and NMS defaults as `topdown_demo_with_mmdet.py`**, so duplicate detections are suppressed before pose in the same way as the stock top-down demo. Keep them under `demo/` and update them whenever you upgrade MMPose, checking for API or path changes in new releases.
