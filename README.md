# Pull-ups Counter

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Pose%20Math-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Video%20%26%20HUD-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO26n--Pose-111F68)](https://docs.ultralytics.com/)
[![Status](https://img.shields.io/badge/Status-WIP%20Prototype-orange)](#limitations)

Real-time pull-up repetition counter built on **Ultralytics YOLO26n-Pose** (`yolo26n-pose.pt`), **PyTorch**, and **OpenCV**. It decodes video with frame-rate pacing, computes left and right elbow angles from COCO-17 keypoints, tracks `down` / `up` rep states, and renders live angle and rep overlays.

## Highlights

* **Keypoint geometry:** Extracts shoulders (`5`, `6`), elbows (`7`, `8`), and wrists (`9`, `10`) from `results[0].keypoints.xy[0]` and computes 2D elbow angles via dot product, `torch.linalg.norm`, `torch.clamp`, and `torch.acos`.
* **State-machine rep counting:** Increments `reps` on a `down -> up` transition when both elbow angles drop below `40°`, and resets to `down` above `170°`.
* **Paced playback:** Schedules `cv2.waitKey` against `time.monotonic()` and `1.0 / fps`, with `q` to quit and clean `release()` / `destroyAllWindows()` teardown.
* **On-frame HUD:** Draws skeleton overlays with `results[0].plot()`, per-elbow degree labels, and a `reps` counter tuned for vertical `480×852` footage.

## Quick Start

```bash
pip install ultralytics opencv-python torch
Place a test clip named pullups.mp4 next to the script (the prototype currently uses a hardcoded path), then run:

python main.py
```

## Limitations
No chin landmark: COCO-17 does not include a chin keypoint, so rep completion relies on elbow angles rather than chin-over-bar clearance.

Single-person & camera sensitivity: Assumes one detected person in frame; rear-view angles and occlusions can shift effective angle thresholds.

Prototype hardening: Next polish steps are guarding empty keypoints.xy frames, adding a fallback for 0 FPS, wrapping cleanup in finally, and exposing CLI flags for the video and weights paths.
