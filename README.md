# AI Security System

Real-time surveillance system using deep learning for multi-person face recognition and suspicious activity detection.

## Features

- **Multi-person face recognition** — MTCNN detects all faces in a frame simultaneously; FaceNet (InceptionResnetV1 / VGGFace2) generates embeddings matched via cosine similarity
- **Activity detection** — MediaPipe Pose classifies body posture: hands raised, crouching, running
- **Threaded inference** — background worker processes every frame so the display loop never blocks
- **Hardware alerts** — Arduino-controlled buzzer + LED indicators respond to ALERT / WARN / SAFE states
- **Auto screenshot** — saves timestamped captures on intruder or suspicious activity detection

## Tech Stack

| Layer | Tools |
|---|---|
| Face detection | MTCNN (facenet-pytorch) |
| Face recognition | InceptionResnetV1, VGGFace2, cosine similarity |
| Pose estimation | MediaPipe Pose |
| Deep learning | PyTorch, CUDA |
| Vision | OpenCV |
| Hardware | Arduino (C), serial communication |
| Camera | DroidCam IP stream |

## Project Structure

```
security_project/
├── security.py        # main loop — detection, recognition, alerts
├── train_faces.py     # build face database from collected photos
├── collect_faces.py   # enroll a new person (auto or manual capture)
├── buzzer_LED/        # Arduino firmware for physical alert indicators
└── known_faces/       # training photos (not tracked in git)
```

## Setup

```bash
pip install torch torchvision facenet-pytorch mediapipe opencv-python pillow
```

### Enroll an authorized person

```bash
python collect_faces.py <name>
# SPACE = manual capture | A = toggle auto-capture | Q = quit
```

### Train the face model

```bash
python train_faces.py
```

### Run the system

```bash
python security.py
```

Press `Q` to quit.

## How It Works

1. **Enrollment** — `collect_faces.py` captures 75 photos; `train_faces.py` extracts FaceNet embeddings and computes a per-person centroid vector stored in `face_model.pkl`
2. **Detection** — MTCNN locates all faces each frame; each crop is embedded and matched against stored centroids (threshold: cosine sim ≥ 0.70)
3. **Activity** — MediaPipe Pose estimates body landmarks; the detected pose is assigned to the nearest face by nose-to-center proximity
4. **Alerts** — status escalates to ALERT on unknown face or suspicious posture, WARN on running; Arduino receives serial command and triggers buzzer/LED accordingly

## Status Labels

| Label | Meaning |
|---|---|
| `OK: <name>` | recognized person |
| `INTRUDER` | unrecognized face |
| `SUS: hands up` | hands raised above shoulders |
| `SUS: crouching` | crouching posture detected |
| `WARN: running` | asymmetrical shoulder tilt |
