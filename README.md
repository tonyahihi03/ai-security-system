# AI Security System

Real-time surveillance system using deep learning for multi-person face recognition.

## Features

- **Multi-person face recognition** — MTCNN detects all faces simultaneously; FaceNet (InceptionResnetV1 / VGGFace2) generates embeddings matched via nearest-neighbor gallery search
- **Angle-robust recognition** — gallery stores embeddings from frontal, left, and right captures so side-profile views are handled correctly
- **Threaded inference** — background worker processes every frame so the display loop never blocks
- **Temporal smoothing** — requires consistent detection over a rolling window before triggering an alert, eliminating single-frame false positives
- **Hardware alerts** — Arduino-controlled buzzer + LED indicators respond to ALERT / SAFE states
- **Auto screenshot** — saves timestamped captures on intruder detection

## Tech Stack

| Layer | Tools |
|---|---|
| Face detection | MTCNN (facenet-pytorch) |
| Face recognition | InceptionResnetV1, VGGFace2, cosine similarity |
| Deep learning | PyTorch, CUDA |
| Vision | OpenCV |
| Hardware | Arduino (C), serial communication |
| Camera | DroidCam IP stream |

## Project Structure

```
security_project/
├── security.py        # main loop — detection, recognition, alerts
├── train_faces.py     # build face database from collected photos
├── collect_faces.py   # enroll a new person (guided 3-angle capture)
├── buzzer_LED/        # Arduino firmware for physical alert indicators
└── known_faces/       # training photos (not tracked in git)
```

## Setup

```bash
pip install torch torchvision facenet-pytorch opencv-python pillow pillow-heif
```

### Enroll an authorized person

```bash
python collect_faces.py <name>
```

Guided capture across 3 phases — face forward, turn left, turn right — so recognition stays accurate at different angles. Press `A` for auto-capture, `SPACE` for manual, `Q` to quit.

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

1. **Enrollment** — `collect_faces.py` collects 90 photos across 3 angle phases; `train_faces.py` extracts FaceNet embeddings and saves a per-person gallery to `face_model.pkl`
2. **Detection** — MTCNN locates all faces each frame; each crop is embedded and matched against the full gallery using nearest-neighbor cosine similarity
3. **Smoothing** — raw per-frame status feeds a rolling buffer; ALERT only fires when 60%+ of the last 15 frames agree, preventing flicker
4. **Alerts** — unknown face triggers ALERT; Arduino buzzer fires with a 10-second cooldown between beeps

## On-screen Labels

| Label | Meaning |
|---|---|
| `OK: <name>` | recognized person |
| `INTRUDER` | unrecognized face |
| `ALERT` | intruder confirmed (smoothed) |
| `SAFE` | all faces recognized |
