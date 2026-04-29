import torch
import torch.nn.functional as F
import cv2, os, pickle
import numpy as np
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1
from collections import defaultdict

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    print("pillow-heif not found — HEIC files will be skipped. Run: pip install pillow-heif")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using: {device}")

# MTCNN for training: keep only the primary (largest) face per image
mtcnn = MTCNN(keep_all=False, select_largest=True, device=device,
              min_face_size=30, post_process=False)

# Haar fallback for photos where MTCNN confidence is too low
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

model = InceptionResnetV1(pretrained='vggface2').eval().to(device)
model = model.half()


def preprocess_face(face_bgr):
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(face_rgb).resize((160, 160))
    t = torch.tensor(np.array(pil)).permute(2, 0, 1).float()
    t = (t - 127.5) / 128.0
    return t.unsqueeze(0).to(device).half()


def extract_face(img_bgr):
    """Try MTCNN first (more accurate), fall back to Haar Cascade."""
    h, w = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)

    try:
        boxes, probs = mtcnn.detect(pil_img)
        if boxes is not None and probs[0] > 0.8:
            x1 = max(0, int(boxes[0][0]))
            y1 = max(0, int(boxes[0][1]))
            x2 = min(w, int(boxes[0][2]))
            y2 = min(h, int(boxes[0][3]))
            crop = img_bgr[y1:y2, x1:x2]
            if crop.size > 0:
                return crop
    except Exception:
        pass

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
    if len(faces) > 0:
        x, y, fw, fh = faces[0]
        return img_bgr[y:y + fh, x:x + fw]
    return None


person_embs = defaultdict(list)

for person_name in sorted(os.listdir("known_faces")):
    folder = os.path.join("known_faces", person_name)
    if not os.path.isdir(folder):
        continue
    photos = [f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.heic', '.heif'))]
    print(f"\nTraining '{person_name}': {len(photos)} photos")
    ok = 0
    for photo in photos:
        try:
            # PIL handles HEIC; convert to BGR numpy for OpenCV
            pil_img = Image.open(os.path.join(folder, photo)).convert('RGB')
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            if img is None:
                continue
            crop = extract_face(img)
            if crop is None or crop.size == 0:
                print(f"  No face: {photo}")
                continue
            t = preprocess_face(crop)
            with torch.no_grad():
                emb = model(t)
            person_embs[person_name].append(emb.cpu().float())
            ok += 1
        except Exception as e:
            print(f"  Error {photo}: {e}")
    print(f"  {ok}/{len(photos)} faces extracted")

# Compute one centroid per person (mean of all embeddings, L2-normalized)
centroids, names = [], []
for name, embs in person_embs.items():
    if not embs:
        print(f"Warning: no usable faces for '{name}', skipping")
        continue
    stack = torch.cat(embs, dim=0)           # (N, 512)
    centroid = F.normalize(stack.mean(dim=0, keepdim=True), dim=1)  # (1, 512)
    centroids.append(centroid)
    names.append(name)
    print(f"Centroid '{name}': built from {len(embs)} samples")

with open("face_model.pkl", "wb") as f:
    pickle.dump({
        "centroids": centroids,
        "names": names,
        "gallery": dict(person_embs),   # all individual embeddings for nearest-neighbor matching
    }, f)

print(f"\nDone! Saved {len(names)} person(s): {names}")
