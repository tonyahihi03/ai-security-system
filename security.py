import torch
import torch.nn.functional as F
import cv2, os, winsound, pickle, threading, queue, time
import numpy as np
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1
from datetime import datetime
from collections import defaultdict, deque

# --- setup ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"device: {device}")

os.makedirs("screenshots", exist_ok=True)

mtcnn = MTCNN(
    keep_all=True, device=device, min_face_size=40,
    thresholds=[0.6, 0.7, 0.7], post_process=False, select_largest=False,
)

model = InceptionResnetV1(pretrained='vggface2').eval().to(device)
model = model.half()

with open("face_model.pkl", "rb") as f:
    data = pickle.load(f)

# Build normalized gallery tensors for fast batch matching
# gallery_tensors: {name: (N, 512) normalized tensor}
gallery_tensors = {}

if "gallery" in data:
    for name, embs in data["gallery"].items():
        stack = torch.cat(
            [e.float() if e.dim() == 2 else e.float().unsqueeze(0) for e in embs], dim=0
        )
        gallery_tensors[name] = F.normalize(stack, dim=1)
elif "centroids" in data:
    # legacy: centroid only — treat as single-entry gallery
    for centroid, name in zip(data["centroids"], data["names"]):
        c = centroid.float()
        if c.dim() == 1:
            c = c.unsqueeze(0)
        gallery_tensors[name] = F.normalize(c, dim=1)
else:
    # oldest legacy format
    person_embs = defaultdict(list)
    for emb, name in zip(data["embeddings"], data["names"]):
        person_embs[name].append(emb.float())
    for name, embs in person_embs.items():
        stack = torch.cat(embs, dim=0)
        gallery_tensors[name] = F.normalize(stack, dim=1)

print(f"persons: {list(gallery_tensors.keys())}")

# --- helpers ---
MATCH_THRESHOLD = 0.50   # cosine sim; lower = more lenient
MIN_FACE_PX     = 70     # ignore faces smaller than this (pixels)
MTCNN_CONF      = 0.92   # min MTCNN detection confidence
STATUS_BUF_N    = 15     # rolling window for status smoothing
ALERT_RATIO     = 0.60   # fraction of window that must be ALERT to trigger
BEEP_COOLDOWN   = 10.0   # min seconds between beeps

def preprocess_face(face_bgr):
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(face_rgb).resize((160, 160))
    t = torch.tensor(np.array(pil)).permute(2, 0, 1).float()
    t = (t - 127.5) / 128.0
    return t.unsqueeze(0).to(device).half()

def find_match(embedding):
    """Nearest-neighbor match across all stored embeddings (handles angle variation)."""
    best_sim, best_name = -1.0, "UNKNOWN"
    emb_n = F.normalize(embedding.cpu().float(), dim=1)  # (1, 512)
    for name, gt in gallery_tensors.items():             # gt: (N, 512)
        sims = F.cosine_similarity(emb_n.expand(gt.shape[0], -1), gt, dim=1)
        sim = sims.max().item()
        if sim > best_sim:
            best_sim, best_name = sim, name
    if best_sim < MATCH_THRESHOLD:
        print(f"unknown sim={best_sim:.3f} ({best_name})")
        return "UNKNOWN", best_sim
    return best_name, best_sim

def save_screenshot(frame, reason):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fn = f"screenshots/{reason}_{ts}.jpg"
    cv2.imwrite(fn, frame)
    print(f"saved: {fn}")

def send_alert():
    def _beep():
        for _ in range(3):
            winsound.Beep(1000, 300)
    threading.Thread(target=_beep, daemon=True).start()

# --- worker ---
class InferenceWorker:
    def __init__(self):
        self._q = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._result = {"faces": [], "status": "S"}
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, frame):
        try:
            self._q.put_nowait(frame)
        except queue.Full:
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            self._q.put_nowait(frame)

    def get(self):
        with self._lock:
            return dict(self._result)

    def _loop(self):
        while True:
            frame = self._q.get()
            try:
                r = self._process(frame)
            except Exception as e:
                print(f"worker err: {e}")
                continue
            with self._lock:
                self._result = r

    def _process(self, frame):
        h, w = frame.shape[:2]
        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        faces = []
        try:
            boxes, probs = mtcnn.detect(pil_img)
            if boxes is not None:
                for box, prob in zip(boxes, probs):
                    if prob is None or prob < MTCNN_CONF:
                        continue
                    x1 = max(0, int(box[0]))
                    y1 = max(0, int(box[1]))
                    x2 = min(w, int(box[2]))
                    y2 = min(h, int(box[3]))
                    if (x2 - x1) < MIN_FACE_PX or (y2 - y1) < MIN_FACE_PX:
                        continue
                    crop = frame[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue
                    try:
                        t = preprocess_face(crop)
                        with torch.no_grad():
                            emb = model(t)
                        name, conf = find_match(emb)
                    except Exception:
                        name, conf = "UNKNOWN", 0.0
                    faces.append({"box": (x1, y1, x2, y2), "name": name, "conf": conf})
        except Exception:
            pass

        status = "A" if any(f["name"] == "UNKNOWN" for f in faces) else "S"
        return {"faces": faces, "status": status}


# --- main ---
cap = cv2.VideoCapture("http://192.168.0.25:4747/video")
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
cap.set(cv2.CAP_PROP_FPS, 30)
print("running | Q = quit")

worker = InferenceWorker()
last_status = "S"
screenshot_cooldown = 0
prev_tick = cv2.getTickCount()
status_buf = deque(maxlen=STATUS_BUF_N)
last_beep_time = 0.0

while True:
    ret, frame = cap.read()
    if not ret:
        print("camera lost")
        break

    screenshot_cooldown = max(0, screenshot_cooldown - 1)
    curr_tick = cv2.getTickCount()
    fps = cv2.getTickFrequency() / (curr_tick - prev_tick)
    prev_tick = curr_tick

    worker.submit(frame)
    r = worker.get()

    status_buf.append(r["status"])
    smooth = "A" if status_buf.count("A") / len(status_buf) >= ALERT_RATIO else "S"

    now = time.time()
    if smooth != last_status:
        if smooth == "A" and (now - last_beep_time) >= BEEP_COOLDOWN:
            send_alert()
            last_beep_time = now
        last_status = smooth

    if smooth == "A" and screenshot_cooldown == 0:
        save_screenshot(frame, "INTRUDER")
        screenshot_cooldown = 150

    for fd in r["faces"]:
        x1, y1, x2, y2 = fd["box"]
        is_known = fd["name"] != "UNKNOWN"
        color = (0, 255, 0) if is_known else (0, 0, 255)
        label = f"{'OK: ' + fd['name'] if is_known else 'INTRUDER'} {fd['conf']:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.rectangle(frame, (x1, y1 - 32), (x2, y1), color, -1)
        cv2.putText(frame, label, (x1 + 4, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    sc = (0, 0, 255) if smooth == "A" else (0, 255, 0)
    st = "ALERT" if smooth == "A" else "SAFE"
    cv2.putText(frame, f"FPS: {fps:.1f}",         (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"ppl: {len(r['faces'])}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, f"status: {st}",           (10, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.7, sc, 2)

    cv2.imshow("Security System", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("stopped")
