import torch
import torch.nn.functional as F
import cv2, os, winsound, pickle, threading, queue
import numpy as np
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1
import mediapipe as mp
from datetime import datetime
from collections import defaultdict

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

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5, model_complexity=0)

with open("face_model.pkl", "rb") as f:
    data = pickle.load(f)

if "centroids" in data:
    known_centroids = data["centroids"]
    known_names = data["names"]
else:
    print("legacy fmt: converting...")
    person_embs = defaultdict(list)
    for emb, name in zip(data["embeddings"], data["names"]):
        person_embs[name].append(emb.float())
    known_centroids, known_names = [], []
    for name, embs in person_embs.items():
        stack = torch.cat(embs, dim=0)
        centroid = F.normalize(stack.mean(dim=0, keepdim=True), dim=1)
        known_centroids.append(centroid)
        known_names.append(name)

print(f"persons: {known_names}")

# --- helpers ---
def preprocess_face(face_bgr):
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(face_rgb).resize((160, 160))
    t = torch.tensor(np.array(pil)).permute(2, 0, 1).float()
    t = (t - 127.5) / 128.0
    return t.unsqueeze(0).to(device).half()

def find_match(embedding):
    best_sim, best_name = -1.0, "UNKNOWN"
    emb_n = F.normalize(embedding.cpu().float(), dim=1)
    for centroid, name in zip(known_centroids, known_names):
        c = centroid.float()
        if c.dim() == 1:
            c = c.unsqueeze(0)
        sim = F.cosine_similarity(emb_n, F.normalize(c, dim=1)).item()
        if sim > best_sim:
            best_sim, best_name = sim, name
    if best_sim < 0.70:
        return "UNKNOWN", best_sim
    return best_name, best_sim

def detect_activity(lm):
    pts = lm.landmark
    ls = pts[mp_pose.PoseLandmark.LEFT_SHOULDER]
    rs = pts[mp_pose.PoseLandmark.RIGHT_SHOULDER]
    lw = pts[mp_pose.PoseLandmark.LEFT_WRIST]
    rw = pts[mp_pose.PoseLandmark.RIGHT_WRIST]
    lh = pts[mp_pose.PoseLandmark.LEFT_HIP]
    ns = pts[mp_pose.PoseLandmark.NOSE]
    shoulder_y = (ls.y + rs.y) / 2
    if (lw.y + rw.y) / 2 < shoulder_y - 0.1:
        return "SUS: hands up"
    if abs(lh.y - ns.y) < 0.3:
        return "SUS: crouching"
    if abs(ls.y - rs.y) > 0.1:
        return "WARN: running"
    return "standing"

def save_screenshot(frame, reason):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fn = f"screenshots/{reason}_{ts}.jpg"
    cv2.imwrite(fn, frame)
    print(f"saved: {fn}")

def send_alert(status):
    def _beep():
        if status == "A":
            for _ in range(3):
                winsound.Beep(1000, 300)
        elif status == "W":
            winsound.Beep(600, 300)
    threading.Thread(target=_beep, daemon=True).start()

# --- worker ---
class InferenceWorker:
    def __init__(self):
        self._q = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._result = {"faces": [], "activity": "no body", "pose_lm": None, "status": "S"}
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
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        faces = []
        try:
            boxes, probs = mtcnn.detect(pil_img)
            if boxes is not None:
                for box, prob in zip(boxes, probs):
                    if prob is None or prob < 0.85:
                        continue
                    x1 = max(0, int(box[0]))
                    y1 = max(0, int(box[1]))
                    x2 = min(w, int(box[2]))
                    y2 = min(h, int(box[3]))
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
                    faces.append({"box": (x1, y1, x2, y2), "name": name, "conf": conf, "activity": "standing"})
        except Exception:
            pass

        pose_lm = None
        activity = "no body"
        pr = pose.process(rgb)
        if pr.pose_landmarks:
            pose_lm = pr.pose_landmarks
            activity = detect_activity(pose_lm)
            if faces:
                ns = pose_lm.landmark[mp_pose.PoseLandmark.NOSE]
                nx, ny = ns.x * w, ns.y * h
                closest = min(
                    range(len(faces)),
                    key=lambda i: (
                        ((faces[i]["box"][0] + faces[i]["box"][2]) / 2 - nx) ** 2 +
                        ((faces[i]["box"][1] + faces[i]["box"][3]) / 2 - ny) ** 2
                    ),
                )
                faces[closest]["activity"] = activity

        intruder   = any(f["name"] == "UNKNOWN" for f in faces)
        suspicious = any("SUS:" in f["activity"] for f in faces)
        warning    = any("WARN:" in f["activity"] for f in faces)

        if intruder or suspicious:
            status = "A"
        elif warning:
            status = "W"
        else:
            status = "S"

        return {"faces": faces, "activity": activity, "pose_lm": pose_lm, "status": status}


# --- main ---
cap = cv2.VideoCapture("http://192.168.0.25:4747/video")
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
cap.set(cv2.CAP_PROP_FPS, 30)
print("running | Q = quit")

worker = InferenceWorker()
last_status = "S"
screenshot_cooldown = 0
prev_tick = cv2.getTickCount()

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

    if r["status"] != last_status:
        send_alert(r["status"])
        last_status = r["status"]

    if r["status"] == "A" and screenshot_cooldown == 0:
        intruder = any(f["name"] == "UNKNOWN" for f in r["faces"])
        save_screenshot(frame, "INTRUDER" if intruder else "SUSPICIOUS")
        screenshot_cooldown = 150

    for fd in r["faces"]:
        x1, y1, x2, y2 = fd["box"]
        is_known = fd["name"] != "UNKNOWN"
        color = (0, 255, 0) if is_known else (0, 0, 255)
        label = f"{'OK: ' + fd['name'] if is_known else 'INTRUDER'} {fd['conf']:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.rectangle(frame, (x1, y1 - 32), (x2, y1), color, -1)
        cv2.putText(frame, label, (x1 + 4, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        act = fd["activity"]
        if act not in ("standing", "no body"):
            act_color = (0, 0, 255) if "SUS:" in act else (0, 165, 255)
            cv2.rectangle(frame, (x1, y2), (x2, y2 + 24), act_color, -1)
            cv2.putText(frame, act, (x1 + 4, y2 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    if r["pose_lm"]:
        mp_draw.draw_landmarks(frame, r["pose_lm"], mp_pose.POSE_CONNECTIONS)

    sc = (0, 0, 255) if r["status"] == "A" else (0, 165, 255) if r["status"] == "W" else (0, 255, 0)
    st = "ALERT" if r["status"] == "A" else "WARN" if r["status"] == "W" else "SAFE"
    cv2.putText(frame, f"FPS: {fps:.1f}",         (10, 28),  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"ppl: {len(r['faces'])}", (10, 55),  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, f"status: {st}",           (10, 82),  cv2.FONT_HERSHEY_SIMPLEX, 0.7, sc, 2)
    cv2.putText(frame, f"act: {r['activity']}",   (10, 109), cv2.FONT_HERSHEY_SIMPLEX, 0.6, sc, 2)

    cv2.imshow("Security System", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("stopped")
