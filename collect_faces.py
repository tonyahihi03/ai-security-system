import cv2, os, sys

person_name = sys.argv[1] if len(sys.argv) > 1 else input("Enter person name: ").strip()
if not person_name:
    print("Person name is required.")
    sys.exit(1)

save_folder = f"known_faces/{person_name}"
os.makedirs(save_folder, exist_ok=True)

cap = cv2.VideoCapture("http://192.168.0.25:4747/video")
if not cap.isOpened():
    print("Cannot open camera")
    sys.exit(1)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# 3 phases so the gallery covers frontal + side angles
PHASES = [
    (30, "face FORWARD"),
    (30, "turn LEFT slowly"),
    (30, "turn RIGHT slowly"),
]
TOTAL = sum(n for n, _ in PHASES)

count = 0
auto_mode = False
auto_every = 8
frame_num = 0
phase_idx = 0
phase_count = 0

print(f"Collecting: {person_name}  ({TOTAL} photos across 3 angles)")
print("SPACE = capture  |  A = toggle auto  |  Q = quit")

while count < TOTAL and phase_idx < len(PHASES):
    phase_target, phase_label = PHASES[phase_idx]

    ret, frame = cap.read()
    if not ret:
        break
    frame_num += 1

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(50, 50))

    display = frame.copy()
    for (x, y, w, h) in faces:
        cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)

    face_ok = len(faces) > 0
    bar_color = (0, 255, 0) if face_ok else (0, 0, 255)
    mode_label = "AUTO" if auto_mode else "MANUAL"

    cv2.putText(display, f"Phase {phase_idx+1}/3: {phase_label}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 200, 255), 2)
    cv2.putText(display, f"[{mode_label}] {phase_count}/{phase_target}  total {count}/{TOTAL}",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, bar_color, 2)
    cv2.putText(display, "SPACE=capture  A=auto  Q=quit",
                (10, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    cv2.imshow(f"Collecting: {person_name}", display)

    key = cv2.waitKey(1) & 0xFF
    capture = False
    if key == ord(' '):
        capture = True
    elif key == ord('a'):
        auto_mode = not auto_mode
        print(f"Auto: {'ON' if auto_mode else 'OFF'}")
    elif key == ord('q'):
        break

    if auto_mode and frame_num % auto_every == 0:
        capture = True

    if capture and face_ok:
        fn = f"{save_folder}/photo{count + 1:03d}.jpg"
        cv2.imwrite(fn, frame)
        count += 1
        phase_count += 1
        print(f"Phase {phase_idx+1} — {phase_count}/{phase_target}  (total {count})")
        if phase_count >= phase_target:
            phase_idx += 1
            phase_count = 0
            if phase_idx < len(PHASES):
                print(f"\n--- next: {PHASES[phase_idx][1]} ---\n")

cap.release()
cv2.destroyAllWindows()
print(f"\nDone! {count} photos saved for '{person_name}'")
print("Run train_faces.py to update the model.")
