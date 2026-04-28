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

total = 75
count = 0
auto_mode = False
auto_every = 8   # frames between auto-captures
frame_num = 0

print(f"Collecting faces for: {person_name}")
print("SPACE = capture  |  A = toggle auto-capture  |  Q = quit")

while count < total:
    ret, frame = cap.read()
    if not ret:
        break
    frame_num += 1

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(50, 50))

    display = frame.copy()
    for (x, y, w, h) in faces:
        cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)

    mode_label = "AUTO" if auto_mode else "MANUAL"
    face_label = f"{len(faces)} face(s)" if len(faces) > 0 else "No face"
    bar_color = (0, 255, 0) if len(faces) > 0 else (0, 0, 255)
    cv2.putText(display, f"[{mode_label}] {count}/{total}  {face_label}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, bar_color, 2)
    cv2.putText(display, "SPACE=capture  A=auto  Q=quit",
                (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    cv2.imshow(f"Collecting: {person_name}", display)

    key = cv2.waitKey(1) & 0xFF
    capture = False
    if key == ord(' '):
        capture = True
    elif key == ord('a'):
        auto_mode = not auto_mode
        print(f"Auto-capture: {'ON' if auto_mode else 'OFF'}")
    elif key == ord('q'):
        break

    if auto_mode and frame_num % auto_every == 0:
        capture = True

    # Only save if a face is visible (avoids blank/useless training images)
    if capture and len(faces) > 0:
        fn = f"{save_folder}/photo{count + 1:03d}.jpg"
        cv2.imwrite(fn, frame)
        count += 1
        print(f"Saved {count}/{total}")

cap.release()
cv2.destroyAllWindows()
print(f"Done! {count} photos saved for '{person_name}'")
print("Run train_faces.py to update the model.")
