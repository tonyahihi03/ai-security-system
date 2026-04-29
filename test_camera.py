import cv2

cap = cv2.VideoCapture("http://192.168.0.25:4747/video")

if not cap.isOpened():
    print("❌ Failed to open stream. Check IP and that DroidCam is running.")
    exit()

print("✅ Connected!")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Lost connection or can't read frame.")
        break
    cv2.imshow("Camera Test", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()