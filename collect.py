import cv2, numpy as np, os, time
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

SIGN_NAME = input("Konsa sign hai? e.g. Hello, ThankYou, A, B: ")
os.makedirs(f"data/{SIGN_NAME}", exist_ok=True)

base_options = mp_python.BaseOptions(model_asset_path='hand_landmarker.task')
options = mp_vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
landmarker = mp_vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
count = 0
last_save = time.time()
print(f"{SIGN_NAME} ke liye AUTO SAVE shuru! Bas haath dikhao, 3 sec ruko!")

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)
    if result.hand_landmarks:
        for hand in result.hand_landmarks:
            points = []
            for p in hand:
                points.extend([p.x, p.y, p.z])
                cx, cy = int(p.x * frame.shape[1]), int(p.y * frame.shape[0])
                cv2.circle(frame, (cx, cy), 5, (0,255,0), -1)
            
            # HAR 0.5 SECOND ME KHUD SAVE HOGA!
            if time.time() - last_save > 0.5:
                np.save(f"data/{SIGN_NAME}/{count}.npy", np.array(points))
                count += 1
                last_save = time.time()
                print(f"Auto Saved {count} / 100")

            cv2.putText(frame, f"{SIGN_NAME} - Saved: {count}/100", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
            cv2.putText(frame, "Bas haath hilati raho!", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)
    
    cv2.imshow("AUTO SAVE - Q = Quit", frame)
    if count >= 100 or (cv2.waitKey(1) & 0xFF == ord('q')):
        break

cap.release()
cv2.destroyAllWindows()
print(f"HO GAYA! {SIGN_NAME} ka 100 data ban gaya!")