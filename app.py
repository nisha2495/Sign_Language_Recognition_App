import cv2, numpy as np, os, pickle
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# 1. TRAIN KARO
if not os.path.exists("model.pkl"):
    print("Training shuru...")
    X, y = [], []
    for sign in os.listdir("data"):
        for f in os.listdir(f"data/{sign}"):
            X.append(np.load(f"data/{sign}/{f}"))
            y.append(sign)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    print("Accuracy:", model.score(X_test, y_test))
    pickle.dump(model, open("model.pkl","wb"))
    print("Model ban gaya!")
else:
    model = pickle.load(open("model.pkl","rb"))
    print("Model load ho gaya!")

# 2. LIVE CAMERA
base_options = mp_python.BaseOptions(model_asset_path='hand_landmarker.task')
options = mp_vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
landmarker = mp_vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
sentence = ""
print("App Chal Gaya! Haath dikhao!")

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
            pred = model.predict([np.array(points)])[0]
            cv2.putText(frame, f"Sign: {pred}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
            cv2.putText(frame, f"Sentence: {sentence}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)
            if cv2.waitKey(1) & 0xFF == ord('a'):
                sentence += " " + pred
    cv2.imshow("Sign Language App - A = Add, Q = Quit", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Final Sentence:", sentence)