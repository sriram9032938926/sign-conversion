import cv2
import numpy as np
from tensorflow.keras.models import load_model
from collections import deque

IMG_SIZE = 64
MODEL_PATH = "asl_model.h5"
LABELS_PATH = "labels.npy"

SMOOTHING_WINDOW = 5

# ROI coordinates 
X1, Y1 = 100, 100
X2, Y2 = 300, 300

print("Loading model...")
model = load_model(MODEL_PATH)

print("Loading labels...")
labels = np.load(LABELS_PATH)

recent_preds = deque(maxlen=SMOOTHING_WINDOW)

def preprocess_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    roi = gray[Y1:Y2, X1:X2]
    roi = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
    roi = cv2.GaussianBlur(roi, (3, 3), 0)
    roi = cv2.equalizeHist(roi)
    roi = roi.astype("float32") / 255.0
    roi = roi.reshape(1, IMG_SIZE, IMG_SIZE, 1)
    return roi

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print(" Cannot access camera")
    exit()

print(" Press ESC to exit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    cv2.rectangle(frame, (X1, Y1), (X2, Y2), (0, 255, 0), 2)

    try:
        input_img = preprocess_frame(frame)

        preds = model.predict(input_img, verbose=0)
        pred_index = np.argmax(preds)
        confidence = np.max(preds)

        recent_preds.append(pred_index)

        smoothed_index = max(set(recent_preds), key=recent_preds.count)
        label = labels[smoothed_index]

        text = f"{label} ({confidence:.2f})"

    except Exception:
        text = "Processing..."

    cv2.putText(frame, text, (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("ASL Recognition", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
