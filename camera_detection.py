import cv2
import numpy as np
from collections import deque

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# keep last predictions
history = deque(maxlen=15)

while True:

    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray,1.3,5)

    label = "NO FACE"
    color = (255,255,0)

    for (x,y,w,h) in faces:

        face = gray[y:y+h, x:x+w]

        edges = cv2.Canny(face,100,200)
        edge_density = np.sum(edges) / (w*h)

        # adjust threshold
        if edge_density < 2:
            prediction = "FAKE FACE"
        else:
            prediction = "REAL FACE"

        history.append(prediction)

        # majority vote for stability
        if history.count("REAL FACE") > history.count("FAKE FACE"):
            label = "REAL FACE"
            color = (0,255,0)
        else:
            label = "FAKE FACE"
            color = (0,0,255)

        cv2.rectangle(frame,(x,y),(x+w,y+h),color,2)

    cv2.putText(
        frame,
        label,
        (30,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2
    )

    cv2.imshow("Deepfake Detection Camera",frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()