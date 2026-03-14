import cv2
import numpy as np

def analyze_video(video_path):

    cap = cv2.VideoCapture(video_path)

    fake_score = 0
    frame_count = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # detect blur artifacts
        variance = cv2.Laplacian(gray, cv2.CV_64F).var()

        if variance < 100:
            fake_score += 1

    cap.release()

    if fake_score > frame_count * 0.4:
        return "FAKE"
    else:
        return "REAL"