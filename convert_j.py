import cv2
import mediapipe as mp
import json
import numpy as np

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2)

cap = cv2.VideoCapture("input/devin_gp_video2.mp4")

data = []

frame_id = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    frame_data = {
        "frame": frame_id
    }

    if result.multi_hand_world_landmarks:
        for lms, handedness in zip(result.multi_hand_world_landmarks,
                                   result.multi_handedness):

            side = handedness.classification[0].label

            wrist = lms.landmark[0]

            point = [wrist.x, -wrist.y, wrist.z]

            if side == "Left":
                frame_data["left_hand"] = point
            else:
                frame_data["right_hand"] = point

    data.append(frame_data)
    frame_id += 1

cap.release()

with open("output/data.json", "w") as f:
    json.dump(data, f, indent=2)

print("✅ JSON created successfully!")