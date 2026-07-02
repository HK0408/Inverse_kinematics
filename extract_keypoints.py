import cv2
import mediapipe as mp
import numpy as np
import json

# ---- MEDIAPIPE SETUP ----
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

cap = cv2.VideoCapture("input/lunch.mp4")

all_keypoints = []

# ---- FINAL CORRECT MAPPING (CRITICAL) ----
def mp_to_coco(lm):
    return [
        [lm[0].x, lm[0].y],  # 0 nose

        [(lm[11].x + lm[12].x)/2, (lm[11].y + lm[12].y)/2],  # 1 neck

        [lm[12].x, lm[12].y],  # 2 right shoulder
        [lm[14].x, lm[14].y],  # 3 right elbow
        [lm[16].x, lm[16].y],  # 4 right wrist

        [lm[11].x, lm[11].y],  # 5 left shoulder
        [lm[13].x, lm[13].y],  # 6 left elbow
        [lm[15].x, lm[15].y],  # 7 left wrist

        [lm[24].x, lm[24].y],  # 8 right hip
        [lm[26].x, lm[26].y],  # 9 right knee
        [lm[28].x, lm[28].y],  # 10 right ankle

        [lm[23].x, lm[23].y],  # 11 left hip
        [lm[25].x, lm[25].y],  # 12 left knee
        [lm[27].x, lm[27].y],  # 13 left ankle

        [lm[8].x, lm[8].y],    # 14 right eye
        [lm[7].x, lm[7].y],    # 15 left eye
        [lm[0].x, lm[0].y],    # 16 head (reuse nose)
    ]

# ---- MAIN LOOP ----
while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = pose.process(rgb)

    if res.pose_landmarks:
        lm = res.pose_landmarks.landmark

        # ---- CORRECT MAPPING ----
        frame_kp = mp_to_coco(lm)
        frame_kp = np.array(frame_kp)

        # ---- NORMALIZATION [-1,1] ----
        frame_kp[:, 0] = frame_kp[:, 0] * 2 - 1
        frame_kp[:, 1] = frame_kp[:, 1] * 2 - 1

        all_keypoints.append(frame_kp.tolist())

cap.release()

# ---- SAVE BOTH JSON + NPY ----
with open("output/keypoints3.json", "w") as f:
    json.dump(all_keypoints, f)

np.save("output/keypoints3.npy", np.array(all_keypoints))

print("✅ Saved keypoints3.json and keypoints3.npy")