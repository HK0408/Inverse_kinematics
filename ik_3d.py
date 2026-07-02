import cv2
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

plt.ion()

# ---------------- IK FUNCTION ----------------
def compute_ik(shoulder, elbow, wrist):

    upper = elbow - shoulder
    lower = wrist - elbow

    upper_n = upper / (np.linalg.norm(upper) + 1e-6)
    lower_n = lower / (np.linalg.norm(lower) + 1e-6)

    dot = np.dot(upper_n, lower_n)
    dot = np.clip(dot, -1.0, 1.0)
    elbow_angle = np.degrees(np.arccos(dot))

    shoulder_angle = np.degrees(np.arctan2(upper[1], upper[0]))

    return shoulder_angle, elbow_angle


# ---------------- 3D VISUAL ----------------
def plot_3d(points):
    plt.clf()
    ax = plt.axes(projection='3d')

    ax.view_init(elev=25, azim=-70)

    def p(name): return points[name]

    # joints
    joints = [
        "left_shoulder", "left_elbow", "left_wrist",
        "right_shoulder", "right_elbow", "right_wrist",
        "nose"
    ]

    for j in joints:
        pt = p(j)
        ax.scatter(pt[0], pt[1], pt[2], s=80)
        ax.text(pt[0], pt[1], pt[2], j)

    # bones
    def draw(a, b, color):
        pa, pb = p(a), p(b)
        ax.plot([pa[0], pb[0]],
                [pa[1], pb[1]],
                [pa[2], pb[2]],
                linewidth=4, color=color)

    # left arm
    draw("left_shoulder", "left_elbow", "blue")
    draw("left_elbow", "left_wrist", "orange")

    # right arm
    draw("right_shoulder", "right_elbow", "purple")
    draw("right_elbow", "right_wrist", "red")

    # shoulders + head
    draw("left_shoulder", "right_shoulder", "black")
    draw("nose", "left_shoulder", "green")

    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(0, 1.5)

    plt.pause(0.001)


# ---------------- GET POINTS ----------------
def get_points(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = pose.process(rgb)

    if not res.pose_landmarks:
        return None

    lm = res.pose_landmarks.landmark

    def get(idx):
        x = (lm[idx].x - 0.5)
        y = -(lm[idx].y - 0.5)
        z = -lm[idx].z * 3
        return np.array([x, y, z])

    points = {
        "nose": get(0),

        "left_shoulder": get(11),
        "left_elbow": get(13),
        "left_wrist": get(15),

        "right_shoulder": get(12),
        "right_elbow": get(14),
        "right_wrist": get(16),
    }

    # center at mid-shoulder
    center = (points["left_shoulder"] + points["right_shoulder"]) / 2

    for k in points:
        points[k] -= center
        points[k] *= 2.0

    return points


# ---------------- MAIN ----------------
cap = cv2.VideoCapture("input/devin_gp_video2.mp4")

UPPER = 0.4
LOWER = 0.4

while True:
    ret, frame = cap.read()
    if not ret:
        break

    points = get_points(frame)

    if points is None:
        cv2.imshow("frame", frame)
        if cv2.waitKey(1) == 27:
            break
        continue

    # -------- LEFT ARM --------
    ls, le, lw = points["left_shoulder"], points["left_elbow"], points["left_wrist"]

    l_up = (le - ls) / (np.linalg.norm(le - ls) + 1e-6)
    l_low = (lw - le) / (np.linalg.norm(lw - le) + 1e-6)

    le = ls + l_up * UPPER
    lw = le + l_low * LOWER

    points["left_elbow"] = le
    points["left_wrist"] = lw

    l_s_ang, l_e_ang = compute_ik(ls, le, lw)

    # -------- RIGHT ARM --------
    rs, re, rw = points["right_shoulder"], points["right_elbow"], points["right_wrist"]

    r_up = (re - rs) / (np.linalg.norm(re - rs) + 1e-6)
    r_low = (rw - re) / (np.linalg.norm(rw - re) + 1e-6)

    re = rs + r_up * UPPER
    rw = re + r_low * LOWER

    points["right_elbow"] = re
    points["right_wrist"] = rw

    r_s_ang, r_e_ang = compute_ik(rs, re, rw)

    # -------- PRINT --------
    print(f"LEFT  -> Shoulder: {l_s_ang:.2f}, Elbow: {l_e_ang:.2f}")
    print(f"RIGHT -> Shoulder: {r_s_ang:.2f}, Elbow: {r_e_ang:.2f}")
    print("-----")

    # -------- VISUALIZE --------
    plot_3d(points)

    cv2.imshow("frame", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()