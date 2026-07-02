# ================================
# STEP 0: INSTALL (run once)
# ================================
# !pip install opencv-python mediapipe torch torchvision numpy

# ================================
# STEP 1: IMPORT LIBRARIES
# ================================
import cv2
import torch
import numpy as np
import mediapipe as mp
import matplotlib.pyplot as plt

from ikpy.chain import Chain
from ikpy.link import OriginLink, URDFLink

# For notebook environments (Colab / Antigravity)
#from google.colab.patches import cv2_imshow

# ================================
# STEP 2: LOAD MiDaS (DEPTH MODEL)
# ================================

# Use SMALL model (fast for CPU)
model_type = "MiDaS_small"

midas = torch.hub.load("intel-isl/MiDaS", model_type)
midas.eval()

# Force CPU (important for you)
device = torch.device("cpu")
midas.to(device)

# Load transforms (preprocessing for MiDaS)
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")

# Choose correct transform
if model_type == "MiDaS_small":
    transform = midas_transforms.small_transform
else:
    transform = midas_transforms.dpt_transform

# ================================
# STEP 3: LOAD MEDIAPIPE POSE
# ================================
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5
)

# ================================
# STEP 4: LOAD VIDEO
# ================================
cap = cv2.VideoCapture("input/lunch.mp4")

# ================================
# STEP 5: FUNCTION → DEPTH MAP
# ================================
def get_depth(frame):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    input_batch = transform(img).to(device)

    with torch.no_grad():
        prediction = midas(input_batch)

        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=img.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth = prediction.cpu().numpy()

    # Normalize + stabilize
    depth = (depth - depth.min()) / (depth.max() - depth.min())

    return depth

# ================================
# STEP 6: FUNCTION → GET KEYPOINTS
# ================================
def get_landmarks(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb)

    if not result.pose_landmarks:
        return None

    lm = result.pose_landmarks.landmark
    h, w, _ = frame.shape

    # Key joints
    indices = {
        "nose": 0,
        "left_shoulder": 11,
        "right_shoulder": 12,
        "left_elbow": 13,
        "right_elbow": 14,
        "left_wrist": 15,
        "right_wrist": 16
    }

    points = {}

    for name, idx in indices.items():
        x = int(lm[idx].x * w)
        y = int(lm[idx].y * h)
        points[name] = (x, y)

    return points

# ================================
# STEP 7: FUNCTION → 2D → 3D
# ================================
def get_3d_points_dict(points_2d, depth_map):
    points_3d = {}

    for name, (x, y) in points_2d.items():
        z = depth_map[y, x]
        z = (1 - z) * 2

        points_3d[name] = np.array([
            (x - 320) / 200,   # X centered
            -(y - 240) / 200,  # Y flipped (upwards)
            z * 2              # depth
        ])

    # Center at shoulder
    center = points_3d["left_shoulder"]
    for k in points_3d:
        points_3d[k] -= center

    return points_3d

# ================================
# STEP 8: FUNCTION → ANGLE (IK BASE)
# ================================
def compute_angle(a, b, c):
    """
    Compute angle at point B
    """
    ba = a - b
    bc = c - b

    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))

    # Prevent crash due to floating error
    cos_angle = np.clip(cos_angle, -1.0, 1.0)

    angle = np.arccos(cos_angle)

    return np.degrees(angle)


def plot_3d_skeleton(points):

    plt.clf()
    ax = plt.axes(projection='3d')
    ax.view_init(elev=20, azim=-60)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(0, 2)

    # Extract points
    def p(name): return points[name]

    # Arm lines
    #def transform(p):
        #return [p[0], -p[1], p[2]]  # flip Y

    # Left arm
    ax.plot(*zip(p("left_shoulder"), p("left_elbow"), p("left_wrist")), marker='o')

        # Right arm
    ax.plot(*zip(p("right_shoulder"), p("right_elbow"), p("right_wrist")), marker='o')

    # Shoulder connection
    ax.plot(*zip(p("left_shoulder"), p("right_shoulder")), marker='o')

    # Head connection ✅ FIXED
    ax.plot(*zip(p("nose"), p("left_shoulder")), marker='o')

    # Axis
    ax.quiver(0,0,0, 1,0,0, color='r')  # X
    ax.quiver(0,0,0, 0,1,0, color='g')  # Y
    ax.quiver(0,0,0, 0,0,1, color='b')  # Z

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    plt.pause(0.001)

# ================================
# STEP 9: MAIN LOOP
# ================================
arm_chain = Chain(name='arm', links=[
    OriginLink(),

    URDFLink(
        name="shoulder",
        origin_translation=[0, 0, 0],
        origin_orientation=[0, 0, 0],
        rotation=[0, 0, 1],
    ),

    URDFLink(
        name="elbow",
        origin_translation=[0.3, 0, 0],
        origin_orientation=[0, 0, 0],
        rotation=[0, 0, 1],
    ),

    URDFLink(
        name="wrist",
        origin_translation=[0.3, 0, 0],
        origin_orientation=[0, 0, 0],
        rotation=[0, 0, 1],
    )
])

frame_count = 0
prev_points = None
# ---- FIXED ARM LENGTH ----
UPPER_ARM_LENGTH = 0.4
LOWER_ARM_LENGTH = 0.4
angle_buffer = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize → faster processing
    frame = cv2.resize(frame, (480, 360))

    frame_count += 1

    # Process every 3rd frame (speed boost)
    if frame_count % 3 != 0:
        continue

    # ---- DEPTH ----
    depth_map = get_depth(frame)

    # ---- LANDMARKS ----
    points_2d = get_landmarks(frame)

    if points_2d:

        # ---- HEAD (NOSE) DEPTH ----
        head_2d = points_2d["nose"]
        hx, hy = head_2d
        head_depth = depth_map[hy, hx]
        print(f"Head Depth: {head_depth:.3f}")

        # ---- 3D POINTS ----
        points_3d = get_3d_points_dict(points_2d, depth_map)
        # 👇 FIX 5 (ADD HERE)
        if prev_points is not None:
            for k in points_3d:
                points_3d[k] = 0.7 * prev_points[k] + 0.3 * points_3d[k]

        prev_points = points_3d.copy()
        # ---- FIX ARM LENGTH (ADD HERE) ----

        # ---- BUILD RELATIVE SKELETON ----

        shoulder = points_3d["left_shoulder"]
        elbow = points_3d["left_elbow"]
        wrist = points_3d["left_wrist"]
        head = points_3d["nose"]

        # directions only (ignore absolute position)
        upper_dir = (elbow - shoulder)
        lower_dir = (wrist - elbow)
        head_dir = (head - shoulder)

        # normalize directions
        upper_dir /= (np.linalg.norm(upper_dir) + 1e-6)
        lower_dir /= (np.linalg.norm(lower_dir) + 1e-6)
        head_dir /= (np.linalg.norm(head_dir) + 1e-6)

        # rebuild skeleton with fixed lengths
        shoulder = np.array([0, 0, 0])

        elbow = shoulder + upper_dir * 0.4
        wrist = elbow + lower_dir * 0.4
        head = shoulder + head_dir * 0.5

        # update
        points_3d["left_shoulder"] = shoulder
        points_3d["left_elbow"] = elbow
        points_3d["left_wrist"] = wrist
        points_3d["nose"] = head

        # ---- ARM JOINTS ----
        shoulder = points_3d["left_shoulder"]
        elbow = points_3d["left_elbow"]
        wrist = points_3d["left_wrist"]

        # ---- DEPTH VALUES ----
        sx, sy = points_2d["left_shoulder"]
        ex, ey = points_2d["left_elbow"]
        wx, wy = points_2d["left_wrist"]

        depth_shoulder = depth_map[sy, sx]
        depth_elbow = depth_map[ey, ex]
        depth_wrist = depth_map[wy, wx]

        print(f"Depth -> Shoulder: {depth_shoulder:.3f}, Elbow: {depth_elbow:.3f}, Wrist: {depth_wrist:.3f}")
        # ---- IK TARGET ----
        target = wrist

        ik_angles = arm_chain.inverse_kinematics([
            target[0],
            target[1],
            target[2]
        ])

        ik_degrees = np.degrees(ik_angles)

        print(f"IK -> Shoulder: {ik_degrees[1]:.2f}, Elbow: {ik_degrees[2]:.2f}")

        # ---- ANGLE ----
        angle = compute_angle(shoulder, elbow, wrist)

        angle_buffer.append(angle)

        if len(angle_buffer) > 5:
            angle_buffer.pop(0)

        avg_angle = sum(angle_buffer) / len(angle_buffer)

        print(f"Elbow Angle: {avg_angle:.2f}")

        plot_3d_skeleton(points_3d)

        # ---- DRAW POINTS ----
        for (x, y) in points_2d.values():
            cv2.circle(frame, (x, y), 5, (0,255,0), -1)

    # Show frame (Notebook compatible)
    cv2.imshow("Frame",frame)

    # Stop after some frames (important for notebooks)
    if frame_count > 60:
        break

cap.release()