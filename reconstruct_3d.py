import cv2
import torch
import numpy as np
import mediapipe as mp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
import os

# ================================
# CONFIG
# ================================
VIDEO_PATH = "input/devin_gp_video2.mp4"
OUTPUT_VIDEO = "output/reconstruction_output.mp4"
OUTPUT_DATA = "output/reconstruction_data.json"
MODEL_TYPE = "MiDaS_small"

# ================================
# LOAD MiDaS (DEPTH)
# ================================
print("Loading MiDaS model...")
midas = torch.hub.load("intel-isl/MiDaS", MODEL_TYPE)
midas.eval()
device = torch.device("cpu") # Use CPU for stability in this environment
midas.to(device)
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = midas_transforms.small_transform if MODEL_TYPE == "MiDaS_small" else midas_transforms.dpt_transform

# ================================
# MEDIAPIPE POSE
# ================================
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.6, min_tracking_confidence=0.5)

# ================================
# UTILITIES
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
    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-6)
    return depth

def get_landmarks(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb)
    if not result.pose_landmarks:
        return None
    lm = result.pose_landmarks.landmark
    h, w, _ = frame.shape
    indices = {
        "nose": 0,
        "left_shoulder": 11, "right_shoulder": 12,
        "left_elbow": 13, "right_elbow": 14,
        "left_wrist": 15, "right_wrist": 16
    }
    points = {}
    for name, idx in indices.items():
        x = int(lm[idx].x * w)
        y = int(lm[idx].y * h)
        points[name] = (x, y)
    return points

def project_to_3d(points_2d, depth_map):
    points_3d = {}
    for name, (x, y) in points_2d.items():
        z = depth_map[y, x]
        # Map depth to Z: 1-z makes it positive away from camera
        # Scaling for visualization consistency
        z_val = (1 - z) * 2 
        points_3d[name] = np.array([
            (x - 240) / 200, # Normalize X
            -(y - 180) / 200, # Normalize Y (flipped)
            z_val * 2
        ])
    
    # Center relative to left shoulder for easier comparison
    center = points_3d["left_shoulder"]
    for k in points_3d:
        points_3d[k] -= center
        
    return points_3d

def plot_3d(points):
    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(111, projection='3d')
    ax.view_init(elev=20, azim=-60)
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_zlim(-1, 3)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

    def p(name): return points[name]
    
    # Draw connections
    connections = [
        ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
        ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
        ("left_shoulder", "right_shoulder"), ("nose", "left_shoulder")
    ]
    
    for start, end in connections:
        ax.plot(*zip(p(start), p(end)), marker='o', linewidth=2)

    # Legend for axes
    ax.quiver(0, 0, 0, 0.5, 0, 0, color='r', label='X')
    ax.quiver(0, 0, 0, 0, 0.5, 0, color='g', label='Y')
    ax.quiver(0, 0, 0, 0, 0, 0.5, color='b', label='Z')

    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
    w, h = fig.canvas.get_width_height()
    buf = buf.reshape((h, w, 4))
    img = buf[:, :, 1:4].copy() # ARGB -> RGB
    plt.close(fig)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

# ================================
# MAIN PROCESS
# ================================
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"Error: Could not open video {VIDEO_PATH}")
    exit()

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, 10.0, (500, 500))

reconstruction_data = []

print(f"Starting reconstruction on {VIDEO_PATH}...")
frame_count = 0
while True:
    ret, frame = cap.read()
    if not ret: break
    
    frame = cv2.resize(frame, (480, 360))
    frame_count += 1
    
    # Process every 5th frame for speed
    if frame_count % 5 != 0: continue

    depth_map = get_depth(frame)
    points_2d = get_landmarks(frame)
    
    if points_2d:
        points_3d = project_to_3d(points_2d, depth_map)
        
        # Convert numpy arrays to lists for JSON serialization
        serializable_points = {k: v.tolist() for k, v in points_3d.items()}
        reconstruction_data.append({
            "frame": frame_count,
            "points_3d": serializable_points
        })
        
        # Print raw reconstruction data
        print(f"\n--- Frame {frame_count} ---")
        for name, pos in points_3d.items():
            print(f"{name:15}: X={pos[0]:.3f}, Y={pos[1]:.3f}, Z={pos[2]:.3f}")

        # Visualize
        viz_frame = plot_3d(points_3d)
        viz_frame = cv2.resize(viz_frame, (500, 500))
        out.write(viz_frame)

cap.release()
out.release()

# Save data to JSON
with open(OUTPUT_DATA, "w") as f:
    json.dump(reconstruction_data, f, indent=4)

print(f"\n✅ RECONSTRUCTION COMPLETE")
print(f"Video saved to: {OUTPUT_VIDEO}")
print(f"Data saved to: {OUTPUT_DATA}")
