import cv2
import torch
import numpy as np
import mediapipe as mp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import io, os, math

# ================================
# CONFIG
# ================================
INPUT_VIDEO  = "input/devin_gp_video2.mp4"
OUTPUT_VIDEO = "output/ik_depth_v5_output_accurate.mp4"

# ================================
# BONE LENGTHS (metres)
# ================================
L_UPPER       = 0.33
L_FORE        = 0.26
SHOULDER_WIDTH= 0.38

# ================================
# CAMERA & DEPTH PARAMS
# ================================
IMG_W, IMG_H = 1280, 720 # Will be updated in main()
FX = FY      = 1500.0   # Approximate Focal Length
DEPTH_SCALE  = 2.0      # Scaling for MiDaS depth values

# ================================
# LOAD MiDaS
# ================================
print("Loading MiDaS...")
model_type = "MiDaS_small"
midas = torch.hub.load("intel-isl/MiDaS", model_type)
midas.eval()
device = torch.device("cpu")
midas.to(device)
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = midas_transforms.small_transform if model_type == "MiDaS_small" else midas_transforms.dpt_transform

# ================================
# MEDIAPIPE POSE
# ================================
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.7, min_tracking_confidence=0.6)

# ================================
# VISUAL CONFIG
# ================================
TRAIL_LEN     = 60
COL_LEFT_RGB  = (0.00, 0.31, 0.86)
COL_RIGHT_RGB = (0.00, 0.78, 0.20)
COL_BODY_RGB  = (0.55, 0.55, 0.55)
COL_TEXT      = (0, 255, 255)

# ================================
# MATH & IK HELPERS
# ================================
def normalize(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v

def angle_deg(a, b, c):
    cos_v = np.clip(np.dot(normalize(a - b), normalize(c - b)), -1.0, 1.0)
    return math.degrees(math.acos(cos_v))

def solve_elbow(shoulder, wrist, l_upper, l_fore):
    sw   = wrist - shoulder
    dist = float(np.linalg.norm(sw))
    dist = np.clip(dist, abs(l_upper - l_fore) + 1e-4, l_upper + l_fore - 1e-4)
    cos_a= (l_upper**2 + dist**2 - l_fore**2) / (2.0 * l_upper * dist)
    proj = l_upper * np.clip(cos_a, -1.0, 1.0)
    perp = l_upper * math.sqrt(max(0.0, 1.0 - cos_a**2))
    sw_hat = normalize(sw)
    world_up = np.array([0.0, 1.0, 0.0])
    perp_dir = np.cross(sw_hat, world_up)
    if np.linalg.norm(perp_dir) < 1e-6:
        perp_dir = np.cross(sw_hat, np.array([1.0, 0.0, 0.0]))
    perp_dir = normalize(perp_dir)
    return shoulder + proj * sw_hat - perp * perp_dir

# ================================
# DEPTH & LANDMARKS
# ================================
def get_depth_map(frame):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    input_batch = transform(img).to(device)
    with torch.no_grad():
        prediction = midas(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1), size=img.shape[:2], mode="bicubic", align_corners=False
        ).squeeze()
    depth = prediction.cpu().numpy()
    # High values = closer to camera in MiDaS
    return (depth - depth.min()) / (depth.max() - depth.min() + 1e-6)

def build_3d_arms(frame, depth_map, prev_points):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = pose.process(rgb)
    if not res.pose_landmarks: return None, None, None
    
    lm = res.pose_landmarks.landmark
    h, w = frame.shape[:2]
    CX, CY = w / 2.0, h / 2.0
    
    def get_3d(idx):
        px, py = int(lm[idx].x * w), int(lm[idx].y * h)
        px, py = np.clip(px, 0, w-1), np.clip(py, 0, h-1)
        # MiDaS Depth
        z_rel = depth_map[py, px]
        # Map depth to metric (heuristic but based on typical depth range)
        Z = (1.0 - z_rel) * DEPTH_SCALE + 0.5 # Offset for minimum distance
        # Project X, Y using focal length (Pinhole Model)
        X = (lm[idx].x * w - CX) * Z / FX
        Y = -(lm[idx].y * h - CY) * Z / FY
        return np.array([X, Y, Z])

    points = {
        "ls": get_3d(11), "rs": get_3d(12),
        "le": get_3d(13), "re": get_3d(14),
        "lw": get_3d(15), "rw": get_3d(16),
        "nose": get_3d(0)
    }
    
    # ── SMOOTHING (FIX JITTER) ──────────────────
    SMOOTH = 0.6
    if prev_points:
        for k in points:
            points[k] = SMOOTH * prev_points[k] + (1 - SMOOTH) * points[k]

    # Center on mid-shoulder
    mid_sho = (points["ls"] + points["rs"]) / 2.0
    for k in points: points[k] -= mid_sho
    
    # ── IK REFINEMENT ──────────────────────────
    def refine_arm(s, e_orig, w):
        e_ik = solve_elbow(s, w, L_UPPER, L_FORE)
        return 0.4 * e_orig + 0.6 * e_ik # Blend for stability

    points["le"] = refine_arm(points["ls"], points["le"], points["lw"])
    points["re"] = refine_arm(points["rs"], points["re"], points["rw"])
    
    # Calculate Angles
    angles = {
        "l_elbow": angle_deg(points["lw"], points["le"], points["ls"]),
        "r_elbow": angle_deg(points["rw"], points["re"], points["rs"])
    }
    
    return points, res.pose_landmarks, angles

def render_3d_panel(points, trail_L, trail_R, pw, ph):
    DPI = 100
    fig = plt.figure(figsize=(pw/DPI, ph/DPI), dpi=DPI, facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("white")
    
    if points:
        def _bone(a, b, col, lw=3):
            ax.plot([a[0], b[0]], [a[2], b[2]], [a[1], b[1]], color=col, linewidth=lw)

        _bone(points["ls"], points["rs"], COL_BODY_RGB)
        _bone(points["ls"], points["le"], COL_LEFT_RGB)
        _bone(points["le"], points["lw"], COL_LEFT_RGB)
        _bone(points["rs"], points["re"], COL_RIGHT_RGB)
        _bone(points["re"], points["rw"], COL_RIGHT_RGB)
        ax.scatter(points["nose"][0], points["nose"][2], points["nose"][1], c="black", s=40)

        # Trails
        if trail_L:
            pts = np.array(trail_L)
            ax.scatter(pts[:,0], pts[:,2], pts[:,1], c=[COL_LEFT_RGB], s=8, alpha=0.2)
        if trail_R:
            pts = np.array(trail_R)
            ax.scatter(pts[:,0], pts[:,2], pts[:,1], c=[COL_RIGHT_RGB], s=8, alpha=0.2)

    ax.view_init(elev=20, azim=-70)
    ax.set_xlim(-0.6, 0.6); ax.set_ylim(0, 2.5); ax.set_zlim(-0.6, 0.6)
    ax.set_axis_off()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    buf.seek(0)
    img = cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    return cv2.resize(img, (pw, ph))

# ================================
# MAIN
# ================================
def main():
    if not os.path.exists(INPUT_VIDEO):
        print(f"Error: Video '{INPUT_VIDEO}' not found.")
        return

    cap = cv2.VideoCapture(INPUT_VIDEO)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    FPS = cap.get(cv2.CAP_PROP_FPS) or 30
    
    global FX, FY
    FX = FY = W * 1.15 # Heuristic focal length

    PANEL_W = int(W * 0.4)
    out = cv2.VideoWriter(OUTPUT_VIDEO, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W + PANEL_W, H))
    
    trail_L, trail_R = [], []
    prev_points = None
    
    print(f"Processing '{INPUT_VIDEO}' with improved accuracy...")
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        depth_map = get_depth_map(frame)
        points, mp_res, angles = build_3d_arms(frame, depth_map, prev_points)
        
        if points:
            prev_points = points.copy()
            trail_L.append(points["lw"].copy())
            trail_R.append(points["rw"].copy())
            if len(trail_L) > TRAIL_LEN: trail_L.pop(0); trail_R.pop(0)
            
            # Overlay 2D Landmarks + ALIGN ANGLE VALUES
            for name, idx in [("Ls",11), ("Rs",12), ("Le",13), ("Re",14), ("Lw",15), ("Rw",16)]:
                lm = mp_res.landmark[idx]
                px, py = int(lm.x * W), int(lm.y * H)
                cv2.circle(frame, (px, py), 4, (0, 255, 0), -1)
            
            # Display Angles
            cv2.putText(frame, f"L Elbow: {angles['l_elbow']:.1f}deg", (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, COL_TEXT, 2)
            cv2.putText(frame, f"R Elbow: {angles['r_elbow']:.1f}deg", (20, 80), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, COL_TEXT, 2)

        panel = render_3d_panel(points, trail_L, trail_R, PANEL_W, H)
        combined = np.hstack((frame, panel))
        out.write(combined)
        
        cv2.imshow("IK DEPTH ACCURATE", combined)
        if cv2.waitKey(1) == 27: break
        
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Done! Saved to {OUTPUT_VIDEO}")

if __name__ == "__main__":
    main()
